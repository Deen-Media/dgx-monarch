"""Only real rows enter the shared NVFP4 activation scale.

Without a static ``input_scale`` an NVFP4 Linear quantizes its input against
``amax(abs(x)) / (448 * 6)``, and under sequence parallelism the shared scale
reduces each rank's amax across the group (adapters/quant_activation_scale.py).
A rank's input also holds the zero rows ``shard_seq`` added so a stream
divides the shard. After a block's norm and modulation those rows are not
zero, and whenever one of them held the largest value of a call, the whole
group would quantize against a scale one GPU never computes.

A sharded forward therefore names, around its block loop, which of its
Linears see which sharded stream, and how many of that stream's local rows are
real on this rank. The scale wrapper then reduces the amax over the real rows
alone. Roles go by module path, never by shape: a replicated text context, a
per-batch modulation vector or a full-row text projection can have the same
row count as a sharded stream by chance. A Linear named for a stream whose
input does not have that stream's rows is a dgx-monarch fault and refuses,
because reducing over it as it is would put the pads back in silently.

The real rows of a stream are the leading rows of each of its segments: a
joint stream ``[text_local, image_local]`` has two, each padded at its own
tail, and Anima's H-row shard has one per frame. Each span is a view, so the
reduction copies nothing beyond the ``abs`` the whole-tensor amax took
already. A rank whose rows are all padding contributes zero, so it still
issues every reduction its peers issue.

Above a row count some of ComfyUI's models run a layer over pieces of the
stream, and each piece quantizes against its own amax. The pieces are cut from
the whole stream, so a rank's shard cut the same way gives other pieces and
other scales. ``stock_pieces`` places stock's pieces on this rank's rows, and
the layer runs once a piece on every rank, each piece under a scope of its own.

A scope belongs to the block call it was opened around. A forward of the
whole model that starts inside one, run by a patch or a wrapper, starts with
no scope and gets the caller's back on return (``clear_at_model_entry``).

Mage-Flow keeps its own scope (adapters/mage_nvfp4_scale.py); a family whose
forward sets neither is listed in tests/test_scale_rows_coverage.py with the
reason it needs none.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import re
import types
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ..refusal import RefusalClass, refusal
from . import base
from .base import UnsupportedModelError

# What a role function answers for a path no row of its table names; never a stream name.
UNLISTED = "\0unlisted"


@dataclass(frozen=True)
class Stream:
    """One sharded stream as this rank holds it.

    ``segments`` lists ``(local rows, real rows)`` along ``axis`` in the order
    the stream concatenates them; the real rows lead each segment. A stream of
    one segment also keeps ``whole``, its rows before the shard, and ``rank``,
    the rank it was built for (None: the sequence-parallel group's), which
    place this rank's rows in the whole stream (``stock_pieces``).
    """

    segments: tuple[tuple[int, int], ...]
    axis: int = -2
    whole: int | None = None
    rank: int | None = None

    @property
    def rows(self) -> int:
        return sum(local for local, _real in self.segments)


@dataclass(frozen=True)
class _Scope:
    role: Callable[[str], str | None]
    streams: Mapping[str, Stream]


_SCOPE: contextvars.ContextVar[_Scope | None] = contextvars.ContextVar(
    "dgxm_scale_rows", default=None)
# Process state: which (role table, stream names, model paths) triples already
# passed ``check_streams_read``, so the check walks a model's paths once per loop
# kind. Keyed on the objects, not their ids, so a model loaded after another was
# freed cannot inherit its answer; cleared past a bound, as a long session loads
# many models.
_ANSWERED: set[tuple[Callable[[str], str | None], frozenset[str], frozenset[str]]] = set()
_ANSWERED_BOUND = 64


def check_streams_read(model_paths: frozenset[str]) -> None:
    """Refuse, class P, a named stream that no layer of the running model reads.

    A ComfyUI that renames a module would leave the role table matching none
    of the layers that read a stream, and those layers would then take their
    whole input, pads included, into the scale. Each wrapped Linear carries its
    own model's module paths and calls this before it reduces, so the check
    reads the model that runs, and a mixed-precision file whose readers of a
    stream are not quantized still matches by path. Every rank holds the same
    model and names the same streams, so every rank refuses at the same layer.
    """
    scope = _SCOPE.get()
    if scope is None or not model_paths:
        return
    key = (scope.role, frozenset(scope.streams), model_paths)
    if key in _ANSWERED:
        return
    if len(_ANSWERED) >= _ANSWERED_BOUND:
        _ANSWERED.clear()
    for name in scope.streams:
        if not any(scope.role(path) == name for path in model_paths):
            raise UnsupportedModelError(refusal(
                RefusalClass.PHYSICS,
                f"no layer of this model matches the role table for sharded stream {name!r}, "
                "so the layers that read it would take its pad rows into the shared nvfp4 "
                "activation scale. A ComfyUI that renamed one of the model's modules is the "
                "likeliest cause; this is a dgx-monarch fault, not a workflow setting. Use "
                "topology 'single' (mode=local with gpus_per_host=1), or a pure Ulysses "
                "render of an fp8 or bf16 file, until it is fixed.",
            ))
    _ANSWERED.add(key)


def real_count(original: int, local: int, rank: int | None = None,
               world: int | None = None) -> int:
    """How many of a stream's ``local`` rows on ``rank`` are real.

    ``shard_seq`` pads ``original`` rows up to the degree and gives rank r the
    chunk starting at ``r * local``; only rows below ``original`` are real. A
    stream that divides the degree has no pad, on any rank. ``rank`` and
    ``world`` default to the sequence-parallel group's; a forward that reads its
    own accessors passes them.
    """
    if rank is None:
        if original >= local * (base.sp_world() if world is None else world):
            return local
        rank = base.sp_rank()
    return max(0, min(local, original - rank * local))


def stream(*segments: tuple[int, int], rank: int | None = None, world: int | None = None,
           axis: int = -2) -> Stream:
    """A stream from ``(original, local)`` pairs, the way ``shard_seq`` reports them."""
    return Stream(tuple((local, real_count(original, local, rank, world))
                        for original, local in segments), axis,
                  segments[0][0] if len(segments) == 1 else None, rank)


@contextlib.contextmanager
def real_rows(role: Callable[[str], str | None],
              streams: Mapping[str, Stream]) -> Iterator[None]:
    """Count only real rows in the shared scale of every Linear ``role`` names.

    Every named stream must be read by some layer of the running model; each
    wrapped Linear checks that before it reduces (``check_streams_read``).
    """
    token = _SCOPE.set(_Scope(role, dict(streams)))
    try:
        yield
    finally:
        _SCOPE.reset(token)


@contextlib.contextmanager
def whole_rows() -> Iterator[None]:
    """Count every row while a Linear runs on a stream's gathered, unpadded rows.

    A full-row text projection (adapters/chroma_text.full_row_text_projections)
    gathers its stream and trims the pad before it calls the Linear, so the
    input holds real rows only. Mage-Flow's own row scope steps aside too.
    A forward of the whole model runs under it as well
    (``clear_at_model_entry``).

    No production file reaches the full-row use today. The full-row projections select a
    ``torch.nn.Linear``, and Boogu's selector also an fp8 mixed-precision
    Linear whose input scale is a constant, and Mage-Flow's an unquantized
    one; an NVFP4 layer is none of these, so no Linear the shared scale wraps
    runs inside this scope. It guards a file that would bring the two
    together, which none on record does.
    """
    from . import mage_nvfp4_scale

    token = _SCOPE.set(None)
    with mage_nvfp4_scale.whole_rows():
        try:
            yield
        finally:
            _SCOPE.reset(token)


# Every method a forward of the whole model can start at: ComfyUI calls
# ``forward``, and its wrapper executor, a wrapper or a patch the next two.
MODEL_ENTRIES = ("forward", "_forward", "forward_orig")
_ENTRY_ATTR = "_dgxm_scale_rows_entry"


def clear_at_model_entry(diffusion_model: Any) -> None:
    """Start every forward of ``diffusion_model`` under no row scope.

    A patch or a wrapper that runs inside a block call can run a whole model
    once more, this one or another. The rows the outer block named say
    nothing about that forward: its entry layers (an input projection, a time
    embedding, a final layer) read the whole, unsharded input, and its own
    block loop names its own rows. Left in place, the outer scope would refuse
    an entry layer its table does not know, check another model against a
    table that is not its own, or let Mage-Flow's scope cut an input it was
    never set for. So each entry method clears both scopes for the length of
    its call and puts the caller's back when it returns or raises
    (``whole_rows``); a layer a patch calls by itself inside a block is still
    read under that block's rows.

    The shared scale's install calls this once the adapter has bound its
    forward (adapters/quant_activation_scale.py), for a model that holds a
    layer the scale wraps. A method already wrapped is left alone, so a second
    install changes nothing, and one an adapter bound again since is wrapped
    again.
    """
    for name in MODEL_ENTRIES:
        bound = getattr(diffusion_model, name, None)
        if not callable(bound) or getattr(bound, _ENTRY_ATTR, False):
            continue
        setattr(diffusion_model, name, types.MethodType(_entry(bound), diffusion_model))


def _entry(bound: Callable[..., Any]) -> Callable[..., Any]:
    # The function, called on whichever model the wrapper is bound to, so a
    # copy of the model runs its own forward and not the one it was copied from.
    function = getattr(bound, "__func__", None)

    # The wrapper is bound to the model in its turn, so it names the plain
    # function (self first) as what it wraps: named after the bound method,
    # a reader of its signature would lose one more parameter.
    @functools.wraps(bound if function is None else function)
    def entry(self: Any, *args: Any, **kwargs: Any) -> Any:
        with whole_rows():
            if function is None:
                return bound(*args, **kwargs)
            return function(self, *args, **kwargs)

    if function is None:
        # A plain callable set on the instance takes no self: report its own
        # signature behind the self the binding drops.
        with contextlib.suppress(TypeError, ValueError):
            signature = inspect.signature(bound)
            self_parameter = inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY)
            entry.__signature__ = signature.replace(  # type: ignore[attr-defined]
                parameters=[self_parameter, *signature.parameters.values()])
    setattr(entry, _ENTRY_ATTR, True)
    return entry


def _refuse(path: str, detail: str) -> None:
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"the nvfp4 layer {path} met an input the shared activation scale cannot read "
        f"its real rows from ({detail}). This is a dgx-monarch fault, not a workflow "
        "setting: report the shapes. Use topology 'single' (mode=local with "
        "gpus_per_host=1) until it is fixed.",
    ))


def spans(path: str, value: torch.Tensor) -> Sequence[torch.Tensor]:
    """The real-row views of ``value`` that the shared scale reduces over.

    With no scope set, or for a Linear the scope gives no stream, the whole
    input: nothing it holds is a pad row.
    """
    scope = _SCOPE.get()
    if scope is None:
        return (value,)
    name = scope.role(path)
    if name is None:
        return (value,)
    if name == UNLISTED:
        _refuse(path, "this family's role table does not know that path, so whether it "
                      "reads a sharded stream is unknown")
    found = scope.streams.get(name)
    if found is None:
        _refuse(path, f"no stream named {name!r} in this block loop")
        raise AssertionError("unreachable")
    if value.ndim < 2:
        _refuse(path, f"a {value.ndim}-dimensional input for stream {name!r}")
    axis = found.axis % value.ndim
    if value.shape[axis] != found.rows:
        _refuse(path, f"{value.shape[axis]} rows on axis {axis} where stream {name!r} "
                      f"holds {found.rows}")
    out = []
    offset = 0
    for local, real in found.segments:
        if real:
            out.append(value.narrow(axis, offset, real))
        offset += local
    return tuple(out)


@dataclass(frozen=True)
class Piece:
    """One of stock's pieces as this rank holds it: the first of its rows here, how
    many there are (0 when another rank holds it all), how many of them are real,
    and its rows in the whole stream."""

    first: int
    rows: int
    real: int
    size: int


@dataclass(frozen=True)
class StockPieces:
    """The pieces stock runs a layer over, as this rank holds them.

    ``pieces`` lists every piece of the whole stream, in order. The pad tail goes
    with the last piece and is not counted as real. ``shared`` is whether the
    layer holds a Linear with the shared scale, which reduces once a piece.
    """

    scope: _Scope
    name: str
    axis: int
    pieces: tuple[Piece, ...]
    shared: bool

    @torch.compiler.disable
    def visit(self, step: Callable[[Piece], object]) -> None:
        """``step`` once a piece, under that piece's own row scope.

        Under the shared scale every rank visits every piece, so all issue the
        same reductions: on a piece it holds no row of, a rank runs the layer on
        any one row, which counts for nothing, and drops the result. A layer
        without the shared scale reduces nothing, so there the rank skips it.
        """
        for piece in self.pieces:
            if not (piece.rows or self.shared):
                continue
            held = Stream(((piece.rows or 1, piece.real),), self.scope.streams[self.name].axis)
            with real_rows(self.scope.role, {**self.scope.streams, self.name: held}):
                step(piece)

    @torch.compiler.disable
    def run(self, call: Callable[..., torch.Tensor],
            *inputs: torch.Tensor) -> list[torch.Tensor]:
        """``call`` on this rank's rows of each piece; one result a piece it holds.

        The results in order cover this rank's rows. The one row a rank runs for
        a piece it holds none of (``visit``) is a copy, so a ``call`` that writes
        in place leaves its rows alone.
        """
        results = []

        def step(piece: Piece) -> None:
            if piece.rows:
                results.append(call(*(value.narrow(self.axis, piece.first, piece.rows)
                                      for value in inputs)))
            else:
                call(*(value.narrow(self.axis, 0, 1).clone() for value in inputs))

        self.visit(step)
        return results


def stock_pieces(layer: torch.nn.Module, name: str, value: torch.Tensor,
                 cut: Callable[[torch.Tensor], Sequence[torch.Tensor]], *,
                 any_layer: bool = False) -> StockPieces | None:
    """Where stock cuts ``layer``'s input from stream ``name``, or None.

    ``cut`` is stock's own rule. It gets a tensor with one element a row of the
    whole stream, so the torch call stock makes places the bounds. ``value`` is
    this rank's rows. None means the layer runs as it would have: it holds no
    Linear with the shared scale, no scope names the stream, stock runs the
    whole stream in one call, or ``value`` does not have the stream's rows,
    which the layer's own scale then refuses (``spans``). ``any_layer`` places
    the pieces for a layer without the shared scale too, for a block that runs
    more than the layer once a piece (adapters/flux_pieces.py).
    """
    from .quant_activation_scale import WRAPPED_ATTR

    shared = any(getattr(module, WRAPPED_ATTR, None) for module in layer.modules())
    if not (shared or any_layer):
        return None
    scope = _SCOPE.get()
    found = None if scope is None else scope.streams.get(name)
    if scope is None or found is None or value.shape[found.axis] != found.rows:
        return None
    if found.whole is None:
        _refuse(name, "a stream of several segments, which this build cannot cut where "
                      "ComfyUI cuts the whole stream")
        raise AssertionError("unreachable")
    sizes = [piece.numel() for piece in cut(torch.empty(found.whole, device="meta"))]
    if len(sizes) < 2:
        return None
    (local, real), = found.segments
    start = (base.sp_rank() if found.rank is None else found.rank) * local
    pieces = []
    edge = 0
    for index, size in enumerate(sizes):
        first = max(0, min(real, edge - start))
        edge += size
        stop = max(0, min(real, edge - start))
        rows = (local if index == len(sizes) - 1 else stop) - first
        pieces.append(Piece(first, rows, stop - first, size))
    return StockPieces(scope, name, found.axis % value.ndim, tuple(pieces), shared)


def by_pattern(rules: Sequence[tuple[str, str | None]]) -> Callable[[str], str | None]:
    """A role function from ``(regular expression, stream)`` rules over module
    paths, the first full match winning.

    A rule's stream None leaves those Linears unscoped, by name: each reads a
    replicated input or a per-batch vector. A path no rule matches answers
    ``UNLISTED``, which ``spans`` refuses for a wrapped Linear in an active
    scope: a table names every Linear its block loop runs, so a module ComfyUI
    renames or adds cannot take its pad rows into the scale unseen.
    """
    compiled = [(re.compile(pattern), name) for pattern, name in rules]

    def role(path: str) -> str | None:
        for pattern, name in compiled:
            if pattern.fullmatch(path):
                return name
        return UNLISTED

    return role
