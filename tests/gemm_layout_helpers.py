"""How each Linear GEMM of a forward was laid out, and a probe that replays it.

torch picks a Linear's kernel from the shape and strides of its input, not
from the row count alone. An input whose leading dimensions lie densely over
one another folds into one GEMM over every row. A view that cannot fold
without a copy (a slice of a longer axis at batch 2, for one) can run as one
GEMM per batch item instead, and a contiguous input to a Linear with a bias
takes a fused kernel that a view does not. A host's BLAS may round a row
differently between two such kernels. So two calls on the same rows are held
to the same bits only where their layouts are the same, and a probe that asks
whether a rank's rows keep stock's bits has to hand the Linear tensors laid
out as each forward handed them over: a probe that builds contiguous inputs of
the right row count measures a kernel the forwards may never have run.

Where the views come from. The ranks' exchange hands a rank dense rows (the
real all-to-all returns a tensor of its own, and so do the stand-ins:
tests/test_flux_pad_exclusion.py, ``_a_ranks_rows_back``), so the Linear after
a sharded attention runs dense rows on a rank as in stock. The views are the
model's own: ComfyUI's Boogu double block slices the joint attention output
into its instruct rows and its image rows, in stock and on a rank alike, and
runs a Linear on each slice. So at batch 2 both sides run the image rows'
Linear as one GEMM per batch item, stock at all the image rows and a rank at
its share, where a probe of dense rows would try one GEMM over every row: a
kernel neither forward ran. That is what the log and the probe are for, at any
size. Where a rank's share is a single row, as at the tests' smallest grid and
at no render's size, its view folds into one GEMM while stock's does not.

This is the shared part of the real-ComfyUI exactness tests:

- the log of every Linear GEMM of a forward, keyed on the input's layout;
- the pairs of layouts at which stock and a rank ran the same call;
- the replay of one Linear at such a pair, on the same random rows;
- a probe of whether this host's GEMM gives a row the same bits at two row
  counts, and the GEMM of one row at a time in its place where it does not, for
  a file whose claims are about what the forwards hand each Linear;
- the count of the comparisons a file held to float rounding because a replay
  differed on this host, with the Linears and layouts that caused it.
"""
from __future__ import annotations

import itertools
import math
import threading
from collections import Counter
from typing import NamedTuple

import torch


class Layout(NamedTuple):
    """The shape and strides of one Linear input: what torch picks the GEMM by."""

    shape: tuple[int, ...]
    stride: tuple[int, ...]

    @classmethod
    def of(cls, tensor: torch.Tensor) -> Layout:
        return cls(tuple(tensor.shape), tuple(tensor.stride()))

    @classmethod
    def dense(cls, *shape: int) -> Layout:
        """The layout of a contiguous tensor of ``shape``."""
        return cls.of(torch.empty(shape))

    @classmethod
    def sliced(cls, *shape: int, spare: int = 1) -> Layout:
        """The layout of the first ``shape[-2]`` rows of a longer axis: a view
        that, at a batch above 1, torch cannot fold into one GEMM."""
        longer = (*shape[:-2], shape[-2] + spare, shape[-1])
        return cls.of(torch.empty(longer)[..., :shape[-2], :])

    @property
    def rows(self) -> int:
        """Every row the call multiplies, the batch included."""
        return math.prod(self.shape[:-1])

    @property
    def batch(self) -> int:
        """The GEMMs the call takes where it does not fold: one per batch item."""
        return math.prod(self.shape[:-2])

    @property
    def folds(self) -> bool:
        """Whether torch can run the call as one GEMM over every row with no
        copy: every leading dimension lies densely over the next one, sizes of
        1 aside. It is the rule by which ``tensor.view(-1, features)`` works."""
        lead = [(size, step) for size, step in zip(self.shape[:-1], self.stride[:-1], strict=True)
                if size != 1]
        return all(step == inner_size * inner_step
                   for (_size, step), (inner_size, inner_step) in itertools.pairwise(lead))

    def __str__(self) -> str:
        kernel = ("one GEMM over every row" if self.folds
                  else f"a GEMM of {self.shape[-2]} rows for each of {self.batch} batch items")
        return f"{list(self.shape)} with strides {self.stride} ({kernel})"


def counting(linear, seen: list):
    """torch's Linear GEMM, logging each call's weight and input layout."""
    def counted(input, weight, bias=None):
        seen.append((id(weight), Layout.of(input)))
        return linear(input, weight, bias)
    return counted


def calling(call, called: Counter, lock: threading.Lock):
    """A Linear module's call, counting each call by the module (every
    thread's calls included)."""
    def counted(self, *args, **kwargs):
        with lock:
            called[id(self)] += 1
        return call(self, *args, **kwargs)
    return counted


def refuse_weights_that_require_grad(module: torch.nn.Module, what: str) -> None:
    """A layout says which GEMM torch runs only where nothing requires grad.

    ComfyUI freezes every diffusion model's weights when it builds the model
    (comfy/model_base.py, ``BaseModel.__init__``:
    ``self.diffusion_model.requires_grad_(False)``), so a ComfyUI model runs
    a view torch cannot fold as one GEMM per batch item. With a weight that
    requires grad torch folds every input into one GEMM, in a copy. A toy model
    left that way is not in the state a ComfyUI model is in: where the model
    itself hands a Linear a view, it runs another GEMM than the real one does,
    and its logged layouts do not say which. So the probe refuses it.
    """
    grad = sorted(name for name, parameter in module.named_parameters() if parameter.requires_grad)
    if grad:   # raised whole: a rewritten assert would cut the middle of these words
        raise AssertionError(
            f"{what} has parameters that require grad ({', '.join(grad[:5])}). torch folds "
            "every input of a Linear whose weight requires grad into one GEMM, so this model "
            "does not run the GEMM for each batch item that a ComfyUI model, whose weights are "
            "frozen (comfy/model_base.py), runs on a view. Freeze it: model.requires_grad_(False)")


def attributed(seen: list, batch: int, models: dict, called: Counter) -> dict:
    """Each logged GEMM's layout under its model and Linear path, in call order.

    The log is held complete: every call of a Linear module of ``models`` is
    in it, under that Linear's path, as many times as the module was called
    (``called``, from a call counter apart from the GEMM patch). A model with
    a parameter that requires grad is refused: its layouts are not what torch
    picked its GEMMs by.
    """
    for where, model in models.items():
        refuse_weights_that_require_grad(model, f"the model of {where}")
    linears = [(where, path, module) for where, model in models.items()
               for path, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    owners = {id(module.weight): (where, path) for where, path, module in linears}
    log: dict = {}
    for ident, layout in seen:
        assert ident in owners, "a GEMM ran on a weight no Linear of the case holds"
        assert layout.rows % batch == 0, (owners[ident], layout, batch)
        log.setdefault(owners[ident], []).append(layout)
    made = Counter({(where, path): called[id(module)] for where, path, module in linears
                    if called[id(module)]})
    logged = Counter({key: len(layouts) for key, layouts in log.items()})
    assert made == logged, (
        "the GEMM log does not hold every Linear call of the two forwards",
        sorted((made - logged).items(), key=str)[:5], sorted((logged - made).items(), key=str)[:5])
    return log


def a_gemm_per_batch_item_rounds_apart(linear):
    """torch's Linear GEMM as on a host whose BLAS rounds a batch item's few
    rows apart from all the rows at once: every output of an input that torch
    cannot fold into one GEMM, at a batch above 1, moves by two units in the
    last place. The x86 runners these tests once failed on behaved as such a
    host would; this is one on any CPU. Two units, so that a harness which
    moves the rows stock ran by one unit cannot bring the two sides back to
    the same bits."""
    def drifting(input, weight, bias=None):
        out = linear(input, weight, bias)
        layout = Layout.of(input)
        if layout.batch > 1 and not layout.folds:
            up = torch.full_like(out, float("inf"))
            out = torch.nextafter(torch.nextafter(out, up), up)
        return out
    return drifting


def a_gemm_of_these_rows_rounds_apart(linear, rows):
    """torch's Linear GEMM as on a host whose BLAS rounds with the row count:
    every output of a call that multiplies one of ``rows`` rows in all, the
    batch included, moves by two units in the last place. An x86 BLAS may do
    so at one row count and not at another; this is such a host on any CPU."""
    def drifting(input, weight, bias=None):
        out = linear(input, weight, bias)
        if Layout.of(input).rows in rows:
            up = torch.full_like(out, float("inf"))
            out = torch.nextafter(torch.nextafter(out, up), up)
        return out
    return drifting


def in_a_view_torch_cannot_fold(rows: torch.Tensor) -> torch.Tensor:
    """The same rows as the first rows of a longer axis: a view that, at a
    batch above 1, torch cannot fold into one GEMM. No exchange hands a rank
    such a view (tests/test_flux_pad_exclusion.py, ``_a_ranks_rows_back``); a
    made-host test hands one over itself, to show that the log and the probe
    see a view wherever one comes from."""
    return torch.cat([rows, rows[:, :1]], dim=1)[:, :rows.shape[1]]


def hand_back(monkeypatch, modules, rows_back) -> None:
    """Puts what the installed all-to-all stand-in hands a rank back from the
    head gather through ``rows_back``. ``modules`` is sys.modules, where the
    stand-in is installed (tests/test_flux_pad_exclusion.py)."""
    all_to_all = modules["yunchang.comm.all_to_all"].SeqAllToAll4D
    handed = all_to_all.apply

    def apply(group, tensor, scatter_idx, gather_idx):
        back = handed(group, tensor, scatter_idx, gather_idx)
        return rows_back(back) if (scatter_idx, gather_idx) == (1, 2) else back

    monkeypatch.setattr(all_to_all, "apply", staticmethod(apply))


def a_gemm_of_one_row_at_a_time(linear):
    """torch's Linear GEMM as on a host whose BLAS gives a row the same bits in
    any company: every row runs as a GEMM of its own, so neither the row count
    nor the layout of the input can reach a row's bits. This is such a host on
    any CPU."""
    def alone(input, weight, bias=None):
        rows = input.reshape(-1, input.shape[-1])
        out = torch.cat([linear(row[None], weight, bias) for row in rows])
        return out.reshape(*input.shape[:-1], out.shape[-1])
    return alone


def keeps_row_bits(linears, batch: int, row_counts, dtype=torch.float32) -> bool:
    """Whether this host gives a row the same bits in every Linear of
    ``linears`` at each of ``row_counts`` rows for a batch item, in every place.

    Each Linear is called as a forward calls it, so a quantized one takes its
    own path. It gets copies of one row, for which all the output rows must be
    the same: as dense rows at every count, and as a slice of a longer axis at
    every count. The two layouts are not held to each other, since stock and a
    rank hand a Linear the same one.
    """
    generator = torch.Generator().manual_seed(1)
    for linear in linears:
        for row in torch.randn(8, linear.in_features, generator=generator).to(dtype):
            for laid in (Layout.dense, Layout.sliced):
                outputs = torch.cat([
                    linear(laid_out(row.repeat(batch, rows, 1), laid(batch, rows, len(row)))).flatten(0, 1)
                    for rows in row_counts])
                if not torch.equal(outputs, outputs[:1].expand_as(outputs)):
                    return False
    return True


def hold_row_bits(monkeypatch, batch: int, *asked, dtype=torch.float32) -> None:
    """Leaves this host's GEMM in place where ``keeps_row_bits`` holds for every
    ``(linears, row_counts)`` of ``asked``. Elsewhere every Linear, in stock and
    on a rank, runs one row at a time for the rest of the test: what reaches a
    Linear, and in which layout, is still the forwards' own."""
    def kept() -> bool:
        return all(keeps_row_bits(linears, batch, row_counts, dtype) for linears, row_counts in asked)

    with torch.no_grad():
        if kept():
            return
        functional = torch.nn.functional
        monkeypatch.setattr(functional, "linear", a_gemm_of_one_row_at_a_time(functional.linear))
        assert kept(), "a row's bits still differ with every row in a GEMM of its own"


def forward_pairs(log: dict, world: int) -> dict[str, set[tuple[Layout, Layout]]]:
    """Each Linear path's (stock layout, rank layout) pairs, i-th call against
    i-th call, where the two differ: in the rows, or in the layout alone."""
    stock = {path: layouts for (where, path), layouts in log.items() if where == "stock"}
    pairs: dict[str, set[tuple[Layout, Layout]]] = {}
    for rank in range(world):
        ranked = {path: layouts for (where, path), layouts in log.items() if where == rank}
        assert ranked.keys() == stock.keys(), rank
        for path, layouts in ranked.items():
            for full, local in zip(stock[path], layouts, strict=True):
                if full != local:
                    pairs.setdefault(path, set()).add((full, local))
    return pairs


def shard(rows: int, world: int) -> int:
    """A rank's share of one stream: ceil(rows / world), tail padded."""
    return -(-rows // world)


def laid_out(values: torch.Tensor, layout: Layout) -> torch.Tensor:
    """``values`` in a tensor of exactly the layout's shape and strides."""
    assert values.numel() == math.prod(layout.shape), (tuple(values.shape), layout)
    assert all(step > 0 or size == 1 for size, step in zip(layout.shape, layout.stride, strict=True)), (
        "no tensor of this layout holds rows of its own, so the probe cannot replay it", layout)
    span = 1 + sum((size - 1) * step for size, step in zip(layout.shape, layout.stride, strict=True))
    held = torch.zeros(span, dtype=values.dtype).as_strided(layout.shape, layout.stride)
    held.copy_(values.reshape(layout.shape))
    assert torch.equal(held, values.reshape(layout.shape)), (
        "this layout's elements overlap, so the probe cannot replay it", layout)
    return held


def _rows_of_a_stream(batch, features, segments, world, generator):
    """Random rows of a stream as stock holds them, and each rank's share: every
    segment's own shard, side by side, tail pads included."""
    shards = [shard(rows, world) for rows in segments]
    padded = [torch.randn(batch, size * world, features, generator=generator) for size in shards]
    whole = torch.cat([values[:, :rows] for values, rows in zip(padded, segments, strict=True)],
                      dim=1)
    local = [torch.cat([values[:, rank * size:(rank + 1) * size]
                        for values, size in zip(padded, shards, strict=True)], dim=1)
             for rank in range(world)]
    return whole, local


def _gathered(outputs: list, segments, world: int) -> torch.Tensor:
    """The ranks' output rows back in stock's order, the pads dropped."""
    parts, start = [], 0
    for rows in segments:
        size = shard(rows, world)
        parts.append(torch.cat([out[:, start:start + size] for out in outputs], dim=1)[:, :rows])
        start += size
    return torch.cat(parts, dim=1)


def bits_differ(module, pair, segments, batch: int, world: int, generator, tried=None) -> bool:
    """Whether this host gives ``module``'s rows other bits on a rank than in stock.

    Runs the Linear on the same random rows as stock's call had them laid out
    (``pair[0]``) and as a rank's call had them laid out (``pair[1]``), each
    rank on its share of the rows, and compares the bits. ``segments`` are the
    segment lengths of the stream the rows belong to, of which a rank holds
    each one's shard; None where a rank ran every row stock ran and only the
    layout differs. ``tried``, when given, gets the pair of layouts of the
    tensors the Linear was really handed. A Linear whose weight requires grad
    is refused, since torch would fold both replays into one GEMM.
    """
    refuse_weights_that_require_grad(module, "the Linear the probe replays")
    stock, rank = pair
    features = stock.shape[-1]
    if segments is None:
        whole = torch.randn(batch, stock.rows // batch, features, generator=generator)
        local = [whole]
    else:
        whole, local = _rows_of_a_stream(batch, features, segments, world, generator)
    handed = laid_out(whole, stock), [laid_out(rows, rank) for rows in local]
    if tried is not None:
        tried.add((Layout.of(handed[0]), Layout.of(handed[1][0])))
    full = module(handed[0])
    full = full.reshape(batch, -1, full.shape[-1])
    outputs = [module(rows).reshape(batch, -1, full.shape[-1]) for rows in handed[1]]
    back = outputs[0] if segments is None else _gathered(outputs, segments, world)
    return not torch.equal(full, back)


def differing(path: str, pair) -> str:
    """The words a loosened comparison carries: which Linear, which layouts."""
    return f"{path}: stock ran it on {pair[0]}, a rank on {pair[1]}"


def assert_the_probe_tried_what_the_forward_ran(ran: dict, probed: dict) -> None:
    """Linear by Linear, the probe ran each one at exactly the (stock layout,
    rank layout) pairs the forward ran it at where the two differ (``ran``):
    every such Linear and pair is probed on tensors of those very layouts
    (``probed``, each path's pairs as the probe built them), and no Linear is
    probed at a pair it never ran. So no comparison loosens for a Linear's
    rounding at a layout it never runs at, and none stays exact on a probe of
    a layout the rank never used."""
    missing = {path: sorted(pairs - probed.get(path, set()))
               for path, pairs in sorted(ran.items()) if pairs - probed.get(path, set())}
    extra = {path: sorted(pairs - ran.get(path, set()))
             for path, pairs in sorted(probed.items()) if pairs - ran.get(path, set())}
    assert not missing, (
        "the probe never tries these Linears at the layouts the forward ran them at", missing)
    assert not extra, ("the probe tries these Linears at layouts they never ran at", extra)


class Comparisons:
    """The comparisons one file's cases made against stock, by how each was held.

    A comparison holds stock's bits unless the probe found, on this host, a
    Linear behind it whose bits differ between the layouts the two forwards
    ran it at; then it holds every value within float rounding. ``exact`` and
    ``rounded`` count the comparisons of each kind as they are made, and
    ``measured`` is for what the probe found (the test that runs the probe
    fills it), so a file can show that nothing was loosened on a host where
    the probe measured nothing.
    """

    def __init__(self) -> None:
        self.exact = 0
        self.rounded = 0
        self.measured: set[str] = set()

    def same(self, value: torch.Tensor, reference: torch.Tensor, exact: bool,
             bound: float = 0.0, loosened: float | None = None) -> bool:
        """Stock's bits where ``exact``, or, for a comparison whose own claim is
        a largest difference of ``bound``, that bound; otherwise every value
        within float rounding, or, where the comparison names a largest
        difference of its own for a host that rounds (``loosened``), that."""
        if not exact:
            self.rounded += 1
            if loosened is not None:
                return largest_difference(value, reference) <= loosened
            return within_rounding(value, reference)
        self.exact += 1
        if bound:
            return largest_difference(value, reference) <= bound
        return torch.equal(value, reference)


def largest_difference(value: torch.Tensor, reference: torch.Tensor) -> float:
    """The largest absolute difference of two tensors; infinite where their
    shapes differ."""
    if value.shape != reference.shape:
        return math.inf
    return (value - reference).abs().max().item()


def within_rounding(value: torch.Tensor, reference: torch.Tensor) -> bool:
    """Every value within float32 rounding of the reference: the bound a
    comparison keeps where it cannot hold stock's bits."""
    return value.shape == reference.shape and torch.allclose(
        value, reference, rtol=1e-4, atol=1e-5)
