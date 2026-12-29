"""The test piece: one small decode that this driver and each Worker compare first (DESIGN.md section 5.6).

The other checks read code, settings and weights before a split. This one
compares a result. The driver decodes a small latent of fixed noise as it
decodes a unit, each Worker does the same before its first unit, and a Worker
whose output differs in one bit gets no unit. The output is compared as the
decoder returns it, before the cast to the output dtype, and never reaches the
picture.

The driver's own decode of it also shows whether the decoder changes its own
buffers or weights. Then no Worker takes a part, and the driver decodes from
the decoder as it was before (``decoder_kept``). A Worker compares its decoder
in the same way around each unit, and the driver around the whole decode.

It cannot show a difference that depends on a unit's shape or values, on free
memory or on the time, or one that begins after it. Every other check
therefore stands without it.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple

from . import vae_decode_h3_tiles as h3_tiles
from .vae_decode_families import H3_CHUNK
from .vae_decode_host_memory import in_host_memory, pretouched_cpu
from .vae_decode_schedule import PlainDecline, ReplyCheck, Send, UnitBoard, Wait, _summary

# About one square of 128 pixels and three latent frames, never more than a real unit. LTX's attention
# looks at 7 latents at once, so a side keeps 8 of them.
_PIXELS, _LATENTS, _FRAMES, _SEED = 128, 8, 3, 1093
_DIFFERS = ("its test piece differs from this driver's ({theirs} there, {mine} here), so its units are not used. "
            "Compare ComfyUI, torch, the NVIDIA driver and the start flags on both machines")


class Changed(Exception):
    """A buffer, a weight or a part of the decoder is not as it was before a decode that may only read them, or it
    could not be compared then."""


class Unfit(Exception):
    """This rank takes no unit. The board already holds the reason."""


def noise(unit: Any, output: tuple[int | None, ...], kind: str) -> Any:
    """Fixed noise for a unit of this shape, dtype and memory order, from a generator of its own."""
    import torch

    shape = [1, *unit.shape[1:]]
    for axis in range(2, len(shape)):
        if len(shape) == 5 and axis == 2:
            # A MiniMax H3 chunk has one length, which its decoder counts on.
            most = shape[axis] if kind == H3_CHUNK else _FRAMES
        else:
            most = max(_LATENTS, _PIXELS * shape[axis] // max(1, output[axis] or 0))
        shape[axis] = min(shape[axis], most)
    generator = torch.Generator().manual_seed(_SEED)
    values = torch.randn(shape, generator=generator, dtype=torch.float32)
    # Laid out as the units are, so the comparison meets the convolution kernels that they get.
    return torch.empty_like(unit[tuple(slice(size) for size in shape)]).copy_(values)


@contextmanager
def random_state_kept(device: Any) -> Iterator[None]:
    """Give torch's global generators back as they were, so a decoder that draws noise draws the same for a unit."""
    import torch

    with torch.random.fork_rng(devices=[device] if getattr(device, "type", "") == "cuda" else []):
        yield


def _place(tensor: Any) -> tuple[Any, ...] | None:
    """What a tensor is and where its values lie."""
    return None if tensor is None else (tensor.dtype, tensor.device, tensor.shape, tensor.stride(), tensor.storage_offset(),
                                        tensor.untyped_storage().data_ptr())


def _row(held: Any) -> Any:
    """The memory from the first to the last value of ``held`` as one row: an expanded buffer, whose values share
    their memory, can be written in this form only."""
    if not held.numel():
        return held.reshape(-1)
    reach = 1 + sum((n - 1) * step for n, step in zip(held.shape, held.stride(), strict=True))
    return held.as_strided((reach,), (1,), held.storage_offset())


def _hosted(held: Any) -> Any:
    """``held`` in host memory. It allocates nothing on the GPU, which may be full when a decoder is compared."""
    return in_host_memory(_row(held)).as_strided(held.shape, held.stride())


class Difference(NamedTuple):
    """What is not as it was in a decoder, and why it does not split then."""

    what: str
    why: str
    given_back: bool = False  # the decoder's own change, and it has been undone


class DecoderState:
    """A decoder's parts, buffers and weights as they are now, to compare it with later and to give back.

    The check of the code follows the functions it can (vae_decode_buffers.py). This looks at the tensors afterwards,
    so it finds a write whoever made it. Every buffer is copied and compared by its values. A weight is compared by its
    type, its shape and where it lies, because a copy of all weights costs gigabytes and time at every decode. New
    values written where a weight lies are therefore not found. A part is compared by whether it is the same object.

    A tensor that lies elsewhere with equal values was only moved, as ComfyUI does to make room: it stays there. All
    else is the decoder's own change and is given back. A converted weight needs no copy for that: ``_was`` holds its
    old memory, also that of a file which ComfyUI maps. So a state is dropped before ComfyUI loads its weights again.
    """

    def __init__(self, model: Any) -> None:
        import torch

        self._tables = [(f"{path}." if path else "", kind, table, dict(table))
                        for path, module in (model.named_modules() if isinstance(model, torch.nn.Module) else ())
                        for kind, table in (("part", module._modules), ("buffer", module._buffers), ("weight", module._parameters))]
        self._was: dict[int, Any] = {}
        self._values: dict[int, Any] = {}
        for path, kind, _, before in self._tables:
            for name, held in before.items() if kind != "part" else ():
                if held is not None and not self._taken(held, kind):
                    raise Changed(f"the decoder's {kind} {path}{name} is of a kind that cannot be compared after a decode, "
                                  "so nothing would show a change of it")

    def _taken(self, held: Any, kind: str) -> bool:
        """Note ``held`` as it is. False for one that cannot be compared, as a sparse tensor or one without memory."""
        import torch

        if held.layout is not torch.strided or held.is_quantized or held.is_nested:
            return False  # torch ends the process when it compares the bytes of a quantized one
        try:
            self._was[id(held)] = held.detach()
            if kind == "buffer":
                self._values[id(held)] = in_host_memory(_row(held.detach())).clone()
        except Exception:
            return False
        return self._moved(held, held) is None

    def _moved(self, now: Any, held: Any) -> bool | None:
        """None when ``now`` is what ``held`` was, True when it only lies elsewhere, False when it is another tensor."""
        if now is None or held is None:
            return None if now is held else False
        old, values = self._was[id(held)], self._values.get(id(held))
        try:
            if (now.dtype, now.shape) != (old.dtype, old.shape):
                return False
            stayed = _place(now) == _place(old)
            if stayed and values is None:
                return None  # a weight, whose values are not looked at
            same = _same(_hosted(now), _hosted(old) if values is None else values.as_strided(old.shape, old.stride()))
        except Exception:  # of a kind that cannot be read this way, which ``old`` is not (_taken)
            return False
        return False if not same else None if stayed else True

    def _found(self) -> list[tuple[int, str, str, bool]]:
        """Each table with an entry that is not as it was: its index, the entry, its name for a person, whether it only moved."""
        found = []
        for index, (path, kind, table, before) in enumerate(self._tables):
            for name in {**before, **table}:
                now, held = table.get(name), before.get(name)
                moved = (None if now is held else False) if kind == "part" else self._moved(now, held)
                if moved is not None:
                    found.append((index, name, f"{kind} {path}{name}", moved))
            if kind == "part" and list(table) != list(before):
                found.append((index, "", f"order of the parts of {path[:-1] or 'the decoder'}", False))
        return found

    @staticmethod
    def _told(found: list[tuple[int, str, str, bool]]) -> Difference | None:
        if not found:
            return None
        *_, name, moved = min(found, key=lambda entry: entry[3])  # the decoder's own changes first
        if moved:
            return Difference(f"the decoder's {name} was moved in memory", "and a split needs it to stay in its place")
        return Difference(f"the decoder changed its own {name}", "so another machine would decode from other values")

    def difference(self) -> Difference | None:
        """The first part, buffer or weight that is not as it was, or None."""
        return self._told(self._found())

    def give_back(self) -> Difference | None:
        """Undo what the decoder changed, leave what was moved, and return the first of them.

        A change that cannot be undone, as of a buffer whose memory is gone, is no error here: a decode goes on.
        """
        import torch

        found = self._found()
        told = self._told(found)
        own = {index for index, *_, moved in found if not moved}
        if told is None or not own:
            return told
        try:
            with torch.inference_mode():  # it can write a tensor that was made in this mode, and any other
                self._undo(own, {(index, name) for index, name, _, moved in found if moved})
        except Exception:
            return told
        return told._replace(given_back=True)

    def _undo(self, own: set[int], moved: set[tuple[int, str]]) -> None:
        for index in own:
            _, kind, table, before = self._tables[index]
            kept = {name: table[name] if (index, name) in moved else held for name, held in before.items()}
            table.clear()
            table.update(kept)
            for name, held in before.items() if kind != "part" else ():
                if held is None or (index, name) in moved:
                    continue
                if _place(held) != _place(self._was[id(held)]):
                    held.data = self._was[id(held)]
                if id(held) in self._values:
                    _row(held).copy_(self._values[id(held)])


@contextmanager
def decoder_kept(model: Any, during: str) -> Iterator[None]:
    """Undo what the block changes in the decoder, and raise ``Changed`` when it is not as the block found it."""
    state, found = DecoderState(model), None
    try:
        yield
    finally:
        found = state.give_back()
    if found is not None:
        raise Changed(f"{found.what} while it decoded {during}, {found.why}")


def decode_here(vae: Any, kind: str, latent: Any) -> Any:
    """What this driver's decoder returns for ``latent``, on the path of a unit up to its last cast.

    ``Changed`` when the decoder does not stay as it was. The next decode starts from what it was before in any case.
    """
    fsm = vae.first_stage_model
    with random_state_kept(vae.device), decoder_kept(fsm, "the test piece"):
        placed = latent.to(vae.device)
        out = type(fsm)._adaptive_decode(fsm, placed) if kind == H3_CHUNK else fsm.decode(placed)
        return pretouched_cpu(out.detach())


def _bytes(output: Any) -> Any:
    import torch

    return output.detach().contiguous().reshape(-1).view(torch.uint8)


def _same(mine: Any, theirs: Any) -> bool:
    import torch

    return bool(torch.equal(_bytes(mine), _bytes(theirs)))


def _short(output: Any) -> str:
    """The start of the output's SHA-256, so that a difference seen once can be compared with a later one."""
    import hashlib

    return hashlib.sha256(_bytes(output).numpy()).hexdigest()[:12]


class Piece:
    """This driver's own decode of the test piece, and the check of each rank against it."""

    def __init__(self, route: Any, kind: str, inputs: Any, expected: Callable[[int], tuple[int | None, ...]]) -> None:
        self.unit = len(inputs)  # one past the plan, so no reply for it can pass for a unit's
        self.record = route.record
        self.seconds: dict[str, float] = route.record.piece_seconds
        self.latent: Any = None
        self.output: Any = None
        self.tiles: dict[str, list[int]] = {}  # MiniMax H3 only: the piece is smaller than a chunk, so it has sizes of its own
        from .vae_decode_route import _interrupt

        started = time.perf_counter()
        try:
            self.latent = noise(inputs[0], expected(0), kind)
            if kind == H3_CHUNK:
                self.tiles[h3_tiles.FIELD] = h3_tiles.tiles_per_call(route.vae.first_stage_model, self.latent, route.vae.device)
            self.output = decode_here(route.vae, kind, self.latent)
        except Changed as exc:
            route.note(str(exc))
        except Exception as exc:
            route.note(f"this driver could not decode the test piece ({_summary(exc)})")
        self._add("driver", time.perf_counter() - started)
        _interrupt()

    def shape(self, _unit: int) -> tuple[int, ...]:
        return tuple(self.output.shape)

    def _add(self, who: str, took: float) -> None:
        self.seconds[who] = self.seconds.get(who, 0.0) + max(0.0, took)

    def first(self, board: UnitBoard, send: Send, ask: Send, wait: Wait, accept: Any, timeout_s: float) -> Send:
        """``send`` for one rank's pump, which has that rank decode the test piece before its first unit."""
        passed = False

        def checked(rank: int, unit: int) -> Any:
            nonlocal passed
            if not passed:
                self._check(board, rank, ask, wait, accept, timeout_s)
                passed = True
            return send(rank, unit)

        return checked

    def _check(self, board: UnitBoard, rank: int, ask: Send, wait: Wait, accept: Any, timeout_s: float) -> None:
        started = time.perf_counter()
        try:
            reply = wait(ask(rank, self.unit), timeout_s)
        except BaseException as exc:
            if board._running(rank):
                board.fail(rank, f"the test piece: {_summary(exc)}")
            raise Unfit from exc
        took = time.perf_counter() - started
        problem = accept.check(reply, self.unit) if isinstance(accept, ReplyCheck) else accept(reply, self.unit)
        if problem is None:
            self._add(str(rank), took - float(reply.get("load_s") or 0.0))
            if not _same(self.output, reply["output"]):
                problem = _DIFFERS.format(theirs=_short(reply["output"]), mine=_short(self.output))
        if problem is not None:
            board.fail(rank, problem, invalidate=not isinstance(problem, PlainDecline))
            if isinstance(accept, ReplyCheck) and not board.closed:
                accept.notify(problem)
        if not board._running(rank):
            raise Unfit
