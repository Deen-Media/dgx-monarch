"""The test piece: one small decode that this driver and each Worker compare first (DESIGN.md section 5.6).

The other checks read code, settings and weights before a split. This one
compares a result. The driver decodes a small latent of fixed noise as it
decodes a unit, each Worker does the same before its first unit, and a Worker
whose output differs in one bit gets no unit. The output is compared as the
decoder returns it, before the cast to the output dtype, and never reaches the
picture.

It cannot show a difference that depends on a unit's shape or values, on free
memory or on the time, or one that begins after it. Every other check
therefore stands without it.
"""
from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from .vae_decode_families import H3_CHUNK
from .vae_decode_schedule import PlainDecline, ReplyCheck, Send, UnitBoard, Wait, _summary

# About one square of 128 pixels and three latent frames, never more than a real unit. LTX's attention
# looks at 7 latents at once, so a side keeps 8 of them.
_PIXELS, _LATENTS, _FRAMES, _SEED = 128, 8, 3, 1093
_DIFFERS = ("its test piece differs from this driver's ({theirs} there, {mine} here), so its units are not used. "
            "Compare ComfyUI, torch, the NVIDIA driver and the start flags on both machines")


class Unfit(Exception):
    """This rank takes no unit. The board already holds the reason."""


def noise(unit: Any, output: tuple[int | None, ...], kind: str) -> Any:
    """Fixed noise for a unit of this shape and dtype, from a generator of its own."""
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
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(unit.dtype)


@contextmanager
def random_state_kept(device: Any) -> Iterator[None]:
    """Give torch's global generators back as they were, so a decoder that draws noise draws the same for a unit."""
    import torch

    with torch.random.fork_rng(devices=[device] if getattr(device, "type", "") == "cuda" else []):
        yield


def decode_here(vae: Any, kind: str, latent: Any) -> Any:
    """What this driver's decoder returns for ``latent``, on the path of a unit up to its last cast."""
    from .vae_decode_plan import pretouched_cpu

    fsm = vae.first_stage_model
    with random_state_kept(vae.device):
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
        from .vae_decode_route import _interrupt

        started = time.perf_counter()
        try:
            self.latent = noise(inputs[0], expected(0), kind)
            self.output = decode_here(route.vae, kind, self.latent)
        except Exception as exc:
            cancelled = getattr(sys.modules.get("comfy.model_management"), "InterruptProcessingException", None)
            if cancelled is not None and isinstance(exc, cancelled):
                raise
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
