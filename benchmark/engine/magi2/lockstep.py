"""Runs many variants of the network through one walk over the weights.

The weights do not fit into memory, and reading them takes longest. So every variant runs the model folder's own
``forward`` on a thread of its own, and the threads take turns. A thread stops when it has read its row for a layer, and
in front of each piece of expert heads, which is one head in the real model. When all of them stand there, the tensors
of the place before are let go, and one after the other runs on. Only one thread works at any moment, so the turns cost
nothing and the order is always the same.

Nothing is shared but the weights, which nobody writes to. Every variant has its own rows, inputs and state.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import torch

from dgx_monarch.engine.link import NoLink
from dgx_monarch.engine.loop import BankSource, FusedExpertHead, Work
from dgx_monarch.engine.loop.work import need_no_lost_row
from dgx_monarch.engine.maths.contract import ExpertBank, MathsSizes, Routed, Row, StreamRecipe, Wanted
from dgx_monarch.engine.maths.plain import PlainMaths, PlainWalk
from dgx_monarch.engine.models.magi2 import network
from dgx_monarch.engine.models.magi2.sheet import Magi2Sheet
from dgx_monarch.engine.models.magi2.unpacked import UnpackedBank
from dgx_monarch.engine.ops import Activation, GroupedRows

from .inputs import Ready

ROWS_AT_ONCE = 4096  # when the size of a state is measured


class Place(NamedTuple):
    """Where a thread stands: with its row for a layer (head None), or in front of a piece of its expert heads."""

    layer: int
    head: int | None = None  # the first one of the piece


class SourceFailed(RuntimeError):
    """The weights could not be read. No variant can go on."""


class _Stopped(BaseException):
    """Ends a thread whose run was given up. Not an Exception, so nothing on the way takes it for a fault."""


class HeldWeights:
    """Reads each tensor once and holds it until every variant has passed the place where it is used."""

    def __init__(self, source: BankSource, device: torch.device) -> None:
        self._source, self._device = source, device
        self._tensors: dict[str, torch.Tensor] = {}
        self._banks: dict[tuple[int, int], FusedExpertHead] = {}
        self._lent: list[AbstractContextManager[ExpertBank]] = []  # one of the source for each head, open while it is used
        self.identity = source.identity
        self.seconds = 0.0  # spent in the source and on the way to the device
        self.reads = 0

    def move_to(self, place: Place) -> None:
        """Let go of what was used before this place. The output heads come after the last layer and join its tensors."""
        self.end_loans()
        if place.head is None:
            self._tensors.clear()

    def end_loans(self) -> None:
        """Give every expert head back to the source."""
        self._banks.clear()
        while self._lent:
            self._lent.pop().__exit__(None, None, None)

    def __getitem__(self, name: str) -> torch.Tensor:
        """Return a tensor that is not part of an expert bank."""
        if name not in self._tensors:
            self._tensors[name] = self._read(lambda: self._source[name].to(self._device))
        return self._tensors[name]

    def bank(self, layer: int, heads: range) -> UnpackedBank:
        """Lend some expert heads of the piece at hand."""
        return UnpackedBank(layer, heads, self._expert_head)

    def _expert_head(self, layer: int, head: int) -> FusedExpertHead:
        if (layer, head) not in self._banks:
            self._banks[layer, head] = self._read(lambda: self._borrow(layer, head))
        return self._banks[layer, head]

    def _borrow(self, layer: int, head: int) -> FusedExpertHead:
        loan = self._source.bank(layer, range(head, head + 1))
        bank = loan.__enter__()
        self._lent.append(loan)
        return FusedExpertHead(*(part.to(self._device) for part in bank.plain(0)))

    def _read(self, get: Callable[[], Any]) -> Any:
        started = time.perf_counter()
        try:
            found = get()
        except Exception as error:
            raise SourceFailed(f"{type(error).__name__}: {error}") from error
        _wait_for(self._device)
        self.seconds += time.perf_counter() - started
        self.reads += 1
        return found


@dataclass
class Outcome:
    """What one variant left behind."""

    answer: torch.Tensor | None = None  # [rows, channels] on the CPU, FP32
    failed: str | None = None
    seconds: float = 0.0  # its own turns, without reading
    sizes: list[list[float]] = field(default_factory=list)  # for each layer, the root mean square of each stream
    loads: dict[int, torch.Tensor] = field(default_factory=dict)  # for each layer, [heads, experts]


Reach = Callable[[Place], None]


class TurnWeights:
    """The held weights for one thread, which waits for its turn in front of each piece of expert heads."""

    def __init__(self, held: HeldWeights, reach: Reach) -> None:
        self._held, self._reach = held, reach
        self.identity = held.identity

    def __getitem__(self, name: str) -> torch.Tensor:
        """Return a tensor that is not part of an expert bank."""
        return self._held[name]

    def bank(self, layer: int, heads: range) -> UnpackedBank:
        """Wait, then lend some expert heads."""
        self._reach(Place(layer, heads.start))
        return self._held.bank(layer, heads)


class TurnMaths(PlainMaths):
    """Plain maths for one thread, which also notes the size of each stream and counts the rows of every expert."""

    def __init__(self, sizes: MathsSizes, reach: Reach, outcome: Outcome) -> None:
        super().__init__(sizes)
        self._shape, self._reach, self._outcome = (sizes.heads, sizes.experts), reach, outcome

    def walk(self, recipe: StreamRecipe, state: torch.Tensor, classes: torch.Tensor, keep_source: bool) -> TurnWalk:
        """Begin a forward pass that waits with its row for each layer."""
        return TurnWalk(super().walk(recipe, state, classes, keep_source), recipe.streams, self._reach, self._outcome)

    def experts(
        self, rows: torch.Tensor, routed: Routed, bank: ExpertBank, layout: str, numbers: Activation
    ) -> GroupedRows:
        """Run the experts and keep the loads that they counted."""
        done = super().experts(rows, routed, bank, layout, numbers)
        loads = self._outcome.loads.setdefault(bank.layer, torch.zeros(self._shape, dtype=torch.int64))
        loads[bank.heads.start : bank.heads.stop] = done.loads.cpu()
        return done


class TurnWalk:
    """A walk that stops with the row for each layer, and notes the state that the layer before left."""

    def __init__(self, walk: PlainWalk, streams: int, reach: Reach, outcome: Outcome) -> None:
        self._walk, self._streams, self._reach, self._outcome = walk, streams, reach, outcome
        self._crossings = 0

    def start(self, wanted: Wanted) -> Row:
        """Read the row of the first layer."""
        row = self._walk.start(wanted)
        self._reach(Place(0))
        return row

    def cross(self, answer: torch.Tensor, wanted: Wanted) -> Row:
        """Write and read. Every second time the next layer begins."""
        row = self._walk.cross(answer, wanted)
        self._crossings += 1
        if self._crossings % 2 == 0:
            self._outcome.sizes.append(stream_sizes(self._walk.state, self._streams))
            self._reach(Place(self._crossings // 2))
        return row

    def finish(self, answer: torch.Tensor) -> torch.Tensor:
        """Write the last answer."""
        state = self._walk.finish(answer)
        self._outcome.sizes.append(stream_sizes(state, self._streams))
        return state


def stream_sizes(state: torch.Tensor, streams: int) -> list[float]:
    """Return the root mean square of each stream over all rows."""
    total = torch.zeros(streams, dtype=torch.float64, device=state.device)
    for block in state.split(ROWS_AT_ONCE):
        total += block.unflatten(1, (streams, -1)).float().square().mean(dim=-1).sum(dim=0)
    return (total / len(state)).sqrt().tolist()


class Walker:
    """One variant on its thread."""

    def __init__(self, ready: Ready, sheet: Magi2Sheet, weights: HeldWeights, device: torch.device) -> None:
        self.ready, self.outcome = ready, Outcome()
        self.at: Place | None = None  # None when it is finished or failed
        self.broken_source: SourceFailed | None = None
        self._sheet, self._weights, self._device = sheet, weights, device
        self._go, self._back = threading.Semaphore(0), threading.Semaphore(0)
        self._stop = False
        self._thread = threading.Thread(target=self._run, name=f"variant-{ready.variant.name}", daemon=True)

    def start(self) -> None:
        """Run until the row for the first layer is there."""
        self._turn(self._thread.start)

    def go_on(self) -> None:
        """Run up to the next place."""
        self._turn(self._go.release)

    def stop(self) -> None:
        """End the thread where it stands."""
        self._stop = True
        self._go.release()
        if self._thread.ident is not None:
            self._thread.join()

    def _turn(self, begin: Callable[[], None]) -> None:
        started, reading = time.perf_counter(), self._weights.seconds
        begin()
        self._back.acquire()
        self.outcome.seconds += time.perf_counter() - started - (self._weights.seconds - reading)

    def _reach(self, place: Place) -> None:
        _wait_for(self._device)
        self.at = place
        self._back.release()
        self._go.acquire()
        if self._stop:
            raise _Stopped

    def _run(self) -> None:
        try:
            self.outcome.answer = self._forward()
        except _Stopped:
            pass
        except SourceFailed as error:
            self.broken_source = error
        except Exception as error:  # one variant may explode; the others go on
            self.outcome.failed = f"{type(error).__name__}: {error}"
        self.at = None
        self._back.release()

    def _forward(self) -> torch.Tensor:
        ready, device, sheet = self.ready, self._device, self._sheet
        work = Work(NoLink(), (len(ready.features),), (sheet.expert_heads,), sheet.piece_heads, lambda: False)
        maths = TurnMaths(work.sizes(sheet.experts, sheet.expert_width, sheet.expert_hidden), self._reach, self.outcome)
        with torch.inference_mode():  # it holds for one thread only
            answer = network.forward(
                sheet, TurnWeights(self._weights, self._reach), maths, work, ready.rows.to(device),
                ready.features.to(device), ready.text.to(device), ready.times.to(device), ready.choices).cpu()
        need_no_lost_row(work.counts(), 1)
        return answer


AfterLayer = Callable[[int, Sequence[Walker], float], None]


def walk(
    runs: Sequence[Ready], sheet: Magi2Sheet, source: BankSource, device: torch.device, after_layer: AfterLayer
) -> tuple[list[Outcome], HeldWeights]:
    """Run every variant once. ``after_layer`` gets the layer, the walkers and the seconds that reading it took."""
    weights = HeldWeights(source, device)
    walkers = [Walker(ready, sheet, weights, device) for ready in runs]
    try:
        _take_turns(walkers, weights, after_layer)
    finally:
        for walker in walkers:
            walker.stop()
        weights.end_loans()
    return [walker.outcome for walker in walkers], weights


def _take_turns(walkers: Sequence[Walker], weights: HeldWeights, after_layer: AfterLayer) -> None:
    read_before = 0.0
    before: Place | None = None
    moves = [walker.start for walker in walkers]
    while moves:
        for move in moves:
            move()
        if broken := next((walker.broken_source for walker in walkers if walker.broken_source), None):
            raise broken
        standing = [walker for walker in walkers if walker.at is not None]
        places = {walker.at for walker in standing}
        if len(places) > 1:
            raise RuntimeError(f"the variants stand at different places: {sorted(map(str, places))}")
        place = places.pop() if places else None
        if before is not None and (place is None or place.layer != before.layer):
            after_layer(before.layer, walkers, weights.seconds - read_before)
            read_before = weights.seconds
        if place is not None:
            weights.move_to(place)
            before = place
        moves = [walker.go_on for walker in standing]


def _wait_for(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
