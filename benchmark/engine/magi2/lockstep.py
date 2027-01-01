"""Runs many variants of the network through one walk over the weights.

The weights do not fit into memory, and reading them takes longest. So every variant runs the model folder's own
``forward`` on a thread of its own, and the threads take turns. A thread stops in front of each layer and in front of
each piece of expert heads, which is one head in the real model. When all of them stand there, the tensors of the place before are let go, and one after the other
runs on. Only one thread works at any moment, so the turns cost nothing and the order is always the same.

Nothing is shared but the weights, which nobody writes to. Every variant has its own rows, inputs and state.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple
from unittest import mock

import torch

from dgx_monarch.engine.link import NoLink
from dgx_monarch.engine.loop import FusedExpertHead, FusedWeightSource, Work
from dgx_monarch.engine.models.magi2 import network
from dgx_monarch.engine.models.magi2.sheet import Magi2Sheet
from dgx_monarch.engine.models.magi2.sublayers import Pass, Sublayer
from dgx_monarch.engine.ops import GroupedRows

from .inputs import Ready

ROWS_AT_ONCE = 4096  # when the size of a state is measured
LAST_PART = "mhc_mlp"


class Place(NamedTuple):
    """Where a thread stands: in front of a layer (head None), or in front of a piece of its expert heads."""

    layer: int
    head: int | None = None  # the first one of the piece


class SourceFailed(RuntimeError):
    """The weights could not be read. No variant can go on."""


class _Stopped(BaseException):
    """Ends a thread whose run was given up. Not an Exception, so nothing on the way takes it for a fault."""


class HeldWeights:
    """Reads each tensor once and holds it until every variant has passed the place where it is used."""

    def __init__(self, source: FusedWeightSource, device: torch.device) -> None:
        self._source, self._device = source, device
        self._tensors: dict[str, torch.Tensor] = {}
        self._banks: dict[tuple[int, int], FusedExpertHead] = {}
        self.identity = source.identity
        self.seconds = 0.0  # spent in the source and on the way to the device
        self.reads = 0

    def move_to(self, place: Place) -> None:
        """Let go of what was used before this place. The output heads come after the last layer and join its tensors."""
        self._banks.clear()
        if place.head is None:
            self._tensors.clear()

    def __getitem__(self, name: str) -> torch.Tensor:
        """Return a tensor that is not part of an expert bank."""
        if name not in self._tensors:
            self._tensors[name] = self._read(lambda: self._source[name].to(self._device))
        return self._tensors[name]

    def fused_expert_head(self, layer: int, head: int) -> FusedExpertHead:
        """Return the bank of one expert head of the piece at hand."""
        if (layer, head) not in self._banks:
            self._banks[layer, head] = self._read(lambda: FusedExpertHead(
                *(part.to(self._device) for part in self._source.fused_expert_head(layer, head))))
        return self._banks[layer, head]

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


class TurnWork(Work):
    """The services of one process, which also wait for the thread's turn and count the rows of every expert."""

    def __init__(self, rows: int, sheet: Magi2Sheet, reach: Callable[[Place], None], outcome: Outcome) -> None:
        super().__init__(NoLink(), (rows,), (sheet.expert_heads,), sheet.piece_heads, lambda: False)
        self._sheet, self._reach, self._outcome = sheet, reach, outcome
        self._at = -1

    def next_layer(self) -> None:
        """Wait in front of the layer."""
        self._at += 1
        self._reach(Place(self._at))
        super().next_layer()

    def expert_pieces(self, rows: torch.Tensor, piece: Callable[[range, torch.Tensor], GroupedRows]) -> torch.Tensor:
        """Wait in front of each piece, and keep the loads that it counted."""
        loads = torch.zeros((self._sheet.expert_heads, self._sheet.experts), dtype=torch.int64)
        self._outcome.loads[self._at] = loads

        def in_turn(heads: range, here: torch.Tensor) -> GroupedRows:
            self._reach(Place(self._at, heads.start))
            done = piece(heads, here)
            loads[heads.start : heads.stop] = done.loads.cpu()
            return done

        return super().expert_pieces(rows, in_turn)

    def saw(self, here: Pass, state: torch.Tensor) -> None:
        """Note the size of each stream after a layer."""
        total = torch.zeros(here.sheet.streams, dtype=torch.float64, device=state.device)
        for block in state.split(ROWS_AT_ONCE):
            total += block.unflatten(1, (here.sheet.streams, here.sheet.width)).float().square().mean(dim=-1).sum(dim=0)
        self._outcome.sizes.append((total / len(state)).sqrt().tolist())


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
        """Run up to the first layer."""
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
        ready, device = self.ready, self._device
        work = TurnWork(len(ready.features), self._sheet, self._reach, self.outcome)
        with torch.inference_mode():  # it holds for one thread only
            return network.forward(
                self._sheet, self._weights, work, ready.rows.to(device), ready.features.to(device), ready.text.to(device),
                ready.times.to(device), ready.choices).cpu()


AfterLayer = Callable[[int, Sequence[Walker], float], None]


def walk(
    runs: Sequence[Ready], sheet: Magi2Sheet, source: FusedWeightSource, device: torch.device, after_layer: AfterLayer
) -> tuple[list[Outcome], HeldWeights]:
    """Run every variant once. ``after_layer`` gets the layer, the walkers and the seconds that reading it took."""
    weights = HeldWeights(source, device)
    walkers = [Walker(ready, sheet, weights, device) for ready in runs]
    plain = network.connect

    def watched(here: Pass, layer: int, part: str, state: torch.Tensor, sublayer: Sublayer) -> torch.Tensor:
        new = plain(here, layer, part, state, sublayer)
        if part == LAST_PART and isinstance(here.work, TurnWork):
            here.work.saw(here, new)
        return new

    try:
        # ``forward`` shows its state to nobody. Its own connect still does all the work; this only looks at the result.
        with mock.patch.object(network, "connect", watched):
            _take_turns(walkers, weights, after_layer)
    finally:
        for walker in walkers:
            walker.stop()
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
