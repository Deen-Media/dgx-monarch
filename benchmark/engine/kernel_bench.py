"""Timing, pass marks and byte comparison for the kernel experiments A3 to A6 and A9 to A12.

The guard, the records and the random loads are shared with the Layer Rig
(``guard.py``, ``records.py``, ``loads.py``). This file adds what a kernel
measurement needs: every sample kept, the first call apart, and a mark in the
record and on the screen for each result.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from . import guard, machine, records

GIB = machine.GIB
LEAST_SAMPLES = 20
MISSED = 1


@dataclass(frozen=True)
class Mark:
    """A pass mark: ``value`` must be at most (or, for ``at_least``, at least) ``limit``."""

    name: str
    limit: float
    value: float
    unit: str
    at_least: bool = False

    @property
    def passed(self) -> bool:
        """Whether the value meets the mark; a value that is not a number never does."""
        return self.value >= self.limit if self.at_least else self.value <= self.limit

    def as_dict(self) -> dict[str, Any]:
        """The mark as the record holds it."""
        return {"name": self.name, "limit": self.limit, "value": self.value, "unit": self.unit,
                "rule": "at least" if self.at_least else "at most", "passed": self.passed}


def equal_mark(name: str, equal: bool) -> Mark:
    """A mark for a yes or no question, such as equal bytes."""
    return Mark(name=name, limit=1.0, value=float(equal), unit="1 is yes", at_least=True)


@dataclass(frozen=True)
class Timing:
    """Every sample of one measurement in milliseconds, with the first call kept apart."""

    first_ms: float
    samples_ms: tuple[float, ...]
    started: float

    @property
    def spread(self) -> dict[str, float]:
        """Count, median, worst and best."""
        return records.spread(self.samples_ms)


def same_bytes(first: Tensor, second: Tensor) -> bool:
    """Whether two tensors hold the same bytes; unlike ``==`` this also compares NaN and the sign of 0."""
    if first.dtype != second.dtype or first.shape != second.shape:
        return False
    whole = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[first.element_size()]
    return torch.equal(first.contiguous().view(whole), second.contiguous().view(whole))


def digest(*tensors: Tensor) -> str:
    """SHA-256 over type, shape and bytes of the tensors, in order."""
    running = hashlib.sha256()
    for tensor in tensors:
        running.update(f"{tensor.dtype}{tuple(tensor.shape)}".encode())
        for part in tensor.contiguous().view(-1).split(1 << 26):
            running.update(part.view(torch.uint8).cpu().numpy())
    return running.hexdigest()


@dataclass
class Bench:
    """One experiment in its measuring process: timing and records on top of ``guard.Run``."""

    run: guard.Run
    device: str = "cuda"
    seconds: float = 60.0
    least_samples: int = LEAST_SAMPLES
    missed: list[str] = field(default_factory=list)
    written: int = 0

    def wait(self) -> None:
        """Wait until the GPU has finished everything."""
        if self.device == "cuda":
            torch.cuda.synchronize()

    def wait_for_own_stream(self) -> None:
        """Wait for this thread's stream only, while another stream stays busy."""
        if self.device == "cuda":
            torch.cuda.current_stream().synchronize()

    def clean(self) -> None:
        """Give freed memory back to the machine, so that the next case starts from the same state."""
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def peak(self) -> float:
        """Most GiB that torch held since the last ``clean``."""
        return torch.cuda.max_memory_reserved() / GIB if self.device == "cuda" else 0.0

    def timed(self, work: Callable[[], object], seconds: float | None = None) -> Timing:
        """Call ``work`` once apart (compile and warm-up), then for the set time and at least 20 times."""
        def once() -> float:
            self.wait()
            start = time.perf_counter()
            work()
            self.wait()
            return (time.perf_counter() - start) * 1000.0

        first = once()
        started = time.time()
        samples: list[float] = []
        end = time.monotonic() + (self.seconds if seconds is None else seconds)
        while time.monotonic() < end or len(samples) < self.least_samples:
            samples.append(once())
        return Timing(first_ms=first, samples_ms=tuple(samples), started=started)

    def result(self, case: str, settings: Mapping[str, Any], marks: Sequence[Mark], timing: Timing | None = None,
               started: float | None = None, notes: Mapping[str, Any] | None = None,
               samples: Any = None, remark: str = "", no_verdict: str | None = None) -> None:
        """Write one record and say on the screen whether the case met its marks.

        Without marks the record is for information and its ``passed`` is null. With
        ``no_verdict`` the marks could not be judged, for the reason given. That
        counts as not met, because nothing was shown.
        """
        passed = all(mark.passed for mark in marks) if marks and no_verdict is None else None
        others = machine.gpu_programs() if self.device == "cuda" else ()
        summary: dict[str, Any] = {
            "case": case, "marks": [mark.as_dict() for mark in marks], "passed": passed,
            "no_verdict_because": no_verdict, "torch_peak_gib": self.peak(), "gpu_programs_now": None if others is None else len(others),
            **({"ms": timing.spread} if timing else {}), **dict(notes or {})}
        begun = timing.started if timing else time.time() if started is None else started
        name = f"{self.run.args.experiment}-{''.join(c if c.isalnum() else '-' for c in case)}"
        self.run.record(name, {**records.settings_of(self.run.args), **settings},
                        list(timing.samples_ms) if timing else samples, summary, begun,
                        {"first_call_ms": timing.first_ms} if timing else None)
        self.written += 1
        if passed is False or no_verdict is not None:
            self.missed.append(case)
        word = "NO VERDICT" if no_verdict is not None else {True: "PASS", False: "MISS", None: "INFO"}[passed]
        shown = "; ".join(f"{mark.name} {mark.value:.7g}, {'at least' if mark.at_least else 'at most'} "
                          f"{mark.limit:.7g} {mark.unit}" for mark in marks)
        speed = f" median {timing.spread['median']:.1f} ms, worst {timing.spread['worst']:.1f} ms." if timing else ""
        print(" ".join(part for part in (f"{word} {case}:{speed}", shown, remark, no_verdict) if part), flush=True)


def parser(experiment: str, description: str | None) -> argparse.ArgumentParser:
    """The options every kernel experiment has."""
    made = guard.parser(description)
    made.set_defaults(experiment=experiment)
    made.add_argument("--seconds", type=float, default=60.0, help="length of each measurement (default 60)")
    made.add_argument("--seed", type=int, default=20261231, help="seed of the random numbers")
    return made


def run(module: str, args: argparse.Namespace, argv: Sequence[str] | None, memory: float, minutes: float,
        body: Callable[[Bench], None]) -> int:
    """Run ``body`` under the guard. ``memory`` is in bytes; the limit is twice the planned minutes plus 5.

    Returns 0 if every mark was met, 1 if one was missed, and the guard's own codes
    if the run was refused or ended.
    """
    def measure(given: guard.Run) -> None:
        # Compiled kernels go into the run's own folder: compile time is then real, and nothing is left behind.
        os.environ["TRITON_CACHE_DIR"] = str(given.temp / "triton")
        bench = Bench(run=given, seconds=args.seconds)
        try:
            body(bench)
        finally:
            bench.clean()
        if not bench.written:
            raise SystemExit("the experiment wrote no record")
        if bench.missed:
            print(f"missed: {', '.join(bench.missed)}", flush=True)
            raise SystemExit(MISSED)

    return guard.run(module, args, argv, guard.Need(round(memory), 60.0 * (2 * minutes + 5)), measure)
