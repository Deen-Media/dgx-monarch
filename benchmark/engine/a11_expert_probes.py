"""A11: what the BF16 experts wait for, and what each way to make them quicker can save at most.

"Today's form" is the pass form as A5 timed it first: the first tiles and a sorted copy of the rows.
Every case is compared with it, so the records of all sessions go together.

Session 1, in under ten minutes, one head a piece, the even load. Today's form at 540p runs
first and last; if its two times differ by more than 2 percent the session does not count.

* ``a`` the ``bf16`` form: the products without any unpacking;
* ``b`` the same with two experts behind every tile, so that their weights stay in the cache;
* ``c`` as b, and the last product reads the middle result from the same 4 MiB;
* ``d`` tiles with half the inputs at each step, so that two blocks fit on a unit;
* ``e`` turned INT8 weights widened inside the kernel, from GPU memory and from registered memory,
  which is what the engine's drive slots are made of (the kernel refuses pinned memory);
* ``f`` the 4-bit unpack pass, two experts a launch, always into the same 8 MiB.

Session 2 (``--session 2``) is for the case that d shows nothing: ``g`` runs gate and up with
more made-up inputs, and with one small sum in place of everything after the loop.

Session 3 (``--session 3``) times what the engine runs now: ``h`` is the pass form with the
engine's tiles and rows read by number. Its bytes must be those of today's form.

The numbers of b, c and g are wrong on purpose, and f leaves no result. Their records say so,
carry no mark and no digest, and have PROBE in their names.

A session that was stopped goes on with the cases that are missing: ``--cases`` takes names or
letters, and today's form always runs around them. ``--table`` prints the table of everything in
``--out`` and measures nothing. A table joins the records of one Spark, seed, commit and
``--seconds``, so give a real session an empty folder and change no code before it is finished.
"""
from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from . import kernel_bench as kb
from . import kernel_cases as cases
from . import machine, probe_table, records
from .expert_layer import ON_GPU, Layer, LayerCase, first_form, half_step, stage_times
from .expert_probes import GateUpAlone, HeldQueue, SharedExperts, UnpackGroups
from .expert_runs import check_numbers
from .probe_table import LARGE, MIDDLE, SMALL, TODAY_END, TODAY_START

SECONDS = 10.0
STAGE_RUNS = 3
WARM_RUNS = 2  # before the stages of a layer that is not timed as a whole
SHARED = "every tile uses the same two experts"
WRAPPED = f"{SHARED}, and the last product reads middle results of other rows"
NO_RESULT = "each group of weights overwrites the one before, and nothing is computed with them"
INPUTS = "gate and up alone, with a made-up number of inputs and one head of experts for all eight"
SUMMED = f"{INPUTS}; each block stores one sum in place of its results"


@dataclass(frozen=True)
class Probe:
    """One case. ``wrong`` says why its numbers are no result; None means that they are right."""

    name: str
    session: int | None
    clip: str
    form: str = "fp4-pass"
    kind: str = "layer"
    wrong: str | None = None
    half: bool = False
    by_number: bool = False
    engine: bool = False
    weights_in: str = ON_GPU
    width: int = 512

    def layer_case(self, seed: int) -> LayerCase:
        """The layer setting of a case that runs one."""
        case = LayerCase(self.form, cases.CLIPS[self.clip].tokens, 1, "even", seed, weights_in=self.weights_in)
        if self.engine:
            return case
        case = replace(first_form(case), gathered=not self.by_number)
        return half_step(case) if self.half else case

    @property
    def changed(self) -> bool:
        """Whether its bytes are held against today's form of the same size."""
        return self.half or self.by_number or self.engine or self.weights_in != ON_GPU

    def memory(self) -> float:
        """Bytes while it is set up and run."""
        if self.kind == "unpack":
            return UnpackGroups.planned_bytes()
        if self.kind == "gate-up":
            return GateUpAlone.planned_bytes(self.width, cases.CLIPS[self.clip].tokens)
        held = self.layer_case(0).memory()
        return sum(held.values()) + (held["weights"] if self.weights_in != ON_GPU else 0)

    def seconds(self, seconds: float) -> float:
        """A cautious guess at its whole time: building it, the samples, and the record."""
        rows = cases.CLIPS[self.clip].tokens * 64
        if self.kind == "unpack":
            return 8.0 + (2.5 if self.name == "f-reads" else 1.0) * max(seconds, kb.LEAST_SAMPLES * 0.8)
        once = rows * (9e-8 * self.width / 512 if self.kind == "gate-up" else
                       1.9e-7 if self.weights_in == ON_GPU else 5e-7)
        # At the small size today's form has run already; at others cases d and h run it once more.
        today = 5.0 + rows * 1e-6 + (WARM_RUNS + STAGE_RUNS) * once if (self.half or self.engine) and self.clip != SMALL else 0.0
        return 5.0 + rows * 1e-6 + max(seconds, (kb.LEAST_SAMPLES + STAGE_RUNS + 1) * once) + today


def _table_of_cases() -> dict[str, Probe]:
    """Every case by name, in the order in which a session runs them."""
    made = [Probe(TODAY_START, None, SMALL)]
    both = (SMALL, LARGE)
    made += [Probe(f"a-{clip}", 1, clip, "bf16") for clip in both]
    made += [Probe(f"b-{clip}", 1, clip, "bf16", "shared", SHARED) for clip in both]
    made += [Probe(f"c-{clip}", 1, clip, "bf16", "wrapped", WRAPPED) for clip in both]
    made += [Probe(f"d-{clip}", 1, clip, half=True) for clip in both]
    made += [Probe(f"e-{clip}", 1, clip, "int8-inside") for clip in (SMALL, MIDDLE)]
    made += [Probe(f"e-{clip}-registered", 1, clip, "int8-inside", weights_in="registered") for clip in (SMALL, MIDDLE)]
    made += [Probe(name, 1, SMALL, kind="unpack", wrong=NO_RESULT) for name in ("f-alone", "f-reads")]
    made += [Probe(f"n-{SMALL}", None, SMALL, by_number=True)]
    for clip in both:
        made += [Probe(f"g-{width}-{clip}", 2, clip, "bf16", "gate-up", INPUTS, width=width)
                 for width in (512, 1024, 2048)]
        made += [Probe(f"g-512-sum-{clip}", 2, clip, "bf16", "gate-up", SUMMED)]
    made += [Probe(f"h-{clip}", 3, clip, engine=True) for clip in (SMALL, MIDDLE, LARGE)]
    made += [Probe(TODAY_END, None, SMALL)]
    return {probe.name: probe for probe in made}


PROBES = _table_of_cases()
CHOICES = [name for name in PROBES if name not in (TODAY_START, TODAY_END)]
LETTERS = sorted({name[0] for name in CHOICES if PROBES[name].session is not None})


def chosen(args: argparse.Namespace) -> list[Probe]:
    """The cases of the session, or those named, with today's form around them.

    A letter stands for its cases of every session. A case that belongs to no session is named in full.
    """
    names = [name for name in CHOICES if PROBES[name].session == args.session]
    if args.cases:
        names = [name for name in CHOICES if name in args.cases
                 or (name[0] in args.cases and PROBES[name].session is not None)]
    return [PROBES[name] for name in (TODAY_START, *names, TODAY_END)]


def clock_since(bench: kb.Bench, started: float) -> float | None:
    """The median GPU clock from a moment until now, from the watcher's log; None if it saw none."""
    seen = [row["gpu_mhz"] for row in records.machine_between(bench.run.log, started, time.time())
            if row.get("gpu_mhz")]
    return statistics.median(seen) if seen else None


def write(bench: kb.Bench, probe: Probe, settings: dict[str, Any], timing: kb.Timing, stages: dict[str, float],
          clock: float | None, marks: Sequence[kb.Mark] = (), digest: str | None = None,
          extra: dict[str, Any] | None = None) -> None:
    """One record. A case with wrong numbers gets neither a mark nor a digest, so nothing can pass it on."""
    if probe.wrong is not None and (marks or digest):
        raise ValueError(f"{probe.name} computes wrong numbers on purpose and can neither pass nor have a digest")
    notes: dict[str, Any] = {
        "probe": probe.name, "stages_ms": stages, "clock_mhz": clock,
        "million_cycles": None if clock is None else timing.spread["median"] * clock / 1000.0,
        "wrong_numbers_on_purpose": probe.wrong, "whole_layer": probe.kind not in ("unpack", "gate-up"),
        "extra": extra or {}}
    if probe.wrong is None:
        notes["digest"] = digest
    bench.result(probe.name if probe.wrong is None else f"PROBE {probe.name}",
                 {**settings, "wrong_numbers_on_purpose": probe.wrong}, marks, timing, notes=notes,
                 remark="" if probe.wrong is None else f"WRONG NUMBERS ON PURPOSE, not a result: {probe.wrong}")


@dataclass(frozen=True)
class Today:
    """What a changed case is compared with: the same layer as it is today."""

    digest: str
    stages: dict[str, float]
    clock: float | None


class Session:
    """Runs the cases one after the other and keeps what the later ones are compared with."""

    def __init__(self, bench: kb.Bench, seed: int) -> None:
        self.bench, self.seed = bench, seed
        self.today: dict[LayerCase, Today] = {}
        self.start_ms: float | None = None

    def check(self, probes: Sequence[Probe]) -> None:
        """The numbers of every right form and tile against the plain twin, before any time is taken."""
        wanted = {(case.form, *case.tiles, case.gathered): None for case in
                  (probe.layer_case(self.seed) for probe in probes if probe.wrong is None)}
        for form, gate_up, down, gathered in wanted:
            check_numbers(self.bench, form, gate_up, down, self.seed, gathered)

    def run(self, probe: Probe) -> None:
        """One case."""
        {"layer": self._layer, "shared": self._shared, "wrapped": self._shared, "unpack": self._unpack,
         "gate-up": self._gate_up}[probe.kind](probe)
        self.bench.clean()

    def _stages(self, layer: Layer) -> dict[str, float]:
        """The median of each stage over a few runs."""
        runs = [stage_times(layer) for _ in range(STAGE_RUNS)]
        return {stage: statistics.median(run[stage] for run in runs) for stage in runs[0]}

    def _today(self, case: LayerCase) -> Today:
        """The same layer with the first tiles, sorted copy and weights in GPU memory; run now if it was not yet."""
        usual = first_form(replace(case, weights_in=ON_GPU))
        if usual not in self.today:
            layer = Layer(usual, self.bench.device)
            started = time.time()
            for _ in range(WARM_RUNS):
                layer()
            stages = self._stages(layer)
            clock = clock_since(self.bench, started)
            self.today[usual] = Today(kb.digest(layer.out), stages, clock)
            del layer
            self.bench.clean()
        return self.today[usual]

    def _layer(self, probe: Probe) -> None:
        bench, case = self.bench, probe.layer_case(self.seed)
        layer = Layer(case, bench.device)
        try:
            timing = bench.timed(layer)
            clock = clock_since(bench, timing.started)
            stages = self._stages(layer)  # before the digest, in whose pause the chip would rest
            found = kb.digest(layer.out)
        finally:
            bench.wait()
            layer.close()
        del layer
        bench.clean()
        changed = probe.changed
        today = self._today(case) if changed else Today(found, stages, clock)
        if not changed:
            self.today[case] = today
        same = found == today.digest if changed else None
        extra: dict[str, Any] = {"same_bytes_as_today": same}
        if probe.half or probe.engine:
            extra["today"] = {"stages_ms": today.stages, "clock_mhz": today.clock}
        # Other tiles may round in another order; reading rows or weights from another place may not. The engine's
        # tiles were chosen because they do not.
        marks = [kb.equal_mark("bytes of today's form", bool(same))] if changed and not probe.half else []
        median = timing.spread["median"]
        if probe.name == TODAY_START:
            self.start_ms = median
        elif probe.name == TODAY_END and self.start_ms is not None:
            apart = max(median, self.start_ms) / min(median, self.start_ms) - 1.0
            marks.append(kb.Mark("drift of today's form", 100 * probe_table.DRIFT_LIMIT, 100 * apart, "%"))
        write(bench, probe, case.settings(), timing, stages, clock, marks, found, extra)

    def _shared(self, probe: Probe) -> None:
        case = probe.layer_case(self.seed)
        layer = SharedExperts(case, self.bench.device, wrapped=probe.kind == "wrapped")
        timing = self.bench.timed(layer)
        clock = clock_since(self.bench, timing.started)
        write(self.bench, probe, case.settings(), timing, self._stages(layer), clock)

    def _repeat(self, once: Callable[[], float]) -> kb.Timing:
        """``Bench.timed`` for work that brings its own clock."""
        first, started, samples = once(), time.time(), list[float]()
        end = time.monotonic() + self.bench.seconds
        while time.monotonic() < end or len(samples) < self.bench.least_samples:
            samples.append(once())
        return kb.Timing(first, tuple(samples), started)

    def _unpack(self, probe: Probe) -> None:
        queue = HeldQueue(self.bench.device)
        groups = UnpackGroups(self.seed, self.bench.device, queue)
        groups(True, True)  # compiles the kernel, which the queue cannot hide
        while not groups(True, True).kept_ahead and queue.rounds < 64:
            queue.rounds *= 2
        ahead: list[bool] = []
        queued: list[float] = []

        def once(unpacks: bool, reads: bool) -> float:
            spent = groups(unpacks, reads)
            ahead.append(spent.kept_ahead)
            queued.append(spent.queue_ms)
            return spent.gpu_ms

        between = probe.name == "f-reads"
        alone = self._repeat(lambda: once(False, True)).spread["median"] if between else 0.0
        reading = len(queued)
        with_reads = self._repeat(lambda: once(True, between))
        clock = clock_since(self.bench, with_reads.started)
        # The reads take time of their own, so what they take alone is taken off every sample.
        timing = kb.Timing(with_reads.first_ms - alone, tuple(ms - alone for ms in with_reads.samples_ms),
                           with_reads.started)
        launches = len(groups.unpacks) * (2 if between else 1)
        write(self.bench, probe, {"experts_a_launch": groups.GROUP, "launches": launches,
                                  "bytes_read_after_each": groups.READ_BYTES if between else 0}, timing,
              {"unpack": timing.spread["median"]}, clock,
              extra={"kept_ahead": all(ahead), "reads_alone_ms": alone, "products_that_hold_the_queue": queue.rounds,
                     "cpu_us_to_queue_a_launch": 1000.0 * statistics.median(queued[reading:]) / launches})

    def _gate_up(self, probe: Probe) -> None:
        alone = GateUpAlone(probe.width, cases.CLIPS[probe.clip].tokens, self.seed, self.bench.device,
                            summed="-sum-" in probe.name)
        timing = self.bench.timed(alone)
        clock = clock_since(self.bench, timing.started)
        write(self.bench, probe, {"tokens": cases.CLIPS[probe.clip].tokens, "inputs": probe.width,
                                  "gate_up_tile": alone.tile.label()}, timing,
              {"gate_up": timing.spread["median"]}, clock, extra={"steps": alone.steps, "blocks": alone.blocks()})


def planned(probes: Sequence[Probe], seconds: float) -> tuple[float, float]:
    """Bytes of the largest case with room for the allocator, and minutes for all of them."""
    most = max(probe.memory() for probe in probes)
    return 1.1 * most + 2 * kb.GIB, (30.0 + sum(probe.seconds(seconds) for probe in probes)) / 60.0


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a11", __doc__)
    parser.add_argument("--session", type=int, choices=(1, 2, 3), default=1, help="which cases to run (default 1)")
    parser.add_argument("--cases", nargs="+", choices=[*CHOICES, *LETTERS], metavar="CASE",
                        help=f"only these, by name or letter: {' '.join(CHOICES)}")
    parser.add_argument("--table", action="store_true", help="print the table of the records in --out and stop")
    parser.set_defaults(seconds=SECONDS)
    args = parser.parse_args(argv)
    probes = chosen(args)

    def show() -> None:
        commit = machine.git_state()["commit"]
        rows = probe_table.read_rows(args.out, args.role, args.seed, None if commit is None else str(commit),
                                     args.seconds)
        session = [name for name in CHOICES if PROBES[name].session == args.session]
        print(f"\n{probe_table.report(rows, session)}", flush=True)

    if args.table:
        show()
        return 0

    def body(bench: kb.Bench) -> None:
        session = Session(bench, args.seed)
        session.check(probes)
        for probe in probes:
            session.run(probe)
        show()

    memory, minutes = planned(probes, args.seconds)
    return kb.run("benchmark.engine.a11_expert_probes", args, argv, memory, minutes, body)


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
