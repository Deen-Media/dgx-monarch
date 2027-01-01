"""A12: experts unpacked a few at a time into a small buffer, against the unpacking of a whole head.

"Today's form" is the engine's form for the weights: its tiles, rows read by number, and for 4-bit
weights a pass over a whole head first. Each set of cases starts and ends with it, and if those two
times differ by more than 2 percent the set has no verdict. Every case must give the bytes of the
same form without groups. One head a piece and the even load.

Session 1, 540p with 4-bit weights: 1, 2 and 4 experts at a time for gate and up with 2, 4 and 8
for down, each with one and with two buffers. A pair of sizes is one case, because the two are used in
different stages, which are timed apart.

Session 2 (``--session 2``): the best sizes at 540p and at the three larger sizes. They come from the
records of session 1 in ``--out``, each size from its own stage, or from ``--groups`` and ``--buffers``.

Session 3 (``--session 3``): the same sizes with INT8 weights at 720p, turned back to BF16 or copied as
they are, and at 540p with packed weights in registered and in pinned memory. Today's form for INT8 reads
the weights in place and turns the inputs. Pinned memory comes last, because torch keeps it.

Each record also has the time the CPU needs to queue a layer. ``--table`` prints the table of everything
in ``--out`` and measures nothing. Give a session an empty folder, sessions 1 and 2 the same one.
"""
from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from dgx_monarch.engine.kernels.expert_groups import Grouping

from . import group_table, machine, probe_table
from . import kernel_bench as kb
from . import kernel_cases as cases
from .a11_expert_probes import clock_since
from .arguments import group_options
from .expert_layer import ON_GPU, Layer, LayerCase, stage_times
from .expert_runs import check_numbers, grouping_of, queueing, with_plan_router
from .group_table import END, START

SECONDS = 10.0
STAGE_RUNS = 3
SIZES = ((1, 2), (2, 4), (4, 8))
CLIPS = ("540p", "540p-25fps", "720p6s", "720p-25fps")
INT8_CLIPS = ("720p6s", "720p-25fps")


@dataclass(frozen=True)
class Case:
    """One timed case. Cases with the same ``group`` are compared with each other."""

    name: str
    group: str
    clip: str
    form: str = "fp4-pass"
    groups: Grouping | None = None
    weights_in: str = ON_GPU

    def layer_case(self, seed: int) -> LayerCase:
        """The layer setting: the engine's tiles and rows by number."""
        return LayerCase(self.form, cases.CLIPS[self.clip].tokens, 1, "even", seed, weights_in=self.weights_in,
                         groups=self.groups)

    def memory(self) -> float:
        """Bytes while it is set up and run. Weights are made in GPU memory before they go to a slot."""
        held = self.layer_case(0).memory()
        return sum(held.values()) + (held["weights"] if self.weights_in != ON_GPU else 0)

    def seconds(self, seconds: float) -> float:
        """A cautious guess at its whole time: building it, the samples, the stages, the queue and the record."""
        rows = cases.CLIPS[self.clip].tokens * 64
        once = rows * 1.9e-7
        return 7.0 + rows * 1e-6 + max(seconds, kb.LEAST_SAMPLES * once) + (STAGE_RUNS + 1) * once


def around(group: str, clip: str, form: str, *made: Case) -> list[Case]:
    """Cases with today's form before and after them."""
    return [Case(f"{group} {START}", group, clip, form), *made, Case(f"{group} {END}", group, clip, form)]


def label(groups: Grouping) -> str:
    """The name of a choice: experts for gate and up, experts for down, buffers."""
    return f"groups-{groups.gate_up}-{groups.down}-x{groups.buffers}"


def session_cases(session: int, best: Grouping | None) -> list[Case]:
    """The cases of a session in their order. Sessions 2 and 3 need the best sizes."""
    if session == 1:
        made = [Grouping(gate_up, down, buffers) for buffers in (1, 2) for gate_up, down in SIZES]
        return around("540p", "540p", "fp4-pass", *(Case(f"540p {label(one)}", "540p", "540p", groups=one)
                                                    for one in made))
    if best is None:
        raise ValueError("no best sizes: run session 1 into the same folder first, or give --groups and --buffers")
    name = label(best)
    found: list[Case] = []
    if session == 2:
        for clip in CLIPS:
            group = f"{clip} best"
            found += around(group, clip, "fp4-pass", Case(f"{group} {name}", group, clip, groups=best))
        return found
    for clip in INT8_CLIPS:
        group = f"{clip} int8"
        found += around(group, clip, "int8-inside", *(
            Case(f"{group} {way} {name}", group, clip, form, best)
            for way, form in (("turned back", "int8-pass"), ("copied", "int8-inside"))))
    group = "540p slots"
    return found + around(group, "540p", "fp4-pass", *(
        Case(f"{group} {memory} {name}", group, "540p", groups=best, weights_in=memory)
        for memory in ("registered", "pinned")))


class Session:
    """Runs the cases and holds each against the bytes of its form without groups."""

    def __init__(self, bench: kb.Bench, seed: int) -> None:
        self.bench, self.seed = bench, seed
        self.digests: dict[LayerCase, str] = {}
        self.start_ms: dict[str, float] = {}

    def check(self, chosen: Sequence[Case]) -> None:
        """The numbers of every form and grouping against the plain twin, before any time is taken."""
        wanted = {(case.form, *case.tiles, case.gathered, case.groups): None
                  for case in (one.layer_case(self.seed) for one in chosen)}
        for form, gate_up, down, gathered, groups in wanted:
            check_numbers(self.bench, form, gate_up, down, self.seed, gathered, groups)

    def whole_digest(self, case: LayerCase) -> str:
        """The digest of the same form without groups and from GPU memory; run now if no case has run it yet."""
        usual = replace(case, groups=None, weights_in=ON_GPU)
        if usual not in self.digests:
            layer = Layer(usual, self.bench.device)
            layer()
            self.digests[usual] = kb.digest(layer.out)
            del layer
            self.bench.clean()
        return self.digests[usual]

    def run(self, one: Case) -> None:
        """One case: its time, its stages, the CPU's share, and its bytes."""
        bench, case = self.bench, one.layer_case(self.seed)
        layer = Layer(case, bench.device)
        try:
            timing = bench.timed(layer)
            clock = clock_since(bench, timing.started)
            runs = [stage_times(layer) for _ in range(STAGE_RUNS)]
            queued = queueing(layer, bench.device)
            layer()  # the whole layer again, since the measurement of the queue ran one head only
            found = kb.digest(layer.out)
        finally:
            bench.wait()
            layer.close()
        del layer
        bench.clean()
        stages = {stage: statistics.median(run[stage] for run in runs) for stage in runs[0]}
        median, marks, same = timing.spread["median"], [], None
        if case.groups is None:
            # The first run has nothing to be held against, so it gets no mark that could only pass.
            if case in self.digests:
                same = None if self.digests[case] == found else False
                marks.append(kb.equal_mark("the same bytes as before", same is None))
            self.digests.setdefault(case, found)
        else:
            same = found == self.whole_digest(case)
            marks.append(kb.equal_mark("bytes of the form without groups", same))
        if one.name.endswith(START):
            self.start_ms[one.group] = median
        elif one.name.endswith(END) and one.group in self.start_ms:
            start = self.start_ms[one.group]
            marks.append(kb.Mark("drift of today's form", 100 * probe_table.DRIFT_LIMIT,
                                 100 * (max(median, start) / min(median, start) - 1.0), "%"))
        notes: dict[str, Any] = {
            "probe": one.name, "stages_ms": stages, "clock_mhz": clock, "wrong_numbers_on_purpose": None,
            "whole_layer": True, "digest": found,
            "extra": {"set": one.group, "same_bytes": same, "queueing": queued,
                      "ms_with_the_plans_router": with_plan_router(median, stages["route"], case.rows),
                      "groups": None if case.groups is None else vars(case.groups)}}
        bench.result(one.name, case.settings(), marks, timing, notes=notes,
                     remark=f"the CPU queues a layer in {queued['cpu_ms_a_layer']:.1f} ms")
        bench.clean()


def planned(chosen: Sequence[Case], seconds: float) -> tuple[float, float]:
    """Bytes at the fullest moment with room for the allocator, and minutes for all cases.

    Torch keeps pinned memory after its last use, so that stays on top of every later case.
    """
    most = kept = 0.0
    for one in chosen:
        most = max(most, 1.1 * one.memory() + kept)
        if one.weights_in == "pinned":
            kept = max(kept, one.layer_case(0).memory()["weights"])
    forms = {one.form for one in chosen} - {one.form for one in chosen if one.groups is None}
    extra = 15.0 * len(forms) * len(INT8_CLIPS)  # a form that is run without groups only for its bytes
    spent = 30.0 + extra + sum(one.seconds(seconds) for one in chosen)
    return most + 2 * kb.GIB, spent / 60.0


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a12", __doc__)
    parser.add_argument("--session", type=int, choices=(1, 2, 3), default=1, help="which cases to run (default 1)")
    parser.add_argument("--table", action="store_true", help="print the table of the records in --out and stop")
    group_options(parser)
    parser.set_defaults(seconds=SECONDS)
    args = parser.parse_args(argv)

    def rows() -> list[probe_table.Row]:
        commit = machine.git_state()["commit"]
        return probe_table.read_rows(args.out, args.role, args.seed, None if commit is None else str(commit),
                                     args.seconds, "a12")

    best = grouping_of(args)
    if best is None and (args.session > 1 or args.table):
        sizes = group_table.best_sizes(group_table.sets(rows()).get("540p", []))
        best = None if sizes is None else Grouping(*sizes)
    if args.table:
        wanted = session_cases(args.session, best) if args.session == 1 or best else []
        print(group_table.report(rows(), [one.name for one in wanted]), flush=True)
        return 0
    try:
        chosen = session_cases(args.session, best)
    except ValueError as error:
        parser.error(str(error))

    def body(bench: kb.Bench) -> None:
        session = Session(bench, args.seed)
        session.check(chosen)
        for one in chosen:
            session.run(one)
        print(f"\n{group_table.report(rows(), [one.name for one in chosen])}", flush=True)

    memory, minutes = planned(chosen, args.seconds)
    return kb.run("benchmark.engine.a12_expert_groups", args, argv, memory, minutes, body)


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
