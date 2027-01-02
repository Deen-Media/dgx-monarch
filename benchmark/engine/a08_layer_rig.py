"""A8, the Layer Rig: seconds per step with everything at work, beside the table of stage 1.

Loops one step's worth of full-size layers with real reading, real cable traffic,
uneven experts and every buffer allocated. The first step is warm-up and is told
apart. --lanes switches the drive and the cable off, to price shared memory.

    python -m benchmark.engine.a08_layer_rig --role head --file FILE --out DIR --backend BEST \\
        --world 2 --rank 0 --address ADDRESS
"""
from __future__ import annotations

import os
import statistics
import time
from collections.abc import Sequence
from typing import Any

from . import guard, machine, records
from .arguments import add_drive_arguments, add_link_arguments, check_link_arguments, group_options, open_link
from .shapes import (
    GIB,
    LIMIT,
    SHAPES,
    WAITING,
    RigShape,
    clip_seconds,
    file_facts,
    half_of,
    result_table,
    trial_file,
)

LANES = {"all": (True, True), "maths+drive": (True, False), "maths+cable": (False, True), "maths": (False, False)}
TABLE_SHAPE = "720p6s-high"
BF16_EXPERTS = ("experts-bf16-inside", "experts-bf16-pass", "experts-bf16-groups")


def may_be_judged(args: Any) -> str | None:
    """Return why a run says nothing about the stage 1 table, or None if it does."""
    if args.shape != TABLE_SHAPE or args.tokens is not None:
        return f"the table is for {TABLE_SHAPE}"
    if args.lanes != "all" or args.world != 2:
        return "the table needs two Sparks with every lane on"
    if args.layers:
        return "the step was shortened"
    if args.load != "uneven" or args.resident is not None or args.slots is not None:
        return "the load or the memory plan was changed"
    if args.attention != "attention-bf16" or args.experts not in BF16_EXPERTS:
        return "the table is for BF16 maths with the engine's own kernels"
    if not args.streams.startswith("streams-"):
        return "the streams were not passed by a kernel of the engine"
    return None


def held_back(power: dict[str, Any]) -> str | None:
    """Return why the times of a run do not count, if its GPU was busy and got little power, or None."""
    if not power["held_back"]:
        return None
    return (f"the run was held back, its GPU took under {records.HELD_BACK_W:.0f} W while it was busy, "
            "and its times do not count")


def summarize(steps: Sequence[dict[str, Any]], most_used: int | None) -> dict[str, Any]:
    """Return medians of the measured steps and of their parts."""
    seconds = [step["seconds"] for step in steps]
    names = sorted({name for step in steps for name in step["parts"]})
    return {
        "step_s": statistics.median(seconds), "slowest_step_s": max(seconds), "steps": len(steps),
        "clip_s": clip_seconds(statistics.median(seconds)),
        "parts_s": {name: statistics.median(step["parts"].get(name, 0.0) for step in steps) for name in names},
        "gpu_waited_for_reads_s": statistics.median(step["parts"].get(WAITING, 0.0) for step in steps),
        "host_waited_for_reads_s": statistics.median(step["host_waited_for_reads"] for step in steps),
        "most_memory_used": most_used, "under_the_memory_limit": None if most_used is None else most_used <= LIMIT,
    }


def measure(run: guard.Run) -> None:
    """Run steps until the time is over on both Sparks, then write one record."""
    # Compiled kernels go into the run's own folder, so the warm-up is honest and nothing stays behind.
    os.environ["TRITON_CACHE_DIR"] = str(run.temp / "triton")
    import torch

    from dgx_monarch.engine.kernels.expert_groups import Grouping
    from dgx_monarch.engine.weights.reader import DirectFile, make_backend

    from .kernel_table import kernel_table, pick, regrouped
    from .rig import LayerRig, NoCable, RigSetting

    args, shape = run.args, _shape(run.args)
    drive, cable = LANES[args.lanes]
    table = kernel_table(args.table)
    experts = pick(table, args.experts, "experts")
    if args.groups is not None:
        experts = regrouped(experts, Grouping(args.groups[0], args.groups[1], args.buffers))
    setting = RigSetting(pick(table, args.attention, "attention"), experts, pick(table, args.streams, "streams"),
                         args.load, args.heads_per_piece, args.memory, drive)
    started, steps, rig = time.time(), [], None
    backend = make_backend(args.backend, args.chunk_mib << 20)
    link = open_link(args) if cable else None
    try:
        with DirectFile(args.file) as file:
            facts, trial = (file_facts(file.nbytes, shape.layer_bytes),
                            trial_file(file.nbytes, shape, machine.memory()["MemTotal"]))
            try:
                rig = LayerRig(shape, setting, link or NoCable(args.rank), file, backend, layers=args.layers)
                print(f"everything is allocated after {time.time() - started:.0f} s", flush=True)
                if link is not None:
                    link.meet("everything is allocated")
                warm_up = rig.step()
                print(f"warm-up step: {warm_up['seconds']:.1f} s", flush=True)
                measured_from, end = time.time(), time.monotonic() + args.seconds
                going = True
                while going:
                    steps.append(rig.step())
                    print(_line(len(steps), steps[-1]), flush=True)
                    rig.raise_error()  # before both Sparks agree to end, so that neither judges a step beside a dead drive
                    going = not rig.link.most(int(time.monotonic() >= end))
                reads = rig.reads()
            finally:
                if rig is not None:
                    rig.close()
        summary = summarize(steps, _most_used(run, measured_from))
        summary["gpu_memory_reserved"] = torch.cuda.max_memory_reserved()
        summary["dense_flop"], summary["cable_bytes"] = shape.dense_flop(args.rank), shape.cable_bytes(args.rank)
        power = records.power_while_busy(records.machine_between(run.log, measured_from, time.time()))
        reason = held_back(power) or may_be_judged(args) or trial
        summary["power"], summary["not_judged_because"] = power, reason
        cards = {part: getattr(setting, part).card.to_json() for part in ("attention", "experts", "streams")}
        run.record("a08-layer-rig", {**records.settings_of(args), "shape_sizes": vars(shape), "cards": cards, **facts},
                   {"steps": steps, "reads": [vars(read) for read in reads]}, summary, measured_from, warm_up)
        _show(summary, reason, args.shape == TABLE_SHAPE and args.tokens is None)
    finally:
        backend.close()
        if link is not None:
            link.close()


def _shape(args: Any) -> RigShape:
    """The shape with what the arguments change. Another token count is cut near its half."""
    own = {} if args.tokens is None else {"name": f"{args.tokens}-tokens", "tokens": args.tokens,
                                          "first_rows": half_of(args.tokens)}
    return SHAPES[args.shape].with_changes(slots=args.slots, resident=args.resident, **own)


def _most_used(run: guard.Run, started: float) -> int | None:
    seen = [row["available"] for row in records.machine_between(run.log, started, time.time())
            if row["available"] is not None]
    return machine.memory()["MemTotal"] - min(seen) if seen else None


def _line(number: int, step: dict[str, Any]) -> str:
    parts = "  ".join(f"{name} {seconds:.1f}" for name, seconds in sorted(step["parts"].items()))
    return f"step {number}: {step['seconds']:.1f} s   {parts}"


def _show(summary: dict[str, Any], reason: str | None, table: bool) -> None:
    if summary["most_memory_used"] is not None:
        held = "under" if summary["under_the_memory_limit"] else "OVER"
        print(f"most memory in use: {summary['most_memory_used'] / GIB:.1f} GiB, {held} the limit of {LIMIT / GIB:.0f}")
    print(f"the GPU waited for reads: {summary['gpu_waited_for_reads_s']:.1f} s of each step")
    power = summary["power"]
    if power["held_back"]:
        print(f"HELD BACK: {power['median_busy_w']:.0f} W while busy. The times of this run do not count; run it again.")
        print(f"measured: {summary['step_s']:.1f} s per step")
    else:
        if power["median_busy_w"] is None:
            print("power while busy: unknown, so nobody can say whether this Spark was held back")
        else:
            low = power["samples_under_the_limit"]
            print(f"power while busy: {power['median_busy_w']:.0f} W"
                  + (f", but under {records.HELD_BACK_W:.0f} W in {low} of {power['busy_samples']} busy samples" if low else ""))
        print(result_table(summary["step_s"]) if table else
              f"measured: {summary['step_s']:.1f} s per step; the plan has no mark for this size")
    if reason is not None:
        print(f"  No verdict: {reason}.")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments and run under the guard."""
    parser = guard.parser(__doc__)
    add_drive_arguments(parser)
    add_link_arguments(parser, world=1)
    parser.add_argument("--shape", choices=sorted(SHAPES), default=TABLE_SHAPE)
    parser.add_argument("--tokens", type=int, help="another token count with the weights and memory of --shape")
    parser.add_argument("--lanes", choices=sorted(LANES), default="all")
    parser.add_argument("--attention", default="attention-bf16", help="name on the kernel's card")
    parser.add_argument("--experts", default="experts-bf16-inside", help="name on the kernel's card")
    parser.add_argument("--streams", default="streams-again", help="name on the kernel's card")
    group_options(parser)
    parser.add_argument("--table", action="append", help="module:name of a table with more kernels; may be repeated")
    parser.add_argument("--load", choices=("even", "uneven"), default="uneven")
    parser.add_argument("--heads-per-piece", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--slots", type=int, help="read slots, if not the shape's own number")
    parser.add_argument("--resident", type=int, help="expert layers that stay in memory, if not the shape's own number")
    parser.add_argument("--layers", type=int, help="run only the first layers of a step, for a short trial")
    parser.add_argument("--seconds", type=float, default=1800.0, help="length of the measurement")
    parser.add_argument("--longest-step", type=float, default=900.0, help="allowance for one step in the time limit")
    args = parser.parse_args(argv)
    check_link_arguments(parser, args)
    if args.groups is not None and not args.experts.endswith("-groups"):
        parser.error("--groups is for an expert kernel whose name ends in -groups")
    if args.world == 1 and LANES[args.lanes][1]:
        parser.error("one Spark has no cable lane; use --lanes maths+drive or --lanes maths")
    # Warm-up, the step that is running when the time is over, and filling the memory.
    limit = args.seconds + 2 * args.longest_step + 600
    memory = _shape(args).planned_memory(args.heads_per_piece)
    return guard.run("benchmark.engine.a08_layer_rig", args, argv, guard.Need(memory, limit), measure)


if __name__ == "__main__":
    raise SystemExit(main())
