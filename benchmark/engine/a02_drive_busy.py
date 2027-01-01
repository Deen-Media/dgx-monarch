"""A2: does the drive keep its speed while the GPU and the cable work, and when it is warm?

First the drive alone, then half an hour with a BF16 product loop on the GPU and,
with two Sparks, a gather loop on the cable. The whole test file is read again and
again. The watcher logs the temperatures of chip and drive every two seconds.

    python -m benchmark.engine.a02_drive_busy --role head --file FILE --out DIR --backend BEST
"""
from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from typing import Any

from . import guard, machine, records
from .a01_drive import judge, rate_of
from .arguments import add_drive_arguments, add_link_arguments, check_link_arguments, open_link
from .shapes import SHAPES, file_facts, trial_file

MOST_FALL = 10.0  # percent


def minute_rates(samples: Sequence[Any], minute_s: float = 60.0) -> list[float]:
    """Return GB/s for each whole minute, by the time at which the layers were complete."""
    if len(samples) < 2:
        return []
    begin: float = samples[0].ended_at
    sums: dict[int, int] = {}
    for sample in samples[1:]:
        place = int((sample.ended_at - begin) // minute_s)
        sums[place] = sums.get(place, 0) + sample.nbytes
    whole = int((samples[-1].ended_at - begin) // minute_s)
    return [sums.get(place, 0) / minute_s / 1e9 for place in range(whole)]


def no_verdict(cable_busy: bool, trial: str | None, idle: str | None = None) -> str | None:
    """Return why a run cannot pass or fail, or None. The plan asks for a GPU and a cable that work all the time."""
    reasons = ([] if cable_busy else ["the cable was not busy, which needs two Sparks"]) + [
        reason for reason in (trial, idle) if reason]
    return " and ".join(reasons) or None


def compare(alone: float, minutes: Sequence[float], unjudged: str | None = None) -> dict[str, Any]:
    """Compare the busy minutes with the drive alone.

    Neither the last third of them nor the worst single one may be more than 10 percent slower.
    """
    found: dict[str, Any] = {"alone_gb_per_s": alone, "passed": None}
    if not minutes:
        return {**found, "judgement": "no verdict, the busy phase has no whole minute"}
    size = max(1, len(minutes) // 3)
    thirds = [statistics.median(minutes[start:start + size]) for start in (0, (len(minutes) - size) // 2,
                                                                          len(minutes) - size)]
    sustained, worst = thirds[-1], min(minutes)
    fall, worst_fall = (100 * (1 - rate / alone) for rate in (sustained, worst))
    told = (f"sustained {sustained:.2f} GB/s, {fall:.0f} percent under the drive alone; "
            f"worst minute {worst:.2f} GB/s, {worst_fall:.0f} percent under it")
    found.update(sustained_gb_per_s=sustained, worst_minute_gb_per_s=worst, fall_percent=fall,
                 worst_minute_fall_percent=worst_fall, thirds_gb_per_s=thirds)
    if unjudged is not None:
        return {**found, "judgement": f"no verdict, {unjudged}: {told}"}
    passed = max(fall, worst_fall) <= MOST_FALL
    word = judge(sustained) if passed else f"fell by more than {MOST_FALL:.0f} percent, plan with {sustained:.2f} GB/s"
    return {**found, "passed": passed, "judgement": f"{word}: {told}"}


def _wait(seconds: float, lanes: Sequence[Any]) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        for lane in lanes:
            lane.raise_error()
        time.sleep(0.2)


def measure(run: guard.Run) -> None:
    """Run the two phases and write one record."""
    from dgx_monarch.engine.weights.buffers import HostBuffer
    from dgx_monarch.engine.weights.reader import DirectFile, make_backend

    from .lanes import CableLane, DriveLane, GpuLane, agreed, layer_pieces, stood_still, stop_all, wait_until_at_work

    args, shape = run.args, SHAPES[run.args.shape]
    link: Any = None
    buffers: list[HostBuffer] = []
    lanes: list[Any] = []
    backend = make_backend(args.backend, args.chunk_mib << 20)
    try:
        link = open_link(args)
        for _ in range(shape.slots):
            buffers.append(HostBuffer(shape.layer_bytes, args.memory))
        with DirectFile(args.file) as file:
            try:
                drive = DriveLane(file, backend, buffers, layer_pieces(file.nbytes, shape.layer_bytes))
                started = time.time()
                drive.start()
                lanes.append(drive)
                if link is not None:
                    link.meet("the drive is at work")
                _wait(args.alone_seconds, lanes)
                alone = drive.samples
                print(f"alone: {rate_of(alone):.2f} GB/s", flush=True)
                gpu = GpuLane()
                lanes.append(gpu)
                gpu.start()
                cable = CableLane(link, shape.rows, 4096) if link is not None else None
                if cable is not None:
                    lanes.append(cable)
                    cable.start()
                wait_until_at_work(lanes)
                if link is not None:
                    link.meet("every lane is at work")
                before, begin = len(drive.samples) - 1, time.perf_counter()  # from the end of the last whole layer
                _wait(args.seconds, lanes)
                end = time.perf_counter()
                facts = file_facts(file.nbytes, shape.layer_bytes)
                trial = trial_file(file.nbytes, shape, machine.memory()["MemTotal"])
            finally:
                # The cable lane waits for the other Spark's last exchange, so it is asked first.
                stop_all(lanes)
        busy = drive.samples[before:]
        # The drive is what is measured. If it stands still, that is a result and not a reason to leave it unjudged.
        idle = agreed(stood_still(lanes[1:], begin, end), link.most if link is not None else int)
        result = compare(rate_of(alone), minute_rates(busy), no_verdict(cable is not None, trial, idle))
        result.update(facts, slowest_layer_gb_per_s=min(one.nbytes / one.seconds / 1e9 for one in busy))
        result["gpu_tflops"] = statistics.median(gpu.tflops(seconds) for _, seconds in gpu.samples)
        if cable is not None:
            result["cable_gb_per_s"] = statistics.median(cable.rate(seconds) for _, seconds in cable.samples)
        samples = {"alone": [vars(sample) for sample in alone], "busy": [vars(sample) for sample in busy],
                   "busy_minutes_gb_per_s": minute_rates(busy), "gpu": gpu.samples,
                   "cable": cable.samples if cable is not None else None}
        run.record("a02-drive-busy", records.settings_of(args), samples, result, started)
        for name, value in result.items():
            print(f"{name:<24}{value:.2f}" if isinstance(value, float) else f"{name:<24}{value}", flush=True)
    finally:
        for buffer in buffers:
            buffer.free()
        backend.close()
        if link is not None:
            link.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments and run under the guard."""
    parser = guard.parser(__doc__)
    add_drive_arguments(parser)
    add_link_arguments(parser, world=1)
    parser.add_argument("--shape", choices=sorted(SHAPES), default="720p6s-high", help="whose layer size to read")
    parser.add_argument("--alone-seconds", type=float, default=120.0)
    parser.add_argument("--seconds", type=float, default=1800.0, help="length of the busy phase")
    args = parser.parse_args(argv)
    check_link_arguments(parser, args)
    shape = SHAPES[args.shape]
    memory = shape.slots * shape.layer_bytes + 4 * guard.GIB
    limit = args.alone_seconds + args.seconds + 300
    return guard.run("benchmark.engine.a02_drive_busy", args, argv, guard.Need(memory, limit), measure)


if __name__ == "__main__":
    raise SystemExit(main())
