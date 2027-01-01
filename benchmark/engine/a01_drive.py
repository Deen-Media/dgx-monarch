"""A1: how fast our reader fills slots from this drive, with threads and with queued reads.

Each setting reads whole layers of the test file into slots, one after the other,
for a minute. Reading starts again at the front when the file ends.

    python -m benchmark.engine.a01_drive --role head --file FILE --out DIR
"""
from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Sequence
from typing import Any

from . import guard, machine, records
from .arguments import add_drive_arguments
from .shapes import SHAPES, file_facts, trial_file

BACKENDS = "threads-1,threads-4,threads-8,queue-4,queue-16,queue-32,queue-64"
SETTLE_S = 2.0


def judge(rate: float) -> str:
    """Return what a reading speed in GB/s means for the plan."""
    if rate >= 5.0:
        return "pass"
    if rate >= 4.0:
        return "under 5.0, and the launch plan still holds"
    if rate >= 3.5:
        return "under the plan"
    return "too slow: fewer streamed layers or fewer bits"


def rate_of(samples: Sequence[Any]) -> float:
    """Return GB/s from the end of the first read to the end of the last one."""
    if len(samples) < 2:
        raise ValueError("a speed needs at least two reads; give the run more time")
    span = samples[-1].ended_at - samples[0].ended_at
    return sum(sample.nbytes for sample in samples[1:]) / span / 1e9


def check_first_layer(path: Any, file: Any, backend: Any, buffer: Any, nbytes: int) -> dict[str, float]:
    """Read one layer, compare its checksums, and say what checking costs beside reading."""
    from dgx_monarch.engine.weights.testfile import damaged_blocks, read_record

    before = time.perf_counter()
    backend.read(file, 0, buffer.address, nbytes)
    read = time.perf_counter()
    damaged = damaged_blocks(read_record(path), 0, buffer.view()[:nbytes])
    checked = time.perf_counter()
    if damaged:
        raise RuntimeError(f"{backend.name} delivered {len(damaged)} damaged blocks, the first is {damaged[0]}")
    return {"read_s": read - before, "check_s": checked - read, "check_share_of_read": (checked - read) / (read - before)}


def measure(run: guard.Run) -> None:
    """Measure every backend and write one record for each."""
    from dgx_monarch.engine.weights.buffers import HostBuffer
    from dgx_monarch.engine.weights.reader import DirectFile, make_backend

    from .lanes import DriveLane, layer_pieces

    args, shape = run.args, SHAPES[run.args.shape]
    buffers = []
    try:
        for _ in range(args.slots or shape.slots):
            buffers.append(HostBuffer(shape.layer_bytes, args.memory))
        with DirectFile(args.file) as file:
            pieces = layer_pieces(file.nbytes, shape.layer_bytes)
            facts = file_facts(file.nbytes, shape.layer_bytes)
            trial = trial_file(file.nbytes, shape, machine.memory()["MemTotal"])
            for name in args.backends.split(","):
                backend = make_backend(name, args.chunk_mib << 20)
                try:
                    started = time.time()
                    warm_up = check_first_layer(args.file, file, backend, buffers[0], shape.layer_bytes)
                    lane = DriveLane(file, backend, buffers, pieces)
                    lane.start()
                    end = time.monotonic() + args.seconds
                    try:
                        while time.monotonic() < end:
                            lane.raise_error()
                            time.sleep(0.2)
                    finally:
                        lane.stop()
                finally:
                    backend.close()
                rate = rate_of(lane.samples)
                layers = [sample.nbytes / sample.seconds / 1e9 for sample in lane.samples]
                judgement = judge(rate) if trial is None else f"no verdict, {trial}"
                summary = {"gb_per_s": rate, "layer_median": statistics.median(layers), "layer_worst": min(layers),
                           "judgement": judgement, **facts}
                run.record(f"a01-{name}", {**records.settings_of(args), "backend": name},
                           [vars(sample) for sample in lane.samples], summary, started, warm_up)
                print(f"{name:<12} {rate:6.2f} GB/s   slowest layer {min(layers):5.2f}   "
                      f"checksums cost {100 * warm_up['check_share_of_read']:.0f} percent of reading   {judgement}",
                      flush=True)
                time.sleep(SETTLE_S)
    finally:
        for buffer in buffers:
            buffer.free()


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments and run under the guard."""
    parser = guard.parser(__doc__)
    add_drive_arguments(parser, backend=None)
    parser.add_argument("--backends", default=BACKENDS, help="comma separated, threads-N and queue-N")
    parser.add_argument("--shape", choices=sorted(SHAPES), default="720p6s-high", help="whose layer size to read")
    parser.add_argument("--slots", type=int, help="how many slots; the shape's own number by default")
    parser.add_argument("--seconds", type=float, default=60.0, help="length of each setting")
    args: argparse.Namespace = parser.parse_args(argv)
    shape = SHAPES[args.shape]
    memory = (args.slots or shape.slots) * shape.layer_bytes + 2 * guard.GIB
    limit = len(args.backends.split(",")) * (args.seconds + 60) + 120
    return guard.run("benchmark.engine.a01_drive", args, argv, guard.Need(memory, limit), measure)


if __name__ == "__main__":
    raise SystemExit(main())
