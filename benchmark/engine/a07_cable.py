"""A7: how fast rows and heads travel between the two Sparks, 60 to 400 MB at a time.

Both Sparks run the same command with another rank. Every exchange is timed by
itself, the received bytes are checked once before and once after, and the
adapters' own counters show whether both rails carried the load. With --busy the
drive and the GPU work at the same time, as they do in A2; only such a run is
held against the mark of 15 GB/s, and only if both worked all the time.

    python -m benchmark.engine.a07_cable --role head   --rank 0 --address ADDRESS --out DIR
    python -m benchmark.engine.a07_cable --role worker --rank 1 --address ADDRESS --out DIR
"""
from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from . import guard, machine, records
from .arguments import add_link_arguments, check_link_arguments, open_link
from .shapes import SHAPES

PASS_GB_PER_S = 15.0
SIZES_MB = "60,149,300,400"
CASES = ("gather", "swap", "swap-back")
WARM_UPS = 5
HEADS = (8, 8)
# The keys and values of a row, and the 512 BF16 values of a row that go to one expert head.
VALUES_BYTES, HEAD_BYTES = 4096, 1024
JUDGED_BUSY = {"drive", "gpu"}


def row_bytes(case: str) -> int:
    """Return the bytes that one row adds to what a rank receives."""
    return VALUES_BYTES if case == "gather" else HEAD_BYTES * HEADS[0]


def no_verdict(busy: Sequence[str]) -> str | None:
    """Return why a run says nothing about the mark, or None. The plan's mark is for a cable beside other work."""
    missing = sorted(JUDGED_BUSY - set(busy))
    return f"the mark is for the cable while drive and GPU work, and {' and '.join(missing)} did not" if missing else None


def rows_for(megabytes: float, case: str) -> tuple[int, int]:
    """Return unequal parts, cut at 128 rows, for which rank 0 receives about ``megabytes``."""
    second = max(128, round(megabytes * 1e6 / row_bytes(case)))
    return -(-second // 128) * 128 + 128, second


def received(rows: Sequence[int], rank: int, case: str) -> int:
    """Return the bytes one rank receives in one exchange."""
    return (rows[rank] if case == "swap-back" else rows[1 - rank]) * row_bytes(case)


def rail_shares(before: dict[str, int], after: dict[str, int]) -> dict[str, float]:
    """Return each adapter's share of everything sent and received between two readings."""
    moved = {name: after[name] - before[name] for name in after if name in before}
    total = sum(moved.values())
    return {name: count / total for name, count in moved.items() if count} if total else {}


def _numbers(rows: int, first: int, heads: Sequence[int], head_bytes: int, device: str) -> Any:
    """Return rows whose values tell their place: [rows, heads, values] INT16."""
    import torch

    row = torch.arange(first, first + rows, device=device)[:, None, None]
    head = torch.tensor(heads, device=device)[None, :, None]
    return ((row * 31 + head * 7) % 30_011).to(torch.int16).expand(rows, len(heads), head_bytes // 2).contiguous()


def _prepare(link: Any, case: str, rows: tuple[int, int], device: str) -> tuple[Callable[[], Any], Callable[[Any], bool]]:
    """Return the exchange to time and the check of its result."""
    import torch

    rank, every = link.rank, range(sum(HEADS))
    own_heads = every[:HEADS[0]] if rank == 0 else every[HEADS[0]:]
    first = 0 if rank == 0 else rows[0]
    if case == "gather":
        mine, wanted = (_numbers(count, start, [0], VALUES_BYTES, device)
                        for count, start in ((rows[rank], first), (sum(rows), 0)))
        return lambda: link.gather_rows(mine, rows), lambda got: bool(torch.equal(got, wanted))
    by_rows = _numbers(rows[rank], first, every, HEAD_BYTES, device)
    by_heads = _numbers(sum(rows), 0, own_heads, HEAD_BYTES, device)
    if case == "swap":
        return lambda: link.swap_heads(by_rows, rows, HEADS), lambda got: bool(torch.equal(got, by_heads))
    return (lambda: link.swap_heads(by_heads, rows, HEADS, back=True),
            lambda got: bool(torch.equal(got, by_rows)))


def _time_case(link: Any, case: str, rows: tuple[int, int], seconds: float) -> dict[str, Any]:
    import torch

    exchange, right = _prepare(link, case, rows, "cuda")

    def timed() -> float:
        torch.cuda.current_stream().synchronize()
        before = time.perf_counter()
        exchange()
        torch.cuda.current_stream().synchronize()
        return time.perf_counter() - before

    warm = [timed() for _ in range(WARM_UPS)]
    ok = right(exchange())
    # Both ranks must do the same number of exchanges, so they agree on one.
    count = link.most(max(10, int(seconds / statistics.median(warm[1:]))))
    before = machine.rail_bytes()
    begin = time.perf_counter()
    samples = [timed() for _ in range(count)]
    window = begin, time.perf_counter()
    shares = rail_shares(before, machine.rail_bytes())
    ok = right(exchange()) and ok
    if link.most(int(not ok)):
        raise RuntimeError(f"{case} delivered wrong bytes on at least one Spark")
    return {"samples": samples, "warm_up": {"seconds": warm}, "rails": shares, "window": window}


def measure(run: guard.Run) -> None:
    """Measure every case and size and write one record for each."""
    import torch

    from .lanes import agreed, stood_still, stop_all, wait_for_a_sample_after, wait_until_at_work

    args = run.args
    link = open_link(args)
    lanes: list[Any] = []
    clean: list[Callable[[], None]] = []
    try:
        busy = [name for name in args.busy.split(",") if name]
        if "drive" in busy:
            lanes.append(_drive_lane(args, clean))
        if "gpu" in busy:
            from .lanes import GpuLane

            lanes.append(GpuLane())
        for lane in lanes:
            lane.start()
        wait_until_at_work(lanes)
        link.meet("every lane is at work")
        reasons, words = [], {True: "PASS", False: "MISS", None: "no verdict"}
        for case in args.cases.split(","):
            for size in args.sizes_mb.split(","):
                rows, started = rows_for(float(size), case), time.time()
                result = _time_case(link, case, rows, args.seconds)
                # A lane that failed ends the run here, before anything is judged.
                wait_for_a_sample_after(lanes, result["window"][1])
                unjudged = agreed(no_verdict(busy) or stood_still(lanes, *result["window"]), link.most)
                torch.cuda.empty_cache()
                bytes_in = received(rows, link.rank, case)
                rates = [bytes_in / seconds / 1e9 for seconds in result["samples"]]
                summary = {"gb_per_s": statistics.median(rates), "worst_gb_per_s": min(rates), "bytes_received": bytes_in,
                           "passed": None if unjudged else statistics.median(rates) >= PASS_GB_PER_S,
                           "no_verdict_because": unjudged, "rail_shares": result["rails"]}
                run.record(f"a07-{case}-{size}mb", {**records.settings_of(args), "case": case, "rows": rows},
                           result["samples"], summary, started, result["warm_up"])
                rails = ", ".join(f"{name} {100 * share:.0f}%" for name, share in result["rails"].items())
                print(f"{case:<10}{size:>5} MB {summary['gb_per_s']:7.2f} GB/s   slowest {min(rates):6.2f}   {rails}   "
                      f"{words[summary['passed']]}", flush=True)
                if unjudged and unjudged not in reasons:
                    reasons.append(unjudged)
        for reason in reasons:
            print(f"no verdict: {reason}")
    finally:
        try:
            stop_all(lanes)
        finally:
            for action in clean:
                action()
            link.close()


def _drive_lane(args: Any, clean: list[Callable[[], None]]) -> Any:
    from dgx_monarch.engine.weights.buffers import HostBuffer
    from dgx_monarch.engine.weights.reader import DirectFile, make_backend

    from .lanes import DriveLane, layer_pieces

    shape = SHAPES["720p6s-high"]
    file = DirectFile(args.file)
    clean.append(file.close)
    backend = make_backend(args.backend)
    clean.append(backend.close)
    buffers = []
    for _ in range(shape.slots):
        buffers.append(HostBuffer(shape.layer_bytes, "pinned"))
        clean.append(buffers[-1].free)
    return DriveLane(file, backend, buffers, layer_pieces(file.nbytes, shape.layer_bytes))


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments and run under the guard."""
    parser = guard.parser(__doc__)
    add_link_arguments(parser, world=2)
    parser.add_argument("--sizes-mb", default=SIZES_MB, help="what rank 0 receives in one exchange")
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--seconds", type=float, default=60.0, help="length of each case and size")
    parser.add_argument("--busy", default="", help="lanes that work at the same time: drive, gpu or drive,gpu")
    parser.add_argument("--file", type=Path, help="the random test file, for --busy drive")
    parser.add_argument("--backend", default="threads-8", help="the reader, for --busy drive")
    args = parser.parse_args(argv)
    check_link_arguments(parser, args)
    if args.world != 2:
        parser.error("the cable needs two Sparks")
    if set(args.busy.split(",")) - {"", "drive", "gpu"} or set(args.cases.split(",")) - set(CASES):
        parser.error("--busy knows drive and gpu, --cases knows " + ", ".join(CASES))
    if "drive" in args.busy and args.file is None:
        parser.error("--busy drive needs --file")
    shape, count = SHAPES["720p6s-high"], len(args.cases.split(",")) * len(args.sizes_mb.split(","))
    memory = 8 * guard.GIB + (shape.slots * shape.layer_bytes if "drive" in args.busy else 0)
    return guard.run("benchmark.engine.a07_cable", args, argv,
                     guard.Need(memory, count * (args.seconds + 30) + 300), measure)


if __name__ == "__main__":
    raise SystemExit(main())
