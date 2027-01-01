"""A16: the engine's own link on two Sparks: equal bytes, its time, and what runs beside it.

It checks that exchanges that are only started bring the bytes of the plain link
of a CPU, also when many are open, when they are waited for in another order or on
another stream, when their input is dropped at once, and when the shares are uneven
or empty. Then it times one gather of keys and values, one swap to expert heads and
one back, at the rows of a clip of 540p, one note, and each exchange beside a matrix
product. Both Sparks run the same command with another rank, within half a minute:

    python -m benchmark.engine.a16_link --role head   --rank 0 --address ADDRESS --out DIR
    python -m benchmark.engine.a16_link --role worker --rank 1 --address ADDRESS --out DIR

The plain link runs between two processes of this machine, so it needs no network.
"""
from __future__ import annotations

import hashlib
import multiprocessing
import os
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from . import guard, records
from .arguments import add_link_arguments, check_link_arguments

LIMIT_S = 180.0
MEET_S, EXCHANGE_S = 60.0, 60.0
TOKENS, CUT = 30_737, 128
HEADS = (8, 8)
# Keys and values of a row, and the values of a row that go to one expert head, in BF16. Short rows are for bytes only.
PAIR_VALUES, HEAD_VALUES, SHORT_VALUES = 2048, 512, 32
WIDTH, INNER, PRODUCTS = 6144, 8192, 2  # one dense product of a row, and how many run beside an exchange
QUEUED = 20  # products in front of the exchange whose start and wait are timed on the host
WARM_UPS = 5


class Case(NamedTuple):
    """One exchange: its kind, the shares of both ranks, the values behind each head, and their type."""

    name: str
    kind: str
    rows: tuple[int, int]
    heads: tuple[int, int]
    values: int
    dtype: str


def cases_for(tokens: int) -> list[Case]:
    """Return every exchange whose bytes are compared. The first three have the sizes of a clip and are timed."""
    half = tokens // 2 // CUT * CUT
    even, uneven = (half, tokens - half), (half + 4 * CUT, tokens - half - 4 * CUT)
    found = [Case("gather", "gather", even, (1, 0), PAIR_VALUES, "bfloat16"),
             Case("swap", "swap", even, HEADS, HEAD_VALUES, "bfloat16"),
             Case("swap-back", "swap-back", even, HEADS, HEAD_VALUES, "bfloat16"),
             Case("gather-fp32", "gather", even, (1, 0), SHORT_VALUES, "float32")]
    for name, rows, heads in (("uneven", uneven, (9, 7)), ("empty", (tokens, 0), (0, 16)), ("other-empty", (0, tokens), (16, 0))):
        found += [Case(f"{kind}-{name}", kind, rows, (1, 0) if kind == "gather" else heads, SHORT_VALUES, "bfloat16")
                  for kind in ("gather", "swap", "swap-back")]
    return found


def part_of(case: Case, number: int, rank: int) -> Any:
    """Return what one rank hands to an exchange: random bytes, so rounding and every wrong place would show."""
    import torch

    dtype = getattr(torch, case.dtype)
    rows = sum(case.rows) if case.kind == "swap-back" else case.rows[rank]
    heads = case.heads[rank] if case.kind == "swap-back" else sum(case.heads)
    data = torch.randint(0, 256, (rows, heads, case.values * dtype.itemsize), dtype=torch.uint8,
                         generator=torch.Generator().manual_seed(2 * number + rank))
    return data.view(dtype)


def start(link: Any, case: Case, mine: Any) -> Any:
    """Start one exchange and return what to wait for."""
    if case.kind == "gather":
        return link.start_gather(mine, case.rows)
    return link.start_swap(mine, case.rows, case.heads, back=case.kind == "swap-back")


def digest(tensor: Any) -> str:
    """Return the SHA-256 of a tensor's bytes, with its type and shape."""
    import torch

    data = tensor.cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(f"{tensor.dtype} {tuple(tensor.shape)} ".encode() + data.tobytes()).hexdigest()


def _plain_rank(folder: str, rank: int, tokens: int) -> None:
    """Run every case over ``CpuLink`` as one of two processes and leave the digests in a file."""
    import torch

    from dgx_monarch.engine.link import CpuLink

    torch.set_num_threads(2)
    with CpuLink(rank, 2, f"file://{folder}/meeting", timeout_s=EXCHANGE_S) as link:
        found = [digest(start(link, case, part_of(case, number, rank)).wait())
                 for number, case in enumerate(cases_for(tokens))]
    Path(folder, f"plain-{rank}").write_text("\n".join(found), encoding="ascii")
    sys.stdout.flush()
    os._exit(0)  # the threads of gloo outlive its group and can spoil an ordinary end


def plain_digests(folder: Path, rank: int, tokens: int) -> list[str]:
    """Return what ``CpuLink`` gives this rank in every case, from two processes on this machine."""
    kept = {name: os.environ.get(name) for name in ("GLOO_SOCKET_IFNAME", "CUDA_VISIBLE_DEVICES")}
    os.environ |= {"GLOO_SOCKET_IFNAME": "lo", "CUDA_VISIBLE_DEVICES": ""}
    try:
        ranks = [multiprocessing.get_context("spawn").Process(target=_plain_rank, args=(str(folder), each, tokens))
                 for each in range(2)]
        for each in ranks:
            each.start()
    finally:
        for name, value in kept.items():
            os.environ.pop(name) if value is None else os.environ.update({name: value})
    for each in ranks:
        each.join(EXCHANGE_S)
    if [each.exitcode for each in ranks] != [0, 0]:
        for each in ranks:
            each.kill()
        raise RuntimeError("the plain link on this machine did not finish, so there is nothing to compare with")
    return (folder / f"plain-{rank}").read_text(encoding="ascii").split("\n")


class Products:
    """Dense products in BF16 on the caller's stream, the work that an exchange shall hide behind."""

    def __init__(self, rows: int, device: str) -> None:
        import torch

        self._cuda = device == "cuda"
        self._left = torch.ones(rows, WIDTH, device=device, dtype=torch.bfloat16)
        self._right = torch.ones(WIDTH, INNER, device=device, dtype=torch.bfloat16)
        self._out = torch.empty(rows, INNER, device=device, dtype=torch.bfloat16)

    def start(self, count: int = PRODUCTS) -> None:
        """Queue some products."""
        import torch

        for _ in range(count):
            torch.matmul(self._left, self._right, out=self._out)

    def finish(self) -> None:
        """Wait on the host for everything on the caller's stream."""
        import torch

        if self._cuda:
            torch.cuda.current_stream().synchronize()


def compare_bytes(link: Any, tokens: int, plain: Sequence[str], products: Products, device: str) -> dict[str, list[str]]:
    """Run all cases at once in three ways. Returns the names of those with other bytes than the plain link, by way."""
    import torch

    cases = cases_for(tokens)
    mine = [part_of(case, number, link.rank).to(device) for number, case in enumerate(cases)]
    wrong: dict[str, list[str]] = {}
    for way in ("waited for in order", "waited for from the last to the first", "waited for on another stream"):
        products.start()  # the inputs are ready, the stream is not
        pending = []
        for case, rows in zip(cases, mine, strict=True):
            given = rows.clone()
            pending.append(start(link, case, given))
            del given
            torch.zeros_like(rows)  # takes the place of the input and clears it, if the link let go of it too early
        products.start()
        order = range(len(cases)) if "in order" in way else reversed(range(len(cases)))
        other = torch.cuda.Stream() if device == "cuda" and "stream" in way else None
        if other is not None:
            with torch.cuda.stream(other):
                got = {number: digest(pending[number].wait()) for number in order}
        else:
            got = {number: digest(pending[number].wait()) for number in order}
        again = {number: digest(each.wait()) for number, each in enumerate(pending)}
        wrong[way] = [case.name for number, case in enumerate(cases) if not got[number] == again[number] == plain[number]]
    return wrong


def timed(work: Callable[[], Any], products: Products, count: int) -> list[float]:
    """Return the seconds of ``count`` runs of ``work``, each from an idle stream to an idle stream."""
    found = []
    for _ in range(WARM_UPS + count):
        products.finish()
        before = time.perf_counter()
        work()
        products.finish()
        found.append(time.perf_counter() - before)
    return found[WARM_UPS:]


def hidden_share(product: float, exchange: float, both: float) -> float:
    """Return which part of the shorter one costs no time when both run together."""
    return max(0.0, min(1.0, (product + exchange - both) / min(product, exchange)))


def time_case(link: Any, case: Case, number: int, products: Products, count: int, device: str) -> dict[str, Any]:
    """Time one exchange alone and beside the products, and how long the host is held up behind a full queue."""
    mine = part_of(case, number, link.rank).to(device)

    def beside() -> None:
        pending = start(link, case, mine)
        products.start()
        pending.wait()

    alone = timed(lambda: start(link, case, mine).wait(), products, count)
    product = timed(products.start, products, count)
    both = timed(beside, products, count)
    products.finish()
    before = time.perf_counter()
    products.start(QUEUED)
    queued = time.perf_counter()
    start(link, case, mine).wait()
    held = time.perf_counter() - queued
    products.finish()
    return {"exchange": alone, "product": product, "both": both, "host_held": held,
            "queue": time.perf_counter() - before}


def summary_of(samples: dict[str, Any], bytes_in: int, on_gpu: bool) -> dict[str, Any]:
    """Return the figures of one timed exchange. Passed means that the host did not wait for the GPU."""
    alone, product, both = (statistics.median(samples[name]) for name in ("exchange", "product", "both"))
    return {"ms": 1e3 * alone, "worst_ms": 1e3 * max(samples["exchange"]), "bytes_received": bytes_in,
            "gb_per_s": bytes_in / alone / 1e9, "product_ms": 1e3 * product, "both_ms": 1e3 * both,
            "seen_ms": 1e3 * (both - product), "hidden_share": hidden_share(product, alone, both),
            "host_held_ms": 1e3 * samples["host_held"], "queue_ms": 1e3 * samples["queue"],
            "passed": samples["host_held"] < samples["queue"] / 2 if on_gpu else None}


def measure_over(run: guard.Run, link: Any, device: str) -> None:
    """Compare the bytes, then time, and write one record for each."""
    from dgx_monarch.engine.link import any_rank

    tokens, count = run.args.tokens, run.args.samples
    settings = records.settings_of(run.args)
    words = {True: "PASS", False: "MISS", None: "INFO"}
    started = time.time()
    plain = plain_digests(run.temp, link.rank, tokens)
    products = Products(tokens // 2, device)
    wrong = compare_bytes(link, tokens, plain, products, device)
    right = not any(wrong.values())
    run.record("a16-bytes", {**settings, "cases": [case.name for case in cases_for(tokens)]}, plain,
               {"passed": right, "other_bytes_than_the_plain_link": wrong}, started)
    print(f"bytes of {len(plain)} exchanges, {len(wrong)} times: {words[right]}", flush=True)
    if any_rank(link, not right, None, "failed to compare the bytes"):
        raise RuntimeError(f"the link delivered other bytes than the plain one on at least one Spark; here: {wrong}")
    for number, case in enumerate(cases_for(tokens)[:3]):
        started, before = time.time(), link.received_bytes
        start(link, case, part_of(case, number, link.rank).to(device)).wait()
        bytes_in = link.received_bytes - before
        samples = time_case(link, case, number, products, count, device)
        found = summary_of(samples, bytes_in, device == "cuda")
        run.record(f"a16-{case.name}", {**settings, "case": case._asdict()}, samples, found, started)
        print(f"{case.name:<10}{bytes_in / 1e6:6.1f} MB {found['ms']:7.2f} ms   {found['gb_per_s']:6.2f} GB/s   beside "
              f"{found['product_ms']:.1f} ms of products {found['seen_ms']:6.2f} ms more, {100 * found['hidden_share']:.0f}% "
              f"hidden   host held {found['host_held_ms']:.2f} of {found['queue_ms']:.0f} ms {words[found['passed']]}",
              flush=True)
    started = time.time()
    notes = timed(lambda: link.gather_notes(b"1"), products, 10 * count)
    run.record("a16-note", settings, notes, {"passed": None, **records.spread(notes)}, started)
    print(f"note      {1e3 * statistics.median(notes):7.3f} ms, slowest {1e3 * max(notes):.3f} ms   INFO", flush=True)
    link.gather_notes(b"done")


def _gone(error: Exception) -> None:
    """End this process at once: its main thread may be stuck in an exchange. The watcher then cleans up."""
    print(f"ended: {error}. Check both Sparks before the next run.", file=sys.stderr, flush=True)
    os._exit(guard.ENDED)


def measure(run: guard.Run) -> None:
    """Join the other Spark and measure."""
    from dgx_monarch.engine.link.cable import CableLink

    args = run.args
    with CableLink(args.rank, args.world, args.address, args.port, gone=_gone, timeout_s=EXCHANGE_S, meet_s=MEET_S,
                   route=args.route) as link:
        measure_over(run, link, "cuda")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments and run under the guard."""
    parser = guard.parser(__doc__)
    add_link_arguments(parser, world=2)
    parser.add_argument("--tokens", type=int, default=TOKENS, help="rows of the clip")
    parser.add_argument("--samples", type=int, default=60, help="how often each exchange is timed")
    args = parser.parse_args(argv)
    check_link_arguments(parser, args)
    if args.world != 2:
        parser.error("the link needs two Sparks")
    if args.tokens < 16 * CUT or args.samples < 1:
        parser.error(f"--tokens must be at least {16 * CUT} and --samples at least 1")
    memory = 10 * guard.GIB + 8 * args.tokens * HEADS[0] * HEAD_VALUES * 2 * 2
    return guard.run("benchmark.engine.a16_link", args, argv, guard.Need(memory, LIMIT_S), measure)


if __name__ == "__main__":
    raise SystemExit(main())
