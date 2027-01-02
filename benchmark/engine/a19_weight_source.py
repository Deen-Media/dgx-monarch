"""A19: the expert weights of a clip from the drive, by the engine's own weight source and with no maths behind it.

It opens a published 4-bit set as a job does and takes the banks of some steps in the order of a plan. The GPU only
sums the bytes of each bank. So the run shows what the drive, the slots and the order give by themselves:

* ``times``: the seconds of each step, how long the GPU's queue waited for a fill, the longest wait, and GB/s. In the
  first step the source also looks at every block scale, so that step is shown apart. ``--pace-ms`` lets each bank be
  held for as long as the maths would hold it, and then the waits should go to zero.
* ``bytes``: one more clip, in which every bank goes through the GPU to the CPU and is compared by SHA-256 with an
  ordinary read of the same bytes.

The mark: every digest is equal. The times have no mark, because the plan knows what the maths leaves the drive.
"""
from __future__ import annotations

import hashlib
import statistics
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from dgx_monarch.engine.api.plan import MachinePlan
from dgx_monarch.engine.models.magi2.sheet import Magi2Sheet
from dgx_monarch.engine.models.magi2.source import BACKEND, AskedBanks, StreamedBanks

from . import kernel_bench as kb

PIECE = 64 << 20  # what one thread digests at a time
BANK_BYTES_PER_HEAD = 453_000_000  # of one layer, a little more than it is


def plan_of(sheet: Magi2Sheet, first: int, heads: int, each: int, slots: int, keep: int) -> MachinePlan:
    """What one machine reads: the first ``keep`` layers with experts stay, and the others take turns in the slots."""
    if sheet.piece_heads != 1:
        raise ValueError(f"A19 counts a plan in single heads, and a part of this model's plans has {sheet.piece_heads}")
    layers = tuple(layer for layer in range(sheet.layers) if not sheet.is_dense(layer))
    return MachinePlan(machine="here", first_row=0, rows=1, first_part=first, parts=heads, limit_bytes=1, memory=(),
                       resident_layers=layers[:keep], streamed_layers=layers[keep:], layer_bytes=heads * BANK_BYTES_PER_HEAD,
                       slots=slots, reads=(), exchanges=(), stages=(), parts_per_read=each)


def fills_of(plan: MachinePlan) -> list[tuple[int, range]]:
    """Every bank of a step in its order, as layer and heads."""
    end, each = plan.first_part + plan.parts, plan.parts_per_read or plan.parts
    return [(layer, range(first, min(first + each, end))) for layer in sorted(plan.resident_layers + plan.streamed_layers)
            for first in range(plan.first_part, end, each)]


def digest(planes: Mapping[str, Tensor], pool: ThreadPoolExecutor) -> str:
    """SHA-256 over the digests of all pieces of all planes, in order. The tensors are on the CPU."""
    pieces = [piece for plane in planes.values() for piece in plane.reshape(-1).split(PIECE)]
    return hashlib.sha256(b"".join(pool.map(lambda piece: hashlib.sha256(piece.numpy()).digest(), pieces))).hexdigest()


def time_steps(bench: kb.Bench, source: StreamedBanks, plan: MachinePlan, steps: int, pace_s: float) -> None:
    """Take the banks of a clip in order, let the GPU read each once, and write one record."""
    fills, begun = fills_of(plan), time.time()
    found: list[dict[str, Any]] = []
    source.start(steps)
    for _ in range(steps):
        before, start, waits, read = source.counts, time.perf_counter(), [], []
        for layer, heads in fills:
            asked = time.perf_counter()
            with source.bank(layer, heads) as bank:
                got = time.perf_counter()
                for plane in bank.planes.values():
                    plane.sum(dtype=torch.int64)
                bench.wait_for_own_stream()
                read.append(time.perf_counter() - got)
                time.sleep(max(0.0, pace_s - read[-1]))
            waits.append(got - asked)
        seconds, after = time.perf_counter() - start, source.counts
        found.append({"seconds": seconds, "waited_s": sum(waits), "longest_wait_s": max(waits), "gpu_read_s": sum(read),
                      "fills_read": after.fills_read - before.fills_read, "bytes_read": after.bytes_read - before.bytes_read,
                      "waits_s": waits})
    counts = source.counts
    later = found[1:] or found
    rate = sum(each["bytes_read"] for each in later) / sum(each["seconds"] for each in later) / 1e9
    notes = {"gb_per_s_after_the_first_step": rate, "step_s": [each["seconds"] for each in found],
             "waited_s": [each["waited_s"] for each in found], "longest_wait_s": [each["longest_wait_s"] for each in found],
             "reader_waited_for_a_slot_s": counts.waited_for_slot_s, "slots_bytes": source.held_bytes,
             "median_wait_s_after_the_first_step": statistics.median(wait for each in later for wait in each["waits_s"])}
    shown = ", ".join(f"{each['seconds']:.2f} s (waited {each['waited_s']:.2f}, longest {each['longest_wait_s']:.2f})" for each in found)
    bench.result(f"times at a pace of {1e3 * pace_s:.0f} ms", {"fills_in_a_step": len(fills)}, [], started=begun,
                 notes=notes, samples=found, remark=f"{rate:.2f} GB/s after the first step; steps {shown}")


def compare(bench: kb.Bench, source: StreamedBanks, plain: AskedBanks, plan: MachinePlan) -> None:
    """Every bank of a step, as the GPU reads it from its slot, against ordinary reads."""
    begun, fills = time.time(), fills_of(plan)
    wrong, digests = [], []
    source.start(1)
    with ThreadPoolExecutor(8) as pool:
        for layer, heads in fills:
            with source.bank(layer, heads) as bank:
                mine = digest({name: plane.cpu() for name, plane in bank.planes.items()}, pool)
            with plain.bank(layer, heads) as bank:
                wanted = digest(bank.planes, pool)
            digests.append({"layer": layer, "first_head": heads.start, "sha256": mine})
            if mine != wanted:
                wrong.append([layer, heads.start])
    bench.result("bytes", {"banks": len(fills)}, [kb.equal_mark("equal to an ordinary read", not wrong)], started=begun,
                 notes={"wrong": wrong, "fills_read": source.counts.fills_read}, samples=digests,
                 remark=f"{len(fills)} banks, {len(wrong)} with other bytes, {source.counts.fills_read} read from the drive, "
                        f"{time.time() - begun:.0f} s")


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a19", __doc__)
    parser.add_argument("--weights", type=Path, required=True, help="the folder of a published 4-bit set")
    parser.add_argument("--first-head", type=int, default=0, help="the first expert head of this machine (default 0)")
    parser.add_argument("--heads", type=int, default=8, help="how many heads this machine has (default 8)")
    parser.add_argument("--heads-per-read", type=int, default=8, help="how many of them one slot holds (default 8)")
    parser.add_argument("--slots", type=int, default=3, help="slots for the banks that take turns (default 3)")
    parser.add_argument("--keep", type=int, default=0, help="layers whose banks stay in memory (default 0)")
    parser.add_argument("--steps", type=int, default=2, help="steps of each timed clip (default 2)")
    parser.add_argument("--pace-ms", type=float, nargs="+", default=[0.0], help="how long each bank is held at least")
    parser.add_argument("--parts", nargs="+", choices=("times", "bytes"), default=["times", "bytes"])
    parser.add_argument("--backend", default=BACKEND, help="threads-N or queue-N")
    args = parser.parse_args(argv)
    sheet = Magi2Sheet()
    layers = sum(not sheet.is_dense(layer) for layer in range(sheet.layers))
    if min(args.heads, args.heads_per_read, args.slots, args.steps) < 1 or args.first_head < 0 \
            or args.first_head + args.heads > sheet.expert_heads or not 0 <= args.keep < layers:
        parser.error(f"a layer has {sheet.expert_heads} heads, and {layers} layers have experts, of which one must take turns")
    plan = plan_of(sheet, args.first_head, args.heads, args.heads_per_read, args.slots, args.keep)

    def body(bench: kb.Bench) -> None:
        begun = time.perf_counter()
        source = StreamedBanks(args.weights, sheet, bench.device, plan, args.backend)
        print(f"opened in {time.perf_counter() - begun:.1f} s, {source.held_bytes / kb.GIB:.1f} GiB held", flush=True)
        try:
            if "times" in args.parts:
                for pace in args.pace_ms:
                    time_steps(bench, source, plan, args.steps, pace / 1e3)
            if "bytes" in args.parts:
                plain = AskedBanks(args.weights, sheet)
                compare(bench, source, plain, plan)
                plain.close()
        finally:
            source.close()

    fill = min(args.heads, args.heads_per_read) * BANK_BYTES_PER_HEAD
    reads = -(-args.heads // args.heads_per_read)
    memory = (args.slots + args.keep * reads + 3) * fill + 4 * kb.GIB  # three more for the two sides of a comparison
    return kb.run("benchmark.engine.a19_weight_source", args, argv, memory=memory, minutes=4, body=body)


if __name__ == "__main__":
    raise SystemExit(main())
