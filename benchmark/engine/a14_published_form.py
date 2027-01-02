"""A14: experts read from a real published 4-bit file, where the drive put them.

A published file starts its planes at odd places, has the first number in the high half of a byte, and keeps its
block scales in tiles. Direct reads leave all that as it is. This run asks three things of half a layer, 8 heads:

* ``bytes``: does the kernels' unpacking in the slot give every byte that the slow reader of the format gives?
* ``times``: what does the layer cost when it reads the slot in place? Against it: the made-up order of the other
  experiments from planes that begin at whole blocks (``usual``), the published order from such planes
  (``aligned``), and a copy of each group to an aligned GPU buffer before it is unpacked (``copied``). All four are
  run in turn, so a slow stretch of the machine hits each of them alike. Every one must give the same bytes.
  ``usual-gpu`` is the first from the GPU's own memory, and ``inside`` unpacks in the product kernels.
* ``memory``: does the GPU's cache keep what it reads from a slot? A region that fits into the cache is read over and
  over, and one that does not fit, from the GPU's own memory, from a registered slot and from pinned memory.

The mark: in place costs at most 0.3 s more for 36 expert layers than ``usual``.
"""
from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from torch import Tensor

from dgx_monarch.engine.formats.nvfp4 import slow_tiled
from dgx_monarch.engine.kernels import experts_bf16, unpack
from dgx_monarch.engine.kernels.expert_groups import GroupedWeights, Grouping
from dgx_monarch.engine.weights.buffers import HostBuffer
from dgx_monarch.engine.weights.reader import make_backend

from . import kernel_bench as kb
from . import kernel_cases as cases
from .a11_expert_probes import clock_since
from .expert_layer import Layer, LayerCase, stage_times
from .published_bank import Bank, CopiedFirst, aligned, read_bank

WAYS = ("usual", "aligned", "in-place", "copied", "usual-gpu", "inside")
MUST_AGREE = ("aligned", "in-place", "copied")
LAYERS = 36
LIMIT_S = 0.3
AT_A_TIME = 32  # experts that the slow reader takes together
STAGE_RUNS = 3
SMALL_MIB, LARGE_MIB = (2, 8, 16), 1024
CLIPS = ("540p", "540p-25fps")


class BankLayer(Layer):
    """The expert layer of the other experiments, with the weights of a bank in one of the ways above."""

    def __init__(self, case: LayerCase, device: str) -> None:
        super().__init__(case, device)
        self.packed = None  # type: ignore[assignment]  # the made-up weights are not needed
        self.bank: Bank | None = None
        self.way = ""

    def piece(self, first: int, inputs: Tensor, after: Callable[[str], None] = lambda stage: None) -> None:
        """One head with its weights from the bank."""
        if self.bank is None or self.room is None or self.buffers is None:
            raise ValueError("choose a bank first")
        packed, heads = self.bank.head(first), slice(first, first + 1)
        weights = (packed if self.way == "inside" else
                   (CopiedFirst if self.way == "copied" else GroupedWeights)(packed, self.room))
        after("unpack")
        experts_bf16.run_piece(inputs[heads], self.choice[heads], self.share[heads], weights, self.buffers,
                               self.out[heads], shape=self.case.shape, setting=cases.GATE, after=after)


def check_bytes(bench: kb.Bench, bank: Bank) -> None:
    """Every byte of the half layer, unpacked where it lies, against the slow reader."""
    shape, begun = cases.EXPERTS, time.time()
    planes = bank.on_cpu()
    wrong = compared = factors_wrong = 0
    for head in range(shape.heads):
        own = bank.head(head)
        for name, codes, blocks, scale in (("gate_up", own.gate_up, own.gate_up_blocks, own.gate_up_scale),
                                           ("down", own.down, own.down_blocks, own.down_scale)):
            out = torch.empty(AT_A_TIME, codes.shape[1], 2 * codes.shape[2], dtype=torch.bfloat16, device=bench.device)
            for first in range(0, shape.experts_per_head, AT_A_TIME):
                part, place = slice(first, first + AT_A_TIME), head * shape.experts_per_head + first
                if blocks is None:
                    raise ValueError("a 4-bit bank without block scales")
                unpack.widen(bank.form, codes[part], blocks[part], out)
                every = slice(place, place + AT_A_TIME)
                truth = slow_tiled({"weight": planes[name][every], "weight_scale": planes[f"{name}_scale"][every],
                                    "weight_scale_2": bank.factors[name].flatten()[every].cpu()}, range(AT_A_TIME))
                wanted = truth.numbers.to(bench.device)
                wrong += int((out.view(torch.int16) != wanted.view(torch.int16)).sum())
                factors_wrong += int((scale[part].cpu() != truth.scale[..., 0]).sum())
                compared += out.numel()
    bench.result("bytes of the half layer", {"heads": shape.heads, "starts_modulo_16": bank.starts()},
                 [kb.Mark("weights that differ from the slow reader", 0, wrong, ""),
                  kb.Mark("output scales that differ", 0, factors_wrong, "")],
                 started=begun, notes={"weights_compared": compared, "packed_bytes": bank.nbytes()},
                 remark=f"{compared} weights compared in {time.time() - begun:.0f} s")
    bench.clean()


def in_turn(bench: kb.Bench, works: dict[str, Callable[[], object]], seconds: float) -> dict[str, kb.Timing]:
    """Time every work once in each round, the first round apart. Every other round goes backwards."""
    def once(work: Callable[[], object]) -> float:
        bench.wait()
        start = time.perf_counter()
        work()
        bench.wait()
        return (time.perf_counter() - start) * 1000.0

    first = {name: once(work) for name, work in works.items()}
    started, end = time.time(), time.monotonic() + seconds
    samples: dict[str, list[float]] = {name: [] for name in works}
    while time.monotonic() < end or len(next(iter(samples.values()))) < bench.least_samples:
        names = list(works) if len(next(iter(samples.values()))) % 2 == 0 else list(reversed(works))
        for name in names:
            samples[name].append(once(works[name]))
    return {name: kb.Timing(first[name], tuple(samples[name]), started) for name in works}


def banks_for(bench: kb.Bench, bank: Bank, ways: Sequence[str]) -> dict[str, Bank]:
    """The bank that each way reads. If one copy cannot be made, the slots of those before it are freed here."""
    copies = {"usual": ("fp4", "registered"), "usual-gpu": ("fp4", None), "aligned": (bank.form, "registered")}
    made: dict[str, Bank] = {}
    try:
        for way in ways:
            made[way] = aligned(bank, *copies[way], bench.device) if way in copies else bank
    except BaseException:
        cases.free_unfinished([one.buffer for one in made.values() if one is not bank and one.buffer is not None],
                              bench.device)
        raise
    return made


def time_layers(bench: kb.Bench, banks: dict[str, Bank], clip: cases.Clip, groups: Grouping, seed: int,
                seconds: float) -> None:
    """The whole expert layer in every way, in turn, then its stages and its bytes."""
    layer = BankLayer(LayerCase("nvfp4-pass", clip.tokens, 1, "even", seed, groups=groups), bench.device)

    def work(way: str) -> Callable[[], Tensor]:
        def run() -> Tensor:
            layer.bank, layer.way = banks[way], way
            return layer()
        return run

    works = {way: work(way) for way in banks}
    timings = in_turn(bench, works, seconds)
    clock = clock_since(bench, next(iter(timings.values())).started)
    digests, stages = {}, {}
    for way, run in works.items():
        layer.out.fill_(float("nan"))
        digests[way] = kb.digest(run())
        runs = [stage_times(layer) for _ in range(STAGE_RUNS)]
        stages[way] = {stage: statistics.median(one[stage] for one in runs) for stage in runs[0]}
    usual = timings.get("usual")
    for way, timing in timings.items():
        marks, notes = [], {"stages_ms": stages[way], "digest": digests[way], "clock_mhz": clock,
                            "quarters_ms": statistics.quantiles(timing.samples_ms, n=4)}
        if usual is not None and way != "usual":
            more = [LAYERS * (mine - other) / 1000 for mine, other in zip(timing.samples_ms, usual.samples_ms, strict=True)]
            notes["seconds_more_for_36_layers"] = {"median": statistics.median(more), "quarters": statistics.quantiles(more, n=4)}
            if way == "in-place":
                marks.append(kb.Mark("more than usual for 36 layers", LIMIT_S, statistics.median(more), "s"))
        if way != "usual":
            marks.append(kb.equal_mark("the bytes of the other ways", digests[way] == digests.get("in-place")))
        low, _, high = statistics.quantiles(timing.samples_ms, n=4)
        bench.result(f"{clip.name} {way}", {"way": way, "tokens": clip.tokens, "groups": vars(groups),
                                            "starts_modulo_16": banks[way].starts()}, marks, timing, notes=notes,
                     remark=f"quarters {low:.2f} to {high:.2f} ms, gate and up {stages[way]['gate_up']:.1f}, "
                            f"down {stages[way]['down']:.1f} ms")
    agree = {digests[way] for way in MUST_AGREE if way in digests}
    bench.result(f"{clip.name} equal bytes", {"ways": [way for way in MUST_AGREE if way in digests]},
                 [kb.equal_mark("equal bytes", len(agree) == 1)], notes={"digests": digests})


def read_again(bench: kb.Bench) -> None:
    """Gigabytes a second of a sum that reads the same region over and over, by size and kind of memory."""
    cell = torch.empty((), dtype=torch.float32, device=bench.device)
    for memory in ("gpu", "registered", "pinned"):
        slot = None if memory == "gpu" else HostBuffer(LARGE_MIB << 20, memory)
        every = (torch.empty(LARGE_MIB << 20, dtype=torch.uint8, device=bench.device) if slot is None else
                 slot.tensor(bench.device)).view(torch.float32)
        every.fill_(1.0)
        speeds = {}
        for mib in (*SMALL_MIB, LARGE_MIB):
            part, times = every[:mib << 18], max(1, LARGE_MIB // mib)

            def read(part: Tensor = part, times: int = times) -> None:
                for _ in range(times):
                    torch.sum(part, dim=0, out=cell)

            timing = in_turn(bench, {"read": read}, 2.0)["read"]
            speeds[mib] = [times * (mib << 20) / ms / 1e6 for ms in timing.samples_ms]
        medians = {mib: statistics.median(found) for mib, found in speeds.items()}
        bench.result(f"read again from {memory}", {"memory": memory, "mib": [*SMALL_MIB, LARGE_MIB]}, [],
                     notes={"gb_per_s": medians, "gb_per_s_least_and_most": {
                         mib: (min(found), max(found)) for mib, found in speeds.items()}},
                     samples=speeds,
                     remark=", ".join(f"{mib} MiB {found:.0f} GB/s" for mib, found in medians.items()))
        bench.wait()
        del every
        if slot is not None:
            slot.free()
        bench.clean()


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a14", __doc__)
    parser.add_argument("--file", type=Path, required=True, help="a file of the published set with one expert layer")
    parser.add_argument("--first-head", type=int, choices=range(0, 9), default=0, metavar="HEAD",
                        help="the first of the 8 heads (default 0)")
    parser.add_argument("--parts", nargs="+", choices=("bytes", "times", "memory"), default=["bytes", "times", "memory"])
    parser.add_argument("--ways", nargs="+", choices=WAYS, default=list(WAYS))
    parser.add_argument("--clips", nargs="+", choices=tuple(cases.CLIPS), default=list(CLIPS))
    parser.add_argument("--groups", nargs=2, type=int, default=(2, 4), metavar=("GATE_UP", "DOWN"))
    parser.add_argument("--backend", default="threads-8", help="threads-N or queue-N")
    parser.set_defaults(seconds=60.0)
    args = parser.parse_args(argv)
    shape = cases.EXPERTS

    def body(bench: kb.Bench) -> None:
        backend = make_backend(args.backend)
        held: list[Bank] = []
        try:
            held.append(read_bank(args.file, args.first_head, shape.heads, shape.experts_per_head, backend,
                                  "registered", bench.device))
            if "memory" in args.parts:
                read_again(bench)
            if "times" in args.parts:
                banks = banks_for(bench, held[0], args.ways)
                held += [each for each in banks.values() if each is not held[0]]
                for name in args.clips:
                    time_layers(bench, banks, cases.CLIPS[name], Grouping(*args.groups, 2), args.seed, args.seconds)
                    bench.clean()
            if "bytes" in args.parts:
                check_bytes(bench, held[0])
        finally:
            backend.close()
            bench.wait()
            for bank in held:
                if bank.buffer is not None:
                    bank.buffer.free()

    layers = [sum(LayerCase("nvfp4-pass", cases.CLIPS[name].tokens, 1, "even", 0, groups=Grouping(buffers=2)).memory()
                  .values()) for name in args.clips]
    memory = 4 * cases.packed_bytes(cases.PUBLISHED, shape, shape.heads) + 1.1 * max(layers) + 4 * kb.GIB
    minutes = 1 + ("bytes" in args.parts) * 4 + ("times" in args.parts) * len(args.clips) * (args.seconds / 60 + 0.5)
    return kb.run("benchmark.engine.a14_published_form", args, argv, memory, minutes, body)


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
