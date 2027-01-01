"""A18: the small passes between the large products, in the engine's form and in plain torch a few rows at a time.

The passes are the norm and turn of queries and keys, the head gates, the gated
activation, the sum of three parts, and the choice of experts. Torch works on a
piece of the rows, so that the FP32 numbers between its calls stay in the GPU's
cache. A kernel has to be clearly quicker than the best piece size to be worth
its code: by 0.1 s in a step of 40 layers. The head gates have none.

First the numbers, on a few rows with hard ones among them, against FP64 and
against the plain operations. Then, for each row count:

* equal bytes for a second run, for rows in another order and for uneven shares cut at multiples of 128;
* the bytes of the plain operations for every pass that promises them, and the same choice of experts;
* the time of every form, with the memory traffic that the pass cannot avoid and what its calls cost in a step.
"""
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Iterator, Sequence
from itertools import pairwise
from typing import Any

import torch
from torch import Tensor

from dgx_monarch.engine import ops
from dgx_monarch.engine.kernels import route, small_passes, turned_heads
from dgx_monarch.engine.rows import BLOCK_ROWS

from . import kernel_bench as kb

BF16, FP32 = torch.bfloat16, torch.float32
ROWS = (15_360, 28_800, 36_352)
PIECES = (128, 512, 2048)  # rows that plain torch takes at a time
NUMBER_ROWS = 2_059  # not a multiple of anything
CLASSES, WIDTH, HEAD, PAIRS = 3, 6144, 128, 48
EXPERT_HEADS, EXPERTS, CHOSEN = 16, 256, 8  # all heads on my rows are as much work as half of them on the rows of two
SMALL, FACTOR, FLOOR = 1e-6, 5.16, 1e-12
NUMBERS = ops.Activation(limit=7.0, slope=1.702, shift=1.0)
LAYOUT = "gate half first"
# Against FP64: how many values may round to another BF16 number, how far one may lie if it is more than two steps
# away, and how far a share may lie, as a part of the factor.
VALUES_ALLOWED, FAR_ALLOWED, SHARES_ALLOWED = 1e-3, 1e-5, 1e-6
WORTH_S = 0.1
Rows = dict[str, Tensor]
Run = Callable[[Rows], tuple[Tensor, ...]]


@dataclasses.dataclass(frozen=True)
class SmallPass:
    """One pass: its tensors with the rows first, and every way to run it. ``calls`` is how often a step has it."""

    calls: int
    make: Callable[[int, torch.Generator], Rows]
    fast: Run
    plain: Run  # the plain operations, rounded where the model rounds
    wide: Run  # the same in FP64
    in_torch: Callable[[Rows, int], tuple[Tensor, ...]]
    moved: int  # bytes of a row that any form has to read or write
    same_as_plain: bool = True  # whether the engine's form promises the bytes of the plain operations
    kernel: bool = True  # whether that form is a kernel, and not torch


def normal(source: torch.Generator, *size: int, dtype: torch.dtype = FP32) -> Tensor:
    """Normal random numbers on the generator's device."""
    return torch.randn(*size, generator=source, dtype=dtype, device=source.device)


def pieces(rows: int, size: int) -> Iterator[slice]:
    """The rows in pieces of ``size``."""
    return (slice(start, min(start + size, rows)) for start in range(0, rows, size))


def new(rows: int, *size: int, like: Tensor, dtype: torch.dtype = BF16) -> Tensor:
    """Room for a result."""
    return torch.empty(rows, *size, dtype=dtype, device=like.device)


# The norm and the turn.
@functools.cache
def scales_for(device: torch.device) -> Tensor:
    """A scale for each class, the same at every call."""
    return 1.0 + 0.1 * normal(torch.Generator(device).manual_seed(1), CLASSES, HEAD)


def turning(heads: int, row_step: int) -> SmallPass:
    """Queries or keys of ``heads`` heads, as a part of a product that is ``row_step`` numbers wide."""
    def make(rows: int, source: torch.Generator) -> Rows:
        found = normal(source, rows, row_step, dtype=BF16)[:, :heads * HEAD].unflatten(1, (heads, HEAD))
        return {"heads": found, "classes": torch.randint(0, CLASSES, (rows,), generator=source, device=source.device,
                                                         dtype=torch.int32), "angles": 40.0 * normal(source, rows, PAIRS)}

    def fast(rows: Rows) -> tuple[Tensor, ...]:
        return (turned_heads.turned(rows["heads"], scales_for(rows["heads"].device), rows["classes"], SMALL,
                                    rows["angles"], PAIRS, PAIRS),)

    def plain(rows: Rows) -> tuple[Tensor, ...]:
        normed = ops.rms_norm_by_class(rows["heads"], scales_for(rows["heads"].device), rows["classes"].long(), SMALL)
        return (ops.rotate_pairs(normed, rows["angles"], range(PAIRS), range(PAIRS, 2 * PAIRS)).to(BF16),)

    def wide(rows: Rows) -> tuple[Tensor, ...]:
        value, angle = rows["heads"].double(), rows["angles"].double()[:, None]
        value = value * (value.square().mean(-1, keepdim=True) + SMALL).rsqrt()
        value = value * scales_for(value.device).double()[rows["classes"].long()][:, None]
        return (ops.rotate_halves(value, angle.cos(), angle.sin()),)

    def in_torch(rows: Rows, size: int) -> tuple[Tensor, ...]:
        answer, scales = new(len(rows["heads"]), heads, HEAD, like=rows["heads"]), scales_for(rows["heads"].device)
        for part in pieces(len(answer), size):
            value, angle, out = rows["heads"][part].float(), rows["angles"][part][:, None], answer[part]
            over = value.square().mean(-1, keepdim=True).add_(SMALL).rsqrt_()
            value.mul_(over).mul_(scales[rows["classes"][part]][:, None])
            first, second, rest = value.split([PAIRS, PAIRS, HEAD - 2 * PAIRS], dim=-1)
            cos, sin = angle.cos(), angle.sin()
            torch.addcmul(first * cos, second, sin, value=-1.0, out=out[..., :PAIRS])
            torch.addcmul(second * cos, first, sin, out=out[..., PAIRS:2 * PAIRS])
            out[..., 2 * PAIRS:] = rest
        return (answer,)

    return SmallPass(40, make, fast, plain, wide, in_torch, 4 * heads * HEAD, same_as_plain=False)


# The head gates.
def gating() -> SmallPass:
    """64 heads and a gate for each. The engine's own form is one call of torch; the other keeps FP32 in between."""
    def make(rows: int, source: torch.Generator) -> Rows:
        return {"heads": normal(source, rows, 64, HEAD, dtype=BF16), "gates": 3.0 * normal(source, rows, 64)}

    def in_torch(rows: Rows, size: int) -> tuple[Tensor, ...]:
        answer = new(len(rows["heads"]), 64, HEAD, like=rows["heads"])
        for part in pieces(len(answer), size):
            answer[part] = rows["heads"][part].float().mul_(torch.sigmoid(rows["gates"][part])[..., None])
        return (answer,)

    return SmallPass(40, make, lambda rows: (turned_heads.gate_heads(**rows),),
                     lambda rows: (ops.gate_heads(rows["heads"], rows["gates"]).to(BF16),),
                     lambda rows: (rows["heads"].double() * torch.sigmoid(rows["gates"].double())[..., None],),
                     in_torch, 4 * 64 * HEAD, kernel=False)


# The gated activation.
def activating(hidden: int, calls: int) -> SmallPass:
    """The product of a fused matrix, with ``hidden`` gate and as many up values."""
    def make(rows: int, source: torch.Generator) -> Rows:
        return {"product": 4.0 * normal(source, rows, 2 * hidden, dtype=BF16)}

    def wide(rows: Rows) -> tuple[Tensor, ...]:
        low, held = rows["product"].double().chunk(2, dim=1)
        low, held = low.clamp(max=NUMBERS.limit), held.clamp(-NUMBERS.limit, NUMBERS.limit)
        return (low * torch.sigmoid(NUMBERS.slope * low) * (held + NUMBERS.shift),)

    def in_torch(rows: Rows, size: int) -> tuple[Tensor, ...]:
        answer = new(len(rows["product"]), hidden, like=rows["product"])
        for part in pieces(len(answer), size):
            gate, up = rows["product"][part].chunk(2, dim=1)
            low = gate.float().clamp_(max=NUMBERS.limit)
            opened = torch.mul(low, NUMBERS.slope).sigmoid_().mul_(low)
            torch.mul(opened, up.float().clamp_(-NUMBERS.limit, NUMBERS.limit).add_(NUMBERS.shift), out=answer[part])
        return (answer,)

    def plain(rows: Rows) -> tuple[Tensor, ...]:
        return (torch.cat([ops.clamped_gate(*ops.split_fused(rows["product"][part], LAYOUT), NUMBERS).to(BF16)
                           for part in pieces(len(rows["product"]), 4096)]),)

    return SmallPass(calls, make, lambda rows: (small_passes.gated(rows["product"], LAYOUT, *NUMBERS),), plain, wide,
                     in_torch, 6 * hidden)


# The sum of the routed, the shared and the class part.
def adding() -> SmallPass:
    """Three parts of one row, all with the factor 1."""
    names = ("routed", "shared", "of_class")

    def make(rows: int, source: torch.Generator) -> Rows:
        return {name: normal(source, rows, WIDTH, dtype=BF16) for name in names}

    def summed(rows: Rows, dtype: torch.dtype) -> Tensor:
        return rows["routed"].to(dtype) + rows["shared"].to(dtype) + rows["of_class"].to(dtype)

    def in_torch(rows: Rows, size: int) -> tuple[Tensor, ...]:
        """Two calls a piece. The FP32 number 1 makes the first one add two BF16 parts in FP32, without a copy of either."""
        answer = new(len(rows["routed"]), WIDTH, like=rows["routed"])
        one, room = torch.ones(1, 1, device=answer.device), new(min(size, len(answer)), WIDTH, like=answer, dtype=FP32)
        for part in pieces(len(answer), size):
            out = answer[part]
            both = torch.addcmul(rows["routed"][part], rows["shared"][part], one, out=room[:len(out)])
            torch.add(both, rows["of_class"][part], out=out)
        return (answer,)

    return SmallPass(36, make, lambda rows: (small_passes.add_up([rows[name] for name in names], (1.0,) * 3),),
                     lambda rows: (summed(rows, FP32).to(BF16),), lambda rows: (summed(rows, torch.float64),), in_torch,
                     8 * WIDTH)


# The choice of experts.
@functools.cache
def bias_for(device: torch.device) -> Tensor:
    """A bias for each head and expert, a multiple of 1/64, so that equal scores often stay equal."""
    return torch.round(6.0 * normal(torch.Generator(device).manual_seed(2), EXPERT_HEADS, EXPERTS)) / 64.0


def shares_of(scores: Tensor, experts: Tensor) -> Tensor:
    """The shares of the chosen experts [..., chosen], in the type of the scores."""
    chosen = scores.gather(-1, experts)
    return FACTOR * chosen / chosen.sum(-1, keepdim=True).clamp(min=FLOOR)


def plain_choice(logits: Tensor, bias: Tensor, on_logit: bool) -> tuple[Tensor, Tensor]:
    """The stable sort of ``ops``, its experts in rising order, and their shares."""
    scores = torch.sigmoid(logits)
    experts = ops.top_k_experts((logits if on_logit else scores) + bias, CHOSEN).sort(dim=-1).values
    return experts.int(), shares_of(scores, experts)


def routing() -> SmallPass:
    """Random logits. A quarter of the rows has whole numbers in steps of a half, which are full of ties."""
    def make(rows: int, source: torch.Generator) -> Rows:
        logits = 3.0 * normal(source, rows, EXPERT_HEADS, EXPERTS)
        logits[::4] = torch.round(2.0 * logits[::4]) / 2.0
        return {"logits": logits}

    def fast(rows: Rows) -> tuple[Tensor, ...]:
        return route.choose(rows["logits"], bias_for(rows["logits"].device), CHOSEN, FACTOR, FLOOR, False)

    def plain(rows: Rows) -> tuple[Tensor, ...]:
        return plain_choice(rows["logits"], bias_for(rows["logits"].device), False)

    def wide(rows: Rows) -> tuple[Tensor, ...]:
        """The plain choice, since a choice in FP64 would be another one, with its shares in FP64."""
        experts = plain(rows)[0]
        return experts, shares_of(torch.sigmoid(rows["logits"].double()), experts.long())

    def in_torch(rows: Rows, size: int) -> tuple[Tensor, ...]:
        """One whole number for each score, which rises with the score and falls with the number of the expert."""
        experts, shares = (new(len(rows["logits"]), EXPERT_HEADS, CHOSEN, like=rows["logits"], dtype=dtype)
                           for dtype in (torch.int32, FP32))
        bias, last = bias_for(experts.device), EXPERTS - 1 - torch.arange(EXPERTS, device=experts.device)
        for part in pieces(len(experts), size):
            scores = torch.sigmoid(rows["logits"][part])
            bits = (scores + bias).add_(0.0).view(torch.int32)  # adding zero turns minus zero into zero
            key = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).long().mul_(EXPERTS).add_(last)
            found = key.topk(CHOSEN, dim=-1, sorted=False).indices.sort(dim=-1).values
            experts[part], shares[part] = found.int(), shares_of(scores, found)
        return experts, shares

    return SmallPass(36, make, fast, plain, wide, in_torch, EXPERT_HEADS * (4 * EXPERTS + 8 * CHOSEN), same_as_plain=False)


def tied_logits(source: torch.Generator) -> dict[str, Tensor]:
    """Logits [EXPERT_HEADS, EXPERTS] with every kind of tie, and some that only look like one."""
    size, line = (EXPERT_HEADS, EXPERTS), torch.arange(EXPERTS, device=source.device)
    step = torch.nextafter(torch.ones((), device=source.device), torch.tensor(2.0, device=source.device))
    found = {
        "all equal": torch.zeros(EXPERTS), "all equal below zero": torch.full((EXPERTS,), -3.25),
        "both zeros": torch.where(line % 3 == 0, 0.0, -0.0), "every second": (line % 2).float(),
        "seven and the rest": torch.where(line % 37 == 5, 2.0 + line, 1.0), "last place": torch.where(line % 2 == 0, 1.0, step),
        "all scores one": 30.0 + line, "all scores zero": -200.0 - line, "rising": line / 64.0, "falling": -line / 64.0,
        # Scores below the smallest normal number, which a kernel that flushes them would take for equal.
        "very small scores": -88.5 + line / 256.0, "equal after rounding only": 14.0 + line * 2.0**-20,
    }
    made = {name: logits.to(source.device).expand(size).clone() for name, logits in found.items()}
    return made | {"steps of a half": torch.round(4.0 * normal(source, *size)) / 2.0,
                   "steps of one": torch.round(normal(source, *size))}


def check_ties(bench: kb.Bench, seed: int) -> None:
    """Every kind of tie with both places of the bias, and rows without a number, which must be marked and no others."""
    source = torch.Generator(bench.device).manual_seed(seed)
    kinds = tied_logits(source)
    logits, bias = torch.stack([*kinds.values()]), bias_for(source.device).clone()
    bias[0], bias[1] = 0.0, -0.0
    lost = normal(source, 4, EXPERT_HEADS, EXPERTS)
    lost[0, :, 200], lost[1, :, 3], lost[2, :, 7] = float("nan"), float("inf"), float("-inf")
    for on_logit in (False, True):
        found, wanted = route.choose(logits, bias, CHOSEN, FACTOR, FLOOR, on_logit), plain_choice(logits, bias, on_logit)
        wrong = [name for name, one, other in zip(kinds, *(each[0] for each in (found, wanted)), strict=True)
                 if not torch.equal(one, other)]
        experts, shares = route.choose(lost, bias, CHOSEN, FACTOR, FLOOR, on_logit)
        marked = shares.isnan().all(-1).all(-1) & (experts == torch.arange(CHOSEN, device=experts.device)).all(-1).all(-1)
        # An endless logit has a score of 0 or 1. It is no fault unless the bias is added to the logit itself.
        right = marked.tolist() == [True, on_logit, on_logit, False] and bool(shares[~marked].isfinite().all())
        bench.result(f"ties with the bias on the {'logit' if on_logit else 'score'}", {"kinds": list(kinds)},
                     [kb.Mark("kinds with another choice", 0.0, len(wrong), "kinds"),
                      kb.equal_mark("rows without a number are marked, and no others", right)], notes={"wrong": wrong})


PASSES = {"turned queries": turning(64, 80 * HEAD), "turned keys": turning(8, 80 * HEAD), "head gates": gating(),
          "gated, experts": activating(2048, 72), "gated, dense": activating(16_384, 4), "sum": adding(),
          "choice": routing()}


def make_hard(rows: Rows) -> None:
    """Overwrite the first rows of every BF16 tensor: zeros, very small, large, one inf, one that is no number."""
    for tensor in rows.values():
        if tensor.dtype == BF16:
            tensor[0] = 0.0
            tensor[1], tensor[2] = tensor[1] * 1e-30, tensor[2] * 1e15
            tensor[3].view(-1)[5], tensor[4].view(-1)[7] = float("inf"), float("nan")


def distance(found: Tensor, wanted: Tensor) -> dict[str, float]:
    """How two BF16 results differ: the part of the values, and the largest difference beyond two steps."""
    def order(tensor: Tensor) -> Tensor:
        bits = tensor.view(torch.int16).int()
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    finite = found.isfinite() & wanted.isfinite()
    steps = (order(found) - order(wanted)).abs() * finite
    far = (found.double() - wanted.double()).abs()[steps > 2]
    return {"differs in": float((steps > 0).double().mean()), "far": float(far.max()) if far.numel() else 0.0,
            "finite in one only": float((found.isfinite() != wanted.isfinite()).sum())}


def check_numbers(bench: kb.Bench, name: str, work: SmallPass, seed: int) -> None:
    """One pass on a few rows, against FP64 and the plain operations."""
    rows = work.make(NUMBER_ROWS, torch.Generator(bench.device).manual_seed(seed))
    make_hard(rows)
    found, plain, wide = work.fast(rows), work.plain(rows), work.wide(rows)
    if name == "choice":
        apart = float((found[1].double() - wide[1]).abs().max()) / FACTOR
        marks = [kb.equal_mark("the choice of the plain operation", kb.same_bytes(found[0], plain[0])),
                 kb.Mark("shares from FP64", SHARES_ALLOWED, apart, "of the factor")]
        notes: dict[str, Any] = {"shares_from_plain": float((found[1] - plain[1]).abs().max())}
    else:
        usual = {kind: distance(found[0][5:], other[0][5:].to(BF16)) for kind, other in (("FP64", wide), ("plain", plain))}
        hard = distance(found[0][:5], plain[0][:5])
        marks = [mark for kind, said in usual.items() for mark in (
            kb.Mark(f"values that differ from {kind}", VALUES_ALLOWED, said["differs in"], "of all"),
            kb.Mark(f"difference from {kind} beyond two steps", FAR_ALLOWED, said["far"], ""))]
        marks.append(kb.Mark("finite in one only", 0.0, hard["finite in one only"] + usual["plain"]["finite in one only"],
                             "values"))
        notes = {"usual_rows": usual, "hard_rows": hard, "plain_from_FP64": distance(plain[0][5:], wide[0][5:].to(BF16))}
    bench.result(f"numbers {name}", {"rows": NUMBER_ROWS}, marks, notes=notes)


def shares_of_rows(rows: int) -> list[slice]:
    """Three very uneven shares, cut at multiples of the block."""
    first = BLOCK_ROWS
    return [slice(*each) for each in pairwise((0, first, first + rows // 3 // BLOCK_ROWS * BLOCK_ROWS, rows))]


def check_bytes(bench: kb.Bench, case: str, work: SmallPass, rows: Rows, seed: int) -> None:
    """A second run, other places and uneven shares must give the same bytes."""
    whole, count = work.fast(rows), len(next(iter(rows.values())))
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed)).to(whole[0].device)

    def agree(which: Tensor | slice) -> bool:
        found = work.fast({name: tensor[which] for name, tensor in rows.items()})
        return all(kb.same_bytes(one, all_[which]) for one, all_ in zip(found, whole, strict=True))

    marks = [kb.equal_mark("equal bytes in a second run", agree(slice(None))),
             kb.equal_mark("equal bytes for shuffled rows", agree(order)),
             kb.equal_mark("equal bytes for uneven shares", all(agree(share) for share in shares_of_rows(count)))]
    plain = work.plain(rows)
    if work.same_as_plain or len(plain) > 1:
        marks.append(kb.equal_mark("the bytes of the plain operation" if work.same_as_plain else
                                   "the choice of the plain operation", kb.same_bytes(whole[0], plain[0])))
    bench.result(f"bytes {case}", {"rows": count}, marks, notes={"digest": kb.digest(*whole)})


def time_forms(bench: kb.Bench, case: str, work: SmallPass, rows: Rows, sizes: Sequence[int]) -> None:
    """The time of every form of one pass, and whether the engine's own is worth its code."""
    count = len(next(iter(rows.values())))
    forms: dict[str, Callable[[], object]] = {"engine": lambda: work.fast(rows)}
    forms |= {f"torch by {size}": lambda size=size: work.in_torch(rows, size) for size in (*sizes, count)}
    step: dict[str, float] = {}
    for form, run in forms.items():
        timing = bench.timed(run)
        median = timing.spread["median"]
        step[form], speed = work.calls * median / 1000, count * work.moved / median / 1e6
        bench.result(f"time {case} {form}", {"rows": count, "form": form}, [], timing,
                     notes={"step_s": step[form], "bytes_moved_at_least": count * work.moved, "gb_per_s": speed},
                     remark=f"{work.calls} in a step take {step[form]:.3f} s; {speed:.0f} GB/s")
    best = min((form for form in step if form != "engine"), key=lambda form: step[form])
    saved = step[best] - step["engine"]
    verdict = f", {'enough' if saved >= WORTH_S else 'not enough'} for a kernel" if work.kernel else ""
    bench.result(f"choice {case}", {"rows": count}, [], notes={"step_s": step, "best_torch": best, "saved_s": saved},
                 remark=f"the engine's form saves {saved:.3f} s a step over {best}{verdict}")


def measure(bench: kb.Bench, args: Any) -> None:
    """Numbers first, then bytes and times for each row count."""
    for name in args.passes:
        check_numbers(bench, name, PASSES[name], args.seed)
        if name == "choice":
            check_ties(bench, args.seed)
        bench.clean()
    for name in args.passes:
        for count in args.rows:
            rows = PASSES[name].make(count, torch.Generator(bench.device).manual_seed(args.seed))
            check_bytes(bench, f"{name} {count}", PASSES[name], rows, args.seed)
            bench.clean()
            time_forms(bench, f"{name} {count}", PASSES[name], rows, args.pieces)
            del rows
            bench.clean()


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a18", __doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=list(ROWS))
    parser.add_argument("--passes", nargs="+", choices=tuple(PASSES), default=list(PASSES))
    parser.add_argument("--pieces", nargs="+", type=int, default=list(PIECES), help="rows that torch takes at a time")
    parser.set_defaults(seconds=1.0)
    args = parser.parse_args(argv)
    # The dense activation is the largest: 96 KiB a row in BF16, and in one piece five FP32 tensors beside it.
    memory = max(args.rows) * (12 * 16_384 + 6 * 4 * 16_384) + 4 * kb.GIB
    timings = len(args.passes) * len(args.rows) * (len(args.pieces) + 2)
    return kb.run("benchmark.engine.a18_small_passes", args, argv, memory, min(4.0, timings * (args.seconds + 1.0) / 60),
                  lambda bench: measure(bench, args))


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
