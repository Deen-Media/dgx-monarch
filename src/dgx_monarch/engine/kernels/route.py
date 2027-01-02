"""The choice of experts: from the logits of each row and head, the best experts and how much each counts.

``choose`` is the fast twin of ``ops.route_by_logistic`` behind its product with
the router. A score is the logistic function of a logit, in FP32. The bias steers the
choice and is in no share.

* The experts with the largest score plus bias win. Between equal ones the lower
  number wins, and minus zero equals zero, as in the plain twin's stable sort. The
  kernel looks for the largest eight times over, each time among those that are left.
* The chosen stand in rising order, because their answers are added in this order.
  Their scores are added best first.
* A row and head with a score plus bias that is no finite number has no choice. A
  kernel cannot refuse it, so it marks them: experts 0, 1, 2 and so on, which are safe
  to read, and shares that are no numbers. The plain twin does the same with
  ``mark_lost``, as plain maths ask it to. Their answer is then no number either, and
  ``RowWork.need_finite`` finds it. A logit without an end has a score of 0 or 1, which
  is a number. So whoever calls this looks at the vectors before the product too.
"""
# Triton builds a longer tuple by adding only, and its tuples change their length.
# ruff: noqa: RUF005
# mypy: disable-error-code="assignment"
from __future__ import annotations

import functools
from typing import Any

import torch
from torch import Tensor

from .card import KernelCard
from .small_passes import SETTINGS, WARPS, check_tensor
from .triton_parts import launch

CHOICE_TILE = 8  # pairs of row and head in one block


@functools.lru_cache(maxsize=1)
def kernels() -> Any:
    """The Triton kernel of ``choose``."""
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def logistic(value):
        """By the library's exponential and a rounded division, as torch does it."""
        return tl.div_rn(1.0, 1.0 + libdevice.exp(-value))

    @triton.jit(do_not_specialize=("count",))
    def choose_kernel(logits, bias, experts, shares, row_step, head_step, count, factor, floor, HEADS: tl.constexpr,
                      EXPERTS: tl.constexpr, CHOSEN: tl.constexpr, ON_LOGIT: tl.constexpr, BM: tl.constexpr):
        wished = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        inside = wished < count
        number = tl.minimum(wished, count - 1)  # behind the end the last one again, and it is not stored
        head = number % HEADS
        place = number // HEADS * row_step + head * head_step
        line = tl.arange(0, EXPERTS)[None, :]
        key = tl.load(logits + place[:, None] + line)
        if not ON_LOGIT:
            key = logistic(key)
        key = key + tl.load(bias + head[:, None] * EXPERTS + line)
        good = tl.min((tl.abs(key) < float("inf")).to(tl.int32), axis=1) > 0
        key = tl.where(good[:, None], key, 0.0)  # so that every row finds an expert that is there
        total = tl.zeros((BM,), dtype=tl.float32)
        found, scores = (), ()
        for _rank in tl.static_range(CHOSEN):
            best = tl.argmax(key, axis=1, tie_break_left=True)
            key = tl.where(line == best[:, None], float("-inf"), key)
            score = logistic(tl.load(logits + place + best))
            total = total + score
            found, scores = found + (best,), scores + (score,)
        total = tl.where(total < floor, floor, total)
        for rank in tl.static_range(CHOSEN):
            before = tl.zeros((BM,), dtype=tl.int32)
            for other in tl.static_range(CHOSEN):
                before += (found[other] < found[rank]).to(tl.int32)
            to = number * CHOSEN + tl.where(good, before, rank)
            tl.store(experts + to, tl.where(good, found[rank], rank), mask=inside)
            tl.store(shares + to, tl.where(good, tl.div_rn(factor * scores[rank], total), float("nan")), mask=inside)

    return choose_kernel


def choose(logits: Tensor, bias: Tensor, chosen: int, factor: float, floor: float, bias_on_logit: bool
           ) -> tuple[Tensor, Tensor]:
    """Return the chosen experts, INT32 and rising, and their FP32 shares, both [rows, heads, chosen].

    ``logits`` are FP32 [rows, heads, experts] and ``bias`` FP32 [heads, experts]. The logits may also lie head by
    head in memory, as a product of all heads gives them, turned with ``transpose(0, 1)``. The other arguments are
    those of ``ops.route_by_logistic``.
    """
    if logits.dim() != 3 or logits.dtype != torch.float32 or logits.stride(2) != 1:
        raise ValueError(f"logits must be FP32 [rows, heads, experts] with the experts side by side, not "
                         f"{tuple(logits.shape)} of {logits.dtype}")
    rows, heads, experts = logits.shape
    if experts & (experts - 1) or not 1 <= chosen <= experts:
        raise ValueError(f"cannot choose {chosen} of {experts} experts; this kernel needs a power of two of them")
    check_tensor("bias", bias, (heads, experts), torch.float32)
    numbers = torch.empty(rows, heads, chosen, dtype=torch.int32, device=logits.device)
    shares = torch.empty(rows, heads, chosen, dtype=torch.float32, device=logits.device)
    launch(kernels(), -(-rows * heads // CHOICE_TILE), logits, bias, numbers, shares, logits.stride(0), logits.stride(1),
           rows * heads, factor, floor, HEADS=heads, EXPERTS=experts, CHOSEN=chosen, ON_LOGIT=bias_on_logit,
           BM=CHOICE_TILE, num_warps=WARPS)
    return numbers, shares


CARD = KernelCard(
    name="choose-fp32",
    part="choose",
    shapes="logits [rows, heads, experts], a power of two of experts, bias [heads, experts]",
    formats=("fp32 logits and bias",),
    arithmetic="FP32 scores and shares, the lower expert between equal scores, scores added best first",
    twin="ops.route_by_logistic",
    row_multiple=1,
    settings={**SETTINGS, "pairs_of_row_and_head_per_block": CHOICE_TILE},
)
