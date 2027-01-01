"""Made-up machines and model sheets for the engine planner's tests.

No real model stands behind them. Their amounts follow the planner's own
worked example: a working set, weights and step times for three sizes.
"""
from __future__ import annotations

from collections.abc import Sequence

from dgx_monarch.engine.api import OPERATIONS, PLAIN, Basis, ExchangeKind, KernelChoice, MemoryLine
from dgx_monarch.engine.planner import (
    BufferLine,
    CountLine,
    ExchangeLine,
    Growth,
    JobSize,
    LaneCost,
    Level,
    MachineFacts,
    ModelSheet,
    Place,
    Size,
    StageCost,
    StepGroup,
    TimeCard,
    When,
)

GIB = 1024**3
TOKENS = {"small": 30_470, "large": 72_547, "long": 94_311}
STEPS = 16
AFTER = {"small": 12.7, "large": 14.0, "long": 19.5}
RESERVE = {"small": 6.9, "large": 6.6, "long": 5.6}
# Seconds per step at the quick end for attention, experts, dense, streams and
# cable, and the sum at the slow end.
LANES = {
    ("light", "small"): ((8.84, 12.96, 4.1, 1.2, 0.6), 29.7),
    ("middle", "large"): ((49.4, 25.2, 9.7, 2.7, 1.4), 103.7),
    ("full", "long"): ((83.4, 24.4, 12.7, 3.5, 1.8), 157.5),
}
_LANE_KINDS = (("attention", Growth.ROWS_TIMES_TOKENS, True), ("experts", Growth.PARTS, True),
               ("dense", Growth.ROWS, True), ("streams", Growth.ROWS, True), ("cable", Growth.ROWS, False))


def gib(amount: float) -> int:
    return round(amount * GIB)


def machine(name: str = "a", *, limit: float = 111.0, used: float = 10.4, read: float = 5.0e9,
            pace: float = 1.0) -> MachineFacts:
    return MachineFacts(name, gib(max(121.62, limit)), gib(limit), gib(used), Basis.MEASURED, read, pace)


def machines(count: int) -> list[MachineFacts]:
    return [machine(name) for name in "abcdefgh"[:count]]


def job(size: str, *, tokens: int | None = None, steps: int = STEPS) -> JobSize:
    return JobSize(size, tokens or TOKENS[size], steps)


def lanes(quick: Sequence[float], slow_sum: float) -> tuple[LaneCost, ...]:
    """Lanes whose quick ends are given and whose slow ends add up to ``slow_sum``."""
    ratio = slow_sum / sum(quick)
    return tuple(LaneCost(name, seconds, seconds * ratio, growth, paced)
                 for (name, growth, paced), seconds in zip(_LANE_KINDS, quick, strict=True))


def time_card(level: str, size: str, *, count: int = 2, share: float = 1.0) -> TimeCard:
    """One group of equal steps. ``share`` scales the times for another number of machines."""
    quick, slow = LANES[level, size]
    tokens = TOKENS[size]
    group = StepGroup("all steps", None, lanes([seconds * share for seconds in quick], slow * share))
    return TimeCard(level, size, count, tokens, tokens - 1_000, tokens + 2_500, (group,))


def buffers() -> tuple[BufferLine, ...]:
    """The five named working buffers, fitted to 11.89 GiB for the large size on two machines."""
    def per_token(amount: float) -> int:
        return round(gib(amount) / TOKENS["large"])
    return (
        BufferLine("residual streams", bytes_per_row=2 * per_token(3.32)),
        BufferLine("keys, values and attention result", bytes_per_token=per_token(1.38)),
        BufferLine("expert inputs and results", bytes_per_token=per_token(1.68)),
        BufferLine("one expert piece", bytes_per_token=per_token(3.30)),
        BufferLine("middle of the dense layers", bytes_per_row=2 * per_token(2.21)),
    )


def level(name: str, layer: float, slots: int, *, held: float = 34.8) -> Level:
    """``layer`` is one bank layer's GiB on each of two machines, which is 8 of 16 parts."""
    return Level(name, gib(held), round(gib(layer) / 8), slots, buffers(),
                 tuple(KernelChoice(name, PLAIN) for name in OPERATIONS))


def size(name: str, *, decode: float | None = 20.0) -> Size:
    return Size(name, TOKENS[name], STEPS,
                (MemoryLine("runtime and what nobody named", gib(RESERVE[name]), Basis.ASSUMED),),
                (StageCost("text", When.BEFORE, Place.EACH, gib(4.0), 20.0),
                 StageCost("picture", When.AFTER, Place.FIRST, None if decode is None else gib(decode), AFTER[name])))


def sheet(**changes: object) -> ModelSheet:
    """Forty layers, 36 of them with a bank of 16 parts, in three levels and three sizes."""
    values: dict[str, object] = {
        "model": "made-up", "layers": 40, "bank_layers": tuple(range(2, 38)), "parts": 16,
        "exchanges": (ExchangeLine("keys and values", ExchangeKind.GATHER_ROWS, tuple(range(40)), 1_000),
                      ExchangeLine("expert inputs", ExchangeKind.SWAP_PARTS, tuple(range(2, 38)), 1_600),
                      ExchangeLine("expert results", ExchangeKind.SWAP_BACK, tuple(range(2, 38)), 1_600),
                      ExchangeLine("prediction", ExchangeKind.GATHER_ROWS, None, 200)),
        "counts": (CountLine("routed rows", 16 * 8 * 36),),
        "levels": (level("light", 3.375, 3), level("middle", 6.035, 2), level("full", 12.0, 2)),
        "sizes": (size("small"), size("large"), size("long")),
        "times": tuple(time_card(*key) for key in LANES),
    }
    return ModelSheet(**{**values, **changes})  # type: ignore[arg-type]
