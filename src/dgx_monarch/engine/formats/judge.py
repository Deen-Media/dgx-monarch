"""The error tool: is this reading of a format the right one?

Several readings of the same stored bytes are compared with the original
weights. A wrong reading does not always look wild: a wrong order of scales
gives 25 to 58 percent and can pass for a right 2-bit one. So a reading is
accepted only if its error lies in the band of its own bits AND every other
reading has at least twice that error (S-FMT-6).

Two kinds of right readings cannot pass that. Some readings differ in a few
weights or only in their scales, and then no error is twice another. And some
files lie outside the estimated bands. For both there is ``pull``: it asks how
much of the original a rival still explains beside the winner. 0 means the
winner has it all, 1 the rival, and near one half both are wrong in the same
way. It needs no band and does not depend on how coarse the code is.

Pull sees only the rivals it is given. So a reading that is accepted by it must
also be straight (``bend``): a limit that cuts numbers off, or a wrong level,
bends the line from the restored to the original weights.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import torch

# Percent, from S-FMT-6. The table says "about 1, FP8 somewhat more" for 8 bits;
# the two 8-bit bands around it are ours.
BANDS: Mapping[str, tuple[float, float]] = {
    "16": (0.0, 0.0),
    "int8": (0.3, 2.0),
    "fp8": (1.0, 4.0),
    "5-6": (3.0, 7.0),
    "4": (7.0, 12.0),
    "4 by row": (10.0, 16.0),
    "3": (13.0, 22.0),
    "2": (25.0, 40.0),
    "1.5": (38.0, 52.0),
    "1": (50.0, 62.0),
}
FACTOR = 2.0
# Half way between "the winner has it all" (0) and "both are wrong" (one half). Ours, set before the first run.
PULL = 0.25
# The best factor on a right reading. Error feedback and calibration move it a little. Ours.
GAIN = (0.8, 1.25)
# Largest distance from the straight line, in units of the typical weight of a row. Ours, added when one set
# passed the pull with a rule that cut its largest weights (bend 0.2). Not moved afterwards.
BEND = 0.1


class State(StrEnum):
    """What a comparison of readings shows."""

    PROVEN = "proven"
    NOT_PROVEN = "not_proven"
    WRONG_RULE = "wrong_rule"


def _pair(restored: torch.Tensor, original: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if restored.shape != original.shape:
        raise ValueError(f"restored {list(restored.shape)} and original {list(original.shape)} differ in shape")
    a, b = restored.to(torch.float64), original.to(torch.float64)
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("a weight is not a finite number")
    if not bool(b.any()):
        raise ValueError("the original is all zero, so there is no relative error")
    return a, b


def relative_error(restored: torch.Tensor, original: torch.Tensor) -> float:
    """Length of the difference over length of the original, in percent."""
    a, b = _pair(restored, original)
    return 100 * float((a - b).norm() / b.norm())


def gain(restored: torch.Tensor, original: torch.Tensor) -> float:
    """The one factor on the restored weights that fits best. Far from 1, a factor was left out."""
    a, b = _pair(restored, original)
    return float((a * b).sum() / (a * a).sum()) if bool(a.any()) else math.nan


def pull(winner: torch.Tensor, rival: torch.Tensor, original: torch.Tensor) -> float:
    """Share of the original that goes to ``rival`` when both readings explain it together.

    The original is written as a x winner + b x rival with the least error, and
    the answer is |b| / (|a| + |b|). NaN when the rival is the winner times one
    number: then only ``gain`` can tell them apart.
    """
    a, c = _pair(winner, original)
    b, _ = _pair(rival, original)
    aa, bb, ab = float((a * a).sum()), float((b * b).sum()), float((a * b).sum())
    rest = aa * bb - ab * ab
    if rest <= 1e-9 * aa * bb:
        return math.nan
    ac, bc = float((a * c).sum()), float((b * c).sum())
    one, other = abs(ac * bb - bc * ab), abs(bc * aa - ac * ab)
    return other / (one + other) if one + other else math.nan


def bend(restored: torch.Tensor, original: torch.Tensor, parts: int = 32) -> float:
    """How far the original leaves the straight line over the restored weights.

    Both in the turned form, where the levels are. Each row is measured in its
    own typical size. The weights are sorted by their restored value and cut
    into equal parts, and the mean of the original in each part is compared with
    the best line through 0. Most right readings stay below 0.08. A coder that
    saves bits below 2 bits a weight bends the line too, because it prefers 0
    and the small numbers: 0.14 was seen at 1.6 bits. There the test refuses
    what may be right.
    """
    a, b = _pair(restored, original)
    size = a.square().mean(-1, keepdim=True).sqrt()
    used = (size > 0).expand_as(a)
    x, place = (a / size.where(size > 0, 1))[used].sort()
    y = (b / size.where(size > 0, 1))[used][place]
    line = float((x * y).sum() / (x * x).sum())
    return max(abs(float(v.mean() - line * u.mean())) for u, v in zip(x.chunk(parts), y.chunk(parts), strict=True))


def error_by_position(restored: torch.Tensor, original: torch.Tensor, group: int, axis: int = -1) -> torch.Tensor:
    """Error in percent at each place inside groups of ``group`` along ``axis``.

    Measured against the mean length of the original over all places. Some
    hidden neurons are weak, and an error against their own small weights would
    look uneven in a right reading (1.65 times the middle, seen on real bytes).
    """
    a, b = (x.movedim(axis, -1) for x in _pair(restored, original))
    if a.shape[-1] % group:
        raise ValueError(f"an axis of {a.shape[-1]} has no whole groups of {group}")
    wrong, whole = ((x * x).reshape(-1, group).sum(0) for x in (a - b, b))
    return 100 * (wrong / whole.mean()).sqrt()


def unevenness(by_position: torch.Tensor) -> float:
    """Largest error over the middle one. 1 means the same everywhere in the group."""
    middle = float(by_position.median())
    largest = float(by_position.max())
    if middle == 0:
        return 1.0 if largest == 0 else math.inf
    return largest / middle


@dataclass(frozen=True)
class Verdict:
    """The outcome for one matrix, with the numbers that led to it."""

    state: State
    winner: str
    error: float
    next_best: str
    next_error: float
    band: tuple[float, float]
    why: str
    errors: Mapping[str, float]
    # False where the error alone was not enough and ``pull`` decided.
    by_error: bool = True


def judge(errors: Mapping[str, float], band: str | tuple[float, float],
          pulls: Mapping[str, float] | None = None, gain: float | None = None,
          bend: float | None = None) -> Verdict:
    """Apply the acceptance rule to the errors (percent) of all readings of one matrix.

    ``pulls`` holds ``pull`` of every other reading against the one with the
    least error, and ``gain`` and ``bend`` are those of that one. With all
    three, a rival may also be ruled out by its pull, and an error outside the
    band is no bar if every rival is ruled out that way. Judge gate, up, down
    and every tier on its own, never their mean.
    """
    if not errors or any(not math.isfinite(e) or e < 0 for e in errors.values()):
        raise ValueError("every reading needs a finite error")
    low, high = BANDS[band] if isinstance(band, str) else band
    ranked = sorted(errors, key=lambda name: errors[name])
    winner, rest = ranked[0], ranked[1:]
    best = errors[winner]
    second = rest[0] if rest else ""
    pulls = pulls or {}
    if set(pulls) - set(rest):
        raise ValueError(f"a pull for {sorted(set(pulls) - set(rest))}, which are no rivals of {winner}")
    sound = gain is not None and bend is not None and GAIN[0] <= gain <= GAIN[1] and bend <= BEND

    def verdict(state: State, why: str, by_error: bool = True) -> Verdict:
        return Verdict(state, winner, best, second, errors[second] if second else math.nan, (low, high), why,
                       dict(errors), by_error)

    def weak(name: str) -> bool:
        """The rival explains next to nothing beside the winner, or is only the winner times a number."""
        share = pulls.get(name)
        return sound and share is not None and (share <= PULL or (math.isnan(share) and errors[name] > best))

    inside = low <= best <= high
    if not inside and not (rest and all(weak(name) for name in rest)):
        also = f", gain {gain:.3f}, bend {bend:.3f}" if gain is not None and bend is not None else ""
        return verdict(State.WRONG_RULE, f"the best error {best:.2f} is outside the band {low:g} to {high:g}{also}")
    close = [name for name in rest if errors[name] < FACTOR * best or errors[name] == best]
    for name in close:
        if not weak(name):
            pulled = f", and its pull is {pulls[name]:.2f}" if name in pulls else ""
            return verdict(State.NOT_PROVEN, f"{name} has {errors[name]:.2f}, less than twice {best:.2f}{pulled}")
    if not rest:
        return verdict(State.PROVEN, "in its band, and the format leaves no other reading")
    if inside and not close:
        return verdict(State.PROVEN, "in its band, and every other reading is clearly worse")
    where = "in its band" if inside else f"outside the band {low:g} to {high:g}"
    largest = max((pulls[name] for name in (close if inside else rest) if not math.isnan(pulls[name])), default=0.0)
    return verdict(State.PROVEN, f"{where}, other readings ruled out by pull, {largest:.2f} at most", by_error=False)
