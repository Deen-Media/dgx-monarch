"""What all proof scripts share: the rivals that every format has, and one report.

A format's own rivals (bit order, tile order, turn) come from its script. The
rivals here are made from the landing alone and leave the codes as they are, so
they are the close ones: a scale that belongs to the next row or group, and
numbers that are one step too high. A reading that is wrong in its scales has
the same size of error as these, and only ``judge.pull`` tells them apart.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import torch

from dgx_monarch.engine.formats import judge
from dgx_monarch.engine.formats.cards import Form
from dgx_monarch.engine.formats.reader import Landing, turn

Band = str | tuple[float, float]
Cut = Callable[[torch.Tensor], torch.Tensor]


def with_turned(landing: Landing, turned: torch.Tensor) -> Landing:
    """The same turns and factors behind other numbers, which already hold their scales."""
    return replace(landing, form=Form.BF16_ROW, numbers=turned, scale=torch.ones(*turned.shape[:2], 1))


def turned_original(landing: Landing, original: torch.Tensor) -> torch.Tensor:
    """The original [OUT, IN] in the form of ``landing.turned()``: every factor and turn taken back."""
    out = original[None].to(torch.float32)
    if landing.output_factor is not None:
        out = out / landing.output_factor[:, :, None]
    if landing.turn_out:
        out = turn(out.mT, *landing.turn_out).mT
    if landing.input_factor is not None:
        out = out / landing.input_factor[:, None, :]
    return turn(out, *landing.turn_in) if landing.turn_in else out


def close_rivals(landing: Landing, parts: int = 1) -> dict[str, Landing]:
    """Readings that differ from the landing only in scales or in a shift of the numbers.

    ``parts`` is 2 for a bank with gate rows and then up rows, so that no scale
    crosses from one to the other.
    """
    scale, out = landing.scale, {}
    if bool((scale != scale[:, :1]).any()):
        out["scales of the next row"] = replace(
            landing, scale=torch.cat([part.roll(-1, 1) for part in scale.chunk(parts, dim=1)], dim=1))
    if scale.shape[2] > 1:
        out["scales of the next group"] = replace(landing, scale=scale.roll(-1, 2))
    if landing.numbers.dtype == torch.int8:
        wide = scale.repeat_interleave(landing.numbers.shape[2] // scale.shape[2], dim=2)
        out["numbers one higher"] = with_turned(landing, landing.turned() + wide)
    return out


def grouped(values: torch.Tensor, scale: torch.Tensor, group: int, moved: int = 0) -> torch.Tensor:
    """Values times the scale of their group. ``moved`` shifts every group edge by so many columns."""
    column = (torch.arange(values.shape[-1]) + moved) // group % scale.shape[-1]
    return values.to(torch.float32) * scale[..., column]


def band_for(bits: float) -> Band:
    """The band of S-FMT-6 for so many bits a weight. Between two listed rates, in between (geometric)."""
    listed = {1.0: "1", 1.5: "1.5", 2.0: "2", 3.0: "3", 4.0: "4", 5.0: "5-6", 6.0: "5-6", 8.0: "int8"}
    near = min(max(bits, 1.0), 8.0)
    below, above = max(b for b in listed if b <= near), min(b for b in listed if b >= near)
    if below == above:
        return listed[below]
    share = (near - below) / (above - below)
    low, high = (x ** (1 - share) * y**share
                 for x, y in zip(judge.BANDS[listed[below]], judge.BANDS[listed[above]], strict=True))
    return low, high


def whole(values: torch.Tensor) -> torch.Tensor:
    """The cut that takes everything."""
    return values


@dataclass
class Report:
    """Judges one part after the other, prints it, and keeps the largest error of each kind."""

    key: str
    largest: dict[str, float] = field(default_factory=dict)
    least: dict[str, float] = field(default_factory=dict)
    verdicts: list[judge.Verdict] = field(default_factory=list)
    gains: list[float] = field(default_factory=list)
    close: float = 0.0
    bends: list[float] = field(default_factory=list)

    def add(self, label: str, kind: str, band: Band, readings: Mapping[str, torch.Tensor], original: torch.Tensor,
            landing: Landing, cut: Cut = whole, note: str = "") -> judge.Verdict:
        """Judge one part. ``readings`` holds whole matrices by name, and the first one is the reading of the rule.

        ``landing`` is the landing of the rule. A rival that is equal to the
        rule inside this part is no rival here.
        """
        names = list(readings)
        rule, goal = cut(readings[names[0]]), cut(original)
        weights = {names[0]: rule}
        weights.update({n: w for n in names[1:] if not torch.equal(w := cut(readings[n]), rule)})
        errors = {name: judge.relative_error(weight, goal) for name, weight in weights.items()}
        best = min(errors, key=lambda name: errors[name])
        gain = judge.gain(weights[best], goal)
        pulls = {name: judge.pull(weights[best], weight, goal) for name, weight in weights.items() if name != best}
        bend = judge.bend(cut(landing.turned()[0]), cut(turned_original(landing, original)[0]))
        self.bends.append(bend)
        verdict = judge.judge(errors, band, pulls, gain, bend)
        if best != names[0]:
            verdict = replace(verdict, state=judge.State.WRONG_RULE, why=f"{best} is better than the rule")
        known = [p for p in pulls.values() if not math.isnan(p)]
        self.close = max([self.close, *known])
        self.verdicts.append(verdict)
        self.gains.append(gain)
        self.largest[kind] = max(self.largest.get(kind, 0.0), errors[names[0]])
        self.least[kind] = min(self.least.get(kind, math.inf), errors[names[0]])
        others = ", ".join(f"{n} {errors[n]:.2f} ({pulls.get(n, math.nan):.2f})" for n in weights if n != names[0])
        print(f"{self.key:9} {label} {kind}: {verdict.state.value} {errors[names[0]]:.3f} gain {gain:.4f} bend {bend:.3f} "
              f"[{others}] {'' if verdict.by_error else 'BY PULL'} "
              f"{verdict.why if verdict.state is not judge.State.PROVEN else ''} {note}".rstrip(), flush=True)
        return verdict

    def end(self) -> bool:
        """Print the sum of a set. True if every part is proven."""
        good = [v.state is judge.State.PROVEN for v in self.verdicts]
        nearest = [(v.next_error / v.error if v.error else math.inf, v.next_best) for v in self.verdicts if v.next_best]
        outside = [v for v in self.verdicts if not v.band[0] <= v.error <= v.band[1]]
        spread = ", ".join(f"{kind} {self.least[kind]:.2f} to {self.largest[kind]:.2f}" for kind in self.largest)
        print(f"SUM {self.key}: {sum(good)} of {len(good)} proven, {sum(not v.by_error for v in self.verdicts)} by pull, "
              f"{len(outside)} outside the band. Error {spread}. Nearest rival {min(nearest, default=(0, 'none'))}. "
              f"Largest pull {self.close:.3f}. Gain {min(self.gains):.4f} to {max(self.gains):.4f}. "
              f"Largest bend {max(self.bends):.3f}")
        print(f"MEASURED {self.key} { {kind: float(f'{most:.3g}') for kind, most in self.largest.items()} }\n", flush=True)
        return all(good) and bool(good)
