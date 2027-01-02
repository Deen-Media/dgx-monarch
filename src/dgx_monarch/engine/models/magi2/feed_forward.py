"""The feed-forward sublayers: dense, and routed through experts. Chapters 9 and 10 of the specification."""
from __future__ import annotations

import torch

from ...loop.contract import ROUTED_ROWS
from ...maths.contract import RouteRule, Row
from ...ops import Activation
from .sheet import Magi2Sheet
from .sublayers import STATE, Pass


def dense(here: Pass, layer: int, row: Row) -> torch.Tensor:
    """The gated product of each row's class, S-DENSE-1."""
    return _gated(here, layer, "", row, here.choices.dense_activation)


def expert_layer(here: Pass, layer: int, row: Row) -> torch.Tensor:
    """Routed experts, plus the expert that all rows share, plus the one of the row's class, S-EXP-1 to S-EXP-8.

    The shared expert runs while the rows travel to their heads, and the class
    expert while the answers travel back.
    """
    sheet, choices = here.sheet, here.choices
    split = here.linear(layer, "mlp.split_linear.weight", row.normed).to(STATE)
    leaving = here.work.to_heads(split.unflatten(1, (sheet.expert_heads, sheet.expert_width)))
    shared = _gated(here, layer, "shared_", row, choices.shared_activation)
    returning = here.work.from_heads(_answers(here, layer, leaving.wait()))
    of_class = _gated(here, layer, "modality_", row, choices.shared_activation)
    routed = here.linear(layer, "mlp.merge_linear.weight", returning.wait().flatten(1)).to(STATE)
    factor = {"routed part": 1.0, "whole sum": sheet.expert_factor, "shared and class averaged": 0.5}[
        choices.factor_reach]
    return here.maths.add_up((routed, shared, of_class), (1.0, factor, factor)).to(STATE)


def _answers(here: Pass, layer: int, rows: torch.Tensor) -> torch.Tensor:
    """Let my expert heads answer all rows [all rows, my heads, width], one bank after the other. I may hold no head."""
    sheet = here.sheet
    router, bias = (here.weight(layer, f"mlp.moe_mlp.router.{name}").unflatten(0, (sheet.expert_heads, sheet.experts))
                    for name in ("weight", "expert_bias"))
    rule = RouteRule(sheet.chosen, sheet.expert_factor, sheet.share_floor, here.choices.bias_place == "on the logit")
    answers, done = [rows[:, :0]], 0
    for heads in here.work.fills():
        some, mine = rows[:, done : done + len(heads)], slice(heads.start, heads.stop)
        done += len(heads)
        routed = here.maths.route(some, router[mine], bias[mine], rule)
        with here.weights.bank(layer, heads) as bank:
            found = here.maths.experts(some, routed, bank, here.choices.gate_up_layout, activation(sheet, "clamped"))
        here.work.count(ROUTED_ROWS, found.loads.sum())
        answers.append(found.rows.to(STATE))
    return torch.cat(answers, dim=1)


def activation(sheet: Magi2Sheet, form: str) -> Activation:
    """Return the numbers of S-ACT-1, or those of the plain gated unit of S-ACT-2."""
    if form == "plain":
        return Activation(limit=float("inf"), slope=1.0, shift=0.0)
    return Activation(sheet.limit, sheet.slope, sheet.shift)


def _gated(here: Pass, layer: int, name: str, row: Row, form: str) -> torch.Tensor:
    """One fused matrix, the activation, and the matrix back; all three in the block of the row's class."""
    gate_up, down = (here.weight(layer, f"mlp.{name}{part}_proj.weight") for part in ("gate_up", "down"))
    return here.maths.gated(
        row.normed, gate_up, down, here.classes, here.choices.gate_up_layout, activation(here.sheet, form)).to(STATE)
