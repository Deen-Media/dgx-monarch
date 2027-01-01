"""The feed-forward sublayers: dense, and routed through experts. Chapters 9 and 10 of the specification."""
from __future__ import annotations

import torch

from ... import ops
from .choices import Choices
from .sheet import Magi2Sheet
from .sublayers import STATE, Pass
from .tensors import layer_name


def dense(here: Pass, layer: int, rows: torch.Tensor) -> torch.Tensor:
    """The gated product of each row's class, S-DENSE-1."""
    normed = here.norm(layer, "mlp.pre_norm.weight", rows, here.choices.mlp_norm).to(STATE)
    return _gated(here, layer, "gate_up_proj", "down_proj", normed,
                  here.choices.dense_layout, here.choices.dense_activation)


def expert_layer(here: Pass, layer: int, rows: torch.Tensor) -> torch.Tensor:
    """Routed experts, plus the expert that all rows share, plus the one of the row's class, S-EXP-1 to S-EXP-8."""
    sheet, choices = here.sheet, here.choices
    normed = here.norm(layer, "mlp.pre_norm.weight", rows, choices.mlp_norm).to(STATE)
    routed = _routed(here, layer, normed)
    shared = _gated(here, layer, "shared_gate_up_proj", "shared_down_proj", normed,
                    choices.shared_layout, choices.shared_activation)
    of_class = _gated(here, layer, "modality_gate_up_proj", "modality_down_proj", normed,
                      choices.class_layout, choices.shared_activation)
    factor = {"routed part": 1.0, "whole sum": sheet.expert_factor, "shared and class averaged": 0.5}[
        choices.factor_reach]
    return (routed.float() + factor * shared.float() + factor * of_class.float()).to(STATE)


def _routed(here: Pass, layer: int, normed: torch.Tensor) -> torch.Tensor:
    """Split a row over the expert heads, route each head alone, and merge the answers."""
    sheet, choices = here.sheet, here.choices
    split = here.linear(layer, "mlp.split_linear.weight", normed).to(STATE)
    router, bias = (
        by_head(sheet, choices, here.weights[layer_name(layer, f"mlp.moe_mlp.router.{name}")])
        for name in ("weight", "expert_bias"))

    def piece(heads: range, here_rows: torch.Tensor) -> ops.GroupedRows:
        mine = slice(heads.start, heads.stop)
        experts, shares = ops.route_by_logistic(
            here_rows, router[mine], bias[mine], sheet.chosen, sheet.expert_factor, sheet.share_floor,
            choices.bias_place == "on the logit")
        banks = [here.weights.fused_expert_head(layer, head) for head in heads]
        return ops.grouped_fused_experts(
            here_rows, experts, shares, torch.stack([bank.gate_up for bank in banks]),
            torch.stack([bank.down for bank in banks]), choices.expert_layout, activation(sheet, "clamped"), STATE)

    answers = here.work.expert_pieces(split.unflatten(1, (sheet.expert_heads, sheet.expert_width)), piece)
    return here.linear(layer, "mlp.merge_linear.weight", answers.flatten(1)).to(STATE)


def by_head(sheet: Magi2Sheet, choices: Choices, stored: torch.Tensor) -> torch.Tensor:
    """View the router or its bias as [heads, experts, ...], S-ROUTE-1."""
    if choices.router_rows == "head by head":
        return stored.unflatten(0, (sheet.expert_heads, sheet.experts))
    return stored.unflatten(0, (sheet.experts, sheet.expert_heads)).transpose(0, 1)


def activation(sheet: Magi2Sheet, form: str) -> ops.Activation:
    """Return the numbers of S-ACT-1, or those of the plain gated unit of S-ACT-2."""
    if form == "plain":
        return ops.Activation(limit=float("inf"), slope=1.0, shift=0.0)
    return ops.Activation(sheet.limit, sheet.slope, sheet.shift)


def _gated(
    here: Pass, layer: int, gate_up: str, down: str, normed: torch.Tensor, layout: str, form: str
) -> torch.Tensor:
    """One fused matrix, the activation, and the matrix back; all three in the block of the row's class."""
    both, classes = here.blocks(layer, f"mlp.{gate_up}.weight")
    back, _ = here.blocks(layer, f"mlp.{down}.weight")
    return ops.fused_dense_by_class(normed, both, back, classes, layout, activation(here.sheet, form), STATE)
