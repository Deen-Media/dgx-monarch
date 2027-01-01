"""The slow truth: attention and experts in FP32, one plain product at a time.

Every fast kernel is judged against this file. It is written for reading, runs
on the CPU and the GPU alike, and never calls a fast kernel.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .packing import to_int8_rows, turn_fp16


@dataclass(frozen=True)
class ClampedGate:
    """Settings of the experts' activation."""

    slope: float = 1.702
    limit: float = 7.0


def clamped_gate(gate: Tensor, up: Tensor, setting: ClampedGate = ClampedGate()) -> Tensor:
    """gate * sigmoid(slope * gate) * (up + 1), with gate clamped above and up clamped on both sides.

    The sigmoid sees the clamped gate.
    """
    gate = gate.clamp(max=setting.limit)
    return gate * torch.sigmoid(setting.slope * gate) * (up.clamp(-setting.limit, setting.limit) + 1.0)


def attention_plain(query: Tensor, key: Tensor, value: Tensor, sink: Tensor,
                    rows_per_call: int = 256) -> tuple[Tensor, Tensor]:
    """FP32 attention with a learned sink, and the log-sum-exp without the sink.

    Shapes: query ``[Tq, Hq, D]``, key and value ``[Tk, Hkv, D]``, sink ``[Hq]``.
    Each key head serves ``Hq / Hkv`` query heads next to each other. The sink
    is one more score per row whose value is zero: it takes its share of the
    softmax and adds nothing.
    """
    groups = query.shape[1] // key.shape[1]
    keys = key.float().repeat_interleave(groups, dim=1).transpose(0, 1)
    values = value.float().repeat_interleave(groups, dim=1).transpose(0, 1)
    scale = query.shape[-1] ** -0.5
    outputs, sums = [], []
    for part in query.float().split(rows_per_call):
        scores = part.transpose(0, 1) @ keys.transpose(1, 2) * scale
        with_sink = torch.cat((scores, sink.float()[:, None, None].expand(-1, scores.shape[1], 1)), dim=-1)
        share = torch.softmax(with_sink, dim=-1)[..., :-1]
        outputs.append((share @ values).transpose(0, 1))
        sums.append(torch.logsumexp(scores, dim=-1))
    return torch.cat(outputs), torch.cat(sums, dim=1)


def expert_plain(rows: Tensor, gate_up: Tensor, down: Tensor, setting: ClampedGate = ClampedGate(),
                 turn: str = "none", rounded: bool = False) -> Tensor:
    """One expert in FP32: ``rows [R, D]``, ``gate_up [2 * H, D]`` with the gate first, ``down [D, H]``.

    With weights turned by the table ``turn`` the rows must be turned already, and
    the middle result is turned here. ``rounded`` rounds the middle and the result to BF16
    where the BF16 kernels do, which makes this their twin and not the truth.
    """
    gate, up = (rows.float() @ gate_up.float().T).chunk(2, dim=-1)
    middle = clamped_gate(gate, up, setting)
    middle = turn_fp16(middle, turn)
    if rounded:
        middle = middle.to(torch.bfloat16).float()
    result = middle @ down.float().T
    return result.to(torch.bfloat16).float() if rounded else result


def piece_plain(inputs: Tensor, choice: Tensor, share: Tensor, gate_up: Tensor, down: Tensor,
                setting: ClampedGate = ClampedGate()) -> Tensor:
    """A piece of whole routing heads in FP32, one product per expert.

    Shapes: inputs ``[heads, S, D]``, choice and share ``[heads, S, top]``,
    gate_up ``[heads * E, 2 * H, D]``, down ``[heads * E, D, H]``. Returns
    ``[heads, S, D]``. The results of a token are added in rank order.
    """
    heads, tokens, top = choice.shape
    per_head = gate_up.shape[0] // heads
    ranked = torch.zeros(heads, tokens, top, inputs.shape[-1], dtype=torch.float32, device=inputs.device)
    for head in range(heads):
        for expert in range(per_head):
            token, rank = torch.nonzero(choice[head] == expert, as_tuple=True)
            if token.numel():
                number = head * per_head + expert
                ranked[head, token, rank] = expert_plain(inputs[head, token], gate_up[number], down[number], setting)
    total = torch.zeros(heads, tokens, inputs.shape[-1], dtype=torch.float32, device=inputs.device)
    for place in range(top):
        total += share[:, :, place, None].float() * ranked[:, :, place]
    return total


def expert_int8_plain(rows: Tensor, gate_up: Tensor, gate_up_scale: Tensor, down: Tensor, down_scale: Tensor,
                      chunk: int, turn: str, setting: ClampedGate = ClampedGate()) -> Tensor:
    """One expert as the INT8 kernels compute it, with whole-number products.

    Each input row has one scale. The middle result has one scale per row and
    per ``chunk`` hidden values, because a block of the fused kernel sees only
    that many. With weights turned by the table ``turn`` the caller hands over turned
    rows, as the kernel gets them, and the middle result is turned here.
    """
    data, data_scale = to_int8_rows(rows)
    wide = (data.double() @ gate_up.double().T).float() * data_scale[:, None] * gate_up_scale[None, :]
    gate, up = wide.chunk(2, dim=-1)
    middle = clamped_gate(gate, up, setting)
    middle = turn_fp16(middle, turn)
    total = torch.zeros(rows.shape[0], down.shape[0], dtype=torch.float32, device=rows.device)
    for start in range(0, middle.shape[1], chunk):
        part, part_scale = to_int8_rows(middle[:, start:start + chunk])
        total += (part.double() @ down[:, start:start + chunk].double().T).float() * part_scale[:, None]
    return total * down_scale[None, :]


def snr_db(result: Tensor, truth: Tensor) -> float:
    """Signal to error ratio in dB; infinite when both are equal."""
    truth = truth.double()
    error = (result.double() - truth).square().sum()
    if error == 0:
        return float("inf")
    return float(10.0 * torch.log10(truth.square().sum() / error))


def cosine(result: Tensor, truth: Tensor) -> float:
    """Cosine of the angle between two results taken as vectors."""
    first, second = result.double().flatten(), truth.double().flatten()
    return float((first @ second) / (first.norm() * second.norm()))
