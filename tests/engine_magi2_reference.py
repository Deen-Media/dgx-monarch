"""MAGI-2's forward pass written a second time, row by row in FP64, from the rules alone.

It shares no arithmetic with the engine: no blocks and no operation of
engine/ops. Only the first candidate of every open convention is here.
``velocity`` rounds nothing. ``next_state`` is one sublayer that rounds to BF16
at the points of S-TYPE-1, and everything between them stays FP64.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import torch

from dgx_monarch.engine.models.magi2.small import SMALL

S = SMALL
Rounding = Callable[[torch.Tensor], torch.Tensor]


def exact(x: torch.Tensor) -> torch.Tensor:
    """Round nothing."""
    return x


def to_bf16(x: torch.Tensor) -> torch.Tensor:
    """Round to BF16 and go on in FP64."""
    return x.to(torch.bfloat16).double()


def velocity(weights, rows, features: torch.Tensor, text: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """Return [rows, widest channel count] in FP64."""
    count = len(features)
    state = torch.stack([_enter(weights, rows, features, text, times, n) for n in range(count)])
    for layer in range(S.layers):
        for part in ("mhc_attn", "mhc_mlp"):
            state = next_state(weights, rows, layer, part, state, exact, exact)
    found = torch.zeros((count, max(S.picture_channels, S.sound_channels)), dtype=torch.float64)
    for n in range(count):
        if int(rows.heads[n]) < 2:
            head = weights[f"post_adapter.final_linear_{('video', 'audio')[int(rows.heads[n])]}.weight"].double()
            found[n, : len(head)] = head @ _over_rms(state[n])
    return found


def next_state(
    weights, rows, layer: int, part: str, state: torch.Tensor, rounded: Rounding, coefficient: Rounding
) -> torch.Tensor:
    """Return the state after one sublayer. ``coefficient`` rounds the numbers that read, write and mix the streams."""
    classes, get = [int(each) for each in rows.classes], _Layer(weights, layer, rounded, coefficient)
    if part == "mhc_attn":
        angles = torch.stack([_angles(place) for place in rows.places])
        return _around(get, part, state, classes, lambda x: _attention(get, x, classes, angles))
    feed = _dense if layer in S.dense_layers else _experts
    return _around(get, part, state, classes, lambda x: torch.stack(
        [feed(get, row, its_class) for row, its_class in zip(x, classes, strict=True)]))


class _Layer:
    """The tensors of one layer in FP64, cut to the class block of a row where there is one, and how to round."""

    def __init__(self, weights, layer: int, rounded: Rounding, coefficient: Rounding) -> None:
        self.weights, self.layer, self.rounded, self.coefficient = weights, layer, rounded, coefficient
        self.split = layer in S.dense_layers

    def __call__(self, name: str, its_class: int | None = None) -> torch.Tensor:
        whole = self.weights[f"block.layers.{self.layer}.{name}"].double()
        if name.endswith((".bias", "sinks", "router.weight", "expert_bias")):
            return whole
        return whole[its_class or 0]  # the classes stand in front, and there is one when they share it


def _over_rms(v: torch.Tensor) -> torch.Tensor:
    return v / math.sqrt(float((v * v).sum()) / len(v) + 1e-6)


def _enter(weights, rows, features, text, times, n: int) -> torch.Tensor:
    kind = int(rows.kinds[n])
    vector = text[int(rows.words[n])] if kind == 2 else features[n, : (S.picture_channels, S.sound_channels)[kind]]
    name = f"pre_adapter.{('video', 'audio', 'text')[kind]}_embedder"
    state = weights[f"{name}.weight"].double() @ vector.double() + weights[f"{name}.bias"].double()
    half = S.time_channels // 2
    for i in range(half):
        turn = 1000 * float(times[n]) / 10000 ** (i / half)
        state[i], state[half + i] = math.cos(turn), math.sin(turn)
    return state


def _angles(place: torch.Tensor) -> torch.Tensor:
    bands = S.turned_pairs // 4  # a place holds time, height, width and word; the word turns the first bands
    return torch.tensor(
        [float(place[axis]) / 10000 ** (band / bands) for axis in (3, 0, 1, 2) for band in range(bands)],
        dtype=torch.float64)


def _around(get: _Layer, part: str, state: torch.Tensor, classes: list[int], sublayer) -> torch.Tensor:
    width, reads, steer = S.width, [], []
    for n, row in enumerate(state):
        numbers = get(f"{part}.proj.weight", classes[n] if get.split else None) @ _over_rms(row) + get(f"{part}.bias")
        streams = row.reshape(4, width)
        read = get.coefficient(torch.sigmoid(numbers[:4]))
        reads.append(get.rounded(sum(float(read[s]) * streams[s] for s in range(4))))
        steer.append((get.coefficient(2 * torch.sigmoid(numbers[4:8])),
                      get.coefficient(_mixing(numbers[8:].reshape(4, 4))), streams))
    answers = sublayer(torch.stack(reads))
    return get.rounded(torch.stack([
        (mix @ streams + torch.outer(write, answers[n])).reshape(-1) for n, (write, mix, streams) in enumerate(steer)]))


def _mixing(table: torch.Tensor) -> torch.Tensor:
    """A softmax of each row, then twenty rounds as row and column factors, instead of dividing the table itself."""
    start = torch.exp(table - table.amax(1, keepdim=True))
    start = start / start.sum(1, keepdim=True)
    left, right = torch.ones(4, dtype=torch.float64), torch.ones(4, dtype=torch.float64)
    for _ in range(20):
        right = 1 / (start.T @ left)
        left = 1 / (start @ right)
    return left[:, None] * start * right[None]


def _attention(get: _Layer, x: torch.Tensor, classes: list[int], angles: torch.Tensor) -> torch.Tensor:
    count, width, group = len(x), S.head_width, S.query_heads // S.key_heads
    queries, keys, values, gates = [], [], [], []
    for n in range(count):
        block = classes[n] if get.split else None
        z = get.rounded(_over_rms(x[n]) * get("attention.pre_norm.weight", block))
        fused = get.rounded(get("attention.linear_qkv.weight", block) @ z).reshape(-1, width)
        q, k, v = fused[: S.query_heads], fused[S.query_heads : S.query_heads + S.key_heads], fused[-S.key_heads :]
        for heads, name, found in ((q, "q_norm", queries), (k, "k_norm", keys)):
            scale = get(f"attention.{name}.weight", block)
            found.append(get.rounded(torch.stack([_turn(_over_rms(head) * scale, angles[n]) for head in heads])))
        values.append(v)
        gates.append(torch.sigmoid(get("attention.linear_g.weight", block) @ z))
    all_keys, all_values = torch.stack(keys), torch.stack(values)
    sinks = get("attention.sinks")
    found = []
    for n in range(count):
        heads = []
        for head in range(S.query_heads):
            scores = all_keys[:, head // group] @ queries[n][head] / math.sqrt(width)
            plain = torch.softmax(scores, 0) @ all_values[:, head // group]
            # The second form of S-ATT-7; the engine has the first.
            heads.append(plain * torch.sigmoid(torch.logsumexp(scores, 0) - sinks[head]) * gates[n][head])
        back = get("attention.linear_proj.weight", classes[n] if get.split else None)
        found.append(get.rounded(back @ get.rounded(torch.cat(heads))))
    return torch.stack(found)


def _turn(v: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Channel n with n + pairs as one complex number, times a number of size 1."""
    pairs = len(angles)
    turned = torch.complex(v[:pairs], v[pairs : 2 * pairs]) * torch.polar(torch.ones_like(angles), angles)
    return torch.cat([turned.real, turned.imag, v[2 * pairs :]])


def _act(both: torch.Tensor) -> torch.Tensor:
    gate, up = both[: len(both) // 2], both[len(both) // 2 :]
    low = torch.minimum(gate, torch.tensor(7.0, dtype=torch.float64))
    return low / (1 + torch.exp(-1.702 * low)) * (torch.maximum(torch.minimum(up, -low * 0 + 7), low * 0 - 7) + 1)


def _dense(get: _Layer, x: torch.Tensor, its_class: int) -> torch.Tensor:
    z = get.rounded(_over_rms(x) * get("mlp.pre_norm.weight", its_class))
    return _gated(get, "gate_up_proj", "down_proj", z, its_class)


def _gated(get: _Layer, both: str, down: str, z: torch.Tensor, its_class: int | None) -> torch.Tensor:
    hidden = get.rounded(_act(get(f"mlp.{both}.weight", its_class) @ z))
    return get.rounded(get(f"mlp.{down}.weight", its_class) @ hidden)


def _experts(get: _Layer, x: torch.Tensor, its_class: int) -> torch.Tensor:
    z = get.rounded(_over_rms(x) * get("mlp.pre_norm.weight", its_class))
    split = get.rounded(get("mlp.split_linear.weight") @ z)
    router, bias = get("mlp.moe_mlp.router.weight"), get("mlp.moe_mlp.router.expert_bias")
    joined = []
    for head in range(S.expert_heads):
        part = split[head * S.expert_width : (head + 1) * S.expert_width]
        score = {e: 1 / (1 + math.exp(-float(router[S.experts * head + e] @ part))) for e in range(S.experts)}
        chosen = sorted(score, key=lambda e: (-(score[e] + float(bias[S.experts * head + e])), e))[: S.chosen]
        gate_up, down = get.weights.fused_expert_head(get.layer, head)
        total = sum(score[e] for e in chosen)
        answers = {e: get.rounded(down[e].double() @ get.rounded(_act(gate_up[e].double() @ part))) for e in chosen}
        joined.append(get.rounded(sum(5.16 * score[e] / total * answers[e] for e in chosen)))
    routed = get.rounded(get("mlp.merge_linear.weight") @ torch.cat(joined))
    shared = _gated(get, "shared_gate_up_proj", "shared_down_proj", z, None)
    return get.rounded(routed + shared + _gated(get, "modality_gate_up_proj", "modality_down_proj", z, its_class))
