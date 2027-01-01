"""Tiny's first step written a second time, in FP64, one row and one head at a time.

It shares no code with the engine but Tiny's sheet and its random weights, so a
fault in the forward, the sampler or an operation shows as a difference. The
BF16 rounding at the exchange is part of the model and is done here too.
"""
from __future__ import annotations

import math

import torch

from dgx_monarch.engine.models.tiny import TinyConfig, TinyJob
from dgx_monarch.engine.models.tiny.weights import TinyWeights

Vector = torch.Tensor


def carried(vector: Vector) -> Vector:
    return vector.to(torch.bfloat16).double()


def one_step(job: TinyJob, sheet: TinyConfig, latent: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return picture and sound after the first step."""
    weights = TinyWeights(sheet, job.weight_seed)
    frames, height, width = job.picture
    first, later = 1.0, 1.0 - 1.0 / sheet.steps
    later = sheet.shift * later / (1.0 + (sheet.shift - 1.0) * later)
    time = []
    half = sheet.width // 2
    for turn in (math.cos, math.sin):
        time += [turn(first * 1000.0 * 10000.0 ** (-pair / half)) for pair in range(half)]
    added = weights["in.time"].double() @ torch.tensor(time, dtype=torch.float64)

    rows, places = [], []
    for frame in range(frames):
        for line in range(height):
            for column in range(width):
                rows.append(weights["in.picture"].double() @ latent["picture"][frame, line, column].double() + added)
                places.append((frame, line, column))
    for at in range(job.sound):
        rows.append(weights["in.sound"].double() @ latent["sound"][at].double() + added)
        places.append((at * frames / job.sound, 0, 0))
    text = job.text.encode()
    for at, byte in enumerate(text):
        rows.append(weights["in.text"].double()[byte] + added)
        places.append((at - len(text), 0, 0))

    last = _layers(sheet, weights, rows, places)
    made = frames * height * width
    picture = torch.stack([weights["out.picture"].double() @ row for row in last[:made]])
    sound = torch.stack([weights["out.sound"].double() @ row for row in last[made : made + job.sound]])
    return {
        "picture": latent["picture"].double() - (first - later) * picture.reshape(latent["picture"].shape),
        "sound": latent["sound"].double() - (first - later) * sound,
    }


def _layers(sheet: TinyConfig, weights: TinyWeights, rows: list[Vector], places: list[tuple]) -> list[Vector]:
    states = [[row.clone() for _ in range(sheet.streams)] for row in rows]
    for index, kind in enumerate(sheet.layers):
        for part in ("attention", kind):
            name = f"layer{index}.{part}"
            seen = [_norm(sheet, _read(state, weights[f"{name}.read"]), weights[f"{name}.norm"]) for state in states]
            if part == "attention":
                answers = _attention(sheet, weights, name, seen, places)
            elif part == "dense":
                answers = [_gated(sheet, row, *(weights[f"{name}.{w}"] for w in ("gate", "up", "down"))) for row in seen]
            else:
                answers = [_experts(sheet, weights, index, row) for row in seen]
            mix, write = weights[f"{name}.mix"].double(), weights[f"{name}.write"].double()
            states = [
                [_read(state, mix[i]) + write[i] * answer for i in range(sheet.streams)]
                for state, answer in zip(states, answers, strict=True)
            ]
    return [_norm(sheet, _read(state, weights["out.streams"]), weights["out.norm"]) for state in states]


def _read(state: list[Vector], factors: Vector) -> Vector:
    return sum((float(factor) * stream for factor, stream in zip(factors, state, strict=True)), torch.zeros(1))


def _norm(sheet: TinyConfig, row: Vector, scale: Vector) -> Vector:
    return row / math.sqrt(float((row * row).mean()) + sheet.eps) * scale.double()


def _gated(sheet: TinyConfig, row: Vector, gate: Vector, up: Vector, down: Vector) -> Vector:
    opened = gate.double() @ row
    opened = torch.clamp(opened / (1.0 + torch.exp(-opened)), max=sheet.limit)
    return down.double() @ (opened * (up.double() @ row))


def _turned(sheet: TinyConfig, vector: Vector, place: tuple) -> Vector:
    """Turn channel pairs as complex numbers, axis by axis."""
    pairs = torch.view_as_complex(vector.reshape(-1, 2).contiguous()).clone()
    at = 0
    for position, (width, base) in zip(place, sheet.axes, strict=True):
        for pair in range(width // 2):
            angle = position * base ** (-2.0 * pair / width)
            pairs[at] = pairs[at] * complex(math.cos(angle), math.sin(angle))
            at += 1
    return torch.view_as_real(pairs).flatten()


def _attention(sheet: TinyConfig, weights: TinyWeights, name: str, rows: list[Vector], places: list[tuple],
               ) -> list[Vector]:
    wide, group = sheet.head_width, sheet.query_heads // sheet.key_heads
    query, key, value = (weights[f"{name}.{part}"].double() for part in ("query", "key", "value"))
    answers = [torch.zeros(sheet.width, dtype=torch.float64) for _ in rows]
    for head in range(sheet.query_heads):
        low = head // group
        keys = [weights[f"{name}.sink_key"][low].double()]
        values = [weights[f"{name}.sink_value"][low].double()]
        for row, place in zip(rows, places, strict=True):
            keys.append(carried(_turned(sheet, (key @ row)[low * wide : (low + 1) * wide], place)))
            values.append(carried((value @ row)[low * wide : (low + 1) * wide]))
        for row, place, answer in zip(rows, places, answers, strict=True):
            asked = _turned(sheet, (query @ row)[head * wide : (head + 1) * wide], place)
            shares = torch.exp(torch.stack([asked @ each for each in keys]) / math.sqrt(wide))
            answer[head * wide : (head + 1) * wide] = (shares / shares.sum()) @ torch.stack(values)
    return [weights[f"{name}.out"].double() @ answer for answer in answers]


def _experts(sheet: TinyConfig, weights: TinyWeights, layer: int, row: Vector) -> Vector:
    answers = []
    for head in range(sheet.expert_heads):
        bank = weights.expert_head(layer, head)
        mine = carried(row[head * sheet.expert_width : (head + 1) * sheet.expert_width])
        scores = (bank.router.double() @ mine).tolist()
        chosen = sorted(range(len(scores)), key=lambda expert, scores=scores: (-scores[expert], expert))[: sheet.chosen]
        total = sum(math.exp(scores[expert]) for expert in chosen)
        answer = torch.zeros(sheet.expert_width, dtype=torch.float64)
        for expert in chosen:
            product = _gated(sheet, mine, bank.gate[expert], bank.up[expert], bank.down[expert])
            answer += math.exp(scores[expert]) / total * product
        answers.append(carried(answer))
    return torch.cat(answers)
