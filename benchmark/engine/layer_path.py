"""One layer with random numbers, run as one Spark would and as two would, on one GPU.

Nothing here follows a real model. It strings the engine's kinds of work
together with the plan's sizes: products in calls of a fixed row count, attention
with cut queries and whole keys, a made-up router, experts by whole heads, and
FP32 sums in one agreed order. The state is one stream, or several with the pass
between two sublayers when a stream kernel is named.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor

from dgx_monarch.engine.kernels import expert_layout as layout
from dgx_monarch.engine.kernels import experts_bf16
from dgx_monarch.engine.kernels.expert_layout import ExpertShape, cut_rows
from dgx_monarch.engine.kernels.streams_plain import StreamRecipe

from . import kernel_cases as cases
from . import stream_cases

Attend = Callable[[Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]
RunHead = Callable[[Tensor, Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class PathCase:
    """Sizes of the made-up layer. ``rows_per_product`` divides the cut, so both runs make the same calls."""

    tokens: int
    seed: int
    rows_per_product: int = 512
    heads: int = 16
    query_heads: int = cases.QUERY_HEADS
    key_heads: int = cases.KEY_HEADS
    head_size: int = cases.HEAD_SIZE
    shape: ExpertShape = cases.EXPERTS

    @property
    def width(self) -> int:
        """Width of the state."""
        return self.query_heads * self.head_size

    def edges(self, sparks: int) -> list[tuple[int, int]]:
        """First and last-plus-one row of each Spark."""
        if sparks == 1:
            return [(0, self.tokens)]
        cut = cut_rows(self.tokens, self.rows_per_product)
        return [(0, cut), (cut, self.tokens)]

    def settings(self) -> dict[str, Any]:
        """What the record says about the path."""
        return {"rows_per_product": self.rows_per_product, "heads": self.heads, "cut": self.edges(2)[0][1],
                "expert_weights": "one head of random BF16 experts, used for every head"}

    def recipe(self) -> StreamRecipe:
        """The pass between two sublayers, when the path has several streams."""
        return replace(stream_cases.RECIPE, width=self.width)

    def planned_bytes(self, streamed: bool = False) -> int:
        """Two whole states, queries and results, the products' weights, one head of experts and its piece.

        ``streamed`` adds the streams, a copy while they are cut, and what a pass writes beside them.
        """
        rows = self.shape.rows(self.tokens, 1)
        more = self.tokens * self.width * 2 * (2 * stream_cases.RECIPE.streams + 2) if streamed else 0
        return (more + self.tokens * self.width * 24 + self.width * self.width * 3
                + cases.packed_bytes("bf16", self.shape, 1)
                + experts_bf16.PieceBuffers.planned_bytes(self.shape, rows, layout.DOWN_BF16[0].rows))


def product(values: Tensor, weight: Tensor, rows_per_call: int) -> Tensor:
    """``values @ weight`` in calls of exactly ``rows_per_call`` rows; the last call is filled up with zeros.

    The rounding of a library product may depend on its shape. Calls of one
    shape give a row the same bytes wherever the rows were cut, as long as the
    cut is a multiple of the row count.
    """
    result = torch.empty(values.shape[0], weight.shape[1], dtype=values.dtype, device=values.device)
    for start in range(0, values.shape[0], rows_per_call):
        part = values[start:start + rows_per_call]
        kept = part.shape[0]
        if kept < rows_per_call:
            part = torch.cat((part, part.new_zeros(rows_per_call - kept, part.shape[1])))
        result[start:start + kept] = (part @ weight)[:kept]
    return result


def route(inputs: Tensor, router: Tensor, chosen: int, rows_per_call: int) -> tuple[Tensor, Tensor]:
    """A made-up router for one head: the ``chosen`` largest scores and their softmax in FP32."""
    score, choice = product(inputs, router, rows_per_call).float().topk(chosen, dim=-1)
    return choice.to(torch.int32), torch.softmax(score, dim=-1)


def triton_head(case: PathCase, device: str) -> RunHead:
    """The BF16 expert kernel for one head, with one set of random experts."""
    weights = cases.packed_heads("bf16", case.shape, 1, case.seed + 1, device).inside()
    buffers = experts_bf16.PieceBuffers.allocate(case.shape, case.shape.rows(case.tokens, 1),
                                                 layout.DOWN_BF16[0].rows, device)

    def run(inputs: Tensor, choice: Tensor, share: Tensor) -> Tensor:
        out = torch.empty(inputs.shape, dtype=torch.float32, device=device)
        experts_bf16.run_piece(inputs, choice, share, weights, buffers, out, shape=case.shape, setting=cases.GATE)
        return out
    return run


def _stream_parts(case: PathCase, kernel: stream_cases.StreamKernel, edges: list[tuple[int, int]],
                  device: str) -> list[stream_cases.StreamPart]:
    """Several streams for the rows of each Spark, cut from one random state, around the layer's two sublayers."""
    source = torch.Generator(device).manual_seed(case.seed + 2)
    recipe = case.recipe()
    wanted = [stream_cases.wanted_by(recipe, blocks, source) for blocks in (1, stream_cases.CLASSES)]
    state = stream_cases.normal(source, case.tokens, recipe.row, dtype=torch.bfloat16)
    classes = stream_cases.mixed_classes(case.tokens, source)
    return [stream_cases.StreamPart(recipe, kernel, state[start:stop].clone(), classes[start:stop], wanted)
            for start, stop in edges]


def run_path(case: PathCase, attend: Attend, sparks: int, device: str, head: RunHead | None = None,
             streams: stream_cases.StreamKernel | None = None) -> Tensor:
    """The state after the layer, run by one or by two Sparks' rules.

    Without ``streams`` it is one FP32 stream ``[tokens, width]`` to which each
    answer is added. With a stream kernel it is the BF16 state of all streams.
    """
    run_head = head or triton_head(case, device)
    source = torch.Generator(device).manual_seed(case.seed)

    def normal(*size: int) -> Tensor:
        return torch.randn(*size, generator=source, dtype=torch.bfloat16, device=device)

    state = normal(case.tokens, case.width).float()
    to_query = normal(case.width, case.width) * case.width**-0.5
    to_key, to_value = (normal(case.width, case.key_heads * case.head_size) * case.width**-0.5 for _ in range(2))
    router = normal(case.shape.width, case.shape.experts_per_head) * case.shape.width**-0.5
    sink = torch.linspace(-10.0, 10.0, case.query_heads, device=device)
    edges, block = case.edges(sparks), case.rows_per_product

    states = [state[start:stop].clone() for start, stop in edges]
    del state
    parts = _stream_parts(case, streams, edges, device) if streams is not None else []
    if parts:
        states = [part.start() for part in parts]
    queries, keys, values = ([product(own.to(torch.bfloat16), weight, block).unflatten(1, (heads, case.head_size))
                              for own in states]
                             for weight, heads in ((to_query, case.query_heads), (to_key, case.key_heads),
                                                   (to_value, case.key_heads)))
    key, value = torch.cat(keys), torch.cat(values)  # the gather
    for number, query in enumerate(queries):
        answer = attend(query, key, value, sink)[0].flatten(1)
        if parts:
            states[number] = parts[number].cross(answer)
        else:
            states[number] += answer.float()
    del queries, keys, values, key, value

    inputs = [own.to(torch.bfloat16).unflatten(1, (case.heads, case.shape.width)) for own in states]
    routed = [[route(part[:, number], router, case.shape.chosen, block) for number in range(case.heads)]
              for part in inputs]
    answers = [torch.empty(stop - start, case.width, device=device) for start, stop in edges] if parts else states
    for number in range(case.heads):  # the swap: one Spark runs a head for all tokens
        whole = torch.cat([part[:, number] for part in inputs])[None]
        choice, share = (torch.cat([own[number][item] for own in routed])[None] for item in (0, 1))
        result = run_head(whole, choice, share)[0]
        columns = slice(number * case.shape.width, (number + 1) * case.shape.width)
        for own, (start, stop) in zip(answers, edges, strict=True):
            if parts:
                own[:, columns] = result[start:stop]
            else:
                own[:, columns] += result[start:stop]
    if not parts:
        return torch.cat(states)
    for part, answer in zip(parts, answers, strict=True):
        part.finish(answer.to(torch.bfloat16))
    return torch.cat([part.state for part in parts])
