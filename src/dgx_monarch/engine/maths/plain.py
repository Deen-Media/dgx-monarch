"""Plain maths: every operation of ``Maths`` on the slow functions of ``ops``.

It rounds where the specification of a model rounds: once for hidden values, once
for the answer of an expert or a gated product, and in the stream pass where
``cross_plain`` says so. Everything else comes back in FP32. A fast kernel may
round in other places. These are the places here:

- ``gated`` and ``experts``: gate and up go into the activation as FP32 products.
  The hidden values are rounded after it. The sum over a row's experts is made in
  FP32 from answers in BF16, and stays FP32.
- ``turned``: nothing is rounded between the norm and the turn.
- ``attend``: scores, sums and gated heads are FP32.
- ``route``: the shares are divided by a sum that runs from the best expert down.
- ``walk``: the raw coefficients are FP32, and so are the tables made from them
  unless the recipe says otherwise.

``ops`` cuts rows into blocks of its own, and a call of any size that ``Maths``
allows is made of whole blocks. So only a border changes a cut here: each
sequence is worked on as if it were alone.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from .. import ops
from ..kernels.streams_plain import Crossed, StreamRecipe, Wanted, Written, block_of, coefficients_plain, cross_plain
from .contract import ExpertBank, Maths, MathsSizes, Routed, RouteRule, Row, TurnRule, Weight

STATE = torch.bfloat16  # what hidden values and the answers of experts are rounded to


def plain_maths(sizes: MathsSizes) -> Maths:
    """Return the maths that every kernel is held against. It builds no kernel."""
    return PlainMaths(sizes)


class PlainMaths:
    """Implements ``Maths``."""

    def __init__(self, sizes: MathsSizes) -> None:
        self._sizes = sizes

    def walk(self, recipe: StreamRecipe, state: torch.Tensor, classes: torch.Tensor, keep_source: bool) -> PlainWalk:
        """Begin a forward pass. The state that was given is never written to."""
        _need_rows(self._sizes.rows, state, classes)
        return PlainWalk(self._sizes, recipe, state, classes, keep_source)

    def linear(self, rows: torch.Tensor, weight: Weight, classes: torch.Tensor) -> torch.Tensor:
        """Multiply each row by the matrix of its class, in FP32."""
        return self._mine(lambda some, block: ops.linear_by_class(some, weight, block), rows, block_of(classes, weight))

    def gated(
        self, rows: torch.Tensor, gate_up: Weight, down: Weight, classes: torch.Tensor, layout: str,
        numbers: ops.Activation,
    ) -> torch.Tensor:
        """Products and activation in FP32; the hidden values and the answer are rounded to BF16.

        All rows may share one of the two matrices while the other one has its classes.
        """
        blocks = max(len(gate_up), len(down))
        gate_up, down = gate_up.expand(blocks, -1, -1), down.expand(blocks, -1, -1)
        return self._mine(lambda some, block: ops.fused_dense_by_class(some, gate_up, down, block, layout, numbers, STATE),
                          rows, block_of(classes, gate_up))

    def turned(
        self, heads: torch.Tensor, scale: torch.Tensor, classes: torch.Tensor, small: float, angles: torch.Tensor,
        rule: TurnRule,
    ) -> torch.Tensor:
        """Norm and turn in FP32, with no rounding between them."""
        pairs = rule.channels()
        return self._mine(
            lambda some, block, turns: ops.rotate_pairs(ops.rms_norm_by_class(some, scale, block, small), turns, *pairs),
            heads, block_of(classes, scale), angles)

    def attend(
        self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, sinks: torch.Tensor, gates: torch.Tensor,
    ) -> torch.Tensor:
        """Attention and gates in FP32, with no rounding between them."""
        _need_rows(self._sizes.rows, queries, gates)
        _need_rows(self._sizes.all_rows, keys, values)
        found = []
        for mine in map(_cut, self._sizes.sequences()):
            seen = self._seen_from(mine.start)
            heads = ops.scored_sink_attention(queries[mine], keys[seen], values[seen], sinks)
            found.append(ops.gate_heads(heads, gates[mine]))
        return _joined(found)

    def add_up(self, parts: Sequence[torch.Tensor], factors: Sequence[float]) -> torch.Tensor:
        """Add in FP32 from the first part to the last."""
        total = factors[0] * parts[0].float()
        for part, factor in zip(parts[1:], factors[1:], strict=True):
            total = total + factor * part.float()
        return total

    def route(self, rows: torch.Tensor, router: torch.Tensor, bias: torch.Tensor, rule: RouteRule) -> Routed:
        """Choose in FP32. The sum under the shares runs from the best expert to the last one, before they are sorted.

        A vector or a score that is not finite leaves no best experts. The shares say so, and then the answer does.
        """
        _need_rows(self._sizes.all_rows, rows)
        lost = ~torch.isfinite(rows).all(dim=-1, keepdim=True)
        found = [ops.route_by_logistic(rows[part], router, bias, *rule, mark_lost=True)
                 for part in map(_cut, self._sizes.sequences(True))]
        experts, shares = (_joined(column) for column in zip(*found, strict=True))
        experts, order = experts.sort(dim=-1)
        return Routed(experts.to(torch.int32), shares.gather(-1, order).masked_fill(lost, torch.nan))

    def experts(
        self, rows: torch.Tensor, routed: Routed, bank: ExpertBank, layout: str, numbers: ops.Activation
    ) -> ops.GroupedRows:
        """Run head by head on the weights of the format's slow reader. Each expert's answer is rounded to BF16."""
        _need_rows(self._sizes.all_rows, rows, *routed)
        if rows.shape[1] != len(bank.heads):
            raise ValueError(f"rows of {rows.shape[1]} heads do not fit a bank of {len(bank.heads)}")
        answers, loads = [], []
        for head in range(len(bank.heads)):
            gate_up, down = (part[None] for part in bank.plain(head))
            done = [ops.grouped_fused_experts(
                rows[part, head, None], routed.experts[part, head, None], routed.shares[part, head, None], gate_up, down,
                layout, numbers, STATE) for part in map(_cut, self._sizes.sequences(True))]
            answers.append(_joined([each.rows for each in done]))
            loads.append(torch.stack([each.loads for each in done]).sum(dim=0))
        return ops.GroupedRows(torch.cat(answers, dim=1), torch.cat(loads))

    def _mine(self, function: Callable[..., torch.Tensor], *rows: torch.Tensor) -> torch.Tensor:
        """Run ``function`` on each sequence of my rows."""
        _need_rows(self._sizes.rows, *rows)
        return _joined([function(*(each[part] for each in rows)) for part in map(_cut, self._sizes.sequences())])

    def _seen_from(self, row: int) -> slice:
        """Return the rows of the clip between the same two borders as this one of mine."""
        whole = self._sizes.sequences(True)
        return _cut(next((part for part in whole if self._sizes.first_row + row < part.stop), whole[-1]))


class PlainWalk:
    """Implements ``Walk`` on ``cross_plain``."""

    def __init__(self, sizes: MathsSizes, recipe: StreamRecipe, state: torch.Tensor, classes: torch.Tensor,
                 keep_source: bool) -> None:
        self.state = state  # after the last answer that was written
        self._parts = [_cut(part) for part in sizes.sequences()]
        self._recipe, self._classes, self._keep_source = recipe, classes, keep_source
        self._steer: tuple[torch.Tensor, torch.Tensor] | None = None  # mixing tables and gains of the next write

    def start(self, wanted: Wanted) -> Row:
        """Read and normalize the row of the first sublayer."""
        if self._steer is not None:
            raise RuntimeError("this walk has started; use cross, or ask the maths for another walk")
        return self._read(None, wanted)

    def cross(self, answer: torch.Tensor, wanted: Wanted) -> Row:
        """Write a sublayer's answer, then read for the next one."""
        return self._read(answer, wanted)

    def finish(self, answer: torch.Tensor) -> torch.Tensor:
        """Write the last answer and return the state."""
        self.state = _joined([cross_plain(self._recipe, self.state[part], self._classes[part], self._written(answer, part),
                                          None).state for part in self._parts])
        self._steer = None
        return self.state

    def _read(self, answer: torch.Tensor | None, wanted: Wanted) -> Row:
        found = [cross_plain(self._recipe, self.state[part], self._classes[part],
                             None if answer is None else self._written(answer, part), wanted) for part in self._parts]
        state, numbers, source, normed = _together(found)
        steer = [coefficients_plain(self._recipe, numbers[part]) for part in self._parts]
        self.state, self._steer = state, (_joined([mix for mix, _ in steer]), _joined([gains for _, gains in steer]))
        return Row(normed, source if self._keep_source else None)

    def _written(self, answer: torch.Tensor, part: slice) -> Written:
        if self._steer is None:
            raise RuntimeError("nothing was read in this walk, so no answer can be written; begin with start")
        mix, gains = self._steer
        return Written(answer[part], mix[part], gains[part])


def _together(found: Sequence[Crossed]) -> tuple[torch.Tensor, ...]:
    """Join the sequences again: the state, the numbers, the row and the normed row."""
    return tuple(_joined([part for part in column if part is not None]) for column in zip(*found, strict=True))


def _joined(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    return parts[0] if len(parts) == 1 else torch.cat(list(parts))


def _cut(part: range) -> slice:
    return slice(part.start, part.stop)


def _need_rows(count: int, *tensors: torch.Tensor) -> None:
    if any(len(tensor) != count for tensor in tensors):
        raise ValueError(f"{[len(tensor) for tensor in tensors]} rows were given where this clip has {count}")
