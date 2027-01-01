"""The vision half: rows of pixels in, rows as wide as a token row out.

A picture, or one time step of a clip, sees only itself. So the rows of several
pictures go through the same blocks side by side, and each could as well be
calculated alone.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch.nn import functional

from ...ops import rotate_halves, unit_deviation, written_attention
from ..weights import NamedTensors
from .rotary import cell_turns
from .sizes import VisionSizes

ROOT = "model.visual."
Grid = tuple[int, int, int]  # time steps, lines and columns of cells

Take = Callable[[str], torch.Tensor]


def cell_order(lines: int, columns: int, merge: int) -> torch.Tensor:
    """Return (line, column) of each cell in the order of the rows.

    Cells go by squares of ``merge`` x ``merge``, because the merger joins one square into one row.
    """
    if lines % merge or columns % merge:
        raise ValueError(f"{lines} x {columns} cells do not divide into squares of {merge}")
    cells = torch.cartesian_prod(torch.arange(lines), torch.arange(columns)).view(lines, columns, 2)
    squares = cells.view(lines // merge, merge, columns // merge, merge, 2)
    return squares.transpose(1, 2).reshape(-1, 2)


def learned_places(cells: torch.Tensor, lines: int, columns: int, table: torch.Tensor, side: int) -> torch.Tensor:
    """Read the square table of places at each cell, mixing its four neighbours; FP32.

    The corners of the picture meet the corners of the table.
    """
    last = side - 1
    spots = []
    for axis, count in enumerate((lines, columns)):
        exact = cells[:, axis].double() * last / max(count - 1, 1)
        low = exact.floor()
        spots.append((low.long(), (exact - low).float()))
    (line, down), (column, right) = spots
    total = torch.zeros(cells.shape[0], table.shape[1], device=table.device)
    for step_line, weight_line in ((0, 1 - down), (1, down)):
        for step_column, weight_column in ((0, 1 - right), (1, right)):
            number = (line + step_line).clamp(max=last) * side + (column + step_column).clamp(max=last)
            weight = (weight_line * weight_column)[:, None].to(table.device)
            total += weight * table[number.to(table.device)].float()
    return total


def layer_norm(rows: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    return (unit_deviation(rows, eps) * weight.float() + bias.float()).to(rows.dtype)


def see(
    patches: torch.Tensor,
    grids: Sequence[Grid],
    weights: NamedTensors,
    sizes: VisionSizes,
    *,
    at_once: int,
    kind: torch.dtype,
    joined: bool,
    after_block: Callable[[int, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Turn cells [cells, numbers of a cell] into rows [cells / merge squared, out].

    The cells of all ``grids`` follow one another. Weights are asked for block
    by block, each tensor once. ``joined`` takes torch's joined attention kernel;
    without it the scores are written out for ``at_once`` cells at a time.
    """
    cells = sum(time * lines * columns for time, lines, columns in grids)
    if patches.shape != (cells, sizes.patch_numbers) or not cells:
        raise ValueError(f"{tuple(patches.shape)} numbers for {cells} cells of {sizes.patch_numbers}")

    def take(name: str) -> torch.Tensor:
        return weights[ROOT + name].to(device=patches.device, dtype=kind)

    # A plain matrix, not a convolution: the BF16 convolution of some processor libraries has given wrong results.
    rows = functional.linear(
        patches.to(kind), take("patch_embed.proj.weight").reshape(sizes.width, -1), take("patch_embed.proj.bias"))
    table = weights[ROOT + "pos_embed.weight"].to(patches.device)
    orders = {(lines, columns): cell_order(lines, columns, sizes.merge) for _, lines, columns in grids}
    places = {shape: learned_places(order, *shape, table, sizes.table_side).to(kind)
              for shape, order in orders.items()}
    turns = {shape: cell_turns(order.to(patches.device), sizes.width // sizes.heads, sizes.base)
             for shape, order in orders.items()}
    steps = [(lines, columns) for time, lines, columns in grids for _ in range(time)]
    rows = rows + torch.cat([places[shape] for shape in steps])
    del table, places
    for block in range(sizes.blocks):
        rows = _one_block(rows, steps, turns, _under(take, f"blocks.{block}."), sizes, None if joined else at_once)
        if after_block is not None:
            after_block(block, rows)
    return _merge(rows, take, sizes)


def _under(take: Take, front: str) -> Take:
    return lambda name: take(front + name)


def _one_block(
    rows: torch.Tensor,
    steps: list[tuple[int, int]],
    turns: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]],
    take: Take,
    sizes: VisionSizes,
    at_once: int | None,
) -> torch.Tensor:
    normed = layer_norm(rows, take("norm1.weight"), take("norm1.bias"), sizes.eps)
    mixed = functional.linear(normed, take("attn.qkv.weight"), take("attn.qkv.bias"))
    parts = mixed.view(rows.shape[0], 3, sizes.heads, -1).unbind(1)
    seen, start = [], 0
    for shape in steps:
        here = slice(start, start + shape[0] * shape[1])
        cos, sin = (part[:, None] for part in turns[shape])  # the same for every head
        query, key = (rotate_halves(part[here].float(), cos, sin).to(rows.dtype) for part in parts[:2])
        seen.append(_look_around(query, key, parts[2][here], at_once))
        start = here.stop
    rows = rows + functional.linear(torch.cat(seen).flatten(1), take("attn.proj.weight"), take("attn.proj.bias"))
    normed = layer_norm(rows, take("norm2.weight"), take("norm2.bias"), sizes.eps)
    inner = functional.linear(normed, take("mlp.linear_fc1.weight"), take("mlp.linear_fc1.bias"))
    inner = functional.gelu(inner, approximate="tanh")
    return rows + functional.linear(inner, take("mlp.linear_fc2.weight"), take("mlp.linear_fc2.bias"))


def _look_around(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, at_once: int | None) -> torch.Tensor:
    """Let every cell of one time step look at all its cells; [cells, heads, width] each. None takes torch's kernel."""
    if at_once is None:
        query, key, value = (part.transpose(0, 1)[None] for part in (query, key, value))
        return functional.scaled_dot_product_attention(query, key, value)[0].transpose(0, 1)
    keys, values = key.transpose(0, 1), value.transpose(0, 1)
    return torch.cat([written_attention(some.transpose(0, 1), keys, values, None).transpose(0, 1)
                      for some in query.split(at_once)])


def _merge(rows: torch.Tensor, take: Take, sizes: VisionSizes) -> torch.Tensor:
    """Join each square of cells into one row. This GELU is the exact one, unlike that of the blocks."""
    normed = layer_norm(rows, take("merger.norm.weight"), take("merger.norm.bias"), sizes.eps)
    squares = normed.reshape(-1, sizes.merge**2 * sizes.width)
    inner = functional.linear(squares, take("merger.linear_fc1.weight"), take("merger.linear_fc1.bias"))
    inner = functional.gelu(inner, approximate="none")
    return functional.linear(inner, take("merger.linear_fc2.weight"), take("merger.linear_fc2.bias"))
