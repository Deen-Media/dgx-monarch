"""What reading a prompt costs: bytes at the worst moment, and multiplications, as formulas. No torch here.

The bytes are those that the part itself holds: one layer's weights in the
type of the state, and its own rows. What the source of the weights needs to
read or decode a tensor comes on top, and so does a kernel's own scratch space:
on the CPU, torch's matrix library copies the matrix that it works with.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .sizes import FULL, LINEAR, TextSizes, VisionSizes

WIDE = 4  # bytes of an FP32 number


@dataclass(frozen=True)
class Peak:
    """Bytes at the worst moment. Both moments of a layer are looked at and the larger sum is given."""

    weights: int
    work: int

    @property
    def total(self) -> int:
        return self.weights + self.work


@dataclass(frozen=True)
class Reading:
    """The choices that the cost depends on; the same as in ``text.Manner``."""

    block: int
    at_once: int
    piece: int | None
    joined: bool
    state_bytes: int


def attention_numbers(sizes: TextSizes, kind: str) -> int:
    """How many weights the attention of one layer has, the small vectors left out."""
    if kind == LINEAR:
        out = sizes.asked_width + 2 * sizes.linear_out + 2 * sizes.linear_value_heads
        return sizes.width * out + sizes.asked_width * sizes.kernel
    return sizes.width * sizes.head_width * (3 * sizes.query_heads + 2 * sizes.key_heads)


def layer_numbers(sizes: TextSizes, kind: str) -> int:
    """How many weights one layer has, the small vectors left out. It is what the drive gives for each layer."""
    return attention_numbers(sizes, kind) + 3 * sizes.width * sizes.inner


def handed_on(sizes: TextSizes, layers: int, rows: int, state_bytes: int) -> int:
    """Bytes of the states that a prompt in several calls keeps between them, after ``rows`` rows.

    A later call holds those from before it as well until its last layer is done.
    """
    kinds = sizes.kinds[:layers]
    linear = ((sizes.kernel - 1) * sizes.asked_width * state_bytes
              + sizes.linear_out * sizes.linear_key_width * WIDE)
    full = 2 * rows * sizes.key_heads * sizes.head_width * state_bytes
    return kinds.count(LINEAR) * linear + kinds.count(FULL) * full


def text_peak(sizes: TextSizes, layers: int, rows: int, how: Reading) -> Peak:
    """The worst moment of ``run_layers`` for one prompt in one call."""
    size = how.state_bytes
    kept = 2 * rows * sizes.width * size  # the rows that go in and those that come out
    wide_rows = min(how.at_once, rows)
    moments = [Peak(3 * sizes.width * sizes.inner * size,
                    kept + rows * sizes.width * (2 * size + WIDE) + 3 * wide_rows * sizes.inner * size),
               # The second norm takes all rows at once in FP32, before the matrices are asked for.
               Peak(sizes.width * size, kept + 3 * rows * sizes.width * WIDE)]
    for kind in sorted(set(sizes.kinds[:layers])):
        work = _linear_work(sizes, rows, how) if kind == LINEAR else _full_work(sizes, rows, how)
        # In one pass the worst moment of linear attention comes before the gate and the last matrix are asked for.
        early = kind == LINEAR and (how.piece is None or how.piece >= rows)
        numbers = sizes.asked_width * sizes.width if early else attention_numbers(sizes, kind)
        moments.append(Peak(numbers * size, kept + work))
    return max(moments, key=lambda peak: peak.total)


def _linear_work(sizes: TextSizes, rows: int, how: Reading) -> int:
    """The worst moment is the triangular system of the memory rule."""
    piece = min(how.piece or rows, rows)
    full = -(-piece // how.block) * how.block
    keys, values = sizes.linear_value_heads * sizes.linear_key_width, sizes.linear_out
    asked = piece * (2 * keys + values) * WIDE
    blocks = full * (2 * keys + values) * WIDE
    systems = full * (2 * (keys + values) + 3 * sizes.linear_value_heads * how.block) * WIDE
    memory = 2 * values * sizes.linear_key_width * WIDE
    return asked + blocks + systems + memory + piece * (sizes.asked_width + sizes.width) * how.state_bytes


def _full_work(sizes: TextSizes, rows: int, how: Reading) -> int:
    """The worst moment is the attention itself: with torch's kernel the keys once for each query head, else the scores."""
    piece = min(how.piece or rows, rows)
    heads = sizes.query_heads * sizes.head_width
    own = piece * (4 * heads + sizes.width) * how.state_bytes
    state = 2 * 2 * rows * sizes.key_heads * sizes.head_width * how.state_bytes
    if how.joined:
        # A piece needs a mask, and the kernel turns it into numbers of the state's type.
        mask = piece * rows * (1 + how.state_bytes) if piece < rows else 0
        return own + state + 2 * rows * heads * how.state_bytes + mask
    scores = min(how.at_once, piece) * sizes.query_heads * rows
    return own + state + scores * (2 * WIDE + how.state_bytes + 1)  # 1 for the mask


def text_work(sizes: TextSizes, layers: int, rows: int, block: int) -> int:
    """Multiplications of all layers for one prompt. Pieces do not change them."""
    return sum(_layer_work(sizes, kind, rows, block) for kind in sizes.kinds[:layers])


def _layer_work(sizes: TextSizes, kind: str, rows: int, block: int) -> int:
    work = rows * layer_numbers(sizes, kind)
    if kind == FULL:
        return work + rows * rows * sizes.query_heads * sizes.head_width  # half of all pairs, for scores and for answers
    key, value = sizes.linear_key_width, sizes.linear_value_width
    a_row = 2 * block * key + block * value + block * (key + value) // 2 + 3 * key * value
    return work + rows * sizes.linear_value_heads * a_row


def vision_numbers(sizes: VisionSizes) -> int:
    """How many weights the vision half has, biases and norms left out."""
    return (sizes.width * sizes.patch_numbers + sizes.table_side**2 * sizes.width
            + sizes.blocks * _block_numbers(sizes) + _merger_numbers(sizes))


def _block_numbers(sizes: VisionSizes) -> int:
    return 4 * sizes.width**2 + 2 * sizes.width * sizes.inner


def _merger_numbers(sizes: VisionSizes) -> int:
    joined = sizes.merge**2 * sizes.width
    return joined * (joined + sizes.out)


def vision_peak(sizes: VisionSizes, steps: Sequence[int], how: Reading) -> Peak:
    """The worst moment of ``see`` for time steps of so many cells each: in a block, or in the merger."""
    cells, size = sum(steps), how.state_bytes
    kept = cells * (sizes.patch_numbers * WIDE + sizes.width * size)
    norm = 2 * cells * sizes.width * WIDE
    scores = 0 if how.joined else max(min(how.at_once, step) * step for step in steps) * sizes.heads * 2 * (size + WIDE)
    block = max(cells * 2 * sizes.inner * size, cells * 9 * sizes.width * size + scores)
    joined = sizes.merge**2 * sizes.width
    # The vision half drops each matrix before it asks for the next.
    moments = (Peak(sizes.width * max(3 * sizes.width, sizes.inner) * size, kept + norm + block),
               Peak(joined * max(joined, sizes.out) * size, kept + norm + cells * 2 * sizes.width * size))
    return max(moments, key=lambda peak: peak.total)


def vision_work(sizes: VisionSizes, steps: Sequence[int]) -> int:
    """Multiplications of the vision half. A time step sees only itself, so its cells count squared one by one."""
    cells = sum(steps)
    pairs = sum(step * step for step in steps)
    return (cells * (sizes.width * sizes.patch_numbers + sizes.blocks * _block_numbers(sizes))
            + 2 * sizes.blocks * pairs * sizes.width + cells // sizes.merge**2 * _merger_numbers(sizes))
