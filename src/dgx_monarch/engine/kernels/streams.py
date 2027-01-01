"""Run the stream pass: pick a design, check the tensors, and start its kernels.

``run_pass`` is the fast twin of ``streams_plain.cross_plain`` and works in
place. ``coefficients`` and ``run_balance`` turn a row's numbers into what the
next write needs. They are small and stand outside the pass, so another way to
make the tables (``StreamRecipe.mixing``) changes nothing in the heavy kernels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from .card import KernelCard
from .stream_kernels import FUSE_ROUNDING, kernels
from .streams_plain import STATE, Balance, StreamRecipe, Wanted, Written
from .triton_parts import launch

DESIGNS = ("again", "two", "held")
BALANCE_ROWS = 16  # tables that one small block balances
STAGES = 1  # for a kernel whose loop loads nothing ahead; said aloud, because Triton's default is 3


@dataclass(frozen=True)
class StreamTile:
    """One block's work: ``rows`` of the state, and the ``channels`` of each stream that it takes in a step.

    The design ``held`` takes a whole row at once. There ``channels`` is 0, and
    ``group`` says how many numbers it makes side by side; the others have 0 there.
    ``read_warps`` belong to the second pass of the design ``two``. ``stages`` is
    the number of steps through the channels that are under way at once: with 3,
    the loads of two later steps run while one is computed.
    """

    design: str
    rows: int
    channels: int
    group: int
    warps: int
    read_warps: int
    stages: int = STAGES

    def __post_init__(self) -> None:
        if self.design not in DESIGNS:
            raise ValueError(f"unknown design {self.design!r}; there are {', '.join(DESIGNS)}")
        sizes = (self.rows, self.group if self.design == "held" else self.channels)
        if any(size < 1 or size & (size - 1) for size in sizes):
            raise ValueError("rows, channels and group are powers of two")
        if self.design != "held" and self.group:
            raise ValueError("only the design held makes its numbers in groups")
        if self.stages < 1 or (self.design == "held" and self.stages > 1):
            raise ValueError("at least one stage, and no more in the design held, which has no steps to load ahead")

    def label(self) -> str:
        """The tile in a few characters, for cards and records."""
        inner = f"{self.group} numbers" if self.design == "held" else f"{self.channels} channels"
        ahead = f", {self.stages} stages" if self.stages > 1 else ""
        return f"{self.design} {self.rows} rows, {inner}, {self.warps} warps{ahead}"


# The candidates that are timed. The first is the quickest, the first of each design is the one on its card. Compiled for
# the Spark's chip with a width of 6144, none of them spills registers.
# Every block reads the whole matrix from the shared cache: 2,304 KiB for each row in ``held``, 288 in ``again`` and 144
# in ``two``. What counts besides is that loads run ahead: with one stage a block waited for memory in every step.
# ``again`` needs 74 KiB of shared memory, so an SM has room for one block at a time. At most 48 blocks of 8 rows are then
# open, 18.9 MB of state, and the chip's cache of 24 MB still holds them for the second reading. A tile that lets two such
# blocks onto an SM reads them from memory again.
TILES = {
    "again": (StreamTile("again", 8, 64, 0, 4, 0, stages=3),),
    "two": (StreamTile("two", 16, 32, 0, 4, 8, stages=3),),
    "held": (StreamTile("held", 1, 0, 4, 16, 0),),
}


@dataclass
class StreamRoom:
    """Where the pass puts what the next sublayer needs. ``source`` is the read row before its norm, if it is wanted."""

    numbers: Tensor
    normed: Tensor
    source: Tensor | None

    @classmethod
    def allocate(cls, recipe: StreamRecipe, rows: int, keep_source: bool, device: torch.device | str) -> StreamRoom:
        """Room for ``rows`` rows."""
        def wide() -> Tensor:
            return torch.empty(rows, recipe.width, dtype=STATE, device=device)

        return cls(torch.empty(rows, recipe.numbers, dtype=torch.float32, device=device), wide(),
                   wide() if keep_source else None)

    @staticmethod
    def planned_bytes(recipe: StreamRecipe, rows: int, keep_source: bool) -> int:
        """Bytes that ``allocate`` will take."""
        return rows * (4 * recipe.numbers + 2 * recipe.width * (2 if keep_source else 1))


def check_pass(recipe: StreamRecipe, state: Tensor, classes: Tensor, room: StreamRoom | None,
               written: Written | None, wanted: Wanted | None) -> None:
    """Refuse tensors that are not as the recipe says: a kernel would read or write past their end without an error."""
    rows, count = state.shape[0], recipe.streams
    given: list[tuple[str, Tensor, tuple[int, ...], torch.dtype]] = [
        ("state", state, (rows, recipe.row), STATE), ("classes", classes, (rows,), torch.int32)]
    if written is None and wanted is None:
        raise ValueError("a pass writes, reads, or does both")
    if written is not None:
        answer = written.answer
        if tuple(answer.shape) != (rows, recipe.width) or answer.dtype != STATE or answer.stride(1) != 1:
            raise ValueError(f"the answer must be {(rows, recipe.width)} of {STATE} with its channels side by side")
        given += [("mix", written.mix, (rows, count, count), torch.float32),
                  ("gains", written.gains, (rows, count), torch.float32)]
    if wanted is not None:
        if room is None:
            raise ValueError("a pass that reads needs room for its results")
        given += [("matrices", wanted.matrices, (wanted.matrices.shape[0], recipe.numbers, recipe.row), torch.float32),
                  ("bias", wanted.bias, (recipe.numbers,), torch.float32),
                  ("scales", wanted.scales, (wanted.scales.shape[0], recipe.width), torch.float32),
                  ("numbers", room.numbers, (rows, recipe.numbers), torch.float32),
                  ("normed", room.normed, (rows, recipe.width), STATE)]
        if room.source is not None:
            given.append(("source", room.source, (rows, recipe.width), STATE))
    for name, tensor, size, dtype in given:
        if tuple(tensor.shape) != size or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(f"{name} must be {size} in one run of {dtype}, not {tuple(tensor.shape)} of {tensor.dtype}")
    tensors = {name: tensor for name, tensor, _, _ in given} | ({"answer": written.answer} if written else {})
    _check_apart({name: _place(tensor) for name, tensor in tensors.items()}, rows)


def _place(tensor: Tensor) -> tuple[int, int]:
    """The first byte of a tensor and the first one behind it."""
    last = sum((size - 1) * step for size, step in zip(tensor.shape, tensor.stride(), strict=True))
    return tensor.data_ptr(), tensor.data_ptr() + (last + 1) * tensor.element_size()


def _check_apart(places: dict[str, tuple[int, int]], rows: int) -> None:
    """Refuse a result that shares memory with anything else. Only the state is read and written in one place."""
    for name in ("state", "numbers", "normed", "source"):
        if rows == 0 or name not in places:
            continue
        start, stop = places[name]
        for other, (first, last) in places.items():
            if other != name and first < stop and start < last:
                raise ValueError(f"{name} and {other} share memory")


def check_classes(classes: Tensor, count: int) -> None:
    """Refuse a class without a block. This waits for the GPU, so do it once for a clip and not in every pass."""
    if classes.numel() and not 0 <= int(classes.min()) <= int(classes.max()) < count:
        raise ValueError(f"a class lies outside 0 to {count - 1}")


def run_pass(recipe: StreamRecipe, state: Tensor, classes: Tensor, room: StreamRoom | None, tile: StreamTile,
             written: Written | None, wanted: Wanted | None) -> None:
    """Write ``state [rows, streams * width]`` in place, then fill ``room`` for the next sublayer.

    ``classes [rows]`` is INT32 and must have passed ``check_classes``. The call
    never waits for the GPU. A weight that is not finite spoils the rows of its own
    class and no others.
    """
    check_pass(recipe, state, classes, room, written, wanted)
    rows = state.shape[0]
    if rows == 0:
        return
    piece = recipe.width & -recipe.width  # the largest power of two that divides the width
    built = kernels()
    sizes: dict[str, Any] = {
        "WIDTH": recipe.width, "STREAMS": recipe.streams, "NUMBERS": recipe.numbers, "READ_AT": recipe.read_at,
        "ROUNDED": recipe.rounded, "PIECES": recipe.width // piece, "PIECE": piece}
    # A half pass never touches what belongs to the other half, so any pointer stands in for it.
    put = (written.answer, written.mix, written.gains, written.answer.stride(0)) if written else (state,) * 3 + (0,)
    answer, mix, gains, step = put
    if wanted is None or room is None:
        launch(built.held, rows, state, answer, mix, gains, classes, *(state,) * 6, rows, step, 1.0, 0.0,
               **sizes, MATRICES=1, SCALES=1, KEEP=False, WRITE=True, READ=False, BM=1, GROUP=1, num_warps=8,
               num_stages=STAGES, fused=FUSE_ROUNDING)
        return
    source = room.normed if room.source is None else room.source
    flags: dict[str, Any] = {"SCALES": wanted.scales.shape[0], "KEEP": room.source is not None}
    both = {**sizes, **flags, "MATRICES": wanted.matrices.shape[0], "WRITE": written is not None,
            "BM": tile.rows, "num_warps": tile.warps, "num_stages": tile.stages, "fused": FUSE_ROUNDING}
    given = (state, answer, mix, gains, classes, wanted.matrices, wanted.bias, wanted.scales, room.numbers, source,
             room.normed, rows, step, recipe.factor, recipe.small)
    blocks = -(-rows // tile.rows)
    if tile.design == "held":
        if recipe.numbers % tile.group:
            raise ValueError(f"groups of {tile.group} do not divide {recipe.numbers} numbers")
        launch(built.held, blocks, *given, **both, READ=True, GROUP=tile.group)
        return
    if recipe.width % tile.channels:
        raise ValueError(f"steps of {tile.channels} channels do not divide a width of {recipe.width}")
    slots = 1 << (recipe.numbers - 1).bit_length()
    if tile.design == "again":
        launch(built.swept, blocks, *given, **both, AGAIN=True, BK=tile.channels, SLOTS=slots)
        return
    launch(built.swept, blocks, *given, **both, AGAIN=False, BK=tile.channels, SLOTS=slots)
    launch(built.gather, rows, state, classes, wanted.scales, room.numbers, source, room.normed, rows, recipe.small,
           **sizes, **flags, num_warps=tile.read_warps, num_stages=STAGES, fused=FUSE_ROUNDING)


def run_balance(recipe: StreamRecipe, raw: Tensor) -> Tensor:
    """The fast twin of ``streams_plain.balance_plain`` for tables whose side is a power of two."""
    rows, count = raw.shape[0], raw.shape[1]
    if raw.dim() != 3 or raw.shape[2] != count or count & (count - 1) or raw.dtype != torch.float32:
        raise ValueError(f"tables must be FP32 [rows, n, n] with n a power of two, not {tuple(raw.shape)}")
    raw = raw.contiguous()
    tables = torch.empty_like(raw)
    rounds = 0 if recipe.mixing == "softmax" else recipe.rounds
    launch(kernels().balance, -(-rows // BALANCE_ROWS), raw, tables, rows, rounds, recipe.round_small, STREAMS=count,
           FIRST=2 if recipe.rows_first else 1, SHARES=recipe.mixing != "rounds", LARGEST=recipe.mixing == "softmax-rounds",
           BM=BALANCE_ROWS, num_warps=4, num_stages=STAGES, fused=FUSE_ROUNDING)
    return tables


def coefficients(recipe: StreamRecipe, numbers: Tensor, balance: Balance) -> tuple[Tensor, Tensor]:
    """Mixing tables and gains as in ``streams_plain.coefficients_plain``, for all rows in one call.

    The work is element by element, so the row count cannot change the bytes.
    """
    count = recipe.streams
    mix = balance(recipe, numbers[:, recipe.mix_at:recipe.mix_at + count**2].reshape(-1, count, count))
    gains = recipe.write_gain * torch.sigmoid(numbers[:, recipe.write_at:recipe.write_at + count])
    mix = mix.transpose(1, 2).contiguous() if recipe.turned else mix
    if recipe.rounded:
        mix, gains = mix.to(torch.bfloat16).float(), gains.to(torch.bfloat16).float()
    return mix, gains


def _card(design: str, product: str) -> KernelCard:
    tile = TILES[design][0]
    return KernelCard(
        name=f"streams-{design}",
        part="streams",
        shapes="any rows of 4 streams of 6144, classes in any order, one matrix for all or one for each class",
        formats=("bf16 state", "fp32 matrices"),
        arithmetic=f"FP32 mixing and read sum in stream order, state and results in BF16, {product}",
        twin="streams_plain.cross_plain",
        row_multiple=1,
        settings={"design": design, "tile": tile.label(), "enable_fp_fusion": FUSE_ROUNDING},
    )


CARDS = {design: _card(design, product) for design, product in (
    ("again", "products of BF16 values with the three BF16 parts of each weight on the tensor cores, tiles added in FP32"),
    ("two", "products of BF16 values with the three BF16 parts of each weight on the tensor cores, tiles added in FP32"),
    ("held", "FP32 products with the matrix, fused, added as a tree"),
)}
