"""Sizes, random inputs, the stand-in and the comparison of the stream pass experiments."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any, NamedTuple

import torch
from torch import Tensor

from dgx_monarch.engine import ops
from dgx_monarch.engine.kernels import streams
from dgx_monarch.engine.kernels.streams import StreamRoom, StreamTile
from dgx_monarch.engine.kernels.streams_plain import (
    STATE,
    Balance,
    StreamRecipe,
    Wanted,
    Written,
    balance_plain,
    block_of,
    coefficients_plain,
    cross_plain,
    read_weights,
)

from .kernel_bench import same_bytes

CLASSES = 3
# The pass that is measured. The kernels have no sizes of their own. ``mixing`` is one of ``streams_plain.MIXINGS``,
# and the one here is what tests with real weights chose.
RECIPE = StreamRecipe(streams=4, width=6144, read_at=0, write_at=4, mix_at=8, write_gain=2.0, factor=1.0,
                      small=1e-6, rounded=False, turned=False, mixing="softmax-rounds", rounds=20, round_small=1e-12,
                      rows_first=False)
STAND_IN_ROWS = 512  # rows in each call of the stand-in
# The share of each class in a clip, about: pictures, sound, text. They lie mixed here, which is the hardest order.
SHARES = (0.97, 0.01, 0.02)
Pass = Callable[[StreamRecipe, Tensor, Tensor, StreamRoom | None, Written | None, Wanted | None], None]


def balance_torch(recipe: StreamRecipe, raw: Tensor) -> Tensor:
    """The mixing tables of all rows in one call, in plain torch."""
    if recipe.mixing == "rounds":
        shares = torch.exp(raw - raw.amax(dim=(1, 2), keepdim=True))
    else:
        shares = torch.softmax(raw, dim=2)
        if recipe.mixing == "softmax-rounds":
            shares = shares / shares.amax(dim=(1, 2), keepdim=True)
    for _ in range(0 if recipe.mixing == "softmax" else recipe.rounds):
        for dim in (2, 1) if recipe.rows_first else (1, 2):
            shares = shares / (shares.sum(dim=dim, keepdim=True) + recipe.round_small)
    return shares


@dataclass
class StreamCase:
    """Everything one pass needs, for some rows. ``written`` belongs to the sublayer before, ``wanted`` to the next."""

    recipe: StreamRecipe
    state: Tensor
    classes: Tensor
    written: Written
    wanted: Wanted

    def rows(self, which: Tensor | slice) -> StreamCase:
        """The same pass for other rows, or for these rows in another order. The state is copied."""
        before = self.written
        cut = Written(before.answer[which].contiguous(), before.mix[which].contiguous(),
                      before.gains[which].contiguous())
        return replace(self, state=self.state[which].clone(), classes=self.classes[which].contiguous(), written=cut)

    def on_cpu(self) -> StreamCase:
        """The same pass with every tensor on the CPU, where the plain twin does not hang on a GPU library."""
        before, after = self.written, self.wanted
        return replace(self, state=self.state.cpu(), classes=self.classes.cpu(),
                       written=Written(before.answer.cpu(), before.mix.cpu(), before.gains.cpu()),
                       wanted=Wanted(after.matrices.cpu(), after.bias.cpu(), after.scales.cpu()))


def normal(source: torch.Generator, *size: int, dtype: torch.dtype = torch.float32) -> Tensor:
    """Normal random numbers on the generator's device."""
    return torch.randn(*size, generator=source, dtype=dtype, device=source.device)


def wanted_by(recipe: StreamRecipe, blocks: int, source: torch.Generator) -> Wanted:
    """A made-up next sublayer: ``blocks`` matrices, and a scale for each class."""
    return Wanted(normal(source, blocks, recipe.numbers, recipe.row) * recipe.row**-0.5,
                  normal(source, recipe.numbers) * 0.1, 1.0 + 0.1 * normal(source, CLASSES, recipe.width))


def make_case(recipe: StreamRecipe, rows: int, blocks: int, seed: int, device: str) -> StreamCase:
    """Random rows with their classes in mixed order, and coefficients from random numbers."""
    source = torch.Generator(device).manual_seed(seed)
    classes = mixed_classes(rows, source)
    balance = streams.run_balance if device == "cuda" else balance_plain
    mix, gains = streams.coefficients(recipe, normal(source, rows, recipe.numbers), balance)
    written = Written(normal(source, rows, recipe.width, dtype=STATE), mix, gains)
    return StreamCase(recipe, normal(source, rows, recipe.row, dtype=STATE), classes, written,
                      wanted_by(recipe, blocks, source))


HARD_ROWS = ("zeros", "1e-38", "1e-4", "1e6", "1e15", "sizes from 1e-9 to 1e9 in one row", "nearly cancelling",
             "one inf", "one nan")


def make_hard(case: StreamCase) -> None:
    """Overwrite the first rows, in place, with the ones that ``HARD_ROWS`` names."""
    recipe, state, answer = case.recipe, case.state, case.written.answer
    spread = torch.logspace(-9, 9, recipe.row, device=state.device)[torch.randperm(recipe.row, device=state.device)]
    for row, size in ((0, 0.0), (1, 1e-38), (2, 1e-4), (3, 1e6), (4, 1e15)):
        state[row], answer[row] = (state[row].float() * size).to(STATE), (answer[row].float() * size).to(STATE)
    state[5] = (state[5].float() * spread).to(STATE)
    half = state[6].view(recipe.streams, recipe.width)
    half[1::2] = -half[0::2]
    case.written.gains[6] = 1e-3
    state[7, recipe.width // 2] = float("inf")
    state[8, recipe.width // 3] = float("nan")


def tile_pass(tile: StreamTile) -> Pass:
    """The engine's pass with one tile."""
    def run(recipe: StreamRecipe, state: Tensor, classes: Tensor, room: StreamRoom | None, written: Written | None,
            wanted: Wanted | None) -> None:
        streams.run_pass(recipe, state, classes, room, tile, written, wanted)
    return run


def plain_pass(recipe: StreamRecipe, state: Tensor, classes: Tensor, room: StreamRoom | None,
               written: Written | None, wanted: Wanted | None) -> None:
    """The plain twin, with its results put where the kernel puts them."""
    _put(cross_plain(recipe, state, classes, written, wanted), state, room)


def stand_in_pass(recipe: StreamRecipe, state: Tensor, classes: Tensor, room: StreamRoom | None,
                  written: Written | None, wanted: Wanted | None) -> None:
    """The same work in plain torch without a kernel of ours, in calls of ``STAND_IN_ROWS`` rows."""
    for first in range(0, state.shape[0], STAND_IN_ROWS):
        rows = slice(first, first + STAND_IN_ROWS)
        wide = state[rows].float().unflatten(1, (recipe.streams, recipe.width))
        if written is not None:
            wide = torch.baddbmm(written.gains[rows, :, None] * written.answer[rows, None].float(), written.mix[rows],
                                 wide)
            state[rows] = wide.to(STATE).flatten(1)
            wide = state[rows].float().unflatten(1, (recipe.streams, recipe.width))
        if wanted is None or room is None:
            continue
        flat = ops.unit_rms(wide.flatten(1), recipe.small, -1)
        which = block_of(classes[rows], wanted.matrices)
        numbers = flat @ wanted.matrices[0].T
        for block in range(1, wanted.matrices.shape[0]):
            numbers = torch.where((which == block)[:, None], flat @ wanted.matrices[block].T, numbers)
        numbers = numbers * recipe.factor + wanted.bias
        weights = read_weights(recipe, numbers)
        read = (weights[:, :, None] * wide).sum(1).to(STATE).float()
        scale = wanted.scales[block_of(classes[rows], wanted.scales).long()]
        room.numbers[rows], room.normed[rows] = numbers, (ops.unit_rms(read, recipe.small, -1) * scale).to(STATE)
        if room.source is not None:
            room.source[rows] = read.to(STATE)


def _put(found: Any, state: Tensor, room: StreamRoom | None) -> None:
    state.copy_(found.state)
    if room is not None and found.numbers is not None:
        room.numbers.copy_(found.numbers)
        room.normed.copy_(found.normed)
        if room.source is not None:
            room.source.copy_(found.source)


class StreamKernel(NamedTuple):
    """A way to run the pass, and the way to balance tables that goes with it."""

    run: Pass
    balance: Balance


# By the name on the card. A stand-in is used only where its name is given.
KERNELS = {
    **{card.name: StreamKernel(tile_pass(streams.TILES[design][0]), streams.run_balance)
       for design, card in streams.CARDS.items()},
    "standin-streams": StreamKernel(stand_in_pass, balance_torch),
    "plain-streams": StreamKernel(plain_pass, balance_plain),
}


class StreamPart:
    """The streams of one Spark's rows through a chain of sublayers: one pass between two of them."""

    def __init__(self, recipe: StreamRecipe, kernel: StreamKernel, state: Tensor, classes: Tensor,
                 wanted: Sequence[Wanted]) -> None:
        self.recipe, self.state, self.classes = recipe, state, classes
        self._kernel, self._wanted, self._next = kernel, wanted, 0
        self._room = StreamRoom.allocate(recipe, state.shape[0], False, state.device)
        self._mix: Tensor | None = None
        self._gains: Tensor | None = None

    def start(self) -> Tensor:
        """Read for the first sublayer. Returns its normed input; the next pass overwrites it."""
        self._next, self._mix, self._gains = 0, None, None
        return self._pass(None)

    def cross(self, answer: Tensor) -> Tensor:
        """Write a sublayer's answer and read for the next one."""
        return self._pass(self._written(answer))

    def finish(self, answer: Tensor) -> None:
        """Write the last answer."""
        self._kernel.run(self.recipe, self.state, self.classes, None, self._written(answer), None)

    def _written(self, answer: Tensor) -> Written:
        if self._mix is None or self._gains is None:
            raise RuntimeError("a write needs the read before it")
        return Written(answer, self._mix, self._gains)

    def _pass(self, written: Written | None) -> Tensor:
        wanted = self._wanted[self._next % len(self._wanted)]
        self._next += 1
        self._kernel.run(self.recipe, self.state, self.classes, self._room, written, wanted)
        self._mix, self._gains = streams.coefficients(self.recipe, self._room.numbers, self._kernel.balance)
        return self._room.normed


def mixed_classes(rows: int, source: torch.Generator) -> Tensor:
    """A class for each row in mixed order, with about the shares of a clip."""
    drawn = torch.rand(rows, generator=source, device=source.device)
    return (drawn > SHARES[0]).int() + (drawn > SHARES[0] + SHARES[1]).int()


def true_numbers(case: StreamCase, state: Tensor) -> Tensor:
    """The numbers of a written state in FP64, for a few rows."""
    recipe, wide = case.recipe, state.double()
    unit = wide * torch.rsqrt(wide.square().mean(1, keepdim=True) + recipe.small)
    numbers = torch.empty(state.shape[0], recipe.numbers, dtype=torch.float64, device=state.device)
    which = block_of(case.classes, case.wanted.matrices)
    for block, matrix in enumerate(case.wanted.matrices.double()):
        numbers[which == block] = unit[which == block] @ matrix.T
    return numbers * recipe.factor + case.wanted.bias.double()


def run_case(case: StreamCase, run: Pass, keep_source: bool) -> dict[str, Tensor]:
    """One pass on a copy of the state. Returns everything it wrote."""
    state = case.state.clone()
    room = StreamRoom.allocate(case.recipe, state.shape[0], keep_source, state.device)
    for part in (room.numbers, room.normed, room.source):
        if part is not None:
            part.fill_(7.0)  # a result that was never written then shows
    run(case.recipe, state, case.classes, room, case.written, case.wanted)
    found = {"state": state, "numbers": room.numbers, "normed": room.normed}
    return found | ({"source": room.source} if room.source is not None else {})


def same_values(first: Tensor, second: Tensor) -> bool:
    """Equal bytes, except that every NaN counts as the same one: the CPU and the GPU write a NaN with other bits."""
    return same_bytes(*(torch.where(part.isnan(), torch.full_like(part, float("nan")), part)
                        for part in (first, second)))


def bf16_steps(first: Tensor, second: Tensor) -> Tensor:
    """How many BF16 numbers lie between two values; 0 for equal ones, the signs of zero and two NaN included."""
    def place(values: Tensor) -> Tensor:
        bits = values.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    apart = (place(first) - place(second)).abs()
    return torch.where(first.isnan() & second.isnan(), 0, apart)


def distances(found: dict[str, Tensor], wanted: dict[str, Tensor]) -> dict[str, float]:
    """How far two results lie apart: the share of BF16 values that differ, the most steps, and the largest number."""
    said: dict[str, float] = {}
    for name in sorted(set(found) & set(wanted) - {"numbers"}):
        apart = bf16_steps(found[name], wanted[name])
        said[f"{name} differs in"] = float((apart > 0).double().mean())
        said[f"{name} most steps"] = float(apart.max()) if apart.numel() else 0.0
        if name == "normed":
            # Two steps come from two roundings, of the read row and of its norm. A value near zero may lie many steps
            # from its twin and still be right beside the row's own size of 1, so here the distance itself counts.
            far = (found[name].float() - wanted[name].float()).abs()[apart > 2]
            said["normed largest difference beyond two steps"] = float(far.nan_to_num(0.0).max()) if far.numel() else 0.0
    first, second = found["numbers"].double(), wanted["numbers"].double()
    both = first.isfinite() & second.isfinite()
    said["numbers largest difference"] = float((first - second)[both].abs().max()) if bool(both.any()) else 0.0
    said["not finite in one only"] = float(sum(
        int((found[name].isfinite() != wanted[name].isfinite()).sum()) for name in wanted))
    return said


def uneven_cuts(rows: int, seed: int) -> Sequence[tuple[int, int]]:
    """Row shares of very different size, some of a single row, as if several Sparks held them."""
    source = torch.Generator().manual_seed(seed)
    inner = torch.randint(1, max(rows, 2), (4,), generator=source).tolist() if rows > 1 else []
    edges = sorted({0, rows, *(cut for cut in inner if cut < rows), *([1] if rows > 1 else [])})
    return list(pairwise(edges))


def next_coefficients(recipe: StreamRecipe, numbers: Tensor, fast: bool) -> tuple[Tensor, Tensor]:
    """What the next write needs, by the small kernel or by the plain operations."""
    return streams.coefficients(recipe, numbers, streams.run_balance) if fast else coefficients_plain(recipe, numbers)


def case_bytes(recipe: StreamRecipe, rows: int) -> int:
    """Memory of one case: its state and answer, rows in another order, and three sets of results with their states."""
    case = rows * (2 * recipe.row + 2 * recipe.width + 2 * 4 * recipe.numbers)
    found = rows * 2 * recipe.row + StreamRoom.planned_bytes(recipe, rows, False)
    return 2 * case + 3 * found + 3 * 4 * CLASSES * recipe.numbers * recipe.row
