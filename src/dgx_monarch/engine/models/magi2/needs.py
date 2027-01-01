"""What a whole job takes of memory and of the drive, counted from its sheets. It loads no torch.

The plain forward pass and the published decoders are counted here. Every
number is an estimate that leans to the high side: a start that is refused for
lack of memory costs a minute, and one that runs out of it costs hours.
"""
from __future__ import annotations

from math import ceil

from ...api import Basis, MemoryLine
from ...parts.picture.costs import decoder_cost, window_cost
from ...parts.picture.sizes import CoderSizes, WindowSizes
from ...parts.picture.windows import windows
from ...parts.sound.costs import decode_cost
from ...parts.sound.sizes import SoundSizes
from ..contract import Needs
from .planning import FULL, HALF, planner_sheet
from .sheet import Magi2Sheet
from .sizes import Magi2Job
from .tensors import BANK, tensor_table

COLOURS = 3
# An expert head while it is read: once in FP32 as the format gives it, that is two times BF16, once in BF16, and
# once more where the plain pass puts the heads of a call side by side. Measured with the published files on a CPU,
# a read takes 2.0 GiB beside its bank of 1.5 GiB.
COPIES_OF_A_BANK = 4
# The reader unpacks a matrix whole. Measured in the same way, the widest one, 1.1 GiB in BF16, took up to 9.5 GiB.
COPIES_OF_A_MATRIX = 9
# The plain pass makes each sum in FP32 from rows in BF16, and holds a few results of a layer at the same time.
ROOM_FOR_SUMS = 2
# What a GPU needs beside the slices that a picture decoder holds: room for the library of the convolutions, and what
# torch keeps for later. Measured at 896 x 512 pixels and 65 frames (2027-01-01), a window of the fast decoder took
# 2.7 GiB in BF16 and 3.5 GiB in FP32, where its slices alone are 1.4 and 2.6, and the slow decoder took 9.8 GiB.
ROOM_FOR_CONVOLUTIONS = 1.65
# What a process on the CPU keeps of memory that the sound part has freed, as that part's own costs say.
KEPT_BY_A_CPU = 1.42


def count_needs(
    clip: Magi2Job, sheet: Magi2Sheet, picture: WindowSizes | CoderSizes, sound: SoundSizes, held: int, piece: int,
    device: str,
) -> Needs:
    """Count one job. ``held`` and ``piece`` are the two sizes that the sound part is run with."""
    length = clip.length(sheet)
    latents = FULL * (sheet.picture_channels * length.slices * clip.cells[0] * clip.cells[1]
                      + sheet.sound_channels * length.sound_rows)
    samples = length.sound_rows * sheet.samples_per_sound_row
    raw = length.written_frames * clip.height * clip.width * COLOURS + samples * sound.sides * HALF
    weights = sum(facts.bytes for facts in tensor_table(sheet).values() if facts.part != BANK)
    return Needs(
        steps=(_line("weights that every row uses", weights), _line("one call of experts", _bank(sheet)),
               _line("matrices of one layer in FP32", _wide_matrices(sheet)),
               _line("more than both while the widest matrix is read", _more_for_reading(sheet)), *_rows(clip, sheet),
               _line("latents", 2 * latents)),
        film=(_line("latents and finished sound", 2 * latents + samples * sound.sides * (HALF + FULL)),
              _line("the larger of both decoders", max(
                  _picture(clip, sheet, picture), _sound(sound, length.sound_rows, held, piece, device)))),
        weights_held=weights, saved_step=latents, raw_film=raw)


def _bank(sheet: Magi2Sheet) -> int:
    banks = sum(facts.bytes for facts in tensor_table(sheet).values() if facts.part == BANK)
    layers = sheet.layers - len(sheet.dense_layers)
    return COPIES_OF_A_BANK * sheet.piece_heads * (banks // max(1, layers) // sheet.expert_heads)


def _more_for_reading(sheet: Magi2Sheet) -> int:
    """A matrix is read when no expert and no matrix in FP32 is at work. The source still has the memory of its bank."""
    widest = max(facts.bytes for facts in tensor_table(sheet).values() if facts.part != BANK and facts.stored == "BF16")
    reading = COPIES_OF_A_MATRIX * widest + _bank(sheet) // COPIES_OF_A_BANK
    return max(0, reading - _bank(sheet) - _wide_matrices(sheet))


def _wide_matrices(sheet: Magi2Sheet) -> int:
    """A sum is made in FP32 from a turned copy of its matrix, and a feed-forward keeps both of its copies to its end.

    The dense layers have the largest. Their matrices hold one block for each class, and turning one needs it twice.
    """
    both = 3 * sheet.dense_hidden * sheet.width * FULL  # gate and up in one matrix, and the way back
    return sheet.classes * both + 2 * sheet.dense_hidden * sheet.width * FULL


def _rows(clip: Magi2Job, sheet: Magi2Sheet) -> tuple[MemoryLine, ...]:
    """The buffers that the planner counts, with room for the sums that a plain pass makes of them, and the queries.

    The planner leaves the queries out, because a fast kernel takes them block by block. The plain attention holds
    them, their turned form and its answers whole.
    """
    costs, size = planner_sheet(clip, sheet)
    queries = _line("queries and their answers", 3 * size.tokens * sheet.query_width * FULL)
    return (queries, *(_line(row.name, ROOM_FOR_SUMS * (
        row.fixed_bytes + (row.bytes_per_row + row.bytes_per_token) * size.tokens)) for row in costs.levels[0].buffers))


def _picture(clip: Magi2Job, sheet: Magi2Sheet, sizes: WindowSizes | CoderSizes) -> int:
    """The decoder keeps every weight that it has read, so all of them count beside the work of the worst moment."""
    slices = clip.length(sheet).slices
    if isinstance(sizes, WindowSizes):
        cut = windows(slices, sizes.window, sizes.frames_a_slice)
        cost, wide = window_cost(sizes, cut, clip.height, clip.width, HALF), HALF
        frames = max(row.keep + row.skip for row in cut)
    else:
        cost, wide, frames = decoder_cost(sizes, slices, clip.height, clip.width, FULL, 1), FULL, sizes.frames_a_slice
    # The pixels of one piece: as numbers, as FP32, and as the bytes that leave the GPU.
    pixels = frames * clip.height * clip.width * COLOURS * (wide + FULL + 1)
    return cost.read * wide + ceil(cost.work * ROOM_FOR_CONVOLUTIONS) + pixels


def _sound(sizes: SoundSizes, rows: int, held: int, piece: int, device: str) -> int:
    cost = decode_cost(sizes, rows, held, piece)
    return ceil(cost.cpu_peak_bytes * KEPT_BY_A_CPU) if device == "cpu" else cost.peak_bytes


def _line(name: str, amount: int) -> MemoryLine:
    return MemoryLine(name, amount, Basis.ESTIMATED)
