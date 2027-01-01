"""What a whole job takes of memory and of the drive, counted from its sheets. It loads no torch.

The published decoders are counted here. The plain forward pass is counted in
planning.py, which makes the run plan from the same lines. Every number is an
estimate that leans to the high side: a start that is refused for lack of memory
costs a minute, and one that runs out of it costs hours.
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
from .planning import (
    FULL,
    HALF,
    PICTURE_STAGE,
    SOUND_STAGE,
    Known,
    bank_bytes,
    held_bytes,
    plain_lines,
    writer_bytes,
)
from .sheet import Magi2Sheet
from .sizes import Magi2Job

COLOURS = 3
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
    weights, rows = held_bytes(sheet), clip.rows(sheet)
    stages = count_stages(clip, sheet, picture, sound, held, piece, device)
    parts = sheet.expert_heads // sheet.piece_heads
    return Needs(
        steps=(_line("weights that every row uses", weights),
               *(row.line(rows, rows, parts) for row in plain_lines(sheet)), _line("latents", 2 * latents)),
        film=(_line("latents and finished sound", 2 * latents + samples * sound.sides * (HALF + FULL)),
              _line("the larger of both decoders", max(row.bytes or 0 for row in stages.values())),
              _line("the program that writes the film", writer_bytes(clip.width * clip.height))),
        weights_held=weights + bank_bytes(sheet), saved_step=latents, raw_film=raw)


def count_stages(
    clip: Magi2Job, sheet: Magi2Sheet, picture: WindowSizes | CoderSizes, sound: SoundSizes, held: int, piece: int,
    device: str,
) -> dict[str, Known]:
    """Count the two decoders by the name of their stage, as ``planning.planner_sheet`` takes them."""
    return {PICTURE_STAGE: Known(_picture(clip, sheet, picture)),
            SOUND_STAGE: Known(_sound(sound, clip.length(sheet).sound_rows, held, piece, device))}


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
