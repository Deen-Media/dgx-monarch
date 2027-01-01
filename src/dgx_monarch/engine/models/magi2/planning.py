"""What MAGI-2 offers and what it costs, from its sheets alone. It loads no torch.

A job runs with the plain forward pass, on one machine and with finished text
features (``opening.py``). Memory is counted for the plain forward pass, so it is an
estimate and not a promise for the fast one that will replace it.
"""
from __future__ import annotations

from fractions import Fraction
from typing import NamedTuple

from ....refusal import RefusalClass
from ...api import (
    TEXT_INPUT,
    Basis,
    ExchangeKind,
    InputSpec,
    Job,
    KernelChoice,
    LevelOption,
    ModelDescription,
    RateOption,
    Refusal,
    ShapeOption,
    SizeOption,
)
from ...planner import (
    BufferLine,
    CountLine,
    ExchangeLine,
    JobSize,
    Level,
    ModelSheet,
    Place,
    Size,
    StageCost,
    When,
    settle,
)
from .prompt import most_text_rows
from .sheet import Magi2Sheet, SamplerSheet
from .sizes import LONGEST_SECONDS, RATES, SIZES, USUAL_SECONDS, Magi2Job, clip_length
from .tensors import BANK, tensor_table

MODEL = "magi2"
FIRST_PICTURE = "first picture"
ROUTED_ROWS = "routed rows"
HALF, FULL = 2, 4  # bytes of a BF16 and of an FP32 number
# One window of the fast picture decoder on a GPU, its weights included: 2.7 GiB in BF16, in which a job decodes, at
# 896 x 512 pixels (measured on 2027-01-01; in FP32 it is 3.5 GiB). It grows with the pixels of a frame.
WINDOW_BYTES, WINDOW_PIXELS = 27 * 2**30 // 10, 896 * 512
MOST_SEED = 2**64 - 1
# Ours, to keep a client from sending a book. The real limit counts tokens, and prompt.py holds it.
MOST_TEXT_BYTES, MOST_PICTURE_BYTES = 262_144, 64 * 1024**2


class StoredAs(NamedTuple):
    """One public set of weight files: how it stores the expert banks and the other BF16 matrices."""

    number_format: str
    banks: str
    matrices: str


# The original, and the conversions C, B and A of chapter 23.
LEVELS = {
    "bf16": StoredAs("stored and computed in BF16", "BF16", "BF16"),
    "int8": StoredAs("stored as INT8 with rotation, computed in BF16", "INT8", "INT8"),
    "nvfp4-experts": StoredAs("experts stored as NVFP4, the rest as BF16, computed in BF16", "NVFP4", "BF16"),
    "nvfp4": StoredAs("stored as NVFP4, computed in BF16", "NVFP4", "NVFP4"),
}


def description() -> ModelDescription:
    """Return MAGI-2 as a client sees it: the listed sizes. ``sizes.judge`` speaks for every other one.

    References are not among the inputs, because how a prompt names them is unknown (S-TEXT-9).
    """
    steps, sheet = SamplerSheet().steps, Magi2Sheet()
    rates = []
    for row in RATES:
        usual, longest = (clip_length(sheet, seconds, row.frames_per_second).written_frames
                          for seconds in (USUAL_SECONDS, LONGEST_SECONDS))
        rates.append(RateOption(
            float(row.frames_per_second), usual, 1 + row.repeated_frames, longest, sheet.frames_per_slice))
    names = dict.fromkeys(row.name for row in SIZES)
    return ModelDescription(
        model=MODEL, title="MAGI-2, video with sound", licence="MAGI Model Community License v1.0",
        licence_link="https://huggingface.co/sand-ai/MAGI-2", withdrawn=False,
        inputs=(InputSpec(TEXT_INPUT, "text/plain", True, MOST_TEXT_BYTES),
                InputSpec(FIRST_PICTURE, "image/png", False, MOST_PICTURE_BYTES)),
        sizes=tuple(
            SizeOption(name, tuple(ShapeOption(row.shape, row.width, row.height) for row in SIZES if row.name == name),
                       tuple(rates), steps, steps, steps)
            for name in names),
        levels=tuple(LevelOption(name, stored.number_format, False) for name, stored in LEVELS.items()))


def clip_of(job: Job, text_rows: int | None = None) -> Magi2Job | Refusal:
    """Turn an engine job into the model's own terms, or give the refusal of ``settle``.

    Without ``text_rows``, the count of ``prompt.lay_out_prompt``, the clip gets
    the most rows that its prompt can have. That is enough for a plan. A run
    needs the real count, and a plan made with it.
    """
    chosen = settle(description(), job)
    if isinstance(chosen, Refusal):
        return chosen
    if job.seed > MOST_SEED:
        return Refusal(RefusalClass.PHYSICS, "seed_too_large", f"The seed must be at most {MOST_SEED}.")
    rate = Fraction(chosen.frames_per_second)
    return Magi2Job(
        chosen.shape.width, chosen.shape.height, rate, chosen.frames / rate,
        most_text_rows(job.text) if text_rows is None else text_rows, job.seed, chosen.steps,
        locked_first=any(row.name == FIRST_PICTURE for row in job.files))


def planner_sheet(clip: Magi2Job, sheet: Magi2Sheet) -> tuple[ModelSheet, JobSize]:
    """Return the sheet and the job size that ``make_plan`` takes. One part is one piece of expert heads."""
    everywhere = tuple(range(sheet.layers))
    experts = tuple(layer for layer in everywhere if not sheet.is_dense(layer))
    sizes = _sizes(clip, sheet)
    size = JobSize(sizes[0].name, sizes[0].tokens, clip.steps)
    return ModelSheet(
        model=MODEL, layers=sheet.layers, bank_layers=experts, parts=sheet.expert_heads // sheet.piece_heads,
        exchanges=(
            ExchangeLine("keys and values", ExchangeKind.GATHER_ROWS, everywhere, 2 * sheet.key_width * HALF),
            ExchangeLine("expert inputs", ExchangeKind.SWAP_PARTS, experts, sheet.split_width * HALF),
            ExchangeLine("expert results", ExchangeKind.SWAP_BACK, experts, sheet.split_width * HALF),
            ExchangeLine("prediction", ExchangeKind.GATHER_ROWS, None, _channels(sheet) * FULL),
        ),
        counts=(CountLine(ROUTED_ROWS, sheet.expert_heads * sheet.chosen * len(experts)),),
        levels=tuple(_level(name, stored, sheet, len(experts)) for name, stored in LEVELS.items()),
        sizes=sizes, times=()), size


def stored_bytes(shape: tuple[int, ...], stored: str) -> int:
    """Return the bytes of one matrix [out, in], or of a bank of them, as its file holds it: S-NV-1 and S-I8-1."""
    *several, out, into = shape
    count = several[0] if several else 1
    return count * {
        "BF16": out * into * HALF,
        "NVFP4": out * into // 2 + out * into // 16 + FULL,  # codes, block scales and one number
        "INT8": out * into + out * FULL,  # codes, and one scale for each row
    }[stored]


def _level(name: str, stored: StoredAs, sheet: Magi2Sheet, layers: int) -> Level:
    """The weights from the table of tensors, and the buffers that grow with the clip."""
    held = bank = 0
    for facts in tensor_table(sheet).values():
        if facts.part == BANK:
            bank += stored_bytes(facts.shape, stored.banks)
        else:
            held += facts.bytes if facts.stored == "FP32" else stored_bytes(facts.shape, stored.matrices)
    return Level(
        name, held, bank // layers // (sheet.expert_heads // sheet.piece_heads), 2,
        (BufferLine("state of the rows", bytes_per_row=2 * sheet.state_width * FULL),
         BufferLine("keys and values", bytes_per_token=2 * sheet.key_width * FULL),
         BufferLine("expert inputs and results", bytes_per_token=2 * sheet.split_width * HALF),
         BufferLine("latents and positions", bytes_per_token=2 * _channels(sheet) * FULL)),
        (KernelChoice("attention", "plain"), KernelChoice("experts", "plain", sheet.piece_heads)), Basis.ESTIMATED)


def _sizes(clip: Magi2Job, sheet: Magi2Sheet) -> tuple[Size, ...]:
    """The clip's own size first, then the other listed ones in the same shape and length, to offer in its place."""
    own = next((row for row in SIZES if (row.width, row.height) == (clip.width, clip.height)), None)
    shape = own.shape if own else SIZES[0].shape
    found = [Size(own.name if own else f"{clip.width}x{clip.height}", clip.rows(sheet), clip.steps, (),
                  _stages(clip, clip.width * clip.height))]
    length, others = clip.length(sheet), clip.text_rows + clip.reference_rows
    for row in SIZES:
        if row.shape == shape and row is not own:
            height, width = Magi2Job(row.width, row.height, clip.frames_per_second, clip.seconds, 1, 0, 1).cells
            tokens = length.slices * height * width + length.sound_rows + others
            found.append(Size(row.name, tokens, clip.steps, (), _stages(clip, row.width * row.height)))
    return tuple(found)


def _stages(clip: Magi2Job, pixels: int) -> tuple[StageCost, ...]:
    """Work around the steps, for frames of so many pixels. Only the memory of a picture window is known so far.

    The machines share out the windows, and each holds a whole one at a time. So that memory is not divided.
    """
    before = ["reading the text"]
    if clip.locked_first:
        before.append("reading the first picture")
    if clip.reference_rows:
        before.append("reading the references")
    return (*(StageCost(name, When.BEFORE, Place.FIRST, None, None) for name in before),
            StageCost("making the pictures", When.AFTER, Place.EACH, -(-WINDOW_BYTES * pixels // WINDOW_PIXELS), None),
            StageCost("making the sound", When.AFTER, Place.LAST, None, None))


def _channels(sheet: Magi2Sheet) -> int:
    """Channels of a row's latent, and of its prediction."""
    return max(sheet.picture_channels, sheet.sound_channels)
