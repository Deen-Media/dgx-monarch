"""What MAGI-2 offers and what it costs, from its sheets alone. It loads no torch.

The memory of a pass is counted here and nowhere else, line by line and from sizes:
once for the kernels, and once for the plain operations, which hold more.
``needs.py`` asks this module for the second. Two amounts are measured and not
counted, a picture window and the program that writes the film. What a caller
knows better, such as the memory of its own decoders or measured times, it hands in.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from math import ceil
from typing import NamedTuple

from ....refusal import RefusalClass
from ...api import (
    OPERATIONS,
    PLAIN,
    TEXT_INPUT,
    Basis,
    ExchangeKind,
    InputSpec,
    Job,
    KernelChoice,
    LevelOption,
    MachinePlan,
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
    TimeCard,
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
LAST_BANK = "expert bank that the source of the weights keeps"
TEXT_STAGE, PICTURE_STAGE, SOUND_STAGE = "reading the text", "making the pictures", "making the sound"
# One window of the fast picture decoder on a GPU, its weights included: 2.7 GiB in BF16, in which a job decodes, at
# 896 x 512 pixels (measured on 2027-01-01; in FP32 it is 3.5 GiB). It grows with the pixels of a frame.
WINDOW_BYTES, WINDOW_PIXELS = 27 * 2**30 // 10, 896 * 512
# The program that writes the film runs beside the decoder. Measured with 120 drawn frames on a Spark (2027-01-01): 0.21
# GiB at 896 x 512 pixels, 0.42 at 1280 x 720 and 0.41 at 1472 x 640, which is at most 503 bytes for each pixel.
WRITER_BYTES_PER_PIXEL = 512

# Calls of a product start at multiples of so many rows, on one machine and on several. So a cut lies there too.
ROWS_PER_CALL = 1024
# One slot of the drive holds so many expert heads at most.
HEADS_PER_READ = 8
# A direct read takes whole blocks, and so up to two more for each plane: gate and up, down, and the scales of both.
BLOCK, PLANES = 4096, 4
# The kernels unpack experts in small groups, in two buffers. Each holds the down matrices of four experts, or gate and up
# of two, which is as much. And a kernel may touch so many rows behind the last one of a piece.
UNPACKED_EXPERTS, SPARE_ROWS = 2 * 4, 256
NUMBER = 8  # bytes of the number of a row, and of a router key

# The plain pass. An expert head while it is read: once in FP32 as the format gives it, that is two times BF16, and once in
# BF16. Measured with the published files on a CPU, a read takes 2.0 GiB beside its bank of 1.5 GiB.
COPIES_OF_A_BANK = 3
# The reader unpacks a matrix whole. Measured in the same way, the widest one, 1.1 GiB in BF16, took up to 9.5 GiB.
COPIES_OF_A_MATRIX = 9
# What torch keeps of freed memory for later. Real steps of 448 x 256 pixels on a GPU (2027-01-01) took 2.72 GiB more than
# all lines together, and 4.00 GiB more since the pass runs on ``Maths``. What is alive at one time is less than the lines
# say and did not grow with that: tensors of many sizes come and go.
KEPT_BY_TORCH = 9 * 2**29
# The plain pass makes each sum in FP32 from rows in BF16, and holds a few results of a layer at the same time.
ROOM_FOR_SUMS = 2
ALL_PLAIN = tuple(KernelChoice(name, PLAIN) for name in OPERATIONS)
MOST_SEED = 2**64 - 1
# Ours, to keep a client from sending a book. The real limit counts tokens, and prompt.py holds it.
MOST_TEXT_BYTES, MOST_PICTURE_BYTES = 262_144, 64 * 1024**2


class StoredAs(NamedTuple):
    """One public set of weight files: how it stores the expert banks and the other BF16 matrices.

    ``slots``: one is in use and one is being read. Where memory allows, a third is ready in between.
    """

    number_format: str
    banks: str
    matrices: str
    slots: int


class Known(NamedTuple):
    """What a caller knows of a stage around the steps. None is unknown. A stage that does not run takes 0 of both."""

    bytes: int | None = None
    seconds: float | None = None


# The original, and the conversions C, B and A of chapter 23.
LEVELS = {
    "bf16": StoredAs("stored and computed in BF16", "BF16", "BF16", 2),
    "int8": StoredAs("stored as INT8 with rotation, computed in BF16", "INT8", "INT8", 2),
    "nvfp4-experts": StoredAs("experts stored as NVFP4, the rest as BF16, computed in BF16", "NVFP4", "BF16", 3),
    "nvfp4": StoredAs("stored as NVFP4, computed in BF16", "NVFP4", "NVFP4", 3),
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


def planner_sheet(
    clip: Magi2Job, sheet: Magi2Sheet, kernels: Sequence[KernelChoice] = ALL_PLAIN, times: Sequence[TimeCard] = (),
    stages: Mapping[str, Known] | None = None,
) -> tuple[ModelSheet, JobSize]:
    """Return the sheet and the job size that ``make_plan`` takes. One part is one piece of expert heads.

    ``kernels`` names one for each operation. While one of them is plain, the
    memory of the plain pass is counted, which is the larger. ``times`` are
    measured times of a step, and ``stages`` says by name what is known of the
    work around the steps. Nothing takes the place of a time that is not given.
    """
    everywhere = tuple(range(sheet.layers))
    experts = tuple(layer for layer in everywhere if not sheet.is_dense(layer))
    plain = any(row.kernel == PLAIN for row in kernels)
    sizes = _sizes(clip, sheet, plain, stages or {})
    size = JobSize(sizes[0].name, sizes[0].tokens, clip.steps)
    buffers = plain_lines(sheet) if plain else kernel_lines(sheet)
    return ModelSheet(
        model=MODEL, layers=sheet.layers, bank_layers=experts, parts=sheet.expert_heads // sheet.piece_heads,
        exchanges=(
            ExchangeLine("keys and values", ExchangeKind.GATHER_ROWS, everywhere, 2 * sheet.key_width * HALF),
            ExchangeLine("expert inputs", ExchangeKind.SWAP_PARTS, experts, sheet.split_width * HALF),
            ExchangeLine("expert results", ExchangeKind.SWAP_BACK, experts, sheet.split_width * HALF),
            ExchangeLine("prediction", ExchangeKind.GATHER_ROWS, None, _channels(sheet) * FULL),
        ),
        counts=(CountLine(ROUTED_ROWS, sheet.expert_heads * sheet.chosen * len(experts)),),
        levels=tuple(Level(
            name, held_bytes(sheet), stored_sizes(sheet, stored)[1] // len(experts) // (
                sheet.expert_heads // sheet.piece_heads),
            stored.slots, buffers, tuple(kernels), Basis.ESTIMATED, max(1, HEADS_PER_READ // sheet.piece_heads),
            2 * PLANES * BLOCK) for name, stored in LEVELS.items()),
        sizes=sizes, times=tuple(times), rows_per_call=ROWS_PER_CALL), size


def heads_of_fills(plan: MachinePlan, sheet: Magi2Sheet) -> tuple[range, ...]:
    """The expert heads of each fill of a layer, the lowest first.

    A plan counts in parts, and a part is a piece of ``piece_heads`` heads. Here
    parts become heads, and everything that reads weights counts in heads.
    """
    piece, end = sheet.piece_heads, plan.first_part + plan.parts
    each = plan.parts_per_read or plan.parts
    return tuple(range(first * piece, min(first + each, end) * piece) for first in range(plan.first_part, end, each))


def kernel_lines(sheet: Magi2Sheet) -> tuple[BufferLine, ...]:
    """What a pass with every kernel holds beside the weights. Rows are in BF16, and sums of experts in FP32.

    All lines are added up, also those that are never there at the same moment. The
    router scores one piece of heads at a time and gives the room back.
    """
    piece, routed = sheet.piece_heads, sheet.chosen * sheet.piece_heads
    a_row = (sheet.expert_width + sheet.expert_hidden) * HALF + NUMBER
    return (
        BufferLine("streams", bytes_per_row=sheet.state_width * HALF),
        BufferLine("queries, keys, values and answers", bytes_per_row=2 * sheet.query_width * HALF,
                   bytes_per_token=2 * sheet.key_width * HALF),
        BufferLine("expert rows and their sums", bytes_per_token_and_part=piece * sheet.expert_width * (HALF + FULL)),
        BufferLine("one piece of expert heads", bytes_per_token=routed * a_row, fixed_bytes=SPARE_ROWS * a_row
                   + UNPACKED_EXPERTS * sheet.expert_width * sheet.expert_hidden * HALF),
        BufferLine("middle of the dense parts", fixed_bytes=ROWS_PER_CALL * sheet.dense_hidden * HALF,
                   bytes_per_row=2 * sheet.dense_hidden * HALF),
        # The normed row and the answer of a sublayer, the numbers of the streams with their table, and the angles. For
        # the router a score and a key for each expert, the choice and its shares, and the sums rounded to BF16.
        BufferLine("room for the kernels",
                   bytes_per_row=2 * sheet.width * HALF + 2 * sheet.coefficients * FULL + 2 * sheet.turned_pairs * FULL,
                   bytes_per_token=piece * sheet.experts * (FULL + NUMBER) + 2 * _channels(sheet) * FULL,
                   bytes_per_token_and_part=2 * routed * FULL + piece * sheet.expert_width * HALF),
        # My keys and values as they leave, and the expert rows and results of all heads as they leave and arrive.
        BufferLine("rows on their way between machines", only_shared=True,
                   bytes_per_row=(2 * sheet.key_width + 2 * sheet.split_width) * HALF))


def plain_lines(sheet: Magi2Sheet) -> tuple[BufferLine, ...]:
    """What a pass with plain operations holds beside the weights, reading a matrix for the first time included.

    The plain attention holds the queries, their turned form and its answers whole, in FP32.
    """
    bank = bank_bytes(sheet)
    wide = (COPIES_OF_A_BANK - 1) * bank
    # A sum is made in FP32 from a turned copy of its matrix, and a feed-forward keeps both of its copies to its end. The
    # dense layers have the largest. Their matrices hold one block for each class, and turning one needs it twice.
    both = 3 * sheet.dense_hidden * sheet.width * FULL  # gate and up in one matrix, and the way back
    matrices = sheet.classes * both + 2 * sheet.dense_hidden * sheet.width * FULL
    # A matrix is read when no expert and no matrix in FP32 is at work. The source still has the memory of its bank.
    reading = opening_bytes(sheet)
    return (
        BufferLine(LAST_BANK, fixed_bytes=bank),
        BufferLine("one call of experts", fixed_bytes=wide),
        BufferLine("matrices of one layer in FP32", fixed_bytes=matrices),
        BufferLine("more than both while the widest matrix is read", fixed_bytes=max(0, reading - wide - matrices)),
        BufferLine("what torch keeps for later", fixed_bytes=KEPT_BY_TORCH),
        BufferLine("queries and their answers", bytes_per_row=3 * sheet.query_width * FULL),
        BufferLine("state of the rows", bytes_per_row=ROOM_FOR_SUMS * 2 * sheet.state_width * FULL),
        BufferLine("keys and values", bytes_per_token=ROOM_FOR_SUMS * 2 * sheet.key_width * FULL),
        BufferLine("expert inputs and results",
                   bytes_per_token_and_part=ROOM_FOR_SUMS * 2 * sheet.piece_heads * sheet.expert_width * HALF),
        BufferLine("latents and positions", bytes_per_token=ROOM_FOR_SUMS * 2 * _channels(sheet) * FULL))


def bank_bytes(sheet: Magi2Sheet) -> int:
    """The weights of one expert head of one layer in BF16. Plain maths have one head out at a time."""
    banks = sum(facts.bytes for facts in tensor_table(sheet).values() if facts.part == BANK)
    return banks // max(1, sheet.layers - len(sheet.dense_layers)) // sheet.expert_heads


def held_bytes(sheet: Magi2Sheet) -> int:
    """The weights that every row uses, as they lie in memory: in BF16 whatever the files hold, and a few in FP32."""
    return sum(facts.bytes for facts in tensor_table(sheet).values() if facts.part != BANK)


def opening_bytes(sheet: Magi2Sheet) -> int:
    """What the reader takes for a moment to unpack the widest matrix."""
    return COPIES_OF_A_MATRIX * max(
        facts.bytes for facts in tensor_table(sheet).values() if facts.part != BANK and facts.stored == "BF16")


def writer_bytes(pixels: int) -> int:
    """What the program that writes the film takes, for frames of so many pixels."""
    return WRITER_BYTES_PER_PIXEL * pixels


def stored_bytes(shape: tuple[int, ...], stored: str) -> int:
    """Return the bytes of one matrix [out, in], or of a bank of them, as its file holds it: S-NV-1 and S-I8-1."""
    *several, out, into = shape
    count = several[0] if several else 1
    return count * {
        "BF16": out * into * HALF,
        "NVFP4": out * into // 2 + out * into // 16 + FULL,  # codes, block scales and one number
        "INT8": out * into + out * FULL,  # codes, and one scale for each row
    }[stored]


def stored_sizes(sheet: Magi2Sheet, stored: StoredAs) -> tuple[int, int]:
    """What the files of a level hold: the weights that every row uses, and the expert banks of all layers."""
    held = bank = 0
    for facts in tensor_table(sheet).values():
        if facts.part == BANK:
            bank += stored_bytes(facts.shape, stored.banks)
        else:
            held += facts.bytes if facts.stored == "FP32" else stored_bytes(facts.shape, stored.matrices)
    return held, bank


def _sizes(clip: Magi2Job, sheet: Magi2Sheet, plain: bool, known: Mapping[str, Known]) -> tuple[Size, ...]:
    """The clip's own size first, then the other listed ones in the same shape and length, to offer in its place.

    Behind them come the same sizes for shorter clips, in whole seconds.
    """
    own = next((row for row in SIZES if (row.width, row.height) == (clip.width, clip.height)), None)
    shape = own.shape if own else SIZES[0].shape
    named = [(own.name if own else f"{clip.width}x{clip.height}", clip)]
    named += [(row.name, replace(clip, width=row.width, height=row.height))
              for row in SIZES if row.shape == shape and row is not own]
    # The plain pass reads its matrices during the first step, so there it is one of the lines of a step.
    opening = () if plain else (
        _told(StageCost("opening the weights", When.BEFORE, Place.EACH, opening_bytes(sheet), None), known),)

    def size(name: str, made: Magi2Job) -> Size:
        told = dict(known)
        if made.cells != clip.cells and PICTURE_STAGE in told:
            # A decoder grows with the pixels, and its weights do not shrink with them. Its seconds there are unknown.
            more = max(Fraction(1), Fraction(made.width * made.height, clip.width * clip.height))
            counted = told.pop(PICTURE_STAGE).bytes
            told[PICTURE_STAGE] = Known(None if counted is None else ceil(counted * more))
        return Size(name, made.rows(sheet), made.steps, (), (*_before(made, known), *opening, *_after(made, told)))

    found = [size(name, made) for name, made in named]
    for name, made in named:
        for seconds in range(ceil(clip.seconds) - 1, 0, -1):
            short = replace(made, seconds=Fraction(seconds))
            frames = short.length(sheet).written_frames
            found.append(replace(size(f"{name}, {frames} frames", short), shorter_of=name, frames=frames))
    return tuple(found)


def _before(clip: Magi2Job, known: Mapping[str, Known]) -> tuple[StageCost, ...]:
    names = [TEXT_STAGE]
    if clip.locked_first:
        names.append("reading the first picture")
    if clip.reference_rows:
        names.append("reading the references")
    return tuple(_told(StageCost(name, When.BEFORE, Place.FIRST, None, None), known) for name in names)


def _after(clip: Magi2Job, known: Mapping[str, Known]) -> tuple[StageCost, ...]:
    """Pictures and sound. Without the caller's own count the decoder is the fast one in BF16.

    The machines share out the windows, and each holds a whole one at a time. So that memory is not divided. The
    program that writes the film runs on the first machine only, beside the decoder, and is counted on each.
    """
    pixels = clip.width * clip.height
    decoder = _told(StageCost(PICTURE_STAGE, When.AFTER, Place.EACH, -(-WINDOW_BYTES * pixels // WINDOW_PIXELS), None), known)
    return (replace(decoder, bytes=(decoder.bytes or 0) + writer_bytes(pixels)),
            _told(StageCost(SOUND_STAGE, When.AFTER, Place.LAST, None, None), known))


def _told(stage: StageCost, known: Mapping[str, Known]) -> StageCost:
    """A stage with what the caller knows of it."""
    told = known.get(stage.name, Known())
    return replace(stage, bytes=stage.bytes if told.bytes is None else told.bytes, seconds=told.seconds)


def _channels(sheet: Magi2Sheet) -> int:
    """Channels of a row's latent, and of its prediction."""
    return max(sheet.picture_channels, sheet.sound_channels)
