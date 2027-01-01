"""What Tiny offers and what it costs, from its sheet alone. It loads no torch.

This is the pattern for a model folder: a description for the clients, a job
turned into the model's own terms, and a sheet for the planner.
"""
from __future__ import annotations

from dataclasses import replace
from math import prod

from ...api import (
    OPERATIONS,
    PLAIN,
    TEXT_INPUT,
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
from ...planner import BufferLine, CountLine, ExchangeLine, JobSize, Level, ModelSheet, Size, settle
from .sheet import EXPERTS, TinyConfig, TinyJob

LEVEL = "random"
SIZE = "small"
ROUTED_ROWS = "routed rows"
SOUND_ROWS_PER_SECOND = 800
HALF, FULL = 2, 4  # bytes of a BF16 and of an FP32 number


def description() -> ModelDescription:
    """Return Tiny as a client sees it."""
    usual = TinyConfig()
    return ModelDescription(
        model="tiny", title="Tiny, a test model that shows nothing", licence="Apache-2.0",
        licence_link="https://www.apache.org/licenses/LICENSE-2.0", withdrawn=False,
        inputs=(InputSpec(TEXT_INPUT, "text/plain", True, 1_000),),
        sizes=(SizeOption(SIZE, (ShapeOption("wide", 14, 12), ShapeOption("tall", 12, 14)),
                          (RateOption(25.0, 3, 1, 9), RateOption(12.5, 3, 1, 9)), usual.steps, 1, 64),),
        levels=(LevelOption(LEVEL, "BF16", True),))


def clip_of(job: Job) -> tuple[TinyJob, TinyConfig] | Refusal:
    """Turn an engine job into what ``TinyClip`` takes, or give the refusal of ``settle``."""
    chosen = settle(description(), job)
    if isinstance(chosen, Refusal):
        return chosen
    sound = round(chosen.frames / chosen.frames_per_second * SOUND_ROWS_PER_SECOND)
    clip = TinyJob((chosen.frames, chosen.shape.height, chosen.shape.width), sound, job.text, job.seed)
    return clip, replace(TinyConfig(), steps=chosen.steps)


def planner_sheet(clip: TinyJob, sheet: TinyConfig) -> tuple[ModelSheet, JobSize]:
    """Return the sheet and the job size that ``make_plan`` takes. One part is one piece of expert heads."""
    experts = tuple(index for index, kind in enumerate(sheet.layers) if kind == EXPERTS)
    size = JobSize(SIZE, clip.rows, sheet.steps)
    return ModelSheet(
        model="tiny", layers=len(sheet.layers), bank_layers=experts, parts=sheet.expert_heads // sheet.piece_heads,
        exchanges=(
            ExchangeLine("keys and values", ExchangeKind.GATHER_ROWS, tuple(range(len(sheet.layers))),
                         2 * sheet.key_heads * sheet.head_width * HALF),
            ExchangeLine("expert inputs", ExchangeKind.SWAP_PARTS, experts, sheet.width * HALF),
            ExchangeLine("expert results", ExchangeKind.SWAP_BACK, experts, sheet.width * HALF),
            ExchangeLine("prediction", ExchangeKind.GATHER_ROWS, None,
                         max(sheet.picture_channels, sheet.sound_channels) * FULL),
        ),
        counts=(CountLine(ROUTED_ROWS, sheet.expert_heads * sheet.chosen * len(experts)),) if experts else (),
        levels=(_level(sheet),), sizes=(Size(SIZE, size.tokens, size.steps, (), ()),), times=()), size


def _level(sheet: TinyConfig) -> Level:
    """The weights from the table of tensors, and the two buffers that grow with the clip."""
    held = bank = 0
    for facts in sheet.tensors().values():
        amount = prod(facts.shape) * (HALF if facts.start == "normal" else FULL)
        if facts.per_head:
            bank += amount
        else:
            held += amount
    banks = max(1, sheet.layers.count(EXPERTS))
    return Level(
        LEVEL, held, max(1, bank // banks * sheet.piece_heads), 2,
        (BufferLine("streams", bytes_per_row=2 * sheet.streams * sheet.width * FULL),
         BufferLine("keys and values", bytes_per_token=2 * sheet.key_heads * sheet.head_width * FULL),
         BufferLine("expert inputs and results", bytes_per_token=2 * sheet.width * FULL)),
        tuple(KernelChoice(name, PLAIN, 1 if name == "experts" else None) for name in OPERATIONS))
