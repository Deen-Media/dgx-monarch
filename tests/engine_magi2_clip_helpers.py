"""Whole small MAGI-2 clips with random weights, and random features and latents where an encoder would stand."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from typing import Any

import torch

from dgx_monarch.engine.maths.plain import plain_maths
from dgx_monarch.engine.models.magi2 import ClipInputs, Magi2Clip, Magi2Job
from dgx_monarch.engine.models.magi2.choices import Around, Choices
from dgx_monarch.engine.models.magi2.clip import GivenReference
from dgx_monarch.engine.models.magi2.latents import statistics
from dgx_monarch.engine.models.magi2.positions import Reference
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
from engine_magi2_helpers import REFERENCES
from engine_rank_helpers import seeded

# 3 slices of 12 x 14 cells, 18 sound rows, 75 text rows and 44 reference rows: 641, five blocks and one row more.
FULL = Magi2Job(224, 192, Fraction(25), Fraction(2, 5), 75, 7, 16, locked_first=True, reference_rows=44)
# The same with nothing given, in few rows: 3 slices of 2 x 3 cells, 18 sound rows, 5 text rows.
BARE = Magi2Job(48, 32, Fraction(25), Fraction(2, 5), 5, 7, 3)


def small_inputs(job: Magi2Job, references: tuple[Reference, ...] = ()) -> ClipInputs:
    """Return random inputs that fit the job, the same in every process."""
    picture, sound = SMALL.picture_channels, SMALL.sound_channels
    given = tuple(
        GivenReference(
            each,
            seeded(20 + at, picture, each.slices, each.height, each.width) if each.height else None,
            seeded(40 + at, sound, each.sound) if each.sound else None)
        for at, each in enumerate(references))
    return ClipInputs(
        seeded(11, job.text_rows, SMALL.text_channels),
        statistics(seeded(12, picture), seeded(13, picture).abs() + 0.5),
        statistics(seeded(14, sound), seeded(15, sound).abs() + 0.5),
        first_picture=3 * seeded(16, picture, 1, *job.cells) if job.locked_first else None, references=given)


def small_clip(
    job: str = "full", choices: dict[str, Any] | None = None, around: dict[str, Any] | None = None, weights: int = 1,
    **change: Any,
) -> Magi2Clip:
    """Return FULL or BARE with changes; lengths and rates may come as text."""
    change |= {name: Fraction(change[name]) for name in ("seconds", "frames_per_second") if name in change}
    wanted = replace({"full": FULL, "bare": BARE}[job], **change)
    inputs = small_inputs(wanted, REFERENCES if wanted.reference_rows else ())
    return Magi2Clip(wanted, inputs, RandomWeights(SMALL, weights), plain_maths, SMALL, Choices(**choices or {}),
                     Around(**around or {}))


def whole_work(model: Magi2Clip) -> Any:
    """Return the services of one process for this clip."""
    from dgx_monarch.engine.link import NoLink
    from dgx_monarch.engine.loop import Work

    return Work(NoLink(), (model.rows,), (model.heads,), model.piece_heads, lambda: False)


def one_step(model: Magi2Clip, latent: dict[str, torch.Tensor], step: int) -> dict[str, torch.Tensor]:
    """Run one step in one process."""
    with torch.inference_mode():
        return model.advance(latent, model.predict(whole_work(model), latent, step), step)
