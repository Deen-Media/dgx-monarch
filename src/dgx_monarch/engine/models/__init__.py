"""Models: one folder each. Names, sizes and step counts of a model stay in its folder.

This package hands a model out by its name and loads its folder only then, so
the rest of the engine runs a whole job without naming a model. It loads no torch.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ...refusal import RefusalClass
from ..api import Job, Refusal
from .contract import Film, Needs, OpenJob, OpenWeights

if TYPE_CHECKING:
    from .whole_clip import WholeClip as WholeClip

__all__ = ["MODELS", "Film", "Needs", "OpenJob", "OpenWeights", "open_job"]

Opening = Callable[[Job, Mapping[str, Path], Mapping[str, Path]], "OpenJob | Refusal"]


def _magi2() -> Opening:
    from .magi2 import opening

    return opening.open_job


def _tiny() -> Opening:
    from .tiny import opening

    return opening.open_job


MODELS: Mapping[str, Callable[[], Opening]] = {"magi2": _magi2, "tiny": _tiny}


def open_job(job: Job, weights: Mapping[str, Path], files: Mapping[str, Path]) -> OpenJob | Refusal:
    """Settle a job with the model that it names, and look at its files. ``weights`` and ``files`` say where they are."""
    if job.model not in MODELS:
        return Refusal(RefusalClass.PHYSICS, "unknown_model",
                       f"This engine has no model named {job.model}. It has: {', '.join(sorted(MODELS))}.")
    return MODELS[job.model]()(job, weights, files)
