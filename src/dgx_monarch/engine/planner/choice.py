"""From a job's open choices to settled ones, or to a refusal that says what the model offers."""
from __future__ import annotations

from dataclasses import dataclass

from ...refusal import RefusalClass
from ..api.description import TEXT_INPUT, ModelDescription, ShapeOption
from ..api.jobs import Job
from ..api.plan import Refusal


@dataclass(frozen=True, slots=True)
class ClipSettings:
    """Every choice of one job, none left open."""

    level: str
    size: str
    shape: ShapeOption
    frames: int
    frames_per_second: float
    steps: int


def settle(model: ModelDescription, job: Job) -> ClipSettings | Refusal:
    """Fill a job's open choices with the usual ones, and refuse what the model does not offer.

    A job for another model and inputs that this one does not take are refused
    first. A job knows its files by digest alone, so whoever holds the files
    must check their type and their size.
    """
    if fault := _wrong_model(model, job) or _wrong_inputs(model, job):
        return fault
    if job.level not in {row.name for row in model.levels}:
        return unknown("level", job.level, [row.name for row in model.levels])
    size = next((row for row in model.sizes if row.name == job.size), None)
    if size is None:
        return unknown("size", job.size, [row.name for row in model.sizes])
    shape = next((row for row in size.shapes if job.shape in (None, row.name)), None)
    if shape is None:
        return unknown("shape", str(job.shape), [row.name for row in size.shapes])
    rate = next((row for row in size.rates if job.frames_per_second in (None, row.frames_per_second)), None)
    if rate is None:
        return unknown("rate", f"{job.frames_per_second:g}", [f"{row.frames_per_second:g}" for row in size.rates])
    frames = rate.frames if job.frames is None else job.frames
    if not rate.allows(frames):
        return _outside("length", f"{frames} frames at {rate.frames_per_second:g} per second",
                        f"{rate.least_frames} to {rate.most_frames} frames in steps of {rate.frame_step}")
    steps = size.steps if job.steps is None else job.steps
    if not size.least_steps <= steps <= size.most_steps:
        return _outside("steps", f"{steps} steps", f"{size.least_steps} to {size.most_steps} steps")
    return ClipSettings(job.level, size.name, shape, frames, rate.frames_per_second, steps)


def _wrong_model(model: ModelDescription, job: Job) -> Refusal | None:
    if job.model == model.model:
        return None
    return Refusal(RefusalClass.PHYSICS, "other_model",
                   f"This job is for the model {job.model}, and this model is {model.model}.")


def _wrong_inputs(model: ModelDescription, job: Job) -> Refusal | None:
    """Every input given is one the model takes, every required one is there, and the text is not too long."""
    text = next((row for row in model.inputs if row.name == TEXT_INPUT), None)
    takes = [row.name for row in model.inputs if row is not text]
    files = [row.name for row in job.files]
    for name in files:
        if name not in takes:
            return unknown("input file", name, takes)
    if text is None and job.text:
        return unknown("input", TEXT_INPUT, takes)
    for row in model.inputs:
        if row.required and not (job.text.strip() if row is text else row.name in files):
            return Refusal(RefusalClass.PHYSICS, "missing_input", f"This model needs the input {row.name}.")
    size = len(job.text.encode())
    if text is not None and size > text.most_bytes:
        return Refusal(RefusalClass.PHYSICS, "input_too_large",
                       f"The text has {size} bytes in UTF-8. This model takes at most {text.most_bytes}.")
    return None


def unknown(what: str, name: str, known: list[str]) -> Refusal:
    """The refusal of a name that the model does not have."""
    return Refusal(RefusalClass.PHYSICS, f"unknown_{what.replace(' ', '_')}",
                   f"This model has no {what} named {name}. It has: {', '.join(known) or 'none'}.")


def _outside(what: str, asked: str, offered: str) -> Refusal:
    return Refusal(RefusalClass.PHYSICS, f"{what}_not_offered", f"This size does not offer {asked}. It offers {offered}.")
