"""What ``describe()`` gives: the models, their inputs, sizes and limits.

A client draws its form from these records and needs no model knowledge.
"""
from __future__ import annotations

from dataclasses import dataclass

from .checks import need_above_zero, need_at_least, need_text, need_unique

TEXT_INPUT = "text"


@dataclass(frozen=True, slots=True)
class InputSpec:
    """One input of a model, such as a text or a start picture.

    The input named ``TEXT_INPUT`` is the job's own text, counted in UTF-8. Every
    other input is a file of the job with the same name.
    """

    name: str
    media_type: str
    required: bool
    most_bytes: int

    def __post_init__(self) -> None:
        need_text(name=self.name, media_type=self.media_type)
        need_at_least(1, most_bytes=self.most_bytes)


@dataclass(frozen=True, slots=True)
class ShapeOption:
    """One picture shape of a size."""

    name: str
    width: int
    height: int

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(1, width=self.width, height=self.height)


@dataclass(frozen=True, slots=True)
class RateOption:
    """One frame rate of a size, with the clip lengths it allows.

    ``frames`` is the usual length. Every length from ``least_frames`` to
    ``most_frames`` in steps of ``frame_step`` can be asked for.
    """

    frames_per_second: float
    frames: int
    least_frames: int
    most_frames: int
    frame_step: int = 1

    def __post_init__(self) -> None:
        need_above_zero(frames_per_second=self.frames_per_second)
        need_at_least(1, least_frames=self.least_frames, frame_step=self.frame_step)
        if not self.allows(self.frames) or not self.allows(self.most_frames):
            raise ValueError("the usual and the longest clip must be lengths that the rate allows")

    def allows(self, frames: int) -> bool:
        """Whether a clip may have this many frames."""
        return (self.least_frames <= frames <= self.most_frames
                and (frames - self.least_frames) % self.frame_step == 0)


@dataclass(frozen=True, slots=True)
class SizeOption:
    """One size a model offers, with everything a user may choose in it.

    The first shape and the first rate are the usual ones, and ``steps`` is the
    usual number of steps. A job that leaves a choice open gets the usual one.
    """

    name: str
    shapes: tuple[ShapeOption, ...]
    rates: tuple[RateOption, ...]
    steps: int
    least_steps: int
    most_steps: int

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(1, least_steps=self.least_steps)
        if not self.least_steps <= self.steps <= self.most_steps:
            raise ValueError("the usual number of steps must be one that the size allows")
        if not self.shapes or not self.rates:
            raise ValueError("a size needs at least one shape and one rate")
        need_unique("shapes", (row.name for row in self.shapes))
        need_unique("rates", (row.frames_per_second for row in self.rates))


@dataclass(frozen=True, slots=True)
class LevelOption:
    """One level of a model. ``number_format`` says what it computes in."""

    name: str
    number_format: str
    installed: bool

    def __post_init__(self) -> None:
        need_text(name=self.name, number_format=self.number_format)


@dataclass(frozen=True, slots=True)
class ModelDescription:
    """One model as a client sees it."""

    model: str
    title: str
    licence: str
    licence_link: str
    withdrawn: bool
    inputs: tuple[InputSpec, ...]
    sizes: tuple[SizeOption, ...]
    levels: tuple[LevelOption, ...]

    def __post_init__(self) -> None:
        need_text(model=self.model, title=self.title, licence=self.licence, licence_link=self.licence_link)
        if not self.sizes or not self.levels:
            raise ValueError("a model needs at least one size and one level")
        for name, rows in (("inputs", self.inputs), ("sizes", self.sizes), ("levels", self.levels)):
            need_unique(name, (row.name for row in rows))


@dataclass(frozen=True, slots=True)
class EngineDescription:
    """The whole engine: its version, its machines and its models."""

    version: str
    machines: tuple[str, ...]
    models: tuple[ModelDescription, ...]

    def __post_init__(self) -> None:
        need_text(version=self.version)
        need_unique("machines", self.machines)
        need_unique("models", (row.model for row in self.models))
