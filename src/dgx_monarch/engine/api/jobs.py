"""A job, what happens to it, and the record it leaves."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .checks import need_above_zero, need_at_least, need_sha256, need_text, need_unique
from .plan import Count, RunPlan


@dataclass(frozen=True, slots=True)
class InputFile:
    """A file given to a job, known by its digest. ``name`` is that of the model's input it fills."""

    name: str
    sha256: str

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_sha256("sha256", self.sha256)


@dataclass(frozen=True, slots=True)
class Job:
    """One clip to make.

    The user chooses within what the model's ``SizeOption`` allows. ``shape``,
    ``frames_per_second``, ``frames`` and ``steps`` may stay None: then the
    usual value of the size holds, for the frames that of the frame rate.
    ``steps`` stays the number that the user gave, also when the sampler runs the
    network more than once for each of them.
    """

    model: str
    level: str
    size: str
    text: str
    seed: int
    shape: str | None = None
    frames: int | None = None
    frames_per_second: float | None = None
    steps: int | None = None
    files: tuple[InputFile, ...] = ()
    continues: str | None = None

    def __post_init__(self) -> None:
        need_text(model=self.model, level=self.level, size=self.size)
        need_at_least(0, seed=self.seed)
        need_at_least(1, frames=self.frames, steps=self.steps)
        if self.frames_per_second is not None:
            need_above_zero(frames_per_second=self.frames_per_second)
        if self.shape is not None:
            need_text(shape=self.shape)
        need_unique("files", (row.name for row in self.files))
        if self.continues is not None:
            need_text(continues=self.continues)


class JobState(StrEnum):
    """Where a job stands."""

    QUEUED = "queued"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    FAILED = "failed"


class CancelWhen(StrEnum):
    """Stop now, or finish this step and keep it."""

    NOW = "now"
    AFTER_STEP = "after_step"


class EventKind(StrEnum):
    """What one event reports."""

    STATE = "state"
    STAGE = "stage"
    STEP = "step"
    CANCEL_ASKED = "cancel_asked"
    CANCEL_CONFIRMED = "cancel_confirmed"
    WARNING = "warning"


@dataclass(frozen=True, slots=True)
class Event:
    """One entry of the ordered list. ``number`` rises by at least one each time."""

    number: int
    time: float
    job: str
    kind: EventKind
    text: str
    stage: str | None = None
    step: int | None = None
    machine: str | None = None

    def __post_init__(self) -> None:
        need_at_least(1, number=self.number, step=self.step)
        need_at_least(0, time=self.time)
        need_text(job=self.job, text=self.text)


@dataclass(frozen=True, slots=True)
class Artifact:
    """One finished file. ``file`` is a bare name, never a path."""

    artifact: str
    job: str
    file: str
    media_type: str
    bytes: int
    sha256: str

    def __post_init__(self) -> None:
        need_text(artifact=self.artifact, job=self.job, file=self.file, media_type=self.media_type)
        need_at_least(0, bytes=self.bytes)
        need_sha256("sha256", self.sha256)
        if self.file in {".", ".."} or any(mark in self.file for mark in "/\\\0"):
            raise ValueError("file must be a bare file name")


@dataclass(frozen=True, slots=True)
class NamedText:
    """A name with its value: a version, a digest or a setting."""

    name: str
    value: str

    def __post_init__(self) -> None:
        need_text(name=self.name, value=self.value)


@dataclass(frozen=True, slots=True)
class Measurement:
    """A measured value beside the planned one. ``planned`` None had no forecast."""

    name: str
    unit: str
    planned: float | None
    measured: float
    machine: str | None = None
    step: int | None = None

    def __post_init__(self) -> None:
        need_text(name=self.name, unit=self.unit)
        need_at_least(0, planned=self.planned, measured=self.measured)
        need_at_least(1, step=self.step)


@dataclass(frozen=True, slots=True)
class RunRecord:
    """The receipt of one clip, also of one that failed or was stopped.

    ``counts`` cover the whole clip, the steps before a stop and those after it.
    """

    job: str
    state: JobState
    started: float
    ended: float
    plan: RunPlan
    versions: tuple[NamedText, ...]
    weights: tuple[NamedText, ...]
    digests: tuple[NamedText, ...]
    measurements: tuple[Measurement, ...]
    counts: tuple[Count, ...]
    artifacts: tuple[Artifact, ...]
    failure: str | None = None

    def __post_init__(self) -> None:
        need_text(job=self.job)
        need_at_least(0, started=self.started, ended=self.ended)
        if self.ended < self.started:
            raise ValueError("ended lies before started")
        if self.state in {JobState.QUEUED, JobState.RUNNING}:
            raise ValueError("a run record belongs to a job that has ended")
        if (self.state is JobState.FAILED) != (self.failure is not None):
            raise ValueError("a failed run names its failure, and no other run has one")
        if self.failure is not None:
            need_text(failure=self.failure)
        for name, rows in (("versions", self.versions), ("weights", self.weights), ("digests", self.digests)):
            need_unique(name, (row.name for row in rows))
        need_unique("counts", (row.name for row in self.counts))

    def counts_match(self) -> bool:
        """Whether exactly the planned work ran. It does not prove the work was right."""
        return {(row.name, row.number) for row in self.counts} == {
            (row.name, row.number) for row in self.plan.counts}


@dataclass(frozen=True, slots=True)
class JobStatus:
    """What ``get()`` gives. A cancel is asked first and confirmed later.

    A finished job always has its record. One that failed or was cancelled has
    it too, unless it ended before there was a plan to record.
    """

    job: str
    key: str
    state: JobState
    settings: Job
    cancel_asked: CancelWhen | None = None
    cancel_confirmed: bool = False
    record: RunRecord | None = None
    artifacts: tuple[Artifact, ...] = ()

    def __post_init__(self) -> None:
        need_text(job=self.job, key=self.key)
        if self.cancel_confirmed and self.cancel_asked is None:
            raise ValueError("a cancel cannot be confirmed before it is asked")
        if self.state is JobState.FINISHED and self.record is None:
            raise ValueError("a finished job needs its record")
        if self.record is not None and (self.record.job, self.record.state) != (self.job, self.state):
            raise ValueError("the record belongs to another job or state")
