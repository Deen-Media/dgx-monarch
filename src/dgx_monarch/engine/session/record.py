"""What one rank writes down about its job. It loads no torch.

The record is written when the job is planned, after every step and at the end,
also for a job that failed or was stopped. ``RunRecord`` in the public records
is made from those of all ranks.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..api.checks import need_at_least, need_sha256, need_text, need_unique
from ..api.jobs import Artifact, Job, JobState, Measurement, NamedText
from ..api.plan import Count, KernelChoice, RunPlan


@dataclass(frozen=True, slots=True)
class StepRecord:
    """One finished step, counted from 1. ``sha256`` is the digest of the latent behind it."""

    step: int
    sha256: str
    counts: tuple[Count, ...] = ()
    seconds: float | None = None

    def __post_init__(self) -> None:
        need_at_least(1, step=self.step)
        need_sha256("sha256", self.sha256)
        need_unique("counts", (row.name for row in self.counts))
        need_at_least(0, seconds=self.seconds)


@dataclass(frozen=True, slots=True)
class RankRecord:
    """The job as one rank saw it.

    ``rows`` and ``heads`` name what each rank got. ``plan`` is None while the
    job runs without a run plan, and ``kernels`` then says by itself what
    computed each operation. ``choices`` holds every open convention of the
    model with its value, ``settings`` the rest that decides the result.
    Everything that was added to this record later has a default, so an older
    file stays readable.
    """

    job: Job
    rank: int
    world: int
    state: JobState
    started: float
    rows: tuple[int, ...]
    heads: tuple[int, ...]
    kernels: tuple[KernelChoice, ...]
    versions: tuple[NamedText, ...]
    weights: tuple[NamedText, ...]
    choices: tuple[NamedText, ...]
    settings: tuple[NamedText, ...]
    continued_from: int = 0
    ended: float | None = None
    plan: RunPlan | None = None
    steps: tuple[StepRecord, ...] = ()
    digests: tuple[NamedText, ...] = ()
    measurements: tuple[Measurement, ...] = ()
    artifacts: tuple[Artifact, ...] = ()
    failure: str | None = None

    def __post_init__(self) -> None:
        need_at_least(1, world=self.world)
        need_at_least(0, rank=self.rank, started=self.started, continued_from=self.continued_from)
        if self.rank >= self.world or not len(self.rows) == len(self.heads) == self.world:
            raise ValueError(f"rank {self.rank} of {self.world} ranks does not fit {len(self.rows)} shares of rows "
                             f"and {len(self.heads)} of heads")
        if (self.ended is None) != (self.state in {JobState.QUEUED, JobState.RUNNING}):
            raise ValueError("a job has an end when it has ended, and only then")
        if self.ended is not None and self.ended < self.started:
            raise ValueError("ended lies before started")
        if (self.state is JobState.FAILED) != (self.failure is not None):
            raise ValueError("a failed job names its failure, and no other job has one")
        if self.failure is not None:
            need_text(failure=self.failure)
        need_unique("kernels", (row.operation for row in self.kernels))
        if [row.step for row in self.steps] != list(range(1, len(self.steps) + 1)):
            raise ValueError("the steps must be all steps of the clip so far, from 1 upwards")
        for name, rows in (("versions", self.versions), ("weights", self.weights), ("choices", self.choices),
                           ("settings", self.settings), ("digests", self.digests)):
            need_unique(name, (row.name for row in rows))
