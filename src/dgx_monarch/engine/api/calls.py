"""The seven calls every client uses: the page, the command line, a node."""
from __future__ import annotations

from typing import Protocol

from .description import EngineDescription
from .jobs import Artifact, CancelWhen, Event, Job, JobStatus
from .plan import Refusal, RunPlan


class EngineCalls(Protocol):
    """The engine's whole public interface. An unknown job or artifact id raises ``KeyError``."""

    def describe(self) -> EngineDescription:
        """Models, inputs, sizes, limits and what is installed."""
        ...

    def plan(self, job: Job) -> RunPlan | Refusal:
        """What the job would take, or why it cannot run. Loads nothing."""
        ...

    def submit(self, job: Job, key: str) -> str | Refusal:
        """Queue the job and give its id, or the refusal that ``plan`` gives for it.

        The same key gives the same id. A plan with unmeasured stages is
        accepted, because a run is how a stage gets measured. The plan names
        those stages, and a client shows them before it submits.
        """
        ...

    def get(self, job_id: str) -> JobStatus:
        """State, settings used, record and files of one job. Raises ``KeyError`` for an unknown id."""
        ...

    def events(self, after: int) -> tuple[Event, ...]:
        """Every event with a number above ``after``, in order."""
        ...

    def cancel(self, job_id: str, when: CancelWhen) -> JobStatus:
        """Ask for a stop. The status says when it is confirmed. Raises ``KeyError`` for an unknown id."""
        ...

    def artifact(self, artifact_id: str) -> Artifact:
        """File name, type and digest of one finished file. Raises ``KeyError`` for an unknown id."""
        ...
