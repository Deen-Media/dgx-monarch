"""The file that describes a job for one machine: the public job, and where its files lie. It loads no torch."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..api.checks import need_text, need_unique
from ..api.codec import from_json
from ..api.jobs import Job, NamedText
from .refused import cannot


@dataclass(frozen=True, slots=True)
class JobFile:
    """One job with its places. A path that is not absolute counts from the folder of the job file.

    ``folder`` gets the saved steps, the record and the film. ``weights`` and
    ``files`` name places as ``RankSpec`` does. ``plain`` lists the operations
    that run without a kernel, or ``all``.
    """

    job: Job
    folder: str
    weights: tuple[NamedText, ...] = ()
    files: tuple[NamedText, ...] = ()
    plain: tuple[str, ...] = ("all",)

    def __post_init__(self) -> None:
        need_text(folder=self.folder)
        need_unique("weights", (row.name for row in self.weights))
        need_unique("files", (row.name for row in self.files))

    def places(self, home: Path) -> tuple[Path, dict[str, Path], dict[str, Path]]:
        """Return the folder, the weights and the files as absolute paths."""
        weights, files = ({row.name: (home / row.value).resolve() for row in rows} for rows in (self.weights, self.files))
        return (home / self.folder).resolve(), weights, files


def read_job_file(path: Path) -> JobFile:
    """Read a job file, or refuse it with the place of its first fault."""
    try:
        return from_json(path.read_bytes(), JobFile)
    except OSError as error:
        raise cannot("job_file_missing", f"The job file {path} cannot be read: {error.strerror}.") from error
    except ValueError as error:
        raise cannot("job_file_wrong", f"The job file {path} is not a job: {error}.") from error
