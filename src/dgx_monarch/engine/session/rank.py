"""One rank's whole job. A plain function: who starts it, and on how many machines, is not its business."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..api.jobs import Job
from ..api.plan import OPERATIONS
from ..unbuilt import NotBuiltYet
from .record import RankRecord

if TYPE_CHECKING:
    from ..link import Link
    from ..loop.contract import BankSource, FusedWeightSource
    from ..weights.fill_stream import FillStream
    from ..weights.slots import SlotPool

ALL_PLAIN = "all"
FILES = ("text", "first_picture")  # what ``RankSpec.files`` may name; a model that takes more adds its name here


@dataclass(frozen=True)
class RankSpec:
    """Everything that one rank is told.

    ``weights`` names the folder or file of each part that has weights, and
    ``files`` what was prepared for this job. Known names there are ``text``, the
    finished text features, which then replace the text encoder, and
    ``first_picture``. ``address`` is where the ranks meet, None for one rank.
    ``plain`` lists the operations that shall run without their kernel, or
    ``all``. ``measuring`` lets kernels run that have no record yet.
    """

    job: Job
    rank: int
    world: int
    address: str | None
    folder: Path
    weights: Mapping[str, Path]
    files: Mapping[str, Path]
    plain: tuple[str, ...] = ()
    continue_from: int = 0
    measuring: bool = False

    def __post_init__(self) -> None:
        """Refuse what cannot be meant, before anything is opened."""
        if not 0 <= self.rank < self.world:
            raise ValueError(f"rank {self.rank} of {self.world} ranks does not exist; ranks count from 0")
        if (self.address is None) != (self.world == 1):
            raise ValueError("give an address where the ranks meet when there are several, and none for one rank")
        if self.continue_from < 0:
            raise ValueError(f"cannot continue after step {self.continue_from}; 0 starts from the beginning")
        if unknown := sorted(set(self.plain) - {ALL_PLAIN, *OPERATIONS}):
            raise ValueError(f"plain names {', '.join(unknown)}; use {ALL_PLAIN} or some of {', '.join(OPERATIONS)}")
        if unknown := sorted(set(self.files) - set(FILES)):
            raise ValueError(f"files names {', '.join(unknown)}; use some of {', '.join(FILES)}")


@dataclass
class Held:
    """What stays open from one clip of a model to the next: the life of the model, not of a clip.

    ``fills`` also holds the fills that are kept in memory. The maths is not
    here, because it is cut for the rows of one clip. ``pool`` and ``fills`` are
    None while the weights are not streamed.
    """

    link: Link
    weights: BankSource | FusedWeightSource
    pool: SlotPool | None = None
    fills: FillStream | None = None


def run_rank(spec: RankSpec, cancelled: Callable[[], bool], held: Held | None = None) -> RankRecord:
    """Run one job from its description to the finished file and return this rank's record.

    Without ``held`` the call opens what it needs and closes it again. With it
    the call uses what is there and leaves it open for the next job.
    """
    raise NotBuiltYet("running a whole job", "One rank, slow path", "run_steps in engine/loop runs the steps of a clip")
