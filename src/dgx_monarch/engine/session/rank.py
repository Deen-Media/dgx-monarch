"""One rank's whole job. A plain function: who starts it, and on how many machines, is not its business."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..api.jobs import Job
from ..api.plan import OPERATIONS
from ..link import Link, NoLink
from ..models import OpenWeights
from .before import ALL_PLAIN, Ready, look, need_fitting_folder, need_memory
from .lock import machine_lock
from .record import RankRecord
from .refused import cannot
from .run import run

if TYPE_CHECKING:
    from ..weights.fill_stream import FillStream
    from ..weights.slots import SlotPool

FILES = ("text", "first_picture")  # what ``RankSpec.files`` may name; a model that takes more adds its name here


@dataclass(frozen=True)
class RankSpec:
    """Everything that one rank is told.

    ``weights`` names the folder or file of each part that has weights, and
    ``files`` what was prepared for this job. Known names there are ``text``, the
    finished text features, which then replace the work of the text encoder, and
    ``first_picture``. ``address`` is where the ranks meet, None for one rank.
    ``plain`` lists the operations that shall run without their kernel, or
    ``all``. ``measuring`` lets kernels run that have no record yet. ``device``
    is "cuda" or "cpu", and neither takes the place of the other by itself. With
    ``stop_after`` the job stops when that step is saved, as if it was asked to.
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
    device: str = "cuda"
    stop_after: int | None = None

    def __post_init__(self) -> None:
        """Refuse what cannot be meant, before anything is opened."""
        if not 0 <= self.rank < self.world:
            raise ValueError(f"rank {self.rank} of {self.world} ranks does not exist; ranks count from 0")
        if (self.address is None) != (self.world == 1):
            raise ValueError("give an address where the ranks meet when there are several, and none for one rank")
        if self.continue_from < 0:
            raise ValueError(f"cannot continue after step {self.continue_from}; 0 starts from the beginning")
        if self.stop_after is not None and self.stop_after <= self.continue_from:
            raise ValueError(f"cannot stop after step {self.stop_after} when the job goes on after step "
                             f"{self.continue_from}")
        if unknown := sorted(set(self.plain) - {ALL_PLAIN, *OPERATIONS}):
            raise ValueError(f"plain names {', '.join(unknown)}; use {ALL_PLAIN} or some of {', '.join(OPERATIONS)}")
        if unknown := sorted(set(self.files) - set(FILES)):
            raise ValueError(f"files names {', '.join(unknown)}; use some of {', '.join(FILES)}")


@dataclass
class Held:
    """What stays open from one clip of a model to the next: the life of the model, not of a clip.

    ``open_held`` makes it. ``fills`` also holds the fills that are kept in
    memory. The maths is not here, because it is cut for the rows of one clip.
    ``pool`` and ``fills`` are None while the weights are not streamed.
    ``made_for`` says which jobs it fits.
    """

    link: Link
    weights: OpenWeights
    pool: SlotPool | None = None
    fills: FillStream | None = None
    made_for: tuple[str, ...] = ()


@contextmanager
def open_held(spec: RankSpec) -> Iterator[Held]:
    """Open what the jobs of one model share, for as long as the block runs. This machine is taken for that time.

    ``spec`` is the first of these jobs. It is checked like any other, and not run.
    """
    with _opened(spec, look(spec), lent=True) as held:
        yield held


def run_rank(spec: RankSpec, cancelled: Callable[[], bool], held: Held | None = None) -> RankRecord:
    """Run one job from its description to the finished file and return this rank's record.

    Without ``held`` the call opens what it needs and closes it again: the
    weights of the network go before the decoders come. With it the call uses
    what is there and leaves it open for the next job.

    ``cancelled`` is asked before every layer and every frame. A job that was
    stopped returns its record like a finished one. A fault is written into the
    record and then raised. ``JobRefused`` means that nothing was started.
    """
    ready = look(spec)
    if held is None:
        with _opened(spec, ready, lent=False) as own:
            return run(spec, ready, own.link, own.weights, cancelled, lent=False)
    if held.made_for != _facts(spec):
        raise cannot("other_model_held", "The open weights were opened for another model, level, device or place. Close "
                                         "them, and open those of this job.")
    need_memory(ready, held.weights.held_bytes, lent=True)
    return run(spec, ready, held.link, held.weights, cancelled, lent=True)


@contextmanager
def _opened(spec: RankSpec, ready: Ready, lent: bool) -> Iterator[Held]:
    """Take the machine, look at its memory, and open link and weights. Everything goes again with the block."""
    with machine_lock():
        need_fitting_folder(spec)  # again: another job may have used it between the first look and the lock
        need_memory(ready, 0, lent)
        weights = ready.opened.open_weights(ready.device)
        try:
            yield Held(NoLink(), weights, made_for=_facts(spec))
        finally:
            weights.close()


def _facts(spec: RankSpec) -> tuple[str, ...]:
    """What two jobs must share to use the same open weights."""
    places = [f"{name}: {spec.weights[name].resolve()}" for name in sorted(spec.weights)]
    return (spec.job.model, spec.job.level, spec.device, *places)
