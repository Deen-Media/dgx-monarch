"""Everything that is looked at before a job starts, so that no fault waits until the steps are done.

Each check refuses with what to do. None of them writes anything or loads anything large.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..api.plan import OPERATIONS, Basis, MemoryLine, Refusal
from ..loop import saved_steps
from ..models import Needs, OpenJob, open_job
from ..output.mp4 import MovieError, find_programs
from ..unbuilt import NotBuiltYet
from . import machine
from .journal import FILM, finished_before, read_record, steps_folder
from .refused import JobRefused, cannot, no_room

if TYPE_CHECKING:
    from .rank import RankSpec

GIB = machine.GIB
ALL_PLAIN = "all"
# What the program takes before it holds anything of the job. On a GPU the driver's own memory and the libraries of
# CUDA are the larger part.
PROGRAM = {"cpu": 1 * GIB, "cuda": 7 * GIB}
SHARE_LEFT_FREE = 12  # one part in so many of the whole memory stays free for everything else on the machine
DRIVE_LEFT_FREE = 1 * GIB


@dataclass(frozen=True)
class Ready:
    """A job that passed every check that needs no weights."""

    opened: OpenJob
    device: torch.device
    needs: Needs
    versions: dict[str, str]


def look(spec: RankSpec) -> Ready:
    """Refuse what cannot run here, in the order of what is cheapest to find."""
    if spec.world > 1:
        raise cannot("several_ranks_missing",
                     f"This job asks for {spec.world} ranks, and one rank is all that can run a whole job yet. Missing "
                     "are the meeting of the ranks over the link, the cut of rows and expert heads between them, and "
                     "the gathering of their frames. Start it with --rank 0 --world 1.")
    if ALL_PLAIN not in spec.plain and set(spec.plain) != set(OPERATIONS):
        raise NotBuiltYet("running a whole job with fast kernels", "Fast maths", "the job names all operations as plain")
    opened = open_job(spec.job, spec.weights, spec.files)
    if isinstance(opened, Refusal):
        raise JobRefused(opened)
    device = _device(spec.device, opened)
    need_fitting_folder(spec)
    _need_same_job(spec, opened)
    try:
        film_program = find_programs().version
    except MovieError as error:
        raise cannot("film_program_missing", f"This job would end without a film: {error}.") from error
    if spec.stop_after is not None and spec.stop_after > opened.steps:
        raise cannot("job_wrong", f"This job cannot stop after step {spec.stop_after}: it has {opened.steps} steps. "
                                  "Without --stop-after it runs to its film.")
    needs = opened.needs(device.type)
    _need_drive(spec, opened, needs)
    return Ready(opened, device, needs, machine.versions(device) | {"ffmpeg": film_program})


def need_memory(ready: Ready, held_bytes: int, lent: bool) -> None:
    """Refuse a start that could bring this machine to swap. ``held_bytes`` of the weights are in memory already.

    The film is counted too. With ``lent`` the weights stay in memory while it is made.
    """
    program = MemoryLine("the program itself", _program(ready.device), Basis.ESTIMATED)
    weights = MemoryLine("weights that stay in memory", ready.needs.weights_held if lent else 0, Basis.ESTIMATED)
    steps, film = (program, *ready.needs.steps), (program, weights, *ready.needs.film)
    _need("the steps", steps, held_bytes, ready.device)
    _need("the frames and the sound", film, held_bytes if lent else 0, ready.device)


def need_memory_for_film(ready: Ready) -> None:
    """Look again when the steps are done. What is still held is no longer in the available memory."""
    program = MemoryLine("the program itself", _program(ready.device), Basis.ESTIMATED)
    _need("the frames and the sound", (program, *ready.needs.film), 0, ready.device)


def _need(what: str, lines: tuple[MemoryLine, ...], held_bytes: int, device: torch.device) -> None:
    available, whole = machine.memory()
    needed = sum(row.bytes for row in lines) - held_bytes
    allowed = available + machine.gpu_held(device) - whole // SHARE_LEFT_FREE
    if needed > allowed:
        parts = ", ".join(f"{row.name} {row.bytes / GIB:.1f}" for row in lines if row.bytes)
        raise no_room("memory_short",
                      f"For {what} this job needs {needed / GIB:.1f} GiB, and {max(0, allowed) / GIB:.1f} GiB may be "
                      f"used: {available / GIB:.1f} GiB are available, and {whole // SHARE_LEFT_FREE / GIB:.1f} GiB stay "
                      f"free so that nothing is swapped. Counted in GiB: {parts}. Close other programs, or ask for a "
                      "shorter or smaller clip.", max(0, needed), allowed, lines)


def _program(device: torch.device) -> int:
    """A process that has worked on its GPU has these bytes already, and they are gone from the available memory."""
    return 0 if machine.gpu_used(device) else PROGRAM[device.type]


def _device(name: str, opened: OpenJob) -> torch.device:
    if name not in opened.devices:
        raise cannot("device_not_offered", f"This model runs on {' or '.join(opened.devices)}, and the job asks for "
                                           f"{name}. Start it with --device {opened.devices[0]}.")
    if name == "cuda" and not torch.cuda.is_available():
        raise cannot("gpu_missing", "No GPU can be used here: this torch sees none. Look at the driver with nvidia-smi, "
                                    "or start the job with --device cpu, which is very slow.")
    return torch.device(name)


def need_fitting_folder(spec: RankSpec) -> None:
    """A new job never mixes with an old one, and a continued job finds its step."""
    if spec.folder.exists() and not spec.folder.is_dir():
        raise cannot("folder_wrong", f"{spec.folder} is a file, and a job needs a folder.")
    if finished_before(spec.folder, spec.rank):
        raise cannot("job_finished", f"The job in {spec.folder} is finished, and its film is {FILM}. Name another "
                                     "folder for a new clip. To make this film again from the saved steps, move it "
                                     "away and start with --continue.")
    found = saved_steps(steps_folder(spec.folder))
    if found and not spec.continue_from:
        raise cannot("folder_used", f"{spec.folder} already holds {len(found)} saved steps, up to step {found[-1]}. "
                                    "Continue that job with --continue, or name another folder.")
    if spec.continue_from and spec.continue_from not in found:
        raise cannot("step_missing", f"{spec.folder} holds no saved step {spec.continue_from}. It holds: "
                                     f"{', '.join(map(str, found)) or 'none'}.")


def _need_same_job(spec: RankSpec, opened: OpenJob) -> None:
    """Name what changed when a continued job is not the one that its folder holds, before any weight is opened.

    The steps themselves are checked again with the clip's key. The key cannot see the level, and it names no field.
    """
    old = read_record(spec.folder, spec.rank) if spec.continue_from else None
    if old is None:
        return
    was, now = ({"model": job.model, "level": job.level, "text": job.text} for job in (old.job, spec.job))
    was |= {row.name: row.value for row in old.settings}
    now |= opened.settings | {"device": spec.device}
    if changed := [name for name in now if was.get(name, now[name]) != now[name]]:
        raise cannot("other_job", f"The job in {spec.folder} is another one. Different are: {', '.join(changed)}. Give "
                                  "the old job file, or name another folder.")


def _need_drive(spec: RankSpec, opened: OpenJob, needs: Needs) -> None:
    """The saved steps to come and the film. A coded film is smaller than its plain frames, which are counted."""
    steps = max(0, opened.steps - spec.continue_from)
    needed = steps * needs.saved_step + needs.raw_film
    allowed = machine.free_on_drive(spec.folder) - DRIVE_LEFT_FREE
    if needed > allowed:
        raise no_room("drive_full",
                      f"The drive of {spec.folder} has room for {max(0, allowed) / GIB:.2f} GiB, and this job may write "
                      f"{needed / GIB:.2f} GiB: {steps} saved steps and the film. {DRIVE_LEFT_FREE // GIB} GiB stays "
                      "free. Make room or name a folder on another drive.", needed, allowed)
