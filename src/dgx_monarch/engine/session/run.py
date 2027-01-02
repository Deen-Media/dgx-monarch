"""The run itself, after every check: open the clip, run its steps, decode, write the film, and record all of it."""
from __future__ import annotations

import gc
import logging
import time
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, NoReturn

import torch

from ..api.jobs import Artifact, JobState, Measurement, NamedText
from ..api.plan import OPERATIONS, PLAIN, Count, KernelChoice
from ..loop import (
    ROUTED_ROWS,
    Cancelled,
    Latent,
    OtherClipError,
    SavedStepError,
    StepDone,
    load_step,
    run_steps,
    saved_steps,
    step_path,
)
from ..maths.plain import plain_maths
from ..models import OpenJob, OpenWeights
from ..output.mp4 import MovieError, write_movie
from . import machine
from .before import Ready, need_memory_for_film
from .journal import FILM, Journal, read_record, steps_folder
from .record import RankRecord, StepRecord
from .refused import JobRefused, cannot
from .watch import Watch

if TYPE_CHECKING:
    from ..link import Link
    from ..models import WholeClip
    from .rank import RankSpec

FILM_TYPE = "video/mp4"
_log = logging.getLogger(__name__)


def run(
    spec: RankSpec, ready: Ready, link: Link, weights: OpenWeights, cancelled: Callable[[], bool], lent: bool,
) -> RankRecord:
    """Run a job that passed its checks. ``lent`` weights stay open; others are closed before the decoders load."""
    clip = _open_clip(ready.opened, weights, ready.device)
    before = _steps_before(spec, ready, clip)
    return _Run(spec, ready, link, weights, clip, cancelled, lent, before).whole()


def _open_clip(opened: OpenJob, weights: OpenWeights, device: torch.device) -> WholeClip:
    """Make the clip. This is the one place where a job does so."""
    return opened.open_clip(weights, device, plain_maths)


def _steps_before(spec: RankSpec, ready: Ready, clip: WholeClip) -> tuple[StepRecord, ...]:
    """Return the steps that a continued job has already, and refuse those of another clip."""
    if not spec.continue_from:
        return ()
    steps, last = steps_folder(spec.folder), spec.continue_from
    try:
        done = load_step(steps, last, clip.key).done
    except OtherClipError as error:
        raise cannot("step_of_another_clip",
                     f"This job cannot go on in {spec.folder}: {error}. The text features, the weights, the choices or "
                     "another input differ from those of the job that saved it. Give the old files, or name another "
                     "folder.") from error
    except SavedStepError as error:
        sound = max((step for step in saved_steps(steps) if step < last), default=0)
        raise cannot("step_damaged",
                     f"This job cannot go on in {spec.folder}: {error}. Remove the file {step_path(steps, last)} and "
                     "start again with --continue. The job then goes on "
                     f"{f'after step {sound}' if sound else 'from its beginning'}.") from error
    old = read_record(spec.folder, spec.rank)
    if old and (other := [f"{row.name} {row.value}" for row in old.versions
                          if ready.versions.get(row.name) != row.value]):
        _log.warning("the saved steps were made with other versions (%s), so the film can differ in its last bits from "
                     "one that was made in one go", ", ".join(other))
    known = {row.sha256: row.seconds for row in old.steps} if old else {}  # only the times are in no saved step
    return tuple(_step_record(row, known.get(row.sha256)) for row in done)


def _step_record(done: StepDone, seconds: float | None) -> StepRecord:
    return StepRecord(done.step, done.sha256, (Count(ROUTED_ROWS, done.routed_rows),), seconds)


class _Run:
    """One job while it runs."""

    def __init__(
        self, spec: RankSpec, ready: Ready, link: Link, weights: OpenWeights, clip: WholeClip,
        cancelled: Callable[[], bool], lent: bool, before: tuple[StepRecord, ...],
    ) -> None:
        self._spec, self._ready, self._link, self._weights, self._lent = spec, ready, link, weights, lent
        self._clip, self._device = clip, ready.device
        self._watch = Watch(cancelled, ready.opened.layers, clip.steps, spec.continue_from)
        self._swapped, self._read, self._given = machine.swapped(), machine.read_from_drive(), weights.given_bytes
        self._measured: list[Measurement] = []
        self._journal = Journal(spec.folder, self._first_record(before))

    def whole(self) -> RankRecord:
        """Run to the end, and write the end whatever it is."""
        try:
            latent = self._steps()
            self._film(latent)
        except Cancelled as stopped:
            return self._stopped(str(stopped))
        except MovieError as error:
            # Ctrl-C reaches every program of the terminal, so the film program may end before this one has stopped.
            if self._watch.asked():
                return self._stopped("stopped while the film was written")
            self._failed(error)
        except KeyboardInterrupt:
            self._stopped("interrupted")
            raise
        except BaseException as error:
            self._failed(error)
        record = self._end(JobState.FINISHED)
        _log.info("finished: %s", self._spec.folder / FILM)
        return record

    def _steps(self) -> Latent:
        """Run the steps and return what the decoders take."""
        spec, watch = self._spec, self._watch
        _log.info("%s rows, %d steps, %s. The record is %s", self._clip.rows, self._clip.steps,
                  f"continued after step {spec.continue_from}" if spec.continue_from else "from the beginning",
                  spec.folder)
        self._reset_peak()
        started = time.monotonic()

        def on_step(done: StepDone) -> None:
            self._journal.step(_step_record(done, watch.step_done()))
            if done.step == spec.stop_after:
                watch.stop()

        try:
            steps = run_steps(
                self._clip, self._link, rows=(self._clip.rows,), heads=(self._clip.heads,),
                folder=steps_folder(spec.folder), continue_from=spec.continue_from, cancelled=watch, on_step=on_step)
        finally:
            self._measure("seconds of the steps", "s", time.monotonic() - started)
            self._measure_memory("the steps", self._ready.needs.steps_bytes)
            self._measure("memory of the weights", "B", self._weights.held_bytes, self._ready.needs.weights_held)
        self._stop_here(len(steps))
        last = steps[-1]
        self._journal.change(digests=(NamedText("latents", last.sha256),))
        latent = load_step(steps_folder(spec.folder), last.step, self._clip.key).latent
        return self._clip.for_decoders(latent)

    def _film(self, latent: Latent) -> None:
        """Free the network, then make the frames and the sound and write them."""
        if not self._lent:
            self._weights.close()
        gc.collect()
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
            self._measure("memory of the GPU in use before the decoders", "B", torch.cuda.memory_allocated(self._device))
        try:
            need_memory_for_film(self._ready)
        except JobRefused as short:
            raise MovieError(f"{short} All steps are saved, so the job can go on from there.") from short
        self._reset_peak()
        started = time.monotonic()
        try:
            _log.info("making the sound and the frames")
            film = self._ready.opened.film(latent, self._device)
            facts = write_movie(self._spec.folder / FILM, self._watched(film.frames, film.given_frames), film.rate,
                                film.sound, film.sound_rate)
        finally:
            self._measure("seconds of the frames and the sound", "s", time.monotonic() - started)
            self._measure_memory("the frames and the sound", self._ready.needs.film_bytes)
        known = self._journal.record
        self._journal.change(
            settings=(*known.settings, *_named(film.notes)),
            digests=(*known.digests, NamedText("frames", facts.frames_sha256), NamedText("sound", facts.sound_sha256)),
            artifacts=(Artifact("film", self._spec.folder.name, FILM, FILM_TYPE, facts.bytes, facts.sha256),))

    def _watched(self, frames: Iterator[torch.Tensor], whole: int) -> Iterator[torch.Tensor]:
        """Pass the frames on, look at the memory, and stop between two of them when that is asked for.

        Too few or too many frames are a fault here, before the film gets its name.
        """
        tenth, number = max(1, whole // 10), 0
        for number, frame in enumerate(frames, start=1):
            self._stop_here(self._clip.steps)
            yield frame
            if number % tenth == 0 or number == whole:
                _log.info("frame %d of %d is written", number, whole)
        if number != whole:
            raise MovieError(f"the decoder gave {number} frames in place of {whole}, so no film was kept")

    def _stop_here(self, finished_steps: int) -> None:
        if self._watch.asked():
            raise Cancelled(finished_steps, 0)

    def _first_record(self, before: tuple[StepRecord, ...]) -> RankRecord:
        spec, opened = self._spec, self._ready.opened
        return RankRecord(
            job=spec.job, rank=spec.rank, world=spec.world, state=JobState.RUNNING, started=time.time(),
            rows=(self._clip.rows,), heads=(self._clip.heads,),
            kernels=tuple(KernelChoice(name, PLAIN) for name in OPERATIONS), versions=_named(self._ready.versions),
            weights=_named({"network": self._weights.identity} | opened.other_weights), choices=_named(opened.choices),
            settings=_named(opened.settings | self._clip.notes() | {"device": self._device.type, "clip": self._clip.key}),
            continued_from=spec.continue_from, steps=before)

    def _stopped(self, why: str) -> RankRecord:
        record = self._end(JobState.CANCELLED)
        _log.info("stopped (%s). %d steps are saved. Go on with --continue", why, len(record.steps))
        return record

    def _failed(self, error: BaseException) -> NoReturn:
        """Write the fault down and raise it again. When even that cannot be written, the first fault still counts."""
        said = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
        try:
            self._end(JobState.FAILED, said)
        except OSError as second:
            error.add_note(f"The record could not be written either: {second}")
        raise error

    def _end(self, state: JobState, failure: str | None = None) -> RankRecord:
        given = self._weights.given_bytes
        swapped, before = machine.swapped(), self._swapped
        self._measure("bytes that the weights gave", "B", given - self._given)
        self._measure("bytes read from the drive", "B", machine.read_from_drive() - self._read)
        self._measure("least memory available", "B", self._watch.least_available)
        self._measure("most main memory of the process", "B", machine.most_resident())
        self._measure("swapped into memory, whole machine", "B", swapped.into_memory - before.into_memory, 0)
        self._measure("swapped out of memory, whole machine", "B", swapped.out_of_memory - before.out_of_memory, 0)
        known = self._journal.record
        return self._journal.change(state=state, ended=max(time.time(), known.started), failure=failure,
                                    measurements=tuple(self._measured))

    def _reset_peak(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self._device)

    def _measure_memory(self, what: str, planned: int) -> None:
        if self._device.type == "cuda":
            self._measure(f"most memory of the GPU for {what}", "B", torch.cuda.max_memory_reserved(self._device), planned)

    def _measure(self, name: str, unit: str, measured: float, planned: float | None = None) -> None:
        self._measured.append(Measurement(name, unit, None if planned is None else float(planned), float(measured)))


def _named(rows: Mapping[str, str]) -> tuple[NamedText, ...]:
    return tuple(NamedText(name, value) for name, value in rows.items())
