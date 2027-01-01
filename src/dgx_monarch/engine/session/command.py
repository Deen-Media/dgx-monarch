"""The command that runs one job on one machine, and the one that shows how far a job is.

    python -m dgx_monarch.engine.session.command run job.json --rank 0 --world 1
    python -m dgx_monarch.engine.session.command show FOLDER

``run`` ends with 0 when the film is there, 1 after a fault, 2 when the job was
refused before it started, and 3 when it was stopped.
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from types import FrameType
from typing import TextIO

from ..api.jobs import JobState
from ..loop import saved_steps
from ..unbuilt import NotBuiltYet
from .job_file import read_job_file
from .journal import FILM, read_record, record_path, steps_folder
from .rank import RankSpec, run_rank
from .refused import JobRefused, cannot

FINISHED, FAILED, REFUSED, STOPPED = range(4)
_engine_log = logging.getLogger("dgx_monarch.engine")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command and return its exit code."""
    args = _parser().parse_args(argv)
    try:
        with _progress_on_screen():
            return _show(args.folder) if args.command == "show" else _run(args)
    except (JobRefused, NotBuiltYet) as error:
        code = error.refusal.code if isinstance(error, JobRefused) else "not_built_yet"
        print(f"refused ({code}): {error}", file=sys.stderr)
        return REFUSED


def _run(args: argparse.Namespace) -> int:
    spec = _spec(args)
    with _told_to_stop() as told:
        try:
            record = run_rank(spec, told)
        except (JobRefused, NotBuiltYet):
            raise
        except Exception as error:
            _engine_log.exception("failed")
            print(f"failed: {error}. The record is {record_path(spec.folder, spec.rank)}. The saved steps stay; when "
                  "the cause is gone, go on with --continue", file=sys.stderr)
            return FAILED
    return FINISHED if record.state is JobState.FINISHED else STOPPED


def _spec(args: argparse.Namespace) -> RankSpec:
    file = read_job_file(args.job)
    folder, weights, files = file.places(args.job.resolve().parent)
    last = max(saved_steps(steps_folder(folder)), default=0) if args.go_on else 0
    try:
        # Several ranks are refused by the job itself, with what is missing for them; an address is asked for then.
        address = args.address or ("not given" if args.world > 1 else None)
        return RankSpec(file.job, args.rank, args.world, address, folder, weights, files, file.plain, last,
                        device=args.device, stop_after=args.stop_after)
    except ValueError as error:
        raise cannot("job_wrong", f"This job cannot be meant: {error}.") from error


def _show(folder: Path) -> int:
    """Say what the record and the saved steps of a folder hold. It reads only, so it may run beside the job."""
    record = read_record(folder, 0)
    if record is None:
        raise cannot("no_job", f"{folder} holds no record of a job that can be read.")
    steps = saved_steps(steps_folder(folder))
    print(f"state: {record.state.value}" + (f" ({record.failure})" if record.failure else ""))
    print(f"saved steps: {len(steps)}" + (f", up to step {steps[-1]}" if steps else ""))
    for row in record.steps:
        print(f"step {row.step}: {row.sha256}" + (f", {row.seconds:.1f} s" if row.seconds is not None else ""))
    for name in (*record.digests, *(row for row in record.weights if row.name == "network")):
        print(f"{name.name}: {name.value}")
    for measured in record.measurements:
        planned = "" if measured.planned is None else f" (planned {measured.planned:,.0f})"
        print(f"{measured.name}: {measured.measured:,.1f} {measured.unit}{planned}")
    for made in record.artifacts:
        print(f"{made.file}: {made.bytes:,} bytes, {made.sha256}")
    return FINISHED


class _Screen(logging.StreamHandler[TextIO]):
    """The lines of progress. When nobody can take them any more, the job goes on without them, to its usual exit code."""

    def handleError(self, record: logging.LogRecord) -> None:
        """A closed terminal or a full drive sends all later lines nowhere. Any other error is a fault of the line."""
        if not isinstance(sys.exc_info()[1], OSError):
            super().handleError(record)
            return
        with suppress(OSError):
            print("the progress cannot be written any more, and the job goes on without it. Look with the command show",
                  file=sys.stderr)
        nowhere = os.open(os.devnull, os.O_WRONLY)
        os.dup2(nowhere, self.stream.fileno())
        os.close(nowhere)


@contextmanager
def _progress_on_screen() -> Iterator[None]:
    """Write what the engine says about its progress to the standard output, each line at once."""
    screen = _Screen(sys.stdout)
    screen.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    level = _engine_log.level
    _engine_log.addHandler(screen)
    _engine_log.setLevel(logging.INFO)
    try:
        yield
    finally:
        _engine_log.setLevel(level)
        _engine_log.removeHandler(screen)


@contextmanager
def _told_to_stop() -> Iterator[Callable[[], bool]]:
    """Give a question that says True after Ctrl-C or SIGTERM. The old handlers come back at the end."""
    told: list[int] = []

    def hear(number: int, frame: FrameType | None) -> None:
        told.append(number)
        # Not through the log: this can come in the middle of one of its lines. Nobody may be reading any more, or the
        # drive of the log may be full, and an error from here would turn up in the middle of the job.
        with suppress(OSError):
            os.write(1, b"asked to stop: the job ends before its next layer or frame, and every saved step stays\n")

    old = {number: signal.signal(number, hear) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield lambda: bool(told)
    finally:
        for number, handler in old.items():
            signal.signal(number, handler)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m dgx_monarch.engine.session.command",
                                     description="Run one job of the engine on this machine, or show how far it is.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run a job file from its beginning, or go on after its last saved step")
    run.add_argument("job", type=Path, help="the job file, a JSON text with a JobFile record")
    run.add_argument("--rank", type=int, default=0, help="the number of this rank, from 0")
    run.add_argument("--world", type=int, default=1, help="how many ranks there are; only 1 can run yet")
    run.add_argument("--address", help="where several ranks meet, as host:port")
    run.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="where the network and the decoders run")
    run.add_argument("--continue", dest="go_on", action="store_true",
                     help="go on after the last saved step, or start when there is none")
    run.add_argument("--stop-after", type=int, metavar="STEP", help="stop when this step is saved")
    show = commands.add_parser("show", help=f"show state, steps and digests of a job; its film is {FILM}")
    show.add_argument("folder", type=Path, help="the folder of the job")
    return parser


if __name__ == "__main__":
    sys.exit(main())
