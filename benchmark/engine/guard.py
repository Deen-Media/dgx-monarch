"""The guard every measuring script runs under.

A script is started once and becomes two processes. The first reads the machine
and refuses an unsafe start, then starts the second and watches it. The second
measures. The first ends the second when memory runs short, when the time is
over, when the head loses its clock cap, or when the operator stops it, and then
it removes the temporary files. Only if the watcher itself is killed do they
stay, until the next start removes them. This file never loads torch.

One measurement runs at a time: the watcher holds a lock from before its first
look at the machine until everything is cleaned up.

    def measure(run: guard.Run) -> None: ...

    def main(argv=None) -> int:
        parser = guard.parser(__doc__)
        ...
        args = parser.parse_args(argv)
        return guard.run(__spec__.name, args, argv, guard.Need(bytes_planned, limit_s), measure)
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import fcntl
import functools
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import machine, records
from .machine import GIB

SPARE = 12 * GIB  # must be available on top of the planned memory before a start
FLOOR = 10 * GIB  # under this the watcher ends the measurement
PANIC = 6 * GIB  # under this it does not ask first
OK, REFUSED, ENDED = 0, 2, 3
LOOK_EVERY_S, SLOW_LOOK_EVERY_S, GRACE_S = 0.2, 2.0, 5.0
CAP_UNSEEN_S = 30.0  # the head may not run longer than this without a look at its clock cap
LOCK_VARIABLE = "ENGINE_LOCK"
WATCHER = "watcher.pid"
_PR_SET_PDEATHSIG = 1


@dataclass(frozen=True)
class Need:
    """What a measurement plans to use: bytes of memory and seconds."""

    memory: int
    limit_s: float


@dataclass(frozen=True)
class Readings:
    """The state of the machine before a start. None means it could not be read.

    For ``cap`` None means that the settings name no clock cap service. The machine may still have one.
    """

    role: str
    cap: machine.CapState | None
    gpu_programs: tuple[str, ...] | None
    available: int | None


@dataclass(frozen=True)
class Run:
    """What the measuring half is given."""

    args: argparse.Namespace
    role: str
    out: Path
    temp: Path
    log: Path

    def record(self, name: str, settings: dict[str, Any], samples: Any, summary: dict[str, Any],
               started: float, warm_up: dict[str, Any] | None = None) -> Path:
        """Write one result: every sample, and the machine's state since ``started`` (from ``time.time``)."""
        return records.write(self.out, name, self.role, settings, samples, summary, warm_up,
                             records.machine_between(self.log, started, time.time()), started)


def read_machine(role: str) -> Readings:
    """Read everything a start depends on."""
    return Readings(role, machine.cap_state(), machine.gpu_programs(), machine.memory().get("MemAvailable"))


def refusals(readings: Readings, need: Need) -> list[str]:
    """Return every reason not to start. What could not be read counts as a reason."""
    reasons, cap = [], readings.cap
    if cap is not None and cap.problem is not None:
        reasons.append(f"the state of the clock cap is not known: {cap.problem}")
    elif cap is not None and readings.role == "head" and not cap.active:
        reasons.append("the clock cap service is not active on the head; tell the owner, do not start it")
    if cap is not None and readings.role != "head" and cap.meant_for_this_machine:
        reasons.append("the clock cap service is meant for this machine, so this is the head; use --role head")
    if readings.gpu_programs is None:
        reasons.append("the GPU driver does not answer")
    elif readings.gpu_programs:
        reasons.append(f"other programs are on the GPU: {', '.join(readings.gpu_programs)}")
    if readings.available is None:
        reasons.append("the available memory cannot be read")
    elif readings.available < need.memory + SPARE:
        reasons.append(f"{readings.available / GIB:.1f} GiB are available; {need.memory / GIB:.1f} are planned and "
                       f"{SPARE / GIB:.0f} must stay free")
    return reasons


def reason_to_end(available: int, elapsed_s: float, limit_s: float, cap_lost: str | None) -> str | None:
    """Return why a running measurement has to end now, or None. ``cap_lost`` says what is wrong with the cap."""
    if available < FLOOR:
        return f"only {available / GIB:.1f} GiB of memory were available"
    if cap_lost:
        return cap_lost
    if elapsed_s >= limit_s:
        return f"the time limit of {limit_s:.0f} s was reached"
    return None


def lock_path() -> Path:
    """Return the lock that measurements and ``make_env.sh`` share: one file for each user and machine."""
    given = os.environ.get(LOCK_VARIABLE)
    if given:
        return Path(given)
    folder = Path(f"/run/user/{os.getuid()}")
    return (folder if folder.is_dir() else Path.home() / ".cache") / "dgx-monarch-engine.lock"


@contextlib.contextmanager
def only_one(path: Path) -> Iterator[str | None]:
    """Hold the lock. Gives None if it is ours, or the reason why it is not."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    except OSError as error:
        yield f"the lock {path.name} cannot be opened: {error.strerror}"
        return
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield f"another run holds the lock {path.name}"
            return
        yield None
    finally:
        os.close(handle)


class Stop:
    """Notes a request to stop instead of dying from it, so that every exit cleans up."""

    def __init__(self) -> None:
        self.reason: str | None = None
        self._before: list[tuple[signal.Signals, Any]] = []

    def __enter__(self) -> Stop:
        for name in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            self._before.append((name, signal.signal(name, self._note)))
        return self

    def __exit__(self, *_: object) -> None:
        for name, handler in self._before:
            signal.signal(name, handler)
        self._before = []

    def _note(self, number: int, frame: object) -> None:
        self.reason = f"stopped by {signal.Signals(number).name}"


def remove_leftovers(out: Path) -> list[str]:
    """Remove the folders of runs whose watcher was killed. Returns their names."""
    removed = []
    for folder in sorted(out.glob("running-*")):
        try:
            watcher = int((folder / WATCHER).read_text(encoding="ascii"))
        except (OSError, ValueError):
            continue
        if not folder.is_symlink() and not Path(f"/proc/{watcher}").exists():
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(folder.name)
    return removed


def parser(description: str | None) -> argparse.ArgumentParser:
    """Return a parser with the arguments every measurement has."""
    made = argparse.ArgumentParser(description=(description or "").strip().splitlines()[0])
    made.add_argument("--role", choices=("head", "worker"), required=True, help="which Spark this is")
    made.add_argument("--out", type=Path, required=True, help="folder for the records")
    made.add_argument("--limit-s", type=float, help="end the run after this many seconds")
    made.add_argument("--check-only", action="store_true", help="say whether the run may start, and stop there")
    made.add_argument("--lock", type=Path, help=f"lock file, if not ${LOCK_VARIABLE} or the usual one")
    made.add_argument("--under-watch", help=argparse.SUPPRESS)
    return made


def run(module: str, args: argparse.Namespace, argv: Sequence[str] | None, need: Need,
        measure: Callable[[Run], None]) -> int:
    """Be the watcher, or be the measurement if a watcher started this process."""
    if args.under_watch:
        temp = Path(args.under_watch)
        _tie_to_watcher(temp)
        measure(Run(args, args.role, args.out, temp, temp / "watch.jsonl"))
        return OK
    need = Need(need.memory, args.limit_s or need.limit_s)
    with Stop() as stop, only_one(args.lock or lock_path()) as taken:
        if taken is not None:
            print(f"refused: {taken}", file=sys.stderr)
            return REFUSED
        return _watched(module, args, argv, need, stop)


def _watched(module: str, args: argparse.Namespace, argv: Sequence[str] | None, need: Need, stop: Stop) -> int:
    """The watcher's work once the lock is held."""
    reasons = refusals(read_machine(args.role), need)
    for reason in reasons:
        print(f"refused: {reason}", file=sys.stderr)
    if reasons:
        return REFUSED
    if machine.clock_rule().service is None:  # said in both roles, because a wrong role is not noticed either
        print(f"warning: {machine.SERVICE_VARIABLE} is not set, so no clock cap service is checked; "
              "set it if a service caps the clock of either Spark", file=sys.stderr)
    if args.check_only:
        print(f"may start: {need.memory / GIB:.1f} GiB planned, at most {need.limit_s:.0f} s")
        return OK
    args.out.mkdir(parents=True, exist_ok=True)
    for name in remove_leftovers(args.out):
        print(f"removed {name}, left by a run whose watcher was killed", file=sys.stderr)
    temp = Path(tempfile.mkdtemp(prefix="running-", dir=args.out)).resolve()
    try:
        (temp / WATCHER).write_text(str(os.getpid()), encoding="ascii")
        given = list(sys.argv[1:] if argv is None else argv)
        command = [sys.executable, "-m", module, *given, "--under-watch", str(temp)]
        # Only the head has a cap. Both Sparks may have the same settings, and then the worker leaves them aside.
        rule = machine.clock_rule() if args.role == "head" else machine.ClockRule()
        watch = Watch(command, need.limit_s, temp / "watch.jsonl", rule, stop)
        started = time.time()
        code = watch.run()
        records.write(args.out, f"watch-{module.rpartition('.')[2]}", args.role,
                      {"planned_memory": need.memory, "limit_s": need.limit_s}, watch.samples(),
                      {"exit_code": code, "ended_because": watch.reason, "least_available": watch.least_available,
                       "most_used": machine.memory()["MemTotal"] - watch.least_available}, None, None, started)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    if watch.reason:
        print(f"ended: {watch.reason}", file=sys.stderr)
    return code


def _tie_to_watcher(temp: Path) -> None:
    """Die with the watcher, and be the first to go if the kernel runs out of memory."""
    ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
    try:
        watcher = int((temp / WATCHER).read_text(encoding="ascii"))
    except (OSError, ValueError):
        watcher = 0
    if os.getppid() != watcher:
        raise SystemExit("this half of a measurement runs under its watcher only; start it without --under-watch")
    Path("/proc/self/oom_score_adj").write_text("1000", encoding="ascii")


class Watch:
    """Runs a command in its own process group and ends it when a limit is crossed."""

    def __init__(self, command: Sequence[str], limit_s: float, log: Path, rule: machine.ClockRule, stop: Stop,
                 available: Callable[[], int] = lambda: machine.memory()["MemAvailable"]) -> None:
        self.reason: str | None = None
        self.least_available = available()
        self._command, self._limit_s, self._log, self._rule = list(command), limit_s, log, rule
        self._available, self._stop = available, stop
        self._over = threading.Event()
        self._cap_active: bool | None = None
        self._cap_lost: str | None = None
        self._cap_seen = time.monotonic()
        self._told: set[str] = set()

    def run(self) -> int:
        """Run to the end. Returns the command's own code, or ``ENDED`` if it was ended from here."""
        # The cap has a thread of its own, so that a driver that does not answer cannot hide it.
        slow = [threading.Thread(target=self._slow_looks, name="watch-slow", daemon=True)]
        if self._rule.service:
            slow.append(threading.Thread(target=self._cap_looks, name="watch-cap", daemon=True))
        started = self._cap_seen = time.monotonic()
        process = subprocess.Popen(self._command, start_new_session=True)
        try:
            for thread in slow:
                thread.start()
            while process.poll() is None:
                available = self._look()
                self.reason = self._stop.reason or reason_to_end(available, time.monotonic() - started,
                                                                 self._limit_s, self._cap_trouble())
                if self.reason:
                    self._end(process)
                    return ENDED
                time.sleep(LOOK_EVERY_S)
            return process.returncode
        finally:
            self._kill_group(process)
            self._over.set()
            for thread in slow:
                if thread.ident is not None:
                    thread.join(timeout=30)

    def samples(self) -> list[dict[str, Any]]:
        """Return everything the slow looks wrote down."""
        return records.read_log(self._log)

    def _look(self) -> int:
        available = self._available()
        self.least_available = min(self.least_available, available)
        return available

    def _cap_trouble(self) -> str | None:
        """Return what is wrong with the clock cap. Not having seen it for a while is wrong, too."""
        if not self._rule.service or self._cap_lost is not None:
            return self._cap_lost
        unseen = time.monotonic() - self._cap_seen
        return f"the clock cap service could not be read for {unseen:.0f} s" if unseen > CAP_UNSEEN_S else None

    def _end(self, process: subprocess.Popen[bytes]) -> None:
        deadline = time.monotonic() + GRACE_S
        if self._look() >= PANIC:
            _signal_group(process.pid, signal.SIGTERM)
            while process.poll() is None and time.monotonic() < deadline and self._look() >= PANIC:
                time.sleep(0.05)
        self._kill_group(process)

    @staticmethod
    def _kill_group(process: subprocess.Popen[bytes]) -> None:
        """End whatever is left of the group, also children that outlived a finished measurement."""
        _signal_group(process.pid, signal.SIGKILL)
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            print(f"process {process.pid} does not end; the GPU driver may be stuck", file=sys.stderr)

    def _cap_looks(self) -> None:
        """Ask for the clock cap. Only an answer counts as a look; ``_cap_trouble`` notices when none comes."""
        while not self._over.is_set():
            state = self._ask(machine.cap_state)
            if state is not None and state.problem is None:
                self._cap_active, self._cap_seen = state.active, time.monotonic()
                if not state.active:
                    self._cap_lost = "the clock cap service stopped being active"
            self._over.wait(SLOW_LOOK_EVERY_S)

    def _slow_looks(self) -> None:
        """Ask the slower sources on a thread of their own, so that they never delay a look at the memory.

        A source that fails leaves its values out. Neither that nor a full drive ends the looks.
        """
        while not self._over.is_set():
            row: dict[str, Any] = {"t": time.time(), "available": self._ask(self._available),
                                   **(self._ask(machine.gpu_now) or {}), **(self._ask(machine.temperatures) or {})}
            if self._rule.service:
                row["cap_active"] = self._cap_active
            if self._rule.limit_mhz is not None:
                # The service only says that the cap was set once. The clock says whether it still holds.
                clock = row.get("gpu_mhz")
                if clock is not None and clock > self._rule.limit_mhz:
                    self._cap_lost = f"the GPU ran at {clock:.0f} MHz, above the cap of {self._rule.limit_mhz:.0f}"
            self._ask(functools.partial(self._write, row))
            self._over.wait(SLOW_LOOK_EVERY_S)

    def _ask(self, source: Callable[[], Any]) -> Any:
        """Return what a source says, or None if it fails in any way. Each kind of failure is told once."""
        try:
            return source()
        except Exception as error:
            said = f"{type(error).__name__}: {error}"
            if said not in self._told:
                self._told.add(said)
                print(f"the watcher could not finish a look: {said}", file=sys.stderr)
            return None

    def _write(self, row: dict[str, Any]) -> None:
        with open(self._log, "a", encoding="utf-8") as log:
            log.write(json.dumps(row) + "\n")


def _signal_group(group: int, number: int) -> None:
    try:
        os.killpg(group, number)
    except ProcessLookupError:
        pass
