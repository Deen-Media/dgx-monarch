"""The update's own stop on a host whose Worker ended after it was recorded.

Until the service manager starts it again, the record names a process that is gone; then the unit's own
ExecStartPre removes the record. In these two states, and only then, the update's unit stands in for it.
Every process here is one that the test started, and the service manager is a script that acts on those alone.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import lifecycle, lifecycle_generation, lifecycle_unit_proof, update_worker_lifecycle
from dgx_monarch.cli.update_command import SystemUpdateOps
from dgx_monarch.cli.update_release_types import ReleaseMetadata, ReleaseSlot
from dgx_monarch.cli.update_transaction import execute_verified_update
from dgx_monarch.cli.update_types import (
    ActivitySnapshot,
    Certainty,
    OperationResult,
    RepoSnapshot,
    StagedRelease,
    UpdateRequest,
)
from dgx_monarch.config import ClusterConfig, HostConfig

GENERATION = "u-222222222222-0123456789abcdef"
ADDRESS = "tcp://127.0.0.1:26693"
MARKER = Path(".local/state/dgx-monarch/worker-generation")
UNIT = Path(".config/systemd/user/dgxm-worker.service")
HEAD = f"# dgxm-update-token={GENERATION}\n"
BODY = "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n"

# It answers from the files in $MANAGER. "on-look" runs at every question for MainPID, with the number of that
# question in $1, and "after-stop" once the unit is stopped.
SYSTEMCTL = r"""#!/bin/bash
cd "$MANAGER" || exit 9
echo "$*" >> calls
case " $* " in
  *" stop "*)
    main=$(cat MainPID)
    [ "$main" = 0 ] || kill "$main"
    echo 0 > MainPID
    [ ! -e after-stop ] || bash ./after-stop
    exit 0;;
  *" is-active "*) echo inactive; exit 3;;
  *" show "*)
    case " $* " in *"=MainPID "*) echo x >> looks; [ ! -e on-look ] || bash ./on-look "$(wc -l < looks)";; esac
    for word in "$@"; do
      case "$word" in --property=*) name=${word#--property=}; [ ! -e "$name" ] || sed "s|^|$name=|" "$name";; esac
    done;;
esac
exit 0
"""


class Machine:
    """This machine as one Worker host, with a home, a service manager and Worker loops of the test's own."""

    def __init__(self, root: Path) -> None:
        self.home, self.manager, self.tools = root / "home", root / "manager", root / "tools"
        (self.home / MARKER.parent).mkdir(parents=True, mode=0o700)
        for folder in (self.home / ".local", self.home / ".local/state"):
            folder.chmod(0o700)
        for folder in (self.home / UNIT.parent, self.manager, self.tools):
            folder.mkdir(parents=True)
        self.tool("systemctl", SYSTEMCTL)
        self.tool("python", f'#!/bin/sh\ncase " $* " in *" dgx_monarch.cli.actor_reaper "*) echo "$*" >> "{root}/reaper"; '
                            f'exit 0;; esac\nexec "{sys.executable}" "$@"\n')
        self.unit(HEAD + BODY)
        self.says(LoadState="loaded", FragmentPath=str(self.home / UNIT), DropInPaths="", NeedDaemonReload="no",
                  MainPID="0")
        self.loops: list[subprocess.Popen] = []
        self.config = ClusterConfig(hosts=(HostConfig("localhost", ADDRESS),), python_bin=str(self.tools / "python"),
                                    transport_security="trusted_fabric")

    def tool(self, name: str, text: str) -> None:
        (self.tools / name).write_text(text, encoding="utf-8")
        (self.tools / name).chmod(0o700)

    def unit(self, text: str) -> None:
        (self.home / UNIT).write_text(text, encoding="utf-8")

    def says(self, **fields: str) -> None:
        for name, value in fields.items():
            (self.manager / name).write_text(value + "\n", encoding="utf-8")

    def loop(self, *, main: bool) -> subprocess.Popen:
        loop = subprocess.Popen(
            [sys.executable, "-c", "import time; print(flush=True); time.sleep(60)",
             "-m", "dgx_monarch.cli.worker_loop", "--address", ADDRESS], stdout=subprocess.PIPE)
        loop.stdout.readline()
        self.loops.append(loop)
        if main:
            self.says(MainPID=str(loop.pid))
        return loop

    def record(self, *, generation: str = GENERATION, boot: str | None = None, pid: int = 0) -> None:
        boot = boot or Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        born = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19] if pid else "0"
        (self.home / MARKER).write_text(
            f"{lifecycle_generation.GENERATION_FORMAT}\n{generation}\n{boot}\n{pid}:{born}\n", encoding="utf-8")
        (self.home / MARKER).chmod(0o600)

    def record_of_an_ended_process(self) -> None:
        gone = subprocess.Popen(["sleep", "60"])
        self.record(pid=gone.pid)
        gone.kill()
        gone.wait()

    def restarts_by_itself(self) -> subprocess.Popen:
        """The recorded Worker ends, and the unit's real ExecStartPre= command runs before the next one."""
        first = self.loop(main=True)
        self.record(pid=first.pid)
        first.kill()
        first.wait()
        subprocess.run(lifecycle_generation.generation_prestart_argv(), check=True, timeout=30)
        assert not (self.home / MARKER).exists()
        return self.loop(main=True)

    def calls(self) -> list[str]:
        path = self.manager / "calls"
        return path.read_text().splitlines() if path.exists() else []

    def stopped(self) -> bool:
        return any(" stop " in f" {call} " for call in self.calls())


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    made = Machine(tmp_path)
    monkeypatch.setenv("HOME", str(made.home))
    monkeypatch.setenv("MANAGER", str(made.manager))
    monkeypatch.setenv("PATH", f"{made.tools}{os.pathsep}{os.environ['PATH']}")
    yield made
    for loop in made.loops:
        loop.kill()
        loop.wait()


def _a_bare_loop_alone(machine: Machine) -> None:
    machine.loop(main=False)


def _a_bare_loop_beside_the_units_own(machine: Machine) -> None:
    machine.loop(main=True)
    machine.loop(main=False)


def _the_main_process_is_no_worker_loop(machine: Machine) -> None:
    machine.loops.append(subprocess.Popen(["sleep", "60"]))
    machine.says(MainPID=str(machine.loops[-1].pid))


def _unit(text: str):
    def change(machine: Machine) -> None:
        machine.loop(main=True)
        machine.unit(text)
    return change


def _manager(**fields: str):
    def change(machine: Machine) -> None:
        machine.loop(main=True)
        machine.says(**fields)
    return change


def _no_unit_file(machine: Machine) -> None:
    machine.loop(main=False)
    (machine.home / UNIT).unlink()
    machine.says(LoadState="not-found", FragmentPath="")


def _two_main_processes_named(machine: Machine) -> None:
    pid = machine.loop(main=True).pid
    machine.says(MainPID=f"{pid}\n{pid}")


def _no_second_lookup(machine: Machine) -> None:
    """The stop looks once before the proof does; a lookup that then fails must not read as no loop."""
    machine.loop(main=False)
    machine.tool("pgrep", f'#!/bin/sh\nmkdir "{machine.manager}/looked" 2>/dev/null || exit 3\nexec /usr/bin/pgrep "$@"\n')


UNPROVEN = {
    "a bare loop alone": _a_bare_loop_alone,
    "a bare loop beside the unit's own": _a_bare_loop_beside_the_units_own,
    "a main process that is no Worker loop": _the_main_process_is_no_worker_loop,
    "no unit file": _no_unit_file,
    "a unit that install-service wrote": _unit(BODY),
    "a unit of another update": _unit("# dgxm-update-token=u-333333333333-0123456789abcdef\n" + BODY),
    "a unit with the token below the first line": _unit(BODY + HEAD),
    "a unit changed on disk and not read again": _manager(NeedDaemonReload="yes"),
    "a unit read from another file": _manager(FragmentPath="/run/user/1/systemd/user/dgxm-worker.service"),
    "a drop-in that can replace the command": _manager(DropInPaths="/run/user/1/systemd/user/dgxm-worker.service.d/a.conf"),
    "a manager that does not say whether the file changed": _manager(NeedDaemonReload=""),
    "a manager that names the main process twice": _two_main_processes_named,
    "a lookup that fails": _no_second_lookup,
}


@pytest.mark.parametrize("recorded", [False, True], ids=["no-record", "ended-process"])
@pytest.mark.parametrize("why", UNPROVEN)
def test_nothing_is_stopped_that_the_unit_does_not_prove(machine: Machine, capsys, why: str, recorded: bool):
    if recorded:
        machine.record_of_an_ended_process()
    UNPROVEN[why](machine)
    assert lifecycle.down_if_generation(machine.config, GENERATION) is not True
    assert "localhost: down" not in capsys.readouterr().out
    assert not machine.stopped()
    assert all(loop.poll() is None for loop in machine.loops)


@pytest.mark.parametrize("ended", [False, True], ids=["running", "ended"])
@pytest.mark.parametrize("record", ["damaged", "empty", "link", "no process", "another update's", "earlier boot"])
def test_any_other_record_that_does_not_match_refuses_whatever_the_unit_says(
        machine: Machine, record: str, ended: bool):
    loop = machine.loop(main=True)
    path = machine.home / MARKER
    named = subprocess.Popen(["sleep", "60"]) if ended else loop
    if record == "another update's":
        machine.record(generation="u-333333333333-0123456789abcdef", pid=named.pid)
    elif record == "earlier boot":
        machine.record(boot="00000000-0000-0000-0000-000000000000", pid=named.pid)
    elif record == "no process":  # a start that was refused, so no Worker of this update can be here
        machine.record()
    elif record == "link":
        path.symlink_to(machine.home / "nothing-here")
    else:
        path.write_text("" if record == "empty" else "x\n", encoding="utf-8")
    if ended:
        named.kill()
        named.wait()
    before = path.lstat()
    # A refused start asks first, and must leave the record as it is for the stop to refuse by.
    assert update_worker_lifecycle._refused_start(lambda: machine.config, GENERATION) == 75
    assert lifecycle.down_if_generation(machine.config, GENERATION) is None
    assert not machine.stopped() and loop.poll() is None
    assert (path.lstat().st_ino, path.lstat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_a_worker_that_restarted_by_itself_is_stopped_under_both_locks(machine: Machine, capsys):
    """While the stop runs, the unit's ExecStartPre is refused, so its manager cannot start another loop."""
    loop = machine.restarts_by_itself()
    prestart = shlex.join(lifecycle_generation.generation_prestart_argv())
    (machine.manager / "after-stop").write_text(f"{prestart} > said\necho $? > prestart-exit\n", encoding="utf-8")
    assert lifecycle.down_if_generation(machine.config, GENERATION) is True, capsys.readouterr().out
    assert machine.stopped() and loop.wait(timeout=10) != 0
    assert (machine.manager / "prestart-exit").read_text() == "75\n"


@pytest.mark.parametrize("beside", [True, False], ids=["second-loop", "alone"])
@pytest.mark.parametrize("readable", [True, False], ids=["read", "not-readable"])
def test_a_recorded_process_that_lives_or_cannot_be_read_is_not_taken_for_ended(
        machine: Machine, beside: bool, readable: bool):
    """Without its loop's command line, or beside a second loop, the record does not match; the unit would hold."""
    named = subprocess.Popen(["sleep", "60"])
    machine.loops.append(named)
    machine.record(pid=named.pid)
    if beside:
        machine.loop(main=True)
    if not readable:
        machine.tool("cat", '#!/bin/sh\ncase "$1" in /proc/[0-9]*/stat) exit 1;; esac\nexec /usr/bin/cat "$@"\n')
    assert lifecycle.down_if_generation(machine.config, GENERATION) is None
    assert not machine.stopped() and all(loop.poll() is None for loop in machine.loops)


def test_a_process_number_that_another_process_has_now_counts_as_ended(machine: Machine):
    other = subprocess.Popen(["sleep", "60"])
    machine.loops.append(other)
    machine.record(pid=other.pid)
    path = machine.home / MARKER
    path.write_text(path.read_text().rsplit(":", 1)[0] + ":1\n", encoding="utf-8")
    assert lifecycle.down_if_generation(machine.config, GENERATION) is True
    assert machine.stopped() and other.poll() is None and not path.exists()


@pytest.mark.parametrize("recorded", [False, True], ids=["no-record", "ended-process"])
def test_a_worker_that_waits_for_its_restart_is_stopped_with_no_signal(machine: Machine, recorded: bool):
    if recorded:
        machine.record_of_an_ended_process()
    machine.tool("pkill", f'#!/bin/sh\necho "$*" >> "{machine.manager}/signals"\nexit 1\n')
    assert lifecycle.down_if_generation(machine.config, GENERATION) is True
    assert machine.stopped() and not (machine.manager / "signals").exists()


@pytest.mark.parametrize("restarted", [True, False], ids=["restarted", "waits-for-its-restart"])
def test_a_killed_worker_that_is_still_ending_is_waited_for(machine: Machine, restarted: bool):
    """Killed for lack of memory, it stays in the process list until that memory is free."""
    first = machine.loop(main=True)
    machine.record(pid=first.pid)
    first.kill()
    machine.says(MainPID="0")
    if restarted:
        machine.loop(main=True)
    reaped = threading.Timer(1, first.wait)
    reaped.start()
    assert lifecycle.down_if_generation(machine.config, GENERATION) is True
    reaped.join()
    assert machine.stopped()


def test_a_process_that_does_not_come_to_its_end_refuses_after_the_one_look(
        machine: Machine, capsys, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(lifecycle_unit_proof, "UNIT_LOOK_S", 1)
    stuck = machine.loop(main=True)
    machine.record(pid=stuck.pid)
    stuck.kill()  # and nobody waits for it, so its number stays taken
    machine.says(MainPID="0")
    assert lifecycle.down_if_generation(machine.config, GENERATION) is None
    assert "worker generation changed" in capsys.readouterr().out and not machine.stopped()
    guard = lifecycle_unit_proof.own_update_guard_shell(GENERATION, "loop", UNIT.name)
    assert guard.count("DGXM_LOOK_UNTIL=") == 1  # the ending process and the unit share one time


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-a-bare-loop"])
def test_a_refused_start_takes_a_worker_that_restarted_by_itself_as_the_stop_does(
        machine: Machine, capsys, monkeypatch: pytest.MonkeyPatch, beside: bool):
    """One host refuses its start while the Worker of an earlier one has already been started again."""
    monkeypatch.setattr(lifecycle_unit_proof, "UNIT_LOOK_S", 1)
    running = [machine.restarts_by_itself()]
    if beside:
        running.append(machine.loop(main=False))
    assert update_worker_lifecycle._refused_start(lambda: machine.config, GENERATION) == (75 if beside else 1)
    assert not (machine.home / MARKER).exists() and not machine.stopped()
    assert all(loop.poll() is None for loop in running)
    assert lifecycle.down_if_generation(machine.config, GENERATION) is (None if beside else True), capsys.readouterr().out


@pytest.mark.parametrize("fails", ["once", "always"])
def test_a_refused_start_whose_lookup_fails_is_unknown(machine: Machine, fails: str):
    loop = machine.restarts_by_itself()
    if fails == "always":  # and a record, which it must not touch either
        machine.record(generation="u-333333333333-0123456789abcdef", pid=loop.pid)
    seen = machine.manager / "pgrep-failed"
    machine.tool("pgrep", f'#!/bin/bash\n[ {fails} = once ] && [ -e "{seen}" ] || {{ touch "{seen}"; exit 3; }}\n'
                          'exec /usr/bin/pgrep "$@"\n')
    assert update_worker_lifecycle._refused_start(lambda: machine.config, GENERATION) == 75
    assert seen.exists() and (machine.home / MARKER).exists() is (fails == "always") and loop.poll() is None


def test_a_main_process_that_is_not_yet_the_loop_is_looked_at_again(machine: Machine):
    """Between ExecStartPre and the loop's own command line, the manager names a process that no lookup finds."""
    loop = machine.loop(main=True)
    machine.tool("pgrep", f'#!/bin/bash\n[ "$(wc -l < "{machine.manager}/looks")" -gt 2 ] || exit 1\nexec /usr/bin/pgrep "$@"\n')
    assert lifecycle.down_if_generation(machine.config, GENERATION) is True
    assert loop.wait(timeout=10) != 0


@pytest.mark.parametrize("when", ["before the stop", "after the stop"])
def test_a_loop_that_takes_the_place_of_the_proven_one_is_not_signalled(machine: Machine, capsys, when: str):
    """The unit's Worker ends, and one that somebody started by hand is there in its place."""
    loop = machine.loop(main=True)
    other = machine.home / "other.pid"
    start = (f'"{sys.executable}" -c "import time; time.sleep(60)" -m dgx_monarch.cli.worker_loop '
             f'--address {ADDRESS} > /dev/null 2>&1 &\necho $! > "{other}"\nsleep 0.5\n')
    if when == "before the stop":
        # The second question is the look right before the stop.
        (machine.manager / "on-look").write_text(
            f'[ "$1" = 2 ] || exit 0\nkill {loop.pid}\necho 0 > MainPID\n{start}', encoding="utf-8")
    else:
        (machine.manager / "after-stop").write_text(start, encoding="utf-8")
    try:
        assert lifecycle.down_if_generation(machine.config, GENERATION) is None
        assert "worker generation changed" in capsys.readouterr().out
        assert machine.stopped() is (when == "after the stop")
        assert Path(f"/proc/{int(other.read_text())}/cmdline").read_bytes()
    finally:
        os.kill(int(other.read_text()), 9)


def test_the_stop_asks_no_more_and_no_less_about_actors_than_with_a_record(machine: Machine):
    asked = []
    for recorded in (True, False):
        loop = machine.loop(main=True)
        if recorded:
            machine.record(pid=loop.pid)
        assert lifecycle.down_if_generation(machine.config, GENERATION) is True
        loop.wait(timeout=10)
        log = machine.home.parent / "reaper"
        asked.append(log.read_text())
        log.unlink()
    assert asked[0] == asked[1] and "--before-stop" in asked[0] and "--idle" not in asked[0]


@pytest.mark.parametrize("restarted", [True, False], ids=["restarted", "waits-for-its-restart"])
def test_a_failed_doctor_after_the_worker_ended_puts_the_old_release_back(
        machine: Machine, tmp_path: Path, restarted: bool):
    sha, source, deps = "2" * 40, "3" * 64, "4" * 64
    meta = ReleaseMetadata(sha, "9.9.9", "0.8.0", source, deps)
    slot = ReleaseSlot(GENERATION, tmp_path, tmp_path, meta, prior_metadata=meta, remote_activated=True)
    real = SystemUpdateOps(tmp_path, machine.config, release_manager=SimpleNamespace(slot=slot),
                           pin_transition=SimpleNamespace())
    done, ok = [], OperationResult(Certainty.SUCCEEDED)

    def doctor():
        if restarted:
            machine.restarts_by_itself()
        else:
            machine.record_of_an_ended_process()
        return OperationResult(Certainty.FAILED)

    def step(name):
        return lambda *_: done.append(name) or ok

    result = execute_verified_update(UpdateRequest(assume_yes=True), SimpleNamespace(
        resolve_target=lambda _ref: sha, repo_snapshot=lambda _sha: RepoSnapshot("1" * 40, True, True),
        activity_snapshot=lambda: ActivitySnapshot(False, False, 0, 0), recheck_dependencies=lambda: None,
        stage=lambda _sha: StagedRelease(sha, "9.9.9", "0.8.0", source, deps, True, True, True, True, 1, 1, 1),
        stop_workers=step("old stopped"), activate=step("switched"), start_target_workers=step("new started"),
        doctor=doctor, stop_started_workers=real.stop_started_workers, compensate=step("old release back"),
        start_prior_workers=step("old started"), cleanup_stage=step("stage removed")))
    assert result.code == "doctor_failed", result
    assert done == ["old stopped", "switched", "new started", "old release back", "old started", "stage removed"]
    assert machine.stopped() and all(loop.wait(timeout=10) != 0 for loop in machine.loops)
