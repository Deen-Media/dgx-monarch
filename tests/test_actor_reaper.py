"""The actor sweep: identity, orphan policy, the kill ladder, the doctor report,
`dgxm reap` and the liveness answer.

Most tests run against a synthetic /proc built in tmp_path plus a recording
signal sender. A few read the real /proc, run a bash script or start a child of
their own, and no real process but such a child is signalled. No GPU is touched,
and no pattern ever reaches a process argv: identification happens in Python
against procfs contents.
"""
from __future__ import annotations

import errno
import io
import json
import os
import signal
import types
from pathlib import Path

import pytest

from dgx_monarch import telemetry_pool, worker_proc_id
from dgx_monarch.cli import actor_ledger, actor_reaper
from dgx_monarch.cli import proc_identity as pi

UID = 4242
SELF_PID = 999
LOOP_ADDRESS = "tcp://192.0.2.2:26600"
ACTOR_ARGV = ("/venv/bin/python", "-m", "monarch._src.actor.bootstrap_main")
LOOP_ARGV = ("/venv/bin/python", "-m", "dgx_monarch.cli.worker_loop",
             "--address", LOOP_ADDRESS)
# An actor process carries both markers: ownership (planted by dgx-monarch on
# the loop boundary and on the local-mode driver, so every descendant inherits
# it) and the launcher's own bootstrap marker.
OWNED_ENV = ("DGXM_PYTHONPATH=/home/u/.local/share/dgx-monarch/src",
             "HYPERACTOR_MESH_BOOTSTRAP_MODE=1")
# What a live worker loop or a live ComfyUI driver shows in
# /proc/<pid>/environ: not one dgx-monarch name. Both plant their markers with
# `os.environ[...] = ...` at runtime, and that never reaches the exec-time copy
# of the stack procfs serves. Children exec'd afterwards do carry them, which is
# why the marker identifies a candidate and can never identify its owner.
SPAWNER_ENV = ("PATH=/usr/bin:/bin", "HOME=/home/u", "LANG=C.UTF-8")


def make_proc(
    root: Path,
    pid: int,
    *,
    ppid: int = 1,
    starttime: int = 1000,
    session: int = 0,
    state: str = "S",
    uid: int = UID,
    argv: tuple[str, ...] = ACTOR_ARGV,
    env: tuple[str, ...] | None = OWNED_ENV,
    driver: str | None = None,
    comm: str = "py thon (x)",
    anon_gib: float = 0.0,
    file_gib: float = 0.0,
    sockets: tuple[int, ...] = (),
) -> None:
    """One synthetic ``/proc/<pid>`` directory.

    ``env=None`` writes no environ file, which reads like an environ the kernel
    refuses: the open fails, and ``proc_identity`` treats every failed open
    alike.
    """
    directory = root / str(pid)
    (directory / "fd").mkdir(parents=True, exist_ok=True)
    if driver is not None:
        env = (*(env or ()), f"DGXM_DRIVER={driver}")
    # stat fields after the last ')': state, ppid, pgrp, session, then the rest.
    fillers = " ".join(["0", str(session), *["0"] * 15])
    (directory / "stat").write_text(
        f"{pid} ({comm}) {state} {ppid} {fillers} {starttime}\n")
    (directory / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    if env is not None:
        (directory / "environ").write_bytes(b"\0".join(e.encode() for e in env) + b"\0")
    # A real kernel always writes Threads:; a lone zombie reads 1, as any process does.
    (directory / "status").write_text(
        f"Name:\tpython\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\nThreads:\t1\n")
    pages = int((anon_gib + file_gib) * 2**30 / pi._PAGE_SIZE)
    (directory / "statm").write_text(f"{pages} {pages} 0 0 0 0 0\n")
    anon_kb, file_kb = int(anon_gib * 2**20), int(file_gib * 2**20)
    (directory / "smaps").write_text(
        f"7f0000000000-7f0000001000 rw-p 00000000 00:00 0\nRss:{anon_kb:>20} kB\n"
        f"7f1000000000-7f1000001000 r--p 00000000 08:01 4242 /lib/model.safetensors\n"
        f"Rss:{file_kb:>20} kB\n")
    (directory / "smaps_rollup").write_text(
        f"00000000-ffffffff ---p 00000000 00:00 0 [rollup]\n"
        f"Rss:{anon_kb + file_kb:>20} kB\nAnonymous:{anon_kb:>15} kB\n")
    for index, inode in enumerate(sockets):
        link = directory / "fd" / str(index)
        if not link.is_symlink():
            link.symlink_to(f"socket:[{inode}]")


def make_proc_root(tmp_path: Path, *, boot: str = "boot-abc", established=()) -> Path:
    root = tmp_path / "proc"
    (root / "sys/kernel/random").mkdir(parents=True, exist_ok=True)
    (root / "net").mkdir(parents=True, exist_ok=True)
    (root / "sys/kernel/random/boot_id").write_text(f"{boot}\n")
    (root / "uptime").write_text("100000.00 900000.00\n")
    header = "  sl  local_address rem_address   st tx_queue rx:tm retrnsmt uid timeout inode\n"
    rows = "".join(
        f"  {index}: 0100007F:1F90 0100007F:8080 01 00000000:00000000 "
        f"00:00000000 00000000 {UID} 0 {inode} 1 ffff 20 0 0 10 0\n"
        for index, inode in enumerate(established))
    (root / "net/tcp").write_text(header + rows)
    (root / "net/tcp6").write_text(header)
    return root


def write_ledger(tmp_path: Path, rows: list[dict], *, boot: str = "boot-abc",
                 loop: dict | None = None, written_at: float = 0.0) -> str:
    path = tmp_path / "actor-procs.json"
    path.write_text(json.dumps({
        "version": 1, "boot_id": boot, "written_at": written_at,
        "loop": loop, "actors": rows,
    }))
    return str(path)


class Killer:
    """Records signals. SIGKILL always kills; SIGTERM kills only ``dies_on_term``."""

    def __init__(self, root: Path, dies_on_term: tuple[int, ...] = ()):
        self.root = root
        self.dies_on_term = dies_on_term
        self.calls: list[tuple[int, int]] = []

    def __call__(self, pid: int, sig: int) -> None:
        self.calls.append((pid, sig))
        if sig == signal.SIGKILL or (sig == signal.SIGTERM and pid in self.dies_on_term):
            for name in ("stat", "cmdline", "environ", "status", "smaps", "smaps_rollup"):
                target = self.root / str(pid) / name
                if target.exists():
                    target.unlink()


def sweep(root: Path, **kwargs):
    kwargs.setdefault("killer", Killer(root))
    return actor_reaper.run_sweep(
        proc_root=str(root), uid=UID, self_pid=SELF_PID,
        loop_addresses=(LOOP_ADDRESS,), sleep=lambda _s: None,
        term_wait_s=1.0, kill_wait_s=0.5, **kwargs)


def scan(root: Path, **kwargs):
    return actor_reaper.scan(
        proc_root=str(root), uid=UID, self_pid=SELF_PID,
        loop_addresses=(LOOP_ADDRESS,), **kwargs)


def liveness(root: Path, **kwargs):
    return actor_reaper.liveness(
        proc_root=str(root), uid=UID, self_pid=SELF_PID,
        loop_addresses=(LOOP_ADDRESS,), **kwargs)


def test_stat_parses_field_22_when_comm_contains_spaces_and_parens(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, comm="py thon (x)", ppid=7, starttime=4560123)
    assert pi.read_stat(100, str(root)) == (7, 4560123)


def test_marked_owned_actor_is_a_candidate(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, anon_gib=49.0)
    found = scan(root)
    assert [proc.pid for proc in found] == [100]
    assert found[0].gib == 49.0


def test_plain_python_holding_60_gib_is_not_a_candidate(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, argv=("python", "train.py"), env=(), anon_gib=60.0)
    assert scan(root) == []


def test_another_users_actor_is_never_a_candidate(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, uid=UID + 1)
    assert scan(root) == []


def test_unrelated_monarch_app_needs_no_marker_to_be_seen(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, env=("HYPERACTOR_MESH_BOOTSTRAP_MODE=1",))
    assert scan(root) == []
    assert [proc.pid for proc in scan(root, require_marker=False)] == [100]


def test_rewritten_argv0_is_still_identified(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, argv=("env", "-m", "monarch._src.actor.bootstrap_main"))
    assert [proc.pid for proc in scan(root)] == [100]


def test_process_that_only_mentions_the_module_is_not_a_candidate(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, argv=(
        "python", "-c", "print('monarch._src.actor.bootstrap_main')"), env=())
    assert scan(root) == []


def test_self_and_ancestors_and_the_loop_are_excluded(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 500, argv=("bash", "-s"))  # it carries the actor marker: only the ancestry spares it
    make_proc(root, SELF_PID, ppid=500, argv=(
        "python", "-m", "dgx_monarch.cli.actor_reaper", "--sweep"))
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=500)
    make_proc(root, 100, ppid=300, starttime=900)
    plan = scan(root)
    assert [proc.pid for proc in plan] == [100]


def test_reparented_actor_is_an_orphan(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1)
    assert scan(root)[0].provenance == actor_reaper.ORPHAN


def test_actor_reparented_to_a_subreaper_is_still_an_orphan(tmp_path):
    """The docs/TROUBLESHOOTING.md #51 leak: the loop died and systemd --user
    adopted the actor.

    A subreaper is a live parent that started long before its charge, so no
    ordering rule catches it. The session does: it is inherited at fork and only
    a process's own setsid changes it, so a parent in another session did not
    spawn an actor that never called setsid.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 2797, argv=("/lib/systemd/systemd", "--user"), env=(),
              session=2797, starttime=10)
    make_proc(root, 100, ppid=2797, session=4000)
    assert scan(root)[0].provenance == actor_reaper.ORPHAN


def test_live_loop_child_is_not_an_orphan(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=500)
    make_proc(root, 100, ppid=300, starttime=900)
    assert scan(root)[0].provenance == actor_reaper.LOOP_CHILD


def test_actor_older_than_its_parent_loop_is_an_orphan(tmp_path):
    """A restarted loop (or a recycled pid) cannot have spawned an older proc."""
    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=900)
    make_proc(root, 100, ppid=300, starttime=500)
    assert scan(root)[0].provenance == actor_reaper.ORPHAN


def test_actor_under_a_live_driver_is_held_not_orphaned(tmp_path):
    """Local mode: the actor is a child of ComfyUI, which is still running.

    The driver's own environ carries no dgx-monarch name (see SPAWNER_ENV), so
    ownership is read off the child: the driver planted its `(pid, starttime)`
    in the environment this process inherited.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    make_proc(root, 100, ppid=200, starttime=900, driver="200:100")
    assert scan(root)[0].provenance == actor_reaper.HELD


def test_a_live_local_mode_fleet_is_never_swept_and_never_warned_about(tmp_path):
    """A live ComfyUI with two fat ranks under it is a healthy single-box fleet.

    It must survive `dgxm reap` (which runs with grace 0 and no cluster.toml)
    and must not put doctor into a permanent WARN. The ranks hold no ESTABLISHED
    TCP socket here on purpose: a local transport is not required to be TCP, so
    an attachment count is not evidence about a held process.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    for rank, pid in enumerate((601, 602)):
        make_proc(root, pid, ppid=200, starttime=900 + rank, anon_gib=25.0,
                  driver="200:100")
    killer = Killer(root)
    assert sweep(root, killer=killer)["pids"] == []
    assert killer.calls == []
    report = actor_reaper.orphan_report(proc_root=str(root), uid=UID, self_pid=SELF_PID)
    assert report.orphans == () and report.tracked == 2


def test_a_dead_driver_marker_is_positive_proof_of_an_orphan(tmp_path):
    """Same fleet after ComfyUI exits: the marker names a pid that is gone."""
    root = make_proc_root(tmp_path)
    make_proc(root, 2797, argv=("/lib/systemd/systemd", "--user"), env=(),
              session=2797, starttime=10)
    make_proc(root, 100, ppid=2797, session=4000, starttime=900,
              anon_gib=49.0, driver="200:100")
    assert scan(root)[0].provenance == actor_reaper.ORPHAN
    assert sweep(root, killer=Killer(root, dies_on_term=(100,)))["reaped"] == 1


def test_a_recycled_driver_pid_does_not_hold_an_orphan(tmp_path):
    """The owner pair is checked on `(pid, starttime)`, never on the pid."""
    root = make_proc_root(tmp_path)
    make_proc(root, 200, argv=("python", "other.py"), env=SPAWNER_ENV, starttime=7777)
    make_proc(root, 100, ppid=200, starttime=900, driver="200:100")
    assert scan(root)[0].provenance == actor_reaper.ORPHAN


HOST_SPACE, CONTAINER_SPACE = "pid:[4026531836]", "pid:[4026532999]"


def in_space(root: Path, space: str) -> None:
    """Make the synthetic table that of a reader in this process namespace."""
    (root / "self/ns").mkdir(parents=True, exist_ok=True)
    (root / "self/ns/pid").symlink_to(space)


def planted(monkeypatch, driver: str, space: str, *, boot: str = "boot-abc") -> tuple[str, ...]:
    """The environment a driver in this process namespace gives its actors, by its own code."""
    from dgx_monarch import client_lease

    marker: dict[str, str] = {}
    with monkeypatch.context() as patch:
        patch.setattr(pi, "driver_identity", lambda *_args, **_kwargs: driver)
        patch.setattr(pi, "boot_id", lambda *_args: boot)
        patch.setattr(os, "readlink", lambda _path: space)
        client_lease.plant_driver_marker(marker)
    return (*OWNED_ENV, *(f"{name}={value}" for name, value in marker.items()))


def numbered(root: Path, pid: int, inside: int) -> None:
    """What the kernel lists for a process that has another number in its own namespace."""
    with (root / str(pid) / "status").open("a") as handle:
        handle.write(f"NSpid:\t{pid}\t{inside}\n")


@pytest.mark.parametrize("case", ["listed", "listed_own_session", "not_listed", "driver_of_1_4_0"])
def test_a_running_comfyui_in_a_container_keeps_its_actors_from_the_hosts_sweep(monkeypatch, tmp_path, case):
    """Its marker holds the pid it has inside the container, which the host's table lacks.

    The boot id is the host's own, so nothing but the process namespace tells the
    two tables apart. The host still sees the live parent, and the kernel lists
    the number that parent has inside; without that list the marker says nothing
    here, and the live parent holds its actors.
    """
    root = make_proc_root(tmp_path)
    in_space(root, HOST_SPACE)
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100, session=200)
    if case != "not_listed":
        numbered(root, 200, 7)
    env = ((*OWNED_ENV, "DGXM_DRIVER=7:100") if case == "driver_of_1_4_0"
           else planted(monkeypatch, "7:100", CONTAINER_SPACE))
    for rank, pid in enumerate((601, 602)):
        make_proc(root, pid, ppid=200, starttime=900 + rank, anon_gib=25.0, env=env,
                  session=pid if case == "listed_own_session" else 200)
    assert {proc.provenance for proc in scan(root)} == {actor_reaper.HELD}
    killer = Killer(root)
    assert sweep(root, killer=killer)["pids"] == [] and killer.calls == []
    report = actor_reaper.orphan_report(proc_root=str(root), uid=UID, self_pid=SELF_PID)
    assert report.orphans == () and report.tracked == 2


def test_an_actor_whose_container_driver_is_gone_is_held_until_something_else_shows_it(monkeypatch, tmp_path):
    """The host cannot look that driver up. A parent in the actor's own session says nothing
    more; one in another session adopted it, which shows its spawner gone in any namespace."""
    root = make_proc_root(tmp_path)
    in_space(root, HOST_SPACE)
    env = planted(monkeypatch, "7:100", CONTAINER_SPACE)
    make_proc(root, 150, argv=("/sbin/docker-init",), env=SPAWNER_ENV, starttime=50, session=150)
    numbered(root, 150, 1)
    make_proc(root, 100, ppid=150, starttime=900, env=env, session=150)
    make_proc(root, 101, ppid=150, starttime=901, env=env, session=140)
    assert {proc.pid: proc.provenance for proc in scan(root)} == {
        100: actor_reaper.HELD, 101: actor_reaper.ORPHAN}


def test_in_a_container_process_one_can_be_the_driver_or_the_worker_loop(monkeypatch, tmp_path):
    """Its first process takes in orphans as init does, but it may also be what started the
    actor: a container that runs ComfyUI, or the Worker loop, with nothing in front of it."""
    root = make_proc_root(tmp_path / "driver")
    in_space(root, CONTAINER_SPACE)
    make_proc(root, 1, ppid=0, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    make_proc(root, 100, ppid=1, starttime=900, env=planted(monkeypatch, "1:100", CONTAINER_SPACE))
    # Taken in: its driver is gone.
    make_proc(root, 101, ppid=1, starttime=901, env=planted(monkeypatch, "50:90", CONTAINER_SPACE))
    assert {proc.pid: proc.provenance for proc in scan(root)} == {
        100: actor_reaper.HELD, 101: actor_reaper.ORPHAN}
    killer = Killer(root, dies_on_term=(101,))
    assert sweep(root, killer=killer)["pids"] == [101]
    assert killer.calls == [(101, signal.SIGTERM)]

    root = make_proc_root(tmp_path / "loop")
    in_space(root, CONTAINER_SPACE)
    make_proc(root, 1, ppid=0, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 100, ppid=1, starttime=900)
    assert scan(root)[0].provenance == actor_reaper.LOOP_CHILD


def test_a_marker_from_another_box_never_makes_a_live_loops_child_an_orphan(monkeypatch, tmp_path):
    """The driver runs on another host, so its pid names nothing here, dead or alive.

    The child of a live loop on an address this config does not name is another
    fleet's and stays. Once that loop is gone and the user manager has the
    actor, the other session shows it, and the sweep takes it as before.
    """
    root = make_proc_root(tmp_path)
    in_space(root, HOST_SPACE)
    env = planted(monkeypatch, "777:150", HOST_SPACE, boot="boot-other")
    make_proc(root, 2797, argv=("/lib/systemd/systemd", "--user"), env=(), session=2797, starttime=10)
    make_proc(root, 300, ppid=2797, argv=(*LOOP_ARGV[:-1], "tcp://192.0.2.9:26600"), env=SPAWNER_ENV,
              starttime=100, session=300)
    make_proc(root, 100, ppid=300, starttime=900, env=env, session=300)
    make_proc(root, 101, ppid=2797, starttime=901, env=env, session=290)
    assert {proc.pid: proc.provenance for proc in scan(root)} == {
        100: actor_reaper.HELD, 101: actor_reaper.ORPHAN}


def test_driver_identity_is_empty_rather_than_a_zero_start_time(tmp_path):
    """A pair carrying start time 0 matches no live process.

    A live driver would then read as dead and its own fleet would become a sweep
    target. An empty answer makes the planter skip the marker instead, which
    leaves the candidate on the `held` default every unresolvable case gets.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    assert pi.driver_identity(200, str(root)) == "200:100"
    assert pi.driver_identity(4242, str(root)) == ""


def test_a_ledger_row_naming_no_loop_never_overrides_a_held_verdict(tmp_path):
    """`loop_pid: 0` means "no recorded owner", not "the owner is dead".

    `/proc/0` reads as dead for everybody, so testing it unguarded turns every
    truncated row into a kill order against a process the live evidence held.
    The ledger writer already guards the identical test.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    make_proc(root, 100, ppid=200, starttime=900, driver="200:100", anon_gib=49.0)
    ledger = write_ledger(tmp_path, [{
        "pid": 100, "starttime": 900, "address": LOOP_ADDRESS,
        "loop_pid": 0, "loop_starttime": 0, "orphan_since": None,
    }])
    assert scan(root, ledger_file=ledger)[0].provenance == actor_reaper.HELD
    killer = Killer(root)
    assert sweep(root, killer=killer, ledger_file=ledger)["pids"] == []
    assert killer.calls == []


def test_an_unattributable_candidate_is_reported_by_nobody_and_signalled_by_nobody(
        tmp_path):
    """A driver older than this code plants no `DGXM_DRIVER` marker.

    With a live parent in the same session, nothing in procfs then says whether
    that parent spawned this process or adopted it, and the safe answer is
    `held`: killing a live render is worse than the leak.
    docs/TROUBLESHOOTING.md #51 gives the operator's remedy for an old orphan.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    make_proc(root, 100, ppid=200, starttime=900, anon_gib=49.0)
    assert scan(root)[0].provenance == actor_reaper.HELD
    killer = Killer(root)
    assert sweep(root, killer=killer)["pids"] == []
    assert killer.calls == []
    report = actor_reaper.orphan_report(proc_root=str(root), uid=UID, self_pid=SELF_PID)
    assert report.orphans == ()


def test_ledger_row_with_a_dead_loop_marks_an_orphan(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 500, argv=("bash",), env=SPAWNER_ENV)
    make_proc(root, 100, ppid=500, starttime=900)
    ledger = write_ledger(tmp_path, [{
        "pid": 100, "starttime": 900, "address": LOOP_ADDRESS,
        "loop_pid": 300, "loop_starttime": 500, "orphan_since": None,
    }])
    assert scan(root, ledger_file=ledger)[0].provenance == actor_reaper.ORPHAN


def test_foreign_boot_ledger_is_ignored_whole(tmp_path):
    root = make_proc_root(tmp_path, boot="boot-abc")
    make_proc(root, 100, env=("HYPERACTOR_MESH_BOOTSTRAP_MODE=1",))
    ledger = write_ledger(tmp_path, [{
        "pid": 100, "starttime": 1000, "address": LOOP_ADDRESS,
        "loop_pid": 0, "loop_starttime": 0, "orphan_since": None,
    }], boot="boot-from-last-week")
    assert scan(root, ledger_file=ledger) == []


def test_a_damaged_ledger_reads_as_empty_and_never_raises(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1)
    path = tmp_path / "actor-procs.json"
    path.write_text('{"version": 1, "actors": [tru')
    assert [proc.pid for proc in scan(root, ledger_file=str(path))] == [100]


def test_established_socket_counts_but_listen_does_not(tmp_path):
    root = make_proc_root(tmp_path, established=(7001,))
    make_proc(root, 100, ppid=1, sockets=(7001,))
    make_proc(root, 101, ppid=1, sockets=(9999,), starttime=1001)
    counts = {proc.pid: proc.established for proc in scan(root)}
    assert counts == {100: 1, 101: 0}


def test_pool_gib_counts_only_giant_anonymous_mappings(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, anon_gib=49.0, file_gib=30.0)
    make_proc(root, 101, starttime=1001, anon_gib=2.0, file_gib=0.0)
    assert pi.pool_gib(100, str(root)) == 49.0
    assert pi.pool_gib(101, str(root)) == 0.0
    assert pi.rollup_rss_gib(100, str(root)) == 79.0


def test_pool_gib_sees_slab_residency_in_a_memfd_mapping(tmp_path):
    """A slab-resident actor holds its weights in a memfd and reports almost no
    Anonymous, which is why the row counts ``/memfd:`` mappings and prefilters
    on rollup Rss."""
    root = make_proc_root(tmp_path)
    make_proc(root, 100, anon_gib=0.1)
    (root / "100" / "smaps").write_text(
        "7f0000000000-7f0000001000 rw-s 00000000 00:05 8123 /memfd:dgxm-slab (deleted)\n"
        f"Rss:{50 * 2**20:>20} kB\n"
        "7f1000000000-7f1000001000 rw-p 00000000 00:00 0 [heap]\n"
        f"Rss:{9 * 2**20:>20} kB\n")
    (root / "100" / "smaps_rollup").write_text(
        f"Rss:{59 * 2**20:>20} kB\nAnonymous:{9 * 2**20:>15} kB\n")
    assert pi.pool_gib(100, str(root)) == 50.0


@pytest.mark.parametrize(("lazy_gib", "pool"), [(0, 6.0), (1, 5.0), (5, 0.0)])
def test_the_sweep_and_the_panel_give_one_figure_for_a_pool_given_back_in_part(tmp_path, monkeypatch, lazy_gib, pool):
    """A page given back stays in Rss until the kernel takes it. Neither figure may count it."""
    root = make_proc_root(tmp_path)
    make_proc(root, 100, anon_gib=6.0)
    smaps = root / "100" / "smaps"
    smaps.write_text("7f0000000000-7f0180000000 rw-p 00000000 00:00 0\n"
                     f"Rss:{6 * 2**20:>20} kB\nAnonymous:{6 * 2**20:>14} kB\nLazyFree:{lazy_gib * 2**20:>15} kB\n"
                     "7f1000000000-7f1000001000 r--p 00000000 103:02 77 /usr/lib/libc.so.6\n"
                     f"Rss:{4:>20} kB\nLazyFree:{0:>15} kB\n")
    text = smaps.read_text()
    assert pi.pool_gib(100, str(root)) == pool
    monkeypatch.setattr(telemetry_pool, "process_owner", lambda _pid: os.geteuid())
    monkeypatch.setattr(telemetry_pool.subprocess, "run",
                        lambda *_a, **_k: types.SimpleNamespace(stdout="100\n", returncode=0))
    monkeypatch.setattr("builtins.open", lambda *_a, **_k: io.StringIO(text))
    assert telemetry_pool.scan_retained_pool_kb(float("inf")) == pool * 2**20


def test_missing_smaps_yields_zero_and_never_raises(tmp_path):
    root = make_proc_root(tmp_path)
    assert pi.pool_gib(4242, str(root)) == 0.0
    assert pi.rollup_rss_gib(4242, str(root)) == 0.0


def test_sweep_targets_orphans_only_and_never_the_held_or_loop_children(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    make_proc(root, 100, ppid=1, starttime=900, anon_gib=49.0)
    make_proc(root, 101, ppid=300, starttime=901)
    make_proc(root, 102, ppid=200, starttime=902)
    killer = Killer(root, dies_on_term=(100,))
    result = sweep(root, killer=killer)
    assert result["pids"] == [100]
    assert result["reaped"] == 1 and result["left"] == 0
    assert {pid for pid, _sig in killer.calls} == {100}


def test_all_loop_children_adds_live_loop_children_but_not_driver_children(tmp_path):
    """`down` passes this only after it stops the loop. A live driver's procs
    stay untouched, which keeps the driver-side restart path safe."""
    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    make_proc(root, 101, ppid=300, starttime=901)
    make_proc(root, 102, ppid=200, starttime=902)
    killer = Killer(root, dies_on_term=(101,))
    result = sweep(root, killer=killer, all_loop_children=True)
    assert result["pids"] == [101]
    assert {pid for pid, _sig in killer.calls} == {101}


def _named(root: Path) -> str:
    from dgx_monarch.cli import actor_stop_accounting

    return actor_stop_accounting.identities(
        proc_root=str(root), ledger_file=str(root.parent / "none.json"), uid=UID, self_pid=SELF_PID,
        loop_addresses=(LOOP_ADDRESS,))


def test_actors_that_end_with_the_stop_are_counted_apart_from_the_swept_ones(tmp_path):
    """Two actors go with the unit and one outlives it: the sweep's own figures name only the third."""
    import shutil

    from dgx_monarch.cli import actor_stop_accounting as accounting

    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    for pid in (101, 103, 104):
        make_proc(root, pid, ppid=300, starttime=900)
    make_proc(root, 102, ppid=200, starttime=902)
    named = _named(root)
    assert named == "101:900,103:900,104:900"
    assert accounting.ended(named, proc_root=str(root)) == 0

    for pid in (300, 101, 103):
        shutil.rmtree(root / str(pid))
    # The number of one that ended now belongs to a later process.
    make_proc(root, 103, argv=("sleep", "9"), env=SPAWNER_ENV, starttime=5000)
    make_proc(root, 104, ppid=1, starttime=900)
    assert accounting.ended(named, proc_root=str(root)) == 2
    killer = Killer(root, dies_on_term=(104,))
    result = sweep(root, killer=killer, all_loop_children=True)
    assert (result["tracked"], result["reaped"], result["pids"]) == (2, 1, [104])
    assert killer.calls == [(104, signal.SIGTERM)]


def test_a_stop_with_no_actors_counts_none(tmp_path):
    from dgx_monarch.cli import actor_stop_accounting as accounting

    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    assert _named(root) == "-"
    assert accounting.ended("-", proc_root=str(root)) == 0


@pytest.mark.parametrize("fault", ["unidentified-process", "zombie-threads", "parent", "listing"])
def test_actors_before_a_stop_are_unknown_when_a_process_cannot_be_read(tmp_path, fault):
    """A short list would be a wrong count later, so nothing is listed at all."""
    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 101, ppid=300, starttime=900)
    if fault == "unidentified-process":
        make_proc(root, 400, argv=(), env=())
    elif fault == "zombie-threads":
        _zombie_leader(root, 400, argv=(), env=(), tasks=(400, 401))
    elif fault == "parent":
        make_proc(root, 104, ppid=301, starttime=900)
        (root / "301").mkdir()
        (root / "301" / "stat").write_text("unreadable")
    else:
        root = tmp_path / "no-such-proc"
    assert _named(root) == "unknown"


def test_a_parent_that_did_not_read_once_makes_the_actors_before_a_stop_unknown(tmp_path, monkeypatch):
    """The parent reads again right after the list was made, so only the list knows that it may be short."""
    root = make_proc_root(tmp_path)
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    make_proc(root, 300, ppid=200, argv=("python", "launcher.py"), env=SPAWNER_ENV, starttime=150)
    make_proc(root, 100, ppid=300, starttime=900, driver="200:100")
    _stat_reads(monkeypatch, {300: [None, None, pi.read_stat(300, str(root))]})
    assert _named(root) == "unknown"


def test_an_actor_that_is_still_exiting_counts_as_ended(tmp_path):
    """Its loop is gone and it frees its memory: the kernel keeps its row and empties what it says."""
    import shutil

    from dgx_monarch.cli import actor_stop_accounting as accounting

    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    for pid in (101, 103):
        make_proc(root, pid, ppid=300, starttime=900)
    named = _named(root)
    shutil.rmtree(root / "300")
    for name in ("cmdline", "environ"):
        (root / "101" / name).write_bytes(b"")
    assert accounting.ended(named, proc_root=str(root)) == 1


def test_actors_the_sweep_would_hold_under_a_worker_loop_are_named_too(tmp_path):
    """The unit is stopped by name, also while its loop still runs on the address the config had before.

    The actors of a live ComfyUI are held as well, and no stop of a Worker ends them.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=(*LOOP_ARGV[:-1], "tcp://192.0.2.9:26600"), env=SPAWNER_ENV, starttime=100)
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    driver = "200:100"
    make_proc(root, 101, ppid=300, starttime=900, driver=driver)
    make_proc(root, 102, ppid=200, starttime=902, driver=driver)
    held = {proc.pid for proc in scan(root) if proc.provenance == actor_reaper.HELD}
    assert held == {101, 102}
    assert _named(root) == "101:900"


def test_an_actor_that_starts_between_the_two_reads_makes_the_list_unknown(tmp_path, monkeypatch):
    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 101, ppid=300, starttime=900)
    real = actor_reaper.liveness

    def later(**kwargs):
        make_proc(root, 103, ppid=300, starttime=950)
        return real(**kwargs)

    monkeypatch.setattr(actor_reaper, "liveness", later)
    assert _named(root) == "unknown"


def _kernel_thread(root: Path, pid: int, *, flags: int, state: str = "I") -> None:
    """A row that says nothing of itself; ``flags`` is the ninth field of its stat."""
    make_proc(root, pid, ppid=2, argv=(), env=(), state=state, comm="kworker/0:1")
    for name in ("cmdline", "environ"):
        (root / str(pid) / name).write_bytes(b"")
    head, _, tail = (root / str(pid) / "stat").read_text().rpartition(")")
    fields = tail.split()
    fields[6] = str(flags)
    (root / str(pid) / "stat").write_text(f"{head}) {' '.join(fields)}\n")


def test_kernel_threads_do_not_make_a_count_unknown_for_an_account_that_is_root(tmp_path):
    """Root owns them all, and none has a command line: the kernel's own flag tells them apart."""
    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 101, ppid=300, starttime=900)
    for pid in (2, 40, 41):
        _kernel_thread(root, pid, flags=0x04208060)
    answer = liveness(root)
    assert (answer["unreadable"], answer["actors_marked"]) == (0, 1)
    assert _named(root) == "101:900"

    # In a container pid 2 is an ordinary process: one that names nothing stays unread.
    _kernel_thread(root, 2, flags=0x00400100, state="S")
    assert liveness(root)["unreadable"] == 1
    assert _named(root) == "unknown"


def test_the_reaper_command_names_the_actors_and_later_counts_those_that_ended(tmp_path, monkeypatch, capsys):
    """Both ends of the count, as the stop script calls them on the host."""
    import shutil

    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    for pid in (101, 103):
        make_proc(root, pid, ppid=300, starttime=900)
    answers = {name: getattr(actor_reaper, name) for name in ("scan", "liveness")}
    for name, real in answers.items():
        monkeypatch.setattr(actor_reaper, name, lambda _real=real, **kwargs: _real(
            **{**kwargs, "proc_root": str(root), "uid": UID, "self_pid": SELF_PID}))
    from dgx_monarch.cli import actor_stop_accounting as accounting

    real_ended = accounting.ended
    monkeypatch.setattr(accounting, "ended", lambda named: real_ended(named, proc_root=str(root)))
    assert actor_reaper.main(["--before-stop", "--loop-address", LOOP_ADDRESS]) == 0
    named = capsys.readouterr().out.strip()
    assert named == "101:900,103:900"

    shutil.rmtree(root / "101")
    swept: list[str] = []

    def no_sweep(**_kwargs):
        swept.append(capsys.readouterr().out)
        return {"tracked": 0, "gib": 0.0, "pids": [], "reaped": 0, "killed": 0, "left": 0}

    monkeypatch.setattr(actor_reaper, "run_sweep", no_sweep)
    assert actor_reaper.main(["--sweep", "--loop-address", LOOP_ADDRESS, "--ended-with-stop", named]) == 0
    # Counted before the sweep signals anything, or its own kills would count too.
    assert swept == ["STOP_ACTORS ended=1\n"]


@pytest.mark.parametrize("form", ["unit", "nohup"])
def test_the_real_stop_script_names_the_actors_first_and_counts_them_after_the_stop(
    tmp_path, monkeypatch, capsys, form,
):
    """The whole stop in bash, with stand-ins that only write down what they were called with."""
    import subprocess

    from dgx_monarch.cli import lifecycle
    from dgx_monarch.config import ClusterConfig, HostConfig

    home, tools, calls = tmp_path / "home", tmp_path / "bin", tmp_path / "calls"
    state = home / ".local/state/dgx-monarch"
    state.mkdir(parents=True)
    for directory in (home, home / ".local", home / ".local/state", state):
        directory.chmod(0o700)
    tools.mkdir()
    unit = home / ".config/systemd/user/dgxm-worker.service"
    unit.parent.mkdir(parents=True)
    if form == "unit":
        unit.write_text("# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    bodies = {
        "python": 'case " $* " in\n'
                  '  *" --before-stop "*) echo before >> "$CALLS"; echo 101:900,103:900; exit 0;;\n'
                  '  *" --sweep "*) echo "sweep $*" >> "$CALLS"\n'
                  '    echo "STOP_ACTORS ended=2"\n'
                  '    echo "ACTOR_SWEEP reaped=0 killed=0 left=0 tracked=0 gib=0.0 pids=-"; exit 0;;\n'
                  'esac\nexec /usr/bin/python3 "$@"\n',
        "systemctl": 'case " $* " in *" stop "*) echo stop >> "$CALLS";; *" is-active "*) echo inactive; exit 3;;\n'
                     f'  *" show "*) printf "LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n";; esac\n',
        "pgrep": "exit 1\n", "pkill": 'echo signal >> "$CALLS"\nexit 1\n',
    }
    for name, body in bodies.items():
        (tools / name).write_text("#!/bin/sh\n" + body)
        (tools / name).chmod(0o700)
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "locked_script", lambda _python, script, **_kwargs: script)
    monkeypatch.setattr(lifecycle, "run_on_host", lambda _c, _h, script, timeout=60: subprocess.run(
        ["bash", "-s"], input=script, capture_output=True, text=True, timeout=timeout,
        env={"HOME": str(home), "PATH": f"{tools}:/usr/bin:/bin", "CALLS": str(calls)}))
    host = HostConfig("worker", LOOP_ADDRESS)
    down = lifecycle.down(ClusterConfig(hosts=(host,), python_bin=str(tools / "python")))
    said = capsys.readouterr().out
    assert down is True, said

    done = calls.read_text().splitlines()
    assert [line.split()[0] for line in done] == (
        ["before", "stop", "signal", "sweep"] if form == "unit" else ["before", "signal", "sweep"])
    assert "--ended-with-stop 101:900,103:900" in done[-1]
    assert "2 actor process(es) ended with the Worker service" in said


def test_an_actor_whose_end_cannot_be_read_is_never_counted_as_ended(tmp_path):
    from dgx_monarch.cli import actor_stop_accounting as accounting

    root = make_proc_root(tmp_path)
    (root / "101").mkdir()
    assert accounting.ended("101:900", proc_root=str(root)) is None
    for named in ("unknown", "101", "101:900,", "101:900 ; true"):
        assert accounting.ended(named, proc_root=str(root)) is None


@pytest.mark.parametrize(("package", "said"), [
    ("counts", ["2 actor process(es) ended with the Worker service"]),
    ("none", []),
    ("cannot-read", ["how many actors ended with the Worker service is unknown"]),
    ("hangs", ["how many actors ended with the Worker service is unknown"]),
    ("older", []),
])
def test_a_stop_reports_what_ended_with_it_and_an_older_package_still_sweeps(
    monkeypatch, tmp_path, capsys, package, said,
):
    """The host's Python is a stand-in that answers as each package would; the script is the real one."""
    import subprocess

    from dgx_monarch.cli import actor_sweep, lifecycle
    from dgx_monarch.config import ClusterConfig, HostConfig

    before = {"counts": "echo 101:900,103:900", "none": "echo -", "cannot-read": "echo unknown", "hangs": "sleep 30",
              "older": "echo 'unrecognized arguments: --before-stop' >&2; exit 2"}[package]
    stand_in = tmp_path / "python"
    stand_in.write_text(
        '#!/bin/sh\ncase " $* " in\n'
        f'  *" --before-stop "*) {before}; exit 0;;\n'
        '  *" --ended-with-stop 101:900,103:900 "*) echo "STOP_ACTORS ended=2";;\n'
        '  *" --ended-with-stop - "*) echo "STOP_ACTORS ended=0";;\n'
        '  *" --ended-with-stop unknown "*) echo "STOP_ACTORS ended=unknown";;\n'
        '  *" --ended-with-stop "*) exit 2;;\nesac\n'
        'echo "ACTOR_SWEEP reaped=0 killed=0 left=0 tracked=0 gib=0.0 pids=-"\n')
    stand_in.chmod(0o700)
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(actor_sweep, "BEFORE_STOP_TIMEOUT_S", 1)
    host = HostConfig("worker", LOOP_ADDRESS)
    config = ClusterConfig(hosts=(host,), python_bin=str(stand_in))
    script = actor_sweep.actors_before_stop_script(config, host) + "echo DONE_SYSTEMD\n" + actor_sweep.sweep_script(
        config, host, all_loop_children=True, before_stop=True)
    result = subprocess.run(["bash", "-s"], input=script, capture_output=True, text=True,
                            env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"})

    assert actor_sweep.report_result(host, result) is True, result.stderr
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(said) + 1 and "actor sweep reaped=0" in lines[-1]
    assert all(text in line for text, line in zip(said, lines, strict=False))


def test_kill_ladder_is_term_then_kill_only_for_survivors(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1, starttime=900)
    make_proc(root, 101, ppid=1, starttime=901)
    killer = Killer(root, dies_on_term=(100,))
    result = sweep(root, killer=killer)
    assert killer.calls[:2] == [(100, signal.SIGTERM), (101, signal.SIGTERM)]
    assert killer.calls[2:] == [(101, signal.SIGKILL)]
    assert result["killed"] == 1 and result["reaped"] == 2 and result["left"] == 0


def test_a_process_that_survives_sigkill_is_reported_left(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1)

    def stubborn(_pid: int, _sig: int) -> None:
        return None

    result = sweep(root, killer=stubborn)
    assert result["left"] == 1 and result["reaped"] == 0


def test_second_sweep_is_a_no_op_and_prunes_the_ledger(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1, starttime=900)
    ledger = write_ledger(tmp_path, [{
        "pid": 100, "starttime": 900, "address": LOOP_ADDRESS,
        "loop_pid": 0, "loop_starttime": 0, "orphan_since": None,
    }])
    first = sweep(root, killer=Killer(root, dies_on_term=(100,)), ledger_file=ledger)
    second = sweep(root, ledger_file=ledger)
    assert first["reaped"] == 1
    assert second == {"tracked": 0, "gib": 0.0, "pids": [], "reaped": 0,
                      "killed": 0, "left": 0}
    assert actor_ledger.read_ledger(ledger, proc_root=str(root))["actors"] == []


def test_a_recycled_pid_in_the_ledger_is_never_signalled(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=200, starttime=5000, argv=("python", "unrelated.py"), env=())
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    ledger = write_ledger(tmp_path, [{
        "pid": 100, "starttime": 900, "address": LOOP_ADDRESS,
        "loop_pid": 0, "loop_starttime": 0, "orphan_since": None,
    }])
    killer = Killer(root)
    assert sweep(root, killer=killer, ledger_file=ledger)["pids"] == []
    assert killer.calls == []


def test_grace_holds_off_a_young_orphan(tmp_path):
    root = make_proc_root(tmp_path)
    # Uptime is 100000 s, so a process started 99990 s after boot is 10 s old.
    make_proc(root, 100, ppid=1, starttime=int(99990 * os.sysconf("SC_CLK_TCK")))
    killer = Killer(root)
    assert sweep(root, killer=killer, grace_s=180.0)["pids"] == []
    assert sweep(root, killer=Killer(root, dies_on_term=(100,)), grace_s=5.0)["pids"] == [100]


def test_a_pid_recycled_between_the_scan_and_the_signal_is_never_signalled(
        tmp_path, monkeypatch):
    """The confirmation closes the scan-to-signal window.

    `scan` walks every pid and then reads smaps for each candidate before any
    signal. If the target exits in that window and the kernel reissues its pid
    to an unrelated process of ours, the stored verdict names somebody else, so
    identity, uid and marker are all re-read immediately before the signal.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1, starttime=900, anon_gib=49.0)
    stale = scan(root)
    assert [proc.pid for proc in stale] == [100]
    make_proc(root, 100, ppid=500, starttime=7777,
              argv=("python", "editor.py"), env=SPAWNER_ENV)
    monkeypatch.setattr(actor_reaper, "scan", lambda **_kwargs: stale)
    killer = Killer(root)
    sweep(root, killer=killer)
    assert killer.calls == []


def test_dry_run_signals_nothing_and_still_reports_the_plan(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1, anon_gib=49.0)
    killer = Killer(root)
    result = sweep(root, killer=killer, dry_run=True)
    assert result["pids"] == [100] and result["left"] == 1 and result["gib"] == 49.0
    assert killer.calls == []


def test_orphan_report_flags_the_fat_clientless_actor_only(tmp_path):
    root = make_proc_root(tmp_path, established=(7001,))
    make_proc(root, 100, ppid=1, starttime=900, anon_gib=49.1)
    make_proc(root, 101, ppid=1, starttime=901, anon_gib=5.0, sockets=(7001,))
    make_proc(root, 102, ppid=1, starttime=902, anon_gib=1.0)
    report = actor_reaper.orphan_report(
        proc_root=str(root), uid=UID, self_pid=SELF_PID)
    assert report.tracked == 3
    assert report.attached == 1
    assert [proc.pid for proc in report.orphans] == [100, 101]
    assert report.orphans[0].gib == 49.1


def test_a_loop_child_whose_driver_is_gone_is_reported_as_a_stray(tmp_path):
    """A failed bring-up's spawn that landed after its loop resumed ran on under the
    live loop after ComfyUI exited, and no row saw it (on the pair). Its driver marker
    names a process that is gone on this box; a live driver's child is not reported.
    A marker planted on another box or boot, or one with no boot, names nothing here."""
    from dgx_monarch.cli import stray_actors

    root = make_proc_root(tmp_path)  # boot "boot-abc"
    here = (*OWNED_ENV, "DGXM_DRIVER_BOOT=boot-abc")
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 400, argv=("/venv/bin/python", "main.py"), env=SPAWNER_ENV, starttime=200)
    make_proc(root, 100, ppid=300, starttime=900, env=here, driver="777:150")  # its driver is gone
    make_proc(root, 101, ppid=300, starttime=901, env=here, driver="400:200")  # its driver lives
    make_proc(root, 102, ppid=300, starttime=902)  # no marker: nothing to say
    make_proc(root, 103, ppid=300, starttime=903, driver="777:150",
              env=(*OWNED_ENV, "DGXM_DRIVER_BOOT=boot-other"))  # another box's driver
    make_proc(root, 104, ppid=300, starttime=904, driver="777:150")  # no boot: unknown
    found = stray_actors.strays(proc_root=str(root), uid=UID, self_pid=SELF_PID)
    assert [proc.pid for proc in found] == [100]
    # The sweep's own classes do not change: nothing here is selected for a signal.
    assert actor_reaper.orphan_report(proc_root=str(root), uid=UID, self_pid=SELF_PID).orphans == ()


def test_a_loop_child_of_a_driver_in_a_container_is_no_stray_on_the_host(monkeypatch, tmp_path):
    """The Workers run on the host and ComfyUI in a container on it: one boot, two process tables.

    The host's doctor said the live fleet's driver was gone and named a restart that ends it.
    The doctor of the table the marker came from still tells a driver that is gone."""
    from dgx_monarch.cli import stray_actors

    root = make_proc_root(tmp_path)
    in_space(root, HOST_SPACE)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 100, ppid=300, starttime=900, env=planted(monkeypatch, "7:100", CONTAINER_SPACE))
    make_proc(root, 101, ppid=300, starttime=901, env=planted(monkeypatch, "777:150", HOST_SPACE))
    found = stray_actors.strays(proc_root=str(root), uid=UID, self_pid=SELF_PID)
    assert [proc.pid for proc in found] == [101]


def test_attached_actor_under_a_live_loop_is_not_reported(tmp_path):
    root = make_proc_root(tmp_path, established=(7001,))
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 100, ppid=300, starttime=900, anon_gib=49.0, sockets=(7001,))
    report = actor_reaper.orphan_report(
        proc_root=str(root), uid=UID, self_pid=SELF_PID)
    assert report.orphans == () and report.tracked == 1 and report.attached == 1


def test_a_loop_child_holding_no_socket_at_all_is_still_not_reported(tmp_path):
    """The row reads provenance, never the socket count.

    A live loop child on the driver box can hold no TCP socket in this table
    (nothing requires the transport to be TCP), and its owner, the worker loop,
    is alive. Reporting it would print `no live owner` about a process whose
    owner is alive, and hand the operator a remedy that will not touch it: the
    sweep leaves live loop children alone unless `down` stopped the loop first.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 100, ppid=300, starttime=900, anon_gib=49.0)
    report = actor_reaper.orphan_report(
        proc_root=str(root), uid=UID, self_pid=SELF_PID)
    assert report.orphans == () and report.tracked == 1 and report.attached == 0


def test_an_orphan_whose_residency_is_spread_over_small_mappings_is_reported(tmp_path):
    """The symptom is a process total; the pool rule counts giant mappings.

    `pool_gib` counts a mapping only from 4 GiB up, so 50 GiB arriving as fifty
    1 GiB mappings pools to 0.0. Selecting on the pool would print `none` for
    the leaked process, so the row selects on the process total and prints the
    pool beside it as evidence.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1, starttime=900)
    (root / "100" / "smaps").write_text("".join(
        f"7f{index:010x}-7f{index + 1:010x} rw-p 00000000 00:00 0\n"
        f"Rss:{2**20:>20} kB\n" for index in range(50)))
    (root / "100" / "smaps_rollup").write_text(f"Rss:{50 * 2**20:>20} kB\n")
    proc = scan(root)[0]
    assert proc.rss_gib == 50.0 and proc.gib == 0.0
    report = actor_reaper.orphan_report(
        proc_root=str(root), uid=UID, self_pid=SELF_PID)
    assert [orphan.pid for orphan in report.orphans] == [100]


def test_dwell_text_degrades_to_age_without_a_tracker_row(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1, starttime=int(77680 * os.sysconf("SC_CLK_TCK")))
    proc = scan(root)[0]
    assert proc.dwell_text == "age 6h12m"
    assert proc.signal_text == "orphan, no client"


def test_summary_line_round_trips_including_the_empty_case():
    empty = {"reaped": 0, "killed": 0, "left": 0, "tracked": 0, "gib": 0.0, "pids": []}
    line = actor_reaper.format_summary(empty)
    assert line.endswith("pids=-")
    assert actor_reaper.parse_summary(f"noise\n{line}\n") == empty
    full = {"reaped": 2, "killed": 1, "left": 1, "tracked": 3, "gib": 50.3,
            "pids": [117707, 118322]}
    assert actor_reaper.parse_summary(actor_reaper.format_summary(full)) == full


def test_parse_summary_ignores_output_without_the_contract_line():
    assert actor_reaper.parse_summary("") is None
    assert actor_reaper.parse_summary("STARTED_NOHUP\n") is None
    with pytest.raises(ValueError, match="malformed"):
        actor_reaper.parse_summary("ACTOR_SWEEP reaped=x left=1\n")


def test_parse_summary_requires_one_exact_final_frame():
    line = actor_reaper.format_summary(
        {"reaped": 0, "killed": 0, "left": 0, "tracked": 0, "gib": 0.0, "pids": []}
    )
    with pytest.raises(ValueError, match="unique and final"):
        actor_reaper.parse_summary(f"{line}\n{line}\n")
    with pytest.raises(ValueError, match="unique and final"):
        actor_reaper.parse_summary(f"{line}\ntrailing output\n")
    with pytest.raises(ValueError, match="malformed"):
        actor_reaper.parse_summary(f"{line} extra=1\n")


def _summary(**fields):
    base = {"reaped": 1, "killed": 0, "left": 0, "tracked": 2, "gib": 49.1,
            "pids": [117707]}
    base.update(fields)
    return base


def test_reap_without_a_cluster_sweeps_this_box(monkeypatch, capsys):
    """A local-mode fleet has no configured hosts, so `down` and `up` iterate
    nothing and `dgxm reap` is its only sweep."""
    from dgx_monarch.cli import actor_sweep

    calls: list[dict] = []

    def fake_sweep(**kwargs):
        calls.append(kwargs)
        return _summary()

    monkeypatch.setattr(actor_reaper, "run_sweep", fake_sweep)
    assert actor_sweep.reap_command(None, grace_s=180.0) is True
    assert calls == [{"grace_s": 180.0, "dry_run": False}]
    assert "117707" in capsys.readouterr().out


@pytest.mark.parametrize(("dry_run", "expected"), [(True, True), (False, False)])
def test_reap_exit_contract_follows_survivors_except_on_a_dry_run(
        monkeypatch, capsys, dry_run, expected):
    from dgx_monarch.cli import actor_sweep

    monkeypatch.setattr(
        actor_reaper, "run_sweep",
        lambda **_kwargs: _summary(reaped=0, left=2, pids=[1, 2]))
    assert actor_sweep.reap_command(None, dry_run=dry_run) is expected
    capsys.readouterr()


def test_reap_sweeps_every_configured_host_and_the_local_box(monkeypatch, capsys):
    """A driver is not required to be one of its own workers.

    The doctor row that names an orphan is box-local, so the remedy it prints
    has to reach that box whether or not it appears in cluster.toml.
    """
    from dgx_monarch.cli import actor_sweep, lifecycle
    from dgx_monarch.config import ClusterConfig, HostConfig

    config = ClusterConfig(
        hosts=(HostConfig("w1", "tcp://192.0.2.2:26600"),
               HostConfig("w2", "tcp://192.0.2.3:26600")),
        transport_security="trusted_fabric")
    swept: list[str] = []

    def fake_host(_config, host, **_kwargs):
        swept.append(host.name)
        return host.name != "w2"

    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(actor_sweep, "sweep_host", fake_host)
    monkeypatch.setattr(actor_reaper, "run_sweep", lambda **_kwargs: _summary())
    assert actor_sweep.reap_command(config) is False  # one failing host fails it
    assert swept == ["w1", "w2"]
    assert "local: actor sweep" in capsys.readouterr().out


def test_reap_does_not_sweep_the_local_box_twice(monkeypatch, capsys):
    from dgx_monarch.cli import actor_sweep, lifecycle
    from dgx_monarch.config import ClusterConfig, HostConfig

    config = ClusterConfig(
        hosts=(HostConfig("head", "tcp://127.0.0.1:26600"),),
        transport_security="trusted_fabric")

    def forbidden(**_kwargs):
        raise AssertionError("a configured local host is already swept")

    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: True)
    monkeypatch.setattr(actor_sweep, "sweep_host", lambda _c, _h, **_k: True)
    monkeypatch.setattr(actor_reaper, "run_sweep", forbidden)
    assert actor_sweep.reap_command(config) is True
    assert "local: actor sweep" not in capsys.readouterr().out


def test_remote_sweep_oserror_is_a_failure(monkeypatch, capsys):
    from dgx_monarch.cli import actor_sweep, lifecycle
    from dgx_monarch.config import ClusterConfig, HostConfig

    host = HostConfig("worker", "tcp://192.0.2.2:26600")
    config = ClusterConfig(hosts=(host,), transport_security="trusted_fabric")

    def unavailable(*_args, **_kwargs):
        raise OSError("private transport detail")

    # This test exercises runner failure, not host resolution.
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    assert not actor_sweep.sweep_host(config, host, runner=unavailable)
    out = capsys.readouterr().out
    assert "actor sweep unavailable" in out


def test_reap_cli_maps_remote_sweep_oserror_to_exit_one(monkeypatch, capsys):
    from dgx_monarch.cli import lifecycle
    from dgx_monarch.cli import main as cli
    from dgx_monarch.config import ClusterConfig, HostConfig

    host = HostConfig("worker", "tcp://192.0.2.2:26600")
    config = ClusterConfig(hosts=(host,), transport_security="trusted_fabric")
    monkeypatch.setattr(cli, "_load_config", lambda _args: config)
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: True)
    monkeypatch.setattr(
        lifecycle,
        "run_on_host",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("offline")),
    )

    assert cli.main(["reap"]) == 1
    assert "actor sweep unavailable" in capsys.readouterr().out


def test_the_reap_subcommand_is_wired_and_maps_its_exit_code(monkeypatch, capsys):
    from dgx_monarch.cli import actor_sweep
    from dgx_monarch.cli import main as cli

    seen: list[dict] = []

    def fake_reap(config, **kwargs):
        seen.append({"config": config, **kwargs})
        return kwargs["dry_run"]

    monkeypatch.setattr(cli, "_load_config", lambda _args: None)
    monkeypatch.setattr(actor_sweep, "reap_command", fake_reap)
    assert cli.main(["reap", "--dry-run"]) == 0
    assert cli.main(["reap", "--grace", "300"]) == 1
    assert [call["grace_s"] for call in seen] == [0.0, 300.0]
    assert [call["config"] for call in seen] == [None, None]
    capsys.readouterr()


def test_module_entrypoint_reports_and_accepts_no_pattern_option(capsys):
    rc = actor_reaper.main(["--report", "--loop-address", LOOP_ADDRESS])
    assert rc == 0
    assert isinstance(json.loads(capsys.readouterr().out.splitlines()[-1])["candidates"], list)
    # The actor marker is hardcoded, so no option can put it into an argv and
    # the sweeper can never match itself.
    for rejected in ("--pattern", "--marker", "--match"):
        with pytest.raises(SystemExit):
            actor_reaper.main(["--sweep", rejected, pi.ACTOR_MODULE])


def test_the_liveness_line_carries_schema_one_and_every_named_field(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 4100, ppid=4000, starttime=900, argv=LOOP_ARGV, env=SPAWNER_ENV)
    make_proc(root, 4101, ppid=4100)
    ledger = write_ledger(
        tmp_path,
        [{"pid": 4101, "starttime": 1000, "loop_pid": 4100,
          "loop_starttime": 900}],
        loop={"pid": 4100, "starttime": 900, "address": LOOP_ADDRESS},
        written_at=1.0)
    answer = liveness(root, ledger_file=ledger)
    assert set(answer) == {
        "schema", "actors", "actors_marked", "zombies", "unreadable",
        "ledger_rows_alive", "ledger_boot_ok", "ledger_age_s", "loop_alive", "ledger_unreadable",
        "loop_gens", "pids", "foreign",  # foreign: another program's processes, left out
        "drivers"}  # who started the counted ones
    assert answer["schema"] == 1 and answer["foreign"] == []
    assert answer["loop_gens"] == [worker_proc_id.derive("boot-abc", 4100, 900)[:12]]
    assert (answer["actors"], answer["actors_marked"]) == (1, 1)
    assert (answer["ledger_rows_alive"], answer["loop_alive"]) == (1, True)
    assert answer["ledger_boot_ok"] is True
    assert answer["pids"][0]["pid"] == 4101
    assert "bootstrap_main" in answer["pids"][0]["argv_tail"]


def _row(pid: int, starttime: int) -> dict[str, int]:
    return {"pid": pid, "starttime": starttime, "loop_pid": 4100, "loop_starttime": 900}


@pytest.mark.parametrize(("case", "answer"), [
    ("nothing", "idle"),
    ("record-of-ended-actors", "idle"),
    ("record-from-before-a-reboot", "idle"),
    ("actor-of-this-driver", "in-use"),
    ("actor-of-another-driver", "in-use"),
    ("actor-whose-driver-is-gone", "in-use"),
    ("actor-without-a-marker", "in-use"),
    ("damaged-record-from-before-a-reboot", "idle"),
    ("record-without-a-list", "unread"),
    ("actor-only-the-record-names", "in-use"),
    ("process-that-does-not-read", "unread"),
    ("record-cut-short", "unread"),
    ("record-that-does-not-open", "unread"),
    ("record-of-another-version", "unread"),
    ("record-with-a-row-that-names-nothing", "unread"),
    ("record-of-an-unknown-boot", "unread"),
])
def test_only_a_host_with_no_actor_and_a_whole_record_is_idle(tmp_path, case, answer):
    """The driver may stop a Worker by itself only on idle, so whose actor it is makes no difference."""
    root = make_proc_root(tmp_path)
    make_proc(root, 4100, ppid=1, starttime=900, argv=LOOP_ARGV, env=SPAWNER_ENV)
    record = tmp_path / "actor-procs.json"
    if case.startswith("actor-of"):
        make_proc(root, SELF_PID, ppid=1, starttime=950, argv=("python", "main.py"), env=())
        make_proc(root, 777, ppid=1, starttime=960, argv=("python", "main.py"), env=())
        make_proc(root, 4101, ppid=4100,
                  driver=f"{SELF_PID}:950" if case == "actor-of-this-driver" else "777:960")
    elif case == "actor-whose-driver-is-gone":
        make_proc(root, 4101, ppid=1)
    elif case == "actor-without-a-marker":
        make_proc(root, 4101, ppid=4100, env=SPAWNER_ENV)
    elif case == "damaged-record-from-before-a-reboot":
        write_ledger(tmp_path, [{"pid": "?", "starttime": 1000}], boot="an-earlier-boot")
    elif case == "record-without-a-list":
        record.write_text(json.dumps({"version": 1, "boot_id": "boot-abc", "actors": None}))
    elif case == "actor-only-the-record-names":
        make_proc(root, 4101, ppid=4100, argv=("renamed",), env=SPAWNER_ENV)
        write_ledger(tmp_path, [_row(4101, 1000)])
    elif case == "process-that-does-not-read":
        make_proc(root, 4101, ppid=4100, argv=(), env=())
        (root / "4101" / "cmdline").write_bytes(b"")
        (root / "4101" / "environ").write_bytes(b"")
    elif case == "record-of-ended-actors":
        write_ledger(tmp_path, [_row(4199, 1000)])
    elif case == "record-from-before-a-reboot":
        write_ledger(tmp_path, [_row(4100, 900)], boot="an-earlier-boot")
    elif case == "record-cut-short":
        write_ledger(tmp_path, [_row(4199, 1000)])
        record.write_text(record.read_text()[:-20])
    elif case == "record-that-does-not-open":
        record.mkdir()
    elif case == "record-of-another-version":
        record.write_text(json.dumps({"version": 2, "boot_id": "boot-abc", "actors": []}))
    elif case == "record-with-a-row-that-names-nothing":
        write_ledger(tmp_path, [{"pid": "?", "starttime": 1000}])
    elif case == "record-of-an-unknown-boot":
        write_ledger(tmp_path, [], boot="")
    from dgx_monarch.cli import actor_liveness

    assert actor_liveness.idle(proc_root=str(root), ledger_file=str(record), uid=UID, self_pid=SELF_PID,
                               loop_addresses=(LOOP_ADDRESS,)) == answer


@pytest.mark.parametrize("answer", ["idle", "in-use", "unread"])
def test_the_command_every_host_is_asked_with_prints_that_word_alone(monkeypatch, capsys, answer):
    asked = []
    monkeypatch.setattr(actor_reaper, "idle", lambda **where: asked.append(where) or answer)
    assert actor_reaper.main(["--idle", "--loop-address", LOOP_ADDRESS]) == 0
    assert capsys.readouterr().out == answer + "\n" and asked == [{"loop_addresses": (LOOP_ADDRESS,)}]


def test_the_liveness_line_says_who_started_each_process_it_counts(tmp_path):
    """Every counted process once, one in the record and in the table too; the counts stay whole."""
    root = make_proc_root(tmp_path)
    make_proc(root, 4100, ppid=1, starttime=900, argv=LOOP_ARGV, env=SPAWNER_ENV)
    here = (*OWNED_ENV, "DGXM_DRIVER_BOOT=boot-abc")
    make_proc(root, 4101, ppid=4100, env=here, driver="777:150")
    make_proc(root, 4102, ppid=4100, env=here, driver="777:150")
    make_proc(root, 4103, ppid=4100, env=here, driver="888:160")
    make_proc(root, 4104, ppid=4100, env=here)  # no driver named
    make_proc(root, 4105, ppid=4100, driver="777:150")  # a driver before 1.5.0: no scope
    make_proc(root, 4106, ppid=4100, env=None)  # an environ that will not open
    make_proc(root, 4107, ppid=4100, argv=("renamed",), env=(*SPAWNER_ENV, "DGXM_DRIVER_BOOT=boot-abc"),
              driver="888:160")  # only the record names it
    ledger = write_ledger(tmp_path, [_row(4101, 1000), _row(4107, 1000), _row(4199, 1000)])
    answer = liveness(root, ledger_file=ledger)
    assert (answer["actors"], answer["ledger_rows_alive"]) == (6, 2)
    assert answer["drivers"] == {"777:150/boot-abc": 2, "888:160/boot-abc": 2, "": 3}


PYTEST_ARGV = ("/venv/bin/python", "-m", "pytest", "tests")
USER_MANAGER_ARGV = ("/usr/lib/systemd/systemd", "--user")


def test_a_foreign_programs_actor_beside_a_gone_fleet_does_not_keep_the_host_alive(tmp_path):
    """On the pair a CPU test run's two Monarch actors kept the head "alive" after the
    fleet's own actors were gone (ledger_alive=0), and the stop ran to its bound
    (measured on the pair). A process held by a live program that is no Worker loop,
    in that program's own session, with no row in this host's ledger, is not this
    fleet's: it is reported as foreign and does not count."""
    root = make_proc_root(tmp_path)
    make_proc(root, 4000, ppid=1, starttime=10, argv=USER_MANAGER_ARGV, env=SPAWNER_ENV, session=4000)
    make_proc(root, 4100, ppid=4000, starttime=900, argv=LOOP_ARGV, env=SPAWNER_ENV, session=4100)
    make_proc(root, 5000, ppid=4000, starttime=950, argv=PYTEST_ARGV, env=SPAWNER_ENV, session=5000)
    make_proc(root, 5001, ppid=5000, starttime=960, session=5000, driver="5000:950")
    make_proc(root, 5002, ppid=5000, starttime=961, session=5000)
    ledger = write_ledger(tmp_path, [], loop={"pid": 4100, "starttime": 900, "address": LOOP_ADDRESS})
    answer = liveness(root, ledger_file=ledger)
    assert answer["actors"] == 0 and answer["ledger_rows_alive"] == 0
    assert sorted(entry["pid"] for entry in answer["foreign"]) == [5001, 5002]


def test_a_foreign_actor_whose_leader_exited_is_left_out_like_any_other(tmp_path):
    """A thread of it still says whose it is, so it is placed: foreign, and not unreadable as well."""
    root = make_proc_root(tmp_path)
    make_proc(root, 4000, ppid=1, starttime=10, argv=USER_MANAGER_ARGV, env=SPAWNER_ENV, session=4000)
    make_proc(root, 5000, ppid=4000, starttime=950, argv=PYTEST_ARGV, env=SPAWNER_ENV, session=5000)
    _zombie_leader(root, 5001, ppid=5000, starttime=960, session=5000, argv=(), env=(), tasks=(5001,))
    _thread_reads(root, 5001, 5009, env=(*OWNED_ENV, "DGXM_DRIVER=5000:950"))
    answer = liveness(root)
    assert [entry["pid"] for entry in answer["foreign"]] == [5001]
    assert (answer["actors"], answer["unreadable"], answer["zombies"]) == (0, 0, 0)


@pytest.mark.parametrize("case", ["loop_child", "loop_grandchild", "orphan", "adopted", "ledger_row",
                                  "unreadable_parent_stat", "unreadable_parent"])
def test_every_process_that_can_be_this_fleets_still_counts(tmp_path, case):
    """An unknown is never read as gone: a child or descendant of any Worker loop, an
    orphan, one adopted by the user manager (its session is not its parent's), one in
    this host's ledger, and one whose session or parent cannot be read all count."""
    root = make_proc_root(tmp_path)
    make_proc(root, 4000, ppid=1, starttime=10, argv=USER_MANAGER_ARGV, env=SPAWNER_ENV, session=4000)
    make_proc(root, 4100, ppid=4000, starttime=900, argv=LOOP_ARGV, env=SPAWNER_ENV, session=4100)
    make_proc(root, 5000, ppid=4000, starttime=950, argv=PYTEST_ARGV, env=SPAWNER_ENV, session=5000)
    rows: list[dict] = []
    if case == "loop_child":
        make_proc(root, 6001, ppid=4100, starttime=990, session=4100)
    elif case == "loop_grandchild":
        make_proc(root, 6000, ppid=4100, starttime=980, argv=("/bin/sh", "-c", "x"), env=SPAWNER_ENV,
                  session=4100)
        make_proc(root, 6001, ppid=6000, starttime=990, session=4100)
    elif case == "orphan":
        make_proc(root, 6001, ppid=1, starttime=990, session=4100)
    elif case == "adopted":  # reparented to the user manager, which runs in a session of its own
        make_proc(root, 6001, ppid=5000, starttime=990, session=4100)
    elif case == "ledger_row":
        make_proc(root, 6001, ppid=5000, starttime=990, session=5000)
        rows = [{"pid": 6001, "starttime": 990, "loop_pid": 4100, "loop_starttime": 900}]
    elif case == "unreadable_parent_stat":  # no session, no ppid chain to read
        make_proc(root, 6001, ppid=5000, starttime=990, session=5000)
        (root / "5000" / "stat").unlink()
    else:
        make_proc(root, 6001, ppid=5000, starttime=990, session=5000)
        (root / "5000" / "cmdline").write_bytes(b"")
        (root / "5000" / "environ").write_bytes(b"")
    ledger = write_ledger(tmp_path, rows, loop={"pid": 4100, "starttime": 900, "address": LOOP_ADDRESS})
    answer = liveness(root, ledger_file=ledger)
    assert answer["actors"] + answer["unreadable"] >= 1 and answer["foreign"] == []


def test_a_local_scan_names_no_loop_and_counts_every_actor_as_before(tmp_path):
    """A local fleet's actors are the driver's own children: no parent rule can tell
    them from another program's, so a scan with no loop address counts all of them."""
    root = make_proc_root(tmp_path)
    make_proc(root, 5000, ppid=4000, starttime=950, argv=PYTEST_ARGV, env=SPAWNER_ENV, session=5000)
    make_proc(root, 5001, ppid=5000, starttime=960, session=5000)
    answer = actor_reaper.liveness(proc_root=str(root), uid=UID, self_pid=SELF_PID,
                                   ledger_file=write_ledger(tmp_path, []))
    assert answer["actors"] == 1 and answer["foreign"] == []


def test_a_process_whose_two_reads_are_both_empty_counts_as_unreadable(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 4200, argv=(), env=())
    answer = liveness(root)
    assert (answer["unreadable"], answer["actors"], answer["zombies"]) == (1, 0, 0)


def test_a_process_that_vanished_before_the_recheck_is_not_unreadable(
        tmp_path, monkeypatch):
    root = make_proc_root(tmp_path)
    make_proc(root, 4300, argv=(), env=())
    real = pi.alive
    monkeypatch.setattr(
        pi, "alive",
        lambda pid, starttime, proc_root=pi.PROC_ROOT: (
            False if pid == 4300 else real(pid, starttime, proc_root)))
    assert liveness(root)["unreadable"] == 0


def test_a_zombie_is_counted_as_a_zombie_and_nowhere_else(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 4400, state="Z", argv=(), env=())
    make_proc(root, 4401, state="Z")
    answer = liveness(root)
    assert answer["zombies"] == 2
    assert (answer["unreadable"], answer["actors"]) == (0, 0)


def test_a_ledger_row_for_a_zombie_does_not_count_as_alive(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 4500, state="Z")
    ledger = write_ledger(tmp_path, [{"pid": 4500, "starttime": 1000}])
    assert liveness(root, ledger_file=ledger)["ledger_rows_alive"] == 0


def _zombie_leader(root: Path, pid: int, *, threads: str | None = "2",
                   tasks: tuple[int, ...] | None = None, **proc) -> None:
    """A thread-group leader that exited: state Z, and what status and task still say."""
    make_proc(root, pid, state="Z", **proc)
    lines = f"Name:\tpython\nUid:\t{UID}\t{UID}\t{UID}\t{UID}\n"
    (root / str(pid) / "status").write_text(
        lines + (f"Threads:\t{threads}\n" if threads is not None else ""))
    for tid in tasks or ():
        (root / str(pid) / "task" / str(tid)).mkdir(parents=True)


def test_a_zombie_leader_whose_threads_still_run_is_never_read_as_gone(tmp_path):
    """The leader exited; another thread still holds every page. Its reads come back empty."""
    root = make_proc_root(tmp_path)
    _zombie_leader(root, 5100, argv=(), env=(), tasks=(5100, 5107))
    ledger = write_ledger(tmp_path, [{"pid": 5100, "starttime": 1000}])

    answer = liveness(root, ledger_file=ledger)

    assert (answer["actors"], answer["zombies"]) == (0, 0)
    assert answer["unreadable"] == 1 and answer["ledger_rows_alive"] == 1
    assert pi.zombie_group(5100, str(root)) == "threads"
    assert pi.alive(5100, 1000, str(root)) is True


def _thread_reads(root: Path, pid: int, tid: int, *, argv=ACTOR_ARGV, env=OWNED_ENV) -> None:
    """What a live thread's own task entry answers once its leader has exited."""
    task = root / str(pid) / "task" / str(tid)
    task.mkdir(parents=True, exist_ok=True)
    (task / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    (task / "environ").write_bytes(b"\0".join(e.encode() for e in env) + b"\0")


def test_the_sweep_and_its_reports_see_a_zombie_leader_through_a_live_thread(tmp_path, capsys):
    """An orphaned actor whose leader exited while a thread runs is still found, reported and reaped."""
    root = make_proc_root(tmp_path)
    _zombie_leader(root, 5400, argv=(), env=(), tasks=(5400,), anon_gib=8.0)
    _thread_reads(root, 5400, 5409)

    found = {proc.pid: proc for proc in scan(root)}
    assert found[5400].provenance == actor_reaper.ORPHAN
    report = actor_reaper.orphan_report(proc_root=str(root), uid=UID, self_pid=SELF_PID)
    assert [proc.pid for proc in report.orphans] == [5400]
    killer = Killer(root)
    summary = sweep(root, killer=killer)
    assert (5400, signal.SIGTERM) in killer.calls and summary["left"] == 0
    answer = liveness(root)
    assert (answer["actors"], answer["unreadable"]) == (0, 0)


def test_a_zombie_leader_that_no_thread_identifies_stays_unreadable(tmp_path):
    """Thread entries that will not read leave the leader unidentified: unknown, never gone."""
    root = make_proc_root(tmp_path)
    _zombie_leader(root, 5500, argv=(), env=(), tasks=(5500, 5501))
    assert scan(root) == []
    assert liveness(root)["unreadable"] == 1


def test_a_marked_zombie_leader_with_live_threads_still_counts_as_an_actor(tmp_path):
    root = make_proc_root(tmp_path)
    _zombie_leader(root, 5200)
    answer = liveness(root)
    assert (answer["actors"], answer["zombies"], answer["unreadable"]) == (1, 0, 0)


@pytest.mark.parametrize(("threads", "tasks", "expected"), [
    (None, (5300, 5301), "threads"),  # no Threads: line, the task directory decides
    (None, (5300,), "gone"),
    (None, None, "unknown"),          # neither reads: unknown, never gone
    ("x", None, "unknown"),
], ids=["task_threads", "task_alone", "unreadable", "malformed"])
def test_a_zombie_whose_group_will_not_read_is_unknown_never_gone(tmp_path, threads, tasks, expected):
    root = make_proc_root(tmp_path)
    _zombie_leader(root, 5300, argv=(), env=(), threads=threads, tasks=tasks)
    ledger = write_ledger(tmp_path, [{"pid": 5300, "starttime": 1000}])

    answer = liveness(root, ledger_file=ledger)

    assert pi.zombie_group(5300, str(root)) == expected
    gone = expected == "gone"
    assert (answer["zombies"], answer["unreadable"]) == ((1, 0) if gone else (0, 1))
    assert answer["ledger_rows_alive"] == (0 if gone else 1)


def test_a_real_process_whose_leader_exited_while_a_thread_runs_reads_as_threads():
    """What the kernel shows: Z, an empty cmdline and environ, and the pages still held."""
    import platform
    import subprocess
    import sys
    import time

    if platform.system() != "Linux":
        pytest.skip("procfs is Linux only")
    # The raw exit syscall ends only the calling thread; its number differs by architecture.
    exit_thread = {"aarch64": 93, "arm64": 93, "x86_64": 60, "amd64": 60}.get(platform.machine())
    if exit_thread is None:
        pytest.skip(f"the thread-exit syscall number is known for aarch64 and x86_64 only, "
                    f"not {platform.machine()}")
    child_code = (
        "import ctypes, threading, time\n"
        "threading.Thread(target=time.sleep, args=(30,), daemon=False).start()\n"
        "time.sleep(0.3)\n"
        f"ctypes.CDLL(None, use_errno=True).syscall({exit_thread}, 0)\n")
    child = subprocess.Popen([sys.executable, "-I", "-c", child_code], env={"PATH": "/usr/bin:/bin"},
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and pi.read_state(child.pid) != "Z":
            time.sleep(0.05)
        starttime = pi.read_stat(child.pid)[1]
        assert child.poll() is None and pi.read_state(child.pid) == "Z"
        assert pi.zombie_group(child.pid) == "threads"
        assert pi.alive(child.pid, starttime) is True
    finally:
        child.kill()
        child.wait(timeout=10)


def test_the_liveness_line_names_every_live_worker_loop_a_frozen_one_included(tmp_path):
    """A queued spawn waits in its loop: a stopped (frozen) loop runs as far as it goes."""
    root = make_proc_root(tmp_path)
    make_proc(root, 4100, starttime=900, argv=LOOP_ARGV, env=SPAWNER_ENV)
    make_proc(root, 4200, starttime=950, state="T", argv=LOOP_ARGV, env=SPAWNER_ENV)
    make_proc(root, 4300, starttime=990, state="Z", argv=LOOP_ARGV, env=SPAWNER_ENV)  # its group is gone
    ledger = write_ledger(tmp_path, [])

    answer = liveness(root, ledger_file=ledger)

    assert answer["loop_gens"] == [worker_proc_id.derive("boot-abc", 4100, 900)[:12],
                                   worker_proc_id.derive("boot-abc", 4200, 950)[:12]]


def test_a_loop_whose_leader_exited_while_its_threads_run_leaves_the_host_unknown(tmp_path):
    """Its reads come back empty, so nothing names it: the host cannot say gone at all."""
    root = make_proc_root(tmp_path)
    _zombie_leader(root, 4400, argv=(), env=(), starttime=900)
    answer = liveness(root, ledger_file=write_ledger(tmp_path, []))
    assert answer["unreadable"] == 1 and answer["loop_gens"] == []


def test_a_live_recorded_loop_the_argv_match_misses_leaves_the_list_unknown(tmp_path):
    """The attach names a loop by its listener, the scan by its argv: a miss must not read as gone."""
    root = make_proc_root(tmp_path)
    make_proc(root, 4100, starttime=900, argv=("/usr/bin/python3", "worker.py"), env=SPAWNER_ENV)
    ledger = write_ledger(tmp_path, [], loop={"pid": 4100, "starttime": 900, "address": LOOP_ADDRESS})

    answer = liveness(root, ledger_file=ledger)

    assert answer["loop_alive"] is True and answer["loop_gens"] is None


def test_a_host_whose_boot_id_will_not_read_cannot_name_its_loops(tmp_path):
    root = make_proc_root(tmp_path)
    (root / "sys/kernel/random/boot_id").unlink()
    make_proc(root, 4100, starttime=900, argv=LOOP_ARGV, env=SPAWNER_ENV)
    assert liveness(root, ledger_file=write_ledger(tmp_path, []))["loop_gens"] is None


def test_the_scan_and_the_listener_probe_hash_one_loop_alike(tmp_path):
    """The attach records the probe's generation and the scan lists its own: one formula.

    A difference in form would read every loop as replaced and lift a poison
    wrongly, so this runs the probe body's own line against the scan's answer.
    """
    import hashlib

    from dgx_monarch.cli import listener_generation

    line = next(text.strip() for text in listener_generation._BODY.splitlines()
                if text.strip().startswith("_gen = _gh.sha256("))
    scope = {"_gh": hashlib, "_boot": "boot-abc", "_pid": "4100", "_born": "900"}
    exec(line, scope)  # noqa: S102 - the probe's own hashing line, on fixed test values
    root = make_proc_root(tmp_path)
    make_proc(root, 4100, starttime=900, argv=LOOP_ARGV, env=SPAWNER_ENV)

    assert liveness(root, ledger_file=write_ledger(tmp_path, []))["loop_gens"] == [scope["_gen"]]


def test_a_stopped_actor_is_alive_because_it_still_holds_its_memory(tmp_path):
    # State T is the frozen-actor shape: it answers nothing and holds every
    # page. Only Z belongs in the zombie rule.
    root = make_proc_root(tmp_path)
    make_proc(root, 4550, state="T")
    ledger = write_ledger(tmp_path, [{"pid": 4550, "starttime": 1000}])
    answer = liveness(root, ledger_file=ledger)
    assert (answer["actors"], answer["zombies"]) == (1, 0)
    assert answer["ledger_rows_alive"] == 1


def test_a_marked_actor_with_no_owner_marker_still_counts_in_actors(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 4600, env=("HYPERACTOR_MESH_BOOTSTRAP_MODE=1",))
    answer = liveness(root)
    assert (answer["actors"], answer["actors_marked"]) == (1, 0)


def test_the_marked_count_matches_a_marker_only_scan_row_for_row(tmp_path):
    # One walk answers both counts, so the strict count is derived rather than
    # re-walked. This pins the derivation against the scan's own rule.
    root = make_proc_root(tmp_path)
    make_proc(root, 4610, env=("HYPERACTOR_MESH_BOOTSTRAP_MODE=1",))
    make_proc(root, 4611, env=("HYPERACTOR_MESH_BOOTSTRAP_MODE=1",))
    make_proc(root, 4612)
    ledger = write_ledger(tmp_path, [{"pid": 4611, "starttime": 1000}])
    answer = liveness(root, ledger_file=ledger)
    strict = scan(root, ledger_file=ledger, require_marker=True)
    assert answer["actors_marked"] == len(strict) == 2
    assert answer["actors"] == 3


def test_an_orphan_actor_with_no_address_attribution_counts_in_actors(tmp_path):
    root = make_proc_root(tmp_path)
    make_proc(root, 4700, ppid=1)
    answer = liveness(root)
    assert answer["actors"] == 1
    assert answer["pids"][0]["provenance"] == actor_reaper.ORPHAN


def test_a_fat_process_that_refuses_its_environ_counts_as_unreadable(tmp_path):
    """A live own-uid process holding tens of GiB, whose command line names no
    python module, whose environ will not read and which has no ledger row,
    counts as unreadable.

    It is not marked, so it is not in `actors`, and only one of its two reads
    comes back empty, so a rule that counts a process unreadable only when both
    reads are empty would let the host answer gone.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 5100, argv=("/opt/bin/worker-shim",), env=None,
              anon_gib=60.0)
    answer = liveness(root)
    assert (answer["actors"], answer["unreadable"]) == (0, 1)


def test_a_small_process_that_refuses_its_environ_is_not_unreadable(tmp_path):
    # The size floor is load bearing. The kernel refuses the environ of an
    # own-uid process that is not dumpable or holds privileges the reader lacks
    # (in a desktop session, for example systemd --user, sd-pam, fusermount3 and
    # ssh-agent), so without a floor those agents would hold the latch closed
    # for ever and no host could ever answer gone.
    root = make_proc_root(tmp_path)
    make_proc(root, 5110, argv=("/usr/bin/ssh-agent", "-D"), env=None,
              anon_gib=0.01)
    assert liveness(root)["unreadable"] == 0


def test_a_python_module_with_a_refused_environ_is_not_unreadable(tmp_path):
    # A fat worker loop says on its command line what it is, and that is an
    # answer even when its environ is not.
    root = make_proc_root(tmp_path)
    make_proc(root, 5120, env=None, anon_gib=60.0,
              argv=("python", "-m", pi.LOOP_MODULE, "--address", LOOP_ADDRESS))
    answer = liveness(root)
    assert (answer["actors"], answer["unreadable"]) == (0, 0)


def test_an_actor_with_a_refused_environ_is_counted_once(tmp_path):
    # `actors` and `unreadable` come from two separate walks, so the actor's
    # own module token must exclude it here as well. Otherwise every leaked
    # actor with a refused environ would print actors=1 unreadable=1.
    root = make_proc_root(tmp_path)
    make_proc(root, 5140, env=None, anon_gib=60.0)
    answer = liveness(root)
    assert (answer["actors"], answer["unreadable"]) == (1, 0)


def test_an_actor_that_exited_during_the_walk_is_gone_not_unreadable(tmp_path):
    # The pid may already belong to someone else, so the re-check reads the
    # start time and not just the directory.
    root = make_proc_root(tmp_path)
    make_proc(root, 5130, argv=("/opt/bin/worker-shim",), env=None,
              anon_gib=60.0)
    assert pi.unreadable_to_us(5130, 1000, False, str(root)) is True
    assert pi.unreadable_to_us(5130, 4321, False, str(root)) is False


def test_the_liveness_scan_never_walks_a_process_mapping(tmp_path, monkeypatch):
    root = make_proc_root(tmp_path)
    make_proc(root, 4800, anon_gib=60.0)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("a liveness question must not price anything")

    monkeypatch.setattr(pi, "rollup_rss_gib", forbidden)
    monkeypatch.setattr(pi, "pool_gib", forbidden)
    assert liveness(root)["actors"] == 1
    # The one size the liveness walk reads is statm, one short line, and only
    # for a process whose environ refused. Both smaps reads stay forbidden,
    # including the rollup, which the kernel gates behind the same ptrace check
    # the environ read just failed.
    make_proc(root, 4801, argv=("/opt/bin/worker-shim",), env=None, anon_gib=60.0)
    assert liveness(root)["unreadable"] == 1


def test_the_liveness_flag_signals_nothing_and_prints_one_line(monkeypatch, capsys):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("--liveness must never reach the kill ladder")

    monkeypatch.setattr(actor_reaper, "run_sweep", forbidden)
    monkeypatch.setattr(actor_reaper, "_signal", forbidden)
    monkeypatch.setattr(
        actor_reaper, "liveness",
        lambda **kwargs: {"schema": 1, "asked": list(kwargs["loop_addresses"])})
    assert actor_reaper.main(
        ["--liveness", "--sweep", "--loop-address", LOOP_ADDRESS]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {"schema": 1, "asked": [LOOP_ADDRESS]}


def _refuse_listing(monkeypatch, root: Path, code: int) -> None:
    """Fail every listing of this proc root the way a denied or failing procfs does."""
    real_listdir = os.listdir

    def listdir(path="."):
        if os.fspath(path) == str(root):
            raise OSError(code, os.strerror(code))
        return real_listdir(path)

    monkeypatch.setattr(pi.os, "listdir", listdir)


@pytest.mark.parametrize("code", [errno.EACCES, errno.EIO])
def test_a_proc_root_that_cannot_be_listed_is_never_an_empty_host(tmp_path, monkeypatch, code):
    """An unlisted process table counted nothing, so no caller may read it as zero.

    The live actor below would have answered alive. A liveness scan, a sweep
    and the doctor's orphan scan must each fail instead of reporting none.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 4100)
    missing = str(tmp_path / "no-ledger.json")
    _refuse_listing(monkeypatch, root, code)

    with pytest.raises(pi.ProcListingError):
        liveness(root, ledger_file=missing)
    with pytest.raises(pi.ProcListingError):
        sweep(root, ledger_file=missing)
    with pytest.raises(pi.ProcListingError):
        actor_reaper.orphan_report(proc_root=str(root), ledger_file=missing,
                                   uid=UID, self_pid=SELF_PID)


def test_the_liveness_command_exits_nonzero_with_no_line_when_procfs_is_unlisted(
    monkeypatch, capsys,
):
    def unlisted(**_kwargs):
        raise pi.ProcListingError(errno.EACCES, "Permission denied", "/proc")

    monkeypatch.setattr(actor_reaper, "liveness", unlisted)
    assert actor_reaper.main(["--liveness"]) != 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "process table" in captured.err


def test_the_tracker_keeps_its_rows_when_procfs_is_unlisted(tmp_path, monkeypatch):
    """The tracker only adds rows from what it sees, so an unlisted tick adds none.

    It still publishes the loop record and keeps the live rows it had.
    """
    root = make_proc_root(tmp_path)
    make_proc(root, 4100, ppid=4000, starttime=900, argv=LOOP_ARGV, env=SPAWNER_ENV)
    make_proc(root, 4101, ppid=4100)
    path = str(tmp_path / "actor-procs.json")
    first = actor_ledger.tick(LOOP_ADDRESS, loop_pid=4100, proc_root=str(root), path=path, now=10.0)
    assert [row["pid"] for row in first["actors"]] == [4101]
    _refuse_listing(monkeypatch, root, errno.EIO)
    second = actor_ledger.tick(LOOP_ADDRESS, loop_pid=4100, proc_root=str(root), path=path, now=20.0)
    assert [row["pid"] for row in second["actors"]] == [4101]
    assert second["loop"]["pid"] == 4100


@pytest.mark.parametrize("actors", [1, "rows", {"pid": 4101}, True])
def test_a_ledger_whose_actor_list_is_not_a_list_reads_as_corrupt(tmp_path, actors):
    """Valid JSON with the wrong shape is corrupt state: read it as empty, never raise."""
    root = make_proc_root(tmp_path)
    path = tmp_path / "actor-procs.json"
    path.write_text(json.dumps({"version": 1, "boot_id": "boot-abc", "written_at": 5.0,
                                "loop": None, "actors": actors}))
    ledger = actor_ledger.read_ledger(str(path), proc_root=str(root))
    assert ledger == actor_ledger.empty_ledger("boot-abc")
    assert liveness(root, ledger_file=str(path))["ledger_rows_alive"] == 0


def test_infinite_or_fractional_ledger_numbers_drop_the_row_and_never_overflow(tmp_path):
    """json reads Infinity and NaN, and int(inf) raises OverflowError, which the
    corrupt-row fallback used to miss. A non-integral pid names no process."""
    root = make_proc_root(tmp_path)
    make_proc(root, 4101, ppid=4100)
    inf, nan = float("inf"), float("nan")
    path = write_ledger(tmp_path, [
        {"pid": inf, "starttime": 1000},
        {"pid": 4101, "starttime": -inf},
        {"pid": 4101.5, "starttime": 1000},
        {"pid": 4101, "starttime": nan},
        {"pid": 4101, "starttime": 1000, "loop_pid": inf, "loop_starttime": nan,
         "first_seen": inf, "last_seen": -inf, "orphan_since": inf},
    ], loop={"pid": inf, "starttime": 900}, written_at=inf)
    ledger = actor_ledger.read_ledger(path, proc_root=str(root))
    assert [(row["pid"], row["starttime"]) for row in ledger["actors"]] == [(4101, 1000)]
    row = ledger["actors"][0]
    assert (row["loop_pid"], row["loop_starttime"]) == (0, 0)
    assert (row["first_seen"], row["last_seen"], row["orphan_since"]) == (0.0, 0.0, None)
    assert ledger["written_at"] == 0.0
    answer = liveness(root, ledger_file=path)
    assert answer["ledger_rows_alive"] == 1
    assert answer["loop_alive"] is None
    assert answer["ledger_age_s"] == -1.0


def _stat_reads(monkeypatch, answers: dict[int, list]) -> None:
    """Answer each listed pid's stat reads in turn, the last answer repeating."""
    real = pi.read_stat

    def read_stat(pid, proc_root=pi.PROC_ROOT):
        queue = answers.get(pid)
        if queue is None:
            return real(pid, proc_root)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    monkeypatch.setattr(pi, "read_stat", read_stat)


def test_an_actor_whose_live_parent_cannot_be_read_is_never_signalled(tmp_path, monkeypatch):
    """A live driver owns the actor through a parent whose stat will not read: hold, refuse, signal nothing."""
    root = make_proc_root(tmp_path)
    make_proc(root, 200, argv=("python", "main.py"), env=SPAWNER_ENV, starttime=100)
    make_proc(root, 300, ppid=200, argv=("python", "launcher.py"), env=SPAWNER_ENV, starttime=150)
    make_proc(root, 100, ppid=300, starttime=900, driver="200:100")
    _stat_reads(monkeypatch, {300: [None]})

    found = {proc.pid: proc for proc in scan(root)}
    assert found[100].provenance == actor_reaper.HELD and found[100].parent_unread
    killer = Killer(root)
    with pytest.raises(actor_reaper.ParentUnreadable, match="the parent 300 of actor 100"):
        sweep(root, killer=killer)
    assert killer.calls == []


def test_an_actor_whose_own_second_read_fails_beside_its_parents_is_held(tmp_path, monkeypatch):
    """The scan missed the parent, then the actor's own stat failed once: no read says that anybody exited."""
    root = make_proc_root(tmp_path)
    make_proc(root, 300, ppid=1, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=150)
    make_proc(root, 100, ppid=300, starttime=900)
    _stat_reads(monkeypatch, {300: [None], 100: [(300, 900), None, (300, 900)]})

    found = {proc.pid: proc for proc in scan(root)}
    assert found[100].provenance == actor_reaper.HELD and found[100].parent_unread
    killer = Killer(root)
    _stat_reads(monkeypatch, {300: [None], 100: [(300, 900), None, (300, 900)]})
    with pytest.raises(actor_reaper.ParentUnreadable, match="the parent 300 of actor 100"):
        sweep(root, killer=killer)
    assert killer.calls == []


def test_a_parent_that_exited_during_the_scan_is_not_an_unread_parent(tmp_path, monkeypatch):
    """The kernel reparents an exited parent's children: the actor's own stat names its new parent."""
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=300, starttime=900)
    _stat_reads(monkeypatch, {100: [(300, 900), (1, 900)]})

    found = {proc.pid: proc for proc in scan(root)}
    assert found[100].provenance == actor_reaper.ORPHAN and not found[100].parent_unread
    assert found[100].ppid == 1


def test_the_reaper_command_names_an_unread_parent_and_signals_nothing(monkeypatch, capsys):
    def unread(**_kwargs):
        raise actor_reaper.ParentUnreadable(100, 300)

    monkeypatch.setattr(actor_reaper, "run_sweep", unread)
    assert actor_reaper.main(["--sweep"]) == 1
    err = capsys.readouterr().err
    assert "the parent 300 of actor 100 could not be read" in err and "nothing was signalled" in err


def test_a_real_signal_goes_through_a_pidfd_to_the_process_that_was_checked(monkeypatch):
    """On the real process table the signal reaches the checked process, and nothing when the check fails."""
    import subprocess
    import sys

    if not hasattr(os, "pidfd_open"):
        pytest.skip("no pidfd on this platform")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        starttime = pi.read_stat(child.pid)[1]
        target = actor_reaper.ActorProc(
            pid=child.pid, starttime=starttime, ppid=os.getpid(), gib=0.0, rss_gib=0.0,
            established=0, provenance=actor_reaper.ORPHAN, age_s=0.0, orphan_s=None, argv_tail="")
        opened: list[int] = []
        real_open = os.pidfd_open
        monkeypatch.setattr(os, "pidfd_open", lambda pid, *a: opened.append(pid) or real_open(pid, *a))
        monkeypatch.setattr(pi, "confirmed", lambda *_a: False)
        actor_reaper._signal(target, signal.SIGTERM, os.kill, proc_root=pi.PROC_ROOT, uid=os.getuid())
        assert opened == [child.pid] and child.poll() is None
        monkeypatch.setattr(pi, "confirmed", lambda *_a: True)
        actor_reaper._signal(target, signal.SIGTERM, os.kill, proc_root=pi.PROC_ROOT, uid=os.getuid())
        assert child.wait(timeout=10) == -signal.SIGTERM
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)


def test_reap_reports_a_local_box_whose_process_table_cannot_be_listed(monkeypatch, capsys):
    from dgx_monarch.cli import actor_sweep

    def unlisted(**_kwargs):
        raise pi.ProcListingError(errno.EIO, "Input/output error", "/proc")

    monkeypatch.setattr(actor_reaper, "run_sweep", unlisted)
    assert actor_sweep.reap_command(None) is False
    out = capsys.readouterr().out
    assert "local: actor sweep FAILED (cannot list the process table" in out
    assert "unaccounted for" in out


def _signal_with_pidfd_open(monkeypatch, err, *, confirmed=True) -> list[tuple[int, int]]:
    """Signal one target whose pidfd_open fails with ``err``; return the numeric kills."""
    target = actor_reaper.ActorProc(
        pid=43210, starttime=12345, ppid=1, gib=0.0, rss_gib=0.0,
        established=0, provenance=actor_reaper.ORPHAN, age_s=0.0, orphan_s=None, argv_tail="",
    )
    kills: list[tuple[int, int]] = []

    def fail_open(_pid: int) -> int:
        raise OSError(err, os.strerror(err))

    monkeypatch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig)))
    monkeypatch.setattr(os, "pidfd_open", fail_open, raising=False)
    monkeypatch.setattr(pi, "confirmed", lambda *_args: confirmed)
    actor_reaper._signal(target, signal.SIGTERM, os.kill, proc_root=pi.PROC_ROOT, uid=UID)
    return kills


@pytest.mark.parametrize("err", [errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EPERM])
def test_a_failed_pidfd_open_never_falls_back_to_a_numeric_signal(monkeypatch, err):
    """Out of descriptors is not a kernel without pidfds: the number may name another process."""
    assert _signal_with_pidfd_open(monkeypatch, err) == []


@pytest.mark.parametrize(("err", "reason"), [(errno.EMFILE, "Too many open files"), (errno.EPERM, "not permitted")])
@pytest.mark.parametrize("others", [0, 1])
def test_an_actor_that_no_signal_could_reach_is_not_said_to_have_survived_one(
    monkeypatch, tmp_path, capsys, err, reason, others,
):
    """From the real sweep to the line a person reads."""
    import subprocess

    from dgx_monarch.cli import actor_sweep
    from dgx_monarch.config import HostConfig

    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1, starttime=900)
    if others:
        make_proc(root, 101, ppid=1, starttime=901)
    sent: list[tuple[int, int]] = []
    handles: dict[int, int] = {}

    def open_handle(pid: int) -> int:
        if pid == 100:
            raise OSError(err, os.strerror(err))
        handle = os.open(os.devnull, os.O_RDONLY)
        handles[handle] = pid
        return handle

    # The made-up process folder stands in for the real one, so the sweep takes the handle route.
    monkeypatch.setattr(pi, "PROC_ROOT", str(root))
    monkeypatch.setattr(os, "pidfd_open", open_handle, raising=False)
    monkeypatch.setattr(signal, "pidfd_send_signal", lambda fd, sig: sent.append((handles[fd], sig)), raising=False)
    summary = sweep(root, killer=os.kill)
    assert (summary["reaped"], summary["killed"], summary["left"]) == (0, others, 1 + others)
    assert sent == [(101, signal.SIGTERM), (101, signal.SIGKILL)][:2 * others]

    stderr = capsys.readouterr().err
    assert f"no handle on process 100 ({os.strerror(err)}), so it was not killed" in stderr and reason in stderr
    result = subprocess.CompletedProcess([], 1, "ACTOR_SWEEP " + actor_reaper.summary_fields(summary) + "\n", stderr)
    assert actor_sweep.report_result(HostConfig("worker", LOOP_ADDRESS), result) is False
    said = capsys.readouterr().out
    assert "1 actor process(es) were not killed" in said and reason in said
    assert ("1 actor process(es) got SIGKILL and are still ending" in said and "dgxm reap again" in said) is bool(others)
    assert "reboot" not in said  # nothing shows that it is stuck


class Frees:
    """Kills nothing by itself. After the SIGKILL the processes change state look by look, then are gone."""

    def __init__(self, root: Path, looks: dict[int, str]):
        self.root, self.looks, self.killed, self.waits = root, looks, False, 0

    def __call__(self, _pid: int, sig: int) -> None:
        self.killed = self.killed or sig == signal.SIGKILL

    def sleep(self, _seconds: float) -> None:
        if not self.killed:
            return
        self.waits += 1
        for pid, states in self.looks.items():
            stat = self.root / str(pid) / "stat"
            if self.waits > len(states):
                stat.unlink(missing_ok=True)
            elif stat.exists():
                head, _, tail = stat.read_text().rpartition(") ")
                stat.write_text(f"{head}) {states[self.waits - 1]}{tail[1:]}")


def _sweep_that_frees(root: Path, looks: dict[int, str]) -> tuple[dict, Frees]:
    frees = Frees(root, looks)
    summary = actor_reaper.run_sweep(
        proc_root=str(root), uid=UID, self_pid=SELF_PID, loop_addresses=(LOOP_ADDRESS,),
        killer=frees, sleep=frees.sleep)
    return summary, frees


def test_a_large_actor_gets_the_time_that_freeing_its_memory_takes(tmp_path, capsys):
    """48 GiB is not free within the 5 s that a small one gets: it ends in the time its size is given."""
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1, anon_gib=48.0)
    small = int(actor_reaper.SWEEP_KILL_WAIT_S / actor_reaper.SWEEP_POLL_S)
    summary, frees = _sweep_that_frees(root, {100: "R" * (2 * small)})
    assert (summary["reaped"], summary["killed"], summary["left"]) == (1, 1, 0)
    assert small < frees.waits <= 2 * small + 1
    assert capsys.readouterr().err == ""


def test_the_longest_sweep_ends_before_its_callers_limit():
    from dgx_monarch.cli import actor_sweep

    longest = actor_reaper.SWEEP_TERM_WAIT_S + actor_reaper.SWEEP_KILL_WAIT_S + actor_reaper.SWEEP_FREE_MAX_S
    assert longest + 5 <= actor_sweep.SWEEP_TIMEOUT_S


@pytest.mark.parametrize(("states", "stuck"), [
    ("D" * 200, True), ("R" * 50 + "D" * 150, True), ("R" * 200, False), ("RD" * 100, False),
    ("D" * 50 + "R" * 150, False)])
def test_only_an_actor_that_stays_asleep_in_the_kernel_is_called_stuck(tmp_path, capsys, states, stuck):
    """One in uninterruptible sleep at every look at the end of the wait needs a reboot; another only time."""
    import subprocess

    from dgx_monarch.cli import actor_sweep
    from dgx_monarch.config import HostConfig

    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1, anon_gib=120.0)
    summary, _frees = _sweep_that_frees(root, {100: states})
    assert (summary["reaped"], summary["killed"], summary["left"]) == (0, 1, 1)
    result = subprocess.CompletedProcess(
        [], 1, "ACTOR_SWEEP " + actor_reaper.summary_fields(summary) + "\n", capsys.readouterr().err)
    assert actor_sweep.report_result(HostConfig("worker", LOOP_ADDRESS), result) is False
    said = capsys.readouterr().out
    assert ("1 actor process(es) got SIGKILL and are stuck in the kernel" in said and "reboot" in said) is stuck
    assert ("still ending" in said and "dgxm reap again" in said) is not stuck


@pytest.mark.parametrize(("state", "said"), [("D", "stuck in the kernel; a reboot"), ("R", "still ending")])
def test_a_reap_of_this_box_says_what_became_of_an_actor_that_is_left(tmp_path, monkeypatch, capsys, state, said):
    """Without a cluster.toml this is the only sweep, and Studio's reap runs it too."""
    from dgx_monarch.cli import actor_sweep

    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1, anon_gib=1.0)
    frees, sweep_box = Frees(root, {100: state * 200}), actor_reaper.run_sweep
    monkeypatch.setattr(actor_reaper, "run_sweep", lambda **_kwargs: sweep_box(
        proc_root=str(root), uid=UID, self_pid=SELF_PID, killer=frees, sleep=frees.sleep))
    assert actor_sweep.reap_command(None) is False
    told = capsys.readouterr()
    assert f"  local: 1 actor process(es) got SIGKILL and are {said}" in told.out
    assert ("process 100" in told.err) is (state == "D")


def test_a_thread_asleep_in_the_kernel_counts_for_its_process(tmp_path):
    root = make_proc_root(tmp_path)
    _zombie_leader(root, 100, tasks=(100, 107))
    assert pi.in_kernel_sleep(100, str(root)) is False
    (root / "100/task/107/stat").write_text("107 (python) D 1 0\n")
    assert pi.in_kernel_sleep(100, str(root)) is True


@pytest.mark.parametrize("state", ["Z", "X"])
def test_a_killed_actor_that_nobody_waits_for_counts_as_reaped(tmp_path, state):
    """Under a container whose process 1 collects nothing, an ended actor keeps its number for good."""
    root = make_proc_root(tmp_path)
    make_proc(root, 100, ppid=1)

    def ends(_pid: int, _sig: int) -> None:
        make_proc(root, 100, ppid=1, state=state, argv=(), env=())

    summary = sweep(root, killer=ends)
    assert (summary["reaped"], summary["killed"], summary["left"]) == (1, 0, 0)


@pytest.mark.parametrize("err", [errno.ENOSYS, errno.ENODEV, errno.EOPNOTSUPP])
def test_a_kernel_without_pidfds_still_signals_a_confirmed_target(monkeypatch, err):
    assert _signal_with_pidfd_open(monkeypatch, err) == [(43210, signal.SIGTERM)]
    assert _signal_with_pidfd_open(monkeypatch, err, confirmed=False) == []
