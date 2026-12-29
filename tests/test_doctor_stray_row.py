"""Doctor's stray row for the other hosts.

A failed bring-up's late spawn runs on under a live Worker loop with no client
(docs/TROUBLESHOOTING.md #65). Its driver marker names the driver by pid and
start time, which mean something only on the box and boot that planted them,
so the doctor on that box judges every host's loop children: its own from its
process table, the others from the line its per-host probe prints. The probe
runs here against a synthetic proc tree in a plain Python subprocess; nothing
starts a Worker loop or a Monarch process.
"""
from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import test_doctor_listener_generation as generation
from dgx_monarch import TORCHMONARCH_PIN, actor_lifetime, client_lease
from dgx_monarch.cli import doctor, stray_actors
from dgx_monarch.cli.probe_certainty import WARN
from test_actor_reaper import (
    CONTAINER_SPACE,
    HOST_SPACE,
    LOOP_ARGV,
    OWNED_ENV,
    SPAWNER_ENV,
    in_space,
    make_proc,
    make_proc_root,
    planted,
)

cluster_rig = generation.cluster_rig
PREFIX = stray_actors.PROBE_PREFIX
# Above the kernel's largest pid_max (2**22), so no process here has it.
GONE_PID = 2**22 + 4242


def _probe(proc_root: str) -> str:
    result = subprocess.run(
        [sys.executable, "-I", "-c", stray_actors.probe_source(proc_root)],
        capture_output=True, text=True, timeout=60, check=True)
    return result.stdout.strip()


def test_the_probe_lists_each_loop_child_with_its_marker_and_boot(tmp_path):
    root = make_proc_root(tmp_path)  # boot "boot-abc"
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 400, argv=("/venv/bin/python", "main.py"), env=SPAWNER_ENV, starttime=200)
    make_proc(root, 100, ppid=300, driver="777:150",
              env=(*OWNED_ENV, "DGXM_DRIVER_BOOT=boot-abc"))
    make_proc(root, 101, ppid=300)  # no marker
    make_proc(root, 102, ppid=300, env=None)  # an environ that will not open
    make_proc(root, 103, ppid=400, driver="777:150")  # not a loop's child
    make_proc(root, 104, ppid=300, argv=("/venv/bin/python", "-m", "other"))  # not an actor
    # The command line every actor of this release starts with.
    make_proc(root, 105, ppid=300, argv=("/venv/bin/python", *actor_lifetime.start_args()),
              driver="777:150", env=(*OWNED_ENV, "DGXM_DRIVER_BOOT=boot-abc"))
    line = _probe(str(root))
    head, _sep, items = line.removeprefix(PREFIX).partition(" ")
    assert line.startswith(PREFIX) and head == "boot=boot-abc"
    assert sorted(items.split(",")) == [
        "100/777:150/boot-abc", "101/none/none", "102/unread/unread", "105/777:150/boot-abc"]


def test_a_process_name_cut_inside_a_character_does_not_end_the_probe(tmp_path):
    """The kernel keeps 15 bytes of a name, so any process of the user can carry half a character."""
    root = make_proc_root(tmp_path)
    make_proc(root, 300, argv=LOOP_ARGV, env=SPAWNER_ENV, starttime=100)
    make_proc(root, 100, ppid=300, driver="777:150", env=(*OWNED_ENV, "DGXM_DRIVER_BOOT=boot-abc"))
    make_proc(root, 500, argv=("/usr/bin/player",), env=SPAWNER_ENV, starttime=300)
    stat = root / "500" / "stat"
    cut = "\u97f3\u697d\u518d\u751f\u6a5f".encode()[:14]
    stat.write_bytes(stat.read_bytes().replace(b"(", b"(" + cut, 1))
    assert _probe(str(root)) == f"{PREFIX}boot=boot-abc 100/777:150/boot-abc"


def test_a_probe_that_cannot_list_says_unread(tmp_path):
    assert _probe(str(tmp_path / "missing")) == PREFIX + "unread"


def test_the_probe_names_its_scope_as_the_driver_plants_it(tmp_path):
    """Said twice, in the probe and in the module: on this machine's own table both must agree."""
    marker: dict[str, str] = {}
    client_lease.plant_driver_marker(marker)
    head, _sep, _items = _probe("/proc").removeprefix(PREFIX).partition(" ")
    assert head == "boot=" + marker["DGXM_DRIVER_BOOT"]
    with open("/proc/sys/kernel/random/boot_id", encoding="utf-8") as handle:
        assert marker["DGXM_DRIVER_BOOT"] == f"{handle.read().strip()}@{os.readlink('/proc/self/ns/pid')}"
    root = make_proc_root(tmp_path)
    in_space(root, CONTAINER_SPACE)
    assert _probe(str(root)) == f"{PREFIX}boot=boot-abc@{CONTAINER_SPACE}"


def _rows(tmp_path, line: str, *, boot: str | None = "boot-abc", space: str | None = None):
    root = make_proc_root(tmp_path)
    if space is not None:
        in_space(root, space)
    if boot is None:
        (root / "sys/kernel/random/boot_id").unlink()
    make_proc(root, 400, argv=("/venv/bin/python", "main.py"), env=SPAWNER_ENV, starttime=200)
    return stray_actors.host_rows("h2", ["noise", line], proc_root=str(root))


def test_another_hosts_child_whose_driver_is_gone_here_warns(tmp_path):
    rows = _rows(tmp_path, PREFIX + "boot=boot-h2 10/777:150/boot-abc,11/400:200/boot-abc")
    assert len(rows) == 1
    status, name, detail = rows[0]
    assert (status, name) == (WARN, "h2 stray actor procs")
    assert "1 actor process(es)" in detail and "on h2" in detail and "pids 10)" in detail
    assert "`dgxm restart` ends them all now" in detail


def test_a_driver_in_a_container_is_judged_only_from_inside_it(monkeypatch, tmp_path):
    """The container shares the boot id of the host whose Workers it uses.

    Only the process namespace says that the host is not the box the driver ran on:
    the doctor on another table keeps quiet, and the one beside that driver names the
    stray on the host, which the host's own rows cannot.
    """
    inside, outside = (
        planted(monkeypatch, "777:150", space)[-1].removeprefix("DGXM_DRIVER_BOOT=")
        for space in (CONTAINER_SPACE, HOST_SPACE))
    items = f"10/777:150/{inside},11/400:200/{inside},12/777:150/{outside}"
    rows = _rows(tmp_path / "inside", f"{PREFIX}boot={outside} {items}", space=CONTAINER_SPACE)
    assert [name for _status, name, _detail in rows] == ["h2 stray actor procs"]
    assert "1 actor process(es)" in rows[0][2] and "pids 10)" in rows[0][2]
    away = f"10/777:150/{inside}"
    assert _rows(tmp_path / "host", f"{PREFIX}boot=boot-h2 {away}", space=HOST_SPACE) == []


def test_the_row_says_what_is_true_of_every_stray_it_lists(tmp_path):
    """A killed ComfyUI leaves leased actors that exit at their lease; no bring-up failed
    there. A stray its driver never leased exits at its first-lease deadline, unless an
    older Worker package set it up or an older driver started it. The row says the
    driver is gone and the rule for each case."""
    rows = _rows(tmp_path, PREFIX + "boot=boot-h2 10/777:150/boot-abc")
    local = stray_actors._row(stray_actors.ROW_NAME, "this box", [11])
    for _status, _name, detail in (rows[0], local):
        assert "were started by a driver that is gone" in detail
        assert "a ComfyUI that was killed" in detail
        assert "One its driver leased exits when that lease runs out" in detail
        assert "one it never leased exits at its first-lease deadline" in detail
        assert "unless an older Worker package set it up or an older driver started it" in detail
        assert detail.endswith("`dgxm restart` ends them all now, and every other render on these Workers "
                               "with them, so finish those first")
        assert "Each exits by itself" not in detail


def test_a_marker_doctor_cannot_judge_says_nothing(tmp_path):
    for items in ("10/400:200/boot-abc",       # the driver lives here
                  "10/777:150/boot-other",     # another box or boot planted it
                  "10/777:150/none",           # an older driver planted no boot
                  "10/none/none", "10/unread/unread", "10/777:150", "x/777:150/boot-abc", ""):
        assert _rows(tmp_path / items.replace("/", "_"), PREFIX + "boot=boot-h2 " + items) == []


def test_no_line_an_unread_line_this_box_or_no_boot_here_says_nothing(tmp_path):
    gone = "10/777:150/boot-abc"
    assert _rows(tmp_path / "a", "dgxm_other=1") == []
    assert _rows(tmp_path / "b", PREFIX + "unread") == []
    # This box's own children: local_rows reports them, once.
    assert _rows(tmp_path / "c", PREFIX + "boot=boot-abc " + gone) == []
    assert _rows(tmp_path / "d", PREFIX + "boot=boot-h2 " + gone, boot=None) == []


def test_the_boot_variable_is_the_one_the_driver_plants():
    assert stray_actors.DRIVER_BOOT_ENV == client_lease.DRIVER_BOOT_ENV


def _host_script(cluster_rig, stdout: str, returncode: int = 0) -> tuple[list[dict], str]:
    sent: list[str] = []

    def run(_config, _host, script, **_kwargs):
        sent.append(script)
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")

    cluster_rig.setattr(doctor, "run_on_host", run)
    rows = doctor._doctor_rows(generation._config(generation.ADDRESS))
    return rows, next(script for script in sent if "<<'EOF'" in script)


def test_doctor_runs_the_probe_on_each_host_and_prints_its_stray(cluster_rig, capsys):
    cluster_rig.setattr(stray_actors.pi, "boot_id", lambda *_args: "boot-here")
    marker: dict[str, str] = {}
    client_lease.plant_driver_marker(marker)
    stdout = (f"torchmonarch={TORCHMONARCH_PIN} torch=2.test comfy=True nccl_proto=unset\n"
              f"{PREFIX}boot=boot-h1 2468/{GONE_PID}:150/{marker['DGXM_DRIVER_BOOT']}\n")
    rows, script = _host_script(cluster_rig, stdout)
    capsys.readouterr()
    row = next(r for r in rows if r["name"] == "h1 stray actor procs")
    assert row["status"] == WARN and "2468" in row["detail"] and "on h1" in row["detail"]
    # The snippet rides in the heredoc the host runs, and the whole program compiles.
    program = script.split("<<'EOF'\n", 1)[1].rsplit("\nEOF", 1)[0]
    assert "_stray_children()" in program
    compile(program, "<doctor-host-probe>", "exec", dont_inherit=True)


def test_a_host_whose_check_failed_gets_no_stray_row(cluster_rig, capsys):
    cluster_rig.setattr(stray_actors.pi, "boot_id", lambda *_args: "boot-here")
    marker: dict[str, str] = {}
    client_lease.plant_driver_marker(marker)
    line = f"{PREFIX}boot=boot-h1 2468/{GONE_PID}:150/{marker['DGXM_DRIVER_BOOT']}\n"
    rows, _script = _host_script(cluster_rig, line, returncode=255)
    capsys.readouterr()
    assert not [r for r in rows if r["name"].endswith("stray actor procs")]
