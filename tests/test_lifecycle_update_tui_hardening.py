"""Regression tests for retirement, liveness, lifecycle, setup, receipt, port probe, and TUI hardening."""
from __future__ import annotations

import http.client
import json
import os
import shutil
import subprocess
import urllib.request
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import (
    actor_liveness,
    comfy_ports,
    lifecycle,
    lifecycle_host,
    lifecycle_systemd,
    lifecycle_units,
    loop_lookup,
    operator_receipt,
    process_inspector,
    setup_services_evidence,
    setup_services_scripts,
    update_release_report,
)
from dgx_monarch.cli.update_types import Certainty, UpdateResult
from dgx_monarch.config import ClusterConfig, HostConfig
from dgx_monarch.studio import update_controller
from dgx_monarch.tui import data as tui_data


def test_actor_liveness_counts_unreadable_present_stat_as_unreadable(tmp_path):
    proc = tmp_path / "proc"
    (proc / "sys/kernel/random").mkdir(parents=True)
    (proc / "sys/kernel/random/boot_id").write_text("boot-1\n", encoding="ascii")
    pid_dir = proc / "5555"
    pid_dir.mkdir()
    (pid_dir / "status").write_text(f"Uid:\t{os.getuid()}\t{os.getuid()}\t{os.getuid()}\t{os.getuid()}\n", encoding="ascii")
    stat_file = pid_dir / "stat"
    stat_file.write_text("5555 (py) S " + " ".join(["0"] * 18 + ["123"]), encoding="ascii")
    stat_file.chmod(0o000)
    try:
        report = actor_liveness.liveness(proc_root=str(proc), uid=os.getuid(), self_pid=9999)
        assert report["unreadable"] >= 1
    finally:
        stat_file.chmod(0o600)


def test_manager_unit_check_fails_closed_when_systemctl_show_fails(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    fake = tools / "systemctl"
    fake.write_text("#!/bin/sh\nexit 1\n", encoding="ascii")
    fake.chmod(0o700)
    script = f"UNIT={tmp_path}/dgxm-worker.service\n" + lifecycle_systemd.manager_unit_check_shell(refuse_dropins=True)
    res = subprocess.run(
        ["bash", "-s"], input=script, capture_output=True, text=True,
        env={"PATH": f"{tools}:/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert res.returncode == 75
    assert lifecycle_systemd.MANAGER_VIEW_UNKNOWN in res.stdout.splitlines()


def test_install_systemd_reports_published_unit_when_lookup_fails_after_publish(monkeypatch, capsys):
    host = HostConfig("box", "tcp://192.0.2.10:26600")
    cfg = ClusterConfig(hosts=(host,), transport_security="trusted_fabric")
    calls = []
    monkeypatch.setattr(lifecycle, "locked_script", lambda _py, script, **_kw: script)
    monkeypatch.setattr(lifecycle, "sync_package", lambda _c, _h: True)

    def fake_run(_c, _h, script, timeout=60):
        calls.append(script)
        if len(calls) == 1:
            assert "dgxm_foreign_loop" in script
            return subprocess.CompletedProcess([], 0, "UNIT_ABSENT\n", "")
        return subprocess.CompletedProcess([], 75, f"UNIT_PUBLISHED\n{loop_lookup.LOOKUP_UNKNOWN}\n", "")

    monkeypatch.setattr(lifecycle, "run_on_host", fake_run)
    assert lifecycle_units.install_systemd(cfg) is None
    out = capsys.readouterr().out
    assert "nothing was changed there" not in out
    assert "new unit file is in place" in out


def test_operator_receipt_directory_close_error_marks_publication_unknown(tmp_path, monkeypatch):
    builder = operator_receipt.OperatorReceiptBuilder("update")
    builder.add_step("stage", "succeeded")
    receipt = builder.finish("succeeded")
    target = tmp_path / "receipts" / "r.json"

    real_close = os.close
    failed_once = {"done": False}

    def flaky_close(fd: int) -> None:
        if not failed_once["done"]:
            try:
                if os.path.samefile(f"/proc/self/fd/{fd}", target.parent):
                    failed_once["done"] = True
                    real_close(fd)
                    raise OSError(5, "simulated close EIO")
            except OSError as exc:
                if exc.errno == 5:
                    raise
        real_close(fd)

    monkeypatch.setattr(operator_receipt.os, "close", flaky_close)
    with pytest.raises(OSError) as exc_info:
        operator_receipt.write_receipt(receipt, target)
    assert operator_receipt.publication_uncertain(exc_info.value) is True
    assert target.is_file()
    assert str(target) in (operator_receipt.uncertain_receipt_note(exc_info.value) or "")

    root = tmp_path / "ctrl"
    root.mkdir(mode=0o700)
    monkeypatch.setattr(
        operator_receipt,
        "write_receipt",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            operator_receipt._uncertain_publication_error("close failed", target)),
    )
    update_controller._publish(root, UpdateResult(0, "ok", "ok", receipt), str(target))
    pub = update_controller.receipt_publication({"path": str(root)}, str(target))
    assert pub is not None and pub["state"] == "unknown"


@pytest.mark.parametrize("rollback_refused", [True, False], ids=["receipt-left", "receipt-removed"])
def test_operator_receipt_rollback_that_leaves_the_receipt_marks_publication_unknown(
    tmp_path, monkeypatch, rollback_refused,
):
    """A failure after the link rolls the receipt back; one the rollback could not remove may still be read."""
    builder = operator_receipt.OperatorReceiptBuilder("update")
    builder.add_step("stage", "succeeded")
    receipt = builder.finish("succeeded")
    target = tmp_path / "receipts" / "r.json"
    real_fsync, real_unlink_owned = os.fsync, operator_receipt._unlink_owned
    failed = {"fsync": False}

    def failing_fsync(fd: int) -> None:
        if not failed["fsync"] and target.exists() and os.path.samefile(f"/proc/self/fd/{fd}", target.parent):
            failed["fsync"] = True
            raise OSError(5, "simulated directory fsync EIO")
        real_fsync(fd)

    def refusing_unlink(directory_fd: int, name: str, identity: tuple[int, int]) -> bool:
        if failed["fsync"] and rollback_refused:
            raise PermissionError(1, "simulated rollback refusal")
        return real_unlink_owned(directory_fd, name, identity)

    monkeypatch.setattr(operator_receipt.os, "fsync", failing_fsync)
    monkeypatch.setattr(operator_receipt, "_unlink_owned", refusing_unlink)
    with pytest.raises(OSError) as exc_info:
        operator_receipt.write_receipt(receipt, target)
    assert failed["fsync"]
    assert operator_receipt.publication_uncertain(exc_info.value) is rollback_refused
    assert target.is_file() is rollback_refused


def test_foreign_loop_returns_unknown_when_proc_status_unreadable_while_pid_exists(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    fake_pgrep = tools / "pgrep"
    fake_pgrep.write_text("#!/bin/sh\necho 1\n", encoding="ascii")
    fake_pgrep.chmod(0o700)
    fake_awk = tools / "awk"
    fake_awk.write_text("#!/bin/sh\nexit 1\n", encoding="ascii")
    fake_awk.chmod(0o700)
    script = loop_lookup.loop_lookup_shell() + "\ndgxm_foreign_loop 'pattern'; echo RC=$?\n"
    res = subprocess.run(
        ["bash", "-s"], input=script, capture_output=True, text=True,
        env={"PATH": f"{tools}:/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert "RC=2" in res.stdout


def test_process_inspector_reads_sibling_thread_for_zombie_leader(tmp_path):
    proc = tmp_path / "proc"
    (proc / "sys/kernel/random").mkdir(parents=True)
    (proc / "sys/kernel/random/boot_id").write_text("boot-xyz\n", encoding="ascii")
    pid = proc / "200"
    sib = pid / "task" / "201"
    sib.mkdir(parents=True)
    uid = os.getuid()
    (pid / "status").write_text(f"Uid:\t{uid}\t{uid}\t{uid}\t{uid}\n", encoding="ascii")
    (pid / "stat").write_text("200 (python) Z " + " ".join(["0"] * 18 + ["999"]), encoding="ascii")
    (pid / "cmdline").write_bytes(b"")
    (pid / "environ").write_bytes(b"")
    (sib / "cmdline").write_bytes(b"python\0-m\0monarch._src.actor.bootstrap_main\0")
    (sib / "environ").write_bytes(b"HYPERACTOR_MESH_BOOTSTRAP_MODE=1\0DGXM_PYTHONPATH=/x\0")

    report = process_inspector.scan(uid, proc=proc)
    assert report["status"] == "ok"
    assert [row["pid"] for row in report["actors"]] == [200]


def test_setup_services_evidence_rejects_bool_ordinal_non_str_not_owned_and_contradiction():
    marker = setup_services_scripts.STATE_MARKER
    base = {
        "ordinal": 1,
        "unit_absent": True,
        "systemd_inactive": True,
        "worker_absent": True,
        "listener_absent": True,
        "actors_absent": True,
        "source_absent": True,
        "systemd_available": True,
        "enablement_absent": True,
        "overrides_absent": True,
        "override_paths": [],
        "override_not_owned": [],
    }
    for bad in (
        {**base, "ordinal": True},
        {**base, "override_paths": ["/etc/a"], "override_not_owned": [["bad"]]},
        {**base, "override_paths": ["/etc/a"], "overrides_absent": True},
    ):
        reply = marker + json.dumps(bad) + "\n"
        parsed = setup_services_evidence.ownership_from_reply(reply, 1, "box", marker)
        assert parsed.verdict(install_service=True) is setup_services_evidence.ServiceCertainty.UNKNOWN


def test_update_release_report_distinguishes_final_host_unknown_and_prior_start_unknown(capsys):
    h1, h2 = HostConfig("one", "tcp://192.0.2.1:26600"), HostConfig("two", "tcp://192.0.2.2:26600")
    slot = SimpleNamespace(activation_attempted=2, installations={}, token="u-111111111111-2222222222222222")  # noqa: S106
    update_release_report.report_activation([h1, h2], slot, Certainty.UNKNOWN)
    err = capsys.readouterr().err
    assert "may run different releases" in err

    update_release_report.report_prior_start([(h1, Certainty.UNKNOWN), (h2, Certainty.FAILED)])
    err = capsys.readouterr().err
    assert "did not start on: two" in err
    assert "could not be confirmed running on: one" in err


def test_owned_listener_probe_requires_exact_socket_line_and_fails_closed_on_unreadable_stat(tmp_path):
    proc = tmp_path / "proc"
    (proc / "net").mkdir(parents=True)
    # 127.0.0.1:26600 -> 0100007F:67E8
    (proc / "net/tcp").write_text(
        "  sl  local_address rem_address st tx_queue rx_queue tr tm->when retrnsmt uid timeout inode\n"
        "   0: 0100007F:67E8 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 98765\n",
        encoding="ascii",
    )
    pid = proc / "300"
    (pid / "fd").mkdir(parents=True)
    (pid / "stat").write_text("300 (python) S " + " ".join(["0"] * 18 + ["555"]), encoding="ascii")
    # Spoofed regular path containing socket:[98765] substring must NOT match.
    (pid / "fd/3").symlink_to(str(tmp_path / "fake/socket:[98765]/file"))
    tools = tmp_path / "bin"
    tools.mkdir()
    pgrep = tools / "pgrep"
    pgrep.write_text("#!/bin/sh\necho 300\n", encoding="ascii")
    pgrep.chmod(0o700)

    host = HostConfig("box", "tcp://127.0.0.1:26600")
    shell = lifecycle_host.owned_listener_probe_shell(host, "pat", proc_root=str(proc))
    res = subprocess.run(
        ["bash", "-s"], input=shell + "\ndgxm_owned_listener_ready; echo RC=$?\n",
        capture_output=True, text=True, env={"PATH": f"{tools}:/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert "RC=1" in res.stdout

    # Unreadable stat while PID dir exists must return 2 (unknown), not 1.
    (pid / "stat").chmod(0o000)
    try:
        res2 = subprocess.run(
            ["bash", "-s"], input=shell + "\ndgxm_owned_listener_ready; echo RC=$?\n",
            capture_output=True, text=True, env={"PATH": f"{tools}:/usr/bin:/bin", "HOME": str(tmp_path)},
        )
        assert "RC=2" in res2.stdout
    finally:
        (pid / "stat").chmod(0o600)

    # A descriptor that exists but whose link cannot be read may be the listener: unknown, not absent.
    (pid / "fd/4").symlink_to("socket:[98765]")
    real_readlink = shutil.which("readlink")
    readlink = tools / "readlink"
    readlink.write_text(
        "#!/bin/sh\nstatus=0\nzero=\nfor arg in \"$@\"; do\n  case \"$arg\" in\n    --) ;;\n    -z) zero=-z;;\n"
        "    */fd/4) status=1;;\n"
        f"    *) {real_readlink} $zero -- \"$arg\" || status=1;;\n  esac\ndone\nexit $status\n", encoding="ascii")
    readlink.chmod(0o700)
    res3 = subprocess.run(
        ["bash", "-s"], input=shell + "\ndgxm_owned_listener_ready; echo RC=$?\n",
        capture_output=True, text=True, env={"PATH": f"{tools}:/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert "RC=2" in res3.stdout


def test_comfy_ports_treats_incomplete_read_as_unknown(monkeypatch):
    def broken_open(_url, timeout=None):
        raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(urllib.request, "urlopen", broken_open)
    assert comfy_ports._confirmed_driver("127.0.0.1:8188") is None


def test_tui_ring_store_load_raises_value_error_on_huge_integer_timestamp(tmp_path):
    rec = tmp_path / "huge.jsonl"
    rec.write_text('{"t": ' + ("9" * 400) + "}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":1: recording row"):
        tui_data.RingStore.load(str(rec))
