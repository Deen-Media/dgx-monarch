"""Require one named doctor row per health probe, including failed probes.

Missing or broken tools must produce a row so the reported check count does
not silently omit unobserved health checks.
"""
from __future__ import annotations

import subprocess
import sys
import types

import pytest

from dgx_monarch.cli import doctor


def _row(rows, name):
    return next(r for r in rows if r["name"] == name)


def _stub_no_cuda_torch(monkeypatch):
    """Stub torch with no CUDA device, so the GPU rows take their no-device branch."""
    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", torch_stub)


def test_sageattention_row_present_when_torch_itself_is_unimportable(monkeypatch):
    # sys.modules[name] = None is the standard way to make `import name`
    # raise ImportError without touching builtins.__import__.
    monkeypatch.setitem(sys.modules, "torch", None)
    rows = doctor._spark_health_rows(None)
    row = _row(rows, "sageattention")
    assert row["status"] == doctor._WARN
    assert "probe unavailable" in row["detail"]


def test_sageattention_row_present_when_no_cuda_device(monkeypatch):
    _stub_no_cuda_torch(monkeypatch)
    rows = doctor._spark_health_rows(None)
    row = _row(rows, "sageattention")
    assert row["status"] == doctor._OK
    assert "no CUDA device" in row["detail"]


def _stub_cuda_torch(monkeypatch):
    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", torch_stub)


class _SageImportFails:
    """A finder that makes `import sageattention` raise the given error."""

    def __init__(self, error):
        self.error = error

    def find_spec(self, name, path=None, target=None):
        if name == "sageattention":
            raise self.error
        return None


@pytest.mark.parametrize("error", [
    # An extension built against an earlier torch: the loader names no module.
    ImportError("_fused.so: undefined symbol: _ZN3c106detail14torchCheckFailEPKcS2_jRKSs"),
    # The package is there, but one of its own parts or dependencies is not.
    ModuleNotFoundError("No module named 'sageattention._qattn_sm90'", name="sageattention._qattn_sm90"),
    ModuleNotFoundError("No module named 'triton'", name="triton"),
], ids=["stale-abi", "missing-part", "missing-dependency"])
def test_an_installed_sage_that_cannot_import_is_a_failure(monkeypatch, error):
    # ComfyUI reads only an ImportError naming sageattention itself as "not
    # installed"; anything else stops its launch under --use-sage-attention.
    from dgx_monarch.cli import doctor_probes

    _stub_cuda_torch(monkeypatch)
    monkeypatch.delitem(sys.modules, "sageattention", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_SageImportFails(error), *sys.meta_path])
    status, name, detail = doctor_probes.sage_kernel_row(sys.executable)
    assert (status, name) == (doctor._FAIL, "sageattention")
    assert detail.startswith("installed but broken on this torch")
    assert "rebuild sageattention against the installed torch" in detail


def test_a_sage_that_is_not_installed_stays_ok(monkeypatch):
    from dgx_monarch.cli import doctor_probes

    _stub_cuda_torch(monkeypatch)
    absent = ModuleNotFoundError("No module named 'sageattention'", name="sageattention")
    monkeypatch.delitem(sys.modules, "sageattention", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_SageImportFails(absent), *sys.meta_path])
    status, _name, detail = doctor_probes.sage_kernel_row(sys.executable)
    assert status == doctor._OK
    assert detail.startswith("not installed")


def test_the_fallback_count_reads_the_driver_log_a_line_at_a_time(monkeypatch, tmp_path):
    # The log can grow for months; the row must never hold all of it at once.
    import io

    from dgx_monarch.cli import doctor_probes

    lines = ["Error running sage attention: boom\n", "Error running sage attention: "
             "Unsupported head_dim 72\n", "ordinary line\n"] * 3

    class _LineStream(io.StringIO):
        def read(self, *_args):
            raise AssertionError("the row read the whole log at once")

        def readlines(self, *_args):
            raise AssertionError("the row read the whole log at once")

    log = tmp_path / "driver.log"
    log.write_text("".join(lines))
    monkeypatch.setattr(doctor_probes, "open", lambda *_a, **_kw: _LineStream("".join(lines)),
                        raising=False)
    status, _name, detail = doctor_probes.sage_fallback_row(str(log))
    assert status == doctor._WARN
    assert detail.startswith("3 real fallback(s)")


def test_default_doctor_never_dispatches_cuda_or_sage_work(monkeypatch):
    calls: list[str] = []

    def forbidden(name):
        def trap(*_args, **_kwargs):
            calls.append(name)
            raise AssertionError(f"passive doctor dispatched {name}")

        return trap

    torch_stub = types.ModuleType("torch")
    torch_stub.randn = forbidden("torch.randn")
    torch_stub.matmul = forbidden("torch.matmul")
    torch_stub.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_name=forbidden("torch.cuda.get_device_name"),
        synchronize=forbidden("torch.cuda.synchronize"),
    )
    sage_stub = types.ModuleType("sageattention")
    sage_stub.sageattn = forbidden("sageattention.sageattn")
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "sageattention", sage_stub)
    # A blind busy check (gpu_busy returns None) keeps the kernel probe passive.
    from dgx_monarch.cli import doctor_probes

    monkeypatch.setattr(doctor_probes, "gpu_busy", lambda: None)
    monkeypatch.setattr(doctor_probes, "run_kernel_probe", forbidden("kernel subprocess"))

    rows = doctor._spark_health_rows(None)

    assert calls == []
    sage = [row for row in rows if row["name"] == "sageattention"]
    clock = [row for row in rows if row["name"] == "GPU clock under load"]
    assert len(sage) == len(clock) == 1
    assert sage[0]["status"] == doctor._WARN
    assert clock[0]["status"] == doctor._WARN
    assert "NOT RUN" in sage[0]["detail"]
    assert "NOT RUN" in clock[0]["detail"]


def test_python_dev_headers_row_present_when_sysconfig_fails(monkeypatch):
    _stub_no_cuda_torch(monkeypatch)
    import sysconfig

    def boom():
        raise RuntimeError("no sysconfig paths on this build")

    monkeypatch.setattr(sysconfig, "get_paths", boom)
    rows = doctor._spark_health_rows(None)
    row = _row(rows, "python dev headers")
    assert row["status"] == doctor._WARN
    assert "probe unavailable" in row["detail"]


@pytest.mark.parametrize("reader", ["doctor", "sol"])
def test_the_header_rows_read_the_folder_triton_compiles_against(monkeypatch, tmp_path, reader):
    # Debian's system Python defaults to its own posix_local scheme; Triton
    # (and the INT8 GEMM row) read posix_prefix there, so every row must too.
    import sysconfig

    from dgx_monarch.cli import doctor_probes, sol_attn_prerequisites

    local, prefix = tmp_path / "local", tmp_path / "prefix"
    local.mkdir()
    prefix.mkdir()
    (prefix / "Python.h").write_text("/* header */")
    folders = {"posix_local": str(local), "posix_prefix": str(prefix)}
    monkeypatch.setattr(sysconfig, "get_default_scheme", lambda: "posix_local")
    monkeypatch.setattr(sysconfig, "get_paths",
                        lambda scheme="posix_local", *_a, **_kw: {"include": folders[scheme]})
    if reader == "doctor":
        assert doctor_probes.python_headers_row()[0] == doctor._OK
    else:
        assert sol_attn_prerequisites.header_state() == "present"


def test_board_hotspots_row_present_when_the_verdict_raises(monkeypatch):
    _stub_no_cuda_torch(monkeypatch)

    def raiser():
        raise RuntimeError("hwmon reader blew up")

    monkeypatch.setattr(doctor, "board_hotspot_verdict", raiser)
    rows = doctor._spark_health_rows(None)
    named = [r for r in rows if r["name"] == "board hotspots"]
    assert len(named) == 1
    assert named[0]["status"] == doctor._WARN
    assert "probe unavailable" in named[0]["detail"]


def test_board_hotspots_row_is_not_a_warn_when_the_box_exposes_no_sensors(monkeypatch):
    _stub_no_cuda_torch(monkeypatch)
    detail = ("no temperature sensors on this box: nothing readable under "
              "/sys/class/hwmon and `sensors` added none.")
    monkeypatch.setattr(doctor, "board_hotspot_verdict", lambda: (False, detail))
    row = _row(doctor._spark_health_rows(None), "board hotspots")
    assert row["status"] == doctor._OK
    assert row["detail"] == detail


def test_board_hotspots_row_warns_when_a_sensor_is_at_the_hazard_threshold(monkeypatch):
    _stub_no_cuda_torch(monkeypatch)
    detail = "1 of 15 sensors at or above 90 C: hwmon0/acpitz/temp6 90.0 C"
    monkeypatch.setattr(doctor, "board_hotspot_verdict", lambda: (True, detail))
    row = _row(doctor._spark_health_rows(None), "board hotspots")
    assert row["status"] == doctor._WARN
    assert row["detail"] == detail


def test_board_hotspots_row_needs_no_sensors_binary(monkeypatch):
    # The unstubbed verdict runs against this box's real /sys/class/hwmon.
    # No count is asserted: a container with no hwmon tree lands on the
    # information row, which also carries no `probe unavailable`.
    _stub_no_cuda_torch(monkeypatch)
    real_run = subprocess.run

    def fake_run(cmd, **kwargs):
        if cmd and cmd[0] == "sensors":
            raise FileNotFoundError("sensors: command not found")
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)
    row = _row(doctor._spark_health_rows(None), "board hotspots")
    assert row["status"] in (doctor._OK, doctor._WARN)
    assert "probe unavailable" not in row["detail"]


def _stub_orphan_report(monkeypatch, result):
    from dgx_monarch.cli import actor_reaper

    def report(**_kwargs):
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(actor_reaper, "orphan_report", report)


def _orphan(pid=117707, gib=49.1, provenance="orphan", established=0):
    from dgx_monarch.cli.actor_reaper import ActorProc

    return ActorProc(
        pid=pid, starttime=900, ppid=1, gib=gib, rss_gib=gib,
        established=established, provenance=provenance, age_s=22320.0,
        orphan_s=None, argv_tail="-m monarch._src.actor.bootstrap_main",
    )


def test_orphaned_actor_row_present_when_the_probe_raises(monkeypatch):
    _stub_no_cuda_torch(monkeypatch)
    _stub_orphan_report(monkeypatch, PermissionError("procfs unreadable"))
    row = _row(doctor._spark_health_rows(None), "orphaned actor procs")
    assert row["status"] == doctor._WARN
    assert "unobserved" in row["detail"]
    assert "PermissionError" not in row["detail"]


def test_orphaned_actor_row_warns_and_names_the_pid_and_size(monkeypatch):
    from dgx_monarch.cli.actor_reaper import OrphanReport

    _stub_no_cuda_torch(monkeypatch)
    _stub_orphan_report(monkeypatch, OrphanReport(
        tracked=2, attached=1, orphans=(_orphan(),)))
    row = _row(doctor._spark_health_rows(None), "orphaned actor procs")
    assert row["status"] == doctor._WARN
    assert "117707" in row["detail"]
    assert "49.1 GiB" in row["detail"]
    assert "age 6h12m" in row["detail"]
    # The sweep spares a live actor; a restart would end another client's render.
    assert "dgxm reap" in row["detail"] and "dgxm restart" not in row["detail"]


def test_orphaned_actor_row_is_ok_when_every_actor_has_a_client(monkeypatch):
    from dgx_monarch.cli.actor_reaper import OrphanReport

    _stub_no_cuda_torch(monkeypatch)
    _stub_orphan_report(monkeypatch, OrphanReport(tracked=2, attached=2, orphans=()))
    row = _row(doctor._spark_health_rows(None), "orphaned actor procs")
    assert row["status"] == doctor._OK
    assert "2 tracked, 2 attached" in row["detail"]


def test_a_stray_actor_under_a_live_loop_warns_with_its_pid_and_the_command(monkeypatch):
    """Doctor read 0 failures beside two stray bring-up processes on the pair."""
    from dgx_monarch.cli import stray_actors
    from dgx_monarch.cli.actor_reaper import OrphanReport

    _stub_no_cuda_torch(monkeypatch)
    _stub_orphan_report(monkeypatch, OrphanReport(tracked=1, attached=0, orphans=()))
    monkeypatch.setattr(stray_actors, "strays", lambda **_k: (_orphan(pid=2468, provenance="loop_child"),))
    row = _row(doctor._spark_health_rows(None), "stray actor procs")
    assert row["status"] == doctor._WARN
    assert "2468" in row["detail"] and "`dgxm restart` ends them all now" in row["detail"]
    monkeypatch.setattr(stray_actors, "strays", lambda **_k: ())
    assert not [r for r in doctor._spark_health_rows(None) if r.get("name") == "stray actor procs"]


def test_orphaned_actor_probe_is_read_only_against_the_real_proc(monkeypatch):
    # The unstubbed probe runs in these tests and in test_cli's real `doctor`
    # invocation, so it must never signal anything. The calls are kept, not
    # refused: doctor answers any error of the probe with a WARN row.
    _stub_no_cuda_torch(monkeypatch)
    signals = []
    for name in ("os.kill", "os.killpg", "signal.pidfd_send_signal"):
        monkeypatch.setattr(name, lambda *args, _name=name, **_kwargs: signals.append((_name, *args)))
    row = _row(doctor._spark_health_rows(None), "orphaned actor procs")
    assert row["status"] in (doctor._OK, doctor._WARN) and "unobserved" not in row["detail"]
    assert signals == []


def _break_command(monkeypatch, name):
    """Make one shelled-out probe fail while the rest of the run proceeds."""
    real_run = subprocess.run

    def fake_run(cmd, **kwargs):
        if cmd and cmd[0] == name:
            raise FileNotFoundError(f"{name}: command not found")
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)


def test_unexpected_shutdown_row_warns_when_the_boot_records_are_unreadable(monkeypatch):
    _stub_no_cuda_torch(monkeypatch)
    _break_command(monkeypatch, "last")
    row = _row(doctor._spark_health_rows(None), "unexpected shutdowns")
    assert row["status"] == doctor._WARN
    assert "unobserved" in row["detail"]
    assert "FileNotFoundError" not in row["detail"]


def test_co_resident_row_warns_when_nvidia_smi_is_missing(monkeypatch):
    _stub_no_cuda_torch(monkeypatch)
    _break_command(monkeypatch, "nvidia-smi")
    row = _row(doctor._spark_health_rows(None), "co-resident GPU procs")
    assert row["status"] == doctor._WARN
    assert "unobserved" in row["detail"]
    assert "FileNotFoundError" not in row["detail"]


def test_gpu_clock_row_warns_when_torch_itself_is_unimportable(monkeypatch):
    """A box that cannot import torch reads WARN, and one that can reads WARN
    too (the passive doctor runs no synthetic load). An OK here would make the
    broken box look healthier than the working one."""
    monkeypatch.setitem(sys.modules, "torch", None)
    row = _row(doctor._spark_health_rows(None), "GPU clock under load")
    assert row["status"] == doctor._WARN
    assert "unobserved" in row["detail"]
    assert "ImportError" not in row["detail"]


def test_gpu_clock_row_is_ok_only_when_the_absent_device_was_observed(monkeypatch):
    _stub_no_cuda_torch(monkeypatch)
    row = _row(doctor._spark_health_rows(None), "GPU clock under load")
    assert row["status"] == doctor._OK
    assert "no CUDA device" in row["detail"]


def _command_answers(monkeypatch, name, returncode, stdout):
    """Make one shelled-out probe complete with this exit status and output."""
    real_run = subprocess.run

    def fake_run(cmd, **kwargs):
        if cmd and cmd[0] == name:
            return subprocess.CompletedProcess(cmd, returncode, stdout, "")
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)


@pytest.mark.parametrize(("returncode", "stdout", "observed"), [
    (0, "\nwtmp begins Sun Mar  1 08:00:00 2026\n", True),   # an empty history
    (1, "", False),                                         # last failed and printed nothing
    (1, "last: cannot open /var/log/wtmp\n", False),
])
def test_unexpected_shutdown_row_reads_only_a_successful_last(monkeypatch, returncode, stdout, observed):
    _stub_no_cuda_torch(monkeypatch)
    _command_answers(monkeypatch, "last", returncode, stdout)
    row = _row(doctor._spark_health_rows(None), "unexpected shutdowns")
    if observed:
        assert (row["status"], row["detail"]) == (doctor._OK, "none in recent boot records")
    else:
        assert row["status"] == doctor._WARN
        assert row["detail"].startswith("unobserved:")
        assert f"exited {returncode}" in row["detail"]


_REBOOT = "reboot   system boot  6.1.0-42-example Tue Mar  3 09:20:00 2026 - Tue Mar  3 09:27:00 2026  (00:07)"
_SHUTDOWN = "shutdown system down  6.1.0-42-example Tue Mar  3 09:05:00 2026 - Tue Mar  3 09:20:00 2026  (00:15)"


def _last(newest_first: str) -> str:
    """`last -Fxn30 shutdown reboot` output for records written R (reboot) and S (shutdown)."""
    lines = [_REBOOT if mark == "R" else _SHUTDOWN for mark in newest_first]
    return "\n".join(lines) + "\n\nwtmp begins Sun Mar  1 08:00:00 2026\n"


@pytest.mark.parametrize(("records", "rotated", "crashes"), [
    # A wtmp that starts at the install's first boot: that first reboot has no shutdown before it.
    ("RSRSR", False, 0),
    ("RRSR", False, 1),
    # logrotate started this wtmp while the box was up. A clean end of that boot logs a shutdown
    # first; a reboot first is the boot after one that never logged its shutdown.
    ("RRS", True, 1),
    ("RSR", True, 1),
    ("RRRS", True, 2),
    ("RSRS", True, 0),
    # A full window: the oldest reboot shown may have its shutdown past the window.
    ("RS" * 15, True, 0),
    ("RR" + "RS" * 13 + "RR", False, 3),
    ("RR" + "RS" * 13 + "RR", True, 3),
    ("RR" + "RS" * 14, False, 2),
])
def test_unexpected_shutdown_row_counts_each_reboot_that_followed_no_shutdown(
        monkeypatch, tmp_path, records, rotated, crashes):
    from dgx_monarch.cli import doctor_probes

    assert records.count("R") + records.count("S") == len(records) <= 30
    _stub_no_cuda_torch(monkeypatch)
    _command_answers(monkeypatch, "last", 0, _last(records))
    predecessor = tmp_path / "wtmp.1"
    if rotated:
        predecessor.write_bytes(b"\0" * 384)
    monkeypatch.setattr(doctor_probes, "_ROTATED_WTMP", str(predecessor), raising=False)
    row = _row(doctor._spark_health_rows(None), "unexpected shutdowns")
    if crashes:
        assert row["status"] == doctor._WARN, row
        assert row["detail"].startswith(f"{crashes} reboot(s) without a clean shutdown"), row
    else:
        assert (row["status"], row["detail"]) == (doctor._OK, "none in recent boot records")


@pytest.mark.parametrize(("returncode", "stdout", "expected"), [
    (0, "", (doctor._OK, "none")),
    (0, "4242, /usr/bin/python3, 1024 MiB\n", (doctor._OK, "1: 4242, /usr/bin/python3, 1024 MiB")),
    (0, "4242, python, [N/A]\n", (doctor._OK, "1: 4242, python, [N/A]")),
    (9, "", None),
    (9, "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n", None),
    (0, "No devices were found\n", None),
])
def test_co_resident_row_reads_only_a_successful_well_formed_query(monkeypatch, returncode, stdout, expected):
    _stub_no_cuda_torch(monkeypatch)
    _command_answers(monkeypatch, "nvidia-smi", returncode, stdout)
    row = _row(doctor._spark_health_rows(None), "co-resident GPU procs")
    if expected is not None:
        assert (row["status"], row["detail"]) == expected
    else:
        assert row["status"] == doctor._WARN
        assert row["detail"].startswith("unobserved:")
        assert "NVIDIA-SMI has failed" not in row["detail"]


def _remote_swap_line(content: str | None) -> str:
    """Run the per-host swap probe source against this /proc/swaps text; None refuses the read."""
    import io

    from dgx_monarch.cli import doctor_probes

    def fake_open(path, *_args, **_kwargs):
        assert path == "/proc/swaps"
        if content is None:
            raise PermissionError(13, "Permission denied", path)
        return io.StringIO(content)

    printed: list[str] = []
    probe = compile(doctor_probes.SWAP_PROBE_SOURCE, "<swap-probe>", "exec", dont_inherit=True)
    exec(probe, {"open": fake_open, "print": printed.append})  # noqa: S102
    assert len(printed) == 1
    return printed[0]


_SWAPS_HEADER = "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"


@pytest.mark.parametrize(("content", "status", "detail"), [
    (_SWAPS_HEADER, doctor._OK, "off"),
    (_SWAPS_HEADER + "/swap.img  file  8388604  0  -2\n", doctor._WARN, "8.0 GiB active on /swap.img"),
    (None, doctor._WARN, "unobserved: /proc/swaps was unreadable on that host"),
    (_SWAPS_HEADER + "/swap.img  file  lots  0  -2\n", doctor._WARN,
     "unobserved: /proc/swaps on that host held a size the probe could not read"),
])
def test_remote_swap_row_tells_an_empty_table_from_an_unreadable_one(content, status, detail):
    from dgx_monarch.cli import doctor_probes

    row = doctor_probes.remote_swap_row("w1", _remote_swap_line(content))
    assert row[0] == status
    assert row[2].startswith(detail)


@pytest.mark.parametrize("line", ["swap_kib=abc swap_paths=/swap.img", "swap_kib=-4 swap_paths=none",
                                  "swap_paths=/swap.img"])
def test_a_malformed_remote_swap_line_is_unobserved(line):
    from dgx_monarch.cli import doctor_probes

    row = doctor_probes.remote_swap_row("w1", line)
    assert row[0] == doctor._WARN and row[2].startswith("unobserved:")


@pytest.mark.parametrize("fabric_line", [
    "fabric_iface=up rdma_active=unread",       # an RDMA port state file could not be read
    "fabric_iface=unread rdma_active=2",        # the interface's operstate could not be read
])
def test_a_fabric_probe_that_could_not_read_sysfs_is_unobserved(monkeypatch, capsys, fabric_line):
    """An unreadable sysfs file is no answer, so the fabric row must not FAIL on it."""
    from dgx_monarch.config import ClusterConfig, HostConfig
    from test_doctor_hostname_row import _REMOTE_OK, _stub_driver

    _stub_driver(monkeypatch, "192.0.2.1")
    monkeypatch.setattr(doctor.shutil, "which", lambda _name: "/usr/bin/rsync")
    monkeypatch.setattr(doctor, "passive_worker_health",
                        lambda *_a, **_kw: {"running": True, "listening": True, "healthy": True})
    scripts: list[str] = []
    remote = _REMOTE_OK.replace("fabric_iface=up rdma_active=1", fabric_line)

    def run_on_host(_config, _host, script, **_kwargs):
        scripts.append(script)
        return subprocess.CompletedProcess([], 0, remote, "")

    monkeypatch.setattr(doctor, "run_on_host", run_on_host)
    doctor.run_doctor(ClusterConfig(
        hosts=(HostConfig(name="worker", address="tcp://192.0.2.2:26600"),),
        client_bind="tcp://192.0.2.1:0", fabric_profile="generic-roce",
        transport_security="trusted_fabric", source="test.toml",
    ))
    rows = [line for line in capsys.readouterr().out.splitlines() if "worker fabric" in line]
    assert rows == ["  [WARN] worker fabric: unobserved: that host could not read its interface "
                    "or RDMA port state in sysfs, so its fabric state is unknown"]
    probe = next(script for script in scripts if "fabric_iface=" in script)
    assert 'iface = "unread"' in probe and 'active = "unread"' in probe


def test_the_host_probe_keeps_the_comfyui_folder_out_of_its_f_strings(monkeypatch, capsys):
    """Python 3.11 cannot parse a quote or a backslash inside the braces of an f-string."""
    from dgx_monarch.config import ClusterConfig, HostConfig
    from test_doctor_hostname_row import _REMOTE_OK, _stub_driver

    _stub_driver(monkeypatch, "192.0.2.1")
    scripts: list[str] = []
    monkeypatch.setattr(doctor, "run_on_host", lambda _config, _host, script, **_kwargs: (
        scripts.append(script) or subprocess.CompletedProcess([], 0, _REMOTE_OK, "")))
    folder = "/srv/o'neil/Comfy\\UI"
    doctor.doctor_exit(ClusterConfig(
        hosts=(HostConfig(name="worker", address="tcp://192.0.2.2:26600"),), comfy_dir=folder,
        client_bind="tcp://192.0.2.1:0", transport_security="trusted_fabric", source="test.toml"))
    capsys.readouterr()
    probe = next(script for script in scripts if "fabric_iface=" in script)
    body = probe.partition("<<'EOF'\n")[2].partition("\nEOF")[0]
    compile(body, "<probe>", "exec", dont_inherit=True)
    assert [line for line in body.splitlines() if "neil" in line] == [f"comfy_dir = {folder!r}"]


_DROP = "sync && echo 3 | sudo tee /proc/sys/vm/drop_caches"


@pytest.mark.parametrize(("available", "cached", "shared", "status", "said", "unsaid"), [
    # Weights a Worker keeps in shared memory: Linux counts them inside Cached.
    (30, 62, 60, "WARN", "30/119 GiB available; shared memory holds 60 GiB, as the weights", _DROP),
    (30, 62, 4, "WARN", f"30/119 GiB available; page cache holds 58 GiB. On unified memory the page cache competes "
                        f"with GPU allocations, so drop the page cache before a large load: `{_DROP}`", "shared"),
    (30, 100, 44, "WARN", "30/119 GiB available; page cache holds 56 GiB", "shared"),
    (30, 40, 30, "ok", "30/119 GiB available", "GiB available;"),      # neither part holds much
    (60, 62, 60, "ok", "60/119 GiB available", "GiB available;"),      # nothing is short
    (30, 1, 3, "ok", "30/119 GiB available", "GiB available;"),        # a reading that moved between two lines
], ids=["slab model", "file cache", "file cache first", "neither", "plenty", "less cached than shared"])
def test_the_headroom_row_never_calls_shared_memory_page_cache(
        monkeypatch, capsys, available, cached, shared, status, said, unsaid):
    """Dropping the page cache frees none of a loaded slab model; unloading the model does."""
    import io

    from test_doctor_hostname_row import _stub_driver

    _stub_driver(monkeypatch, "192.0.2.1")
    monkeypatch.setattr(doctor.driver_memory_row, "doctor_row", lambda: (doctor._OK, "driver memory reading", "stub"))
    figures = {"MemTotal": 119, "MemAvailable": available, "Cached": cached, "Shmem": shared}
    text = "".join(f"{name}: {gib * 2**20} kB\n" for name, gib in figures.items())

    def stand_in(path):
        assert path == "/proc/meminfo"
        return io.StringIO(text)

    monkeypatch.setattr(doctor, "open", stand_in, raising=False)
    row = _row(doctor._doctor_rows(None), "memory headroom")
    capsys.readouterr()
    assert (row["status"], row["detail"].startswith(said)) == (status, True), row["detail"]
    assert unsaid not in row["detail"]
