"""CPU-only contracts for the explicitly requested GPU smoke command."""
from __future__ import annotations

import json
import shlex
import subprocess
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch.cli import sol_smoke
from dgx_monarch.config import ClusterConfig, HostConfig


def _evidence(**changes):
    result = {"backend": "cute_sm120", "capability": [12, 1], "relative_l2": 0.003,
              "shape": [1, 4096, 1, 128], "dtype": "bfloat16", "scope": "dense-kernel-control"}
    result.update(changes)
    return result


def _completed(**changes):
    return subprocess.CompletedProcess([], 0, sol_smoke.RESULT_PREFIX + json.dumps(_evidence(**changes)), "")


def _config():
    return ClusterConfig(hosts=(HostConfig("head", "tcp://head:1"), HostConfig("peer", "tcp://peer:1")),
                         python_bin="~/comfyui-env/bin/python")


def test_explicit_maintenance_ack_required(monkeypatch):
    monkeypatch.setattr(sol_smoke, "run_on_host", lambda *a, **kw: pytest.fail("must not execute"))
    assert sol_smoke.cmd_sol_smoke(_config()) == 2


def test_every_configured_worker_is_checked_sequentially(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(sol_smoke, "run_on_host", lambda config, host, script, **kw:
                        calls.append((host.name, script, kw)) or _completed())
    assert sol_smoke.cmd_sol_smoke(_config(), idle_maintenance=True) == 0
    assert [call[0] for call in calls] == ["head", "peer"]
    assert all(call[2] == {"timeout": 300, "require_known_locality": True} for call in calls)
    assert "no render, sparse-attention fidelity" in capsys.readouterr().out


@pytest.mark.parametrize("failure, expected", [(subprocess.CompletedProcess([], 1, "", "secret error"), 1),
                                    (subprocess.CompletedProcess([], 255, "", "secret error"), 75),
                                    (subprocess.TimeoutExpired("ssh", 300), 75), (_completed(relative_l2=0.5), 75)])
def test_failure_stops_fleet_and_does_not_print_raw_remote_output(monkeypatch, capsys, failure, expected):
    calls = []

    def run(config, host, *a, **kw):
        calls.append(host.name)
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(sol_smoke, "run_on_host", run)
    assert sol_smoke.cmd_sol_smoke(_config(), idle_maintenance=True) == expected
    assert calls == ["head"]
    out = capsys.readouterr().out
    assert "secret error" not in out
    assert ("outcome unknown; settle this host before retrying" in out) is (expected == 75)


@pytest.mark.parametrize("changes", [{"relative_l2": float("nan")}, {"relative_l2": True},
                                     {"backend": "triton"}, {"scope": "model-fidelity"},
                                     {"capability": [True, 1]}, {"shape": [1, 10, 1, 128]}])
def test_invalid_remote_evidence_refused(changes):
    with pytest.raises(ValueError):
        sol_smoke._parse_result(_completed(**changes).stdout)


_REMOTE_SOURCE = '"$HOME/.local/share/dgx-monarch/src"'


def test_smoke_script_guards_before_cuda_under_lock():
    config = ClusterConfig(hosts=(HostConfig("peer", "tcp://192.0.2.2:26600"),),
                           python_bin="~/env with spaces/bin/python")
    script = sol_smoke.smoke_script(config, config.hosts[0], _REMOTE_SOURCE)
    assert "acquire_lifecycle_lock(Path.home(), nonblocking=True)" in script
    # The lock comes first: the ownership check and the import run under it.
    assert script.index("acquire_lifecycle_lock(Path.home(), nonblocking=True)") < script.index(
        "DGXM_SMOKE_KIND=$(")
    assert script.index("require_idle()\n") < script.index("import torch\n")
    assert script.index("filter_worker_environment(os.environ)") < script.index("import torch\n")
    assert '"$PYBIN" -I -c ' in script
    assert "nvidia-smi" in script


def _stand_ins(tmp_path):
    """Stand-ins first on PATH for every tool that could reach the service manager or a host."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("systemctl", "systemd-run", "loginctl", "journalctl", "ssh", "nvidia-smi"):
        path = bin_dir / tool
        path.write_text(f"#!/bin/sh\necho 'stand-in {tool} reached' >&2\nexit 97\n")
        path.chmod(0o755)
    return bin_dir


def _run_smoke(tmp_path, monkeypatch, source_tree, *, synced=True):
    """Run the generated script with a fake home whose Worker source is `source_tree`.

    The idle guard is stubbed (this machine runs its own ComfyUI), and the fake
    package's first import ends the run, so no torch, CUDA or kernel runs.
    """
    import os
    import sys

    from dgx_monarch.cli import sol_install_guard

    home = tmp_path / "home"
    package = home / ".local/share/dgx-monarch/src/dgx_monarch/cli"
    package.mkdir(parents=True)
    for folder in (package, *package.parents):  # private, whatever the host's umask
        if folder == tmp_path:
            break
        folder.chmod(0o700)
    for folder in (package, package.parent):
        (folder / "__init__.py").write_text("")
    (package / "worker_process_env.py").write_text(source_tree)
    if not synced:  # the host never received the package
        source = home / ".local/share/dgx-monarch/src"
        source.rename(source.with_name("elsewhere"))
    monkeypatch.setattr(sol_install_guard, "PROBE_SOURCE",
                        "class IdleMaintenanceError(Exception):\n    pass\n"
                        "def require_idle(proc_root='/proc'):\n    return None\n")
    config = ClusterConfig(hosts=(HostConfig("peer", "tcp://192.0.2.2:26600"),), python_bin=sys.executable)
    script = sol_smoke.smoke_script(config, config.hosts[0], _REMOTE_SOURCE)
    env = {key: value for key, value in os.environ.items()
           if key not in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR", "PYTHONPATH")}
    env.update(HOME=str(home), PATH=f"{_stand_ins(tmp_path)}:{env.get('PATH', '/usr/bin:/bin')}")
    return subprocess.run(["bash", "-s"], input=script, capture_output=True, text=True,
                          env=env, cwd=tmp_path, timeout=120)


def test_the_smoke_imports_the_workers_own_source_under_isolated_python(tmp_path, monkeypatch):
    # -I drops PYTHONPATH, so without the Worker's source on sys.path the
    # import fails wherever the package is not installed in cluster.python.
    marker = ("import sys\n"
              "print('DGXM_TEST_SOURCE=' + __file__)\n"
              "raise SystemExit(0)\n")
    completed = _run_smoke(tmp_path, monkeypatch, marker)
    assert completed.returncode == 0, completed.stderr
    assert "stand-in" not in completed.stderr
    expected = tmp_path / "home/.local/share/dgx-monarch/src/dgx_monarch/cli/worker_process_env.py"
    assert f"DGXM_TEST_SOURCE={expected}" in completed.stdout.splitlines()


def test_a_host_without_its_worker_source_is_told_to_sync(tmp_path, monkeypatch, capsys):
    completed = _run_smoke(tmp_path, monkeypatch, "raise SystemExit('the import ran')\n", synced=False)
    assert completed.returncode == 1
    assert completed.stdout.strip() == sol_smoke.NO_SOURCE
    monkeypatch.setattr(sol_smoke, "run_on_host", lambda *a, **kw: completed)
    monkeypatch.setattr(sol_smoke, "_worker_source", lambda _host: _REMOTE_SOURCE)
    assert sol_smoke.cmd_sol_smoke(_config(), idle_maintenance=True) == 1
    assert "then run `dgxm up`, which copies the package into it" in capsys.readouterr().out


_MARKER = "print('DGXM_TEST_SOURCE=' + __file__)\nraise SystemExit(0)\n"


def _package(root):
    package = root / "dgx_monarch" / "cli"
    package.mkdir(parents=True)
    for folder in (package, package.parent):
        (folder / "__init__.py").write_text("")
    (package / "worker_process_env.py").write_text(_MARKER)


def _managed_home(tmp_path):
    """A home whose Worker source link names release r1; r2 and a plain checkout exist too."""
    home = tmp_path / "home"
    base = home / ".local/share/dgx-monarch"
    for release in ("r1", "r2"):
        _package(base / "releases" / release / "site")
    _package(tmp_path / "plain")
    (base / "src").symlink_to(base / "releases/r1/site")
    for folder in [home, *home.rglob("*")]:  # private, whatever the host's umask
        if folder.is_dir() and not folder.is_symlink():
            folder.chmod(0o700)
    return home


def _stub_check(verdict, code, *, then=""):
    """An ownership check that answers only while the lifecycle lock is held, then runs ``then``."""
    probe = ("import fcntl, os, pathlib, sys\n"
             "fd = os.open(pathlib.Path.home() / '.local/state/dgx-monarch/lifecycle.lock', os.O_RDWR)\n"
             "try:\n    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
             "except BlockingIOError:\n    print(sys.argv[1]); raise SystemExit(int(sys.argv[2]))\n"
             "print('CHECK_RAN_WITHOUT_THE_LOCK'); raise SystemExit(1)\n")
    return (f'( "$PYBIN" -I -c {shlex.quote(probe)} {verdict} {code}; status=$?; {then or ":"}; '
            'exit "$status" )\n')


def _run_managed(tmp_path, monkeypatch, check, *, python_bin=None):
    import os
    import sys

    from dgx_monarch.cli import sol_install_guard

    home = _managed_home(tmp_path)
    monkeypatch.setattr(sol_install_guard, "PROBE_SOURCE",
                        "class IdleMaintenanceError(Exception):\n    pass\n"
                        "def require_idle(proc_root='/proc'):\n    return None\n")
    monkeypatch.setattr(sol_smoke, "managed_source_probe", lambda _config, _host: check)
    config = ClusterConfig(hosts=(HostConfig("peer", "tcp://192.0.2.2:26600"),),
                           python_bin=python_bin or sys.executable)
    script = sol_smoke.smoke_script(config, config.hosts[0], shlex.quote(str(tmp_path / "plain")))
    env = {key: value for key, value in os.environ.items()
           if key not in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR", "PYTHONPATH")}
    env.update(HOME=str(home), PATH=f"{_stand_ins(tmp_path)}:{env.get('PATH', '/usr/bin:/bin')}")
    completed = subprocess.run(["bash", "-s"], input=script, capture_output=True, text=True,
                               env=env, cwd=tmp_path, timeout=120)
    assert "stand-in" not in completed.stderr and "CHECK_RAN_WITHOUT_THE_LOCK" not in completed.stdout
    return home, completed


def _imported(completed):
    return [line.split("=", 1)[1] for line in completed.stdout.splitlines()
            if line.startswith("DGXM_TEST_SOURCE=")]


@pytest.mark.parametrize(("verdict", "code", "folder"), [
    ("MANAGED", 0, "home/.local/share/dgx-monarch/releases/r1/site"),
    ("POLICY_STALE", 3, "home/.local/share/dgx-monarch/releases/r1/site"),
    ("PLAIN", 0, "plain"),
])
def test_the_checks_verdict_under_the_lock_picks_the_source_the_worker_runs(
        tmp_path, monkeypatch, verdict, code, folder):
    _home, completed = _run_managed(tmp_path, monkeypatch, _stub_check(verdict, code))
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert _imported(completed) == [str(tmp_path / folder / "dgx_monarch/cli/worker_process_env.py")]


def test_a_link_moved_right_after_the_check_answers_is_refused(tmp_path, monkeypatch):
    # A writer that does not take the lock re-points the link just after the
    # check answered for r1: the smoke must not import r2, which nothing checked.
    move = 'ln -sfn "$HOME/.local/share/dgx-monarch/releases/r2/site" "$HOME/.local/share/dgx-monarch/src"'
    _home, completed = _run_managed(tmp_path, monkeypatch, _stub_check("MANAGED", 0, then=move))
    assert completed.returncode == 1 and _imported(completed) == []
    assert sol_smoke.source_refusal(completed.stdout) == sol_smoke.MOVED_REFUSAL


def test_a_link_moved_after_the_shell_bound_it_is_refused_by_the_python(tmp_path, monkeypatch):
    import sys

    # The interpreter re-points the link just before the smoke's own Python
    # starts, and on no other call (the lock wrapper, the stub check), so only
    # the Python's own recheck can catch it: the shell's checks all passed.
    wrapper = tmp_path / "python-moving-the-link"
    wrapper.write_text(
        "#!/bin/sh\n"
        'case "$3" in\n'
        '  *DGXM_SOL_SMOKE=*) ln -sfn "$HOME/.local/share/dgx-monarch/releases/r2/site" '
        '"$HOME/.local/share/dgx-monarch/src";;\n'
        "esac\n"
        f'exec {shlex.quote(sys.executable)} "$@"\n')
    wrapper.chmod(0o755)
    _home, completed = _run_managed(tmp_path, monkeypatch, _stub_check("MANAGED", 0),
                                    python_bin=str(wrapper))
    assert completed.returncode == 1 and _imported(completed) == []
    assert sol_smoke.source_refusal(completed.stdout) == sol_smoke.MOVED_REFUSAL


def test_a_held_lifecycle_lock_refuses_the_smoke_before_any_check(tmp_path, monkeypatch):
    import fcntl
    import os

    state = tmp_path / "home/.local/state/dgx-monarch"
    state.mkdir(parents=True)
    for folder in (state, state.parent, state.parent.parent):
        folder.chmod(0o700)
    lock = os.open(state / "lifecycle.lock", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        _home, completed = _run_managed(tmp_path, monkeypatch, "echo CHECK_RAN_WITHOUT_THE_LOCK\n")
    finally:
        os.close(lock)
    assert completed.returncode == 1 and _imported(completed) == []
    assert completed.stdout.strip() == sol_smoke.LOCK_BUSY
    assert "lifecycle lock" in sol_smoke.source_refusal(completed.stdout)


def test_a_source_the_ownership_check_refuses_is_named_and_nothing_runs(monkeypatch, capsys):
    refused = subprocess.CompletedProcess([], 1, "FAILED_SOURCE_LAYOUT\n"
                                          f"{sol_smoke.SOURCE_EXIT_LINE}1\n", "secret error")
    monkeypatch.setattr(sol_smoke, "run_on_host", lambda *a, **kw: refused)
    monkeypatch.setattr(sol_smoke, "_worker_source", lambda _host: _REMOTE_SOURCE)
    assert sol_smoke.cmd_sol_smoke(_config(), idle_maintenance=True) == 1
    out = capsys.readouterr().out
    assert out.startswith("head: Sol smoke refused: FAILED_SOURCE_LAYOUT: its managed source link")
    assert "secret error" not in out


def _cpu_torch(capability=(12, 1)):
    # Replace CUDA allocation with small CPU tensors while testing the actual
    # mathematical comparison and full-KV call arguments. No GPU API runs.
    fake = SimpleNamespace(**{name: getattr(torch, name) for name in
                              ("inference_mode", "bfloat16", "isfinite", "nn")})
    fake.cuda = SimpleNamespace(is_available=lambda: True, set_device=lambda n: None,
                                get_device_capability=lambda: capability,
                                current_device=lambda: 0, synchronize=lambda: None)
    fake.Generator = lambda **kw: torch.Generator()
    fake.randn = lambda shape, **kw: torch.randn((1, 16, 1, 128), dtype=kw["dtype"], generator=kw["generator"])
    return fake


def test_dense_control_calls_full_kv_and_measures_actual_output():
    seen = []

    def sol(q, k, v, **kw):
        seen.append(kw)
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)

    result = sol_smoke.kernel_control(_cpu_torch(), sol, lambda device: "cute_sm120", lambda: None)
    assert result["relative_l2"] == 0
    assert seen == [{"tau": 1.0, "thresh_type": "exact", "kv_splits": 1, "sink_start": 0, "sink_tokens": 4096}]


@pytest.mark.parametrize("value", [float("nan"), 100.0])
def test_nonfinite_or_inaccurate_output_fails(value):
    with pytest.raises(RuntimeError):
        sol_smoke.kernel_control(_cpu_torch(), lambda q, k, v, **kw: torch.full_like(q, value),
                                 lambda device: "cute_sm120", lambda: None)


def test_gb10_triton_fallback_refused_before_allocation():
    with pytest.raises(RuntimeError, match="CuTe"):
        sol_smoke.kernel_control(_cpu_torch(), lambda *a, **kw: pytest.fail("no allocation"),
                                 lambda device: "triton", lambda: None)


def test_fp32_output_cannot_be_reported_as_bf16_kernel_result():
    def sol(q, k, v, **kw):
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).float()
    with pytest.raises(RuntimeError, match="dtype or device"):
        sol_smoke.kernel_control(_cpu_torch(), sol, lambda device: "cute_sm120", lambda: None)
