"""The battery's service manager guard: no test reaches the real systemctl, by any route.

Each test here calls a guarded tool on purpose, reads the calls back through
``service_manager_guard_calls`` (which clears them, so the autouse check
passes) and checks that the guard answered, not a real service manager.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import (
    _SERVICE_MANAGER_EXIT,
    _SERVICE_MANAGER_TOOLS,
    SERVICE_MANAGER_GUARD_LOG,
    _service_manager_guard_verdict,
)
from dgx_monarch.cli.lifecycle_lock import locked_script

GUARD = SERVICE_MANAGER_GUARD_LOG.parent


def _this_test() -> str:
    return os.environ["PYTEST_CURRENT_TEST"].rsplit(" ", 1)[0]


def test_the_session_starts_with_the_guard_first_and_no_user_bus():
    assert os.environ["PATH"].split(os.pathsep)[0] == str(GUARD)
    assert "DBUS_SESSION_BUS_ADDRESS" not in os.environ and "XDG_RUNTIME_DIR" not in os.environ


@pytest.mark.parametrize("tool", _SERVICE_MANAGER_TOOLS)
def test_a_subprocess_meets_the_guard(tool, service_manager_guard_calls):
    result = subprocess.run([tool, "--user", "daemon-reload"], capture_output=True, text=True)
    assert result.returncode == _SERVICE_MANAGER_EXIT
    assert f"test guard: {tool} is not available to tests ({_this_test()}" in result.stderr
    assert service_manager_guard_calls() == [f"{os.environ['PYTEST_CURRENT_TEST']}\t{tool} --user daemon-reload"]


def test_a_shell_meets_the_guard(service_manager_guard_calls):
    result = subprocess.run(["sh", "-c", "systemctl --user daemon-reload; systemd-run --user true; exit 0"],
                            capture_output=True, text=True)
    assert result.returncode == 0 and result.stderr.count("test guard: ") == 2
    calls = service_manager_guard_calls()
    assert [call.split("\t", 1)[1] for call in calls] == ["systemctl --user daemon-reload",
                                                          "systemd-run --user true"]


def test_a_login_shell_cannot_reach_a_user_manager(service_manager_guard_calls):
    """A login profile may put its own folders first; the user bus stays unknown either way."""
    probe = subprocess.run(
        ["bash", "-lc", 'echo "bus=${DBUS_SESSION_BUS_ADDRESS-}|${XDG_RUNTIME_DIR-}"; command -v systemctl'],
        capture_output=True, text=True)
    bus, found = probe.stdout.splitlines()[:2]
    assert bus == "bus=|", "a login profile set the user bus back; the guard cannot cover this machine"
    if Path(found).parent != GUARD:
        pytest.skip(f"this machine's login profile resolves systemctl to {found}; only the absent bus guards it")
    result = subprocess.run(["bash", "-lc", "systemctl --user daemon-reload"], capture_output=True, text=True)
    assert result.returncode == _SERVICE_MANAGER_EXIT
    assert len(service_manager_guard_calls()) == 1


def test_the_lifecycle_locks_inner_shell_meets_the_guard(tmp_path, service_manager_guard_calls):
    """The lock runs the script in a shell of its own; PATH reaches it, a shell function would not."""
    home = tmp_path / "home"
    state = home / ".local/state/dgx-monarch"
    state.mkdir(parents=True)
    for folder in (home, home / ".local", home / ".local/state", state):
        folder.chmod(0o700)
    script = locked_script(sys.executable, "systemctl --user daemon-reload || echo REFUSED_BY=$?")
    result = subprocess.run(["bash", "-s"], input=script, capture_output=True, text=True,
                            env={**os.environ, "HOME": str(home)})
    assert f"REFUSED_BY={_SERVICE_MANAGER_EXIT}" in result.stdout, result.stderr
    assert [call.split("\t", 1)[1] for call in service_manager_guard_calls()] == ["systemctl --user daemon-reload"]


def test_a_call_that_reaches_the_guard_fails_its_test(service_manager_guard_calls):
    node = SimpleNamespace(service_manager_guard_start=SERVICE_MANAGER_GUARD_LOG.stat().st_size)
    assert _service_manager_guard_verdict(node) is None
    subprocess.run(["journalctl", "--user", "-n", "1"], capture_output=True)
    verdict = _service_manager_guard_verdict(node)
    assert verdict is not None and _this_test() in verdict and "install an explicit fake" in verdict
    assert _service_manager_guard_verdict(node) is None
    assert len(service_manager_guard_calls()) == 1


def test_an_inner_run_fails_the_test_that_called_systemctl_and_names_it(tmp_path):
    """The whole path: a test that calls systemctl ends red, by name, through this conftest."""
    inner = tmp_path / "test_inner_guard.py"
    inner.write_text("import subprocess\n\n\ndef test_it_calls_systemctl():\n"
                     "    subprocess.run(['systemctl', '--user', 'show'], capture_output=True)\n\n\n"
                     "def test_it_calls_nothing():\n    pass\n", encoding="utf-8")
    tests = Path(__file__).resolve().parent
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (
        str(tests), str(tests.parent / "src"), os.environ.get("PYTHONPATH"))))}
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "conftest", "-p", "no:cacheprovider", "-q", "-rA",
         "--rootdir", str(tmp_path), "--basetemp", str(tmp_path / "inner-tmp"), str(inner)],
        cwd=tmp_path, capture_output=True, text=True, env=env, timeout=600)
    assert result.returncode == 1, result.stdout[-2000:] + result.stderr[-2000:]
    assert "ERROR test_inner_guard.py::test_it_calls_systemctl" in result.stdout
    assert "this test ran a service manager tool through the test guard" in result.stdout
    assert "PASSED test_inner_guard.py::test_it_calls_nothing" in result.stdout


def test_the_guard_reads_its_log_past_a_test_that_patched_path(monkeypatch, service_manager_guard_calls):
    """A test may make Path's reads fail (test_studio_driver_service does); the teardown read must not."""
    from conftest import _service_manager_guard_calls_since, _service_manager_guard_size

    def refuse(*_args, **_kwargs):
        raise AssertionError("a Path read")

    for name in ("read_bytes", "read_text", "stat", "open"):
        monkeypatch.setattr(Path, name, refuse)
    # And the names test_tui_tick_robustness and the meminfo tests replace.
    monkeypatch.setattr("builtins.open", refuse)
    monkeypatch.setattr(os, "stat", refuse)
    node = SimpleNamespace(service_manager_guard_start=_service_manager_guard_size())
    subprocess.run(["systemctl", "--user", "show"], capture_output=True)
    assert len(_service_manager_guard_calls_since(node)) == 1
    assert len(service_manager_guard_calls()) == 1


def test_a_fake_installed_ahead_of_the_guard_answers_instead(tmp_path, monkeypatch, service_manager_guard_calls):
    fake = tmp_path / "systemctl"
    fake.write_text("#!/bin/sh\necho fake\n")
    fake.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    assert subprocess.run(["systemctl", "--user", "show"], capture_output=True, text=True).stdout == "fake\n"
    assert service_manager_guard_calls() == []
