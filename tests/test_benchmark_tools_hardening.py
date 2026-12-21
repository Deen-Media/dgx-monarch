"""The sweep's queue wait keeps its bound, and the setup script checks the sibling first.

Two checks that have no test file of their own. The other benchmark tools'
checks sit beside the code they test: the sweep's records, media, compare and
report in the tests/test_sweep_*.py files, the matrix runner's keys in
tests/test_run_matrix_case_keys.py, the return timing plan in
tests/test_rdma_return_timing.py, and the artifact manifest's write modes in
tests/test_artifact_manifest.py.

The setup script is run here with a PATH that holds fake programs only, so no
case can reach a real installer, an interpreter's venv module or the network.
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.sweep import driver  # noqa: E402

SETUP = REPO / "scripts" / "setup_env.sh"
REFUSED = "DGXM_SIBLING must be the other box's fabric IP address"
FAKE_STOP = 97  # what every fake program exits with when asked to do real work


class _Clock:
    """A monotonic clock the queue wait reads; each request and each sleep moves it."""

    def __init__(self, monkeypatch, request_s: float, queue: dict):
        self.now, self.timeouts, self.sleeps, self.left = 1000.0, [], [], []
        self.deadline = 0.0
        monkeypatch.setattr(driver.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(driver.time, "sleep", self._sleep)
        monkeypatch.setattr(driver, "get", self._get)
        self.request_s, self.queue = request_s, queue

    def _get(self, _url, timeout=60.0):
        self.timeouts.append(timeout)
        self.left.append(self.deadline - self.now)
        self.now += self.request_s
        return self.queue

    def _sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def wait(self, bound_s: float) -> list[str]:
        self.deadline = self.now + bound_s
        return driver._still_queued("http://driver.invalid", bound_s)


BUSY = {"queue_running": [[1, "p1"]], "queue_pending": [[2, "p2"]]}


@pytest.mark.parametrize("bound_s, request_s", [
    (2.0, 0.5), (12.0, 0.5), (7.0, 3.0), (0.3, 0.01), (0.05, 0.01),
])
def test_no_request_and_no_pause_of_the_queue_wait_outlasts_what_is_left(
        monkeypatch, bound_s, request_s):
    clock = _Clock(monkeypatch, request_s, BUSY)
    assert clock.wait(bound_s) == ["p1", "p2"]
    assert clock.timeouts and clock.sleeps
    # Every request runs before expiry and takes no more than what is left.
    assert all(left > 0 and 0 < timeout <= left + 1e-9
               for timeout, left in zip(clock.timeouts, clock.left, strict=True))
    assert all(0 < pause <= 5.0 for pause in clock.sleeps)
    # The wait as a whole does not overrun its bound when requests fit inside it.
    assert clock.now - (clock.deadline - bound_s) <= bound_s + 1e-9


def test_a_short_busy_wait_makes_one_request_sleeps_the_rest_and_stops_at_expiry(monkeypatch):
    clock = _Clock(monkeypatch, 0.01, BUSY)
    assert clock.wait(0.3) == ["p1", "p2"]
    assert clock.timeouts == [pytest.approx(0.3)]
    assert clock.sleeps == [pytest.approx(0.29)]
    assert clock.left == [pytest.approx(0.3)]
    assert clock.now == pytest.approx(clock.deadline)


def test_a_sub_tenth_bound_never_clamps_up_or_sends_an_expired_request(monkeypatch):
    clock = _Clock(monkeypatch, 0.01, BUSY)
    assert clock.wait(0.05) == ["p1", "p2"]
    assert clock.timeouts == [pytest.approx(0.05)]
    assert clock.sleeps == [pytest.approx(0.04)]
    assert clock.now == pytest.approx(clock.deadline)


def test_a_long_bound_keeps_the_usual_request_timeout_and_pause(monkeypatch):
    clock = _Clock(monkeypatch, 0.5, BUSY)
    assert clock.wait(600.0) == ["p1", "p2"]
    assert clock.timeouts[0] == 60.0 and clock.sleeps[0] == 5.0
    assert all(left > 0 and 0 < timeout <= min(60.0, left) + 1e-9
               for timeout, left in zip(clock.timeouts, clock.left, strict=True))


def test_an_empty_queue_ends_the_wait_at_once(monkeypatch):
    clock = _Clock(monkeypatch, 0.5, {"queue_running": [], "queue_pending": []})
    assert clock.wait(30.0) == [] and clock.sleeps == [] and clock.timeouts == [30.0]


def test_a_bound_of_zero_asks_once_with_the_usual_timeout(monkeypatch):
    clock = _Clock(monkeypatch, 0.5, BUSY)
    assert clock.wait(0.0) == ["p1", "p2"]
    assert clock.timeouts == [60.0] and clock.sleeps == []


# The setup script. Every program it could reach is a fake that logs its
# arguments and stops; the fake python3 runs one thing for real, the address
# check itself, in an interpreter that reads no site directory.

ADDRESS_CHECK = "ipaddress.ip_address(sys.argv[1])"


def _fake_programs(tmp_path: Path) -> tuple[Path, Path]:
    bindir, log = tmp_path / "fakebin", tmp_path / "calls.log"
    bindir.mkdir()
    bash = shutil.which("bash")
    assert bash
    # Builtins only: the PATH these run under holds no basename and no cat.
    stop = (f"#!{bash}\nprintf '%s' \"${{0##*/}}\" >> {shlex.quote(str(log))}\n"
            f"printf ' %s' \"$@\" >> {shlex.quote(str(log))}\n"
            f"printf '\\n' >> {shlex.quote(str(log))}\n")
    python = (stop + f"if [ \"$#\" = 3 ] && [ \"$1\" = -c ] && [[ \"$2\" == *{shlex.quote(ADDRESS_CHECK)}* ]]; then\n"
              f"  exec {shlex.quote(sys.executable)} -I -S \"$@\"\nfi\nexit {FAKE_STOP}\n")
    for name in ("python3", "python"):
        (bindir / name).write_text(python)
    for name in ("pip", "pip3", "uv", "ssh", "scp", "rsync", "curl", "wget", "git", "sudo"):
        (bindir / name).write_text(stop + f"exit {FAKE_STOP}\n")
    for program in bindir.iterdir():
        program.chmod(0o755)
    return bindir, log


def _setup(tmp_path: Path, sibling: str | None, *args: str, env_python: bool = False):
    """Run the script with only the fakes on PATH and an empty HOME; (result, calls, home)."""
    bindir, log = _fake_programs(tmp_path)
    home = tmp_path / "home"
    home.mkdir()
    if env_python:
        # The environment's own interpreter, when there is one, is a fake too.
        (home / "monarch-env" / "bin").mkdir(parents=True)
        shutil.copy(bindir / "python3", home / "monarch-env" / "bin" / "python")
        shutil.copy(bindir / "pip", home / "monarch-env" / "bin" / "pip")
    env = {"PATH": str(bindir), "HOME": str(home)}
    if sibling is not None:
        env["DGXM_SIBLING"] = sibling
    result = subprocess.run([shutil.which("bash"), str(SETUP), *args], capture_output=True,
                            text=True, env=env, timeout=60, cwd=tmp_path)
    calls = log.read_text().splitlines() if log.exists() else []
    return result, calls, home


def _real_work(calls: list[str]) -> list[str]:
    return [call for call in calls if ADDRESS_CHECK not in call]


@pytest.mark.parametrize("env_python", [False, True])
@pytest.mark.parametrize("sibling", [
    "not-an-ip", "rigbox-north", ".".join(["0"] * 4), "::", "224.0.0.1", "ff02::1",
    "192.0.2.300", "",
])
def test_a_sibling_that_is_no_fabric_address_stops_setup_before_any_install(
        tmp_path, sibling, env_python):
    result, calls, home = _setup(tmp_path, sibling, "--worker", env_python=env_python)
    assert result.returncode == 1, result.stderr
    assert (REFUSED if sibling else "--worker needs DGXM_SIBLING") in result.stderr
    # Nothing was asked to install, make an environment or reach another box.
    assert _real_work(calls) == [], calls
    assert len(calls) == (1 if sibling else 0)
    assert env_python or not (home / "monarch-env").exists()


def test_an_unset_sibling_stops_a_worker_setup_before_any_install(tmp_path):
    result, calls, home = _setup(tmp_path, None, "--comfy", "--worker")
    assert result.returncode == 1 and "--worker needs DGXM_SIBLING" in result.stderr
    assert calls == [] and not (home / "monarch-env").exists()


@pytest.mark.parametrize("sibling", ["192.0.2.7", "2001:db8::7"])
def test_a_fabric_address_passes_the_check_and_only_then_is_the_first_install_step_asked(
        tmp_path, sibling):
    """The order is the point: the check is the first thing asked of any program. The
    first install step then meets a fake, which stops the script."""
    result, calls, home = _setup(tmp_path, sibling, "--worker")
    assert REFUSED not in result.stderr
    assert result.returncode == FAKE_STOP, (result.returncode, result.stderr)
    assert ADDRESS_CHECK in calls[0] and calls[0].startswith("python3 ")
    assert _real_work(calls) == ["python3 -m venv " + str(home / "monarch-env")]


def test_the_fakes_stop_a_setup_that_would_install(tmp_path):
    """Proof of the harness: with no --worker the script goes straight to its first
    install step, and that is a fake which runs nothing."""
    result, calls, home = _setup(tmp_path, None)
    assert result.returncode == FAKE_STOP
    assert calls == ["python3 -m venv " + str(home / "monarch-env")]
    assert not (home / "monarch-env").exists()
