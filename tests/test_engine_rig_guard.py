"""The guard of the measuring scripts: when it refuses, when it ends a run, and what it leaves behind."""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.engine import guard, machine, records  # noqa: E402
from benchmark.engine.machine import GIB, CapState, ClockRule  # noqa: E402

NEED = guard.Need(memory=90 * GIB, limit_s=60)
ENOUGH = 102 * GIB
HEAD = guard.Readings("head", CapState(True, True), (), ENOUGH)
WORKER = guard.Readings("worker", CapState(False, False), (), ENOUGH)
CAPPED = ClockRule("clock-cap-for-tests.service", 2100.0)
CAP_SETTINGS = {machine.SERVICE_VARIABLE: CAPPED.service, machine.LIMIT_VARIABLE: "2100"}


@pytest.fixture(autouse=True)
def no_settings(monkeypatch):
    """The settings of the machine that runs the tests must not change them."""
    for name in CAP_SETTINGS:
        monkeypatch.delenv(name, raising=False)


def test_a_quiet_machine_may_start():
    assert guard.refusals(HEAD, NEED) == []
    assert guard.refusals(WORKER, NEED) == []
    for readings in (HEAD, WORKER):  # the settings name no service, in either role
        assert guard.refusals(replace(readings, cap=None), NEED) == []


@pytest.mark.parametrize(("readings", "word"), [
    (replace(HEAD, cap=CapState(True, False)), "not active"),
    (replace(HEAD, cap=CapState(False, False)), "not active"),
    (replace(WORKER, cap=CapState(True, True)), "this is the head"),
    (replace(WORKER, cap=CapState(True, False)), "this is the head"),
    (replace(HEAD, cap=CapState(False, False, "systemctl does not answer")), "is not known: systemctl"),
    (replace(WORKER, cap=CapState(False, False, "its load state is masked")), "is not known: its load state"),
    (replace(HEAD, gpu_programs=("4711 python",)), "4711 python"),
    (replace(HEAD, gpu_programs=None), "driver does not answer"),
    (replace(HEAD, available=ENOUGH - 1), "must stay free"),
    (replace(HEAD, available=None), "cannot be read"),
])
def test_one_wrong_reading_is_enough_to_refuse(readings, word):
    reasons = guard.refusals(readings, NEED)
    assert len(reasons) == 1 and word in reasons[0]


def test_every_reason_is_told():
    worst = guard.Readings("head", CapState(True, False), None, None)
    assert len(guard.refusals(worst, NEED)) == 3


@pytest.mark.parametrize(("available", "elapsed", "cap_lost", "word"), [
    (10 * GIB, 59.9, None, None),
    (10 * GIB - 1, 0, None, "GiB of memory"),
    (50 * GIB, 60, None, "time limit"),
    (50 * GIB, 1, "the cap is gone", "the cap is gone"),
])
def test_when_a_running_measurement_ends(available, elapsed, cap_lost, word):
    reason = guard.reason_to_end(available, elapsed, 60, cap_lost)
    assert reason is None if word is None else word in reason


@pytest.mark.parametrize(("unit", "meant"), [
    ("[Unit]\nConditionHost=box-a\n", True),
    ("[Unit]\nConditionHost=box-b\n", False),
    ("[Unit]\nDescription=for everyone\n", True),
])
def test_the_unit_file_says_which_machine_it_is_for(unit, meant):
    assert machine.unit_names_host(unit, "box-a") is meant


@pytest.mark.parametrize(("service", "limit", "wanted"), [
    (None, None, ClockRule()),
    ("", " ", ClockRule()),
    ("a.service", "2100", ClockRule("a.service", 2100.0)),
    (None, "1950.5", ClockRule(None, 1950.5)),
    ("a.service", None, "ENGINE_CLOCK_LIMIT_MHZ is not"),
    ("a.service", "fast", "'fast' and not a clock"),
    (None, "0", "'0' and not a clock"),
    (None, "nan", "'nan' and not a clock"),
    (None, "inf", "'inf' and not a clock"),
])
def test_the_clock_settings_are_read_strictly(monkeypatch, service, limit, wanted):
    for name, value in ((machine.SERVICE_VARIABLE, service), (machine.LIMIT_VARIABLE, limit)):
        if value is not None:
            monkeypatch.setenv(name, value)
    asked = []
    monkeypatch.setattr(machine, "_output", lambda command, timeout_s=20.0: asked.append(command))
    rule, state = machine.clock_rule(), machine.cap_state()
    if isinstance(wanted, str):
        assert wanted in rule.problem and state == CapState(False, False, rule.problem) and not asked
        for readings in (HEAD, WORKER):
            (reason,) = guard.refusals(replace(readings, cap=state), NEED)
            assert wanted in reason
    else:
        assert rule == wanted
        assert (state is None) == (wanted.service is None) == (not asked)
        assert all(command[-1] == "a.service" for command in asked)


@pytest.mark.parametrize(("show", "unit", "wanted"), [
    (None, None, CapState(False, False, "systemctl does not answer")),
    ("LoadState=masked\nActiveState=inactive\n", "", CapState(False, False, "its load state is masked")),
    ("", None, CapState(False, False, "its load state is missing")),
    ("LoadState=loaded\nActiveState=active\n", None, CapState(False, False, "its unit file cannot be read")),
    ("LoadState=not-found\nActiveState=inactive\n", None, CapState(False, False)),
    ("LoadState=loaded\nActiveState=active\n", "[Unit]\nConditionHost=box-a\n", CapState(True, True)),
    ("LoadState=loaded\nActiveState=inactive\n", "[Unit]\nConditionHost=box-b\n", CapState(False, False)),
])
def test_a_cap_service_that_cannot_be_read_is_told_apart_from_one_that_is_absent(monkeypatch, show, unit, wanted):
    monkeypatch.setattr(machine, "_output", lambda command, timeout_s=20.0: show if command[1] == "show" else unit)
    monkeypatch.setattr(machine.socket, "gethostname", lambda: "box-a")
    for name, value in CAP_SETTINGS.items():
        monkeypatch.setenv(name, value)
    assert machine.cap_state() == wanted


def test_sources_that_do_not_answer(monkeypatch):
    monkeypatch.setattr(machine, "_output", lambda command, timeout_s=20.0: None)
    assert machine.gpu_programs() is None
    assert set(machine.gpu_now().values()) == {None}


def test_a_command_that_hangs_or_fails_gives_nothing_and_holds_nobody_up():
    before = time.monotonic()
    assert machine._output(["sleep", "30"], timeout_s=0.2) is None
    assert time.monotonic() - before < 5
    assert machine._output(["false"]) is None and machine._output(["no-such-command-here"]) is None
    assert machine._output(["echo", "yes"]) == "yes\n"


def test_the_commit_of_sageattention_is_read_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(machine.sys, "prefix", str(tmp_path))
    assert machine.sage_commit() is None
    (tmp_path / "sageattention-commit.txt").write_text("main\n")
    assert machine.sage_commit() is None
    (tmp_path / "sageattention-commit.txt").write_text("5a" * 20 + "\n")
    assert machine.sage_commit() == "5a" * 20 == machine.versions()["sageattention_commit"]


@pytest.fixture
def quiet(monkeypatch):
    """A machine without a GPU, whose slow sources answer at once."""
    monkeypatch.setattr(machine, "gpu_now", lambda: {"gpu_c": 50.0})
    monkeypatch.setattr(machine, "temperatures", lambda: {"zone_max_c": 60.0})
    monkeypatch.setattr(machine, "cap_state", lambda: CapState(True, True))
    monkeypatch.setattr(guard, "GRACE_S", 1.0)


def _watch(tmp_path, code, limit_s=30.0, available=lambda: 50 * GIB, rule=ClockRule(), stop=None):
    return guard.Watch([sys.executable, "-c", code], limit_s, tmp_path / "watch.jsonl", rule,
                       stop or guard.Stop(), available)


def _alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def test_a_measurement_that_ends_by_itself_keeps_its_code(tmp_path, quiet):
    watch = _watch(tmp_path, "raise SystemExit(7)")
    assert watch.run() == 7
    assert watch.reason is None
    assert watch.samples()[0]["gpu_c"] == 50.0


@pytest.mark.parametrize("ignores_requests", (False, True))
def test_short_memory_ends_the_measurement_and_its_children(tmp_path, quiet, ignores_requests):
    pids = tmp_path / "pids"
    code = (f"import os, signal, subprocess, sys, time\n"
            f"{'signal.signal(signal.SIGTERM, signal.SIG_IGN)' if ignores_requests else ''}\n"
            f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({str(pids)!r} + '.part', 'w').write(f'{{os.getpid()}} {{child.pid}}')\n"
            f"os.replace({str(pids)!r} + '.part', {str(pids)!r})\n"
            f"time.sleep(60)\n")
    watch = _watch(tmp_path, code, available=lambda: 9 * GIB if pids.exists() else 50 * GIB)
    assert watch.run() == guard.ENDED
    assert "9.0 GiB" in watch.reason
    assert watch.least_available == 9 * GIB
    deadline = time.monotonic() + 5
    while any(_alive(pid) for pid in pids.read_text().split()) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not any(_alive(pid) for pid in pids.read_text().split())


def test_the_time_limit_holds(tmp_path, quiet):
    watch = _watch(tmp_path, "import time; time.sleep(60)", limit_s=0.5)
    assert watch.run() == guard.ENDED
    assert "time limit" in watch.reason


def test_a_lost_clock_cap_ends_the_run_on_the_head(tmp_path, quiet, monkeypatch):
    monkeypatch.setattr(machine, "cap_state", lambda: CapState(True, False))
    watch = _watch(tmp_path, "import time; time.sleep(60)", rule=CAPPED)
    assert watch.run() == guard.ENDED
    assert "clock cap service stopped" in watch.reason


def _raises(*_):
    raise OSError("the sensor is gone")


def test_a_failing_sensor_or_a_full_drive_does_not_hide_a_lost_cap(tmp_path, quiet, monkeypatch):
    monkeypatch.setattr(machine, "temperatures", _raises)
    monkeypatch.setattr(guard, "SLOW_LOOK_EVERY_S", 0.05)
    states = iter([CapState(True, True)] * 5)
    monkeypatch.setattr(machine, "cap_state", lambda: next(states, CapState(True, False)))
    watch = _watch(tmp_path, "import time; time.sleep(60)", rule=CAPPED)
    assert watch.run() == guard.ENDED and "stopped being active" in watch.reason
    assert watch.samples()[-1]["gpu_c"] == 50.0
    monkeypatch.setattr(guard.Watch, "_write", _raises)
    watch = _watch(tmp_path, "import time; time.sleep(60)", rule=CAPPED)
    assert watch.run() == guard.ENDED and "stopped being active" in watch.reason


@pytest.mark.parametrize("source", (_raises, lambda: CapState(False, False, "systemctl does not answer"),
                                    lambda: time.sleep(3) or CapState(True, True)))
def test_a_cap_that_nobody_sees_ends_the_run_on_the_head(tmp_path, quiet, monkeypatch, source):
    monkeypatch.setattr(machine, "cap_state", source)
    monkeypatch.setattr(guard, "CAP_UNSEEN_S", 0.5)
    watch = _watch(tmp_path, "import time; time.sleep(60)", rule=CAPPED)
    assert watch.run() == guard.ENDED and "could not be read for" in watch.reason
    assert _watch(tmp_path, "import time; time.sleep(1)").run() == 0  # the worker has no cap


def test_a_driver_that_hangs_does_not_hide_the_cap(tmp_path, quiet, monkeypatch):
    monkeypatch.setattr(machine, "gpu_now", lambda: time.sleep(4) or {})
    monkeypatch.setattr(machine, "cap_state", lambda: CapState(True, False))
    watch = _watch(tmp_path, "import time; time.sleep(60)", limit_s=3, rule=CAPPED)
    assert watch.run() == guard.ENDED and "stopped being active" in watch.reason


def test_a_clock_above_the_cap_ends_the_run_on_the_head_only(tmp_path, quiet, monkeypatch):
    monkeypatch.setattr(machine, "gpu_now", lambda: {"gpu_mhz": 2115.0})
    watch = _watch(tmp_path, "import time; time.sleep(60)", rule=CAPPED)
    assert watch.run() == guard.ENDED and "2115 MHz" in watch.reason
    assert _watch(tmp_path, "import time; time.sleep(1)").run() == 0
    monkeypatch.setattr(machine, "gpu_now", lambda: {"gpu_mhz": 2100.0})
    assert _watch(tmp_path, "import time; time.sleep(1)", rule=CAPPED).run() == 0


def test_a_limit_without_a_service_still_holds(tmp_path, quiet, monkeypatch):
    monkeypatch.setattr(machine, "gpu_now", lambda: {"gpu_mhz": 2000.0})
    watch = _watch(tmp_path, "import time; time.sleep(60)", rule=ClockRule(None, 1900.0))
    assert watch.run() == guard.ENDED and "above the cap of 1900" in watch.reason
    (tmp_path / "two").mkdir()
    watch = _watch(tmp_path / "two", "import time; time.sleep(1)", rule=ClockRule(None, 2100.0))
    assert watch.run() == 0 and "cap_active" not in watch.samples()[0]


def test_a_signal_to_the_watcher_ends_the_measurement(tmp_path, quiet):
    before = signal.getsignal(signal.SIGTERM)
    with guard.Stop() as stop:
        watch = _watch(tmp_path, "import time; time.sleep(60)", stop=stop)
        threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGTERM)).start()
        assert watch.run() == guard.ENDED
    assert watch.reason == "stopped by SIGTERM"
    assert signal.getsignal(signal.SIGTERM) is before


SCRIPT = '''
import sys
from benchmark.engine import guard, machine

head = "--not-the-head" not in sys.argv
machine.cap_state = lambda: machine.CapState(head, head) if machine.clock_rule().service else None
machine.gpu_programs = lambda: ()
machine.memory = lambda: {"MemTotal": 120 * machine.GIB, "MemAvailable": 50 * machine.GIB}
machine.gpu_now = lambda: {"gpu_c": 40.0, "gpu_mhz": 2100.0}

def measure(run):
    import time
    (run.temp / "scratch").write_text("x")
    started = time.time()
    time.sleep(0.5)
    run.record("tiny", {"file": run.args.out}, [1.5, 2.5], {"median": 2.0}, started, {"compile_s": 0.1})
    if run.args.fail:
        raise RuntimeError("after the record")

def slow_record(*given, **named):
    import os, signal
    if "--signal-at-the-end" in sys.argv:
        os.kill(os.getpid(), signal.SIGTERM)
    return write(*given, **named)

write, guard.records.write = guard.records.write, slow_record

def main():
    parser = guard.parser("A test.")
    parser.add_argument("--signal-at-the-end", action="store_true")
    parser.add_argument("--fail", action="store_true")
    parser.add_argument("--not-the-head", action="store_true")
    args = parser.parse_args()
    return guard.run("measurement_under_test", args, None, guard.Need(0, 60), measure)

if __name__ == "__main__":
    raise SystemExit(main())
'''


@pytest.fixture
def script(tmp_path):
    (tmp_path / "measurement_under_test.py").write_text(SCRIPT)
    out = tmp_path / "out"

    def start(*extra, role="head", settings=CAP_SETTINGS):
        path = os.pathsep.join([str(tmp_path), str(REPO), str(REPO / "src")])
        command = [sys.executable, "-m", "measurement_under_test", "--role", role, "--out", str(out),
                   "--lock", str(tmp_path / "lock"), *extra]
        done = subprocess.run(command, env={**os.environ, "PYTHONPATH": path, **settings}, capture_output=True,
                              text=True, timeout=120, cwd=tmp_path)
        return done, {name.name.split("-", 2)[2]: json.loads(name.read_text()) for name in out.glob("*.json")}, out
    return start


@pytest.mark.parametrize("fail", (False, True))
def test_a_whole_run_leaves_records_and_nothing_else(script, fail):
    done, found, out = script(*(["--fail"] if fail else []))
    assert done.returncode == (1 if fail else 0), done.stderr
    assert sorted(found) == ["tiny-head.json", "watch-measurement_under_test-head.json"]
    assert all(name.suffix == ".json" for name in out.iterdir())
    record = found["tiny-head.json"]
    assert record["samples"] == [1.5, 2.5] and record["warm_up"] == {"compile_s": 0.1}
    assert record["settings"] == {"file": "out"}
    assert record["role"] == "head" and record["memory_at_the_end"]["MemAvailable"] > 0
    assert {"python", "torch", "kernel"} <= set(record["versions"]) and "commit" in record["git"]
    assert found["watch-measurement_under_test-head.json"]["samples"][0]["gpu_mhz"] == 2100.0


def test_every_record_says_what_was_known_about_the_clock_cap(script):
    done, found, _ = script()
    assert "warning" not in done.stderr and len(found) == 2
    for record in found.values():
        assert record["clock_cap"] == {"service": "named in ENGINE_CLOCK_SERVICE", "limit_mhz": 2100.0}
        assert CAPPED.service not in json.dumps(record)
    assert "cap_active" in found["watch-measurement_under_test-head.json"]["samples"][0]


@pytest.mark.parametrize("role", ("head", "worker"))
def test_without_a_cap_service_every_start_warns_and_the_record_says_only_that_it_is_not_set(script, role):
    for extra in (("--check-only",), ()):
        done, found, _ = script(*extra, role=role, settings={})
        assert done.returncode == 0 and done.stderr.count("warning: ENGINE_CLOCK_SERVICE is not set") == 1, extra
    assert len(found) == 2
    for record in found.values():
        assert record["clock_cap"] == {"service": "ENGINE_CLOCK_SERVICE is not set", "limit_mhz": None}


def test_the_worker_leaves_the_heads_limit_aside(script):
    slow = {**CAP_SETTINGS, machine.LIMIT_VARIABLE: "1000"}  # the made-up GPU runs at 2,100 MHz
    assert script(settings=slow)[0].returncode == guard.ENDED
    done, _, _ = script("--not-the-head", role="worker", settings=slow)
    assert done.returncode == 0 and "warning" not in done.stderr, done.stderr


def test_a_signal_during_the_last_record_still_cleans_up(script):
    done, found, out = script("--signal-at-the-end")
    assert "watch-measurement_under_test-head.json" in found, done.stderr
    assert all(name.suffix == ".json" for name in out.iterdir())


def test_the_folder_of_a_killed_watcher_is_removed_by_the_next_run(script, tmp_path):
    gone = subprocess.Popen(["true"])
    gone.wait()
    for name, pid in (("running-dead", gone.pid), ("running-alive", os.getpid())):
        (tmp_path / "out" / name).mkdir(parents=True)
        (tmp_path / "out" / name / guard.WATCHER).write_text(str(pid))
    done, _, out = script()
    assert done.returncode == 0 and "removed running-dead" in done.stderr
    assert [name.name for name in out.iterdir() if name.is_dir()] == ["running-alive"]


def test_two_measurements_never_run_together(script, tmp_path):
    with guard.only_one(tmp_path / "lock") as taken:
        assert taken is None
        for extra in ((), ("--check-only",)):
            done, found, _ = script(*extra)
            assert done.returncode == guard.REFUSED and "holds the lock" in done.stderr and not found
    assert script("--check-only")[0].returncode == 0


def test_the_lock_is_one_file_for_scripts_and_environment(monkeypatch, tmp_path):
    monkeypatch.delenv(guard.LOCK_VARIABLE, raising=False)
    usual = guard.lock_path()
    assert usual.is_absolute() and usual.name in (REPO / "benchmark/engine/env/make_env.sh").read_text()
    monkeypatch.setenv(guard.LOCK_VARIABLE, str(tmp_path / "other"))
    assert guard.lock_path() == tmp_path / "other"


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs flock")
def test_the_environment_is_not_built_beside_a_measurement(tmp_path):
    bin_folder = tmp_path / "toolkit/bin"
    bin_folder.mkdir(parents=True)
    for name in ("nvcc", "uv", "git", "systemd-run"):  # stand-ins: nothing may be started
        (bin_folder / name).write_text("#!/bin/sh\nexit 99\n")
        (bin_folder / name).chmod(0o755)
    env = {**os.environ, "CUDA_HOME": str(tmp_path / "toolkit"), "PATH": f"{bin_folder}:{os.environ['PATH']}",
           guard.LOCK_VARIABLE: str(tmp_path / "lock")}
    command = ["bash", str(REPO / "benchmark/engine/env/make_env.sh"), str(tmp_path / "new"), "a" * 40]
    with guard.only_one(tmp_path / "lock"):
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "holds the lock" in done.stderr
    assert not (tmp_path / "new").exists()


def test_check_only_starts_nothing(script):
    done, found, out = script("--check-only")
    assert done.returncode == 0 and "may start" in done.stdout
    assert found == {} and not out.exists()


def test_the_measuring_half_does_not_run_without_a_watcher(script, tmp_path):
    done, found, _ = script("--under-watch", str(tmp_path))
    assert done.returncode == 1 and "under its watcher only" in done.stderr
    assert found == {}


def test_a_record_keeps_no_path_and_never_stays_half_written(tmp_path):
    with pytest.raises(TypeError):
        records.write(tmp_path, "bad", "head", {}, object(), {}, None, None, time.time())
    assert list(tmp_path.iterdir()) == []
    args = guard.parser("A test.").parse_args(["--role", "head", "--out", str(tmp_path)])
    assert records.settings_of(args) == {"limit_s": None}


def test_no_file_of_the_engine_names_a_machines_own_service():
    for folder in ("benchmark/engine", "src/dgx_monarch/engine"):
        for path in (REPO / folder).rglob("*.*"):
            if path.suffix in (".py", ".md", ".sh", ".txt"):
                assert not re.search(r"""["'`][\w@-]+\.service\b""", path.read_text(encoding="utf-8")), path


def test_a_line_cut_off_in_the_log_is_left_out(tmp_path):
    log = tmp_path / "watch.jsonl"
    log.write_text('{"t": 1.0}\n{"t": 2.0}\n{"t": 3.')
    assert records.machine_between(log, 1.5, 9) == [{"t": 2.0}]
    assert records.read_log(tmp_path / "absent") == []
