"""The sweep's waits run on the monotonic clock, and a memory sampler closes cleanly.

A wall clock that NTP steps during a wait would end a memory-floor wait, an
attach pace or a queue wait early, or stretch it. Each test fakes both clocks,
and the wall clock jumps a day forward on every read, so a wait timed on it
ends early and its slept total shows it; no test sleeps.
A sampler thread that outlives its join may still be filing a read error, so
close() must not walk that dictionary while the thread can write it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.sweep import driver, run  # noqa: E402


class Clocks:
    def __init__(self) -> None:
        self.now = 1000.0
        self.wall_now = 1.7e9
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    def wall(self) -> float:
        # A stepped clock: a deadline read off it passes at once.
        self.wall_now += 86400.0
        return self.wall_now


@pytest.fixture
def clocks(monkeypatch) -> Clocks:
    clocks = Clocks()
    for module in (run, driver):
        monkeypatch.setattr(module.time, "monotonic", clocks.monotonic)
        monkeypatch.setattr(module.time, "sleep", clocks.sleep)
        monkeypatch.setattr(module.time, "time", clocks.wall)
    return clocks


def test_the_memory_floor_wait_ends_on_the_monotonic_clock(clocks, monkeypatch):
    readings = iter(range(100))
    monkeypatch.setattr(run, "_mem_gib", lambda host: ({"MemAvailable": float(next(readings))}, ""))
    answer = run.wait_for_memory([""], 1000.0, 60.0)
    assert answer["cleared"] is False and "stalled" not in answer
    assert 60.0 <= sum(clocks.slept) <= 75.0


def test_the_attach_pace_counts_on_the_monotonic_clock(clocks, monkeypatch):
    watch = run.SessionWatch("http://fake", pace_s=30.0)
    monkeypatch.setattr(watch, "mesh_block", lambda: {})
    watch.recycled("ok")
    clocks.now += 10.0
    watch.wait_to_attach()
    assert clocks.slept == [20.0]


def test_the_queue_wait_counts_on_the_monotonic_clock(clocks, monkeypatch):
    monkeypatch.setattr(driver, "get", lambda url, timeout=60.0:
                        {"queue_running": [[0, "p", {}, {}, []]], "queue_pending": []})
    assert driver.idle("http://fake", 20.0) is False
    assert sum(clocks.slept) == 20.0


class _Watched(dict):
    """read_errors that fails when walked while the sampler thread may still write it."""

    def __init__(self, alive) -> None:
        super().__init__(sibling="ssh timed out")
        self.alive = alive

    def items(self):
        if self.alive():
            raise AssertionError("close() walked read_errors while the thread could add to it")
        return super().items()


def test_close_with_a_sampler_thread_that_will_not_stop_reports_it_without_walking(tmp_path,
                                                                                  monkeypatch):
    sampler = run.Sampler(["", "sibling"], tmp_path / "mem.jsonl")
    monkeypatch.setattr(sampler, "join", lambda timeout=None: None)
    monkeypatch.setattr(sampler, "is_alive", lambda: True)
    sampler.read_errors = _Watched(sampler.is_alive)
    sampler.close()
    assert sampler.summary == {"memory_error": "the sampler thread did not stop"}


def test_close_files_each_read_error_once_the_thread_has_stopped(tmp_path, monkeypatch):
    sampler = run.Sampler(["", "sibling"], tmp_path / "mem.jsonl")
    monkeypatch.setattr(sampler, "join", lambda timeout=None: None)
    monkeypatch.setattr(sampler, "is_alive", lambda: False)
    sampler.read_errors = _Watched(sampler.is_alive)
    sampler.close()
    assert sampler.summary == {"sibling": {"read_error": "ssh timed out"}}


def test_sample_once_writes_wall_timestamps_while_waits_use_monotonic(clocks, tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(run, "_mem_gib", lambda host: ({"MemAvailable": 64.0}, ""))
    out = tmp_path / "mem.jsonl"
    sampler = run.Sampler([""], out, label="cold")
    with out.open("a") as handle:
        row = sampler.sample_once(handle)
    assert row["t"] == clocks.wall_now and row["t"] != clocks.now
    saved = json.loads(out.read_text().strip())
    assert saved["t"] == clocks.wall_now and saved["leg"] == "cold"


def test_run_leg_keeps_its_record_on_sampler_join_timeout_without_iterating_live_errors(
        tmp_path, monkeypatch):
    class _StuckSampler(run.Sampler):
        def start(self) -> None:
            self.read_errors = _Watched(self.is_alive)

        def join(self, timeout=None) -> None:
            return None

        def is_alive(self) -> bool:
            return True

    (tmp_path / "output").mkdir()
    monkeypatch.setattr(run, "Sampler", _StuckSampler)
    monkeypatch.setattr(run, "queue_and_wait", lambda *args, **kwargs:
                        (1.2, {"status": {"completed": True}, "outputs": {}}, "", "p-stuck"))
    monkeypatch.setattr(run, "leg_files", lambda *args, **kwargs: [])
    leg = run.run_leg({"id": "c1"}, {"driver": "http://fake", "comfy_dir": tmp_path},
                      "client", "cold", {}, "p1", 10.0, ["", "sibling"], tmp_path)
    assert leg["outcome"] == "render"
    assert leg["prompt_id"] == "p-stuck"
    assert leg["wall_s"] == 1.2
    assert leg["memory"] == {"memory_error": "the sampler thread did not stop"}
