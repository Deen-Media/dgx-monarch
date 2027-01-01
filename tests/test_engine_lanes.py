"""A result is judged only if everything that was to work beside it really worked. No GPU, no cable and no real clock."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.engine import a02_drive_busy, a07_cable, a08_layer_rig, guard, lanes, rig  # noqa: E402
from benchmark.engine.shapes import SHAPES, RigShape  # noqa: E402

from dgx_monarch.engine.weights import reader  # noqa: E402
from dgx_monarch.engine.weights.buffers import HostBuffer  # noqa: E402
from dgx_monarch.engine.weights.reader import Piece, ReadSample  # noqa: E402
from dgx_monarch.engine.weights.slots import SlotError  # noqa: E402

BLOCK = 4096
TINY = RigShape("tiny", tokens=40, first_rows=24, weights="int8", slots=2, resident=1, layers=4, expert_layers=3,
                width=48, query_heads=4, key_heads=2, head_size=16, expert_heads=4, expert_width=16, expert_hidden=64,
                experts_per_head=32, chosen=3, dense_bytes=5 * 64 * 48 * 2)


class _Clock:
    """Stands in for the module ``time``. It moves when somebody sleeps, and a little with every look."""

    def __init__(self, look_s=0.0):
        self.now, self._look_s = 100.0, look_s
        self.time, self.strftime, self.gmtime = time.time, time.strftime, time.gmtime

    def perf_counter(self):
        self.now += self._look_s
        return self.now

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class _TimedLane:
    """A lane without a thread. It finishes a sample every ``every`` seconds, but none between two moments."""

    def __init__(self, clock, name, every=1.0, still=(0.0, 0.0)):
        self._clock, self.name, self._every, self._still = clock, name, every, still
        self._from = None

    def start(self):
        self._from = self._clock.now

    def halt(self):
        pass

    def raise_error(self):
        pass

    def finished(self):
        count = int((self._clock.now - self._from) / self._every + 1e-9)
        moments = [self._from + self._every * number for number in range(1, count + 1)]
        return [moment for moment in moments if not self._still[0] < moment < self._still[1]]


class _TimedDrive(_TimedLane):
    @property
    def samples(self):
        return [ReadSample(number, ended, 1.0, 0.0, 0.0, 5_000_000_000) for number, ended in enumerate(self.finished())]


class _TimedWork(_TimedLane):
    @property
    def samples(self):
        return [(ended, self._every) for ended in self.finished()]

    def tflops(self, seconds):
        return 1 / seconds

    rate = tflops


class _Link:
    """The other Spark. ``answers`` is what it says each time both are asked for their largest number, then always 0."""

    rank, world = 0, 2

    def __init__(self, *answers):
        self._answers, self.met = list(answers), []

    def most(self, value):
        return max(value, self._answers.pop(0) if self._answers else 0)

    def meet(self, name):
        self.met.append(name)

    def close(self):
        pass


def _broken_drive():
    """A real drive lane whose first direct read fails."""
    def read(*given):
        raise OSError("the drive is gone")

    return lanes.DriveLane(None, SimpleNamespace(read=read), [HostBuffer(BLOCK, "system")], [Piece(0, 0, BLOCK)])


def _run(tmp_path, script, *given):
    parsed = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(script.guard, "run", lambda module, args, argv, need, measure: parsed.append(args) or 0)
        script.main(["--role", "head", "--out", str(tmp_path / "out"), *given])
    (tmp_path / "out").mkdir()
    return guard.Run(parsed[0], "head", parsed[0].out, tmp_path, tmp_path / "watch.jsonl")


def _summaries(run):
    return [json.loads(path.read_text())["summary"] for path in sorted(run.out.glob("*.json"))]


def _cable_run(tmp_path, monkeypatch, drive, clock, link=None):
    """A7 beside a drive and a GPU lane. The exchanges take one look at the clock, which is quick enough to pass."""
    link = link or _Link()
    monkeypatch.setattr(a07_cable, "time", clock)
    monkeypatch.setattr(lanes, "time", clock)
    monkeypatch.setattr(a07_cable, "open_link", lambda args: link)
    monkeypatch.setattr(a07_cable, "_drive_lane", lambda args, clean: drive)
    monkeypatch.setattr(a07_cable, "_prepare", lambda *given: (lambda: None, lambda got: True))
    monkeypatch.setattr(a07_cable.machine, "rail_bytes", dict)
    monkeypatch.setattr(lanes, "GpuLane", lambda: _TimedLane(clock, "GPU lane"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return _run(tmp_path, a07_cable, "--world", "2", "--address", "192.0.2.1", "--busy", "drive,gpu", "--file", "x",
                "--sizes-mb", "60", "--cases", "gather", "--seconds", "60")


def test_the_cable_is_not_judged_beside_a_drive_that_failed_at_its_first_read(tmp_path, monkeypatch):
    clock, drive = _Clock(0.001), _broken_drive()
    run = _cable_run(tmp_path, monkeypatch, drive, clock)
    start = drive.start
    drive.start = lambda: (start(), drive._thread.join())  # it has failed before anything is measured
    with pytest.raises(RuntimeError, match="drive lane failed"):
        a07_cable.measure(run)
    assert _summaries(run) == []


def test_the_cable_is_not_judged_beside_a_drive_that_fails_during_the_case(tmp_path, monkeypatch):
    clock = _Clock(0.001)
    drive = _TimedLane(clock, "drive lane")

    def fails_later():
        if clock.now > 130:
            raise RuntimeError("drive lane failed")

    drive.raise_error = fails_later
    run = _cable_run(tmp_path, monkeypatch, drive, clock)
    with pytest.raises(RuntimeError, match="drive lane failed"):
        a07_cable.measure(run)
    assert _summaries(run) == []


@pytest.mark.parametrize(("still", "other_idle", "reason"), [
    ((0, 0), False, None), ((120, 150), False, "drive lane stood still for"), ((0, 0), True, "other Spark"),
])
def test_the_cable_is_judged_only_if_every_lane_worked_all_the_time(tmp_path, monkeypatch, capsys, still, other_idle,
                                                                    reason):
    clock = _Clock(0.001)
    link = _Link(0, 0, int(other_idle))  # asked for the number of exchanges, for wrong bytes, and for idle lanes
    run = _cable_run(tmp_path, monkeypatch, _TimedLane(clock, "drive lane", still=still), clock, link)
    a07_cable.measure(run)
    (summary,) = _summaries(run)
    assert summary["gb_per_s"] > a07_cable.PASS_GB_PER_S
    if reason is None:
        assert summary["passed"] is True and summary["no_verdict_because"] is None
    else:
        assert summary["passed"] is None and reason in summary["no_verdict_because"]
        assert reason in capsys.readouterr().out


@pytest.mark.parametrize(("gpu_still", "cable_still", "other_idle", "passed", "reason"), [
    ((0, 0), (0, 0), False, True, None), ((400, 460), (0, 0), False, None, "GPU lane stood still for"),
    ((0, 0), (400, 460), False, None, "cable lane stood still for"), ((0, 0), (0, 0), True, None, "other Spark"),
])
def test_the_drive_is_judged_only_beside_a_gpu_and_a_cable_that_worked_all_the_time(
        tmp_path, monkeypatch, gpu_still, cable_still, other_idle, passed, reason):
    clock, link = _Clock(), _Link(int(other_idle))
    file = SimpleNamespace(nbytes=4 * TINY.layer_bytes)
    monkeypatch.setitem(SHAPES, "720p6s-high", TINY)
    monkeypatch.setattr(reader, "DirectFile", lambda path: _Open(file))
    monkeypatch.setattr(a02_drive_busy, "time", clock)
    monkeypatch.setattr(a02_drive_busy, "open_link", lambda args: link)
    monkeypatch.setattr(a02_drive_busy, "trial_file", lambda *given: None)
    monkeypatch.setattr(lanes, "time", clock)
    monkeypatch.setattr(lanes, "DriveLane", lambda *given: _TimedDrive(clock, "drive lane"))
    monkeypatch.setattr(lanes, "GpuLane", lambda: _TimedWork(clock, "GPU lane", 0.5, gpu_still))
    monkeypatch.setattr(lanes, "CableLane", lambda *given: _TimedWork(clock, "cable lane", 0.5, cable_still))
    run = _run(tmp_path, a02_drive_busy, "--world", "2", "--address", "192.0.2.1", "--file", "x", "--memory", "system",
               "--alone-seconds", "60", "--seconds", "600")
    a02_drive_busy.measure(run)
    (summary,) = _summaries(run)
    assert summary["passed"] is passed and summary["sustained_gb_per_s"] == pytest.approx(5.0, rel=0.05)
    assert reason is None or (reason in summary["judgement"] and "no verdict" in summary["judgement"])
    assert link.met[-1] == "every lane is at work"


class _Open:
    def __init__(self, file):
        self._file = file

    def __enter__(self):
        return self._file

    def __exit__(self, *given):
        pass


def test_a_step_is_not_judged_beside_a_drive_that_failed_while_reading_ahead(tmp_path, monkeypatch):
    """The last step has all its layers. The read for the step after it fails, and no step asks for that one."""
    steps, reads, over = [], [], threading.Event()

    def read(*given):
        reads.append(given)
        if len(reads) > 8:  # two layers in each of four steps
            over.wait()
            raise OSError("the drive is gone")

    class WatchedRig(rig.LayerRig):
        def __init__(self, *given, **named):
            super().__init__(*given, device="cpu", **named)

        def step(self):
            steps.append(super().step())
            if len(steps) == 4:
                over.set()
                self._stream._thread.join()
            return steps[-1]

    clock = _Clock()
    clock.monotonic = lambda: len(steps)
    monkeypatch.setitem(SHAPES, "720p6s-high", TINY)
    monkeypatch.setattr(reader, "DirectFile", lambda path: _Open(SimpleNamespace(nbytes=2 * TINY.layer_bytes)))
    monkeypatch.setattr(reader, "make_backend", lambda *given: SimpleNamespace(read=read, close=lambda: None))
    monkeypatch.setattr(rig, "LayerRig", WatchedRig)
    monkeypatch.setattr(a08_layer_rig, "time", clock)
    monkeypatch.setenv("TRITON_CACHE_DIR", "")
    run = _run(tmp_path, a08_layer_rig, "--file", "x", "--memory", "system", "--lanes", "maths+drive",
               "--attention", "plain-attention", "--experts", "standin-experts", "--streams", "standin-streams",
               "--load", "even", "--seconds", "3")
    with pytest.raises(SlotError, match="has stopped"):
        a08_layer_rig.measure(run)
    assert len(steps) == 4 and _summaries(run) == []


def test_a_lane_that_never_finishes_anything_ends_the_wait(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(lanes, "time", clock)
    lane = _TimedLane(clock, "GPU lane", every=1e9)
    lane.start()
    with pytest.raises(RuntimeError, match="GPU lane finished nothing for 330 s"):
        lanes.wait_until_at_work([lane])
    assert "GPU lane did not work" in lanes.stood_still([lane], 0.0, 1.0)


def test_a_short_rest_and_a_long_sample_are_not_standing_still():
    def lane(*ended):
        return SimpleNamespace(name="drive lane", finished=lambda: list(ended))

    assert lanes.stood_still([lane(0.0, 0.1, 0.2, 2.9, 3.0)], 0.1, 3.0) is None  # under three seconds
    assert lanes.stood_still([lane(0.0, 2.0, 4.0)], 2.1, 2.3) is None  # the window lies inside one sample
    assert "stood still for 30 s" in lanes.stood_still([lane(0.0, 2.0, 32.0)], 2.1, 2.3)
    assert "stood still for 48 s" in lanes.stood_still([lane(0.0, 1.0, 2.0)], 1.5, 50.0)  # and never again
