"""When a stop asks the liveness proof, and what it does with an answer that comes too late.

A fake clock stands in for the wait, so no test here starts a process.
"""
from __future__ import annotations

import threading

import pytest

from dgx_monarch import mesh_stop


class _Clock:
    """A stop that never ends: each wait moves the clock by the time it was given."""

    def __init__(self) -> None:
        self.now = 0.0

    def is_set(self) -> bool:
        return False

    def wait(self, timeout: float) -> bool:
        self.now += max(0.0, timeout)
        return False


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(mesh_stop.time, "monotonic", lambda: clock.now)
    return clock


@pytest.mark.parametrize(("wait_s", "asked_at"), [
    (mesh_stop.PROOF_BUDGET_S, []),
    (mesh_stop.PROOF_BUDGET_S + 0.5, [mesh_stop.PROOF_AT_S[0]]),
], ids=["one_budget", "just_above"])
def test_a_stop_asks_only_when_its_wait_is_longer_than_one_probe_budget(clock, monkeypatch, wait_s, asked_at):
    asked: list[float] = []

    def ask(_proof, _budget_s):
        asked.append(clock.now)
        answer = mesh_stop._Answer()
        answer.gone = True
        answer.done.set()
        return answer

    monkeypatch.setattr(mesh_stop, "_ask_beside", ask)
    assert mesh_stop._wait_or_prove(clock, wait_s, lambda: True) is bool(asked_at)
    assert asked == asked_at


def test_a_gone_that_comes_after_the_bound_is_not_used(clock):
    release, finished = threading.Event(), threading.Event()

    def late_probe() -> bool:
        release.wait(5.0)
        finished.set()
        return True

    wait_s = mesh_stop.PROOF_BUDGET_S + 0.5
    try:
        assert mesh_stop._wait_or_prove(clock, wait_s, late_probe) is False
        assert clock.now == pytest.approx(wait_s)  # the probe did not lengthen the wait
    finally:
        release.set()
    assert finished.wait(5.0)
