"""The stop probe counts a zombie leader whose other threads run, or whose group is unknown, as running.

test_stop_future_contract.py runs tests/stop_future_probe.py in processes of
its own; here its reading of one rank is checked against faked procfs
answers, with no process started. A leader that has exited while a sibling
thread still runs holds the rank's memory, so reading it as stopped would let
the probe pass a stop that left a rank running.
"""
from __future__ import annotations

import pytest

import stop_future_probe as probe


@pytest.mark.parametrize(("group", "running"), [("threads", True), ("unknown", True), ("gone", False)])
def test_a_zombie_leader_is_running_unless_its_group_is_gone(monkeypatch, group, running):
    monkeypatch.setattr(probe.pi, "alive", lambda _pid, _start, *_a: True)
    monkeypatch.setattr(probe.pi, "read_state", lambda _pid, *_a: "Z")
    monkeypatch.setattr(probe.pi, "zombie_group", lambda _pid, *_a: group, raising=False)
    state = probe._state(4242, 1)
    assert probe._running(state) is running, state


def test_a_leader_reaped_between_the_reads_is_gone_not_an_unknown_zombie(monkeypatch):
    answers = iter([True, False])
    monkeypatch.setattr(probe.pi, "alive", lambda _pid, _start, *_a: next(answers))
    monkeypatch.setattr(probe.pi, "read_state", lambda _pid, *_a: "Z")
    monkeypatch.setattr(probe.pi, "zombie_group", lambda _pid, *_a: None, raising=False)
    assert probe._state(4242, 1) == "gone"


@pytest.mark.parametrize(("state", "running"), [("R", True), ("S", True), ("T", True), ("gone", False)])
def test_a_rank_that_is_not_a_zombie_reads_as_its_state(monkeypatch, state, running):
    monkeypatch.setattr(probe.pi, "alive", lambda _pid, _start, *_a: state != "gone")
    monkeypatch.setattr(probe.pi, "read_state", lambda _pid, *_a: state)
    assert probe._running(probe._state(4242, 1)) is running
