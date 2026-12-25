"""The stop probe calls a rank stopped only on proof: its pid is free, another process's, or a lone zombie.

test_stop_future_contract.py runs tests/stop_future_probe.py in processes of
its own; here its reading of one rank is checked against a made-up procfs,
with no process started. A leader that has exited while a sibling thread still
runs holds the rank's memory, and a rank whose files cannot be read may still
run, so reading either as stopped would let the probe pass a stop that left a
rank running.
"""
from __future__ import annotations

import pytest

import stop_future_probe as probe

PID, START = 4242, 77


def _stat(state: str, start: int = START) -> str:
    return f"{PID} (rank (0)) {state} 1 " + "0 " * 17 + f"{start} 0 0\n"


def _proc(tmp_path, stat: str | None, threads: int | None = None) -> str:
    """A procfs with the rank's directory; ``stat`` None leaves its stat file out."""
    rank = tmp_path / str(PID)
    rank.mkdir()
    if stat is not None:
        (rank / "stat").write_text(stat)
    if threads is not None:
        (rank / "status").write_text(f"Name:\trank\nThreads:\t{threads}\n")
    return str(tmp_path)


@pytest.mark.parametrize(("threads", "state"), [(2, "Z:threads"), (None, "Z:unknown"), (1, "Z")])
def test_a_zombie_leader_is_running_unless_its_group_is_gone(tmp_path, threads, state):
    assert probe._state(PID, START, _proc(tmp_path, _stat("Z"), threads)) == state
    assert probe._running(state) is (state != "Z")


@pytest.mark.parametrize("state", ["R", "S", "T"])
def test_a_rank_that_is_not_a_zombie_reads_as_its_state(tmp_path, state):
    assert probe._state(PID, START, _proc(tmp_path, _stat(state))) == state
    assert probe._running(state)


def test_a_free_pid_and_a_reused_one_are_gone(tmp_path):
    assert probe._state(PID, START, str(tmp_path)) == "gone"
    assert probe._state(PID, START, _proc(tmp_path, _stat("R", start=START + 1))) == "gone"
    assert not probe._running("gone")


@pytest.mark.parametrize("stat", [None, ""], ids=["missing", "empty"])
def test_a_rank_whose_stat_cannot_be_read_is_not_stopped(tmp_path, stat):
    """Its pid still stands, so nothing says the rank left."""
    state = probe._state(PID, START, _proc(tmp_path, stat))
    assert state == "unread" and probe._running(state)


@pytest.mark.parametrize(("first", "leaves", "expected"), [
    ("S", False, "unread"), ("S", True, "gone"), ("Z", True, "gone"),
], ids=["unreadable", "reaped", "zombie_reaped"])
def test_a_read_that_fails_after_the_identity_matched_is_gone_only_on_proof(
        tmp_path, monkeypatch, first, leaves, expected):
    root = _proc(tmp_path, _stat(first))
    stat = tmp_path / str(PID) / "stat"
    fails = "read_state" if first == "S" else "zombie_group"

    def fail(_pid, _root):
        stat.unlink()
        if leaves:
            stat.parent.rmdir()

    monkeypatch.setattr(probe.pi, fails, fail)
    state = probe._state(PID, START, root)
    assert state == expected and probe._running(state) is (expected != "gone")


def test_a_rank_whose_start_time_was_never_read_ends_the_probe(monkeypatch):
    """A stand-in start time would match no process, and the rank would read as gone."""
    monkeypatch.setattr(probe.pi, "read_stat", lambda _pid: None)
    with pytest.raises(RuntimeError, match="start time of rank process 4242 could not be read"):
        probe._start(PID)


def test_the_cleanup_after_the_probe_reports_a_rank_it_cannot_read_and_never_signals_it(tmp_path, monkeypatch):
    """The probe can crash before its own list is written; then this cleanup alone says what was left."""
    import json
    import signal

    import test_stop_future_contract as contract

    states = {11: "unread", 12: "S", 13: "gone", 14: "S"}  # three ranks and one child
    ranks_file = tmp_path / "ranks.json"
    ranks_file.write_text(json.dumps({"ranks": [[11, 1], [12, 1], [13, 1]], "children": [[14, 1]]}))
    signals = []
    monkeypatch.setattr(contract, "GRACE_S", 0.0)
    monkeypatch.setattr(contract, "_session_members", lambda _session, _born: set())
    monkeypatch.setattr(probe, "_state", lambda pid, _start: states[pid])
    monkeypatch.setattr(probe.pi, "alive", lambda pid, _start: states[pid] == "S")
    monkeypatch.setattr(probe.pi, "zombie_group", lambda _pid, _root=None: None)
    monkeypatch.setattr(contract.os, "kill", lambda pid, number: signals.append((pid, number)))

    assert contract._kill_left_ranks(ranks_file, session=1, born=1) == [11, 12]
    assert sorted(signals) == [(12, signal.SIGKILL), (14, signal.SIGKILL)]
