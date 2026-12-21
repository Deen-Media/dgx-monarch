"""A cancel every rank of a fleet acts on at the same point (actor/cancel_agreement.py).

The driver cancels every rank, and the ranks see it at different moments. On a
fleet whose ranks are step-locked by their own collectives, every rank crosses
its flag at each step boundary, so all stop at the same step; before the
sampler a cancelled rank crosses ``CANCELLED`` in the exchange its peers reach
first, which they read as their own cancel. The two-rank cases run real Gloo
ranks in child processes.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

from dgx_monarch.actor import cancel_agreement, partial_load_guard, rank_readiness
from dgx_monarch.actor.sampling import RenderCancelledError, make_progress_callback
from rank_exit_helpers import ENDING

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.mark.parametrize("topology,world,locked", [
    ({"ulysses": 2}, 2, True), ({"ring": 2}, 2, True), ({"cfg": 2}, 2, True),
    ({"ulysses": 2, "fsdp": True}, 2, True), ({"dp": 2, "fsdp": True}, 2, True),
    ({"dp": 2, "ulysses": 2}, 4, True), ({"dp": 2, "cfg": 2}, 4, True),
    ({"dp": 2}, 2, False), ({"ulysses": 2}, 1, False), ({}, 2, False),
])
def test_only_a_fleet_locked_step_for_step_crosses_the_flag(topology, world, locked):
    """Pure dp runs no collective inside a step and an adaptive sampler may step apart there."""
    assert cancel_agreement.step_locked(topology, world) is locked


@pytest.mark.parametrize("topology,kind", [
    ({"ulysses": 2}, "world"), ({"ulysses": 2, "fsdp": True, "dp": 2}, "world"),
    ({"ulysses": 2, "dp": 2}, "sp"), ({"cfg": 2, "dp": 2}, "cfg"), ({"ulysses": 2, "cfg": 2, "dp": 2}, "replica"),
])
def test_beside_data_parallelism_the_flag_crosses_over_the_group_that_shares_the_calls(topology, kind):
    event = threading.Event()
    cancel_agreement.bind(event, types.SimpleNamespace(topology=topology, world=4))
    assert event.agree_at_step == kind


def test_an_unbound_render_reads_its_own_flag_and_crosses_nothing(monkeypatch):
    crossed: list = []
    monkeypatch.setattr(partial_load_guard, "all_ranks_verdict", lambda flag: crossed.append(flag) or 1)
    event = threading.Event()
    callback, _finish = make_progress_callback(None, 4, event)
    callback(0, None, None, 4)
    event.set()
    with pytest.raises(RenderCancelledError):
        callback(1, None, None, 4)
    assert crossed == []


def test_a_bound_render_stops_when_any_rank_is_cancelled(monkeypatch):
    peer_cancelled = {"value": False}
    monkeypatch.setattr(partial_load_guard, "_distributed_world", lambda: 2)
    monkeypatch.setattr(partial_load_guard, "all_ranks_verdict",
                        lambda go_on: int(go_on and not peer_cancelled["value"]))
    event = threading.Event()
    cancel_agreement.bind(event, types.SimpleNamespace(topology={"ulysses": 2}, world=2))
    callback, _finish = make_progress_callback(None, 4, event)
    callback(0, None, None, 4)  # nobody cancelled: the render goes on
    peer_cancelled["value"] = True
    with pytest.raises(RenderCancelledError):
        callback(1, None, None, 4)  # this rank's own flag is clear; its peer's is not


def test_a_cancel_crossed_before_sampling_stops_a_peer_at_its_readiness_flag(monkeypatch):
    """The peer reads CANCELLED as its own cancel, never as a refusal."""
    monkeypatch.setattr(partial_load_guard, "_distributed_world", lambda: 2)
    monkeypatch.setattr(partial_load_guard, "_all_ranks_full", lambda _flag: partial_load_guard.CANCELLED)
    with pytest.raises(RenderCancelledError):
        rank_readiness.ready_or_raise()
    sent: list = []
    monkeypatch.setattr(partial_load_guard, "_all_ranks_min", lambda values: sent.append(values) or values)
    cancel_agreement.cross_cancel(types.SimpleNamespace(world=2))
    assert sent == [[partial_load_guard.CANCELLED]]  # one element: the readiness flag's shape, and FSDP's guard's


_CHILD = '''
import datetime, json, pathlib, sys, threading, types
sys.path.insert(0, sys.argv[5])
rank, store, agree, out = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", sys.argv[4]
import torch
import torch.distributed as dist
dist.init_process_group("gloo", rank=rank, world_size=2, init_method="file://" + store,
                        timeout=datetime.timedelta(seconds=5))
from dgx_monarch.actor import cancel_agreement
from dgx_monarch.actor.sampling import RenderCancelledError, make_progress_callback

event = threading.Event()
if agree:
    cancel_agreement.bind(event, types.SimpleNamespace(topology={"ulysses": 2}, world=2))
callback, _finish = make_progress_callback(None, 8, event)
record = {"rank": rank}
try:
    for step in range(8):
        dist.all_reduce(torch.ones(4))  # the step's own collective, as Ulysses' all-to-all
        if step == 2 + rank:  # the driver's cancel lands one step later on rank 1
            event.set()
        callback(step, None, None, 8)
    record["stopped_at"] = "finished"
except RenderCancelledError:
    record["stopped_at"] = step
except Exception as exc:
    record["stopped_at"] = type(exc).__name__
pathlib.Path(out).write_text(json.dumps(record))
peer = pathlib.Path(out).with_name(f"rank{1 - rank}.json")
import time
deadline = time.monotonic() + 8
while time.monotonic() < deadline and not peer.exists():
    time.sleep(0.05)
''' + ENDING


def _two_ranks(tmp_path: Path, agree: bool) -> list[dict]:
    child = tmp_path / "cancel_child.py"
    child.write_text(_CHILD)
    outs = [tmp_path / f"rank{r}.json" for r in (0, 1)]
    logs = [(tmp_path / f"rank{r}.log").open("w") for r in (0, 1)]
    procs = [subprocess.Popen([sys.executable, str(child), str(r), str(tmp_path / "store"), "1" if agree else "0",
                               str(outs[r]), str(SRC)], stdout=logs[r], stderr=subprocess.STDOUT)
             for r in (0, 1)]
    try:
        for proc in procs:
            proc.wait(timeout=90)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
        for log in logs:
            log.close()
    missing = [str(out) for out in outs if not out.exists()]
    if missing:
        pytest.fail(f"a rank wrote no record: {missing}: "
                    + " | ".join((tmp_path / f"rank{r}.log").read_text()[-1500:] for r in (0, 1)))
    return [json.loads(out.read_text()) for out in outs]


def test_two_real_ranks_that_see_the_cancel_a_step_apart_stop_at_the_same_step(tmp_path):
    head, peer = _two_ranks(tmp_path, agree=True)
    assert head["stopped_at"] == peer["stopped_at"] == 2


def test_without_the_agreement_the_late_rank_is_left_in_the_next_collective(tmp_path):
    """The negative control: rank 0 stops at step 2, rank 1 enters step 3's collective alone."""
    head, peer = _two_ranks(tmp_path, agree=False)
    assert head["stopped_at"] == 2
    assert peer["stopped_at"] not in (2, 3, "finished"), peer  # the group timed out under it
