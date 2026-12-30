"""While the driver still stops a dead fleet, a refused render or Reset says so, and only that.

After a supervision failure (a lost Worker), a stall eviction, or a deliberate
eviction resumed at lease retirement, the supervision reconcile stops the old
fleet, holding the handle's lock across its proc stop. A render queued in that
window waits for the stop and then goes on (cleanup_wait); a Reset pressed in
it is refused, and so is a caller that does not wait. The verdicts and the
locks are the stop code's own. The words say the driver is still stopping
the old fleet, within about the limit of the reconcile's whole shutdown (the
group teardown's wait, the actor stop's cap and the proc stop's own limit),
and to try again when that ends, never to press Reset or restart ComfyUI, which
cannot help then (reconcile_running.cleanup_running_sentence). They hold only while
the reconcile is alive and within its own wait of its start; a refusal with no
reconcile running, or one stuck past that wait, keeps its old words.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest

from dgx_monarch import mesh, mesh_recycle, mesh_stop, mesh_teardown, reconcile_running
from dgx_monarch.log import get_logger
from test_exit_clean import _error_lines, _run
from test_mesh_creation_recovery import _ProcMesh, _spawn_returning, isolated_mesh_runtime  # noqa: F401
from topology_transition_helpers import _acks, _Future, _handle, _Workers

RUNNING = "the driver is still stopping the previous Worker fleet; that stop ends within about"
STALL_PROBE = Path(__file__).with_name("stall_cleanup_probe.py")
WARNING_TAIL = "The driver stops that fleet once no render holds it"


class _Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def reconcile():
    """A reconcile thread that is alive until the test ends, as one inside its proc stop is."""
    release = threading.Event()
    thread = threading.Thread(target=release.wait, args=(30,), name="dgxm-reconcile-stop", daemon=True)
    thread.start()
    yield thread
    release.set()
    thread.join(5)


def _running(handle, reconcile_thread, started_ago_s: float = 1.0) -> None:
    """What the launch and the reconcile thread's first act leave on the handle."""
    handle._supervision_reconcile_thread = reconcile_thread
    setattr(handle, reconcile_running.RECONCILE_STARTED, time.monotonic() - started_ago_s)


def _defunct_handle(reconcile_thread=None, started_ago_s: float = 1.0):
    handle, _old, _new = _handle(_Workers([_Future(_acks())]))
    handle.defunct = True  # what the publication leaves: the verdict reads "unresolved"
    if reconcile_thread is not None:
        _running(handle, reconcile_thread, started_ago_s)
    return handle


def _full_stop_s(proc_stop_bound_s: float | None = None) -> float:
    """The figure, read when it is used: the driver's admission sets Monarch's state limit."""
    bound = mesh_stop.proc_stop_bound_s() if proc_stop_bound_s is None else proc_stop_bound_s
    return mesh_stop.RECONCILE_GROUP_S + mesh_stop.ACTOR_STOP_S + bound


def _says_only_wait(text: str) -> None:
    assert RUNNING in text and "try again when it ends" in text, text
    assert f"within about {_full_stop_s():.0f} s" in text, text
    assert "Reset" not in text and "restart ComfyUI" not in text and "lost Worker" not in text, text


def test_the_sentences_figure_is_the_whole_cleanups_and_never_less_than_its_phases():
    """A stall eviction's Worker can be alive and make its group teardown wait, so the group phase counts.

    The figure is the reconcile's three shutdown phases (group teardown, actor
    stop, proc stop) as MeshHandle.shutdown splits them, the envelope less its
    margin; the render's wait and the words' own limit (reconcile_join_s) sit
    above it, and the lost-Worker WARNING's shorter figure below it.
    """
    figure = reconcile_running.reconcile_stop_limit_s()
    assert figure == _full_stop_s()
    envelope = mesh_stop.shutdown_envelope_s(mesh_stop.RECONCILE_GROUP_S, mesh_stop.proc_stop_bound_s())
    assert figure == envelope - mesh_stop.SHUTDOWN_MARGIN_S
    assert reconcile_running.lost_fleet_stop_s() < figure < mesh_stop.reconcile_join_s()
    assert f"within about {figure:.0f} s;" in mesh_teardown.cleanup_running_sentence()


def test_a_stall_evictions_cleanup_waits_on_the_gpu_lock_and_ends_inside_the_figure(tmp_path):
    """The case the group phase counts for, on a real one-rank fleet (tests/stall_cleanup_probe.py).

    The render's collect stalls on a step that holds the Worker's GPU lock, so
    the eviction's reconcile finds the Worker alive and its group teardown
    waits its whole phase on that lock before the actor and proc stops. A
    render queued meanwhile waits for the cleanup, which ends inside its
    figure, and then attaches a fresh fleet: it was refused with the sentence
    until the stop ended. Neither the stall's text nor the one the stop leaves on the held
    call reads as a lost Worker, so the WARNING with its shorter figure is not
    logged.
    """
    pytest.importorskip("monarch.actor")
    proc, records, _exited = _run(tmp_path, "stall", probe=STALL_PROBE)
    detail = f"stdout: {proc.stdout[-3000:]}\nstderr: {proc.stderr[-3000:]}"
    assert proc.returncode == 0 and records, detail
    result = records[-1]
    assert result["stall"].startswith("SampleStallError: render stalled:"), detail
    assert result["stall_words"] is None and result["stall_loss"] is False, detail
    assert result["reconcile_started"], detail
    assert [(entry["words"], entry["during_cleanup"]) for entry in result["queued"]] == [
        ("fresh", False)], detail
    assert result["group_wait_s"] >= mesh_stop.RECONCILE_GROUP_S - 1.0, detail  # it waited on the lock
    # The probe's driver runs at its own 15 s state limit (monarch_policy._DRIVER_STATE).
    assert result["proc_stop_bound_s"] == 15.0 + 30.0 + mesh_stop.PROC_STOP_MARGIN_S, detail
    assert result["figure_s"] == _full_stop_s(result["proc_stop_bound_s"]), detail
    assert result["cleanup_s"] <= result["figure_s"], detail
    assert result["teardown_complete"] is True and result["replacement_blocked"] is None, detail
    # The stop's own words on the call it ended: its reason, or the proc stop's when the actor stop did not land.
    held = result["held_call"]
    assert "stopped: dgx-monarch client detach" in held or "stopped: parent draining" in held, detail
    assert result["held_call_loss"] is False and result["warned"] is False, detail
    assert not [line for line in result["warnings"] if WARNING_TAIL in line], detail
    assert WARNING_TAIL not in proc.stderr and _error_lines(proc.stderr) == [], detail


def _recycled(handle, lock_timeout_s: float = 10.0):
    logger, capture = get_logger("dgx_monarch.mesh_recycle"), _Records()
    logger.addHandler(capture)
    try:
        outcome = mesh_recycle.recycle_detailed_impl(handle, lambda: None, lambda: None,
                                                     lock_timeout_s=lock_timeout_s)
    finally:
        logger.removeHandler(capture)
    return outcome, capture.records


def _ends_after(seconds: float) -> threading.Thread:
    """A reconcile thread that ends on its own, as one whose stop ends does."""
    thread = threading.Thread(target=time.sleep, args=(seconds,), name="dgxm-reconcile-stop", daemon=True)
    thread.start()
    return thread


def test_a_caller_that_does_not_wait_is_told_to_try_again(reconcile):
    """A status poll or the panel reads the sentence; it never waits for the stop."""
    handle = _defunct_handle(reconcile)
    with reconcile_running.caller_does_not_wait(), pytest.raises(mesh.MeshAttachError) as caught:
        mesh.ensure_live(handle)
    _says_only_wait(str(caught.value))


def test_a_render_queued_while_the_cleanup_runs_waits_for_it_then_reads_its_outcome():
    """It was refused with the sentence until the stop ended (decision reversed in 1.5.0:
    a render waits for the cleanup, cleanup_wait). Here the stop ends with no outcome,
    so after the wait the render reads that outcome's words, not the sentence."""
    handle = _defunct_handle(_ends_after(0.5))
    started = time.monotonic()
    with pytest.raises(mesh.MeshAttachError) as caught:
        mesh.ensure_live(handle)
    assert time.monotonic() - started >= 0.4
    assert RUNNING not in str(caught.value)


def test_get_mesh_on_an_unresolved_predecessor_waits_while_its_cleanup_runs(isolated_mesh_runtime,  # noqa: F811
                                                                          monkeypatch):
    monkeypatch.setattr(mesh, "spawn_worker_fleet", _spawn_returning(_ProcMesh()))
    monkeypatch.setattr(mesh.mesh_helpers, "start_client_lease", lambda: True)
    first = mesh.get_mesh(mode="local", gpus_per_host=1)
    first.defunct = True
    _running(first, _ends_after(0.5))
    started = time.monotonic()
    with pytest.raises(mesh.MeshAttachError) as caught:
        mesh.get_mesh(mode="local", gpus_per_host=1)
    assert time.monotonic() - started >= 0.4
    assert RUNNING not in str(caught.value)


def test_a_reset_while_the_cleanup_holds_the_lock_waits_and_logs_no_error(reconcile):
    handle = _defunct_handle(reconcile)
    held, release = threading.Event(), threading.Event()

    def hold_the_lock():  # the reconcile holds the handle's lock across its proc stop
        with handle.lock:
            held.set()
            release.wait(10)

    holder = threading.Thread(target=hold_the_lock, daemon=True)
    holder.start()
    assert held.wait(5)
    try:
        outcome, records = _recycled(handle, lock_timeout_s=0.2)
    finally:
        release.set()
        holder.join(5)
    assert outcome.status is mesh_recycle.RecycleStatus.LIFECYCLE_BUSY and outcome.retryable
    _says_only_wait(outcome.detail)
    assert [r for r in records if r.levelno >= logging.ERROR] == []
    assert any(r.levelno == logging.WARNING for r in records)


def test_a_reset_refused_by_a_prior_stop_while_the_cleanup_runs_says_wait(reconcile):
    """The Reset's other refusal: the lock is free, but a stop with no known outcome stands."""
    handle = _defunct_handle(reconcile)
    handle.replacement_blocked = "worker ProcMesh stop timed out; its outcome is unknown"
    outcome, records = _recycled(handle)
    assert outcome.status is mesh_recycle.RecycleStatus.PRIOR_TEARDOWN_UNKNOWN
    _says_only_wait(outcome.detail)
    assert [r for r in records if r.levelno >= logging.ERROR] == []
    assert any(r.levelno == logging.WARNING for r in records)


def test_a_reconcile_stuck_past_its_own_wait_gets_the_old_words(reconcile):
    """Past reconcile_join_s of its start the stop is stuck: "ends within about N s" would be untrue."""
    inside = _defunct_handle(reconcile, started_ago_s=mesh_stop.reconcile_join_s() - 5.0)
    stuck = _defunct_handle(reconcile, started_ago_s=mesh_stop.reconcile_join_s() + 5.0)
    assert mesh_teardown.cleanup_running(inside) and not mesh_teardown.cleanup_running(stuck)
    with pytest.raises(mesh.MeshAttachError) as caught:
        mesh.ensure_live(stuck)
    assert RUNNING not in str(caught.value)
    assert str(caught.value).startswith("the cached mesh cannot be used or replaced")


def test_with_no_cleanup_running_the_refusals_keep_their_words():
    handle = _defunct_handle()
    assert not mesh_teardown.cleanup_running(handle)
    with pytest.raises(mesh.MeshAttachError) as caught:
        mesh.ensure_live(handle)
    assert RUNNING not in str(caught.value)
    assert str(caught.value).startswith("the cached mesh cannot be used or replaced")
    assert mesh_teardown.unresolved_refusal(handle).startswith(
        "the previous fleet's group or process teardown is unconfirmed")


def test_the_reconcile_stamps_its_start_as_its_first_act():
    """The real reconcile thread body records when it began, which bounds the words above."""
    handle = _defunct_handle()

    def shutdown(**_kwargs):
        raise RuntimeError("stop failed")

    handle.shutdown = shutdown
    before = time.monotonic()
    mesh_teardown.reconcile_thread_main(handle, RuntimeError("lost"), object())
    started = getattr(handle, reconcile_running.RECONCILE_STARTED, None)
    assert isinstance(started, float) and before <= started <= time.monotonic()
