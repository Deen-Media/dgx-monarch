"""What status, the doctor and Studio say while an unfinished pipeline cleanup holds a fleet.

A KSampler Pipeline's cleanup after a refused quote that failed, or outlived
its bound, holds its fleet: every door and the Reset refuse it with the words
``reconcile_running.unfinished_abort`` gives. The mesh health block reads the
same function, so every surface that reads the block says what the doors say:
the snapshot, Studio's and the panel's readiness (through the telemetry
route), ``dgxm status`` and its JSON readiness, and the doctor's row. A
cleanup that finished clean reads idle again, and only then.
"""
from __future__ import annotations

import contextlib
import threading

import pytest

from dgx_monarch import capacity_agreement, mesh_health, mesh_recycle, mesh_teardown, reconcile_running
from dgx_monarch import mesh as mesh_mod
from dgx_monarch.cli import json_report, mesh_health_row
from dgx_monarch.nodes import pipeline as pipeline_mod
from dgx_monarch.nodes import routes
from dgx_monarch.nodes.pending import PendingRender
from test_quote_refusal_pipeline import (
    _abort_record,
    _owner_cleared,
    _Pause,
    _refused_for_a_lost_worker,
    _Run,
    _told,
)
from test_restart_reattach import SOURCE, driver  # noqa: F401

REMEDY = "restart ComfyUI only after confirming the old Workers are gone"


def _past_its_bound(run) -> None:
    """Move the cleanup's start back past its bound: no sleep stands in for the time."""
    record = _abort_record(run.handle)
    record.started -= reconcile_running._abort_bound_s(record) + 60.0
    assert not reconcile_running.abort_running(run.handle)


@contextlib.contextmanager
def _held(monkeypatch, case: str, refusal=None):
    """Leave the fleet held by an unfinished cleanup; on exit let it run to its end."""
    if case == "b1":  # its session close failed after the stop proved the Workers gone
        run = _Run(monkeypatch, depth=2, order="hook_starts", fate="stuck", refuse_at=2, refusal=refusal)

        def broken(_session, _primary):
            raise RuntimeError("close broke")

        monkeypatch.setattr(pipeline_mod, "_close_pipeline_session", broken)
        run.release.set()
        run.start()
        run.finish()
        assert run.handle.teardown_complete is True and not _owner_cleared(run.handle)
        yield run
        return
    if case == "b2":  # past its bound in its session close, after the stop
        run = _Run(monkeypatch, depth=2, order="hook_starts", fate="stuck", refuse_at=2, refusal=refusal)
        pause = _Pause(monkeypatch, pipeline_mod, "_close_pipeline_session")
    else:  # b3: past its bound while a lease still lives, before the stop
        run = _Run(monkeypatch, depth=2, order="quote_evicts", fate="stuck", refuse_at=2, refusal=refusal)
        pause = _Pause(monkeypatch, PendingRender, "abandon")
    run.release.set()
    run.start()
    try:
        assert pause.reached.wait(10.0)
        _past_its_bound(run)
        assert _abort_record(run.handle).thread.is_alive()
        yield run
    finally:
        pause.go.set()
        run.finish()


def _surfaces(run, monkeypatch) -> dict:
    """Every surface that reads the mesh block, beside what the doors and the Reset say."""
    snap = mesh_health.mesh_health_snapshot()
    monkeypatch.setattr(routes, "_workers", lambda: [])
    monkeypatch.setattr(routes, "_ledger_summary", lambda: {})
    route = routes._telemetry_uncached()
    status_json = json_report.status_payload(
        [], mesh_health_row.state_name(snap), mesh_health_row.status_line(snap), mesh_block=snap)
    reset = mesh_recycle.recycle_detailed_impl(run.handle, lambda: None, lambda: None)
    return {
        "snap": snap,
        "route_mesh": route["mesh"],
        "studio": route["readiness"],
        "status": mesh_health_row.status_line(snap),
        "status_json": status_json["readiness"],
        "doctor": mesh_health_row.doctor_verdict(snap),
        "render": _told(lambda: mesh_mod.ensure_live(run.handle)),
        "init": _told(lambda: mesh_mod.get_mesh(mode="cluster", config_path=SOURCE)),
        "reset": (reset.status.name, reset.retryable, reset.detail),
    }


def _says_what_the_doors_say(seen: dict, how: str, render_door: str) -> None:
    snap = seen["snap"]
    why, remedy = snap["reason"], snap["remedy"]
    held = f"{why}; {remedy}"
    # The doors and the Reset: their words, the ones the block now carries. Before the stop
    # the render door refuses on the fleet's own verdict; after it, through get_mesh's admission.
    assert seen["render"] == f"{render_door}: {held}"
    assert seen["init"] == f"the previous fleet cannot be replaced: {held}"
    assert seen["reset"] == ("ACTIVE_WORK", False, f"recycle is blocked: {held}")
    assert how in why and why.startswith("a KSampler Pipeline's cleanup after a refused quote ")
    # The snapshot: not idle, not healing by itself, the doors' reason and remedy, no Reset to send to.
    assert snap["state"] == "dirty" and snap["heals_on_next_render"] is False
    assert remedy == REMEDY and "reset" not in remedy.lower()
    assert snap["cleanup_hold"] == held and seen["route_mesh"]["cleanup_hold"] == held
    # Studio and the panel (the telemetry route's readiness), and dgxm status --json.
    for readiness in (seen["studio"], seen["status_json"]):
        layer = readiness["lifecycle"]["attached_mesh"]
        assert layer == {"state": "blocked", "detail": f"The attached mesh cannot be used or replaced: {held}"}
        assert readiness["overall"] == "blocked"
    # dgxm status and the doctor's row.
    assert seen["status"] == f"DIRTY ({why}); {remedy}. See docs/TROUBLESHOOTING.md #65"
    kind, detail = seen["doctor"]
    assert kind == "fail"
    assert detail == (f"{why}. Every attach fails until this clears, whatever the Worker service rows say. "
                      f"{remedy}. See docs/TROUBLESHOOTING.md #65")


def _reads_idle(seen: dict) -> None:
    snap = seen["snap"]
    assert (snap["state"], snap["reason"], snap["remedy"], snap["cleanup_hold"]) == ("idle", "", "", "")
    layer = seen["studio"]["lifecycle"]["attached_mesh"]
    assert layer == {"state": "idle", "detail": "No mesh is attached; the next render can attach one."}
    assert seen["status"] == "idle (no attached mesh; the next render session creates one)"
    assert seen["doctor"] == ("ok", "no attached mesh; the next render session creates one")


@pytest.mark.parametrize(("case", "how"), [
    ("b1", "failed (RuntimeError("),
    ("b2", "has not ended within about"),
    ("b3", "has not ended within about"),
])
def test_a_fleet_an_unfinished_cleanup_holds_reads_as_the_doors_refuse_it(
        driver, monkeypatch, case, how):  # noqa: F811
    with _held(monkeypatch, case) as run:
        seen = _surfaces(run, monkeypatch)
        _says_what_the_doors_say(seen, how, "the cached mesh cannot be used or replaced" if case == "b3"
                                 else "the previous fleet cannot be replaced")
        if case == "b3":
            assert "1 sample lease(s) still hold this fleet" in seen["snap"]["reason"]
        else:
            assert "cannot confirm that the cleanup let go of this fleet" in seen["snap"]["reason"]


@pytest.mark.parametrize(("case", "how"), [
    ("b1", "failed (RuntimeError("),
    ("b2", "has not ended within about"),
    ("b3", "has not ended within about"),
])
def test_a_price_refused_as_a_fault_of_the_fleet_holds_the_fleet_as_any_refused_quote(
        driver, monkeypatch, case, how):  # noqa: F811
    """The typed stall refusal leaves the same hold, read the same on every surface, as the plain one."""
    with _held(monkeypatch, case, refusal=_refused_for_a_lost_worker) as run:
        assert run.ended.wait(5.0) and type(run.error) is capacity_agreement.FleetQuoteStalledError
        _says_what_the_doors_say(_surfaces(run, monkeypatch), how, "the cached mesh cannot be used or replaced"
                                 if case == "b3" else "the previous fleet cannot be replaced")


@pytest.mark.parametrize("case", ["b2", "b3"])
def test_a_cleanup_that_finishes_clean_reads_idle_again_and_only_then(driver, monkeypatch, case):  # noqa: F811
    with _held(monkeypatch, case) as run:
        assert _surfaces(run, monkeypatch)["snap"]["state"] == "dirty"
    assert _abort_record(run.handle).outcome == "done" and _owner_cleared(run.handle)
    _reads_idle(_surfaces_without_doors(monkeypatch))
    replacement = mesh_mod.ensure_live(run.handle)
    assert replacement is not run.handle


def test_a_cleanup_that_failed_keeps_the_fleet_held(driver, monkeypatch):  # noqa: F811
    """Nothing lifts a failed cleanup's hold but a restart: every later reading is the same."""
    with _held(monkeypatch, "b1") as run:
        first = _surfaces(run, monkeypatch)
        again = _surfaces(run, monkeypatch)
    assert first["snap"] == again["snap"] and again["snap"]["state"] == "dirty"


def _surfaces_without_doors(monkeypatch) -> dict:
    snap = mesh_health.mesh_health_snapshot()
    monkeypatch.setattr(routes, "_workers", lambda: [])
    monkeypatch.setattr(routes, "_ledger_summary", lambda: {})
    return {"snap": snap, "studio": routes._telemetry_uncached()["readiness"],
            "status": mesh_health_row.status_line(snap), "doctor": mesh_health_row.doctor_verdict(snap)}


def _health(**fields) -> mesh_health.MeshHealth:
    held = "a KSampler Pipeline's cleanup after a refused quote failed (x), and 0 sample lease(s) still hold"
    return mesh_health.MeshHealth(cached=True, held=held, held_remedy=REMEDY, **fields)


def test_a_running_stop_outranks_the_hold_as_it_does_at_the_doors():
    """The doors read a running stop first (mesh_teardown.blocked_refusal), so status does too."""
    busy = _health(verdict="unresolved", busy_phase=mesh_health.CLEANUP_STOP_PHASE)
    assert (busy.state, busy.reason, busy.remedy) == ("busy", "", "")
    assert busy.as_dict()["cleanup_hold"] == ""


def test_a_held_fleet_never_reads_as_healing_on_the_next_render():
    """A stop that timed out after a death heals at the next render's door, unless a cleanup holds it."""
    blocked = {"verdict": "blocked", "block_cause": mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH}
    assert mesh_health.MeshHealth(cached=True, **blocked).heals_on_next_render
    held = _health(**blocked)
    assert not held.heals_on_next_render and held.as_dict()["heals_on_next_render"] is False
    assert (held.state, held.remedy) == ("dirty", REMEDY)
    assert mesh_health_row.doctor_verdict(held.as_dict())[0] == "fail"


def test_a_held_fleet_whose_stop_timed_out_is_not_said_to_end_with_a_restart():
    """The hold outlives new Worker loops, so the row names the hold's own remedy and not the restart."""
    blocked = {"verdict": "blocked", "block_cause": mesh_teardown.TAG_STOP_TIMEOUT_DELIBERATE}
    assert mesh_health.MeshHealth(cached=True, **blocked).attach_fails_until.startswith("every Worker loop has restarted")
    held = _health(**blocked)
    assert held.attach_fails_until == "this clears" and held.remedy == REMEDY
    level, text = mesh_health_row.doctor_verdict(held.as_dict())
    assert level == "fail" and "every Worker loop has restarted" not in text


def test_an_unreadable_verdict_stays_unknown_beside_a_hold():
    """The doors raise the verdict's own error first, so the block says unknown, not the hold."""
    unknown = _health(verdict="unknown")
    assert (unknown.state, unknown.reason, unknown.as_dict()["cleanup_hold"]) == ("unknown", "", "")


def test_a_poisoned_transport_still_outranks_the_hold():
    poisoned = _health(verdict="completed", poison="transport gone")
    assert poisoned.state == "poisoned" and poisoned.remedy.startswith("restart ComfyUI; no attached-mesh reset")


class _ProcsThatCannotStop:
    """The fleet's processes refuse their stop at once, so the fleet's stop ends blocked, not confirmed."""

    def __init__(self) -> None:
        self.asked = threading.Event()

    def stop(self, _reason):
        asked = self.asked

        class _Refused:
            @staticmethod
            def get(timeout):
                asked.set()
                raise RuntimeError("the processes refused their stop")

        return _Refused()


def test_after_a_blocked_stop_the_cleanups_last_step_reads_that_stop_as_ended(driver, monkeypatch):  # noqa: F811
    """The stop ended blocked while the cleanup still closes its session: no reader says a stop
    is still running, and once the cleanup ends done, the blocked stop speaks for itself."""
    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="done", refuse_at=2)
    run.handle.procs = _ProcsThatCannotStop()
    close = _Pause(monkeypatch, pipeline_mod, "_close_pipeline_session")
    run.release.set()
    run.start()
    try:
        assert close.reached.wait(10.0)
        assert run.handle.procs.asked.is_set()
        assert run.handle.replacement_blocked and not run.handle.teardown_complete
        assert reconcile_running.abort_running(run.handle)
        assert not reconcile_running.abort_stopping(run.handle)
        assert not reconcile_running.cleanup_running(run.handle)
        assert mesh_health._busy_phase(run.handle) == ""
        assert not mesh_teardown.blocked_refusal(run.handle, "ensure_live").startswith(
            "the cached mesh cannot be used yet")
        assert mesh_health.mesh_health_snapshot()["busy_phase"] == ""
    finally:
        close.go.set()
        run.finish()
    assert _abort_record(run.handle).outcome == "done" and _owner_cleared(run.handle)
    assert reconcile_running.unfinished_abort(run.handle) == ""
    render = _told(lambda: mesh_mod.ensure_live(run.handle))
    snap = mesh_health.mesh_health_snapshot()
    assert "KSampler Pipeline" not in render and snap["cleanup_hold"] == ""
    assert snap["state"] == "dirty" and snap["verdict"] == "blocked"


def test_a_cleanup_that_failed_after_a_blocked_stop_holds_the_fleet_in_its_own_words(
        driver, monkeypatch):  # noqa: F811
    """A blocked stop is an ended stop: the failed cleanup's words, not the stop's, at every door and in status."""
    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="done", refuse_at=2)
    run.handle.procs = _ProcsThatCannotStop()

    def broken(_session, _primary):
        raise RuntimeError("close broke")

    monkeypatch.setattr(pipeline_mod, "_close_pipeline_session", broken)
    run.release.set()
    run.start()
    run.finish()
    assert run.handle.replacement_blocked and not run.handle.teardown_complete
    assert not _owner_cleared(run.handle)
    seen = _surfaces(run, monkeypatch)
    _says_what_the_doors_say(seen, "failed (RuntimeError(", "the cached mesh cannot be used or replaced")
    assert "the driver cannot confirm that the cleanup let go of this fleet" in seen["snap"]["reason"]
    assert seen["snap"]["verdict"] == "blocked"


class _LeasesThatCannotBeRead(dict):
    """A lease map that says it holds something and cannot be read."""

    def __bool__(self) -> bool:
        return True

    def keys(self):
        raise RuntimeError("the lease map cannot be read")

    def __iter__(self):
        raise RuntimeError("the lease map cannot be read")


def test_a_fleet_whose_leases_cannot_be_read_is_never_read_as_let_go(driver, monkeypatch):  # noqa: F811
    """Unreadable state is never read as no lease and let go: the doors refuse with an unknown count,
    and status reads unknown, never idle."""
    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="stuck", refuse_at=2)

    def broken(_session, _primary):
        raise RuntimeError("close broke")

    monkeypatch.setattr(pipeline_mod, "_close_pipeline_session", broken)
    run.release.set()
    run.start()
    run.finish()
    leases = run.handle.sample_leases
    run.handle.sample_leases = _LeasesThatCannotBeRead()
    try:
        held = reconcile_running.unfinished_abort(run.handle)
        init = _told(lambda: mesh_mod.get_mesh(mode="cluster", config_path=SOURCE))
        snap = mesh_health.mesh_health_snapshot()
    finally:
        run.handle.sample_leases = leases
    assert held.startswith("a KSampler Pipeline's cleanup after a refused quote failed (RuntimeError(")
    assert "an unknown number of sample lease(s) still hold this fleet" in held
    assert init == f"the previous fleet cannot be replaced: {held}"
    # The block cannot be read either: it says so (mesh_health_snapshot's own fallback), never idle.
    assert (snap["state"], snap["verdict"]) == ("unknown", "unknown")
