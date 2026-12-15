"""A refused capacity quote reaches the user within its deadline, not after the lost fleet's stop.

docs/DESIGN.md and the 1.5.0 changelog say a capacity quote never waits for
the stop its failure sets off. On the pair the quote decided 12.6 s into a
render with the sibling's Worker frozen, and the refusal reached ComfyUI at
58.7 s: the quote names each silent rank's error type, a SupervisionError
among them, so the render's failure hook read the refusal as a lost fleet
and joined that fleet's whole stop. The hook now decides by the error's type:
for a quote refusal the stop runs detached, as it does for a caller that
holds the lifecycle lock, and the next render meets it at its door.

CPU only: the driver fixture of test_restart_reattach (no Monarch, no ssh).
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_agreement, mesh_stop, mesh_teardown, reconcile_running
from dgx_monarch import mesh as mesh_mod
from test_restart_reattach import (
    SOURCE,
    _HeldProcs,
    _supervision_error,
    driver,  # noqa: F401  # a fixture, used by name
)

# The silent rank's words as the quote writes them (capacity_agreement.collect).
SILENT = ("cross-rank capacity unavailable: rank 1 (the sibling) failed to answer "
          "(SupervisionError) within the 30 s deadline")


def _quote_refusal() -> capacity_agreement.FleetQuoteUnavailableError:
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError) as raised:
        capacity_agreement._refuse_unavailable(SILENT)
    return raised.value


def _held_fleet(release: threading.Event):
    handle = mesh_mod.get_mesh(mode="cluster", config_path=SOURCE)
    handle.procs = _HeldProcs(release)
    return handle


def _stop_ended(handle) -> None:
    """Wait for the reconcile thread of ``handle``, if one was published, to end."""
    thread = getattr(handle, "_supervision_reconcile_thread", None)
    if thread is not None:
        thread.join(10.0)
        assert not thread.is_alive()


def _render(monkeypatch, handle, error) -> SimpleNamespace:
    """The real submit_render on its own thread: its dispatch binds ``handle``, then fails."""
    from dgx_monarch.nodes import recycle_drain, render_submit

    def guarded(model, request, latent, cfg, steps, seq, depth, progress, handoff, guard,
                *, adoption_context=None):
        guard.handle = handle
        guard.dispatch_started = True
        raise error

    monkeypatch.setattr(render_submit, "_submit_render_guarded", guarded)
    monkeypatch.setattr(recycle_drain, "drop_residency_memos", lambda: None)
    result = SimpleNamespace(error=None, thread=None)

    def run() -> None:
        try:
            render_submit.submit_render(None, {}, {}, None, 1)
        except BaseException as exc:  # the render's error, read below
            result.error = exc

    result.thread = threading.Thread(target=run, daemon=True)
    result.thread.start()
    return result


def test_a_refused_quote_reaches_the_user_while_the_lost_fleets_stop_still_runs(
        driver, monkeypatch):  # noqa: F811
    release = threading.Event()
    handle = _held_fleet(release)
    refused = _quote_refusal()
    render = _render(monkeypatch, handle, refused)
    try:
        assert handle.procs.entered.wait(5.0)  # the hook started the lost fleet's stop
        render.thread.join(5.0)
        assert not render.thread.is_alive(), "the render waited for the stop its refusal set off"
        assert render.error is refused
        assert not release.is_set() and reconcile_running.cleanup_running(handle)
    finally:
        release.set()
        render.thread.join(5.0)
    _stop_ended(handle)
    assert handle.teardown_complete and len(handle.procs.stops) == 1


def test_any_other_failure_still_waits_for_the_stop_it_set_off(driver, monkeypatch):  # noqa: F811
    """The documented rule for every other render: its error comes once the fleet is stopped."""
    release = threading.Event()
    handle = _held_fleet(release)
    render = _render(monkeypatch, handle, _supervision_error())
    try:
        assert handle.procs.entered.wait(5.0)
        render.thread.join(0.5)
        assert render.thread.is_alive()  # inside the join of that stop
    finally:
        release.set()
        render.thread.join(5.0)
    assert not render.thread.is_alive() and handle.teardown_complete


@pytest.mark.parametrize("door", ["ensure_live", "get_mesh"])
def test_a_render_queued_during_the_detached_stop_waits_for_it_and_never_attaches_beside_it(
        driver, monkeypatch, door):  # noqa: F811
    release = threading.Event()
    handle = _held_fleet(release)
    render = _render(monkeypatch, handle, _quote_refusal())
    assert handle.procs.entered.wait(5.0)
    render.thread.join(5.0)
    assert not render.thread.is_alive() and len(driver.dials) == 1
    with reconcile_running.caller_does_not_wait(), pytest.raises(
            mesh_mod.MeshAttachError, match="still stopping"):
        mesh_mod.ensure_live(handle)  # a caller that does not wait is refused, as before
    assert len(driver.dials) == 1
    timer = threading.Timer(0.5, release.set)
    timer.start()
    try:
        fresh = (mesh_mod.ensure_live(handle) if door == "ensure_live"
                 else mesh_mod.get_mesh(mode="cluster", config_path=SOURCE))
    finally:
        timer.cancel()
        release.set()
    assert release.is_set() and handle.teardown_complete
    assert fresh is not handle and len(driver.dials) == 2  # one attach, after the stop
    assert len(handle.procs.stops) == 1  # no stop of its own


@pytest.mark.parametrize("error", ["quote_refusal", "supervision_error"])
def test_a_detached_stop_that_fails_sets_the_same_latch_with_the_same_cause(
        driver, monkeypatch, error):  # noqa: F811
    monkeypatch.setattr(mesh_teardown, "proc_stop_bound_s", lambda: 0.3)
    monkeypatch.setattr(mesh_stop, "ACTOR_STOP_S", 0.05)
    handle = _held_fleet(threading.Event())  # never released: the stop times out
    exc = _quote_refusal() if error == "quote_refusal" else _supervision_error()
    render = _render(monkeypatch, handle, exc)
    render.thread.join(10.0)
    _stop_ended(handle)
    assert not render.thread.is_alive() and render.error is exc
    assert handle.replacement_blocked and not handle.teardown_complete
    assert mesh_teardown.block_cause(handle) == mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH
