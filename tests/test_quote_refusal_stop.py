"""A refused capacity quote reaches the user within its deadline, not after the lost fleet's stop.

docs/DESIGN.md and the 1.5.0 changelog say a capacity quote never waits for
the stop its failure sets off. On the pair the quote decided 12.6 s into a
render with the sibling's Worker frozen, and the refusal reached ComfyUI at
58.7 s: the quote names each silent rank's error type, a SupervisionError
among them, so the render's failure hook read the refusal as a lost fleet
and joined that fleet's whole stop. The hook now decides by the error's type:
for a quote refusal the stop runs detached, as it does for a caller that
holds the lifecycle lock, and the next render meets it at its door. On the
pair the quote's own wait had evicted the fleet first, so that stop already
ran, holding the fleet's lock, when the refusal reached the hook; the hook
then leaves the failure to that stop and never takes the lock.

CPU only: the driver fixture of test_restart_reattach (no Monarch, no ssh).
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_agreement, mesh_safety, mesh_stop, mesh_teardown, reconcile_running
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


class _LostRankFuture:
    """A rank's quote reply whose Worker is lost."""

    def get(self, timeout=None):
        raise _supervision_error()


def _publications(monkeypatch) -> list[str]:
    """The type of each error the fleet's failure is published with, in order."""
    from dgx_monarch import mesh_helpers

    published: list[str] = []
    real = mesh_helpers.publish_supervision_failure_state

    def counted(handle, exc, text, **kwargs):
        published.append(type(exc).__name__)
        return real(handle, exc, text, **kwargs)

    monkeypatch.setattr(mesh_helpers, "publish_supervision_failure_state", counted)
    return published


class _EvictingQuote:
    """What the quote's own wait does first on the pair (capacity_agreement.collect).

    A silent rank's price wait falls through to handle._await_or_evict under
    caller_does_not_wait: that evicts the fleet and starts its stop, unjoined,
    with the Worker's SupervisionError, and the refusal follows within a
    second. The stop is held where the pair's render met it: holding the
    fleet's lock, before it begins its teardown token, so a hook that
    publishes the failure waits on that lock (46 s on the pair). ``go`` lets
    the stop go on.
    """

    def __init__(self, monkeypatch) -> None:
        self.holding, self.go = threading.Event(), threading.Event()
        begin = mesh_safety.begin_deliberate_teardown

        def held(key):
            self.holding.set()
            self.go.wait(10.0)
            return begin(key)

        monkeypatch.setattr(mesh_safety, "begin_deliberate_teardown", held)

    def __call__(self, handle) -> None:
        with reconcile_running.caller_does_not_wait(), pytest.raises(Exception, match="stopped before report"):
            handle._await_or_evict(_LostRankFuture(), 0.0)
        assert self.holding.wait(5.0)  # the stop holds the fleet's lock, with no token yet


def _render(monkeypatch, handle, error, before=None) -> SimpleNamespace:
    """The real submit_render on its own thread: its dispatch binds ``handle``, then fails.

    ``before`` runs in the render's own call first, as the quote's wait does.
    """
    from dgx_monarch import mesh_helpers
    from dgx_monarch.nodes import recycle_drain, render_submit

    def guarded(model, request, latent, cfg, steps, seq, depth, progress, handoff, guard,
                *, adoption_context=None):
        guard.handle = handle
        guard.dispatch_started = True
        if before is not None:
            before(handle)
        raise error

    if before is not None:
        real = mesh_helpers.get_off_loop
        monkeypatch.setattr(mesh_helpers, "get_off_loop", lambda future, timeout: (
            future.get(timeout) if isinstance(future, _LostRankFuture) else real(future, timeout)))

    monkeypatch.setattr(render_submit, "_submit_render_guarded", guarded)
    monkeypatch.setattr(recycle_drain, "drop_residency_memos", lambda *_fleet: None)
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


def test_a_quote_whose_own_wait_evicted_the_fleet_reaches_the_user_while_that_stop_runs(
        driver, monkeypatch):  # noqa: F811
    """The pair's sequence: the stop runs, holding the fleet's lock, before the refusal reaches the hook.

    The hook then never takes that lock: the running stop published the failure
    once, with the Worker's own error, and owns it to the end.
    """
    release = threading.Event()
    handle = _held_fleet(release)
    published = _publications(monkeypatch)
    quote, refused = _EvictingQuote(monkeypatch), _quote_refusal()
    render = _render(monkeypatch, handle, refused, before=quote)
    try:
        assert quote.holding.wait(5.0)  # the quote's wait started the stop
        render.thread.join(2.0)
        assert not render.thread.is_alive(), "the render waited on the fleet's lock for the stop"
        assert render.error is refused
        assert not quote.go.is_set() and reconcile_running.cleanup_running(handle)
    finally:
        quote.go.set()
        release.set()
        render.thread.join(5.0)
    _stop_ended(handle)
    assert handle.teardown_complete and len(handle.procs.stops) == 1
    assert published == ["SupervisionError"]  # once, by the eviction that started the stop
    assert "stopped before report" in handle._supervision_death_report


def test_a_refused_quote_after_that_stop_ended_is_published_as_before(driver, monkeypatch):  # noqa: F811
    """Only a running stop owns the failure: once it ended, latched, the hook publishes as it did."""
    monkeypatch.setattr(mesh_teardown, "proc_stop_bound_s", lambda: 0.3)
    monkeypatch.setattr(mesh_stop, "ACTOR_STOP_S", 0.05)
    handle = _held_fleet(threading.Event())  # never released: the stop times out
    published = _publications(monkeypatch)

    def evicts_and_its_stop_ends(lost) -> None:
        with reconcile_running.caller_does_not_wait(), pytest.raises(Exception, match="stopped before report"):
            lost._await_or_evict(_LostRankFuture(), 0.0)
        _stop_ended(lost)

    refused = _quote_refusal()
    render = _render(monkeypatch, handle, refused, before=evicts_and_its_stop_ends)
    render.thread.join(10.0)
    assert not render.thread.is_alive() and render.error is refused
    assert published == ["SupervisionError", "FleetQuoteUnavailableError"]
    assert "FleetQuoteUnavailableError" in handle._supervision_death_report
    assert handle.replacement_blocked and not handle.teardown_complete
    assert mesh_teardown.block_cause(handle) == mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH
    assert len(handle.procs.stops) == 1


def test_only_a_refused_quote_in_its_hook_leaves_a_running_stop_the_fleet():
    """Decided by the error's type, inside the hook's scope only, and only while the stop runs."""
    held = threading.Event()
    stop = threading.Thread(target=held.wait, daemon=True)
    stop.start()
    handle = SimpleNamespace(_supervision_reconcile_thread=stop)
    try:
        assert not reconcile_running.stop_owns_quote_refusal(handle)
        with reconcile_running.unless_quote_refused(_supervision_error()):
            assert not reconcile_running.stop_owns_quote_refusal(handle)
        with reconcile_running.unless_quote_refused(_quote_refusal()):
            assert reconcile_running.stop_owns_quote_refusal(handle)
            assert not reconcile_running.stop_owns_quote_refusal(SimpleNamespace())  # no stop of its own
        assert not reconcile_running.stop_owns_quote_refusal(handle)  # the scope ends with the hook
        with pytest.raises(RuntimeError), reconcile_running.unless_quote_refused(_quote_refusal()):
            raise RuntimeError("the hook raised")
        assert not reconcile_running.stop_owns_quote_refusal(handle)
    finally:
        held.set()
        stop.join(5.0)
    with reconcile_running.unless_quote_refused(_quote_refusal()):
        assert not reconcile_running.stop_owns_quote_refusal(handle)  # that stop ended


def test_any_other_failure_after_the_quotes_eviction_still_waits_for_that_stop(driver, monkeypatch):  # noqa: F811
    """Only a refused quote leaves the publication to the running stop; any other error waits on it."""
    release = threading.Event()
    handle = _held_fleet(release)
    quote = _EvictingQuote(monkeypatch)
    render = _render(monkeypatch, handle, _supervision_error(), before=quote)
    try:
        assert quote.holding.wait(5.0)
        render.thread.join(0.5)
        assert render.thread.is_alive()  # on the fleet's lock, behind that stop
    finally:
        quote.go.set()
        release.set()
        render.thread.join(5.0)
    assert not render.thread.is_alive() and handle.teardown_complete
    assert len(handle.procs.stops) == 1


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


@pytest.mark.parametrize("evicted", ["by_the_hook", "by_the_quotes_wait"])
@pytest.mark.parametrize("door", ["ensure_live", "get_mesh"])
def test_a_render_queued_during_the_detached_stop_waits_for_it_and_never_attaches_beside_it(
        driver, monkeypatch, door, evicted):  # noqa: F811
    release = threading.Event()
    handle = _held_fleet(release)
    quote = _EvictingQuote(monkeypatch) if evicted == "by_the_quotes_wait" else None
    render = _render(monkeypatch, handle, _quote_refusal(), before=quote)
    timer = threading.Timer(0.5, release.set)
    try:  # a failed check still lets the stop end, so no stop outlives this test
        assert (quote.holding if quote else handle.procs.entered).wait(5.0)
        render.thread.join(5.0)
        assert not render.thread.is_alive() and len(driver.dials) == 1
        if quote:
            quote.go.set()
            assert handle.procs.entered.wait(5.0)
        with reconcile_running.caller_does_not_wait(), pytest.raises(
                mesh_mod.MeshAttachError, match="still stopping"):
            mesh_mod.ensure_live(handle)  # a caller that does not wait is refused, as before
        assert len(driver.dials) == 1
        timer.start()
        fresh = (mesh_mod.ensure_live(handle) if door == "ensure_live"
                 else mesh_mod.get_mesh(mode="cluster", config_path=SOURCE))
    finally:
        timer.cancel()
        if quote:
            quote.go.set()
        release.set()
        render.thread.join(5.0)
    _stop_ended(handle)
    assert handle.teardown_complete
    assert fresh is not handle and len(driver.dials) == 2  # one attach, after the stop
    assert len(handle.procs.stops) == 1  # no stop of its own


@pytest.mark.parametrize("error", ["quote_refusal", "supervision_error", "quote_after_its_wait_evicted"])
def test_a_detached_stop_that_fails_sets_the_same_latch_with_the_same_cause(
        driver, monkeypatch, error):  # noqa: F811
    monkeypatch.setattr(mesh_teardown, "proc_stop_bound_s", lambda: 0.3)
    monkeypatch.setattr(mesh_stop, "ACTOR_STOP_S", 0.05)
    handle = _held_fleet(threading.Event())  # never released: the stop times out
    exc = _supervision_error() if error == "supervision_error" else _quote_refusal()
    quote = _EvictingQuote(monkeypatch) if error == "quote_after_its_wait_evicted" else None
    render = _render(monkeypatch, handle, exc, before=quote)
    if quote:
        try:
            assert quote.holding.wait(5.0)
            render.thread.join(5.0)  # the refusal is back before the stop goes on
        finally:
            quote.go.set()
    render.thread.join(10.0)
    _stop_ended(handle)
    assert not render.thread.is_alive() and render.error is exc
    assert handle.replacement_blocked and not handle.teardown_complete
    assert mesh_teardown.block_cause(handle) == mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH
