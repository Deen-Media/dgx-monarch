"""A refused quote's render returns while the lost fleet's stop runs, and that stop releases its owners.

The render's cleanup abandons its prepared sample and closes its render
session, and both take the fleet's lock, which the stop holds for its whole
teardown. With the real guard, its prepared SetupBoundFuture and its bound
session, a refused quote came back only when the stop ended: 32 s after the
refusal with the stop held 32 s, past the quote's 30 s deadline. The cleanup
now leaves both to that stop, which releases them once, on its own thread,
after its shutdown let the lock go. Every other error, and a refused quote
with no stop running, still releases both inline before the error surfaces.

These tests run the real submit_render, the real guard and the real dispatch
up to the quote; the stand-ins are the model checks, the quote and the stop,
which an event holds open.

CPU only: the driver fixture of test_restart_reattach (no Monarch, no ssh).
"""
from __future__ import annotations

import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

import dgx_monarch.nodes.common as common
from dgx_monarch import (
    capacity_agreement,
    driver_exit,
    mesh_helpers,
    mesh_safety,
    mesh_session,
    mesh_setup,
    mesh_stop,
    mesh_teardown,
    reconcile_running,
)
from dgx_monarch.nodes import recycle_drain, render_submit
from dgx_monarch.nodes.pending import PendingRenderHandoff
from dgx_monarch.nodes.submit_guard import SubmitRenderGuard
from render_sessions_helpers import _stub_direct_submit
from test_quote_refusal_stop import _held_fleet, _LostRankFuture, _quote_refusal, _stop_ended
from test_restart_reattach import (
    _supervision_error,
    driver,  # noqa: F401  # a fixture, used by name
)

STOPPER = driver_exit.RECONCILE_THREAD  # the name of the stop's thread
NO_OUTCOME = "supervision reconcile thread ended without a terminal outcome"


class _Stop:
    """The fleet's stop, held with the fleet's lock until ``go``: before its teardown token, or in its proc stop."""

    def __init__(self, monkeypatch, handle, release: threading.Event, hold: str) -> None:
        if hold == "in_the_proc_stop":
            self.holding, self.go = handle.procs.entered, release
            return
        self.holding, self.go = threading.Event(), threading.Event()
        begin = mesh_safety.begin_deliberate_teardown

        def held(key):
            self.holding.set()
            self.go.wait(20.0)
            return begin(key)

        monkeypatch.setattr(mesh_safety, "begin_deliberate_teardown", held)


def _released(monkeypatch) -> list[tuple[str, str, float]]:
    """Each owner release as (what, the thread it ran on, when): the abandonment, the close, the owner's clear."""
    calls: list[tuple[str, str, float]] = []

    def note(what: str) -> None:
        calls.append((what, threading.current_thread().name, time.monotonic()))

    abandon, close, clear = (mesh_setup.abandon_sample, mesh_session.RenderSession.close,
                             mesh_session._clear_owner)

    def abandoned(future):
        note("abandon")
        return abandon(future)

    def closed(session):
        note("close")
        return close(session)

    def cleared(state, owner):
        if state.owner is owner:
            note("owner_cleared")
        return clear(state, owner)

    monkeypatch.setattr(mesh_setup, "abandon_sample", abandoned)
    monkeypatch.setattr(mesh_session.RenderSession, "close", closed)
    monkeypatch.setattr(mesh_session, "_clear_owner", cleared)
    return calls


def _evicts(holding: threading.Event, *, then_ends: bool = False):
    """The quote's own wait, as on the pair: a silent rank's price wait evicts the fleet first."""
    def wait(handle) -> None:
        with reconcile_running.caller_does_not_wait(), pytest.raises(Exception, match="stopped before report"):
            handle._await_or_evict(_LostRankFuture(), 0.0)
        if then_ends:
            _stop_ended(handle)
        else:
            assert holding.wait(5.0)  # its stop holds the fleet's lock

    return wait


def _hook_waits_for_the_stop(monkeypatch, holding: threading.Event) -> SimpleNamespace:
    """The render's failure hook starts the stop; the cleanup runs once that stop holds the lock."""
    real = render_submit.mark_defunct_on_supervision_failure
    seen = SimpleNamespace(held=None)

    def hook(handle, exc, **kwargs):
        real(handle, exc, **kwargs)
        seen.held = holding.wait(5.0)

    monkeypatch.setattr(render_submit, "mark_defunct_on_supervision_failure", hook)
    return seen


def _render(monkeypatch, handle, *, wait=None, error=None) -> SimpleNamespace:
    """The real submit_render on a thread of its own: its session binds, its sample is prepared, the quote refuses."""
    monkeypatch.setattr(recycle_drain, "drop_residency_memos", lambda: None)
    off_loop = mesh_helpers.get_off_loop
    monkeypatch.setattr(mesh_helpers, "get_off_loop", lambda future, timeout: (
        future.get(timeout) if isinstance(future, _LostRankFuture) else off_loop(future, timeout)))
    spec = _stub_direct_submit(monkeypatch, handle, mesh_setup.submit_sample)  # the real dispatch
    token = mesh_setup.SetupToken(1, ("ready",), ("policy",))
    monkeypatch.setattr(mesh_setup, "ensure_request_setup", lambda *_args, **_kwargs: token)
    result = SimpleNamespace(error=None, ended=None, futures=[], refused=threading.Event(),
                             failure=error or _quote_refusal())
    prepare = mesh_setup.prepare_sample

    def prepared(h, t):
        result.futures.append(prepare(h, t))
        return result.futures[-1]

    def quote(h, _request):
        if wait is not None:
            wait(h)
        result.refused.set()
        raise result.failure

    monkeypatch.setattr(mesh_setup, "prepare_sample", prepared)
    monkeypatch.setattr(capacity_agreement, "agree_sample", quote)

    def run() -> None:
        try:
            common.submit_render(spec, {}, {"samples": object()}, cfg_value=1.0, steps_hint=2,
                                 handoff=PendingRenderHandoff())
        except BaseException as exc:  # the render's error, read below
            result.error = exc
        result.ended = time.monotonic()

    result.thread = threading.Thread(target=run, name="render", daemon=True)
    result.thread.start()
    return result


def _where(thread: threading.Thread) -> str:
    """The three innermost source lines a thread stands on, innermost first, as file:line."""
    frame = sys._current_frames().get(thread.ident or -1)
    stack = traceback.extract_stack(frame) if frame is not None else []
    return " < ".join(f"{Path(line.filename).name}:{line.lineno}" for line in reversed(stack[-3:]))


def _let_go(handle, render, *events: threading.Event) -> None:
    """Let the stop go on and wait for the render and the stop, so nothing of a failed test runs on into the next."""
    for event in events:
        event.set()
    render.thread.join(10.0)
    thread = getattr(handle, "_supervision_reconcile_thread", None)
    if thread is not None:
        thread.join(10.0)


def _leases(handle) -> tuple[dict, dict]:
    return dict(handle.sample_leases), dict(handle.abandoned_sample_leases)


def _owner(handle) -> object | None:
    return mesh_session._handle_state(handle).owner


def _released_once_by(calls, thread: str) -> None:
    assert [(what, by) for what, by, _ in calls] == [
        ("abandon", thread), ("close", thread), ("owner_cleared", thread)]


def _both_released(handle, render) -> None:
    (future,) = render.futures
    assert isinstance(future, mesh_setup.SetupBoundFuture)
    assert future.state == "abandoned" and future.finalizers == [] and future._pending_completion is None
    assert _owner(handle) is None


@pytest.mark.parametrize("hold", ["before_its_token", "in_the_proc_stop"])
@pytest.mark.parametrize("started_by", ["the_quotes_own_wait", "the_renders_hook"])
def test_a_refused_quote_returns_while_the_stop_holds_the_lock_and_that_stop_releases_both_owners(
        driver, monkeypatch, started_by, hold):  # noqa: F811
    release = threading.Event()
    if hold == "before_its_token":
        release.set()  # the proc stop itself answers at once
    handle = _held_fleet(release)
    stop = _Stop(monkeypatch, handle, release, hold)
    calls, leases = _released(monkeypatch), _leases(handle)
    hook = _hook_waits_for_the_stop(monkeypatch, stop.holding) if started_by == "the_renders_hook" else None
    render = _render(monkeypatch, handle, wait=_evicts(stop.holding) if hook is None else None)
    try:
        assert render.refused.wait(5.0)
        render.thread.join(2.0)
        assert not render.thread.is_alive(), f"the render waits on the stop at {_where(render.thread)}"
        assert render.error is render.failure
        assert hook is None or hook.held  # that stop held the lock before the cleanup ran
        (future,) = render.futures
        assert future.state == "active" and _owner(handle) is not None  # left to the stop, not dropped
        assert calls == [] and not stop.go.is_set() and reconcile_running.cleanup_running(handle)
    finally:
        _let_go(handle, render, stop.go, release)
    _stop_ended(handle)
    assert handle.teardown_complete and len(handle.procs.stops) == 1
    _both_released(handle, render)
    _released_once_by(calls, STOPPER)
    assert _leases(handle) == leases


@pytest.mark.parametrize(("ending", "error"), [
    ("proc_stop_times_out", "quote_refused"),
    ("proc_stop_times_out", "any_other_error"),
    ("no_terminal_outcome", "quote_refused"),
])
def test_a_stop_that_fails_still_releases_both_owners_and_latches_as_for_any_other_error(
        driver, monkeypatch, ending, error):  # noqa: F811
    """The release never lifts or changes a latch: the fleet stays latched as when the render released inline."""
    monkeypatch.setattr(mesh_teardown, "proc_stop_bound_s", lambda: 0.3)
    monkeypatch.setattr(mesh_stop, "ACTOR_STOP_S", 0.05)
    release = threading.Event()  # never set: a proc stop times out
    handle = _held_fleet(release)
    stop = _Stop(monkeypatch, handle, release, "before_its_token")
    if ending == "no_terminal_outcome":
        def interrupted(lost, _exc, _token):
            with lost.lock:
                stop.holding.set()
                stop.go.wait(20.0)
                raise RuntimeError("the stop was cut off before any outcome")

        monkeypatch.setattr(mesh_teardown, "reconcile_stop", interrupted)
    calls, leases = _released(monkeypatch), _leases(handle)
    failure = _supervision_error() if error == "any_other_error" else None
    render = _render(monkeypatch, handle, wait=_evicts(stop.holding), error=failure)
    try:
        assert render.refused.wait(5.0)
        render.thread.join(2.0 if error == "quote_refused" else 0.5)
        assert render.thread.is_alive() is (error == "any_other_error")  # only that one waits for the stop
    finally:
        _let_go(handle, render, stop.go)
    _stop_ended(handle)
    assert not render.thread.is_alive() and render.error is render.failure
    assert handle.replacement_blocked and not handle.teardown_complete
    if ending == "proc_stop_times_out":
        assert mesh_teardown.block_cause(handle) == mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH
        assert len(handle.procs.stops) == 1
    else:
        assert mesh_teardown.block_cause(handle) == mesh_teardown.TAG_NO_STOP_ISSUED
        assert handle.replacement_blocked == NO_OUTCOME and handle.procs.stops == []
    _both_released(handle, render)
    _released_once_by(calls, STOPPER if error == "quote_refused" else "render")
    assert _leases(handle) == leases


def test_any_other_error_still_waits_for_the_stop_and_releases_both_owners_before_it_surfaces(
        driver, monkeypatch):  # noqa: F811
    release = threading.Event()
    release.set()
    handle = _held_fleet(release)
    stop = _Stop(monkeypatch, handle, release, "before_its_token")
    calls = _released(monkeypatch)
    render = _render(monkeypatch, handle, wait=_evicts(stop.holding), error=_supervision_error())
    try:
        assert render.refused.wait(5.0)
        render.thread.join(0.5)
        assert render.thread.is_alive()  # on the fleet's lock, behind that stop
    finally:
        _let_go(handle, render, stop.go)
    assert not render.thread.is_alive() and render.error is render.failure
    _stop_ended(handle)
    _released_once_by(calls, "render")
    assert all(at <= render.ended for _what, _by, at in calls)  # before the error surfaced
    _both_released(handle, render)


def test_a_refused_quote_with_no_stop_running_releases_both_owners_inline_before_it_surfaces(
        driver, monkeypatch):  # noqa: F811
    """The quote's wait evicted the fleet and that stop ended before the refusal: nothing takes the release."""
    release = threading.Event()
    release.set()
    handle = _held_fleet(release)
    calls = _released(monkeypatch)
    render = _render(monkeypatch, handle, wait=_evicts(threading.Event(), then_ends=True))
    _let_go(handle, render)
    assert not render.thread.is_alive() and render.error is render.failure
    assert handle.teardown_complete and len(handle.procs.stops) == 1
    _released_once_by(calls, "render")
    assert all(at <= render.ended for _what, _by, at in calls)
    _both_released(handle, render)


def test_only_a_refused_quote_hands_its_release_to_a_running_stop_which_runs_each_once_and_then_takes_none(
        monkeypatch):
    ran: list[str] = []
    errors: list[tuple] = []
    monkeypatch.setattr(reconcile_running, "log", SimpleNamespace(
        error=lambda *args: errors.append(args), info=lambda *_args: None))
    go, took, end = threading.Event(), threading.Event(), threading.Event()

    def stop_body() -> None:
        go.wait(10.0)
        reconcile_running.release_handed()
        took.set()
        end.wait(10.0)

    stop = threading.Thread(target=stop_body, daemon=True)
    handle = SimpleNamespace(_supervision_reconcile_thread=stop)
    refusal = _quote_refusal()

    def fails() -> None:
        ran.append("fails")
        raise RuntimeError("the release failed")

    assert not reconcile_running.hand_to_stop(handle, refusal, fails)  # not started
    stop.start()
    try:
        assert not reconcile_running.hand_to_stop(handle, _supervision_error(), fails)
        assert not reconcile_running.hand_to_stop(handle, None, fails)
        assert not reconcile_running.hand_to_stop(SimpleNamespace(), refusal, fails)
        assert not reconcile_running.hand_to_stop(
            SimpleNamespace(_supervision_reconcile_thread=SimpleNamespace()), refusal, fails)
        assert reconcile_running.hand_to_stop(handle, refusal, fails)
        assert reconcile_running.hand_to_stop(handle, refusal, lambda: ran.append("second"))
        assert ran == []  # left to the stop
        go.set()
        assert took.wait(5.0)
        assert ran == ["fails", "second"]  # each once, in order, the second after the first failed
        assert len(errors) == 1 and "the release failed" in repr(errors[0])
        assert not reconcile_running.hand_to_stop(handle, refusal, fails)  # still alive, but it took its releases
    finally:
        go.set()
        end.set()
        stop.join(5.0)
    assert not reconcile_running.hand_to_stop(handle, refusal, fails)  # ended
    assert ran == ["fails", "second"]
    raised: list[BaseException] = []

    def empty() -> None:
        try:
            reconcile_running.release_handed()  # a stop nothing was handed to
        except BaseException as exc:
            raised.append(exc)

    idle = threading.Thread(target=empty, daemon=True)
    idle.start()
    idle.join(5.0)
    assert raised == [] and errors[1:] == []


def test_the_guard_hands_both_owners_once_and_the_stop_closes_the_candidate_even_when_abandoning_fails(
        monkeypatch):
    calls: list[str] = []
    handed: list[tuple] = []

    def abandon(_future):
        calls.append("abandon")
        raise RuntimeError("abandoning failed")

    monkeypatch.setattr(mesh_setup, "abandon_sample", abandon)
    monkeypatch.setattr(reconcile_running, "hand_to_stop",
                        lambda handle, exc, release: handed.append((handle, exc, release)) is None)
    guard = SubmitRenderGuard()
    monkeypatch.setattr(guard.candidate, "close", lambda: calls.append("close"))
    guard.handle, guard.future, refusal = object(), object(), _quote_refusal()
    guard.cleanup(refusal)
    guard.cleanup(refusal)  # run_guarded_submit cleans up twice
    assert [(handle, exc) for handle, exc, _release in handed] == [(guard.handle, refusal)]
    assert calls == []  # the stop runs it
    with pytest.raises(RuntimeError, match="abandoning failed"):
        handed[0][2]()
    assert calls == ["abandon", "close"]
