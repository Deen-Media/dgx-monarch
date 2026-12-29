"""How long an aborted pipeline waits for what is still in flight, on a stand-in clock.

While a case runs, every thread of the process reads that clock. The case runs on
one thread, waits for nothing and puts the real clock back before it returns.
"""

import time
from types import SimpleNamespace

import pytest

from dgx_monarch import mesh_helpers, mesh_lease, mesh_runtime
from dgx_monarch.capacity_quote_errors import FleetQuoteStalledError
from dgx_monarch.nodes import pipeline, residency_record


class _OutOfSteps(BaseException):
    """Escape the ordinary errors swallowed by best-effort drain."""


class _Seed(pipeline.PendingRender):
    """Supply a pending seed to the real pipeline abort and liveness collector."""

    def __init__(self, run, hard, reply):
        self._handle = SimpleNamespace(deferred_supervision_error=None)
        self._state = "open"
        self._timeout = hard
        self.run, self.reply = run, reply

    def cancel(self):
        self.run.events.append("cancel")

    def result(self, timeout_s=None, *, drain_deadline=None):
        # Mirror PendingRender's optional timeout at the native result boundary.
        limit = self._timeout if timeout_s is None else timeout_s
        values = mesh_lease.collect_sample(
            self._handle, self, limit, self.run.activity, drain_deadline=drain_deadline)
        self.run.events.append(("answer", values))
        self._state = "closed"
        return {}

    def abandon(self):
        self.run.events.append("abandon")
        self._state = "closed"


class _Run:
    def __init__(self, activity_at=None):
        self.now = 0.0
        self.activity_at = activity_at
        self.events = []
        self.polls = []
        self.stalls = []
        self.classified = []
        self.credits = []
        self.messages = []

    def activity(self):
        if self.activity_at is not None and self.now >= self.activity_at:
            return self.activity_at
        return -100.0

    def get(self, seed, duration, name):
        if len(self.polls) >= 12 or not 0 <= duration <= 90:
            raise _OutOfSteps
        self.polls.append((self.now, duration))
        if isinstance(seed.reply, BaseException):
            raise seed.reply
        if seed.reply is not None and self.now <= seed.reply <= self.now + duration:
            self.now = seed.reply
            return {0: "ok"}
        self.now += duration
        raise TimeoutError("no reply")

    def install(self, patch, stall):
        patch.setattr(mesh_runtime, "get_off_loop", self.get)
        patch.setattr(mesh_lease, "stall_budget_s", lambda: stall)
        patch.setattr(pipeline.env_seconds, "seconds", lambda key, default: default)
        patch.setattr(mesh_helpers, "mark_defunct_deliberate",
                      lambda handle, exc, **kw: self.stalls.append(exc))
        patch.setattr(mesh_helpers, "mark_defunct_preserving_primary",
                      lambda handle, exc, **kw: self.classified.append(exc))
        patch.setattr(residency_record, "placed", self.credits.append)
        patch.setattr(residency_record, "settled", self.credits.append)
        patch.setattr(pipeline, "log", SimpleNamespace(error=self.messages.append))
        patch.setattr(time, "monotonic", lambda: self.now)

    def abort(self, patch, stall, error, *, hard=90, replies=(None,)):
        # Enter at the common submission-error boundary, without running any preflight.
        original = time.monotonic
        with patch.context() as isolated:
            self.install(isolated, stall)
            pipe = pipeline.RenderPipeline(depth=len(replies) + 1)
            pipe._session = SimpleNamespace(close=lambda: self.events.append("close"))
            pipe._inflight.extend(_Seed(self, hard, reply) for reply in replies)
            pipe._abort(error)
        assert time.monotonic is original
        assert not pipe._inflight and not pipe._abort_handed and not pipe._out
        assert not self.credits


@pytest.mark.parametrize("kind", [ValueError, FleetQuoteStalledError])
@pytest.mark.parametrize("stall,activity,end", [
    (10, None, 10), (30, None, 30), (25, None, 25),
    (10, 8, 18), (25, 19, 30), (600, None, 30), (0, None, 30),
])
def test_optional_wait_expiry_is_inconclusive(monkeypatch, kind, stall, activity, end):
    run = _Run(activity)
    run.abort(monkeypatch, stall, kind("submission refused"))
    assert (run.now, run.stalls) == (end, [])
    assert all(isinstance(exc, TimeoutError) for exc in run.classified)
    assert run.polls and all(start + size <= end for start, size in run.polls)
    assert run.events == ["cancel", "abandon", "close"]


def test_reply_before_idle_limit_is_collected(monkeypatch):
    run = _Run()
    run.abort(monkeypatch, 10, ValueError(), replies=(4,))
    assert run.now == 4 and not run.stalls and not run.classified
    assert run.events == ["cancel", ("answer", ["ok"]), "close"]


def test_earlier_answer_leaves_only_the_shared_remainder(monkeypatch):
    run = _Run()
    run.abort(monkeypatch, 600, ValueError(), replies=(4, None))
    assert run.now == 30 and not run.stalls
    assert run.events == ["cancel", "cancel", ("answer", ["ok"]), "abandon", "close"]


def test_original_hard_timeout_is_not_extended(monkeypatch):
    run = _Run()
    run.abort(monkeypatch, 10, ValueError(), hard=3)
    assert run.now == 3 and not run.stalls
    assert run.events == ["cancel", "abandon", "close"]


def test_cancel_does_not_hide_an_independent_failure(monkeypatch):
    run = _Run()
    failure = RuntimeError("independent transport failure")
    run.abort(monkeypatch, 10, ValueError(), replies=(failure,))
    assert run.classified == [failure] and not run.stalls
    assert run.events == ["cancel", "abandon", "close"]


def test_interrupt_survives_drain_and_finalization(monkeypatch):
    run = _Run()
    interrupt = KeyboardInterrupt()
    original = time.monotonic
    with pytest.raises(KeyboardInterrupt) as caught:
        run.abort(monkeypatch, 10, ValueError(), replies=(interrupt,))
    assert time.monotonic is original
    assert caught.value is interrupt
    assert run.events == ["cancel", "abandon", "close"]


def test_normal_collect_still_publishes_a_proven_stall(monkeypatch):
    run = _Run()
    with monkeypatch.context() as isolated:
        run.install(isolated, 10)
        seed = _Seed(run, 90, None)
        with pytest.raises(mesh_lease.SampleStallError) as caught:
            seed.result()
        seed.cancel()
    assert run.stalls == [caught.value] and run.events == ["cancel"]
