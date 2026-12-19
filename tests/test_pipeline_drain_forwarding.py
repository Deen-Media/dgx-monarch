"""In-memory sample collection. Run alone for the scoped normal stall clock."""

import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from dgx_monarch import (
    cancel_landing,
    mesh_helpers,
    mesh_lease,
    mesh_runtime,
    runtime_diagnostics,
    runtime_observer,
    sample_drain,
    worker_box,
)
from dgx_monarch.mesh import MeshHandle
from dgx_monarch.nodes import consent_waiver, pending, pipeline, residency_record
from dgx_monarch.telemetry import render_progress


class _UnexpectedPoll(BaseException):
    """Escape best-effort cleanup if the code retries an exhausted wait."""


class _Reply:
    def __init__(self, run, key, answer):
        self.run, self.key, self.answer = run, key, answer

    def get(self, timeout):
        run = self.run
        if len(run.polls) >= 12 or not 0 < timeout <= 90:
            raise _UnexpectedPoll
        run.polls.append((self.key, run.now, timeout))
        if isinstance(self.answer, BaseException):
            raise self.answer
        if self.answer is not None and self.answer <= run.now + timeout:
            run.now = max(run.now, self.answer)
            return {0: self.key}
        run.now += timeout
        raise TimeoutError("reply pending")


class _Run:
    def __init__(self, patch):
        self.now = 0.0
        self.abort_s, self.idle_s = 30, 10
        self.dispatch_delay = 0
        self.progress_at = None
        self.close_error = None
        self.handle = MeshHandle(
            config=None, hosts=None, procs=None, workers=None, world=1, gpus_per_host=1,
            n_hosts=1, comfy_dir="", owns_hosts=False, setup_generation=4)
        patch.setattr(pipeline, "RenderSession", lambda: SimpleNamespace(close=self.close))
        self.pipe = pipeline.RenderPipeline(depth=3)
        self.items = []
        self.polls, self.cancels, self.phases = [], [], []
        self.closed, self.audit, self.finalized = [], [], []
        self.stalls, self.classified, self.finished = [], [], []
        self.errors, self.completed, self.credits = [], [], []
        self.attempts, self.outcomes, self.admissions = [], [], []
        self.sessions = self.telemetry = 0

        # Keep the actual pending, mesh, liveness, decoding and lease methods.
        clock = SimpleNamespace(monotonic=lambda: self.now)
        patch.setattr(pipeline, "time", clock)
        patch.setattr(sample_drain, "time", clock)
        patch.setattr(pipeline, "env_seconds", SimpleNamespace(seconds=lambda *_: self.abort_s))
        patch.setattr(pipeline, "log", SimpleNamespace(error=lambda *_: None))
        patch.setattr(runtime_diagnostics, "phase", self.phase)
        patch.setattr(mesh_lease, "stall_budget_s", lambda: self.idle_s)
        patch.setattr(mesh_runtime, "get_off_loop", lambda lease, duration, name: lease.get(duration))
        patch.setattr(cancel_landing, "cancel", lambda handle, key, lease: self.cancels.append(key))
        patch.setattr(mesh_helpers, "mark_defunct_deliberate",
                      lambda handle, exc, **kw: self.stalls.append(exc))
        patch.setattr(mesh_helpers, "mark_defunct_on_supervision_failure",
                      lambda handle, exc, **kw: self.classified.append(exc))
        patch.setattr(worker_box, "name", lambda *_: None)
        patch.setattr(worker_box, "warn_lost_once", lambda *_: None)
        patch.setattr(pending, "_throw_if_comfy_interrupted", lambda: None)
        patch.setattr(pending, "typed_worker_refusal", lambda exc: False)
        patch.setattr(pending.consent_observe, "observe_refusal", lambda *_: None)
        patch.setattr(consent_waiver, "retire_audit", self.audit.append)
        patch.setattr(render_progress, "finish", self.finish_telemetry)
        # Only the dispatch that still owns the slot may change its credit.
        patch.setattr(residency_record, "_SLOTS", {})
        patch.setattr(residency_record, "_UNLOADED", False)
        patch.setattr(residency_record, "placed", self.credits.append)
        settled, failed = residency_record.settled, residency_record.failed

        def observe_success(token):
            self.outcomes.append((token, "consumed"))
            settled(token)

        def observe_failure(token):
            self.outcomes.append((token, "abandoned"))
            failed(token)

        patch.setattr(residency_record, "settled", observe_success)
        patch.setattr(residency_record, "failed", observe_failure)
        patch.setattr(runtime_observer, "completed", self.completed.append)
        patch.setattr(runtime_observer, "failed",
                      lambda key, exc, phase, refused: self.errors.append((key, exc, phase, refused)))

    @contextmanager
    def phase(self, name):
        self.phases.append(name)
        self.now += self.dispatch_delay
        yield

    def close(self):
        self.sessions += 1
        if self.close_error is not None:
            raise self.close_error

    def finish_telemetry(self):
        self.telemetry += 1

    def activity(self):
        if self.progress_at is not None and self.progress_at <= self.now:
            return self.progress_at
        return -100

    def submit(self, answer=None, *, hard=90, progress=True):
        key = str(len(self.items))
        lease = mesh_lease.SetupBoundFuture.prepared(self.handle, 4)
        monitor = cancel_landing.Monitor(self.handle, key)
        monitor.bind(lease)
        token = residency_record.dispatched({"cond": key})
        assert token is not None
        self.attempts.append(token)
        with self.handle.lock:
            lease._register_locked()
            cancel_landing.admit_locked(lease, key)
            assert lease._cancel_admission is monitor._cancel_request
            self.admissions.append(lease._cancel_admission)
            lease._mark_enqueue_started_locked()
            lease._bind_future_locked(_Reply(self, key, answer))
        lease.finalizers.append(lambda: self.finalized.append((key, lease.state)))
        receiver = SimpleNamespace(__exit__=lambda *_: self.closed.append(key))
        if progress:
            receiver.activity = self.activity

        def finish(values, topology, latent, future):
            self.finished.append((key, values, future))
            return {}

        item = pending.PendingRender(
            self.handle, lease, receiver, None, {}, hard, key, finish, execution_scope=key)
        item.residency = token
        self.items.append(item)
        self.pipe._inflight.append(item)
        return lease

    def check_cleanup(self, states, *, sessions=1):
        keys = [str(i) for i in range(len(states))]
        assert len(self.items) == len(states)
        assert self.closed == self.audit == keys
        assert self.sessions == sessions and self.telemetry == len(states)
        assert not self.pipe._inflight and not self.pipe._out and not self.pipe._abort_handed
        assert all(item._state == "closed" for item in self.items)
        assert self.finalized == list(zip(keys, states, strict=True))
        assert not self.handle.sample_leases
        count = states.count("abandoned")
        assert self.handle.abandoned_sample_leases == ({4: count} if count else {})
        assert not self.handle.defunct and not self.credits
        assert self.outcomes == list(zip(self.attempts, states, strict=True))
        assert not self.handle._cancel_admissions
        assert all(stamp.retired for stamp in self.admissions)
        for key in keys:
            assert residency_record.held(key) == (key == keys[-1] and states[-1] == "consumed")
        assert residency_record._SLOTS["cond"].token is None

    def check_timeout(self):
        assert not self.stalls and not self.completed and not self.finished
        assert len(self.errors) == 1
        key, error, phase, refused = self.errors[0]
        assert (key, phase, refused) == ("0", "collect", False)
        assert type(error) is TimeoutError
        return error


@pytest.fixture
def run(monkeypatch):
    with monkeypatch.context() as patch:
        yield _Run(patch)


@pytest.mark.parametrize("hard,abort,idle,progress,stamp,delay,waits", [
    (3, 30, 10, True, None, 0, [3]),
    (90, 30, 10, True, None, 0, [10]),
    (90, 30, 10, True, 8, 0, [10, 8]),
    (90, 30, 25, True, 19, 0, [20, 10]),
    (90, 10, 10, True, None, 0, [10]),
    (90, 30, 10, False, None, 0, [30]),
    (90, 30, 0, True, None, 0, [30]),
    (90, 5, 10, True, None, 2, [3]),
    (90, 5, 10, True, None, 5, []),
    (90, 5, 10, False, None, 6, []),
    (90, 0.015625, 10, True, None, 0, [0.015625]),
])
def test_native_drain_limits(run, hard, abort, idle, progress, stamp, delay, waits):
    run.abort_s, run.idle_s = abort, idle
    run.progress_at, run.dispatch_delay = stamp, delay
    run.submit(hard=hard, progress=progress)
    run.pipe._abort()
    assert run.phases == ["collect"]
    assert run.polls == [("0", delay + sum(waits[:i]), size) for i, size in enumerate(waits)]
    assert run.now == delay + sum(waits)
    assert run.cancels == ["0", "0"]
    assert run.classified == [run.check_timeout()]
    run.check_cleanup(["abandoned"])


def test_reply_leaves_only_a_fraction_for_the_next_sample(run):
    run.abort_s = 4
    first = run.submit(answer=3.984375)
    run.submit(answer=4.015625)
    run.submit(answer=5)
    run.pipe._abort()
    assert run.polls == [("0", 0, 4), ("1", 3.984375, 0.015625)]
    assert run.phases == ["collect", "collect"]
    assert run.now == 4 and not run.stalls
    assert run.cancels == ["0", "1", "2", "1", "2"]
    assert run.finished == [("0", ["0"], first)] and run.completed == ["0"]
    assert len(run.classified) == 1 and type(run.classified[0]) is TimeoutError
    assert run.errors == [("1", run.classified[0], "collect", False)]
    run.check_cleanup(["consumed", "abandoned", "abandoned"])


def test_expired_before_selection_abandons_without_polling(run):
    run.abort_s = 0
    run.submit(answer=0)
    run.pipe._abort()
    assert not run.phases and not run.polls and not run.errors
    assert not run.finished and not run.completed and not run.stalls
    assert run.cancels == ["0", "0"]
    run.check_cleanup(["abandoned"])


def test_timeout_preserves_reader_and_deferred_supervision(run):
    lease = run.submit()
    deferred = RuntimeError("earlier fleet loss")
    run.handle.deferred_supervision_error = deferred
    with lease.read_authority():
        run.pipe._abort()
        error = run.check_timeout()
        assert run.classified == [error] and run.cancels == ["0", "0"]
        assert lease.readers == 1 and lease.retire_to == "abandoned"
        assert run.handle._cancel_admissions == {run.admissions[0]}
        assert not run.admissions[0].retired
        assert run.handle.sample_leases == {4: 1} and not run.handle.abandoned_sample_leases
        assert run.handle.deferred_supervision_error is deferred and not run.finalized
    assert lease.readers == 0 and run.handle.deferred_supervision_error is None
    assert run.classified == [error, deferred]
    run.check_cleanup(["abandoned"])


def test_independent_failure_reaches_both_supervision_checks(run):
    loss = RuntimeError("independent transport failure")
    run.submit(answer=loss)
    run.pipe._abort()
    assert run.classified == [loss, loss]
    assert run.errors == [("0", loss, "collect", False)]
    assert run.cancels == ["0"] and not run.stalls and not run.completed
    run.check_cleanup(["abandoned"])


def test_interrupt_outweighs_session_failure_after_draining_sibling(run):
    interrupt = KeyboardInterrupt()
    run.submit(answer=interrupt)
    run.submit(answer=1)
    run.close_error = RuntimeError("close failed")
    with pytest.raises(KeyboardInterrupt) as caught:
        run.pipe._abort()
    assert caught.value is interrupt
    assert any("close failed" in note for note in interrupt.__notes__)
    assert run.errors == [("0", interrupt, "collect", False)]
    assert run.cancels == ["0", "1"] and run.completed == ["1"]
    assert not run.classified and not run.stalls
    run.check_cleanup(["abandoned", "consumed"], sessions=2)


def test_ordinary_collection_still_declares_a_stall(run, monkeypatch):
    run.submit()
    item = run.pipe._inflight.popleft()
    # The ordinary collector imports time inside the call. Restore immediately.
    original = time.monotonic
    with monkeypatch.context() as patch:
        patch.setattr(time, "monotonic", lambda: run.now)
        with pytest.raises(mesh_lease.SampleStallError) as caught:
            item.result()
    assert time.monotonic is original
    assert run.stalls == [caught.value] and run.classified == [caught.value]
    assert run.errors == [("0", caught.value, "collect", False)]
    assert run.polls == [("0", 0, 20)] and not run.cancels and not run.completed
    run.check_cleanup(["abandoned"], sessions=0)


@pytest.mark.parametrize("hard,abort,limit", [(90, 0.015625, 0.015625), (2, 30, 2)])
def test_unextended_collector_keeps_its_call_contract(run, hard, abort, limit):
    run.abort_s = abort
    lease = run.submit(hard=hard)
    calls = []

    def collect(future, *, timeout_s, activity_fn):
        calls.append((future, timeout_s, activity_fn))
        raise TimeoutError("no reply")

    run.handle.collect_sample = collect
    run.pipe._abort()
    assert calls == [(lease, limit, run.activity)] and not run.polls
    assert run.cancels == ["0", "0"] and not run.classified
    run.check_timeout()
    run.check_cleanup(["abandoned"])
