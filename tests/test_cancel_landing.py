"""Reset waits only for live requests covered by a recent cancellation."""
from types import SimpleNamespace

import pytest

from dgx_monarch import cancel_landing, capacity_agreement, mesh_recycle, mesh_setup
from dgx_monarch.mesh_session import RenderSession
from dgx_monarch.nodes.pending import PendingRender
from topology_transition_helpers import _Future, _handle, _ValueMesh, _Workers

FIRST, SECOND = "a" * 32, "b" * 32


@pytest.fixture(params=["fleet", "collective"])
def jobs(request, monkeypatch):
    workers = _Workers([])
    handle, _old, _new = _handle(workers)
    session = RenderSession(timeout_s=0)
    session.bind(handle)
    setup = mesh_setup.current_setup_token(handle)
    now, sleeps, sent, during, live = [20.0], [], [], [], []

    def sample(payload, **kwargs):
        return _Future(_ValueMesh([]))

    def reply(render_id):
        sent.append(render_id)
        if during:
            during.pop(0)()
        return _ValueMesh([{"rank": i, "cancelled": True} for i in range(2)])

    def sleep(seconds):
        assert not handle.lock._is_owned() and not sleeps
        sleeps.append(seconds)
        now[0] += 16

    workers.sample = SimpleNamespace(call=sample, call_one=sample)
    workers.slice = lambda **kwargs: workers
    workers.cancel_sample = SimpleNamespace(
        broadcast=reply, call=lambda rid: SimpleNamespace(get=lambda timeout=None: reply(rid)))
    monkeypatch.setattr(handle, "_verify_request_artifacts", lambda *a, **kw: None)
    monkeypatch.setattr(capacity_agreement, "agree_sample", lambda *a, **kw: None)
    monkeypatch.setattr(mesh_recycle.mesh_liveness, "try_release", lambda *_: False)
    monkeypatch.setattr(mesh_recycle, "_restart_reading", lambda *_: None)
    monkeypatch.setattr(cancel_landing, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=sleep))

    def submit(render_id, monitor=None):
        payload = {"_dgxm_render_id": render_id}
        with session.activate():
            lease = mesh_setup.prepare_sample(handle, setup)
            if monitor is not None:
                monitor.bind(lease)
            session.track(lease)
            if request.param == "fleet":
                got = handle.submit_sample_to(len(live) % 2, payload, setup_token=setup, authority=lease)
            else:
                got = handle.submit_sample(payload, setup_token=setup, authority=lease)
            assert got is lease
            live.append(lease)
            return lease

    def check(wait, named):
        sleeps.clear()
        outcome = handle._recycle_detailed_impl()
        assert outcome.status is mesh_recycle.RecycleStatus.ACTIVE_WORK
        assert not handle.procs.reasons and not handle.teardown_complete
        assert bool(sleeps) is wait
        assert ("interrupt" in outcome.detail) is named

    try:
        yield SimpleNamespace(handle=handle, submit=submit, check=check, now=now,
                              sent=sent, during=during)
    finally:
        for lease in live:
            lease.release()
        session.close()


@pytest.mark.parametrize("phase", ["present", "added", "replaced", "reused", "stale", "ambiguous"])
@pytest.mark.parametrize("wait", [False, True])
def test_cancel_does_not_cover_another_job(jobs, phase, wait):
    first = jobs.submit(FIRST)
    if phase == "stale":
        first.release()
    if phase in ("present", "stale", "ambiguous"):
        jobs.submit(FIRST if phase == "ambiguous" else SECOND)
    else:
        def overlap():
            if phase != "added":
                first.release()
            jobs.submit(FIRST if phase == "reused" else SECOND)

        jobs.during.append(overlap)
    rows = jobs.handle.cancel_sample(FIRST, wait=wait)
    assert len(rows) == (2 if wait else 0)
    assert jobs.sent == [FIRST] and not jobs.during
    jobs.check(False, False)
    first.release()
    jobs.check(False, False)


def test_cancelled_jobs_have_independent_deadlines(jobs):
    first = jobs.submit(FIRST)
    jobs.submit(SECOND)
    PendingRender(jobs.handle, first, None, None, {}, 1, FIRST, lambda *a: {}).cancel()
    jobs.check(False, False)
    jobs.now[0] += 121
    jobs.handle.cancel_sample(SECOND, wait=False)
    jobs.check(False, False)
    first.release()
    jobs.check(True, True)
    jobs.check(False, True)
    jobs.now[0] += 121
    jobs.check(False, False)


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("fault", [KeyboardInterrupt, MemoryError])
def test_failed_registration_preserves_the_cancelled_sibling(jobs, after, fault):
    jobs.submit(FIRST)
    jobs.handle.cancel_sample(FIRST, wait=False)
    assert cancel_landing.landing(jobs.handle)
    hits = []

    class Counts(dict):
        def __setitem__(self, key, value):
            if not hits:
                hits.append(value)
                if after:
                    super().__setitem__(key, value)
                raise fault("registration")
            super().__setitem__(key, value)

    jobs.handle.sample_leases = Counts(jobs.handle.sample_leases)
    with pytest.raises(fault, match="registration"):
        jobs.submit(SECOND)
    assert hits == [2] and jobs.handle.sample_leases == {1: 1}
    jobs.check(True, True)


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("fault", [KeyboardInterrupt, MemoryError])
def test_interrupted_removal_cannot_transfer_advice_to_another_sample(jobs, after, fault):
    first = jobs.submit(FIRST)
    jobs.submit(SECOND)
    jobs.handle.cancel_sample(FIRST, wait=False)
    jobs.handle.cancel_sample(SECOND, wait=False)
    hits = []

    class Admissions(set):
        def discard(self, target):
            if not hits:
                hits.append(target.render_id)
                if after:
                    super().discard(target)
                raise fault("discard interrupted")
            super().discard(target)

    jobs.handle._cancel_admissions = Admissions(jobs.handle._cancel_admissions)
    if fault is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt, match="discard interrupted"):
            first.release()
    else:
        first.release()
    assert hits == [FIRST] and not first._retirement_plan
    assert cancel_landing.landing(jobs.handle)
    jobs.submit(FIRST)
    jobs.check(False, False)
    jobs.handle.cancel_sample(FIRST, wait=False)
    jobs.check(True, True)


def test_early_progress_cancel_belongs_only_to_its_prepared_request(jobs):
    monitor = cancel_landing.Monitor(jobs.handle, FIRST)
    monitor()
    assert jobs.sent == [FIRST] and not jobs.handle.sample_leases
    assert not cancel_landing.landing(jobs.handle)
    first = jobs.submit(FIRST, monitor)
    jobs.check(True, True)
    first.release()
    jobs.submit(FIRST)
    monitor()
    assert jobs.sent == [FIRST, FIRST]
    jobs.check(False, False)


def test_late_reply_cannot_refresh_a_newer_failed_attempt(jobs):
    jobs.submit(FIRST)

    def fail():
        raise RuntimeError("second cancellation failed")

    jobs.during.extend([lambda: jobs.handle.cancel_sample(FIRST, wait=False), fail])
    jobs.handle.cancel_sample(FIRST, wait=True)
    assert jobs.sent == [FIRST, FIRST]
    jobs.check(False, False)


@pytest.mark.parametrize("fleet", [True, False])
def test_stale_cleanup_still_sends_without_marking_a_reused_id(jobs, fleet):
    from dgx_monarch.nodes.fleet_cleanup import _cancel_fleet_pending, _FleetPending

    first = jobs.submit(FIRST)
    pending = PendingRender(jobs.handle, first, None, None, {}, 1, FIRST, lambda *a: {})
    entry = _FleetPending(0, first, None, FIRST)
    first.release()
    jobs.submit(FIRST)
    if fleet:
        assert _cancel_fleet_pending(jobs.handle, [entry, entry]) is None
        assert _cancel_fleet_pending(jobs.handle, [entry]) is None
    else:
        pending.cancel()
    assert jobs.sent == [FIRST]
    jobs.check(False, False)
    jobs.handle.cancel_sample(FIRST, wait=False)
    jobs.check(True, True)


def test_an_unused_monitor_cannot_annotate_another_request(jobs):
    import weakref

    monitor = cancel_landing.Monitor(jobs.handle, FIRST)
    request = weakref.ref(monitor._cancel_request)
    monitor()
    del monitor
    assert request() is None
    jobs.submit(FIRST)
    assert jobs.sent == [FIRST]
    jobs.check(False, False)


def test_fleet_cleanup_before_publication_uses_the_interrupted_future(jobs):
    from dgx_monarch.nodes.fleet_cleanup import _cancel_fleet_pending

    lease = jobs.submit(FIRST)
    assert _cancel_fleet_pending(
        jobs.handle, [], extra_render_id=FIRST, extra_future=lease) is None
    assert jobs.sent == [FIRST] and type(jobs.sent[0]) is str
    jobs.check(True, True)
    lease.release()
    jobs.submit(FIRST)
    assert _cancel_fleet_pending(
        jobs.handle, [], extra_render_id=FIRST, extra_future=lease) is None
    assert jobs.sent == [FIRST, FIRST]
    jobs.check(False, False)


def test_advice_allocation_failure_does_not_prevent_dispatch(jobs, monkeypatch):
    first = jobs.submit(FIRST)
    pending = PendingRender(jobs.handle, first, None, None, {}, 1, FIRST, lambda *a: {})
    calls = []

    def fail(*args):
        calls.append(True)
        raise MemoryError("advice")

    with monkeypatch.context() as patch:
        patch.setattr(cancel_landing, "_Attempt", fail)
        pending.cancel()
    assert calls and jobs.sent == [FIRST] and type(jobs.sent[0]) is str
    jobs.check(False, False)
