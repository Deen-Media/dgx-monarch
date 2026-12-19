"""Keep a single progress cancellation across the first monitor binding."""
from __future__ import annotations

import pytest

from test_dual_cancel_identity import _ID, _PATHS, _admitted, cancel_landing
from test_dual_cancel_identity import rig as rig


def _first_bind(rig, monkeypatch, path, when):
    bind = cancel_landing.Monitor.bind
    writes = []
    broadcasts = []

    def observe(monitor, lease):
        stamp = monitor._cancel_request
        assert stamp.prepared is None and lease._cancel_request is None

        def broadcast():
            attempt = stamp.attempt
            broadcasts.append((len(writes), attempt, attempt is not None and attempt.sent))

        rig.hooks["broadcast"] = broadcast

        def watch(patch, target, field):
            store = type(target).__setattr__

            def put(instance, key, value):
                store(instance, key, value)
                if instance is target and key == field:
                    writes.append(key)
                    if when == "between" and len(writes) == 1:
                        # Exactly one link is visible, whichever was stored first.
                        assert (stamp.prepared is not None) != (lease._cancel_request is stamp)
                        monitor()

            patch.setattr(type(target), "__setattr__", put)

        if when == "before":
            monitor()
        with monkeypatch.context() as patch:
            watch(patch, stamp, "prepared")
            watch(patch, lease, "_cancel_request")
            bind(monitor, lease)
        if when == "after":
            monitor()
        assert stamp.prepared() is lease and lease._cancel_request is stamp

    with monkeypatch.context() as patch:
        patch.setattr(cancel_landing.Monitor, "bind", observe)
        job = rig.prepare(path)
    assert sorted(writes) == ["_cancel_request", "prepared"]
    ((position, first, sent),) = broadcasts
    assert position == {"before": 0, "between": 1, "after": 2}[when]
    assert not sent and job.stamp.attempt is first
    return job, first


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("when", ["before", "between", "after"])
def test_one_progress_cancel_survives_first_bind(rig, monkeypatch, path, when):
    h = rig.handle
    sibling = rig.prepare("ordinary", rid="c" * 32)
    rig.submit(sibling)
    _admitted(rig, sibling)
    sibling_future = sibling.lease.future
    started = rig.now
    job, first = _first_bind(rig, monkeypatch, path, when)
    assert rig.cancels == [(rig.rid, 0)] and not rig.warnings
    assert job.stamp.generation is None and job.stamp.admitted is None
    assert h._cancel_admissions == {sibling.stamp} and sibling.stamp.attempt is None
    rig.now += 1
    rig.submit(job)

    assert len(rig.samples) == len(rig.prices) == 2 and not rig.releases
    payload, future, admissions, counts = rig.samples[-1]
    assert payload[_ID] == rig.rid and future is job.lease.future
    assert admissions == h._cancel_admissions == {sibling.stamp, job.stamp}
    assert counts == h.sample_leases == {3: 2}
    assert job.lease._cancel_admission is job.stamp is job.lease._cancel_request
    assert job.stamp.admitted == (rig.rid, 3) and not job.stamp.retired
    assert sibling.lease.future is sibling_future and sibling.lease._registered
    assert sibling.lease._cancel_admission is sibling.stamp is sibling.lease._cancel_request
    assert sibling.stamp.attempt is None and not sibling.stamp.retired
    assert not cancel_landing.landing(h)
    assert rig.cancels == [(rig.rid, 0)] and not rig.warnings
    assert first is not None and first.sent and first.started == started
    assert job.stamp.attempt is first
    sibling.lease.release()
    assert h._cancel_admissions == {job.stamp} and h.sample_leases == {3: 1}
    assert cancel_landing.landing(h)
    rig.now = started + cancel_landing.LANDING_S + 0.5
    assert not cancel_landing.landing(h)
    job.lease.release()
    rig.clean()


def test_original_monitor_loses_authority_when_prepared_lease_is_rebound(rig):
    job = rig.prepare("sealed")
    replacement = cancel_landing.Monitor(rig.handle, rig.rid)
    replacement.bind(job.lease)
    new = replacement._cancel_request
    assert job.stamp.prepared() is new.prepared() is job.lease
    assert job.lease._cancel_request is new and new is not job.stamp
    job.monitor()
    assert rig.cancels == [(rig.rid, 0)] and not rig.warnings
    assert job.stamp.attempt is None and new.attempt is None
    replacement()
    first = new.attempt
    assert first.sent and first.started == rig.now
    rig.submit(job)
    assert job.lease._cancel_admission is new and rig.handle._cancel_admissions == {new}
    assert job.stamp.admitted is None and job.stamp.attempt is None
    assert new.attempt is first and cancel_landing.landing(rig.handle)
    assert rig.cancels == [(rig.rid, 0)] * 2 and not rig.warnings
    job.lease.release()
    rig.clean()


@pytest.mark.parametrize("owner", ["monitor", "lease"])
@pytest.mark.parametrize("binding", ["current", "rebound"])
def test_busy_mesh_invalidates_only_the_current_owner(rig, monkeypatch, binding, owner):
    h = rig.handle
    job = rig.prepare("sealed", early=True)
    rig.submit(job)
    _admitted(rig, job)
    first = job.stamp.attempt
    assert first.sent and cancel_landing.landing(h)
    if binding == "rebound":
        other = cancel_landing.Monitor(h, rig.rid)
        other.bind(job.lease)
        assert job.lease._cancel_request is other._cancel_request is not job.stamp

    attempts = []

    def busy(blocking=True, timeout=None):
        attempts.append((blocking, timeout))
        return False

    with monkeypatch.context() as patch:
        patch.setattr(h.lock, "acquire", busy)
        if owner == "monitor":
            job.monitor()
        else:
            cancel_landing.cancel(h, rig.rid, job.lease)
    assert attempts == [(False, None)] and not h.lock.depth
    assert rig.cancels == [(rig.rid, 0)] * 2 and not rig.warnings
    assert job.lease._cancel_admission is job.stamp and h._cancel_admissions == {job.stamp}
    if binding == "current":
        assert job.stamp.attempt is None and not cancel_landing.landing(h)
        assert cancel_landing.still_landing_text(h) is None
    else:
        assert job.stamp.attempt is first and cancel_landing.landing(h)
        assert other._cancel_request.attempt is None
    job.lease.release()
    assert job.stamp.retired
    rig.clean()
