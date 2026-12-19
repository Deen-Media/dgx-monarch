"""Check the receipt that entered the queue when the sample resumes normally."""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dgx_monarch.actor import cancellation, dual_bake_use, worker_lifecycle
from dgx_monarch.dual_bake_binding import BINDING, seal
from dgx_monarch.mesh_safety import ArtifactBindingError
from test_dual_bake_adoption import _Flag
from test_dual_bake_use import receiver as receiver
from test_dual_registration_retirement import _PausedQueue, _sample, _wait


def _adopt(s, request, event):
    with dual_bake_use.sample(s.worker, request, request["_dgxm_artifact_sets"],
                              cancel_event=event, dispatch=True) as use:
        for slot, key in (("cond", "model"), ("uncond", "uncond_model")):
            with use.slot_load(slot):
                dual_bake_use.require_load(s.worker, request, slot=slot, **request[key])
                assert dual_bake_use.require_permission(request)
                s.grants.append((slot, s.pending.active))
                s.publish(slot)
    return {"loaded": True}


@pytest.fixture
def queued(receiver, monkeypatch):
    s = receiver(resident=True)
    worker = s.worker
    s.pending = worker._dual_bake
    s.grants = []
    worker._gpu_lock = _PausedQueue()
    worker._cancel_lock = type(s.pending.lock)()
    worker._active_cancel = None
    worker._pending_cancels = {}
    monkeypatch.setattr(cancellation, "threading", SimpleNamespace(Event=_Flag))

    async def execute(fn, request, port, event):
        assert fn is worker._sample_impl and port is None
        assert worker._gpu_lock.held and not worker._cancel_lock.held
        assert worker._active_cancel == (request["_dgxm_render_id"], event)
        assert not event.is_set()
        return fn(s, request, event)

    worker._sample_impl = _adopt
    worker._on_gpu = execute
    s.issue()
    s.quote()
    s.original = s.pending.current
    assert s.original.quoted and s.original.binding == s.request[BINDING]
    s.queued = deepcopy(s.request)
    with closing(_sample(worker, s.queued)) as call:
        _wait(s, call)
        s.call = call
        yield s
    assert worker._active_cancel is None and not worker._pending_cancels
    assert not worker._gpu_lock.held and not worker._cancel_lock.held and not s.pending.lock.held
    assert s.pending.active is None


def _resume(s):
    try:
        s.call.send(None)
    except StopIteration as done:
        assert done.value == {"loaded": True}
        return "loaded"
    except ArtifactBindingError:
        return "refused"
    pytest.fail("sample suspended after leaving the queue")


@pytest.mark.parametrize("change", ["unchanged", "strip", "expired", "replace", "redirect", "repeat"])
def test_resumed_sample_can_spend_only_the_original_attempt(queued, change):
    s = queued
    successor = None
    if change == "strip":
        del s.queued[BINDING]
    elif change != "unchanged":
        s.now = s.pending.ttl
        if change != "expired":
            # Keep the render ID. Repeat even the nonce in one synthetic case
            # to distinguish equal wire values from the same reservation.
            if change != "repeat":
                s.next_nonce = "f" * 32
            rows = deepcopy(s.example.receipts)
            rows[0] = s.issue()
            s.request[BINDING] = seal(s.example.core, rank_receipts=rows)
            s.quote()
            successor = s.pending.current
            assert successor is not s.original and successor.quoted
            assert successor.render_id == s.original.render_id
            assert (successor.binding == s.original.binding) is (change == "repeat")
            if change == "redirect":
                s.queued[BINDING] = successor.binding

    result = _resume(s)
    if change == "unchanged":
        assert result == "loaded" and s.pending.current is None
        assert s.grants == [("cond", s.original), ("uncond", s.original)]
        return
    # Record both the authority used by the waiter and what it left for
    # the rightful consumer before judging either side of the handoff.
    observed = (result, [slot for slot, _ in s.grants], s.pending.current is successor)
    assert observed == ("refused", [], True)
    if successor is not None:
        _adopt(s, s.request, _Flag())
        assert s.grants == [("cond", successor), ("uncond", successor)]
        assert s.pending.current is None


@pytest.mark.parametrize("level", ["soft", "pool", "hard"])
@pytest.mark.parametrize("drift", [None, "cond", "uncond", "setup"])
def test_clear_rechecks_both_residents_and_setup_before_adoption(queued, monkeypatch, level, drift):
    s = queued
    observed = []

    def observe(worker, mode, drop):
        assert worker is s.worker and mode == level and drop is drop_vae
        assert not s.pending.lock.held
        observed.append((s.pending.current, s.pending.changing))
        return {"level": mode}

    def drop_vae(worker):
        pytest.fail("the device cleanup body must remain inert")

    # Exercise the real invalidation boundary without touching allocators,
    # decode state or model storage. A hard clear must revoke even before
    # storage changes. The other modes can retain both stock residents.
    monkeypatch.setattr(worker_lifecycle, "_clear", observe)
    assert worker_lifecycle.clear_cache(s.worker, level, drop_vae) == {"level": level}
    assert observed == [(None, 1) if level == "hard" else (s.original, 0)]
    assert s.pending.changing == 0
    if drift == "setup":
        s.worker._setup_generation += 1
    elif drift is not None:
        s.versions[("cond", "uncond").index(drift)] += 1
    if level == "hard" or drift is not None:
        assert _resume(s) == "refused"
        assert not s.grants and "enter" not in s.events
    else:
        assert _resume(s) == "loaded"
        assert s.grants == [("cond", s.original), ("uncond", s.original)]
    assert s.pending.current is None
