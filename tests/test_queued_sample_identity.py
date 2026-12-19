"""The render that queued a sample owns its cancellation and measured receipt."""
from __future__ import annotations

from contextvars import ContextVar, copy_context
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dgx_monarch.actor import cancellation, sampling
from dgx_monarch.dual_bake_binding import BINDING, seal
from dgx_monarch.mesh_safety import ArtifactBindingError
from test_dual_bake_adoption import _endpoint, _Flag
from test_dual_bake_use import receiver as receiver
from test_dual_queued_adoption import _adopt
from test_dual_registration_retirement import _PausedQueue, _sample, _wait

_OTHER = "d" * 32
_PHASE = ContextVar("virtual_sample_phase", default="idle")


class _BodyFailure(Exception):
    """An exception from the virtual executor before a load."""


@pytest.fixture
def waiting(receiver, monkeypatch):
    s = receiver(resident=True)
    worker = s.worker
    s.pending = worker._dual_bake
    s.grants = []
    s.body_failure = None
    s.observed = []
    s.submitted = _PausedQueue()
    worker._gpu_lock = _PausedQueue()
    worker._cancel_lock = type(s.pending.lock)()
    worker._active_cancel = None
    worker._pending_cancels = {}
    monkeypatch.setattr(cancellation, "threading", SimpleNamespace(Event=_Flag))
    monkeypatch.setattr(cancellation, "socket", SimpleNamespace(gethostname=lambda: "local"))

    def body(request, event):
        assert _PHASE.get() == "submitted"
        active, installed = worker._active_cancel
        assert installed is event
        s.observed.append((active, event.is_set()))
        if s.body_failure is not None:
            raise s.body_failure
        cancellation.raise_if_sample_cancelled(event)
        return _adopt(s, request, event)

    async def execute(fn, request, port, event):
        assert fn is body and port is None
        assert worker._gpu_lock.held and not worker._cancel_lock.held
        token = _PHASE.set("submitted")
        try:
            executor = copy_context()
        finally:
            _PHASE.reset(token)
        await s.submitted
        assert _PHASE.get() == "idle"
        return executor.run(fn, request, event)

    worker._sample_impl = body
    worker._on_gpu = execute
    s.issue()
    s.quote()
    s.original = s.pending.current
    s.key = s.request["_dgxm_render_id"]
    assert s.original.quoted and s.original.render_id == s.key != _OTHER
    s.queued = deepcopy(s.request)
    s.call = _sample(worker, s.queued)
    s.endpoint = copy_context()
    try:
        s.endpoint.run(_wait, s, s.call)
        yield s
    finally:
        s.endpoint.run(s.call.close)
    assert worker._active_cancel is None and s.pending.active is None
    assert not worker._gpu_lock.held and not worker._cancel_lock.held and not s.pending.lock.held


def _cancel(s, key):
    reply = _endpoint(cancellation.CancellableSampleMixin.cancel_sample, s.worker, key)
    assert reply["cancelled"] is True and key in s.worker._pending_cancels


def _advance(s):
    try:
        assert s.endpoint.run(s.call.send, None) is s.submitted
    except StopIteration as done:
        assert done.value == {"loaded": True}
        return "loaded"
    except ArtifactBindingError:
        return "refused"
    except sampling.RenderCancelledError:
        return "cancelled"
    except _BodyFailure as exc:
        assert exc is s.body_failure
        return "raised"
    return "submitted"


@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize("when", ["queued", "submitted"])
@pytest.mark.parametrize("fails", [False, True])
def test_foreign_cancellation_survives_queue_and_finalization(waiting, changed, when, fails):
    s = waiting
    if fails:
        s.body_failure = _BodyFailure("executor interrupted")
    if when == "queued":
        _cancel(s, _OTHER)
    if changed:
        s.queued["_dgxm_render_id"] = _OTHER
    assert s.pending.current is s.original
    result = _advance(s)
    if when == "submitted":
        _cancel(s, _OTHER)
    if result == "submitted":
        result = _advance(s)

    # Rejection before submission is safe too. Observe the final pending
    # table independently of any cancellation check inside the executor.
    assert s.worker._active_cancel is None and s.pending.current is None
    if changed:
        assert not s.grants
        expected = {"refused", "raised"} if fails else {"refused"}
    else:
        expected = {"raised"} if fails else {"loaded"}
        assert s.grants == ([] if fails else [("cond", s.original), ("uncond", s.original)])
    observed = (s.worker._pending_cancels, s.observed, result in expected)
    called = [] if changed and not s.observed else [(s.key, False)]
    assert observed == ({_OTHER: None}, called, True)


@pytest.mark.parametrize("when", ["queued", "submitted"])
def test_original_render_receives_its_own_cancellation(waiting, when):
    s = waiting
    _cancel(s, _OTHER)
    if when == "submitted":
        assert _advance(s) == "submitted"
    _cancel(s, s.key)
    assert s.pending.current is None
    if when == "queued":
        assert _advance(s) == "submitted"
    assert _advance(s) == "cancelled"
    assert s.observed == [(s.key, True)] and not s.grants
    assert s.worker._pending_cancels == {_OTHER: None}


@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_executor_copy_cannot_spend_or_retire_a_later_receipt(waiting, repeat, fails):
    s = waiting
    assert _advance(s) == "submitted"
    s.now = s.pending.ttl
    if not repeat:
        s.next_nonce = "f" * 32
    rows = deepcopy(s.example.receipts)
    rows[0] = s.issue()
    s.request[BINDING] = seal(s.example.core, rank_receipts=rows)
    s.quote()
    successor = s.pending.current
    assert successor is not s.original and successor.quoted
    assert (successor.binding == s.original.binding) is repeat
    s.queued[BINDING] = successor.binding
    if fails:
        s.body_failure = _BodyFailure("successor already priced")
    assert _advance(s) == ("raised" if fails else "refused")
    assert s.observed == [(s.key, False)] and not s.grants
    assert s.pending.current is successor and not s.worker._pending_cancels
    assert s.endpoint.run(_adopt, s, s.request, _Flag()) == {"loaded": True}
    assert s.grants == [("cond", successor), ("uncond", successor)]
    assert s.pending.current is None
