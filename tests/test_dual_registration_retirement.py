"""Pause a sample at queue entry while the same Worker changes receipt ownership."""
from __future__ import annotations

from asyncio import CancelledError
from contextlib import ExitStack, closing
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dgx_monarch import dual_bake_binding
from dgx_monarch.actor import cancellation
from dgx_monarch.dual_bake_binding import BINDING
from dgx_monarch.mesh_safety import ArtifactBindingError
from test_dual_bake_adoption import _Flag, _Queue
from test_dual_bake_use import _consume
from test_dual_bake_use import receiver as receiver


class _PausedQueue(_Queue):
    entered = False

    def __await__(self):
        yield self

    async def __aenter__(self):
        assert not self.entered
        self.entered = True
        await self
        await super().__aenter__()


@pytest.fixture
def priced(receiver, monkeypatch):
    s = receiver()
    worker = s.worker
    worker._gpu_lock = _PausedQueue()
    worker._cancel_lock = type(worker._dual_bake.lock)()
    worker._active_cancel = s.installed = ("d" * 32, _Flag())
    worker._pending_cancels = {s.installed[0]: None}
    s.event_error = KeyboardInterrupt("creating the cancellation event")

    def interrupt():
        assert worker._gpu_lock.held and not worker._cancel_lock.held
        raise s.event_error

    async def forbidden(*args):
        pytest.fail("an interrupted sample reached dispatch")

    monkeypatch.setattr(cancellation, "threading", SimpleNamespace(Event=interrupt))
    worker._on_gpu = worker._sample_impl = forbidden
    s.issue()
    s.quote()
    s.pending = worker._dual_bake
    s.original = s.pending.current
    assert s.original.quoted and s.original.binding == s.request[BINDING]
    yield s
    assert worker._active_cancel is s.installed and not s.installed[1].is_set()
    assert worker._pending_cancels == {s.installed[0]: None}
    assert not worker._gpu_lock.held and not worker._cancel_lock.held and not s.pending.lock.held


def _sample(worker, request):
    body = cancellation.CancellableSampleMixin.sample._method
    return getattr(body, "__wrapped__", body)(worker, request)


def _wait(s, call):
    assert call.send(None) is s.worker._gpu_lock
    assert not s.worker._gpu_lock.held and not s.pending.lock.held
    assert s.pending.current is s.original


def _interrupt(s, call, stage):
    error = CancelledError("leaving the queue") if stage == "queue" else s.event_error
    with pytest.raises(type(error)) as caught:
        if stage == "queue":
            call.throw(error)
        else:
            call.send(None)
    assert caught.value is error
    assert not s.worker._gpu_lock.held and not s.pending.lock.held


@pytest.mark.parametrize("stage", ["queue", "event"])
@pytest.mark.parametrize("change", ["none", "strip", "replace", "redirect", "repeat"])
def test_failure_tracks_the_attempt_that_entered_the_queue(priced, stage, change):
    s = priced
    queued = deepcopy(s.request)
    with closing(_sample(s.worker, queued)) as call:
        _wait(s, call)
        if change == "strip":
            del queued[BINDING]
        elif change != "none":
            # Expiry allows a new quote without pretending the old send was undelivered.
            s.now = s.pending.ttl
            if change != "repeat":
                s.next_nonce = "f" * 32
            rows = deepcopy(s.example.receipts)
            rows[0] = s.issue()
            s.request[BINDING] = dual_bake_binding.seal(s.example.core, rank_receipts=rows)
            s.quote()
            successor = s.pending.current
            assert successor is not s.original and successor.quoted
            assert successor.render_id == s.original.render_id
            # Repeating a synthetic nonce gives equal wire values on distinct attempts.
            assert (successor.binding == s.original.binding) is (change == "repeat")
            if change == "redirect":
                queued[BINDING] = successor.binding
        _interrupt(s, call, stage)
    assert s.pending.active is None
    if change in ("none", "strip"):
        assert s.pending.current is None
        with pytest.raises(ArtifactBindingError):
            _consume(s)
        assert s.events == ["capture"]
    else:
        assert s.pending.current is successor
        _consume(s)
        assert s.events.count("exit") == 1 and s.pending.current is None


@pytest.mark.parametrize("stage", ["queue", "event"])
@pytest.mark.parametrize("already_active", [False, True])
def test_waiter_cannot_revoke_an_active_use(priced, stage, already_active):
    s = priced
    with ExitStack() as stack:
        if already_active:
            use = stack.enter_context(s.sample())
        call = stack.enter_context(closing(_sample(s.worker, deepcopy(s.request))))
        _wait(s, call)
        if not already_active:
            use = stack.enter_context(s.sample())
        with use.slot_load("cond"):
            assert s.pending.active is s.original
            _interrupt(s, call, stage)
            assert s.pending.current is s.pending.active is s.original
            use.check()
            s.publish("cond")
        with use.slot_load("uncond"):
            s.publish("uncond")
    assert s.pending.active is s.pending.current is None
    assert s.events.count("exit") == 1


class _UnreadableBinding(dict):
    def get(self, key, default=None):
        if key == BINDING:
            raise LookupError("no receipt available")
        return super().get(key, default)


@pytest.mark.parametrize("request_value", [None, [], _UnreadableBinding(model=False)])
def test_malformed_input_keeps_the_loader_error_and_cannot_select_a_receipt(priced, request_value):
    s = priced
    message = "sample model spec" if isinstance(request_value, dict) else "sample request"
    with closing(_sample(s.worker, request_value)) as call:
        with pytest.raises(TypeError, match=message + " must be a mapping"):
            call.send(None)
    assert not s.worker._gpu_lock.entered and s.pending.current is s.original
    _consume(s)
    assert s.events.count("exit") == 1
