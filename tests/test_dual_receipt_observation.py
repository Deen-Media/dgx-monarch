"""Keep the exact reply a reader observed, even if its producer reuses the object."""
from asyncio import CancelledError
from types import SimpleNamespace

import pytest

import test_dual_bake_dispatch as rig
import test_dual_bake_dispatch_order as order
from dgx_monarch import quote_wait
from dgx_monarch.delivery_faults import WorkerDeliveryError
from dgx_monarch.mesh_safety import ArtifactBindingError


def _case(monkeypatch):
    state = rig._case(monkeypatch, reverse=False)
    select = state.handle.workers.slice
    state.returned = []

    def capture(*, gpus):
        actor = select(gpus=gpus)
        if gpus == 0:
            send = actor.dual_bake_prequote.call_one

            def prequote(core):
                future = send(core)
                read = future.get

                def get(*, timeout):
                    reply = read(timeout=timeout)
                    state.returned.append(reply)
                    return reply

                future.get = get
                return future

            actor.dual_bake_prequote.call_one = prequote
        return actor

    state.handle.workers.slice = capture
    return state


def _refused(state):
    rig._unsent(state)
    assert not state.prices
    assert [(phase, rank) for phase, rank, *_ in state.reads] == [("receipt", 0), ("receipt", 1)]
    assert len(state.returned) == 1


@pytest.mark.parametrize("same_batch", [False, True])
@pytest.mark.parametrize("change", ["nonce", "nested", "repair"])
def test_peer_interrupt_only_retires_the_receipt_as_observed(monkeypatch, same_batch, change):
    state = _case(monkeypatch)
    if same_batch:
        # Publish both events before the collector can see either.
        pause = quote_wait._Batch._pause

        def together(batch, seconds):
            pause(batch, seconds)
            pause(batch, min(seconds, rig.END - state.clock.now))

        monkeypatch.setattr(quote_wait._Batch, "_pause", together)
    if change == "repair":
        state.receipts[0]["rank"] = False
    fault = CancelledError() if same_batch else WorkerDeliveryError("peer unavailable")

    def interrupt():
        first, = state.returned
        if change == "nonce":
            first["nonce"] = "f" * 32
        elif change == "nested":
            first["slots"].reverse()
        else:
            first["rank"] = 0
        raise fault

    state.mutation = ("receipt-read-1", interrupt)
    with pytest.raises(type(fault)) as caught:
        state.dispatch()
    assert caught.value is fault and state.clock.now < rig.END
    _refused(state)
    if change == "repair":
        order._released(state)
    else:
        order._released(state, 0)


@pytest.mark.parametrize("mutate", [False, True])
def test_malformed_later_peer_leaves_first_exact_receipt(monkeypatch, mutate):
    state = _case(monkeypatch)
    state.receipts[1]["local_identity"] = object()
    if mutate:
        state.mutation = ("receipt-read-1", lambda: state.returned[0].clear())
    with pytest.raises(ArtifactBindingError):
        state.dispatch()
    _refused(state)
    assert state.clock.now < rig.END
    order._released(state, 0)


def test_peer_mutation_cannot_extend_an_exhausted_budget(monkeypatch):
    state = _case(monkeypatch)
    fault = CancelledError()

    def interrupt():
        state.returned[0]["nonce"] = "f" * 32
        state.clock.now = rig.END
        raise fault

    state.mutation = ("receipt-read-1", interrupt)
    with pytest.raises(CancelledError) as caught:
        state.dispatch()
    assert caught.value is fault and state.clock.now == rig.END
    _refused(state)
    order._released(state)


def test_lost_sample_return_cannot_retire_even_an_unchanged_peer(monkeypatch):
    state = _case(monkeypatch)
    fault = RuntimeError("lost sample return")

    def lose_return():
        state.returned[0].clear()
        raise fault

    state.mutation = ("sample", lose_return)
    with pytest.raises(RuntimeError) as caught:
        state.dispatch()
    assert caught.value is fault and state.returned == [{}]
    assert len(state.samples) == len(state.prices) == 1
    assert not state.handle.sample_leases and state.handle.abandoned_sample_leases == {3: 1}
    rig._bounds(state)
    order._released(state)


def test_ordinary_observation_keeps_an_opaque_reply(monkeypatch):
    state = _case(monkeypatch)
    opaque = object()
    calls = []

    def get(*, timeout):
        calls.append(timeout)
        return opaque

    answers = quote_wait.observe(state.handle, {0: SimpleNamespace(get=get)}, [], started=rig.START,
                                 cutoff=rig.END, current=lambda: True)
    assert calls == [rig.END - rig.START]
    assert answers[0].reply is opaque and answers[0].failure is None
    assert state.clock.now == rig.START and not state.sent
    order._released(state)
