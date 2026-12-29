"""A cancel, or another error, that stops a swap or a load after the store blocked the slot.

The slot must be empty afterwards, so that the next render loads fresh. Only a
drop that fails too may leave it blocked, and then the Worker must not answer
the cancel as a clean one, because the driver keeps the fleet on that answer.
"""
from __future__ import annotations

import asyncio
import gc
import sys
import threading
import weakref
from types import SimpleNamespace

import pytest

from dgx_monarch.actor import (
    cancellation,
    dual_bake_use,
    dual_open,
    failure,
    model_store,
    resident_ledger,
    slab_lifetime,
    stock_open,
    store_bake,
    store_fsdp,
    unbake,
)
from dgx_monarch.actor.sampling import RenderCancelledError
from dgx_monarch.actor.store_load_ownership import FreshLoadOwnership
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.mesh_safety import ArtifactBindingError
from test_dual_open import A, B, X, Y
from test_dual_open import dispatch as dispatch
from test_dual_open import files as files
from test_dual_open import stock as stock

# Where the stop lands: between two weight writes of the in-place bake, or in the last
# checks of a bake, a bare base's load, an ordinary load and a classic LoRA swap.
ROUTES = ("bake", "bake adoption", "bare load", "stock load", "hot swap")


@pytest.fixture
def render(stock, dispatch, monkeypatch):
    """Run one dual request through the Worker's endpoint, its failure cleanup and both slot loads."""
    worker = stock.worker
    # The cleanup's question to the GPU would make a CUDA context in this process.
    monkeypatch.setattr(failure, "_cuda_context_dead", lambda: False)

    @failure.cleanup_on_failure
    def body(self, request, _port, cancel_event):
        transitions = []
        with dual_bake_use.sample(self, request, request["_dgxm_artifact_sets"],
                                  cancel_event=cancel_event) as use:
            for slot, field in (("cond", "model"), ("uncond", "uncond_model")):
                spec = request[field]
                with use.slot_load(slot):
                    _, transition = store_fsdp.ensure(
                        self, spec["unet_name"], spec["options"], spec["loras"], slot=slot,
                        on_base_loaded=None, rescue_consent=None, sample_request=request)
                transitions.append(transition)
        return {"transitions": transitions}

    async def on_gpu(call, *args):
        return call(worker, *args)

    worker._cancel_lock, worker._pending_cancels, worker._active_cancel = threading.Lock(), {}, None
    worker._sample_impl, worker._on_gpu = body, on_gpu
    method = cancellation.CancellableSampleMixin.sample._method
    endpoint = getattr(method, "__wrapped__", method)

    async def call(request):
        worker._gpu_lock = asyncio.Lock()
        return await endpoint(worker, {**(request or dispatch()), "_dgxm_cancel_reply": True})

    return lambda request=None: asyncio.run(call(request))


def _stop_at(stock, monkeypatch, route, slot, stop):
    """Call ``stop`` once in ``slot``'s load, where ``route`` can no longer keep the resident."""
    if route == "hot swap":
        # A resident ComfyUI has placed, whose backup covers the new stack, swaps in place.
        stock.store.ensure(A, {}, stock.specs[0]["loras"])
        base = stock.store.current.base_patcher
        base.backup["w"] = object()
        base.model.model_loaded_weight_memory = 1
        stock.specs[0]["loras"][0]["strength"] = 0.25
    pending = [stop]

    def reached():
        if pending and dual_open.current().active == slot:
            pending.pop()()

    if route == "bake":
        apply = sys.modules["comfy"].sd.load_lora_for_models

        def two_keys(active, *args):
            active, clip = apply(active, *args)
            active.patches["v"] = active.patches["w"]
            return active, clip

        def write(active, key):
            stock_open.guard(bake=True)
            stock.written.append((dual_open.current().active, key))
            reached()

        monkeypatch.setattr(sys.modules["comfy"].sd, "load_lora_for_models", two_keys)
        monkeypatch.setattr(stock.store, "_bake_key", write)
    elif route in ("bake adoption", "hot swap"):
        publish = stock_open.publish

        def published(held, build):
            publish(held, build)
            if held.baked_in_place or route == "hot swap":
                reached()

        monkeypatch.setattr(stock_open, "publish", published)
    else:
        confirm = FreshLoadOwnership.disarm_and_confirm

        def confirmed(owner):
            confirm(owner)
            if dual_open.current().bare is (route == "bare load"):
                reached()

        monkeypatch.setattr(FreshLoadOwnership, "disarm_and_confirm", confirmed)


class _Weights:
    pass


def _watch_weights(stock, monkeypatch):
    """``watch`` marks the first slot's weights; ``held`` gets whether they still live as a drop collects."""
    marks, held = [], []

    def watch():
        weights = stock.store.current.base_patcher.model.weights = _Weights()
        marks.append(weakref.ref(weights))

    def collect():
        gc.collect()
        held.extend(mark() is not None for mark in marks)

    monkeypatch.setattr(resident_ledger, "collect_dropped", collect)
    return watch, held


def _cancel(stock):
    return lambda: stock.worker._active_cancel[1].set()


@pytest.mark.parametrize("route,slot", [*((route, "cond") for route in ROUTES),
                                        *((route, "uncond") for route in ROUTES[:-1])])
def test_a_cancel_leaves_the_slot_empty_and_the_next_render_loads_it(
        stock, files, render, monkeypatch, route, slot):
    store = stock.store
    stock.bake = route != "stock load"
    with monkeypatch.context() as patch:
        _stop_at(stock, patch, route, slot, _cancel(stock))
        assert render()["cancelled"] is True
    kept = int(slot == "uncond")
    if route == "bake":
        assert [key for held, key in stock.written if held == slot] == ["w"]
    assert not store._drop_failed and not slab_lifetime.cleanup_pending()
    assert store._stored(slot) is None and (store.current is not None) is bool(kept)
    assert len(files.aliases) == len(files.fds) == kept
    stock.loaded.clear()
    loads = "hot-swap" if stock.bake else "load"
    assert render() == {"transitions": ["reuse" if kept else loads, loads]}
    assert stock.loaded == ([] if kept else [A, X]) + [B, Y, Y]


@pytest.mark.parametrize("route", ROUTES)
def test_a_cancelled_slot_lets_go_of_the_model_before_the_drop_collects(stock, render, monkeypatch, route):
    """The next load is priced against what the drop returned, so no frame of the stop may hold it."""
    stock.bake = route != "stock load"
    watch, held = _watch_weights(stock, monkeypatch)

    def stop():
        watch()
        _cancel(stock)()

    _stop_at(stock, monkeypatch, route, "cond", stop)
    assert render()["cancelled"] is True
    assert held == [False]


@pytest.mark.parametrize("stage", ["stack read", "restore"])
def test_a_failed_lazy_swap_lets_go_of_the_model_when_its_error_links_another(
        stock, files, monkeypatch, stage):
    """The linked error's frames keep their callers alive, and those hold the model until they are cleared."""
    store = stock.store
    store.lora_low_rss = True  # this mode opens each file by its own name
    monkeypatch.setattr(files, "consume", str)
    store.ensure(A, {}, None)
    watch, held = _watch_weights(stock, monkeypatch)
    watch()
    refused = ValueError("damaged file")

    def damaged(*_args, **_kwargs):
        try:
            raise OSError("read failed")
        except OSError as read:
            raise refused from read

    comfy = sys.modules["comfy"]
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: None, raising=False)
    monkeypatch.setattr(model_store, "_merge_and_free", lambda *_args, **_kwargs: None)
    stack = stock.specs[0]["loras"]
    if stage == "stack read":
        monkeypatch.setattr(comfy.utils, "load_torch_file", damaged)
        with pytest.raises(ValueError) as caught:  # the fresh load reads the same file
            store.ensure(A, {}, stack)
        assert caught.value is refused and store.current is None
    else:
        store.current.unbake = SimpleNamespace(mapped={}, quant={}, resident={})
        monkeypatch.setattr(unbake, "restore_pristine", damaged)
        assert store.ensure(A, {}, stack)[1] == "load"
    assert held == [False] and stock.loaded.count(A) == 2
    assert not store._drop_failed and not slab_lifetime.cleanup_pending()


@pytest.mark.parametrize("route", ROUTES)
def test_a_cancel_whose_drop_fails_keeps_the_slot_blocked_and_is_not_a_clean_reply(
        stock, render, monkeypatch, route):
    stock.bake = route != "stock load"

    def busy(*_args):
        raise OSError("detach failed")

    def stop():
        monkeypatch.setattr(resident_ledger, "unload_dropped", busy)
        _cancel(stock)()

    _stop_at(stock, monkeypatch, route, "cond", stop)
    with pytest.raises(RenderCancelledError) as caught:
        render()
    assert caught.value._dgxm_unsafe_cancel_cleanup is True
    assert any("detach failed" in note for note in caught.value.__notes__)
    assert stock.store._drop_failed == {"cond"} and stock.store.current is not None
    with pytest.raises(RuntimeError, match="previous unload failed"):
        stock.store.ensure(A, {}, None)


def test_a_cancel_whose_load_cleanup_fails_is_not_a_clean_reply(stock, render, monkeypatch):
    """A load stopped before it reached the slot can leave the store blocked too."""
    def busy():
        raise OSError("unload failed")

    def cancel_during_read(name):
        monkeypatch.setattr(sys.modules["comfy"].model_management, "unload_all_models", busy)
        _cancel(stock)()

    stock.mutate = cancel_during_read
    with pytest.raises(RenderCancelledError) as caught:
        render()
    assert caught.value._dgxm_unsafe_cancel_cleanup is True
    assert stock.loaded == [A] and stock.store.current is None
    assert stock.store._drop_failed == {"cond"} and slab_lifetime.cleanup_pending()


def test_a_cancel_beside_an_unfinished_cleanup_is_not_a_clean_reply(stock, render, monkeypatch):
    """Cleanup an earlier load left pending refuses every load, though no slot is marked."""
    def leave_pending():
        slab_lifetime.prepublish_resource(object())
        _cancel(stock)()

    _stop_at(stock, monkeypatch, "bake", "cond", leave_pending)
    with pytest.raises(RenderCancelledError) as caught:
        render()
    assert caught.value._dgxm_unsafe_cancel_cleanup is True
    assert not stock.store._drop_failed and slab_lifetime.cleanup_pending()


def test_a_typed_refusal_after_the_bake_began_is_raised_and_empties_the_slot(stock, monkeypatch):
    """One model alone has no dual scope, and its refusal must not turn into a fresh load."""
    store = stock.store
    store.ensure(A, {}, None)
    refused = UnsupportedModelError("this stack cannot be baked")

    def refuse(*_args):
        raise refused

    monkeypatch.setattr(store, "_lazy_swap", refuse)
    stack = stock.specs[0]["loras"]
    base_key, _ = store.make_keys(A, {}, stack, "bf16")
    with pytest.raises(UnsupportedModelError) as caught:
        store_bake.lazy_swap_transition(
            store, "cond", A, stack, base_key, model_store.request_artifact_identity(A, stack),
            request_artifact_identity=model_store.request_artifact_identity, logger=model_store.log)
    assert caught.value is refused
    assert not store._drop_failed and store.current is None
    assert store.ensure(A, {}, stack)[1] == "load"


@pytest.mark.parametrize("slot", ["cond", "uncond"])
def test_an_ordinary_error_stops_a_dual_render_that_bakes_under_a_receipt(stock, render, monkeypatch, slot):
    """The receipt covers one priced pair of loads, so the slot is loaded again by the next request."""
    refused = OSError("read failed")

    def fail():
        raise refused

    with monkeypatch.context() as patch:
        _stop_at(stock, patch, "bake", slot, fail)
        with pytest.raises(OSError) as caught:
            render()
    assert caught.value is refused
    assert not stock.store._drop_failed and stock.store._stored(slot) is None
    assert render() == {"transitions": ["reuse" if slot == "uncond" else "hot-swap", "hot-swap"]}


@pytest.mark.parametrize("slot", ["cond", "uncond"])
def test_an_ordinary_error_in_a_low_rss_dual_render_loads_fresh_in_the_same_request(
        stock, files, render, monkeypatch, slot):
    """This mode has no receipt, so each model falls back alone, as a single one does."""
    store = stock.store
    store.lora_low_rss = True  # this mode opens each file by its own name
    monkeypatch.setattr(files, "consume", str)
    monkeypatch.setattr(sys.modules["comfy"].model_management, "get_torch_device", lambda: None, raising=False)
    monkeypatch.setattr(model_store, "_merge_and_free", lambda *_args, **_kwargs: unbake.UnbakeRecord(
        path=A, file_size=1, file_mtime_ns=1, resident={"w": object()}))
    failed = []

    def restore(model, _record, after_key=None):
        assert dual_open.current() is None
        if model is broken:
            failed.append(slot)
            raise unbake.UnbakeError("read failed")

    monkeypatch.setattr(unbake, "restore_pristine", restore)

    def request():
        return {"model": stock.specs[0], "uncond_model": stock.specs[1],
                "_dgxm_artifact_sets": stock.artifacts, "_dgxm_render_id": "render"}

    broken = None
    assert render(request()) == {"transitions": ["load", "load"]}
    broken = store._stored(slot).base_patcher.model
    for spec in stock.specs:
        spec["loras"][0]["strength"] = 0.25
    assert render(request()) == {"transitions": [
        "load" if slot == held else "hot-swap" for held in ("cond", "uncond")]}
    assert failed == [slot] and store._stored(slot).base_patcher.model is not broken
    assert not store._drop_failed and not slab_lifetime.cleanup_pending()


def test_a_cancel_after_the_bake_began_empties_the_slot_though_nothing_is_written(stock, render, monkeypatch):
    """The bake begins where the checked reader is given up. The model cannot be kept from there on."""
    revoke = stock_open.revoke

    def revoked(stored):
        revoke(stored)
        _cancel(stock)()

    with monkeypatch.context() as patch:
        patch.setattr(stock_open, "revoke", revoked)
        assert render()["cancelled"] is True
    assert not stock.written and stock.store.current is None and not stock.store._drop_failed
    assert render() == {"transitions": ["hot-swap", "hot-swap"]}


def test_a_cancel_before_the_bake_begins_keeps_the_resident(stock, render, monkeypatch):
    """Nothing is written yet, so the loaded base stays and the next render bakes into it."""
    build = stock.store._build_active

    def cancelled_build(*args):
        active = build(*args)
        if stock.store.current is not None and stock.store._drop_failed:
            _cancel(stock)()
        return active

    with monkeypatch.context() as patch:
        patch.setattr(stock.store, "_build_active", cancelled_build)
        assert render()["cancelled"] is True
    held = stock.store.current
    assert held is not None and not held.stock_pin.revoked and not stock.written
    assert not stock.store._drop_failed and stock.loaded == [A, X]
    assert render() == {"transitions": ["hot-swap", "hot-swap"]}
    assert stock.store.current is held and stock.loaded == [A, X, X, B, Y, Y]


@pytest.mark.parametrize("route", ["hot swap", "stock load"])
def test_a_file_changed_in_the_last_checks_empties_the_slot(stock, files, render, monkeypatch, route):
    """The refusal names the file. The next request must not meet an unload that nobody tried."""
    stock.bake = False

    def replaced():
        files.names[X].st_ctime_ns += 1

    with monkeypatch.context() as patch:
        _stop_at(stock, patch, route, "cond", replaced)
        with pytest.raises(ArtifactBindingError):
            render()
    assert not stock.store._drop_failed and stock.store.current is None
    assert not files.aliases and not files.fds
    assert stock.store.ensure(A, {}, stock.specs[0]["loras"])[1] == "load"


def test_a_failed_global_unload_in_a_hot_swap_marks_the_other_slot(stock, monkeypatch):
    """The swap's own unload may have moved the other model before it failed, and only the swap knows."""
    store = stock.store
    for index, slot in enumerate(("cond", "uncond")):
        spec = stock.specs[index]
        store.ensure(spec["unet_name"], {}, spec["loras"], slot=slot)
    store.current.base_patcher.backup["w"] = object()
    store.current.quant_kind = "fp8"

    watch, held = _watch_weights(stock, monkeypatch)

    def failed(active):
        watch()
        raise OSError("unload failed")

    monkeypatch.setattr(store, "_invalidate_gpu_weights", failed)
    with pytest.raises(OSError, match="unload failed"):
        store.ensure(A, {}, [{"name": X, "strength": 0.25}])
    assert store.current is None and store.uncond is not None and not store._drop_failed
    assert store._gpu_evicted == {"uncond"}
    assert held == [False]  # the error's own frames held the model until the drop cleared them
