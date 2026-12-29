"""actor/failure.cleanup_on_failure (DESIGN.md section 5.2): a decorated failure
runs store.cleanup_active(), drops the locals of the failed calls, then runs
gc.collect() and last soft_empty_cache. An ordinary
cleanup failure never masks the original error; a cancellation, in the body or
in cleanup, wins with exact identity. comfy.model_management is a ModuleType
stub in sys.modules (no real comfy in unit tests)."""
from __future__ import annotations

import gc
import sys
import traceback
import types
import weakref

import pytest
import torch

from dgx_monarch.actor import failure, slab_lifetime, worker_lifecycle
from dgx_monarch.actor.failure import cleanup_on_failure
from slab_lifetime_helpers import reset_slab_lifetime


class _OriginalFailure(Exception):
    pass


@pytest.fixture(autouse=True)
def _no_gpu_probe(monkeypatch):
    """A failure asks the GPU whether its context still works, which would make one in this process."""
    monkeypatch.setattr(failure, "_cuda_context_dead", lambda: False)


def _install_fake_comfy_model_management(monkeypatch, soft_empty_cache):
    comfy = types.ModuleType("comfy")
    mm = types.ModuleType("comfy.model_management")
    mm.soft_empty_cache = soft_empty_cache
    comfy.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)


def test_cleanup_runs_full_sequence_and_reraises_original_exception(monkeypatch):
    calls = []
    _install_fake_comfy_model_management(
        monkeypatch, soft_empty_cache=lambda: calls.append("soft_empty_cache"))
    monkeypatch.setattr("dgx_monarch.actor.failure.gc.collect", lambda: calls.append("gc.collect"))

    class Worker:
        def __init__(self):
            self.store = types.SimpleNamespace(
                cleanup_active=lambda: calls.append("cleanup_active"))

        @cleanup_on_failure
        def boom(self):
            raise _OriginalFailure("original failure")

    with pytest.raises(_OriginalFailure, match="original failure"):
        Worker().boom()
    assert calls == ["cleanup_active", "gc.collect", "soft_empty_cache"]


def test_cleanup_store_failure_does_not_mask_original_exception(monkeypatch):
    calls = []
    _install_fake_comfy_model_management(
        monkeypatch, soft_empty_cache=lambda: calls.append("soft_empty_cache"))
    monkeypatch.setattr("dgx_monarch.actor.failure.gc.collect", lambda: calls.append("gc.collect"))

    def _wedged_cleanup():
        raise RuntimeError("store wedged mid-cleanup")

    class Worker:
        def __init__(self):
            self.store = types.SimpleNamespace(cleanup_active=_wedged_cleanup)

        @cleanup_on_failure
        def boom(self):
            raise _OriginalFailure("original failure")

    with pytest.raises(_OriginalFailure, match="original failure"):
        Worker().boom()
    # gc.collect still runs after the failed cleanup; soft_empty_cache never does.
    assert calls == ["gc.collect"]


def test_cleanup_soft_empty_cache_failure_does_not_mask_original_exception(monkeypatch):
    calls = []

    def _wedged_soft_empty_cache():
        calls.append("soft_empty_cache")
        raise RuntimeError("cuda allocator wedged")

    _install_fake_comfy_model_management(monkeypatch, soft_empty_cache=_wedged_soft_empty_cache)
    monkeypatch.setattr("dgx_monarch.actor.failure.gc.collect", lambda: calls.append("gc.collect"))

    class Worker:
        def __init__(self):
            self.store = types.SimpleNamespace(
                cleanup_active=lambda: calls.append("cleanup_active"))

        @cleanup_on_failure
        def boom(self):
            raise _OriginalFailure("original failure")

    with pytest.raises(_OriginalFailure, match="original failure"):
        Worker().boom()
    assert calls == ["cleanup_active", "gc.collect", "soft_empty_cache"]


def test_cleanup_skipped_gracefully_when_worker_has_no_store(monkeypatch):
    calls = []
    _install_fake_comfy_model_management(
        monkeypatch, soft_empty_cache=lambda: calls.append("soft_empty_cache"))
    monkeypatch.setattr("dgx_monarch.actor.failure.gc.collect", lambda: calls.append("gc.collect"))

    class Worker:
        @cleanup_on_failure
        def boom(self):
            raise _OriginalFailure("original failure")

    with pytest.raises(_OriginalFailure, match="original failure"):
        Worker().boom()
    assert calls == ["gc.collect", "soft_empty_cache"]


def test_the_failed_steps_tensors_are_gone_before_the_pool_is_emptied(monkeypatch):
    """The traceback holds every frame of the failed call, and a chained error's frames too."""
    alive, at_flush = [], []
    _install_fake_comfy_model_management(
        monkeypatch, soft_empty_cache=lambda: at_flush.append([ref() is not None for ref in alive]))

    def block():
        hidden = torch.ones(8)
        holder = {"hidden": hidden}
        holder["self"] = holder  # only a collection frees this one
        alive.append(weakref.ref(hidden))
        raise _OriginalFailure("out of memory in a block")

    def forward():
        rows = torch.ones(8)
        alive.append(weakref.ref(rows))
        try:
            block()
        except _OriginalFailure as inner:
            raise RuntimeError("the step failed") from inner

    class Worker:
        @cleanup_on_failure
        def sample(self):
            latent = torch.ones(8)
            alive.append(weakref.ref(latent))
            forward()

    with pytest.raises(RuntimeError, match="the step failed") as caught:
        Worker().sample()
    assert at_flush == [[False] * 3]
    told = "".join(traceback.format_exception(caught.value))
    assert "out of memory in a block" in told and "in forward" in told and "in block" in told


def _clear(level):
    worker = types.SimpleNamespace(
        _setup_key=("topology",), store=types.SimpleNamespace(unload_all=lambda: None), status_snapshot=dict)
    worker_lifecycle.clear_cache(worker, level, lambda _worker: None)


@pytest.mark.parametrize("empty", [
    lambda: _clear("pool"), lambda: _clear("soft"), lambda: _clear("hard"),
    slab_lifetime.release_after_explicit_unload,
    lambda: slab_lifetime.cleanup_failed_load(None, _OriginalFailure("a load failed"), "a test"),
], ids=["clear_pool", "clear_soft", "clear_hard", "unload", "failed_load"])
def test_what_only_a_collection_frees_is_gone_before_the_pool_is_emptied(monkeypatch, empty):
    """The other order leaves that memory in the pool, for the next load to miss."""
    reset_slab_lifetime(monkeypatch)
    monkeypatch.setattr(slab_lifetime, "_FAILED_LOAD_CLEANUP_POISONED", True)  # an unload does something only then
    at_flush = []
    hidden = torch.ones(8)
    ref = weakref.ref(hidden)
    _install_fake_comfy_model_management(monkeypatch, soft_empty_cache=lambda: at_flush.append(ref() is not None))
    sys.modules["comfy.model_management"].unload_all_models = lambda: None
    holder = {"hidden": hidden}
    holder["self"] = holder
    gc.disable()  # a collection of Python's own in between would hide the order
    try:
        del hidden, holder
        empty()
    finally:
        gc.enable()
    assert at_flush == [False]


def test_success_path_never_touches_cleanup(monkeypatch):
    calls = []
    _install_fake_comfy_model_management(
        monkeypatch, soft_empty_cache=lambda: calls.append("soft_empty_cache"))
    monkeypatch.setattr("dgx_monarch.actor.failure.gc.collect", lambda: calls.append("gc.collect"))

    class Worker:
        def __init__(self):
            self.store = types.SimpleNamespace(
                cleanup_active=lambda: calls.append("cleanup_active"))

        @cleanup_on_failure
        def fine(self):
            return "ok"

    assert Worker().fine() == "ok"
    assert calls == []


def test_body_cancellation_still_runs_cleanup_and_remains_exact(monkeypatch):
    calls = []
    primary = KeyboardInterrupt("endpoint cancelled")
    _install_fake_comfy_model_management(
        monkeypatch, soft_empty_cache=lambda: calls.append("soft_empty_cache"))
    monkeypatch.setattr(
        "dgx_monarch.actor.failure.gc.collect",
        lambda: calls.append("gc.collect"),
    )

    class Worker:
        store = types.SimpleNamespace(
            cleanup_active=lambda: calls.append("cleanup_active"))

        @cleanup_on_failure
        def boom(self):
            raise primary

    with pytest.raises(KeyboardInterrupt) as caught:
        Worker().boom()

    assert caught.value is primary
    assert calls == ["cleanup_active", "gc.collect", "soft_empty_cache"]


def test_cleanup_cancellation_outranks_ordinary_body_failure(monkeypatch):
    calls = []
    primary = RuntimeError("endpoint failed")
    cancellation = KeyboardInterrupt("cleanup cancelled")
    _install_fake_comfy_model_management(
        monkeypatch, soft_empty_cache=lambda: calls.append("soft_empty_cache"))
    monkeypatch.setattr(
        "dgx_monarch.actor.failure.gc.collect",
        lambda: calls.append("gc.collect"),
    )

    def cancel_cleanup():
        calls.append("cleanup_active")
        raise cancellation

    class Worker:
        store = types.SimpleNamespace(cleanup_active=cancel_cleanup)

        @cleanup_on_failure
        def boom(self):
            raise primary

    with pytest.raises(KeyboardInterrupt) as caught:
        Worker().boom()

    assert caught.value is cancellation
    assert caught.value.__cause__ is primary
    assert calls == ["cleanup_active", "gc.collect"]


def test_ordinary_gc_failure_remains_secondary_to_body_failure(monkeypatch):
    primary = ValueError("endpoint failed")
    gc_error = RuntimeError("gc failed")
    _install_fake_comfy_model_management(monkeypatch, soft_empty_cache=lambda: None)
    monkeypatch.setattr(
        "dgx_monarch.actor.failure.gc.collect",
        lambda: (_ for _ in ()).throw(gc_error),
    )

    class Worker:
        store = types.SimpleNamespace(cleanup_active=lambda: None)

        @cleanup_on_failure
        def boom(self):
            raise primary

    with pytest.raises(ValueError) as caught:
        Worker().boom()

    assert caught.value is primary
    assert caught.value.__cause__ is gc_error


def test_reused_cancellation_never_becomes_its_own_cause(monkeypatch):
    shared = KeyboardInterrupt("shared cancellation")
    _install_fake_comfy_model_management(monkeypatch, soft_empty_cache=lambda: None)
    monkeypatch.setattr("dgx_monarch.actor.failure.gc.collect", lambda: None)

    class Worker:
        store = types.SimpleNamespace(
            cleanup_active=lambda: (_ for _ in ()).throw(shared))

        @cleanup_on_failure
        def boom(self):
            raise shared

    with pytest.raises(KeyboardInterrupt) as caught:
        Worker().boom()

    assert caught.value is shared
    assert caught.value.__cause__ is not shared
