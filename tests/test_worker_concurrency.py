"""The concurrent-endpoint contract (F1, docs/DESIGN.md section 5.2): every
GPUWorker endpoint is async.

torchmonarch refuses an actor that mixes sync and async endpoints:
`ActorMesh.__init__` raises ValueError at spawn (monarch/_src/actor/actor_mesh.py,
torchmonarch 0.6.0). These tests repeat that check, so a missed conversion
fails in pytest, not at cluster bring-up.
"""
import asyncio
import inspect
import sys
import threading
import types
from types import SimpleNamespace

import pytest
from monarch._src.actor.endpoint import EndpointProperty

from dgx_monarch.actor.worker import GPUWorker


def _body(prop):
    """The user-written endpoint body.

    @concurrent_endpoint, on every long-running GPUWorker endpoint, wraps the
    method in an explicit-response-port wrapper and keeps the original under
    __wrapped__ (functools.wraps). These tests exercise the body (locking,
    ordering, validation), which the wrapper calls unchanged;
    tests/test_dispatch_contract.py covers the wrapper's dispatch end to end.
    """
    method = prop._method
    return getattr(method, "__wrapped__", method)


def _endpoints():
    out = []
    for name in dir(GPUWorker):
        attr = getattr(GPUWorker, name, None)
        if isinstance(attr, EndpointProperty):
            out.append((name, getattr(attr._method, "__wrapped__", attr._method)))
    return out


def test_worker_exposes_endpoints():
    names = {n for n, _ in _endpoints()}
    # The driver's whole call surface: one that disappears, or a new one, fails here.
    assert names == {
        "ack_latent_handoff", "apply_worker_args", "artifact_identity", "cancel_sample",
        "capacity_quote", "clear_vram", "compute_sigmas", "dual_bake_prequote",
        "dual_bake_release", "gate_fsdp_reload_cycle", "gate_swap_cycle", "load_model",
        "load_uncond_model", "provenance_baseline", "renew_client_lease", "sample", "setup",
        "status", "teardown_group", "unload", "vae_decode",
    }


def test_all_endpoints_are_async():
    sync = [n for n, m in _endpoints() if not inspect.iscoroutinefunction(m)]
    assert not sync, (
        f"these endpoints are still sync; the sync/async mixing ban will "
        f"reject GPUWorker at spawn: {sync}"
    )


def test_blocking_impls_stay_sync():
    # The _impl bodies run on the GPU executor thread through run_in_executor,
    # which cannot await a coroutine, so they must stay plain functions.
    for name in ("_setup_impl", "_sample_impl", "_load_model_impl",
                 "_compute_sigmas_impl", "_provenance_baseline_impl",
                 "_clear_vram_impl", "_teardown_group_impl"):
        fn = getattr(GPUWorker, name)
        assert not inspect.iscoroutinefunction(fn), f"{name} must be a plain sync def"


def test_queued_render_consumes_prior_cancellation():
    worker = GPUWorker.__new__(GPUWorker)
    worker.rank = 0
    worker._gpu_lock = asyncio.Lock()
    worker._cancel_lock = threading.Lock()
    worker._active_cancel = None
    worker._pending_cancels = {}

    async def on_gpu(fn, *args):
        return fn(*args)

    worker._on_gpu = on_gpu
    worker._sample_impl = lambda request, port, event: event.is_set()

    async def exercise():
        result = await _body(GPUWorker.cancel_sample)(worker, "queued-id")
        assert result["cancelled"] is True
        # A cancel recorded before the sample starts, as for a render queued
        # on _gpu_lock, must reach that sample.
        assert await _body(GPUWorker.sample)(
            worker, {
                "_dgxm_render_id": "queued-id",
                "model": {"unet_name": "model.safetensors"},
            }) is True
        assert "queued-id" not in worker._pending_cancels

    asyncio.run(exercise())


@pytest.mark.parametrize(("endpoint_name", "args", "error", "match"), [
    (
        "load_model",
        ("model.safetensors", {"weight_dtype": "invalid"}),
        ValueError,
        "weight_dtype",
    ),
    (
        "load_uncond_model",
        ("model.safetensors", {"weight_dtype": "invalid"}),
        ValueError,
        "weight_dtype",
    ),
    (
        "gate_swap_cycle",
        ("model.safetensors", {"weight_dtype": "invalid"}),
        ValueError,
        "weight_dtype",
    ),
    (
        "gate_fsdp_reload_cycle",
        ("model.safetensors", {"weight_dtype": "invalid"}),
        ValueError,
        "weight_dtype",
    ),
    ("sample", ({
        "model": {
            "unet_name": "model.safetensors",
            "options": {"weight_dtype": "invalid"},
        },
    },), ValueError, "weight_dtype"),
    ("sample", ({
        "model": {"unet_name": "model.safetensors"},
        "uncond_model": {
            "unet_name": "uncond.safetensors",
            "options": {"weight_dtype": "invalid"},
        },
    },), ValueError, "weight_dtype"),
    *[
        (
            "sample",
            ({
                "model": {"unet_name": "model.safetensors"},
                "uncond_model": uncond_spec,
            },),
            TypeError,
            "sample uncond_model spec must be a mapping",
        )
        for uncond_spec in (0, False, [])
    ],
    ("compute_sigmas", ({
        "unet_name": "model.safetensors",
        "options": {"weight_dtype": "invalid"},
    }, "normal", 1), ValueError, "weight_dtype"),
])
def test_invalid_loader_input_refuses_before_gpu_dispatch_or_failure_cleanup(
    monkeypatch,
    endpoint_name,
    args,
    error,
    match,
):
    worker = GPUWorker.__new__(GPUWorker)
    worker._gpu_lock = asyncio.Lock()
    worker._cancel_lock = threading.Lock()
    worker._active_cancel = None
    worker._pending_cancels = {}
    resident = object()
    effects = []
    worker.store = SimpleNamespace(
        current=resident,
        cleanup_active=lambda: effects.append("cleanup_active"),
    )
    for name in (
        "_load_model_impl",
        "_load_uncond_model_impl",
        "_gate_swap_cycle_impl",
        "_gate_fsdp_reload_cycle_impl",
        "_sample_impl",
        "_compute_sigmas_impl",
    ):
        setattr(worker, name, lambda *_args: effects.append("impl"))

    async def on_gpu(*_args):
        effects.append("gpu_dispatch")

    worker._on_gpu = on_gpu
    comfy = types.ModuleType("comfy")
    mm = types.ModuleType("comfy.model_management")
    mm.soft_empty_cache = lambda: effects.append("soft_empty_cache")
    comfy.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)

    async def exercise():
        endpoint = _body(getattr(GPUWorker, endpoint_name))
        with pytest.raises(error, match=match):
            await endpoint(worker, *args)

    asyncio.run(exercise())

    assert effects == []
    assert worker.store.current is resident


def test_only_the_short_lock_free_endpoints_are_plain():
    """A plain endpoint holds the actor's loop until it returns, which is the loop that
    cancellation and the lease heartbeat need. The tests below call the unwrapped bodies,
    so the decorator itself is checked here."""
    plain = {name for name in dir(GPUWorker)
             if isinstance(prop := getattr(GPUWorker, name, None), EndpointProperty)
             and not prop._explicit_response_port}
    assert plain == {"renew_client_lease", "cancel_sample", "ack_latent_handoff"}


def _slow_read_worker():
    """A bare worker for the three slow lock-free reads, cancellable like the real one."""
    worker = GPUWorker.__new__(GPUWorker)
    worker.rank = 0
    worker._setup_key = None
    worker._gpu_lock = asyncio.Lock()
    worker._init_cancellation()
    return worker


@pytest.mark.parametrize("endpoint_name", ["artifact_identity", "capacity_quote", "status"])
def test_a_slow_read_never_holds_the_actor_loop(monkeypatch, endpoint_name):
    """While the read waits on its disk or nvidia-smi, cancel still lands on the loop.

    The read waits for the test to release it, bounded; held on the loop it
    would time out first and finish ahead of the cancel.
    """
    from dgx_monarch.actor import store_identity, worker_capacity, worker_status

    worker = _slow_read_worker()
    release = threading.Event()
    order: list[str] = []

    def slow(*_args, **_kwargs):
        release.wait(timeout=5)
        order.append(endpoint_name)
        return {"read": threading.current_thread().name}

    monkeypatch.setattr(store_identity, "identity_reply", slow)
    monkeypatch.setattr(worker_capacity, "quote", slow)
    monkeypatch.setattr(worker_status, "status_impl", slow)
    args = {"artifact_identity": ([{"unet_name": "model.sft"}],), "capacity_quote": ({},),
            "status": ()}[endpoint_name]

    async def exercise():
        read = asyncio.create_task(_body(getattr(GPUWorker, endpoint_name))(worker, *args))
        await asyncio.sleep(0)
        cancelled = await asyncio.wait_for(_body(GPUWorker.cancel_sample)(worker, "r1"), timeout=2)
        assert cancelled["cancelled"] is True
        order.append("cancel")
        release.set()
        return await asyncio.wait_for(read, timeout=5)

    reply = asyncio.run(exercise())
    assert order == ["cancel", endpoint_name]
    assert reply["read"].startswith("dgxm-io")


@pytest.mark.parametrize("endpoint_name", ["artifact_identity", "capacity_quote", "status"])
def test_a_stuck_read_answers_unknown_after_its_limit(monkeypatch, endpoint_name):
    """Status and the identity raise the typed stall; the quote, which never raises, answers no rows.

    No rows, never a no-claim row: the driver admits a no-claim row and refuses a rank
    that could not answer (tests/test_worker_io.py drives the reply through the driver).
    """
    from dgx_monarch import capacity_agreement
    from dgx_monarch.actor import store_identity, worker_capacity, worker_io, worker_status

    worker = _slow_read_worker()
    release = threading.Event()

    def stuck(*_args, **_kwargs):
        release.wait(timeout=20)
        return {"guessed": True}

    monkeypatch.setattr(store_identity, "identity_reply", stuck)
    monkeypatch.setattr(worker_capacity, "quote", stuck)
    monkeypatch.setattr(worker_status, "status_impl", stuck)
    for name in ("IDENTITY", "QUOTE", "STATUS"):
        monkeypatch.setattr(worker_io, name, worker_io.Limit(getattr(worker_io, name).what, 0.2))
    args = {"artifact_identity": ([{"unet_name": "model.sft"}],),
            "capacity_quote": ({"specs": [{"slot": "cond"}, {"slot": "uncond"}]},), "status": ()}[endpoint_name]
    try:
        if endpoint_name == "capacity_quote":
            reply = asyncio.run(_body(GPUWorker.capacity_quote)(worker, *args))
            assert reply["quotes"] == [] and "guessed" not in reply
            assert reply["stalled"]["held_by"] == "the capacity quote"
            answer = capacity_agreement._answer_from(0, reply, 0.2)
            assert answer.silent.startswith("could not price the load: the capacity quote has held its I/O thread")
        else:
            with pytest.raises(worker_io.IoThreadStalled, match="the answer is unknown"):
                asyncio.run(_body(getattr(GPUWorker, endpoint_name))(worker, *args))
    finally:
        release.set()


def test_status_reads_the_device_figures_on_the_loop_before_its_first_await(monkeypatch):
    """The allocator figures stay on the loop thread (worker_status.device_figures says why)."""
    from dgx_monarch.actor import worker_status

    worker = _slow_read_worker()
    worker._setup_key = ("set",)
    threads: dict[str, str] = {}

    def figures():
        threads["figures"] = threading.current_thread().name
        return {"free_gib": 1.0}

    def rest(_worker, vram):
        threads["rest"] = threading.current_thread().name
        return {"vram": vram}

    monkeypatch.setattr(worker_status, "_read_device_figures", figures)
    monkeypatch.setattr(worker_status, "status_impl", rest)
    reply = asyncio.run(_body(GPUWorker.status)(worker))
    assert reply == {"vram": {"vram": {"free_gib": 1.0}}}
    assert threads["figures"] == threading.main_thread().name
    assert threads["rest"].startswith("dgxm-io")


def test_provenance_baseline_orders_after_gpu_work_while_status_stays_concurrent(monkeypatch):
    from dgx_monarch.actor import worker_status

    worker = GPUWorker.__new__(GPUWorker)
    worker._gpu_lock = asyncio.Lock()
    worker._setup_key = None
    entered = asyncio.Event()
    release = asyncio.Event()
    order = []

    def load_impl(*_args):
        order.append("load")
        return {"loaded": True}

    def baseline_impl(generation):
        order.append("baseline")
        return {"setup_generation": generation, "event_seq": 1}

    async def on_gpu(fn, *args):
        if fn is load_impl:
            entered.set()
            await release.wait()
        return fn(*args)

    worker._on_gpu = on_gpu
    worker._load_model_impl = load_impl
    worker._provenance_baseline_impl = baseline_impl
    monkeypatch.setattr(worker_status, "status_impl", lambda _worker, _figures: {"diagnostic": "responsive"})

    async def exercise():
        load = asyncio.create_task(
            _body(GPUWorker.load_model)(worker, "model.sft"))
        await entered.wait()
        baseline = asyncio.create_task(
            _body(GPUWorker.provenance_baseline)(worker, 7))
        await asyncio.sleep(0)

        assert not baseline.done()
        # The load holds until the event below, so the wait only bounds a fault.
        assert await asyncio.wait_for(
            _body(GPUWorker.status)(worker), timeout=5
        ) == {"diagnostic": "responsive"}

        release.set()
        assert await load == {"loaded": True}
        assert await baseline == {"setup_generation": 7, "event_seq": 1}

    asyncio.run(exercise())
    assert order == ["load", "baseline"]
