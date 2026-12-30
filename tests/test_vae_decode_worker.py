"""The Worker side of a split VAE decode: decline, decode, account, release.

``vae_decode`` never raises: a unit this rank cannot decode exactly comes back
as a decline with its reason. A decoded unit returns as a CPU tensor copied
into pages the CPU wrote first. The one resident decode VAE shows in
``status()`` with its bytes, and ``clear_vram`` at level soft or hard and
``unload`` release it; level pool keeps it. The Worker decodes under the driver's attention functions and
torch backend flags and puts its own back after.
"""
from __future__ import annotations

import gc
import sys
import types
import weakref
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_census, vae_decode_env, vae_decode_flags
from dgx_monarch.actor import vae_decode
from dgx_monarch.vae_decode_plan import pretouched_cpu
from dgx_monarch.vae_decode_protocol import unit_price, with_input
from vae_decode_wire_helpers import destination, environment


def _request(*, model=None, **overrides):
    request = {
        "schema": 4, **destination(), "census": vae_decode_census.census(model or _held().vae),
        "kind": "multidim", "unit": 3, "input": torch.zeros(1, 4, 2, 5, 5, dtype=torch.bfloat16),
        "vae": {"folder": "vae", "name": "wan_2.1_vae.safetensors", "signature": "sig", "metadata": None,
                "dtype": "torch.bfloat16", "weight_fingerprint": "d" * 32},
        "output_dtype": "torch.float32", "env": environment(),
    }
    request.update(overrides)
    if "strides" not in overrides and isinstance(request["input"], torch.Tensor):
        with_input(request, request["input"])
    return request


def _worker(**overrides):
    values = {"rank": 1, "world": 2, "_setup_key": ("topology",), "_active_worker_args": {}, "uma_reserve_gb": 0.0}
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("worker,request_overrides,expected", [
    (_worker(_setup_key=None), {}, "this rank has not completed setup"),
    (_worker(_active_worker_args={"comfy_managed": True}), {}, "comfy_managed residency is on"),
    (_worker(), {"schema": 2}, "lacks the current decode proof"),
    (_worker(), {"kind": "audio"}, "names no known unit kind"),
    (_worker(), {"input": [1, 2, 3]}, "must arrive as a CPU tensor"),
    (_worker(), {"vae": {"folder": "vae", "name": "../../etc/passwd", "dtype": "torch.float32"}},
     "not a plain name under the vae folders"),
    (_worker(), {"vae": {"folder": "loras", "name": "x.safetensors", "dtype": "torch.float32"}},
     "not a plain name under the vae folders"),
    (_worker(), {"output_dtype": "torch.int8"}, "names no floating dtype"),
])
def test_a_unit_this_rank_cannot_decode_is_declined_not_raised(worker, request_overrides, expected):
    reply = vae_decode.run(worker, _request(**request_overrides))
    assert reply["ok"] is False and expected in reply["reason"]
    assert reply["schema"] == 4 and reply["rank"] == 1 and "seconds" in reply


class _Fsm(torch.nn.Module):
    def decode(self, latent):
        return latent.float().repeat_interleave(2, dim=-1)

    def _decode_pixels(self, window):
        return window.repeat_interleave(4, dim=2)

    def _adaptive_decode(self, window):
        return self._decode_pixels(window)


def _held(env=None):
    vae = SimpleNamespace(first_stage_model=_Fsm(), device=torch.device("cpu"), vae_dtype=torch.bfloat16,
                          memory_used_decode=lambda shape, dtype: 1 << 20)
    return vae_decode.ResidentVae(key=("vae", "wan_2.1_vae.safetensors", "sig", "torch.bfloat16", "m"), vae=vae,
                                  label="vae/wan_2.1_vae.safetensors", bytes=254 << 20, dtype="torch.bfloat16",
                                  env=environment(**(env or {})), load_s=2.5, weight_fingerprint="d" * 32)


@pytest.fixture
def comfy_stub(monkeypatch):
    management = types.ModuleType("comfy.model_management")
    management.raise_non_oom = lambda _exc: None  # the unit replaces it while it decodes
    management.soft_empty_cache = lambda: None
    comfy = types.ModuleType("comfy")
    comfy.model_management = management
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", management)
    monkeypatch.setattr(vae_decode, "_available_bytes", lambda: 64 << 30)
    return management


@pytest.mark.parametrize("kind", ["multidim", "h3_chunk"])
def test_the_worker_refuses_a_matching_synthetic_unit_before_compute(monkeypatch, comfy_stub, kind):
    held = _held()
    monkeypatch.setattr(vae_decode, "_resident", lambda worker, spec: (held, False))
    monkeypatch.setattr(vae_decode, "_run_unit", lambda *_: pytest.fail("unreviewed unit reached compute"))
    of_the_kind = {"output_dtype": None, "tiles_per_call": [1]} if kind == "h3_chunk" else {}
    request = _request(model=held.vae, kind=kind, **of_the_kind)
    reply = vae_decode.run(_worker(), request)
    assert reply["ok"] is False and "unreviewed" in reply["reason"] and "output" not in reply
    assert reply["census"] == vae_decode_census.digest(request["census"])


def test_a_decoded_unit_comes_back_on_the_wire_as_the_stock_function_returns_it(monkeypatch, comfy_stub):
    from vae_decode_witness import worker_example

    held = _held()
    monkeypatch.setattr(vae_decode, "_resident", lambda worker, spec: (held, True))
    latent = torch.randn(1, 4, 2, 5, 5).to(torch.bfloat16)
    worker, request = _worker(), _request(input=latent)
    worker_example(monkeypatch, worker, held.vae, request)
    reply = vae_decode.run(worker, request)
    assert reply["ok"] is True and reply["loaded"] is True and reply["load_s"] == 2.5
    assert set(reply) == {"schema", "host", "rank", "world", "context", "census", "unit", "ok",
                          "output", "loaded", "load_s", "seconds"}
    assert reply["output"].device.type == "cpu" and reply["output"].dtype == torch.float32
    assert torch.equal(reply["output"], latent.float().repeat_interleave(2, dim=-1))
    worker, request = _worker(), _request(kind="h3_chunk", output_dtype=None, input=latent, tiles_per_call=[1])
    worker_example(monkeypatch, worker, held.vae, request)
    chunk = vae_decode.run(worker, request)
    assert chunk["ok"] is True and chunk["output"].dtype == torch.bfloat16
    assert torch.equal(chunk["output"], latent.repeat_interleave(4, dim=2))


def test_a_unit_that_changes_the_decoder_is_declined_and_leaves_it_as_it_was(monkeypatch, comfy_stub):
    """The driver then decodes that unit itself, and the next one here starts from the values the driver started from."""
    from vae_decode_witness import worker_example

    held = _held()
    fsm = held.vae.first_stage_model
    fsm.register_buffer("counter", torch.zeros(2))
    monkeypatch.setattr(vae_decode, "_resident", lambda worker, spec: (held, True))
    worker, request = _worker(), _request(model=held.vae, input=torch.ones(1, 4, 2, 5, 5).to(torch.bfloat16))
    run = vae_decode._run_unit
    monkeypatch.setattr(vae_decode, "_run_unit", lambda model, spec, latent: model.decode(latent) + model.counter.add_(1).sum())
    worker_example(monkeypatch, worker, held.vae, request)
    reply = vae_decode.run(worker, request)
    assert reply["ok"] is False and "output" not in reply
    assert "the decoder changed its own buffer counter while it decoded a unit" in reply["reason"]
    assert fsm.counter.tolist() == [0, 0]
    monkeypatch.setattr(vae_decode, "_run_unit", run)
    worker_example(monkeypatch, worker, held.vae, request)
    reply = vae_decode.run(worker, request)
    assert reply["ok"] is True and torch.equal(reply["output"], fsm.decode(request["input"]))


@pytest.mark.parametrize("fault", [vae_decode.Decline, RuntimeError])
def test_a_vae_that_was_built_and_not_kept_is_freed_with_the_reply(monkeypatch, comfy_stub, fault):
    """A VAE's model and its patcher hold each other, so without a collection they stay on the GPU for a while."""
    class Linked:
        pass

    built = []

    def load(worker, spec):
        model, patcher = Linked(), Linked()
        model.current_patcher, patcher.model = patcher, model
        built.append(weakref.ref(model))
        raise fault("the placed weights differ")

    monkeypatch.setattr(vae_decode, "_load", load)
    gc.disable()
    try:
        replies = [vae_decode.run(_worker(), _request()) for _ in range(3)]
        kept = [model for model in built if model() is not None]
    finally:
        gc.enable()
    assert len(built) == 3 and not any(reply["ok"] for reply in replies)
    assert not kept


def test_a_poisoned_context_declines_and_a_failed_decode_is_probed(monkeypatch, comfy_stub):
    """A unit never runs on a dead CUDA context, and a sticky fault met here is noted at once."""
    from dgx_monarch.actor import failure
    from vae_decode_witness import worker_example

    held = _held()
    monkeypatch.setattr(vae_decode, "_resident", lambda worker, spec: (held, False))
    reply = vae_decode.run(_worker(_cuda_context_poisoned=True), _request())
    assert reply["ok"] is False and "CUDA context is poisoned" in reply["reason"]

    def sticky(_self, _latent):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(_Fsm, "decode", sticky)
    monkeypatch.setattr(failure, "_cuda_context_dead", lambda: True)
    worker = _worker()
    request = _request()
    worker_example(monkeypatch, worker, held.vae, request)
    reply = vae_decode.run(worker, request)
    assert "an illegal memory access was encountered" in reply["reason"]
    assert reply["ok"] is False and "the decode failed" in reply["reason"]
    assert worker._cuda_context_poisoned is True


def test_a_different_decode_environment_is_declined(monkeypatch, comfy_stub):
    held = _held(env={"vae_class": "Fake", "torch": "2.12.0+cu132", "comfy": "426f5eea5abc"})
    monkeypatch.setattr(vae_decode, "_resident", lambda worker, spec: (held, False))
    reply = vae_decode.run(_worker(), _request(env=environment(torch="2.11.0", comfy="426f5eea5abc")))
    assert reply["ok"] is False
    assert reply["reason"] == "torch '2.12.0+cu132' differs from the driver's '2.11.0'"


@pytest.mark.parametrize("name, value, said", [
    ("NVIDIA_TF32_OVERRIDE", "0", "variables 'NVIDIA_TF32_OVERRIDE=0' differs from the driver's 'none'"),
    ("_replaced_kernels", "_fused_rms_norm by cutedsl 4.8.0", "replaced_kernels '_fused_rms_norm by cutedsl 4.8.0' differs"),
    ("_cuda_getCublasLtWorkspaceSize", 2 << 20, "cublaslt_workspace_size '2097152' differs"),
])
def test_what_a_process_can_change_after_the_load_is_read_at_every_unit(monkeypatch, comfy_stub, name, value, said):
    """A Worker keeps its VAE from one decode to the next, and code in its process can change these meanwhile."""
    request, held = _request(), _held()
    monkeypatch.setattr(vae_decode, "_resident", lambda worker, spec: (held, False))
    monkeypatch.setattr(vae_decode, "_same_code", lambda *_args: pytest.fail("the unit went on"))
    if name.isupper():
        monkeypatch.setenv(name, value)
    else:
        monkeypatch.setattr(torch._C if name.startswith("_cuda_") else vae_decode_flags, name, lambda: value, raising=False)
    reply = vae_decode.run(_worker(), request)
    assert reply["ok"] is False and said in reply["reason"]


@pytest.mark.parametrize("flag", ["noncausal", "not_video"])
def test_a_one_pass_minimax_h3_vae_declines_a_chunk(monkeypatch, comfy_stub, flag):
    """A Sol-H3-VAE decoder or a p-h3-image VAE has no chunk for a rank to decode."""
    from vae_decode_witness import worker_example

    held = _held()
    if flag == "noncausal":
        held.vae.first_stage_model.noncausal = True
    else:
        held.vae.not_video = True
    monkeypatch.setattr(vae_decode, "_resident", lambda worker, spec: (held, False))
    request = _request(model=held.vae, kind="h3_chunk", output_dtype=None, tiles_per_call=[1])
    reply = vae_decode.run(_worker(), request)
    assert reply["ok"] is False and "has no chunk to decode" in reply["reason"]
    # A tile of the tiled-loop families never reads these flags.
    worker, request = _worker(), _request(model=held.vae)
    worker_example(monkeypatch, worker, held.vae, request)
    assert vae_decode.run(worker, request)["ok"] is True


def test_a_unit_that_does_not_fit_is_declined(monkeypatch, comfy_stub):
    held = _held()
    held.vae.memory_used_decode = lambda shape, dtype: 30 << 30
    monkeypatch.setattr(vae_decode, "_resident", lambda worker, spec: (held, False))
    monkeypatch.setattr(vae_decode, "_available_bytes", lambda: 32 << 30)
    reply = vae_decode.run(_worker(), _request(model=held.vae))
    assert reply["ok"] is False
    assert reply["reason"] == ("not enough memory to decode the unit: 30.0 GiB plus a 5.0 GiB floor "
                               "against 32.0 GiB available")


@pytest.mark.parametrize("price", [lambda shape, dtype: 3 << 30, lambda shape, dtype: shape[0] * (3 << 30)],
                         ids=["ComfyUI's price, for one latent", "a price that counts the batch"])
@pytest.mark.parametrize("batch", [1, 4])
def test_a_chunk_asks_for_the_room_of_every_latent_in_it(monkeypatch, comfy_stub, price, batch):
    """A MiniMax H3 chunk goes through the decoder with the whole batch, and ComfyUI prices one latent of it."""
    held = _held()
    held.vae.memory_used_decode = price
    monkeypatch.setattr(vae_decode, "_resident", lambda worker, spec: (held, False))
    monkeypatch.setattr(vae_decode, "_available_bytes", lambda: 5 << 30)
    latent = torch.zeros(batch, 4, 2, 5, 5, dtype=torch.bfloat16)
    reply = vae_decode.run(_worker(), _request(model=held.vae, kind="h3_chunk", input=latent, output_dtype=None,
                                               tiles_per_call=[1]))
    assert reply["ok"] is False
    assert reply["reason"] == (f"not enough memory to decode the unit: {3 * batch}.0 GiB plus a 5.0 GiB floor "
                               "against 5.0 GiB available")
    assert unit_price(held.vae, latent.shape) == batch * (3 << 30)  # what the driver counts too (vae_decode_h3_tiles.room)


def test_a_unit_that_fits_once_the_idle_pool_is_empty_is_decoded(monkeypatch, comfy_stub):
    """MemAvailable does not count what an earlier unit left idle in this process, so the first reading is short."""
    from vae_decode_witness import worker_example

    held = _held()
    held.vae.memory_used_decode = lambda shape, dtype: 3 << 30
    free = {"gib": 6}
    monkeypatch.setattr(vae_decode, "_resident", lambda worker, spec: (held, False))
    monkeypatch.setattr(vae_decode, "_available_bytes", lambda: free["gib"] << 30)
    comfy_stub.soft_empty_cache = lambda: free.update(gib=13)
    worker, request = _worker(), _request(model=held.vae)
    worker_example(monkeypatch, worker, held.vae, request)
    reply = vae_decode.run(worker, request)
    assert reply["ok"] is True, reply["reason"]


def test_the_resident_is_reused_for_the_same_file_and_dtype(monkeypatch, caplog):
    loads = []

    def load(worker, spec):
        loads.append(spec.name)
        held = _held()
        held.key = (spec.folder, spec.name, spec.signature, str(spec.dtype), vae_decode._metadata_digest(spec.metadata))
        return held

    monkeypatch.setattr(vae_decode, "_load", load)
    monkeypatch.setattr(vae_decode, "_empty_cache", lambda: None)
    worker = _worker()
    first = vae_decode._validated(_request())
    assert vae_decode._resident(worker, first)[1] is True
    assert vae_decode._resident(worker, first)[1] is False
    other = vae_decode._validated(_request(vae={**_request()["vae"], "name": "Wan2_2_VAE_bf16.safetensors"}))
    assert vae_decode._resident(worker, other)[1] is True
    assert loads == ["wan_2.1_vae.safetensors", "Wan2_2_VAE_bf16.safetensors"]
    assert "released vae/wan_2.1_vae.safetensors" in caplog.text


def test_the_resident_shows_in_status_and_clear_vram_and_unload_release_it(monkeypatch):
    from dgx_monarch.actor import worker as worker_mod

    monkeypatch.setattr(vae_decode, "_empty_cache", lambda: None)
    actor = worker_mod.GPUWorker.__new__(worker_mod.GPUWorker)
    actor._setup_key = None
    actor.store = SimpleNamespace(unload_all=lambda: None, snapshot=lambda: {})
    actor._vae_resident = _held()
    monkeypatch.setattr(vae_decode, "_COUNTED", {"num_ooms": None})
    assert vae_decode.status_block(actor) == {"resident": "vae/wan_2.1_vae.safetensors", "bytes": 254 << 20,
                                             "dtype": "torch.bfloat16", "num_ooms": None}
    actor._clear_vram_impl("soft")
    assert actor._vae_resident is None and vae_decode.status_block(actor) == {
        "resident": None, "bytes": 0, "num_ooms": None}
    actor._vae_resident = _held()
    actor._unload_impl()
    assert actor._vae_resident is None


def test_the_pool_level_empties_the_device_pool_and_keeps_the_decode_vae(monkeypatch):
    """The decode relief asks the Workers at ``pool``: a Worker that may decode next keeps its VAE."""
    from dgx_monarch.actor import worker as worker_mod

    monkeypatch.setattr(vae_decode, "_empty_cache", lambda: None)
    actor = worker_mod.GPUWorker.__new__(worker_mod.GPUWorker)
    actor._setup_key = None
    actor.store = SimpleNamespace(unload_all=lambda: None, snapshot=lambda: {})
    held = actor._vae_resident = _held()
    actor._clear_vram_impl("pool")
    assert actor._vae_resident is held
    actor._clear_vram_impl("soft")
    assert actor._vae_resident is None


def test_a_teardown_that_releases_models_drops_the_decode_vae(monkeypatch):
    """teardown_group(release_models=True) frees every model, the decode VAE included.

    A teardown that keeps the models is for a process about to stop, whose exit
    frees them; it keeps the decode VAE as it keeps the DiT.
    """
    from dgx_monarch.actor import worker as worker_mod

    parallel_state = types.ModuleType("xfuser.core.distributed.parallel_state")
    parallel_state.destroy_model_parallel = lambda: None
    parallel_state.destroy_distributed_environment = lambda: None
    for name in ("xfuser", "xfuser.core", "xfuser.core.distributed"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, parallel_state.__name__, parallel_state)
    monkeypatch.setattr(vae_decode, "_empty_cache", lambda: None)
    unloads = []
    actor = worker_mod.GPUWorker.__new__(worker_mod.GPUWorker)
    actor.store = SimpleNamespace(unload_all=lambda: unloads.append("dit"), current=None, uncond=None)
    actor._attn = SimpleNamespace(invalidate=lambda: None)

    def set_up():
        actor._setup_key, actor._setup_generation, actor._setup_provenance = ("topology",), 3, None
        actor._setup_cleanup_failed = False
        actor.rank, actor.world, actor.topology = 1, 2, {"ulysses": 2}
        actor._vae_resident = _held()

    set_up()
    reply = actor._teardown_group_impl(True)
    assert reply["torn_down"] is True and reply["cleanup_state"] == "UNSETUP"
    assert unloads == ["dit"] and actor._vae_resident is None
    set_up()
    reply = actor._teardown_group_impl(False)
    assert reply["cleanup_state"] == "DIRTY" and actor._vae_resident is not None


def test_status_reports_the_decode_vae_before_setup(monkeypatch):
    from dgx_monarch.actor import worker_status

    worker = SimpleNamespace(rank=1, world=2, topology={}, store=SimpleNamespace(snapshot=lambda: {}),
                             _setup_key=None, _vae_resident=None)
    monkeypatch.setattr(worker_status, "source_manifest_sha256", lambda: "x")
    monkeypatch.setattr(vae_decode, "_COUNTED", {"num_ooms": None})  # as before a process's first unit
    info = worker_status.status_impl(worker)
    assert info["vae_decode"] == {"resident": None, "bytes": 0, "num_ooms": None}


def test_output_buffers_are_pre_touched_from_the_cpu_before_the_copy(monkeypatch):
    order = []
    zero, copy = torch.Tensor.zero_, torch.Tensor.copy_
    monkeypatch.setattr(torch.Tensor, "zero_", lambda self: (order.append("zero"), zero(self))[1])
    monkeypatch.setattr(torch.Tensor, "copy_", lambda self, src, *a, **k: (order.append("copy"), copy(self, src, *a, **k))[1])
    source = torch.randn(3, 5).to(torch.bfloat16)
    out = pretouched_cpu(source)
    assert order == ["zero", "copy"]
    assert out.device.type == "cpu" and out.dtype == torch.bfloat16 and torch.equal(out, source)
    assert out.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()


def test_the_worker_decodes_under_the_drivers_attention_and_flags_then_restores(monkeypatch):
    def driver_choice(q, k, v, heads, **kwargs):
        return q

    def own_choice(q, k, v, heads, **kwargs):
        return v

    module = types.ModuleType("fake_vae.decoder")
    module.optimized_attention = own_choice
    driver_module = types.ModuleType("fake_vae.attention")
    # The function lives in the decoder's own package: one of another package is never adopted.
    driver_choice = types.FunctionType(driver_choice.__code__, vars(driver_module))
    driver_module.driver_choice = driver_choice
    driver_choice.__module__, driver_choice.__qualname__ = "fake_vae.attention", "driver_choice"
    monkeypatch.setitem(sys.modules, "fake_vae.decoder", module)
    monkeypatch.setitem(sys.modules, "fake_vae.attention", driver_module)
    block = type("Block", (torch.nn.Module,), {"__module__": module.__name__})()
    block.optimized_attention = own_choice
    fsm = torch.nn.Sequential(block)
    before = torch.backends.cudnn.benchmark
    binding = {"name": "fake_vae.attention.driver_choice", "registry": None,
               "code": vae_decode_census.attention_digest(driver_choice, frozenset({"fake_vae"}))}
    assert binding["code"]
    driver_env = {"attention": {"global:fake_vae.decoder": binding, "attr:optimized_attention:0": binding},
                  "flags": {"cudnn.benchmark": not before}}
    with vae_decode_env.adopted(fsm, driver_env):
        assert module.optimized_attention is driver_choice and block.optimized_attention is driver_choice
        assert torch.backends.cudnn.benchmark is (not before)
    assert module.optimized_attention is own_choice and block.optimized_attention is own_choice
    assert torch.backends.cudnn.benchmark is before


def test_an_attention_kernel_this_host_cannot_run_is_a_decline(monkeypatch):
    module = types.ModuleType("fake_vae_module_2")
    module.optimized_attention = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "fake_vae_module_2", module)
    monkeypatch.setattr(vae_decode_env, "_registry", lambda: {"pytorch": object()})
    env = {"attention": {"global:fake_vae_module_2": {"name": "comfy.ldm.modules.attention.attention_sage",
                                                      "registry": "sage", "code": "a" * 32}}}
    with pytest.raises(vae_decode_env.Decline, match="attention 'sage' is not available on this host"):
        with vae_decode_env.adopted(type("Block", (torch.nn.Module,), {"__module__": module.__name__})(), env):
            pass


def test_the_compared_fields_and_their_text():
    driver = {"comfy": "a" * 12, "torch": "2.12.0", "cuda": "13.2", "kitchen": "0.2.40", "vae_class": "x.WanVAE"}
    assert vae_decode_env.mismatches(driver, dict(driver)) == []
    here = {**driver, "kitchen": "0.2.37"}
    assert vae_decode_env.mismatches(driver, here) == ["kitchen '0.2.37' differs from the driver's '0.2.40'"]
    assert vae_decode_env.COMPARED == (
        "comfy", "torch", "cuda", "kitchen", "einops", "vae_class", "gpu", "nvidia_driver", "cudnn", "cublas",
        "cublaslt_workspace_size", "replaced_kernels", "variables")
