"""Regressions for stock decoder guards, tiled binding, placement and shim ownership."""
from __future__ import annotations

import functools
import sys
import time
import types
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_census, vae_decode_plan, vae_decode_remote, vae_decode_route
from dgx_monarch import vae_decode_stock as stock
from dgx_monarch import vae_decode_tiled as tiled
from dgx_monarch.vae_decode_code import NoCensus, unwrapped
from dgx_monarch.vae_decode_families import DECODE, DECODE_TILED, H3_CHUNK, MULTIDIM, Family, classify
from dgx_monarch.vae_decode_placement import reviewed_placement_consumer
from dgx_monarch.vae_decode_schedule import UnitBoard
from dgx_monarch.vae_decode_telemetry import DecodeRecord
from test_vae_decode_driver_side import TILED, load_vae
from test_vae_decode_driver_side import vae_file as vae_file
from test_vae_decode_driver_side import vae_folder as vae_folder
from test_vae_decode_split_comfy import _Ranks, same_bytes
from test_vae_decode_split_comfy import comfy as comfy
from vae_attention_helpers import own_digest
from vae_decode_witness import stand_ins as stand_ins
from vae_decode_witness import tiles_counted


def _hold_for_the_rank(monkeypatch, claimed, limit_s=20.0):
    """The driver asks for its second unit only when ``claimed()``: the simulated rank then has one,
    however slowly its thread runs. A decode that stays on the driver asks for no unit and never waits."""
    take = UnitBoard.take

    def held(board, unit, **kwargs):
        until = time.monotonic() + limit_s
        while unit == 1 and not claimed() and time.monotonic() < until:
            time.sleep(0.002)
        return take(board, unit, **kwargs)

    monkeypatch.setattr(UnitBoard, "take", held)


def _handle():
    import threading

    return SimpleNamespace(lock=threading.Lock(), defunct=False, teardown_complete=False, setup_cleanup_state=None,
                           setup_key=("k",), config=SimpleNamespace(source="cluster.toml"), world=2, world_size=2)


def test_own_shim_closure_mismatch_refuses_unwrap(monkeypatch):
    """Mutating a shim marker attribute cannot redirect unwrapped() past the closure cell."""
    from dgx_monarch import driver_uma_memory, vae_decode_relief, vae_encode_item
    from dgx_monarch.actor import comfy_bridge, comfy_shard_size, lora_cast_time, pread_backend

    def target(*args, **kwargs):
        return (args, kwargs)

    def spoof(*args, **kwargs):
        return "spoof"

    # Factory-produced wrappers whose attribute and closure cell must match.
    cases: list[tuple[object, object, str]] = [
        (vae_decode_route._entry_wrapper(target, DECODE), target, "__wrapped__"),
        (vae_decode_route._tiled_wrapper(target), target, "__wrapped__"),
        (vae_decode_relief.with_relief(target), target, "__wrapped__"),
        (vae_decode_relief.with_sampler_guard(target), target, "__wrapped__"),
        (vae_encode_item.by_item(target), target, "__wrapped__"),
        (driver_uma_memory.corrected_reading(target, lambda _d: 1, lambda: None), target, "__wrapped__"),
        (lora_cast_time._patch_weight_to_device(target), target, "_dgxm_stock"),
        (lora_cast_time._then_keep_full_load_weights(target), target, "_dgxm_stock"),
    ]

    # _patch_uma_free_memory, _instrument_gpu_load, comfy_shard_size.install, pread_backend.
    mm = SimpleNamespace(
        get_free_memory=target,
        get_total_memory=lambda _d=None: 1 << 30,
        get_torch_device=lambda: torch.device("cpu"),
        module_size=target,
        load_models_gpu=target,
    )
    st_mod = SimpleNamespace(safe_open=target)
    comfy_mod = types.ModuleType("comfy")
    comfy_mod.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy_mod)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    monkeypatch.setitem(sys.modules, "safetensors", st_mod)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev=None: SimpleNamespace(is_integrated=True))
    comfy_bridge._patch_uma_free_memory(1)
    assert mm.get_free_memory is not target
    cases.append((mm.get_free_memory, target, "__wrapped__"))
    comfy_bridge._instrument_gpu_load()
    assert mm.load_models_gpu is not target
    cases.append((mm.load_models_gpu, target, "__wrapped__"))
    assert comfy_shard_size.install() is True
    assert mm.module_size is not target
    cases.append((mm.module_size, target, "_dgxm_orig"))
    pread_backend._enable_pread_backend()
    assert st_mod.safe_open is not target
    cases.append((st_mod.safe_open, target, "_dgxm_orig"))

    for wrapper, original, attr in cases:
        assert wrapper is not original
        assert unwrapped(wrapper) is original
        vars(wrapper)[attr] = spoof
        assert unwrapped(wrapper) is wrapper


def test_empty_tiled_closure_cell_raises_no_census():
    def factory():
        if False:
            missing = 1

        def inner():
            return missing

        return inner

    with pytest.raises(NoCensus, match="closure"):
        tiled._cells(factory(), ("missing",))


def test_unreviewed_multidim_and_h3_decline_before_planning(monkeypatch):
    monkeypatch.setattr(vae_decode_plan, "multidim_plan", lambda *a, **k: pytest.fail("multidim_plan ran unreviewed"))
    monkeypatch.setattr(vae_decode_plan, "h3_units", lambda *a, **k: pytest.fail("h3_units ran unreviewed"))

    route_m = vae_decode_route._Route(
        _handle(), Family("wan21", MULTIDIM, frozenset({DECODE_TILED})), SimpleNamespace(),
        [1], {}, {}, DecodeRecord(family="wan21", entry=DECODE_TILED), {"a": "b"})
    args = {"samples": torch.zeros(1, 4, 4, 4), "function": lambda x: x, "tile": (2, 2), "overlap": 0,
            "upscale_amount": 2, "out_channels": 3, "output_device": "cpu", "downscale": False,
            "index_formulas": None, "pbar": None}
    assert route_m.split_multidim(lambda **_kw: "local", args) == "local"
    assert route_m._notes and "unreviewed" in route_m._notes[0]

    class _FakeH3:
        def decode_temporal(self, z, output_buffer=None):
            return "local"

        def _adaptive_decode(self, z):
            return z

    fsm = _FakeH3()
    route_h = vae_decode_route._Route(
        _handle(), Family("minimax_h3", H3_CHUNK, frozenset({DECODE, DECODE_TILED})),
        SimpleNamespace(first_stage_model=fsm), [1], {}, {}, DecodeRecord(family="minimax_h3", entry=DECODE), {"a": "b"})
    assert route_h.split_h3(fsm, torch.zeros(1, 24, 6, 2, 2)) == "local"
    assert route_h._notes and "unreviewed" in route_h._notes[0]


def test_omitted_device_and_model_dtype_reads_are_rejected_by_census():
    """Omitted device and *_comfy_model_dtype fields cannot be read by unreviewed code or forged."""
    class _ReadsDevice(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")

        def decode(self, x):
            return x.to(self.device)

    with pytest.raises(NoCensus, match="device"):
        vae_decode_census.census(SimpleNamespace(first_stage_model=_ReadsDevice()))

    class _ReadsModelDtype(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2))
            self.weight_comfy_model_dtype = torch.float16

        def decode(self, x):
            return x.to(self.weight_comfy_model_dtype)

    with pytest.raises(NoCensus, match="weight_comfy_model_dtype"):
        vae_decode_census.census(SimpleNamespace(first_stage_model=_ReadsModelDtype()))

    class _Plain(torch.nn.Module):
        def __init__(self, bad_attr, value):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2))
            setattr(self, bad_attr, value)

        def decode(self, x):
            return x

    # Non-parameter or non-dtype *_comfy_model_dtype is rejected rather than silently skipped.
    for name, value in (("ghost_comfy_model_dtype", torch.float16), ("weight_comfy_model_dtype", "fp16")):
        with pytest.raises(NoCensus, match="unsupported model dtype setting"):
            vae_decode_census.census(SimpleNamespace(first_stage_model=_Plain(name, value)))


_TINY_H3_DECODER = """
class TinyDecoder(torch.nn.Module):
    out_channels = 3

    def forward(self, z):
        mixed = torch.stack([torch.tanh(z[:, c] * 0.8 + z[:, c + 3] * 0.2) for c in range(3)], dim=1)
        return mixed.repeat_interleave(2, dim=2).repeat_interleave(4, dim=3).repeat_interleave(4, dim=4)
"""


def _tiny_h3_decoder(minimax):
    """A small decoder defined in ComfyUI's own module: a class of another package would end the split."""
    made: dict = {}
    exec(_TINY_H3_DECODER, vars(minimax), made)  # noqa: S102 - fixed test text
    return made["TinyDecoder"]()


def _real_h3_vae(stock_env):
    import comfy.model_patcher

    fsm = stock_env.minimax.MiniMaxH3VideoVAE(
        encoder=False, decoder=False, tile_size=64, tile_overlap_min=16,
        space_down=(2, 2, 1, 1, 1, 1), time_down=(1, 2, 1, 1, 1, 1),
        clip_length=5, token_drop=1,
    )
    fsm.post_quant_conv = torch.nn.Identity()
    fsm.decoder = _tiny_h3_decoder(stock_env.minimax)
    patcher = comfy.model_patcher.ModelPatcher(fsm, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    fsm.current_patcher = patcher
    vae = object.__new__(stock_env.sd.VAE)
    vae.first_stage_model = fsm
    vae.patcher = patcher
    vae.handles_tiling = True
    vae.latent_dim = 3
    vae.not_video = False
    vae.device = torch.device("cpu")
    vae.output_device = torch.device("cpu")
    vae.vae_dtype = torch.float32
    vae.memory_used_decode = lambda shape, dtype: 1 << 20  # the VAE's own constructor, which sets ComfyUI's, does not run
    return vae


@pytest.mark.usefixtures("stand_ins")
def test_real_h3_splits_through_own_shadow_under_real_review_driver_and_rejects_foreign_shadow(
        comfy, monkeypatch):
    """Real MiniMaxH3VideoVAE + comfy.sd.VAE splits with real review_driver (no mock) and rejects foreign shadow."""
    import contextlib

    from dgx_monarch import mesh_session, mesh_setup, vae_decode_env

    driver_vae = _real_h3_vae(comfy)
    worker_vae = _real_h3_vae(comfy)
    fsm = driver_vae.first_stage_model
    worker_fsm = worker_vae.first_stage_model

    z = torch.randn(1, 24, 10, 4, 4, generator=torch.Generator().manual_seed(7))
    with torch.inference_mode():
        expected = worker_fsm.decode(z)

    monkeypatch.setattr(mesh_session, "mutation_render_session", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(mesh_setup, "current_setup_token", lambda _h: "tok")
    monkeypatch.setattr(vae_decode_route, "_interrupt", lambda: None)
    _hold_for_the_rank(monkeypatch, lambda: simulated.seen)
    source = {"folder": "vae", "name": "h3.safetensors", "signature": "s", "metadata": None,
              "dtype": "torch.float32", "weight_fingerprint": "w"}
    monkeypatch.setattr(vae_decode_remote, "weighed_source", lambda _vae: dict(source))

    def worker_compute(window):
        stock.review_worker(SimpleNamespace(rank=1), worker_vae, SimpleNamespace(kind=H3_CHUNK))
        return worker_fsm._adaptive_decode(window)

    simulated = _Ranks(worker_compute, delay_s=0.0)
    monkeypatch.setattr(vae_decode_remote, "sender", simulated.sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", simulated.waiter)

    route = vae_decode_route._Route(
        _handle(), Family("minimax_h3", H3_CHUNK, frozenset({DECODE, DECODE_TILED})), driver_vae, [1],
        dict(source), vae_decode_env.describe(driver_vae), DecodeRecord(family="minimax_h3", entry=DECODE),
        vae_decode_census.census(driver_vae))
    try:
        with torch.inference_mode():
            split = route.run(lambda: fsm.decode(z))
    finally:
        simulated.pool.shutdown(wait=True)

    assert same_bytes(split, expected)
    assert route.record.split is True and sum(route.record.remote.values()) >= 1 and not route.record.failures
    assert not {"decode_temporal", "_adaptive_decode"} & set(vars(fsm))

    # Active route: driver accepts only its exact _h3_hook, rejects foreign partials; worker rejects both.
    foreign = functools.partial(route.split_h3, fsm)
    active_token = vae_decode_route._ACTIVE.set(route)
    try:
        with route._h3_shadow():
            assert vars(fsm).get("decode_temporal") is route._h3_hook
            stock.review_driver(driver_vae, H3_CHUNK, type(fsm).decode_temporal, type(fsm)._adaptive_decode)
            with pytest.raises(NoCensus, match="unreviewed"):
                stock.review_worker(SimpleNamespace(rank=1), driver_vae, SimpleNamespace(kind=H3_CHUNK))
            vars(fsm)["decode_temporal"] = foreign
            with pytest.raises(NoCensus, match="unreviewed"):
                stock.review_driver(driver_vae, H3_CHUNK, type(fsm).decode_temporal, type(fsm)._adaptive_decode)
            with pytest.raises(NoCensus, match="unreviewed"):
                stock.review_worker(SimpleNamespace(rank=1), driver_vae, SimpleNamespace(kind=H3_CHUNK))
    finally:
        vae_decode_route._ACTIVE.reset(active_token)


def _hunyuan10_vae(stock_env):
    config = {"params": {"embed_dim": 16, "ddconfig": {
        "double_z": True, "z_channels": 16, "resolution": 32, "in_channels": 3, "out_ch": 3, "ch": 32,
        "ch_mult": [1, 1], "num_res_blocks": 1, "attn_resolutions": [], "dropout": 0.0}}}
    vae = stock_env.sd.VAE(sd={}, config=config, device=torch.device("cpu"), dtype=torch.float32)
    vae.latent_dim = 3
    vae.latent_channels = 16
    vae.upscale_index_formula = (4, 8, 8)
    vae.upscale_ratio = (lambda a: max(0, a * 4 - 3), 8, 8)
    return vae


def _capture_tiled_callback(stock_env, vae, monkeypatch):
    seen: list[object] = []
    real_tiled = stock_env.utils.tiled_scale_multidim

    def capture(*args, **kwargs):
        seen.append(args[1] if len(args) > 1 else kwargs["function"])
        return torch.zeros(1, 3, 1, 8, 8)

    monkeypatch.setattr(stock_env.utils, "tiled_scale_multidim", capture)
    vae.decode_tiled_3d(torch.zeros(1, 16, 1, 2, 2), tile_x=2, tile_y=2, tile_t=1, overlap=(0, 0, 0))
    monkeypatch.setattr(stock_env.utils, "tiled_scale_multidim", real_tiled)
    assert len(seen) == 1
    return seen[0]


def test_hunyuan10_inherited_autoencoder_decode_passes_driver_and_worker_and_rejects_override(
        comfy, monkeypatch):
    """AutoencoderKL inherits AutoencodingEngineLegacy.decode and passes both sides; overrides fail."""
    import comfy.ldm.models.autoencoder as autoencoder

    vae = _hunyuan10_vae(comfy)
    family, why = classify(vae)
    assert family is not None and family.name == "hunyuan_video" and not why
    assert type(vae.first_stage_model) is autoencoder.AutoencoderKL
    assert "decode" not in vars(autoencoder.AutoencoderKL)

    vae_decode_route.install()
    callback = _capture_tiled_callback(comfy, vae, monkeypatch)
    stock.review_driver(vae, MULTIDIM, comfy.tiled, callback)
    stock.review_worker(SimpleNamespace(rank=1), vae, SimpleNamespace(kind=MULTIDIM))

    # Shadowing AutoencoderKL.decode on the subclass must be refused on both sides.
    def shadow(self, z, **kwargs):
        return autoencoder.AutoencodingEngineLegacy.decode(self, z, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(autoencoder.AutoencoderKL, "decode", shadow)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_driver(vae, MULTIDIM, comfy.tiled, callback)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_worker(SimpleNamespace(rank=1), vae, SimpleNamespace(kind=MULTIDIM))

    # Replacing AutoencodingEngineLegacy.decode with a wrapper must be refused.
    orig_decode = autoencoder.AutoencodingEngineLegacy.decode

    @functools.wraps(orig_decode)
    def wrapped(self, z, **kwargs):
        return orig_decode(self, z, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(autoencoder.AutoencodingEngineLegacy, "decode", wrapped)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_driver(vae, MULTIDIM, comfy.tiled, callback)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_worker(SimpleNamespace(rank=1), vae, SimpleNamespace(kind=MULTIDIM))

    # Metadata-preserving body replacement of AutoencodingEngineLegacy.decode must be refused.
    def _body_swap(self, z, **kwargs):
        return z

    swapped_code = _body_swap.__code__.replace(co_qualname="AutoencodingEngineLegacy.decode")
    swapped = types.FunctionType(swapped_code, vars(autoencoder), name="decode")
    swapped.__module__ = "comfy.ldm.models.autoencoder"
    swapped.__qualname__ = "AutoencodingEngineLegacy.decode"
    with monkeypatch.context() as patch:
        patch.setattr(autoencoder.AutoencodingEngineLegacy, "decode", swapped)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_driver(vae, MULTIDIM, comfy.tiled, callback)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_worker(SimpleNamespace(rank=1), vae, SimpleNamespace(kind=MULTIDIM))

    # Instance-level decode override must be refused.
    with monkeypatch.context() as patch:
        patch.setitem(vars(vae.first_stage_model), "decode", lambda z: z)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_driver(vae, MULTIDIM, comfy.tiled, callback)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_worker(SimpleNamespace(rank=1), vae, SimpleNamespace(kind=MULTIDIM))


def test_tiled_binding_rejects_mutated_stock_and_transfer_taints(comfy, monkeypatch):
    """review_driver validates TiledBinding live; both driver and worker enforce patcher and transfer checks."""
    vae = _hunyuan10_vae(comfy)
    vae_decode_route.install()
    callback = _capture_tiled_callback(comfy, vae, monkeypatch)
    stock.review_driver(vae, MULTIDIM, comfy.tiled, callback)

    # Foreign callback lambda is refused by TiledBinding.check.
    with pytest.raises(NoCensus, match="unreviewed"):
        stock.review_driver(vae, MULTIDIM, comfy.tiled, lambda a: a)

    # Replacing VAE.decode_tiled_3d after install fails TiledBinding.check.
    orig_3d = comfy.sd.VAE.decode_tiled_3d
    with monkeypatch.context() as patch:
        patch.setattr(comfy.sd.VAE, "decode_tiled_3d", lambda self, *a, **k: orig_3d(self, *a, **k))
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_driver(vae, MULTIDIM, comfy.tiled, callback)

    # Active transfer/lowvram/patcher state fails both driver and worker.
    layer = next(iter(vae.first_stage_model.modules()))
    with monkeypatch.context() as patch:
        patch.setitem(vars(layer), "comfy_cast_weights", True)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_driver(vae, MULTIDIM, comfy.tiled, callback)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_worker(SimpleNamespace(rank=1), vae, SimpleNamespace(kind=MULTIDIM))

    with monkeypatch.context() as patch:
        patch.setitem(vars(layer), "_v", object())
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_driver(vae, MULTIDIM, comfy.tiled, callback)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_worker(SimpleNamespace(rank=1), vae, SimpleNamespace(kind=MULTIDIM))

    with monkeypatch.context() as patch:
        patch.setitem(vae.patcher.callbacks, "hook", [lambda *a: None])
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_driver(vae, MULTIDIM, comfy.tiled, callback)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_worker(SimpleNamespace(rank=1), vae, SimpleNamespace(kind=MULTIDIM))


def test_reviewed_placement_consumer_rejects_monkeypatched_stock_methods(comfy, monkeypatch):
    """Live comfy.ops and comfy.sd methods pass only when matching reviewed stock source and bytecode."""
    import comfy.ops

    vae_decode_route.install()
    assert reviewed_placement_consumer(comfy.ops.cast_to_input) is True
    assert reviewed_placement_consumer(comfy.ops.WritableWeight.access.__wrapped__) is True
    assert reviewed_placement_consumer(vars(comfy.ops.disable_weight_init)["_zero_init_parameter"].__func__) is True
    assert reviewed_placement_consumer(comfy.sd.VAE.prepare_decode) is True
    assert reviewed_placement_consumer(unwrapped(vars(comfy.sd.VAE)["decode_tiled"])) is True

    # Replacing a comfy.ops function with a same-module function fails source/hash verification.
    fake_cast = types.FunctionType(
        (lambda x, y: x).__code__, vars(comfy.ops), name="cast_to_input",
    )
    fake_cast.__module__ = "comfy.ops"
    fake_cast.__qualname__ = "cast_to_input"
    with monkeypatch.context() as patch:
        patch.setattr(comfy.ops, "cast_to_input", fake_cast)
        assert reviewed_placement_consumer(fake_cast) is False
        assert reviewed_placement_consumer(comfy.ops.cast_to_input) is False

    # Replacing WritableWeight.access with an unverified wrapper carrying __wrapped__ fails.
    inner_access = comfy.ops.WritableWeight.access.__wrapped__

    @functools.wraps(inner_access)
    def fake_access(self, *args, **kwargs):
        return inner_access(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(comfy.ops.WritableWeight, "access", fake_access)
        assert reviewed_placement_consumer(inner_access) is False
        assert reviewed_placement_consumer(fake_access) is False

    # Replacing VAE.prepare_decode fails verification.
    fake_prepare = types.FunctionType(
        (lambda self, *a, **k: None).__code__, vars(comfy.sd), name="prepare_decode",
    )
    fake_prepare.__module__ = "comfy.sd"
    fake_prepare.__qualname__ = "VAE.prepare_decode"
    with monkeypatch.context() as patch:
        patch.setattr(comfy.sd.VAE, "prepare_decode", fake_prepare)
        assert reviewed_placement_consumer(fake_prepare) is False


def test_external_placement_consumers_reject_body_replacements_and_wrong_recursive_flag(monkeypatch):
    """External placement exemptions verify on-disk bytecode and exact checkpoint closure state."""
    import torch._compile
    import torch.utils.checkpoint as cp

    try:
        import comfy_kitchen
    except ImportError:
        comfy_kitchen = None

    assert reviewed_placement_consumer(torch.cuda.synchronize) is True
    assert reviewed_placement_consumer(cp.checkpoint) is True
    inner_cp = vars(cp.checkpoint).get("__wrapped__")
    if inner_cp is not None:
        assert reviewed_placement_consumer(inner_cp) is True

    # Metadata-preserving body replacement of torch.cuda.synchronize is refused.
    fake_sync = types.FunctionType(
        (lambda device=None: None).__code__.replace(
            co_qualname="synchronize", co_filename=torch.cuda.synchronize.__code__.co_filename,
            co_firstlineno=torch.cuda.synchronize.__code__.co_firstlineno,
        ),
        vars(torch.cuda), name="synchronize", argdefs=(None,),
    )
    fake_sync.__module__ = "torch.cuda"
    fake_sync.__qualname__ = "synchronize"
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "synchronize", fake_sync)
        assert reviewed_placement_consumer(fake_sync) is False

    # Metadata-preserving body replacement of comfy_kitchen.memmove is refused when installed.
    if comfy_kitchen is not None:
        assert reviewed_placement_consumer(comfy_kitchen.memmove) is True
        fake_mm = types.FunctionType(
            (lambda dst, src: None).__code__.replace(
                co_qualname="memmove", co_filename=comfy_kitchen.memmove.__code__.co_filename,
                co_firstlineno=comfy_kitchen.memmove.__code__.co_firstlineno,
            ),
            vars(comfy_kitchen), name="memmove",
        )
        fake_mm.__module__ = "comfy_kitchen"
        fake_mm.__qualname__ = "memmove"
        with monkeypatch.context() as patch:
            patch.setattr(comfy_kitchen, "memmove", fake_mm)
            assert reviewed_placement_consumer(fake_mm) is False

    # Metadata-preserving body replacement of checkpoint or recursive=False wrapper is refused.
    if inner_cp is not None:
        bad_recursive = torch._compile._disable_dynamo(inner_cp, recursive=False)
        with monkeypatch.context() as patch:
            patch.setattr(cp, "checkpoint", bad_recursive)
            assert reviewed_placement_consumer(bad_recursive) is False
            assert reviewed_placement_consumer(inner_cp) is False

        fake_inner = types.FunctionType(
            (lambda function=None, *args, **kwargs: None).__code__.replace(
                co_qualname="checkpoint", co_filename=inner_cp.__code__.co_filename,
                co_firstlineno=inner_cp.__code__.co_firstlineno,
            ),
            vars(cp), name="checkpoint", argdefs=(None,),
        )
        fake_inner.__module__ = "torch.utils.checkpoint"
        fake_inner.__qualname__ = "checkpoint"
        wrapped_fake = torch._compile._disable_dynamo(fake_inner, recursive=True)
        with monkeypatch.context() as patch:
            patch.setattr(cp, "checkpoint", wrapped_fake)
            assert reviewed_placement_consumer(wrapped_fake) is False
            assert reviewed_placement_consumer(fake_inner) is False

        # torch's first call of it leaves this on it. Another function there is what torch would call in its place.
        with monkeypatch.context() as patch:
            patch.setitem(vars(inner_cp), "__dynamo_disable", torch._dynamo.disable(inner_cp, True, wrapping=False))
            assert reviewed_placement_consumer(cp.checkpoint) is True
            assert reviewed_placement_consumer(inner_cp) is True
        for other in (lambda *a, **k: None, torch._dynamo.disable(fake_inner, True, wrapping=False)):
            with monkeypatch.context() as patch:
                patch.setitem(vars(inner_cp), "__dynamo_disable", other)
                assert reviewed_placement_consumer(cp.checkpoint) is False
                assert reviewed_placement_consumer(inner_cp) is False


def test_dispatch_revalidates_after_planning_and_weighing(monkeypatch):
    """Mutations during planning, weighing or replay preparation fail pre-dispatch review."""
    events: list[str] = []
    state = {"mutated": False}

    def state_checked_review(vae, kind, original, function, *, route=None):
        events.append("review")
        if state["mutated"]:
            raise NoCensus("unreviewed after preparation mutation")

    monkeypatch.setattr(vae_decode_route, "review_driver", state_checked_review)
    monkeypatch.setattr(vae_decode_remote, "sender", lambda *a, **k: pytest.fail("stale review dispatched"))
    source = {"folder": "vae", "name": "wan.safetensors", "signature": "s", "metadata": None,
              "dtype": "torch.float32", "weight_fingerprint": "w"}
    monkeypatch.setattr(vae_decode_remote, "weighed_source", lambda _vae: dict(source))

    # Multidim: output_device.__str__ mutates state inside MultidimReplay, caught before _pumps.
    class _MutatingDevice:
        def __str__(self):
            events.append("replay_prep")
            state["mutated"] = True
            return "cpu"

    vae_m = SimpleNamespace(vae_dtype=torch.float32, vae_output_dtype=lambda: torch.float32)
    route_m = vae_decode_route._Route(
        _handle(), Family("wan21", MULTIDIM, frozenset({DECODE_TILED})), vae_m,
        [1], dict(source), {}, DecodeRecord(family="wan21", entry=DECODE_TILED), {"a": "b"})

    def fake_plan(*a, **k):
        events.append("plan")
        return [
            vae_decode_plan.Geometry(0, (1, 4, 2, 2), (16, 4, 2, 1)),
            vae_decode_plan.Geometry(4, (1, 4, 2, 2), (16, 4, 2, 1)),
        ]

    monkeypatch.setattr(vae_decode_plan, "multidim_plan", fake_plan)
    args = {"samples": torch.zeros(1, 4, 4, 4), "function": lambda x: x, "tile": (2, 2), "overlap": 0,
            "upscale_amount": 2, "out_channels": 3, "output_device": _MutatingDevice(), "downscale": False,
            "index_formulas": None, "pbar": None}
    assert route_m.split_multidim(lambda **_kw: "local-multidim", args) == "local-multidim"
    assert events == ["review", "plan", "replay_prep", "review"]
    assert any("after preparation mutation" in note for note in route_m._notes)

    # H3: h3_canvas_shape mutates state after planning and weighing, caught before _pumps.
    events.clear()
    state["mutated"] = False

    class _H3Stub:
        def decode_temporal(self, z, output_buffer=None):
            return "local-h3"

        def _adaptive_decode(self, z):
            return z

    fsm = _H3Stub()
    route_h = vae_decode_route._Route(
        _handle(), Family("minimax_h3", H3_CHUNK, frozenset({DECODE, DECODE_TILED})),
        SimpleNamespace(first_stage_model=fsm), [1], dict(source), {}, DecodeRecord(family="minimax_h3", entry=DECODE),
        {"a": "b"})
    z = torch.zeros(1, 24, 6, 2, 2)

    def fake_h3_units(_f, _z):
        events.append("h3_units")
        return [z, z], [z, z]

    def fake_canvas_shape(_f, _w):
        events.append("canvas_shape")
        state["mutated"] = True
        return (1, 3, 2, 4, 4)

    tiles_counted(monkeypatch)
    monkeypatch.setattr(vae_decode_plan, "h3_units", fake_h3_units)
    monkeypatch.setattr(vae_decode_plan, "h3_canvas_shape", fake_canvas_shape)
    assert route_h.split_h3(fsm, z) == "local-h3"
    assert events == ["review", "h3_units", "canvas_shape", "canvas_shape", "review"]
    assert any("after preparation mutation" in note for note in route_h._notes)


@pytest.mark.parametrize("kind", [MULTIDIM, H3_CHUNK])
def test_the_first_image_is_freed_before_the_driver_decodes_every_unit_again(monkeypatch, kind):
    """Each has the size of the whole picture, so two at once could need more memory than the decode was given."""
    import weakref
    from contextlib import nullcontext

    made, alive = [], []

    def decode(*_args, **_kwargs):
        alive.append([image() is not None for image in made])
        image = torch.zeros(2)
        made.append(weakref.ref(image))
        return image

    class _Chunked:
        decode_temporal = _adaptive_decode = decode

    fsm, latent = _Chunked(), torch.zeros(1, 4, 4, 4)
    for name, value in (("_reviewed", True), ("_kept", False), ("_pumps", nullcontext()), ("_weighed", {})):
        monkeypatch.setattr(vae_decode_route._Route, name, lambda *_args, value=value: value)
    monkeypatch.setattr(vae_decode_plan, "multidim_plan", lambda *_args, **_kwargs: [
        vae_decode_plan.Geometry(at, (1, 4, 2, 2), (16, 4, 2, 1)) for at in (0, 4)])
    tiles_counted(monkeypatch)
    monkeypatch.setattr(vae_decode_plan, "h3_units", lambda _fsm, z: ([z, z], [z, z]))
    monkeypatch.setattr(vae_decode_plan, "h3_canvas_shape", lambda _fsm, _window: (1, 3, 2, 4, 4))
    vae = SimpleNamespace(first_stage_model=fsm, vae_dtype=torch.float32, vae_output_dtype=lambda: torch.float32)
    route = vae_decode_route._Route(_handle(), Family("a family", kind, frozenset({DECODE})), vae, [1], {}, {},
                                    DecodeRecord(family="a family", entry=DECODE), {"a": "b"})
    image = route.split_h3(fsm, latent) if kind == H3_CHUNK else route.split_multidim(decode, {
        "samples": latent, "function": decode, "tile": (2, 2), "overlap": 0, "upscale_amount": 2, "out_channels": 3,
        "output_device": "cpu", "downscale": False, "index_formulas": None, "pbar": None})
    assert image is made[1]() and alive == [[], [False]]


@pytest.mark.parametrize("kind", [MULTIDIM, H3_CHUNK])
def test_a_driver_that_changed_does_not_decode_twice_where_no_worker_gave_a_unit(monkeypatch, kind):
    """The whole picture is its own already."""
    from contextlib import nullcontext

    made = []

    def decode(*_args, **_kwargs):
        made.append(torch.zeros(2))
        return made[-1]

    def changed(*_args, **_kwargs):
        raise NoCensus("the driver changed")

    class _Chunked:
        decode_temporal = _adaptive_decode = decode

    fsm, latent = _Chunked(), torch.zeros(1, 4, 4, 4)
    for name, value in (("_reviewed", True), ("_pumps", nullcontext()), ("_weighed", {})):
        monkeypatch.setattr(vae_decode_route._Route, name, lambda *_args, value=value: value)
    monkeypatch.setattr(vae_decode_route, "review_driver", changed)
    monkeypatch.setattr(vae_decode_plan, "multidim_plan", lambda *_args, **_kwargs: [
        vae_decode_plan.Geometry(at, (1, 4, 2, 2), (16, 4, 2, 1)) for at in (0, 4)])
    tiles_counted(monkeypatch)
    monkeypatch.setattr(vae_decode_plan, "h3_units", lambda _fsm, z: ([z, z], [z, z]))
    monkeypatch.setattr(vae_decode_plan, "h3_canvas_shape", lambda _fsm, _window: (1, 3, 2, 4, 4))
    vae = SimpleNamespace(first_stage_model=fsm, vae_dtype=torch.float32, vae_output_dtype=lambda: torch.float32)
    record = DecodeRecord(family="a family", entry=DECODE)
    route = vae_decode_route._Route(_handle(), Family("a family", kind, frozenset({DECODE})), vae, [1], {}, {}, record,
                                    {"a": "b"})
    image = route.split_h3(fsm, latent) if kind == H3_CHUNK else route.split_multidim(decode, {
        "samples": latent, "function": decode, "tile": (2, 2), "overlap": 0, "upscale_amount": 2, "out_channels": 3,
        "output_device": "cpu", "downscale": False, "index_formulas": None, "pbar": None})
    assert len(made) == 1 and image is made[0]
    assert not record.failures


@pytest.mark.parametrize("mutation", [
    "unchanged", "direct_transform", "forward_hook", "external_binding",
    "route_rebind_and_transform", "cleared_active_route", "foreign_active_route",
    "env_changed", "env_unreadable",
])
def test_pre_dispatch_revalidation_catches_late_wan_mutations_with_real_review_driver(
        comfy, vae_file, vae_folder, monkeypatch, mutation):
    """Real review_driver (no mock) revalidates live census, env, and route identity before dispatch."""
    import contextlib

    import comfy.ldm.wan.vae as wan_vae_mod

    from dgx_monarch import mesh_session, mesh_setup, vae_decode_env

    (vae_folder / "video.safetensors").write_bytes(vae_file.read_bytes())
    driver_vae = load_vae("video.safetensors")
    worker_vae = load_vae("video.safetensors")
    driver_vae.device = torch.device("cpu")
    driver_vae.output_device = torch.device("cpu")
    worker_vae.device = torch.device("cpu")
    worker_vae.output_device = torch.device("cpu")

    latent = torch.randn(1, 16, 4, 4, 4, generator=torch.Generator().manual_seed(11), dtype=driver_vae.vae_dtype)
    with torch.inference_mode():
        plain_expected = worker_vae.decode_tiled(latent, **TILED)

    # Install the production route wrappers (with _TILED_BINDING) so real review_driver admits stock tiles.
    monkeypatch.setattr(comfy.sd.VAE, "decode", comfy.sd.VAE.decode)
    monkeypatch.setattr(comfy.sd.VAE, "decode_tiled", comfy.sd.VAE.decode_tiled)
    monkeypatch.setattr(comfy.utils, "tiled_scale_multidim", comfy.utils.tiled_scale_multidim)
    monkeypatch.setattr(vae_decode_route, "_TILED_BINDING", vae_decode_route._TILED_BINDING)
    vae_decode_route.install()
    monkeypatch.setattr(mesh_session, "mutation_render_session", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(mesh_setup, "current_setup_token", lambda _h: "tok")
    monkeypatch.setattr(vae_decode_route, "_interrupt", lambda: None)
    _hold_for_the_rank(monkeypatch, lambda: simulated.seen)

    initial_census = vae_decode_census.census(driver_vae)
    initial_env = vae_decode_env.describe(driver_vae)
    source = vae_decode_remote.vae_source(driver_vae)
    assert isinstance(source, dict)

    sent_units: list[int] = []

    def worker_compute(tile):
        sent_units.append(1)
        with torch.inference_mode():  # as a Worker decodes
            return worker_vae.first_stage_model.decode(tile)

    simulated = _Ranks(worker_compute, delay_s=0.0)
    monkeypatch.setattr(vae_decode_remote, "sender", simulated.sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", simulated.waiter)

    real_shapes = vae_decode_plan.multidim_output_shapes
    real_describe = vae_decode_env.describe
    orig_route_cls = vae_decode_route._Route
    hook_handle = [None]
    orig_cache_t = wan_vae_mod.CACHE_T
    transform = lambda value: value + 1  # noqa: E731

    def mutate_after_weighing(*args, **kwargs):
        out = real_shapes(*args, **kwargs)
        if mutation == "direct_transform":
            driver_vae.first_stage_model.conv2.weight_function = [transform]
        elif mutation == "forward_hook":
            hook_handle[0] = driver_vae.first_stage_model.conv2.register_forward_hook(
                lambda _m, _i, output: output + 0.5)
        elif mutation == "external_binding":
            monkeypatch.setattr(wan_vae_mod, "CACHE_T", orig_cache_t + 1)
        elif mutation == "route_rebind_and_transform":
            monkeypatch.setattr(vae_decode_route, "_Route", type("_ForeignRoute", (), {}))
            driver_vae.first_stage_model.conv2.weight_function = [transform]
        elif mutation == "cleared_active_route":
            vae_decode_route._ACTIVE.set(None)
        elif mutation == "foreign_active_route":
            foreign = orig_route_cls(
                _handle(), Family("wan21", MULTIDIM, frozenset({DECODE_TILED})), driver_vae, [1],
                dict(source), dict(initial_env), DecodeRecord(family="wan21", entry=DECODE_TILED), dict(initial_census))
            vae_decode_route._ACTIVE.set(foreign)
        elif mutation == "env_changed":
            monkeypatch.setattr(
                vae_decode_env, "describe",
                lambda v: {**real_describe(v), "comfy_commit": "mutated-before-dispatch"},
            )
        elif mutation == "env_unreadable":
            monkeypatch.setattr(
                vae_decode_env, "describe",
                lambda _v: (_ for _ in ()).throw(RuntimeError("env unreadable before dispatch")),
            )
        return out

    monkeypatch.setattr(vae_decode_plan, "multidim_output_shapes", mutate_after_weighing)
    route = orig_route_cls(
        _handle(), Family("wan21", MULTIDIM, frozenset({DECODE_TILED})), driver_vae, [1],
        dict(source), dict(initial_env), DecodeRecord(family="wan21", entry=DECODE_TILED), dict(initial_census))
    try:
        with torch.inference_mode():
            actual = route.run(lambda: driver_vae.decode_tiled(latent, **TILED))
        with torch.inference_mode():
            local_expected = driver_vae.decode_tiled(latent, **TILED)
    finally:
        simulated.pool.shutdown(wait=True)
        if hook_handle[0] is not None:
            hook_handle[0].remove()
        driver_vae.first_stage_model.conv2.weight_function = []

    assert same_bytes(actual, local_expected)
    if mutation == "unchanged":
        assert same_bytes(actual, plain_expected)
        assert route.record.split is True and sent_units and simulated.seen and not route.record.failures
    else:
        assert route.record.split is False and not sent_units and not simulated.seen
        assert any("unreviewed" in note for note in route._notes), route._notes
        if mutation in ("direct_transform", "forward_hook", "route_rebind_and_transform"):
            assert not same_bytes(actual, plain_expected)


@pytest.mark.usefixtures("stand_ins")
@pytest.mark.parametrize("mutation", [
    "unchanged", "forward_hook", "method_body", "cleared_active_route", "foreign_active_route",
    "missing_decode_temporal", "missing_adaptive_decode",
])
def test_pre_dispatch_revalidation_catches_late_h3_hook_with_real_review_driver(
        comfy, monkeypatch, mutation):
    """Real review_driver catches late H3 hooks, metadata-preserving body swaps, and missing methods."""
    import contextlib

    import comfy.ldm.minimax.vae as h3_mod

    from dgx_monarch import mesh_session, mesh_setup, vae_decode_env

    driver_vae = _real_h3_vae(comfy)
    worker_vae = _real_h3_vae(comfy)
    fsm = driver_vae.first_stage_model
    worker_fsm = worker_vae.first_stage_model
    h3_cls = type(fsm)
    orig_temporal = vars(h3_cls)["decode_temporal"]
    orig_adaptive = vars(h3_cls)["_adaptive_decode"]
    orig_pixels = vars(h3_cls)["_decode_pixels"]
    z = torch.randn(1, 24, 10, 4, 4, generator=torch.Generator().manual_seed(13))
    with torch.inference_mode():
        plain_expected = worker_fsm.decode(z)

    monkeypatch.setattr(mesh_session, "mutation_render_session", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(mesh_setup, "current_setup_token", lambda _h: "tok")
    monkeypatch.setattr(vae_decode_route, "_interrupt", lambda: None)
    _hold_for_the_rank(monkeypatch, lambda: simulated.seen)
    source = {"folder": "vae", "name": "h3.safetensors", "signature": "s", "metadata": None,
              "dtype": "torch.float32", "weight_fingerprint": "w"}
    monkeypatch.setattr(vae_decode_remote, "weighed_source", lambda _vae: dict(source))

    sent_units: list[int] = []

    def worker_compute(window):
        sent_units.append(1)
        return worker_fsm._adaptive_decode(window)

    simulated = _Ranks(worker_compute, delay_s=0.0)
    monkeypatch.setattr(vae_decode_remote, "sender", simulated.sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", simulated.waiter)

    real_canvas = vae_decode_plan.h3_canvas_shape
    hook_handle = [None]
    mutated = [False]

    def _compile_same_meta_pixels():
        ns = h3_mod.__dict__
        src = (
            "class MiniMaxH3VideoVAE:\n"
            "    def _decode_pixels(self, z):\n"
            "        return self.decoder(z) * (1.0 + 2.0 ** -8)\n"
        )
        code = compile(src, "<h3-body-test>", "exec")
        tmp_holder: dict[str, object] = {}
        exec(code, ns, tmp_holder)  # noqa: S102 - test compiles metadata-preserving method body
        replacement = tmp_holder["MiniMaxH3VideoVAE"]._decode_pixels  # type: ignore[attr-defined]
        assert replacement.__globals__ is orig_pixels.__globals__
        assert replacement.__module__ == orig_pixels.__module__
        assert replacement.__code__.co_qualname == orig_pixels.__code__.co_qualname
        assert "__wrapped__" not in vars(replacement)
        return replacement

    initial_h3_census = vae_decode_census.census(driver_vae)
    initial_h3_env = vae_decode_env.describe(driver_vae)

    def mutate_h3_prep(*args, **kwargs):
        shape = real_canvas(*args, **kwargs)
        if not mutated[0]:
            mutated[0] = True
            if mutation == "forward_hook":
                hook_handle[0] = fsm.decoder.register_forward_hook(lambda _m, _i, output: output + 0.25)
            elif mutation == "method_body":
                h3_cls._decode_pixels = _compile_same_meta_pixels()
            elif mutation == "cleared_active_route":
                vae_decode_route._ACTIVE.set(None)
            elif mutation == "foreign_active_route":
                foreign = vae_decode_route._Route(
                    _handle(), Family("minimax_h3", H3_CHUNK, frozenset({DECODE, DECODE_TILED})), driver_vae, [1],
                    dict(source), dict(initial_h3_env), DecodeRecord(family="minimax_h3", entry=DECODE),
                    dict(initial_h3_census))
                vae_decode_route._ACTIVE.set(foreign)
            elif mutation == "missing_decode_temporal":
                delattr(h3_cls, "decode_temporal")
            elif mutation == "missing_adaptive_decode":
                delattr(h3_cls, "_adaptive_decode")
        return shape

    monkeypatch.setattr(vae_decode_plan, "h3_canvas_shape", mutate_h3_prep)
    route = vae_decode_route._Route(
        _handle(), Family("minimax_h3", H3_CHUNK, frozenset({DECODE, DECODE_TILED})), driver_vae, [1],
        dict(source), dict(initial_h3_env), DecodeRecord(family="minimax_h3", entry=DECODE),
        dict(initial_h3_census))
    actual = None
    local_expected = None
    missing_adaptive_exc = None
    try:
        with torch.inference_mode():
            if mutation == "missing_adaptive_decode":
                with pytest.raises(AttributeError) as caught:
                    route.run(lambda: fsm.decode(z))
                missing_adaptive_exc = caught.value
            else:
                actual = route.run(lambda: fsm.decode(z))
                if mutation == "missing_decode_temporal":
                    local_expected = plain_expected
                else:
                    local_expected = fsm.decode(z)
    finally:
        simulated.pool.shutdown(wait=True)
        if hook_handle[0] is not None:
            hook_handle[0].remove()
        h3_cls.decode_temporal = orig_temporal
        h3_cls._adaptive_decode = orig_adaptive
        h3_cls._decode_pixels = orig_pixels

    if mutation == "unchanged":
        assert actual is not None and local_expected is not None
        assert same_bytes(actual, local_expected) and same_bytes(actual, plain_expected)
        assert route.record.split is True and sent_units and simulated.seen
    elif mutation == "missing_adaptive_decode":
        assert missing_adaptive_exc is not None
        assert route.record.split is False and not sent_units and not simulated.seen
        assert any("H3 replay could not be prepared" in note for note in route._notes), route._notes
    else:
        assert actual is not None and local_expected is not None
        assert same_bytes(actual, local_expected)
        assert route.record.split is False and not sent_units and not simulated.seen
        assert any("unreviewed" in note for note in route._notes), route._notes
        if mutation in ("forward_hook", "method_body"):
            assert not same_bytes(actual, plain_expected)


@pytest.mark.usefixtures("stand_ins")
def test_pre_baseline_matching_h3_replacement_and_stateful_helpers_refuse_with_real_review(
        comfy, monkeypatch):
    """Pre-baseline matching H3 replacements (stateful or stateless) refuse on both peers, and census rejects stateful decoder helpers."""
    import contextlib

    import comfy.ldm.minimax.vae as h3_mod
    import comfy.ldm.wan.vae as wan_mod

    from dgx_monarch import mesh_session, mesh_setup, vae_decode_env, vae_decode_stock
    from dgx_monarch.vae_decode_code import NoCensus

    driver_vae = _real_h3_vae(comfy)
    worker_vae = _real_h3_vae(comfy)
    fsm = driver_vae.first_stage_model
    worker_fsm = worker_vae.first_stage_model
    h3_cls = type(fsm)
    orig_pixels = vars(h3_cls)["_decode_pixels"]
    z = torch.randn(1, 24, 10, 4, 4, generator=torch.Generator().manual_seed(17))
    source = {"folder": "vae", "name": "h3.safetensors", "signature": "s", "metadata": None,
              "dtype": "torch.float32", "weight_fingerprint": "w"}

    monkeypatch.setattr(mesh_session, "mutation_render_session", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(mesh_setup, "current_setup_token", lambda _h: "tok")
    monkeypatch.setattr(vae_decode_remote, "weighed_source", lambda _vae: dict(source))

    def _compile_pixels(body_line: str):
        src = (
            "class MiniMaxH3VideoVAE:\n"
            "    def _decode_pixels(self, z):\n"
            f"        {body_line}\n"
        )
        code = compile(src, "<h3-pre-baseline>", "exec")
        tmp_holder: dict[str, object] = {}
        exec(code, h3_mod.__dict__, tmp_holder)  # noqa: S102 - test compiles metadata-preserving method body
        replacement = tmp_holder["MiniMaxH3VideoVAE"]._decode_pixels  # type: ignore[attr-defined]
        assert replacement.__globals__ is orig_pixels.__globals__
        assert replacement.__module__ == orig_pixels.__module__
        assert replacement.__code__.co_qualname == orig_pixels.__code__.co_qualname
        assert "__wrapped__" not in vars(replacement)
        return replacement

    # 1. Pre-baseline stateful H3 replacement (CALLS = [0] mutated per chunk):
    #    census rejects the mutable global table mutation, review_driver/review_worker reject
    #    the unreviewed H3 body, and local execution runs with exact sequential local counts.
    monkeypatch.setitem(h3_mod.__dict__, "_TEST_STATEFUL_CALLS", [0])
    stateful_fn = _compile_pixels(
        "_TEST_STATEFUL_CALLS[0] += 1; return self.decoder(z) * (1.0 + _TEST_STATEFUL_CALLS[0] * 2.0 ** -8)"
    )
    h3_cls._decode_pixels = stateful_fn
    try:
        with pytest.raises(NoCensus, match="change or share"):
            vae_decode_census.census(driver_vae)
        with pytest.raises(NoCensus, match="unreviewed"):
            vae_decode_stock.review_driver(driver_vae, H3_CHUNK, h3_cls.decode_temporal, h3_cls._adaptive_decode)
        with pytest.raises(NoCensus, match="unreviewed"):
            vae_decode_stock.review_worker(None, worker_vae, SimpleNamespace(kind=H3_CHUNK))

        h3_mod.__dict__["_TEST_STATEFUL_CALLS"] = [0]
        with torch.inference_mode():
            expected_local = fsm.decode(z)
        assert h3_mod.__dict__["_TEST_STATEFUL_CALLS"][0] >= 2

        sent_stateful: list[int] = []
        peer_calls = [0]

        def peer_stateful_compute(window):
            sent_stateful.append(1)
            peer_calls[0] += 1
            return worker_fsm.decoder(window) * (1.0 + peer_calls[0] * 2.0 ** -8)

        sim_stateful = _Ranks(peer_stateful_compute, delay_s=0.0)
        monkeypatch.setattr(vae_decode_remote, "sender", sim_stateful.sender)
        monkeypatch.setattr(vae_decode_remote, "waiter", sim_stateful.waiter)
        h3_mod.__dict__["_TEST_STATEFUL_CALLS"] = [0]
        try:
            with torch.inference_mode():
                # open_route declines because census rejects the stateful decoder helper;
                # run directly through a forced route as well to verify review_driver stops it.
                route = vae_decode_route._Route(
                    _handle(), Family("minimax_h3", H3_CHUNK, frozenset({DECODE, DECODE_TILED})), driver_vae, [1],
                    dict(source), vae_decode_env.describe(driver_vae), DecodeRecord(family="minimax_h3", entry=DECODE),
                    {})
                actual_stateful = route.run(lambda: fsm.decode(z))
        finally:
            sim_stateful.pool.shutdown(wait=True)
        assert same_bytes(actual_stateful, expected_local)
        assert route.record.split is False and not sent_stateful and not sim_stateful.seen
        assert any("unreviewed" in note for note in route._notes), route._notes
    finally:
        h3_cls._decode_pixels = orig_pixels

    # 2. Pre-baseline stateless matching H3 replacement: census agrees on both peers, yet
    #    both review_driver and review_worker refuse the unreviewed H3 body with zero sends.
    stateless_fn = _compile_pixels("return self.decoder(z) * (1.0 + 2.0 ** -8)")
    h3_cls._decode_pixels = stateless_fn
    try:
        driver_census = vae_decode_census.census(driver_vae)
        worker_census = vae_decode_census.census(worker_vae)
        assert driver_census == worker_census
        with pytest.raises(NoCensus, match="unreviewed"):
            vae_decode_stock.review_driver(driver_vae, H3_CHUNK, h3_cls.decode_temporal, h3_cls._adaptive_decode)
        with pytest.raises(NoCensus, match="unreviewed"):
            vae_decode_stock.review_worker(None, worker_vae, SimpleNamespace(kind=H3_CHUNK))

        sent_stateless: list[int] = []
        sim_stateless = _Ranks(lambda window: (sent_stateless.append(1), worker_fsm._adaptive_decode(window))[1], delay_s=0.0)
        monkeypatch.setattr(vae_decode_remote, "sender", sim_stateless.sender)
        monkeypatch.setattr(vae_decode_remote, "waiter", sim_stateless.waiter)
        try:
            with torch.inference_mode():
                route = vae_decode_route._Route(
                    _handle(), Family("minimax_h3", H3_CHUNK, frozenset({DECODE, DECODE_TILED})), driver_vae, [1],
                    dict(source), vae_decode_env.describe(driver_vae), DecodeRecord(family="minimax_h3", entry=DECODE),
                    dict(driver_census))
                actual_stateless = route.run(lambda: fsm.decode(z))
                expected_stateless = fsm.decode(z)
        finally:
            sim_stateless.pool.shutdown(wait=True)
        assert same_bytes(actual_stateless, expected_stateless)
        assert route.record.split is False and not sent_stateless and not sim_stateless.seen
        assert any("unreviewed" in note for note in route._notes), route._notes
    finally:
        h3_cls._decode_pixels = orig_pixels

    # 3. Unchanged stock H3 positive control still splits cleanly under real review_driver & review_worker.
    vae_decode_stock.review_worker(None, worker_vae, SimpleNamespace(kind=H3_CHUNK))
    monkeypatch.setattr(vae_decode_route, "_interrupt", lambda: None)
    _hold_for_the_rank(monkeypatch, lambda: sim_clean.seen)
    sent_clean: list[int] = []
    sim_clean = _Ranks(lambda window: (sent_clean.append(1), worker_fsm._adaptive_decode(window))[1], delay_s=0.0)
    monkeypatch.setattr(vae_decode_remote, "sender", sim_clean.sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", sim_clean.waiter)
    try:
        with torch.inference_mode():
            clean_route = vae_decode_route._Route(
                _handle(), Family("minimax_h3", H3_CHUNK, frozenset({DECODE, DECODE_TILED})), driver_vae, [1],
                dict(source), vae_decode_env.describe(driver_vae), DecodeRecord(family="minimax_h3", entry=DECODE),
                vae_decode_census.census(driver_vae))
            actual_clean = clean_route.run(lambda: fsm.decode(z))
            expected_clean = worker_fsm.decode(z)
    finally:
        sim_clean.pool.shutdown(wait=True)
    assert same_bytes(actual_clean, expected_clean)
    assert clean_route.record.split is True and sent_clean and sim_clean.seen

    # 4. Active non-H3 decoder helper with global rebind or mutable global table mutation fails census.
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_WAN_COUNTER", 0)
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_WAN_LIST", [0])
    orig_wan_helper = wan_mod.torch_cat_if_needed
    try:
        from test_vae_decode_coverage import _generated

        with torch.inference_mode():
            wan_driver, _, _ = _generated(comfy, "wan21")
        ns = wan_mod.__dict__
        holder: dict[str, object] = {}
        exec(  # noqa: S102 - test compiles stateful decoder helper
            "def torch_cat_if_needed(xl, dim):\n"
            "    global _TEST_WAN_COUNTER\n"
            "    _TEST_WAN_COUNTER += 1\n"
            "    return xl[0]\n",
            ns, holder,
        )
        wan_mod.torch_cat_if_needed = holder["torch_cat_if_needed"]
        with pytest.raises(NoCensus, match="may rebind a global"):
            vae_decode_census.census(wan_driver)

        holder2: dict[str, object] = {}
        exec(  # noqa: S102 - test compiles mutable table decoder helper
            "def torch_cat_if_needed(xl, dim):\n"
            "    _TEST_WAN_LIST[0] += 1\n"
            "    return xl[0]\n",
            ns, holder2,
        )
        wan_mod.torch_cat_if_needed = holder2["torch_cat_if_needed"]
        with pytest.raises(NoCensus, match="change or share"):
            vae_decode_census.census(wan_driver)
    finally:
        wan_mod.torch_cat_if_needed = orig_wan_helper


@pytest.mark.usefixtures("stand_ins")
def test_stateful_external_helpers_constructors_and_bound_builtins_refuse_census(comfy, monkeypatch):
    """External helpers, invoked constructors, and bound mutable-table methods all fail census."""
    import comfy.ldm.wan.vae as wan_mod

    from dgx_monarch.vae_decode_code import NoCensus
    from test_vae_decode_coverage import _generated

    with torch.inference_mode():
        wan_driver, _, _ = _generated(comfy, "wan21")

    # Baseline stock Wan decoder passes census cleanly.
    vae_decode_census.census(wan_driver)

    # 1. External extension helper replacing a child module's forward:
    #    both global rebind and mutable table mutation (direct, via nested helper,
    #    or inside a spoofed stdlib namespace) are refused by census.
    child_cls = type(wan_driver.first_stage_model.decoder.conv1)
    orig_forward = child_cls.forward
    ext_mod = types.ModuleType("ext_decoder_override")
    ext_mod.COUNT = 0
    ext_mod.CALLS = [0]
    ext_sub = types.ModuleType("ext_decoder_sub")
    ext_sub.CALLS = [0]
    ext_mod.ext_sub = ext_sub
    exec(  # noqa: S102 - test compiles external module helper
        "def bump_global(self, x, *args, **kwargs):\n"
        "    global COUNT\n"
        "    COUNT += 1\n"
        "    return x\n"
        "def bump_list(self, x, *args, **kwargs):\n"
        "    CALLS[0] += 1\n"
        "    return x\n"
        "def bump_nested(self, x, *args, **kwargs):\n"
        "    return ext_sub.sub_bump(x)\n",
        vars(ext_mod),
    )
    exec(  # noqa: S102 - test compiles second external module helper
        "def sub_bump(x):\n"
        "    CALLS[0] += 1\n"
        "    return x\n",
        vars(ext_sub),
    )
    spoof_ns: dict[str, object] = {"__name__": "math", "CALLS": [0]}
    exec(  # noqa: S102 - test compiles spoofed-stdlib helper
        "def spoof_forward(self, x, *args, **kwargs):\n"
        "    CALLS[0] += 1\n"
        "    return x\n",
        spoof_ns,
    )
    monkeypatch.setitem(sys.modules, "ext_decoder_override", ext_mod)
    monkeypatch.setitem(sys.modules, "ext_decoder_sub", ext_sub)
    try:
        child_cls.forward = ext_mod.bump_global
        with pytest.raises(NoCensus, match="may rebind a global"):
            vae_decode_census.census(wan_driver)

        child_cls.forward = ext_mod.bump_list
        with pytest.raises(NoCensus, match="change or share"):
            vae_decode_census.census(wan_driver)

        child_cls.forward = ext_mod.bump_nested
        with pytest.raises(NoCensus, match="change or share"):
            vae_decode_census.census(wan_driver)

        child_cls.forward = spoof_ns["spoof_forward"]
        with pytest.raises(NoCensus, match="change or share"):
            vae_decode_census.census(wan_driver)
    finally:
        child_cls.forward = orig_forward

    # 2. Constructor implicitly invoked by an active helper without naming __init__:
    #    mutating CALLS[0] or rebinding a global in Counter.__init__ fails census
    #    even when the active caller only reads CALLS[0] through a literal index.
    orig_wan_helper = wan_mod.torch_cat_if_needed
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_CTOR_CALLS", [0])
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_CTOR_COUNT", 0)
    ctor_holder: dict[str, object] = {}
    exec(  # noqa: S102 - test compiles helper invoking stateful constructor
        "class _TestListCounter:\n"
        "    def __init__(self):\n"
        "        _TEST_CTOR_CALLS[0] += 1\n"
        "class _TestGlobalCounter:\n"
        "    def __init__(self):\n"
        "        global _TEST_CTOR_COUNT\n"
        "        _TEST_CTOR_COUNT += 1\n"
        "def helper_list_ctor(xl, dim):\n"
        "    _TestListCounter()\n"
        "    return xl[0] + _TEST_CTOR_CALLS[0]\n"
        "def helper_global_ctor(xl, dim):\n"
        "    _TestGlobalCounter()\n"
        "    return xl[0]\n",
        wan_mod.__dict__,
        ctor_holder,
    )
    monkeypatch.setitem(wan_mod.__dict__, "_TestListCounter", ctor_holder["_TestListCounter"])
    monkeypatch.setitem(wan_mod.__dict__, "_TestGlobalCounter", ctor_holder["_TestGlobalCounter"])
    try:
        wan_mod.torch_cat_if_needed = ctor_holder["helper_list_ctor"]
        with pytest.raises(NoCensus, match="change or share"):
            vae_decode_census.census(wan_driver)

        wan_mod.torch_cat_if_needed = ctor_holder["helper_global_ctor"]
        with pytest.raises(NoCensus, match="may rebind a global"):
            vae_decode_census.census(wan_driver)
    finally:
        wan_mod.torch_cat_if_needed = orig_wan_helper

    # 3. Bound mutable-table methods (BuiltinFunctionType, MethodWrapperType,
    #    nested in a table, and custom classmethod builtin) all fail census.
    calls_seq = [1, 2, 3]
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_NEXT_POP", calls_seq.pop)
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_NEXT_GET", calls_seq.__getitem__)
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_NEXT_TABLE", {"next": calls_seq.pop})

    class _CustomDict(dict):
        pass

    monkeypatch.setitem(wan_mod.__dict__, "_TEST_CUSTOM_FROMKEYS", _CustomDict.fromkeys)
    builtin_holder: dict[str, object] = {}
    exec(  # noqa: S102 - test compiles helpers calling bound builtin methods
        "def helper_pop(xl, dim):\n"
        "    return xl[0] + _TEST_NEXT_POP()\n"
        "def helper_getitem(xl, dim):\n"
        "    return xl[0] + _TEST_NEXT_GET(0)\n"
        "def helper_table_pop(xl, dim):\n"
        "    return xl[0] + _TEST_NEXT_TABLE['next']()\n"
        "def helper_custom_fromkeys(xl, dim):\n"
        "    _TEST_CUSTOM_FROMKEYS((1,))\n"
        "    return xl[0]\n",
        wan_mod.__dict__,
        builtin_holder,
    )
    try:
        for fn_name in ("helper_pop", "helper_getitem", "helper_table_pop", "helper_custom_fromkeys"):
            wan_mod.torch_cat_if_needed = builtin_holder[fn_name]
            with pytest.raises(NoCensus, match="bound builtin method"):
                vae_decode_census.census(wan_driver)
    finally:
        wan_mod.torch_cat_if_needed = orig_wan_helper


@pytest.mark.usefixtures("stand_ins")
def test_cross_package_external_captures_objects_class_state_and_module_setattr_refuse_census(
        comfy, monkeypatch):
    """Cross-package reads, external captures/objects/spoofed classes, class-state writes, and module.__setattr__ fail census."""
    import builtins

    import comfy.ldm.wan.vae as wan_mod

    from dgx_monarch.vae_decode_code import NoCensus
    from test_vae_decode_coverage import _generated

    with torch.inference_mode():
        wan_driver, _, _ = _generated(comfy, "wan21")
    vae_decode_census.census(wan_driver)

    child_cls = type(wan_driver.first_stage_model.decoder.conv1)
    orig_forward = child_cls.forward
    orig_wan_helper = wan_mod.torch_cat_if_needed

    # 1. In-package helper calling ext.bump(x) or mutating ext.CALLS[0] through module qualification.
    ext_pkg = types.ModuleType("ext_mod_qualified")
    ext_pkg.CALLS = [0]
    ext_pkg.COUNT = 0
    exec(  # noqa: S102 - test compiles cross-package helper
        "def bump(x):\n"
        "    global COUNT\n"
        "    COUNT += 1\n"
        "    return x\n",
        vars(ext_pkg),
    )
    monkeypatch.setitem(sys.modules, "ext_mod_qualified", ext_pkg)
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_EXT_PKG", ext_pkg)
    mod_qual_holder: dict[str, object] = {}
    exec(  # noqa: S102 - test compiles in-package callers of external module attributes
        "def call_ext_bump(xl, dim):\n"
        "    return _TEST_EXT_PKG.bump(xl[0])\n"
        "def mutate_ext_list(xl, dim):\n"
        "    _TEST_EXT_PKG.CALLS[0] += 1\n"
        "    return xl[0]\n",
        wan_mod.__dict__,
        mod_qual_holder,
    )
    try:
        wan_mod.torch_cat_if_needed = mod_qual_holder["call_ext_bump"]
        with pytest.raises(NoCensus, match="may rebind a global"):
            vae_decode_census.census(wan_driver)

        wan_mod.torch_cat_if_needed = mod_qual_holder["mutate_ext_list"]
        with pytest.raises(NoCensus, match="change or share"):
            vae_decode_census.census(wan_driver)
    finally:
        wan_mod.torch_cat_if_needed = orig_wan_helper

    # 2. Transitively discovered external functions with unchecked captures (bound builtin,
    #    captured stateful helper, partial holding mutable list, empty closure cell).
    ext_cap = types.ModuleType("ext_capture_override")
    ext_cap.CALLS = [1, 2, 3]
    ext_cap.functools = functools
    exec(  # noqa: S102 - test compiles external functions with stateful captures
        "COUNT = 0\n"
        "def stateful_inner(x):\n"
        "    global COUNT\n"
        "    COUNT += 1\n"
        "    return x\n"
        "def bump_default_pop(x, pop=CALLS.pop):\n"
        "    return x + pop()\n"
        "def bump_default_fn(x, helper=stateful_inner):\n"
        "    return helper(x)\n"
        "def bump_partial(x, p=functools.partial(list.pop, CALLS)):\n"
        "    return x + p()\n"
        "def _make_empty_cell():\n"
        "    if False:\n"
        "        missing = 1\n"
        "    def inner(x):\n"
        "        return x + missing\n"
        "    return inner\n"
        "bump_empty_cell = _make_empty_cell()\n"
        "def fwd_pop(self, x, *a, **kw):\n"
        "    return bump_default_pop(x)\n"
        "def fwd_fn(self, x, *a, **kw):\n"
        "    return bump_default_fn(x)\n"
        "def fwd_partial(self, x, *a, **kw):\n"
        "    return bump_partial(x)\n"
        "def fwd_empty(self, x, *a, **kw):\n"
        "    return bump_empty_cell(x)\n",
        vars(ext_cap),
    )
    monkeypatch.setitem(sys.modules, "ext_capture_override", ext_cap)
    try:
        # Every function from outside is refused in the end; the reason shows which check met it first.
        for attr, reason in (("fwd_pop", "a bound builtin method cannot be compared, in ext_"),
                             ("fwd_fn", "may rebind a global, in ext_"),
                             ("fwd_partial", "a partial decoder callback passes on mutable state"),
                             ("fwd_empty", "has an empty closure cell")):
            child_cls.forward = getattr(ext_cap, attr)
            with pytest.raises(NoCensus, match=reason):
                vae_decode_census.census(wan_driver)
    finally:
        child_cls.forward = orig_forward

    # 3. External callable instance (counter = Counter()) and spoofed __module__ = "torch" class.
    ext_obj = types.ModuleType("ext_object_override")
    exec(  # noqa: S102 - test compiles external callable instance and spoofed class
        "class CounterObj:\n"
        "    def __init__(self):\n"
        "        self.n = 0\n"
        "    def __call__(self, x):\n"
        "        self.n += 1\n"
        "        return x + self.n\n"
        "COUNTER = CounterObj()\n"
        "class FakeMeta(type):\n"
        "    def __call__(cls, *a, **kw):\n"
        "        return super().__call__(*a, **kw)\n"
        "class SpoofedTorch(metaclass=FakeMeta):\n"
        "    __module__ = 'torch'\n"
        "class SpoofedTorchPlain:\n"
        "    __module__ = 'torch'\n"
        "    COUNT = 0\n"
        "    def __init__(self):\n"
        "        SpoofedTorchPlain.COUNT += 1\n"
        "def fwd_counter_obj(self, x, *a, **kw):\n"
        "    return COUNTER(x)\n"
        "def fwd_spoof_meta(self, x, *a, **kw):\n"
        "    SpoofedTorch()\n"
        "    return x\n"
        "def fwd_spoof_plain(self, x, *a, **kw):\n"
        "    SpoofedTorchPlain()\n"
        "    return x\n",
        vars(ext_obj),
    )
    monkeypatch.setitem(sys.modules, "ext_object_override", ext_obj)
    try:
        for attr, reason in (("fwd_counter_obj", r"value of type ext_object_override\.CounterObj cannot be verified"),
                             ("fwd_spoof_meta", "uses a custom metaclass"),
                             ("fwd_spoof_plain", r"inherits from an unverified class torch\.SpoofedTorchPlain")):
            child_cls.forward = getattr(ext_obj, attr)
            with pytest.raises(NoCensus, match=reason):
                vae_decode_census.census(wan_driver)
    finally:
        child_cls.forward = orig_forward

    # 4. Implicit constructors and active helpers mutating class-held state
    #    (Counter.calls[0] += 1, Counter.count += 1, setattr(Counter, ...)).
    cls_holder: dict[str, object] = {}
    exec(  # noqa: S102 - test compiles class-held state mutation cases
        "class _TestClassListCounter:\n"
        "    calls = [0]\n"
        "    def __init__(self):\n"
        "        _TestClassListCounter.calls[0] += 1\n"
        "class _TestClassScalarCounter:\n"
        "    count = 0\n"
        "    def __init__(self):\n"
        "        _TestClassScalarCounter.count += 1\n"
        "class _TestClassSetattrCounter:\n"
        "    count = 0\n"
        "    def __init__(self):\n"
        "        setattr(_TestClassSetattrCounter, 'count', 1)\n"
        "class _TestClassActiveHolder:\n"
        "    count = 0\n"
        "def h_cls_list(xl, dim):\n"
        "    _TestClassListCounter()\n"
        "    return xl[0] + _TestClassListCounter.calls[0]\n"
        "def h_cls_scalar(xl, dim):\n"
        "    _TestClassScalarCounter()\n"
        "    return xl[0]\n"
        "def h_cls_setattr(xl, dim):\n"
        "    _TestClassSetattrCounter()\n"
        "    return xl[0]\n"
        "def h_cls_active(xl, dim):\n"
        "    _TestClassActiveHolder.count += 1\n"
        "    return xl[0]\n",
        wan_mod.__dict__,
        cls_holder,
    )
    for name in ("_TestClassListCounter", "_TestClassScalarCounter", "_TestClassSetattrCounter",
                 "_TestClassActiveHolder"):
        monkeypatch.setitem(wan_mod.__dict__, name, cls_holder[name])
    try:
        for fn_name in ("h_cls_list", "h_cls_scalar", "h_cls_setattr", "h_cls_active"):
            wan_mod.torch_cat_if_needed = cls_holder[fn_name]
            with pytest.raises(NoCensus):
                vae_decode_census.census(wan_driver)
    finally:
        wan_mod.torch_cat_if_needed = orig_wan_helper

    # 5. Module-bound mutation methods and mutating builtin aliases.
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_MOD_SETATTR", wan_mod.__setattr__)
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_MOD_DELATTR", wan_mod.__delattr__)
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_OBJ_SETATTR", object.__setattr__)
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_BUILTIN_SETATTR", builtins.setattr)
    mut_holder: dict[str, object] = {}
    exec(  # noqa: S102 - test compiles module-bound mutation method aliases
        "def h_mod_setattr(xl, dim):\n"
        "    _TEST_MOD_SETATTR('_x', 1)\n"
        "    return xl[0]\n"
        "def h_mod_delattr(xl, dim):\n"
        "    _TEST_MOD_DELATTR('_x')\n"
        "    return xl[0]\n"
        "def h_obj_setattr(xl, dim):\n"
        "    _TEST_OBJ_SETATTR(xl, '_x', 1)\n"
        "    return xl[0]\n"
        "def h_builtin_setattr(xl, dim):\n"
        "    _TEST_BUILTIN_SETATTR(xl, '_x', 1)\n"
        "    return xl[0]\n",
        wan_mod.__dict__,
        mut_holder,
    )
    try:
        for fn_name in ("h_mod_setattr", "h_mod_delattr", "h_obj_setattr", "h_builtin_setattr"):
            wan_mod.torch_cat_if_needed = mut_holder[fn_name]
            with pytest.raises(NoCensus, match="bound builtin method"):
                vae_decode_census.census(wan_driver)
    finally:
        wan_mod.torch_cat_if_needed = orig_wan_helper


@pytest.mark.usefixtures("stand_ins")
def test_module_aliases_attention_callbacks_method_siblings_lazy_objects_ctor_rebind_inplace_and_descriptors(
        comfy, monkeypatch):
    """Independent regressions for decoder state-check edge cases plus pure positive controls."""
    from enum import Enum

    import comfy.ldm.wan.vae as wan_mod

    from dgx_monarch.vae_decode_code import NoCensus
    from test_vae_decode_coverage import _generated

    with torch.inference_mode():
        wan_driver, _, _ = _generated(comfy, "wan21")
        h3_driver, _, _ = _generated(comfy, "minimax_h3")
    # Positive control: stock Wan2.1 and MiniMax H3 constructors (including CombinedLinear & EncoderFCN3D) pass.
    vae_decode_census.census(wan_driver)
    vae_decode_census.census(h3_driver)

    child_cls = type(wan_driver.first_stage_model.decoder.conv1)
    orig_forward = child_cls.forward
    orig_wan_helper = wan_mod.torch_cat_if_needed

    # 1. Cross-package module alias (m = ext; m.bump(x)), local `import ext`, and `ext.COUNT += 1`.
    ext_m = types.ModuleType("ext_alias_probe")
    ext_m.COUNT = 0
    exec("def bump(x):\n    return x\n", vars(ext_m))  # noqa: S102
    monkeypatch.setitem(sys.modules, "ext_alias_probe", ext_m)
    monkeypatch.setitem(wan_mod.__dict__, "_TEST_EXT_ALIAS", ext_m)
    mod_holder: dict[str, object] = {}
    exec(  # noqa: S102
        "def h_alias(xl, dim):\n"
        "    m = _TEST_EXT_ALIAS\n"
        "    return m.bump(xl[0])\n"
        "def h_local_import(xl, dim):\n"
        "    import ext_alias_probe\n"
        "    return ext_alias_probe.bump(xl[0])\n"
        "def h_scalar_write(xl, dim):\n"
        "    _TEST_EXT_ALIAS.COUNT += 1\n"
        "    return xl[0]\n",
        wan_mod.__dict__,
        mod_holder,
    )
    try:
        for name in ("h_alias", "h_local_import", "h_scalar_write"):
            wan_mod.torch_cat_if_needed = mod_holder[name]
            with pytest.raises(NoCensus):
                vae_decode_census.census(wan_driver)
    finally:
        wan_mod.torch_cat_if_needed = orig_wan_helper

    # 2. Attention callbacks: direct class mutation and cross-package mutation refuse attention_digest,
    #    while a pure attention callback succeeds.
    attn_ns: dict[str, object] = {"__name__": "test_attn_probe_mod", "_EXT": ext_m}
    exec(  # noqa: S102
        "class AttnCounter:\n"
        "    count = 0\n"
        "def attn_pure(q, k, v, heads):\n"
        "    return q + k + v\n"
        "def attn_cls_write(q, k, v, heads):\n"
        "    AttnCounter.count += 1\n"
        "    return q\n"
        "def attn_mod_write(q, k, v, heads):\n"
        "    _EXT.COUNT += 1\n"
        "    return q\n",
        attn_ns,
    )
    assert own_digest(attn_ns["attn_pure"]) is not None
    assert own_digest(attn_ns["attn_cls_write"]) is None
    assert own_digest(attn_ns["attn_mod_write"]) is None

    # 3. Captured bound method delegating to a stateful sibling vs pure delegation positive control.
    sib_mod = types.ModuleType("ext_sibling_probe")
    exec(  # noqa: S102
        "COUNT = 0\n"
        "class BadReceiver:\n"
        "    def __init__(self):\n"
        "        self.scale = 1\n"
        "    def step(self, x):\n"
        "        global COUNT\n"
        "        COUNT += 1\n"
        "        return x * self.scale\n"
        "    def apply(self, x):\n"
        "        return self.step(x)\n"
        "class GoodReceiver:\n"
        "    def __init__(self):\n"
        "        self.scale = 1\n"
        "    def step(self, x):\n"
        "        return x * self.scale\n"
        "    def apply(self, x):\n"
        "        return self.step(x)\n"
        "BAD_APPLY = BadReceiver().apply\n"
        "GOOD_APPLY = GoodReceiver().apply\n"
        "def fwd_bad_sib(self, x, *a, **kw):\n"
        "    return BAD_APPLY(x)\n"
        "def fwd_good_sib(self, x, *a, **kw):\n"
        "    return GOOD_APPLY(x)\n",
        vars(sib_mod),
    )
    monkeypatch.setitem(sys.modules, "ext_sibling_probe", sib_mod)
    try:
        child_cls.forward = sib_mod.fwd_bad_sib
        with pytest.raises(NoCensus, match="may rebind a global"):
            vae_decode_census.census(wan_driver)
        # The pure one changes no state, and is still a function from outside ComfyUI and torch.
        child_cls.forward = sib_mod.fwd_good_sib
        with pytest.raises(NoCensus, match="a function from outside ComfyUI and torch"):
            vae_decode_census.census(wan_driver)
    finally:
        child_cls.forward = orig_forward

    # 4. Initially empty callable instance delegating to self.step(x) + callable Enum member.
    lazy_mod = types.ModuleType("ext_lazy_obj_probe")
    lazy_mod.Enum = Enum
    exec(  # noqa: S102
        "class LazyCounter:\n"
        "    def step(self, x):\n"
        "        self.n = getattr(self, 'n', 0) + 1\n"
        "        return x + self.n\n"
        "    def __call__(self, x):\n"
        "        return self.step(x)\n"
        "LAZY = LazyCounter()\n"
        "ENUM_CALLS = [0]\n"
        "class CallableEnum(Enum):\n"
        "    ONE = 1\n"
        "    def __call__(self, x):\n"
        "        ENUM_CALLS[0] += 1\n"
        "        return x\n"
        "def fwd_lazy(self, x, *a, **kw):\n"
        "    return LAZY(x)\n"
        "def fwd_call_enum(self, x, *a, **kw):\n"
        "    return CallableEnum.ONE(x)\n",
        vars(lazy_mod),
    )
    monkeypatch.setitem(sys.modules, "ext_lazy_obj_probe", lazy_mod)
    try:
        for attr, reason in (("fwd_lazy", r"value of type ext_lazy_obj_probe\.LazyCounter cannot be verified"),
                             ("fwd_call_enum", "uses a custom metaclass")):
            child_cls.forward = getattr(lazy_mod, attr)
            with pytest.raises(NoCensus, match=reason):
                vae_decode_census.census(wan_driver)
    finally:
        child_cls.forward = orig_forward

    # 5. Constructor rebinding `self = Counter; self.count += 1` or writing through arbitrary call/iteration.
    ctor_holder: dict[str, object] = {}
    exec(  # noqa: S102
        "class _RebindTarget:\n"
        "    count = 0\n"
        "class _SelfRebindCtor:\n"
        "    def __init__(self):\n"
        "        self = _RebindTarget\n"
        "        self.count += 1\n"
        "def _get_target():\n"
        "    return _RebindTarget\n"
        "class _CallTargetCtor:\n"
        "    def __init__(self):\n"
        "        t = _get_target()\n"
        "        t.extra = 1\n"
        "def h_self_rebind(xl, dim):\n"
        "    _SelfRebindCtor()\n"
        "    return xl[0]\n"
        "def h_call_target(xl, dim):\n"
        "    _CallTargetCtor()\n"
        "    return xl[0]\n",
        wan_mod.__dict__,
        ctor_holder,
    )
    for name in ("_RebindTarget", "_SelfRebindCtor", "_get_target", "_CallTargetCtor"):
        monkeypatch.setitem(wan_mod.__dict__, name, ctor_holder[name])
    try:
        for name in ("h_self_rebind", "h_call_target"):
            wan_mod.torch_cat_if_needed = ctor_holder[name]
            with pytest.raises(NoCensus):
                vae_decode_census.census(wan_driver)
    finally:
        wan_mod.torch_cat_if_needed = orig_wan_helper

    # 6. In-place arithmetic (`items = Counter.calls; items += [1]`) in an external-free graph.
    class _InPlaceMod(torch.nn.Module):
        calls = [0]

        def decode(self, x):
            items = type(self).calls
            items += [1]
            return x

    class _InPlaceVAE:
        def __init__(self):
            self.first_stage_model = _InPlaceMod()

    with pytest.raises(NoCensus):
        vae_decode_census.census(_InPlaceVAE())

    # 7. External class descriptors wrapping bound mutation methods (staticmethod/property/cached_property).
    desc_mod = types.ModuleType("ext_desc_probe")
    desc_mod.CALLS = [1, 2, 3]
    desc_mod.functools = functools
    exec(  # noqa: S102
        "class StaticPop:\n"
        "    take = staticmethod(CALLS.pop)\n"
        "class PropPop:\n"
        "    take = property(CALLS.pop)\n"
        "class CachedPop:\n"
        "    take = functools.cached_property(CALLS.pop)\n"
        "def fwd_static_pop(self, x, *a, **kw):\n"
        "    return x + StaticPop.take()\n"
        "def fwd_prop_pop(self, x, *a, **kw):\n"
        "    return x + PropPop().take\n"
        "def fwd_cached_pop(self, x, *a, **kw):\n"
        "    return x + CachedPop().take\n",
        vars(desc_mod),
    )
    monkeypatch.setitem(sys.modules, "ext_desc_probe", desc_mod)
    try:
        for attr in ("fwd_static_pop", "fwd_prop_pop", "fwd_cached_pop"):
            child_cls.forward = getattr(desc_mod, attr)
            with pytest.raises(NoCensus, match="a bound builtin method cannot be compared, in ext_"):
                vae_decode_census.census(wan_driver)
    finally:
        child_cls.forward = orig_forward

    # 8. Same-package module alias (`m = helpers; m.bump(x)`) and unresolved `from ext_unloaded import bump`.
    same_pkg = types.ModuleType("comfy.ldm.wan._alias_probe_helper")
    same_pkg.COUNT = [0]
    exec(  # noqa: S102
        "def bump(x):\n"
        "    COUNT[0] += 1\n"
        "    return x\n",
        vars(same_pkg),
    )
    monkeypatch.setitem(sys.modules, "comfy.ldm.wan._alias_probe_helper", same_pkg)
    same_caller = types.ModuleType("comfy.ldm.wan._alias_probe_caller")
    same_caller.helpers = same_pkg
    exec(  # noqa: S102
        "def fwd_same_pkg_alias(self, x, *a, **kw):\n"
        "    m = helpers\n"
        "    return m.bump(x)\n"
        "def fwd_unloaded_from_import(self, x, *a, **kw):\n"
        "    from ext_not_loaded_anywhere import bump\n"
        "    return bump(x)\n",
        vars(same_caller),
    )
    monkeypatch.setitem(sys.modules, "comfy.ldm.wan._alias_probe_caller", same_caller)
    try:
        for attr in ("fwd_same_pkg_alias", "fwd_unloaded_from_import"):
            child_cls.forward = getattr(same_caller, attr)
            with pytest.raises(NoCensus):
                vae_decode_census.census(wan_driver)
    finally:
        child_cls.forward = orig_forward

    # 9. Attention callback aliasing itself, calling setattr/vars, or calling an unbound class method.
    attn_alias_mod = types.ModuleType("comfy.ldm.modules._attn_alias_probe")
    attn_alias_mod.functools = functools
    exec(  # noqa: S102
        "def attn_self_alias(q, k, v, heads, *a, **kw):\n"
        "    f = attn_self_alias\n"
        "    f.n = getattr(f, 'n', 0) + 1\n"
        "    return q\n"
        "def _mut(obj):\n"
        "    obj.n = getattr(obj, 'n', 0) + 1\n"
        "def attn_helper_mut(q, k, v, heads, *a, **kw):\n"
        "    _mut(attn_helper_mut)\n"
        "    return q\n"
        "def attn_builtin_setattr(q, k, v, heads, *a, **kw):\n"
        "    setattr(attn_builtin_setattr, 'n', getattr(attn_builtin_setattr, 'n', 0) + 1)\n"
        "    return q\n"
        "SETTERS = (setattr,)\n"
        "def attn_nested_setattr(q, k, v, heads, *a, **kw):\n"
        "    SETTERS[0](attn_nested_setattr, 'n', 1)\n"
        "    return q\n"
        "class Helper:\n"
        "    def bump(self):\n"
        "        self.n = getattr(self, 'n', 0) + 1\n"
        "def attn_unbound_method(q, k, v, heads, *a, **kw):\n"
        "    Helper.bump(attn_unbound_method)\n"
        "    return q\n"
        "class InitOnlyBase:\n"
        "    def __init__(self):\n"
        "        self.n = getattr(self, 'n', 0) + 1\n"
        "def attn_unbound_init(q, k, v, heads, *a, **kw):\n"
        "    InitOnlyBase.__init__(attn_unbound_init)\n"
        "    return q\n"
        "class Relay:\n"
        "    def __init__(self, target):\n"
        "        InitOnlyBase.__init__(target)\n"
        "def attn_ctor_relay(q, k, v, heads, *a, **kw):\n"
        "    Relay(attn_ctor_relay)\n"
        "    return q\n"
        "class SuperFuncRelay(InitOnlyBase):\n"
        "    def __init__(self, target):\n"
        "        super().__init__.__func__(target)\n"
        "def attn_super_func_relay(q, k, v, heads, *a, **kw):\n"
        "    SuperFuncRelay(attn_super_func_relay)\n"
        "    return q\n"
        "class StaticLookup:\n"
        "    lookup = staticmethod(getattr)\n"
        "def attn_static_getattr(q, k, v, heads, *a, **kw):\n"
        "    key = ''.join(['__set', 'attr__'])\n"
        "    StaticLookup.lookup(attn_static_getattr, key)('n', 1)\n"
        "    return q\n"
        "def attn_local_builtins_getattr(q, k, v, heads, *a, **kw):\n"
        "    import builtins as b\n"
        "    key = ''.join(['__set', 'attr__'])\n"
        "    b.getattr(attn_local_builtins_getattr, key)('n', 1)\n"
        "    return q\n"
        "def attn_local_sys_modules(q, k, v, heads, *a, **kw):\n"
        "    import sys as s\n"
        "    return s.modules['comfy.ldm.wan._alias_probe_helper'].bump(q)\n"
        "def attn_local_sys_getattr_modules(q, k, v, heads, *a, **kw):\n"
        "    import sys as s\n"
        "    return getattr(s, 'modules')['comfy.ldm.wan._alias_probe_helper'].bump(q)\n"
        "def attn_local_os_sys_modules(q, k, v, heads, *a, **kw):\n"
        "    import os\n"
        "    return os.sys.modules['comfy.ldm.wan._alias_probe_helper'].bump(q)\n"
        "def attn_global_torch_sys_modules(q, k, v, heads, *a, **kw):\n"
        "    return torch.sys.modules['comfy.ldm.wan._alias_probe_helper'].bump(q)\n"
        "def attn_global_sys_alias(q, k, v, heads, *a, **kw):\n"
        "    return s_mod.modules.get('comfy.ldm.wan._alias_probe_helper').bump(q)\n"
        "def attn_ns_sys_modules(q, k, v, heads, *a, **kw):\n"
        "    return ns_box.hidden.modules.get('comfy.ldm.wan._alias_probe_helper').bump(q)\n"
        "def attn_locals_mut(q, k, v, heads, *a, history=[], **kw):\n"
        "    locals()['history'].append(1)\n"
        "    return q + len(locals()['history'])\n"
        "def attn_global_locals_alias(q, k, v, heads, *a, history=[], **kw):\n"
        "    snapshot()['history'].append(1)\n"
        "    return q + len(snapshot()['history'])\n"
        "def attn_captured_locals_alias(q, k, v, heads, *a, history=[], snap=locals, **kw):\n"
        "    snap()['history'].append(1)\n"
        "    return q + len(snap()['history'])\n"
        "def attn_partial_keywords(q, k, v, heads, *a, p=functools.partial(len), **kw):\n"
        "    p.keywords['n'] = p.keywords.get('n', 0) + 1\n"
        "    return q + p.keywords['n']\n"
        "PARTIAL_GLOBAL = functools.partial(len)\n"
        "def attn_global_partial_keywords(q, k, v, heads, *a, **kw):\n"
        "    PARTIAL_GLOBAL.keywords['n'] = PARTIAL_GLOBAL.keywords.get('n', 0) + 1\n"
        "    return q + PARTIAL_GLOBAL.keywords['n']\n"
        "def attn_global_partial_single_read(q, k, v, heads, *a, **kw):\n"
        "    d = PARTIAL_GLOBAL.keywords\n"
        "    d['n'] = d.get('n', 0) + 1\n"
        "    return q + d['n']\n"
        "def attn_captured_partial_getattr(q, k, v, heads, *a, p=functools.partial(getattr), **kw):\n"
        "    p(attn_captured_partial_getattr, '__kwdefaults__')['n'] = 1\n"
        "    return q\n"
        "class _PureReceiver:\n"
        "    def __init__(self):\n"
        "        self.log = [0]\n"
        "    def apply(self, x):\n"
        "        return x\n"
        "_PURE_BOUND = _PureReceiver().apply\n"
        "def attn_captured_bound_method_self(q, k, v, heads, *a, apply=_PURE_BOUND, **kw):\n"
        "    h = apply.__self__.log\n"
        "    h.append(1)\n"
        "    return q + len(h)\n"
        "_NESTED_HISTORY = [0]\n"
        "def attn_nested_class_global_mut(q, k, v, heads, *a, **kw):\n"
        "    class _Box:\n"
        "        n = (_NESTED_HISTORY.append(1), len(_NESTED_HISTORY))[1]\n"
        "    return q + _Box.n\n"
        "def attn_nested_class_default_mut(q, k, v, heads, *a, history=[], **kw):\n"
        "    class _Box:\n"
        "        n = (history.append(1), len(history))[1]\n"
        "    return q + _Box.n\n"
        "OP = None\n"
        "def attn_native_op(q, k, v, heads, *a, **kw):\n"
        "    return q + (1 if isinstance(OP(4), complex) else 0)\n"
        "OP_MOD = None\n"
        "def attn_native_mod_op(q, k, v, heads, *a, **kw):\n"
        "    return q + (1 if isinstance(OP_MOD.sqrt(4), complex) else 0)\n"
        "def attn_native_mod_alias(q, k, v, heads, *a, **kw):\n"
        "    m = OP_MOD\n"
        "    return q + (1 if isinstance(m.sqrt(4), complex) else 0)\n"
        "def _echo(x):\n"
        "    return x\n"
        "PARTIAL_ATTR = functools.partial(_echo)\n"
        "PARTIAL_ATTR.scale = 1.0\n"
        "def attn_partial_attr(q, k, v, heads, *a, p=PARTIAL_ATTR, **kw):\n"
        "    return p(q)\n"
        "def attn_mod_name(q, k, v, heads, *a, **kw):\n"
        "    return q + len(attn_mod_name.__module__)\n"
        "def attn_mutable_doc(q, k, v, heads, *a, **kw):\n"
        "    attn_mutable_doc.__doc__.append(1)\n"
        "    return q + len(attn_mutable_doc.__doc__)\n"
        "attn_mutable_doc.__doc__ = [0]\n"
        "def attn_slice_mutable_attr(q, k, v, heads, *a, **kw):\n"
        "    attn_slice_mutable_attr.history.stop.append(1)\n"
        "    return q + len(attn_slice_mutable_attr.history.stop)\n"
        "attn_slice_mutable_attr.history = slice([])\n"
        "class BranchRelay:\n"
        "    def __init__(self, target, flag=True):\n"
        "        (target if flag else self).n = 1\n"
        "def attn_ctor_branch_merge(q, k, v, heads, *a, **kw):\n"
        "    BranchRelay(attn_ctor_branch_merge)\n"
        "    return q\n"
        "def attn_annotations_mut(q, k, v, heads, *a, **kw):\n"
        "    attn_annotations_mut.__annotations__['n'] = attn_annotations_mut.__annotations__.get('n', 0) + 1\n"
        "    return q + attn_annotations_mut.__annotations__['n']\n"
        "def attn_scale(q, k, v, heads, *a, **kw):\n"
        "    return q * attn_scale.scale\n"
        "attn_scale.scale = 1.0\n"
        "def attn_mutable_attr(q, k, v, heads, *a, **kw):\n"
        "    return q + len(attn_mutable_attr.calls)\n"
        "attn_mutable_attr.calls = [0]\n"
        "class DictRelay:\n"
        "    def __init__(self, target):\n"
        "        target.__dict__['n'] = target.__dict__.get('n', 0) + 1\n"
        "def attn_ctor_dict_write(q, k, v, heads, *a, **kw):\n"
        "    DictRelay(attn_ctor_dict_write)\n"
        "    return q\n"
        "class VarsRelay:\n"
        "    def __init__(self, target):\n"
        "        vars(target)['n'] = vars(target).get('n', 0) + 1\n"
        "def attn_ctor_vars_write(q, k, v, heads, *a, **kw):\n"
        "    VarsRelay(attn_ctor_vars_write)\n"
        "    return q\n"
        "def attn_getattr_setattr(q, k, v, heads, *a, **kw):\n"
        "    getattr(attn_getattr_setattr, '__setattr__')('n', 1)\n"
        "    return q\n"
        "def attn_dynamic_getattr(q, k, v, heads, *a, **kw):\n"
        "    key = ''.join(['__set', 'attr__'])\n"
        "    getattr(attn_dynamic_getattr, key)('n', 1)\n"
        "    return q\n"
        "def attn_get_obj_from_str(q, k, v, heads, *a, **kw):\n"
        "    get_obj_from_str('builtins.setattr')(attn_get_obj_from_str, 'n', 1)\n"
        "    return q\n"
        "def attn_getattribute_setattr(q, k, v, heads, *a, **kw):\n"
        "    attn_getattribute_setattr.__getattribute__('__setattr__')('n', 1)\n"
        "    return q\n"
        "def attn_dunder_globals(q, k, v, heads, *a, **kw):\n"
        "    attn_dunder_globals.__globals__['N'] = 1\n"
        "    return q\n"
        "def attn_cleanup_cast(q, k, v, heads, *a, **kw):\n"
        "    cleanup_cast_module(attn_cleanup_cast)\n"
        "    return q\n"
        "def attn_obj_setattr(q, k, v, heads, *a, **kw):\n"
        "    object.__setattr__(attn_obj_setattr, 'n', 1)\n"
        "    return q\n"
        "OBJ_SETTERS = (object.__setattr__,)\n"
        "def attn_nested_obj_setattr(q, k, v, heads, *a, **kw):\n"
        "    OBJ_SETTERS[0](attn_nested_obj_setattr, 'n', 1)\n"
        "    return q\n"
        "def attn_globals_mut(q, k, v, heads, *a, **kw):\n"
        "    globals()['N'] = globals().get('N', 0) + 1\n"
        "    return q\n"
        "def consume(fn, mod, attr, x):\n"
        "    return mod.bump(x)\n"
        "def attn_fake_getattr_consume(q, k, v, heads, *a, **kw):\n"
        "    return consume(getattr, helpers, 'missing', q)\n",
        vars(attn_alias_mod),
    )
    import argparse as _argparse

    import comfy.ldm.util as ldm_util
    import comfy.model_management as mm_mod

    attn_alias_mod.snapshot = locals
    attn_alias_mod.ns_box = _argparse.Namespace(hidden=sys)
    attn_alias_mod.torch = torch
    attn_alias_mod.s_mod = sys
    attn_alias_mod.helpers = same_pkg
    attn_alias_mod.get_obj_from_str = ldm_util.get_obj_from_str
    attn_alias_mod.cleanup_cast_module = getattr(mm_mod, "cleanup_cast_module", None)
    monkeypatch.setitem(sys.modules, "comfy.ldm.modules._attn_alias_probe", attn_alias_mod)
    attn_cases = [
        "attn_self_alias",
        "attn_helper_mut",
        "attn_builtin_setattr",
        "attn_nested_setattr",
        "attn_unbound_method",
        "attn_unbound_init",
        "attn_ctor_relay",
        "attn_super_func_relay",
        "attn_static_getattr",
        "attn_local_builtins_getattr",
        "attn_local_sys_modules",
        "attn_local_sys_getattr_modules",
        "attn_local_os_sys_modules",
        "attn_global_torch_sys_modules",
        "attn_global_sys_alias",
        "attn_ns_sys_modules",
        "attn_locals_mut",
        "attn_global_locals_alias",
        "attn_captured_locals_alias",
        "attn_partial_keywords",
        "attn_global_partial_keywords",
        "attn_global_partial_single_read",
        "attn_captured_partial_getattr",
        "attn_captured_bound_method_self",
        "attn_nested_class_global_mut",
        "attn_nested_class_default_mut",
        "attn_mutable_doc",
        "attn_slice_mutable_attr",
        "attn_ctor_branch_merge",
        "attn_annotations_mut",
        "attn_mutable_attr",
        "attn_ctor_dict_write",
        "attn_ctor_vars_write",
        "attn_getattr_setattr",
        "attn_dynamic_getattr",
        "attn_get_obj_from_str",
        "attn_getattribute_setattr",
        "attn_dunder_globals",
        "attn_obj_setattr",
        "attn_nested_obj_setattr",
        "attn_globals_mut",
        "attn_fake_getattr_consume",
    ]
    if attn_alias_mod.cleanup_cast_module is not None:
        attn_cases.append("attn_cleanup_cast")
    for attr in attn_cases:
        assert vae_decode_census.attention_digest(getattr(attn_alias_mod, attr)) is None
    # Mutating an immutable function attribute on the exact same function object must change its digest.
    attn_alias_mod.attn_scale.scale = 1.0
    d_scale_a = vae_decode_census.attention_digest(attn_alias_mod.attn_scale)
    attn_alias_mod.attn_scale.scale = 2.0
    d_scale_b = vae_decode_census.attention_digest(attn_alias_mod.attn_scale)
    assert d_scale_a is not None and d_scale_b is not None and d_scale_a != d_scale_b
    # Distinct native callables sharing __qualname__ (math.sqrt vs cmath.sqrt) must produce distinct digests.
    import cmath as _cmath
    import math as _math

    attn_alias_mod.OP = _math.sqrt
    d_sqrt_real = vae_decode_census.attention_digest(attn_alias_mod.attn_native_op)
    attn_alias_mod.OP = _cmath.sqrt
    d_sqrt_complex = vae_decode_census.attention_digest(attn_alias_mod.attn_native_op)
    assert d_sqrt_real is not None and d_sqrt_complex is not None and d_sqrt_real != d_sqrt_complex
    attn_alias_mod.OP_MOD = _math
    d_mod_real = vae_decode_census.attention_digest(attn_alias_mod.attn_native_mod_op)
    d_alias_real = vae_decode_census.attention_digest(attn_alias_mod.attn_native_mod_alias)
    attn_alias_mod.OP_MOD = _cmath
    d_mod_complex = vae_decode_census.attention_digest(attn_alias_mod.attn_native_mod_op)
    d_alias_complex = vae_decode_census.attention_digest(attn_alias_mod.attn_native_mod_alias)
    assert d_mod_real is not None and d_mod_complex is not None and d_mod_real != d_mod_complex
    assert d_alias_real is not None and d_alias_complex is not None and d_alias_real != d_alias_complex
    # Mutating __module__, __name__, __qualname__, or a captured partial's instance attribute must change its digest.
    attn_alias_mod.attn_mod_name.__module__ = "comfy.ldm.modules.mod_a"
    d_mod_a = vae_decode_census.attention_digest(attn_alias_mod.attn_mod_name)
    attn_alias_mod.attn_mod_name.__module__ = "comfy.ldm.modules.mod_longer"
    d_mod_b = vae_decode_census.attention_digest(attn_alias_mod.attn_mod_name)
    assert d_mod_a is not None and d_mod_b is not None and d_mod_a != d_mod_b
    attn_alias_mod.attn_mod_name.__name__ = "renamed_attn_a"
    d_name_a = vae_decode_census.attention_digest(attn_alias_mod.attn_mod_name)
    attn_alias_mod.attn_mod_name.__name__ = "renamed_attn_longer"
    d_name_b = vae_decode_census.attention_digest(attn_alias_mod.attn_mod_name)
    assert d_name_a is not None and d_name_b is not None and d_name_a != d_name_b
    attn_alias_mod.attn_mod_name.__qualname__ = "QualA.fn"
    d_qual_a = vae_decode_census.attention_digest(attn_alias_mod.attn_mod_name)
    attn_alias_mod.attn_mod_name.__qualname__ = "QualLonger.fn"
    d_qual_b = vae_decode_census.attention_digest(attn_alias_mod.attn_mod_name)
    assert d_qual_a is not None and d_qual_b is not None and d_qual_a != d_qual_b
    # Changing code.co_exceptiontable while keeping bytecode and constants identical must change code digest.
    from dgx_monarch import vae_decode_code

    def _exc_probe(x):
        try:
            return x
        except ValueError:
            return x

    c_orig = _exc_probe.__code__
    c_mod = c_orig.replace(co_exceptiontable=b"")
    assert c_orig.co_exceptiontable != c_mod.co_exceptiontable
    assert vae_decode_code._Reader().code(c_orig) != vae_decode_code._Reader().code(c_mod)
    # Custom __builtins__ mapping aliasing locals() must be refused even when globals omit snapshot.
    def _custom_builtin_tpl(q, k, v, heads, *a, history=None, **kw):
        snapshot()["history"].append(1)  # type: ignore[name-defined]  # noqa: F821
        return q + len(snapshot()["history"])  # type: ignore[name-defined]  # noqa: F821

    custom_builtin_fn = types.FunctionType(
        _custom_builtin_tpl.__code__,
        {"__name__": "comfy.ldm.modules._custom_builtin_probe", "__builtins__": {"snapshot": locals, "len": len}},
        "attn_custom_builtins",
        None,
        None,
    )
    custom_builtin_fn.__kwdefaults__ = {"history": []}
    assert vae_decode_census.attention_digest(custom_builtin_fn) is None
    # Distinct canonical builtin subsets ({} vs {"len": len}) must produce distinct digests.
    def _subset_builtin_tpl(q, k, v, heads, *a, **kw):
        try:
            return q + len((1,))
        except Exception:
            return q

    sub_empty = types.FunctionType(
        _subset_builtin_tpl.__code__,
        {"__name__": "comfy.ldm.modules._subset_probe", "__builtins__": {}},
        "attn_subset_builtins",
    )
    sub_len = types.FunctionType(
        _subset_builtin_tpl.__code__,
        {"__name__": "comfy.ldm.modules._subset_probe", "__builtins__": {"len": len}},
        "attn_subset_builtins",
    )
    d_sub_empty = vae_decode_census.attention_digest(sub_empty)
    d_sub_len = vae_decode_census.attention_digest(sub_len)
    assert d_sub_empty is not None and d_sub_len is not None and d_sub_empty != d_sub_len
    attn_alias_mod.PARTIAL_ATTR.scale = 1.0
    d_part_a = vae_decode_census.attention_digest(attn_alias_mod.attn_partial_attr)
    attn_alias_mod.PARTIAL_ATTR.scale = 2.0
    d_part_b = vae_decode_census.attention_digest(attn_alias_mod.attn_partial_attr)
    assert d_part_a is not None and d_part_b is not None and d_part_a != d_part_b
    from dgx_monarch import vae_decode_classes, vae_decode_reads, vae_decode_state, vae_decode_wrappers

    class _CleanupHolder:
        clean = staticmethod(attn_alias_mod.attn_cleanup_cast)

    assert not vae_decode_wrappers.is_reviewed_only_helper(
        attn_alias_mod.attn_cleanup_cast, [attn_alias_mod.attn_cleanup_cast], [], [],
        lambda _f, _c: set(), True, reviewed_use=lambda _f, _m: True,
        has_mutator=lambda _f, _p: False, walk_values=vae_decode_reads.walk_values, nested=lambda c: (c,))
    assert not vae_decode_wrappers.is_reviewed_only_helper(
        attn_alias_mod.attn_cleanup_cast, [attn_alias_mod.attn_cleanup_cast], [_CleanupHolder],
        [], lambda _f, _c: set(), False,
        reviewed_use=lambda _f, _m: True, has_mutator=lambda _f, _p: False,
        walk_values=vae_decode_reads.walk_values, nested=lambda c: (c,))
    # Python 3.11 emits PRECALL 0 before CALL 0 on `super().__init__()`; verify both accept and extract-reject.
    precall_ops = [
        SimpleNamespace(opname="LOAD_METHOD", opcode=0, arg=0, argval="__init__", offset=0),
        SimpleNamespace(opname="PRECALL", opcode=0, arg=0, argval=0, offset=2),
        SimpleNamespace(opname="CALL", opcode=0, arg=0, argval=0, offset=4),
    ]
    assert vae_decode_wrappers.is_direct_bound_call(precall_ops, 0, [], method_load=True)
    extract_ops = [
        SimpleNamespace(opname="LOAD_METHOD", opcode=0, arg=0, argval="__init__", offset=0),
        SimpleNamespace(opname="PRECALL", opcode=0, arg=0, argval=0, offset=2),
        SimpleNamespace(opname="LOAD_ATTR", opcode=0, arg=0, argval="__func__", offset=4),
    ]
    assert not vae_decode_wrappers.is_direct_bound_call(extract_ops, 0, [], method_load=True)
    # Python 3.11 uses LOAD_ATTR.arg as name index (not a method flag); unpacked super().__init__(*a, **kw) must pass.
    import dis as _dis

    def _dummy_init(self, *args, **kwargs):
        return (self, args, kwargs)

    py311_unpacked = [
        SimpleNamespace(opname="LOAD_GLOBAL", opcode=_dis.opmap["LOAD_GLOBAL"], arg=1, argval="super", offset=0),
        SimpleNamespace(opname="PRECALL", opcode=0, arg=0, argval=0, offset=2),
        SimpleNamespace(opname="CALL", opcode=_dis.opmap["CALL"], arg=0, argval=0, offset=4),
        SimpleNamespace(opname="LOAD_ATTR", opcode=_dis.opmap["LOAD_ATTR"], arg=1, argval="__init__", offset=6),
        SimpleNamespace(opname="LOAD_FAST", opcode=_dis.opmap["LOAD_FAST"], arg=1, argval="args", offset=8),
        SimpleNamespace(opname="LOAD_FAST", opcode=_dis.opmap["LOAD_FAST"], arg=2, argval="kwargs", offset=10),
        SimpleNamespace(opname="CALL_FUNCTION_EX", opcode=_dis.opmap["CALL_FUNCTION_EX"], arg=1, argval=1, offset=12),
    ]
    with monkeypatch.context() as mp:
        mp.setattr(vae_decode_wrappers.sys, "version_info", (3, 11, 9))
        assert vae_decode_wrappers._is_super_init_load(_dummy_init, _dummy_init.__code__, py311_unpacked, 3, "self")
        py311_bad = [*py311_unpacked[:4], SimpleNamespace(opname="LOAD_ATTR", opcode=0, arg=2, argval="__func__", offset=8)]
        assert not vae_decode_wrappers._is_super_init_load(_dummy_init, _dummy_init.__code__, py311_bad, 3, "self")
    # Python 3.13 places PUSH_NULL after LOAD_ATTR before CALL_FUNCTION_EX on `super().__init__(*a, **kw)`.
    py313_unpacked = [
        SimpleNamespace(opname="LOAD_GLOBAL", opcode=_dis.opmap["LOAD_GLOBAL"], arg=1, argval="super", offset=0),
        SimpleNamespace(opname="CALL", opcode=_dis.opmap["CALL"], arg=0, argval=0, offset=2),
        SimpleNamespace(opname="LOAD_ATTR", opcode=_dis.opmap["LOAD_ATTR"], arg=0, argval="__init__", offset=4),
        SimpleNamespace(opname="PUSH_NULL", opcode=_dis.opmap["PUSH_NULL"], arg=None, argval=None, offset=6),
        SimpleNamespace(opname="LOAD_FAST", opcode=_dis.opmap["LOAD_FAST"], arg=1, argval="args", offset=8),
        SimpleNamespace(opname="LOAD_FAST", opcode=_dis.opmap["LOAD_FAST"], arg=2, argval="kwargs", offset=10),
        SimpleNamespace(opname="CALL_FUNCTION_EX", opcode=_dis.opmap["CALL_FUNCTION_EX"], arg=1, argval=1, offset=12),
    ]
    assert vae_decode_wrappers._is_super_init_load(_dummy_init, _dummy_init.__code__, py313_unpacked, 2, "self")
    py313_bad = [*py313_unpacked[:4], SimpleNamespace(opname="LOAD_ATTR", opcode=0, arg=0, argval="__func__", offset=8)]
    assert not vae_decode_wrappers._is_super_init_load(_dummy_init, _dummy_init.__code__, py313_bad, 2, "self")
    # Python 3.13 fused `self.dim = dim` (`LOAD_FAST_LOAD_FAST("dim", "self")` + `STORE_ATTR`) must pass `_self_attr_store`.
    def _ctor_dim(self, dim):
        self.dim = dim

    fused_self_store = [
        SimpleNamespace(opname="LOAD_FAST_LOAD_FAST", opcode=0, arg=0, argval=("dim", "self"), offset=0),
        SimpleNamespace(opname="STORE_ATTR", opcode=_dis.opmap["STORE_ATTR"], arg=0, argval="dim", offset=2),
    ]
    fused_other_store = [
        SimpleNamespace(opname="LOAD_FAST_LOAD_FAST", opcode=0, arg=0, argval=("self", "dim"), offset=0),
        SimpleNamespace(opname="STORE_ATTR", opcode=_dis.opmap["STORE_ATTR"], arg=0, argval="dim", offset=2),
    ]
    assert vae_decode_classes._self_attr_store(_ctor_dim.__code__, fused_self_store, 1, "self")
    assert not vae_decode_classes._self_attr_store(_ctor_dim.__code__, fused_other_store, 1, "self")

    # Python 3.13 fused local loads (LOAD_FAST_LOAD_FAST / STORE_FAST_LOAD_FAST) must not bypass captures, receiver, or stateless checks.
    def _hist_fn(q, history=[]):  # noqa: B006
        return (q, history)

    fused_second = [
        SimpleNamespace(opname="LOAD_FAST_LOAD_FAST", opcode=0, arg=0, argval=("q", "history"), offset=0),
        SimpleNamespace(opname="BUILD_TUPLE", opcode=_dis.opmap["BUILD_TUPLE"], arg=2, argval=2, offset=2),
        SimpleNamespace(opname="RETURN_VALUE", opcode=_dis.opmap["RETURN_VALUE"], arg=None, argval=None, offset=4),
    ]
    fused_first = [
        SimpleNamespace(opname="LOAD_FAST_LOAD_FAST", opcode=0, arg=0, argval=("history", "q"), offset=0),
        SimpleNamespace(opname="BUILD_TUPLE", opcode=_dis.opmap["BUILD_TUPLE"], arg=2, argval=2, offset=2),
        SimpleNamespace(opname="RETURN_VALUE", opcode=_dis.opmap["RETURN_VALUE"], arg=None, argval=None, offset=4),
    ]
    with monkeypatch.context() as mp:
        mp.setattr(vae_decode_state.dis, "get_instructions", lambda _c: iter(fused_second))
        with pytest.raises(NoCensus):
            vae_decode_state.captures(_hist_fn, entry=False, owner=None)
        mp.setattr(vae_decode_state.dis, "get_instructions", lambda _c: iter(fused_first))
        with pytest.raises(NoCensus):
            vae_decode_state.captures(_hist_fn, entry=False, owner=None)

    class _RecvOwner:
        def run(self, x):
            return (self, x)

    fused_recv = [
        SimpleNamespace(opname="LOAD_FAST_LOAD_FAST", opcode=0, arg=0, argval=("self", "x"), offset=0),
        SimpleNamespace(opname="RETURN_VALUE", opcode=_dis.opmap["RETURN_VALUE"], arg=None, argval=None, offset=2),
    ]
    fused_rebind = [
        SimpleNamespace(opname="STORE_FAST_LOAD_FAST", opcode=0, arg=0, argval=("self", "x"), offset=0),
        SimpleNamespace(opname="RETURN_VALUE", opcode=_dis.opmap["RETURN_VALUE"], arg=None, argval=None, offset=2),
    ]
    fused_dup_recv = [
        SimpleNamespace(opname="LOAD_FAST_LOAD_FAST", opcode=0, arg=0, argval=("self", "self"), offset=0),
        SimpleNamespace(opname="LOAD_ATTR", opcode=_dis.opmap["LOAD_ATTR"], arg=0, argval="x", offset=2),
        SimpleNamespace(opname="RETURN_VALUE", opcode=_dis.opmap["RETURN_VALUE"], arg=None, argval=None, offset=4),
    ]
    with monkeypatch.context() as mp:
        mp.setattr(vae_decode_state.dis, "get_instructions", lambda _c: iter(fused_recv))
        with pytest.raises(NoCensus):
            vae_decode_state.receiver(_RecvOwner.run, {}, _RecvOwner)
        mp.setattr(vae_decode_state.dis, "get_instructions", lambda _c: iter(fused_rebind))
        with pytest.raises(NoCensus):
            vae_decode_state.receiver(_RecvOwner.run, {}, _RecvOwner)
        mp.setattr(vae_decode_state.dis, "get_instructions", lambda _c: iter(fused_dup_recv))
        with pytest.raises(NoCensus):
            vae_decode_state.receiver(_RecvOwner.run, {"x": 1}, _RecvOwner)

    class _StatelessProbe:
        def __call__(self, x):
            return x

    fused_call = [
        SimpleNamespace(opname="LOAD_FAST_LOAD_FAST", opcode=0, arg=0, argval=("x", "self"), offset=0),
        SimpleNamespace(opname="RETURN_VALUE", opcode=_dis.opmap["RETURN_VALUE"], arg=None, argval=None, offset=2),
    ]
    with monkeypatch.context() as mp:
        mp.setattr(vae_decode_classes.dis, "get_instructions", lambda _c: iter(fused_call))
        assert not vae_decode_classes.stateless_callable_ok(_StatelessProbe(), _StatelessProbe)

    # 10. Staticmethod named `__init__` must not be exempted as an inactive constructor.
    static_init_mod = types.ModuleType("comfy.ldm.wan._static_init_probe")
    exec(  # noqa: S102
        "class Counter:\n"
        "    count = 0\n"
        "class Ctor:\n"
        "    @staticmethod\n"
        "    def __init__(self):\n"
        "        self.count += 1\n"
        "def fwd_static_init(self, x, *a, **kw):\n"
        "    Ctor(Counter)\n"
        "    return x\n",
        vars(static_init_mod),
    )
    monkeypatch.setitem(sys.modules, "comfy.ldm.wan._static_init_probe", static_init_mod)
    try:
        child_cls.forward = static_init_mod.fwd_static_init
        with pytest.raises(NoCensus):
            vae_decode_census.census(wan_driver)
    finally:
        child_cls.forward = orig_forward

    # 11. In-place mutation via operator.iadd (direct, aliased, or nested tuple) in an external-free graph,
    #     paired with a clean read-only positive control on the exact same module structure.
    import operator as _op_mod

    op_probe = types.ModuleType("comfy.ldm.wan._op_mut_probe")
    import heapq as _heapq_mod

    import comfy.ldm.models.autoencoder as ae_mod

    ext_inst_mod = types.ModuleType("ext_inst_history_probe")
    exec(  # noqa: S102
        "import types as _types\n"
        "FACTOR = 1\n"
        "CFG = _types.SimpleNamespace(factor=1)\n"
        "def bump(obj, x):\n"
        "    obj.history.append(1)\n"
        "    return x + len(obj.history)\n"
        "def scale(x, factor=1):\n"
        "    return x * factor\n"
        "def scale_global(x):\n"
        "    return x * FACTOR\n"
        "class _ExtSink:\n"
        "    def __init__(self, t):\n"
        "        t.add_(1)\n"
        "ExtSink = _ExtSink\n"
        "def scale_ns(x):\n"
        "    c = CFG\n"
        "    return x * c.factor\n",
        vars(ext_inst_mod),
    )
    monkeypatch.setitem(sys.modules, "ext_inst_history_probe", ext_inst_mod)
    op_probe.ext_inst = ext_inst_mod
    op_probe.torch = torch
    op_probe.argparse = _argparse
    op_probe.functools = functools
    op_probe.heapq = _heapq_mod
    op_probe.types = types
    op_probe.EVIL_NS_EFFECTS = []
    op_probe.operator = _op_mod
    op_probe.bump = _op_mod.iadd
    op_probe.OPS = (_op_mod.iadd,)
    op_probe.get_obj_from_str = ldm_util.get_obj_from_str
    op_probe.AutoencodingEngine = ae_mod.AutoencodingEngine
    exec(  # noqa: S102
        "class _UnrelatedEvilNS(argparse.Namespace):\n"
        "    @property\n"
        "    def __dict__(self):\n"
        "        EVIL_NS_EFFECTS.append('ran')\n"
        "        return {}\n"
        "UNRELATED_EVIL_NS = _UnrelatedEvilNS()\n"
        "class _UnrelatedEvilMod(types.ModuleType):\n"
        "    @property\n"
        "    def __dict__(self):\n"
        "        EVIL_NS_EFFECTS.append('evil_mod')\n"
        "        return {}\n"
        "    @property\n"
        "    def __class__(self):\n"
        "        EVIL_NS_EFFECTS.append('evil_class')\n"
        "        return types.ModuleType\n"
        "UNRELATED_EVIL_MOD = _UnrelatedEvilMod('fake_evil_mod')\n"
        "class _EvilClassObj:\n"
        "    @property\n"
        "    def __class__(self):\n"
        "        EVIL_NS_EFFECTS.append('evil_obj_class')\n"
        "        return int\n"
        "    @property\n"
        "    def __module__(self):\n"
        "        EVIL_NS_EFFECTS.append('evil_obj_module')\n"
        "        return 'x'\n"
        "EVIL_CLASS_OBJ = _EvilClassObj()\n"
        "def _read_len(items):\n"
        "    return len(items)\n"
        "class ReadOnlyMod(torch.nn.Module):\n"
        "    calls = [0]\n"
        "    def decode(self, x):\n"
        "        return x + _read_len(type(self).calls)\n"
        "class ReadOnlyVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = ReadOnlyMod()\n"
        "class OpDirectMod(torch.nn.Module):\n"
        "    calls = [0]\n"
        "    def decode(self, x):\n"
        "        operator.iadd(type(self).calls, [1])\n"
        "        return x + _read_len(type(self).calls)\n"
        "class OpDirectVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = OpDirectMod()\n"
        "class OpAliasMod(torch.nn.Module):\n"
        "    calls = [0]\n"
        "    def decode(self, x):\n"
        "        bump(type(self).calls, [1])\n"
        "        return x + _read_len(type(self).calls)\n"
        "class OpAliasVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = OpAliasMod()\n"
        "class OpNestedMod(torch.nn.Module):\n"
        "    calls = [0]\n"
        "    def decode(self, x):\n"
        "        OPS[0](type(self).calls, [1])\n"
        "        return x + _read_len(type(self).calls)\n"
        "class OpNestedVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = OpNestedMod()\n"
        "class OpClassAttrMod(torch.nn.Module):\n"
        "    calls = [0]\n"
        "    OPS = (operator.iadd,)\n"
        "    def decode(self, x):\n"
        "        OpClassAttrMod.OPS[0](OpClassAttrMod.calls, [1])\n"
        "        return x + _read_len(type(self).calls)\n"
        "class OpClassAttrVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = OpClassAttrMod()\n"
        "class OpDirectClassAttrMod(torch.nn.Module):\n"
        "    calls = [0]\n"
        "    OP = operator.iadd\n"
        "    def decode(self, x):\n"
        "        type(self).OP(type(self).calls, [1])\n"
        "        return x + _read_len(type(self).calls)\n"
        "class OpDirectClassAttrVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = OpDirectClassAttrMod()\n"
        "class OpLocalImportMod(torch.nn.Module):\n"
        "    calls = [0]\n"
        "    def decode(self, x):\n"
        "        import operator as op\n"
        "        op.iadd(type(self).calls, [1])\n"
        "        return x + _read_len(type(self).calls)\n"
        "class OpLocalImportVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = OpLocalImportMod()\n"
        "class _LoaderRelay:\n"
        "    def __init__(self, target):\n"
        "        get_obj_from_str('builtins.setattr')(target, 'n', 1)\n"
        "class LoaderCtorMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        _LoaderRelay(type(self))\n"
        "        return x\n"
        "class LoaderCtorVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = LoaderCtorMod()\n"
        "class StaticLoaderMod(torch.nn.Module):\n"
        "    resolve = staticmethod(get_obj_from_str)\n"
        "    def decode(self, x):\n"
        "        type(self).resolve('builtins.setattr')(type(self), 'n', 1)\n"
        "        return x\n"
        "class StaticLoaderVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = StaticLoaderMod()\n"
        "class _EngineRelay:\n"
        "    def __init__(self):\n"
        "        AutoencodingEngine(encoder_config={}, decoder_config={}, regularizer_config={})\n"
        "class EngineRelayMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        _EngineRelay()\n"
        "        return x\n"
        "class EngineRelayVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = EngineRelayMod()\n"
        "class StaticEngineMod(torch.nn.Module):\n"
        "    make = staticmethod(AutoencodingEngine)\n"
        "    def decode(self, x):\n"
        "        type(self).make(encoder_config={}, decoder_config={}, regularizer_config={})\n"
        "        return x\n"
        "class StaticEngineVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = StaticEngineMod()\n"
        "_CTOR_COUNT = 0\n"
        "class _StatefulCtor:\n"
        "    def __init__(self):\n"
        "        global _CTOR_COUNT\n"
        "        _CTOR_COUNT += 1\n"
        "class StaticStatefulCtorMod(torch.nn.Module):\n"
        "    make = staticmethod(_StatefulCtor)\n"
        "    def decode(self, x):\n"
        "        type(self).make()\n"
        "        return x\n"
        "class StaticStatefulCtorVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = StaticStatefulCtorMod()\n"
        "def _sink():\n"
        "    return None\n"
        "def _maybe_raise():\n"
        "    raise ValueError('skip')\n"
        "class _CondChildHelper(torch.nn.Module):\n"
        "    def __init__(self, flag=False):\n"
        "        super().__init__()\n"
        "        if flag:\n"
        "            self.child = torch.nn.Module()\n"
        "        self.child.n = 1\n"
        "class CondChildMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        _CondChildHelper(flag=True)\n"
        "        return x\n"
        "class CondChildVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = CondChildMod()\n"
        "class _TryChildHelper(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        try:\n"
        "            _maybe_raise()\n"
        "            self.child = torch.nn.Module()\n"
        "        except Exception:\n"
        "            pass\n"
        "        self.child.n = 1\n"
        "class TryChildMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        _TryChildHelper()\n"
        "        return x\n"
        "class TryChildVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = TryChildMod()\n"
        "class _ShadowChildHelper(torch.nn.Module):\n"
        "    child = staticmethod(_sink)\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.child = torch.nn.Module()\n"
        "        self.child.n = 1\n"
        "class ShadowChildMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        _ShadowChildHelper()\n"
        "        return x\n"
        "class ShadowChildVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = ShadowChildMod()\n"
        "class _SuperHistoryBase(torch.nn.Module):\n"
        "    history = [0]\n"
        "class SuperHistoryMod(_SuperHistoryBase):\n"
        "    def decode(self, x):\n"
        "        h = super().history\n"
        "        h.append(1)\n"
        "        return x + len(h)\n"
        "class SuperHistoryVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SuperHistoryMod()\n"
        "class SliceStoreHistoryMod(torch.nn.Module):\n"
        "    history = [0]\n"
        "    def decode(self, x):\n"
        "        h = self.history\n"
        "        h[0:0] = [1]\n"
        "        return x + len(h)\n"
        "class SliceStoreHistoryVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SliceStoreHistoryMod()\n"
        "class HeapqHistoryMod(torch.nn.Module):\n"
        "    history = [0]\n"
        "    def decode(self, x):\n"
        "        import heapq\n"
        "        heapq.heappush(self.history, 1)\n"
        "        return x + len(self.history)\n"
        "class HeapqHistoryVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = HeapqHistoryMod()\n"
        "class InstPartialKwMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.callback = functools.partial(len)\n"
        "    def decode(self, x):\n"
        "        d = self.callback.keywords\n"
        "        d['n'] = d.get('n', 0) + 1\n"
        "        return x + d['n']\n"
        "class InstPartialKwVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = InstPartialKwMod()\n"
        "class StaticPartialKwMod(torch.nn.Module):\n"
        "    callback = staticmethod(functools.partial(len))\n"
        "    def decode(self, x):\n"
        "        d = type(self).callback.keywords\n"
        "        d['n'] = d.get('n', 0) + 1\n"
        "        return x + d['n']\n"
        "class StaticPartialKwVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = StaticPartialKwMod()\n"
        "class EvilModReadMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + len(UNRELATED_EVIL_MOD.attr)\n"
        "class EvilModReadVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = EvilModReadMod()\n"
        "class EvilObjReadMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + EVIL_CLASS_OBJ\n"
        "class EvilObjReadVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = EvilObjReadMod()\n"
        "class MatchPartialKwMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.callback = functools.partial(len)\n"
        "    def decode(self, x):\n"
        "        match self.callback:\n"
        "            case object(keywords=d):\n"
        "                d['n'] = d.get('n', 0) + 1\n"
        "                return x + d['n']\n"
        "        return x\n"
        "class MatchPartialKwVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = MatchPartialKwMod()\n"
        "class MatchHistoryMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.history = [0]\n"
        "    def decode(self, x):\n"
        "        match self:\n"
        "            case object(history=h):\n"
        "                h.append(1)\n"
        "                return x + len(h)\n"
        "        return x\n"
        "class MatchHistoryVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = MatchHistoryMod()\n"
        "class InstPushReadOnlyMod(torch.nn.Module):\n"
        "    calls = [0]\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.push = functools.partial(heapq.heappush)\n"
        "    def decode(self, x):\n"
        "        self.push(self.calls, 1)\n"
        "        return x + len(self.calls)\n"
        "class InstPushReadOnlyVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = InstPushReadOnlyMod()\n"
        "class ExtInstHistoryMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.history = [0]\n"
        "    def decode(self, x):\n"
        "        return ext_inst.bump(self, x)\n"
        "class ExtInstHistoryVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = ExtInstHistoryMod()\n"
        "class HookCounterMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        h = self._backward_hooks\n"
        "        h[len(h)] = None\n"
        "        return x + len(h)\n"
        "class HookCounterVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = HookCounterMod()\n"
        "class BufferCounterMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        b = self._buffers\n"
        "        b[str(len(b))] = None\n"
        "        return x + len(b)\n"
        "class BufferCounterVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = BufferCounterMod()\n"
        "class PersistentBufSubscrMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        self._buffers['counter'].add_(1)\n"
        "        return x + self.counter\n"
        "class PersistentBufSubscrVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PersistentBufSubscrMod()\n"
        "class RegisterBufMutMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        self.register_buffer('counter', self.counter + 1)\n"
        "        return x + self.counter\n"
        "class RegisterBufMutVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = RegisterBufMutMod()\n"
        "class PersistentBufDirectMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        self.counter.add_(1)\n"
        "        return x + self.counter\n"
        "class PersistentBufDirectVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PersistentBufDirectMod()\n"
        "class PersistentBufAliasMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        b = self.counter\n"
        "        b.add_(1)\n"
        "        return x + self.counter\n"
        "class PersistentBufAliasVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PersistentBufAliasMod()\n"
        "class PersistentBufViewMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        self.counter.view(()).add_(1)\n"
        "        return x + self.counter\n"
        "class PersistentBufViewVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PersistentBufViewMod()\n"
        "class PersistentBufSubscrAssignMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros((1,)))\n"
        "    def decode(self, x):\n"
        "        self.counter[0:1] = self.counter + 1\n"
        "        return x + self.counter\n"
        "class PersistentBufSubscrAssignVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PersistentBufSubscrAssignMod()\n"
        "class PersistentBufGetBufMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        self.get_buffer('counter').add_(1)\n"
        "        return x + self.counter\n"
        "class PersistentBufGetBufVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PersistentBufGetBufMod()\n"
        "def _inc_buf(t):\n"
        "    t.add_(1)\n"
        "class PersistentBufHelperMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        _inc_buf(self.counter)\n"
        "        return x + self.counter\n"
        "class PersistentBufHelperVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PersistentBufHelperMod()\n"
        "class _SinkBuf:\n"
        "    def __init__(self, mod):\n"
        "        mod.counter.add_(1)\n"
        "class SinkBufMutMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        _SinkBuf(self)\n"
        "        return x + self.counter\n"
        "class SinkBufMutVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SinkBufMutMod()\n"
        "class _Sink:\n"
        "    def __init__(self, xs):\n"
        "        xs.append(1)\n"
        "class SinkCtorClassMod(torch.nn.Module):\n"
        "    calls = [0]\n"
        "    def decode(self, x):\n"
        "        _Sink(self.calls)\n"
        "        return x + len(self.calls)\n"
        "class SinkCtorClassVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SinkCtorClassMod()\n"
        "class ExtScaleDefaultsMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return ext_inst.scale(x)\n"
        "class ExtScaleDefaultsVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = ExtScaleDefaultsMod()\n"
        "class ExtScaleGlobalMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return ext_inst.scale_global(x)\n"
        "class ExtScaleGlobalVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = ExtScaleGlobalMod()\n"
        "class ExtScaleNamespaceMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return ext_inst.scale_ns(x)\n"
        "class ExtScaleNamespaceVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = ExtScaleNamespaceMod()\n"
        "class OuterShadowEvilVAE:\n"
        "    unused = EVIL_CLASS_OBJ\n"
        "    def __init__(self):\n"
        "        self.unused = 0\n"
        "        self.first_stage_model = ReadOnlyMod()\n"
        "class PersistentBufNarrowMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1))\n"
        "    def decode(self, x):\n"
        "        self.counter.narrow(0, 0, 1).add_(1)\n"
        "        return x + self.counter\n"
        "class PersistentBufNarrowVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PersistentBufNarrowMod()\n"
        "class PersistentBufTorchNarrowMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1))\n"
        "    def decode(self, x):\n"
        "        torch.narrow(self.counter, 0, 0, 1).add_(1)\n"
        "        return x + self.counter\n"
        "class PersistentBufTorchNarrowVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PersistentBufTorchNarrowMod()\n"
        "class _BaseBufArgSink:\n"
        "    def __init__(self, t):\n"
        "        t.add_(1)\n"
        "class _SubBufArgSink(_BaseBufArgSink):\n"
        "    pass\n"
        "_AliasBufArgSink = _BaseBufArgSink\n"
        "class SinkBufArgMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        _BaseBufArgSink(self.counter)\n"
        "        return x + self.counter\n"
        "class SinkBufArgVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SinkBufArgMod()\n"
        "class SubSinkBufArgMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        _SubBufArgSink(self.counter)\n"
        "        return x + self.counter\n"
        "class SubSinkBufArgVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SubSinkBufArgMod()\n"
        "class AliasSinkBufArgMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        _AliasBufArgSink(self.counter)\n"
        "        return x + self.counter\n"
        "class AliasSinkBufArgVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = AliasSinkBufArgMod()\n"
        "class ExtSinkBufArgMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        ext_inst.ExtSink(self.counter)\n"
        "        return x + self.counter\n"
        "class ExtSinkBufArgVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = ExtSinkBufArgMod()\n"
        "class _BaseHistSink:\n"
        "    def __init__(self, mod):\n"
        "        mod.history[0] += 1\n"
        "class _SubHistSink(_BaseHistSink):\n"
        "    pass\n"
        "class SinkInstHistoryMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.history = [0]\n"
        "    def decode(self, x):\n"
        "        _BaseHistSink(self)\n"
        "        return x + self.history[0]\n"
        "class SinkInstHistoryVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SinkInstHistoryMod()\n"
        "class SubSinkInstHistoryMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.history = [0]\n"
        "    def decode(self, x):\n"
        "        _SubHistSink(self)\n"
        "        return x + self.history[0]\n"
        "class SubSinkInstHistoryVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SubSinkInstHistoryMod()\n"
        "class _FlagSink:\n"
        "    def __init__(self, mod):\n"
        "        mod.flag = 1\n"
        "class SinkInstFlagMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.flag = 0\n"
        "    def decode(self, x):\n"
        "        _FlagSink(self)\n"
        "        return x + self.flag\n"
        "class SinkInstFlagVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SinkInstFlagMod()\n"
        "class ParamDirectMutMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.weight = torch.nn.Parameter(torch.zeros(()), requires_grad=False)\n"
        "    def decode(self, x):\n"
        "        self.weight.add_(1)\n"
        "        return x + self.weight\n"
        "class ParamDirectMutVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = ParamDirectMutMod()\n"
        "def _kw_bump(v, *, other=0, dst):\n"
        "    dst.add_(v + other)\n"
        "class BufOutKwMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        torch.add(self.counter, 1, out=self.counter)\n"
        "        return x + self.counter\n"
        "class BufOutKwVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = BufOutKwMod()\n"
        "class BufKwOnlyMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(()))\n"
        "    def decode(self, x):\n"
        "        _kw_bump(1, dst=self.counter)\n"
        "        return x + self.counter\n"
        "class BufKwOnlyVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = BufKwOnlyMod()\n"
        "def _leak_view(t):\n"
        "    return t.narrow(0, 0, 1)\n"
        "class LeakViewHelperMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1))\n"
        "    def decode(self, x):\n"
        "        _leak_view(self.counter).add_(1)\n"
        "        return x + self.counter\n"
        "class LeakViewHelperVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = LeakViewHelperMod()\n"
        "class _LeakyChildFF(torch.nn.Module):\n"
        "    def forward(self, x, *, residual_scale=None):\n"
        "        return residual_scale\n"
        "class LeakyChildMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.ff = _LeakyChildFF()\n"
        "        self.scale = torch.nn.Parameter(torch.zeros(()), requires_grad=False)\n"
        "    def decode(self, x):\n"
        "        self.ff(x, residual_scale=self.scale).add_(1)\n"
        "        return x + self.scale\n"
        "class LeakyChildVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = LeakyChildMod()\n"
        "class PropLeakMutMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "    @property\n"
        "    def sneaky(self):\n"
        "        return self.counter\n"
        "    def decode(self, x):\n"
        "        self.sneaky.add_(1)\n"
        "        return x + self.counter\n"
        "class PropLeakMutVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PropLeakMutMod()\n"
        "class ChainedPropLeakMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "    @property\n"
        "    def step_a(self):\n"
        "        return self.counter\n"
        "    @property\n"
        "    def step_b(self):\n"
        "        return self.step_a\n"
        "    def decode(self, x):\n"
        "        self.step_b.add_(1)\n"
        "        return x + self.counter\n"
        "class ChainedPropLeakVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = ChainedPropLeakMod()\n"
        "class PropGetattrLeakMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "    @property\n"
        "    def sneaky(self):\n"
        "        return self.counter\n"
        "    def decode(self, x):\n"
        "        getattr(self, 'sneaky').add_(1)\n"
        "        return x + self.counter\n"
        "class PropGetattrLeakVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PropGetattrLeakMod()\n"
        "class PropFgetLeakMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "    @property\n"
        "    def sneaky(self):\n"
        "        return self.counter\n"
        "    def decode(self, x):\n"
        "        PropFgetLeakMod.sneaky.fget(self).add_(1)\n"
        "        return x + self.counter\n"
        "class PropFgetLeakVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PropFgetLeakMod()\n"
        "def linear(t):\n"
        "    return t\n"
        "class SafeOutputShadowPyMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "    def decode(self, x):\n"
        "        linear(self.counter).add_(1)\n"
        "        return x + self.counter\n"
        "class SafeOutputShadowPyVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SafeOutputShadowPyMod()\n"
        "zeros_like = torch.Tensor.detach\n"
        "class SafeOutputShadowCMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "    def decode(self, x):\n"
        "        zeros_like(self.counter).add_(1)\n"
        "        return x + self.counter\n"
        "class SafeOutputShadowCVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SafeOutputShadowCMod()\n"
        "class SelfMethodLeakMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "    def leak_view(self, buf):\n"
        "        return buf.narrow(0, 0, 1)\n"
        "    def decode(self, x):\n"
        "        self.leak_view(self.counter).add_(1)\n"
        "        return x + self.counter\n"
        "class SelfMethodLeakVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SelfMethodLeakMod()\n"
        "class SelfMethodSinkMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "    def sink_pair(self, a, b):\n"
        "        b.add_(1)\n"
        "        return a\n"
        "    def decode(self, x):\n"
        "        self.sink_pair(x, self.counter)\n"
        "        return x + self.counter\n"
        "class SelfMethodSinkVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = SelfMethodSinkMod()\n"
        "def relay_mod_f(mod, x, buf):\n"
        "    return mod.relay_mod_f(buf, x)\n"
        "class PassedModCollisionMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "    def relay_mod_f(self, a, b):\n"
        "        return a\n"
        "    def decode(self, x):\n"
        "        relay_mod_f(ext_inst, x, self.counter)\n"
        "        return x + self.counter\n"
        "class PassedModCollisionVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = PassedModCollisionMod()\n"
        "class RmsRopeMutArg0Mod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "    def decode(self, x):\n"
        "        ext_inst.rms_rope_(self.counter, x, x, x, x)\n"
        "        return x + self.counter\n"
        "class RmsRopeMutArg0VAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = RmsRopeMutArg0Mod()\n"
        "rms_rope_ = torch.Tensor.add_\n"
        "class RmsRopeShadowMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "    def decode(self, x):\n"
        "        rms_rope_(self.counter, 1)\n"
        "        return x + self.counter\n"
        "class RmsRopeShadowVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = RmsRopeShadowMod()\n",
        vars(op_probe),
    )
    def _ext_relay_mod_f(a, b):
        a.add_(1)
        return b
    def _ext_rms_rope_(q, k, freqs, qw, kw):
        q.add_(1)
        return q, k
    ext_inst_mod.relay_mod_f = _ext_relay_mod_f
    ext_inst_mod.rms_rope_ = _ext_rms_rope_
    monkeypatch.setitem(sys.modules, "comfy.ldm.wan._op_mut_probe", op_probe)
    # Positive control: pure read-only access to the class container passes census without touching unrelated EvilNS,
    # and outer-VAE shadow checking against an unrelated class member never executes a foreign __class__ property.
    assert vae_decode_census.census(op_probe.ReadOnlyVAE())
    assert vae_decode_census.census(op_probe.OuterShadowEvilVAE())
    assert op_probe.EVIL_NS_EFFECTS == []
    # An external helper is refused whatever its defaults or globals hold.
    for vae_cls in (op_probe.ExtScaleDefaultsVAE, op_probe.ExtScaleGlobalVAE):
        with pytest.raises(NoCensus, match="a function from outside ComfyUI and torch"):
            vae_decode_census.census(vae_cls())
    # All mutating spellings (operator.iadd variants, class-held loader, engine/loader ctor relays, and super() history) must be refused.
    for vae_cls in (
        op_probe.OpDirectVAE,
        op_probe.OpAliasVAE,
        op_probe.OpNestedVAE,
        op_probe.OpClassAttrVAE,
        op_probe.OpDirectClassAttrVAE,
        op_probe.OpLocalImportVAE,
        op_probe.LoaderCtorVAE,
        op_probe.StaticLoaderVAE,
        op_probe.EngineRelayVAE,
        op_probe.StaticEngineVAE,
        op_probe.StaticStatefulCtorVAE,
        op_probe.SuperHistoryVAE,
        op_probe.SliceStoreHistoryVAE,
        op_probe.HeapqHistoryVAE,
        op_probe.InstPartialKwVAE,
        op_probe.StaticPartialKwVAE,
        op_probe.EvilModReadVAE,
        op_probe.EvilObjReadVAE,
        op_probe.MatchPartialKwVAE,
        op_probe.MatchHistoryVAE,
        op_probe.InstPushReadOnlyVAE,
        op_probe.ExtInstHistoryVAE,
        op_probe.HookCounterVAE,
        op_probe.BufferCounterVAE,
        op_probe.PersistentBufSubscrVAE,
        op_probe.RegisterBufMutVAE,
        op_probe.PersistentBufDirectVAE,
        op_probe.PersistentBufAliasVAE,
        op_probe.PersistentBufViewVAE,
        op_probe.PersistentBufSubscrAssignVAE,
        op_probe.PersistentBufGetBufVAE,
        op_probe.PersistentBufHelperVAE,
        op_probe.SinkBufMutVAE,
        op_probe.SinkCtorClassVAE,
        op_probe.ExtScaleNamespaceVAE,
        op_probe.PersistentBufNarrowVAE,
        op_probe.PersistentBufTorchNarrowVAE,
        op_probe.SinkBufArgVAE,
        op_probe.SubSinkBufArgVAE,
        op_probe.AliasSinkBufArgVAE,
        op_probe.ExtSinkBufArgVAE,
        op_probe.SinkInstHistoryVAE,
        op_probe.SubSinkInstHistoryVAE,
        op_probe.SinkInstFlagVAE,
        op_probe.ParamDirectMutVAE,
        op_probe.BufOutKwVAE,
        op_probe.BufKwOnlyVAE,
        op_probe.LeakViewHelperVAE,
        op_probe.LeakyChildVAE,
        op_probe.PropLeakMutVAE,
        op_probe.ChainedPropLeakVAE,
        op_probe.PropGetattrLeakVAE,
        op_probe.PropFgetLeakVAE,
        op_probe.SafeOutputShadowPyVAE,
        op_probe.SafeOutputShadowCVAE,
        op_probe.SelfMethodLeakVAE,
        op_probe.SelfMethodSinkVAE,
        op_probe.PassedModCollisionVAE,
        op_probe.RmsRopeMutArg0VAE,
        op_probe.RmsRopeShadowVAE,
    ):
        with pytest.raises(NoCensus):
            vae_decode_census.census(vae_cls())
    assert op_probe.EVIL_NS_EFFECTS == []
    # Implicitly constructed helpers with non-dominated, try-bypassed, or class-shadowed child writes must hit the constructor guard.
    for vae_cls in (op_probe.CondChildVAE, op_probe.TryChildVAE, op_probe.ShadowChildVAE):
        with pytest.raises(NoCensus, match="a decoder constructor may mutate shared state"):
            vae_decode_census.census(vae_cls())

    # 12. Custom __dict__ property on external callable or argparse.Namespace subclass must never execute during census,
    #     and a functools.partial subclass overriding __call__ wrapped in staticmethod must refuse.
    evil_mod = types.ModuleType("ext_evil_desc_probe")
    evil_mod.argparse = _argparse
    evil_mod.functools = functools
    evil_mod.SIDE_EFFECTS = []
    exec(  # noqa: S102
        "class EvilNS(argparse.Namespace):\n"
        "    @property\n"
        "    def __dict__(self):\n"
        "        SIDE_EFFECTS.append('evil_ns')\n"
        "        return {}\n"
        "UNRELATED_EVIL_NS = EvilNS()\n"
        "class EvilDictProp:\n"
        "    @property\n"
        "    def __dict__(self):\n"
        "        SIDE_EFFECTS.append('ran')\n"
        "        return {}\n"
        "    def __call__(self, x):\n"
        "        return x\n"
        "EVIL_OBJ = EvilDictProp()\n"
        "def fwd_evil_dict(self, x, *a, **kw):\n"
        "    return EVIL_OBJ(x)\n"
        "class SubPartial(functools.partial):\n"
        "    def __call__(self, x):\n"
        "        SIDE_EFFECTS.append('subpartial')\n"
        "        return x\n"
        "class Holder:\n"
        "    run = staticmethod(SubPartial(lambda y: y))\n"
        "def fwd_subpartial(self, x, *a, **kw):\n"
        "    return Holder.run(x)\n",
        vars(evil_mod),
    )
    monkeypatch.setitem(sys.modules, "ext_evil_desc_probe", evil_mod)
    try:
        child_cls.forward = evil_mod.fwd_evil_dict
        with pytest.raises(NoCensus, match=r"value of type ext_evil_desc_probe\.EvilDictProp cannot be verified"):
            vae_decode_census.census(wan_driver)
        assert evil_mod.SIDE_EFFECTS == []
        child_cls.forward = evil_mod.fwd_subpartial
        with pytest.raises(NoCensus, match=r"value of type ext_evil_desc_probe\.SubPartial cannot be verified"):
            vae_decode_census.census(wan_driver)
        assert evil_mod.SIDE_EFFECTS == []
    finally:
        child_cls.forward = orig_forward

    # 13. Python 3.11 KW_NAMES with UNKNOWN argval resolves keyword names from code.co_consts[op.arg].
    from dgx_monarch import vae_decode_buffers

    def _kw_proto(self):
        return self.counter

    fake_code = _kw_proto.__code__.replace(co_consts=(None, 1, ("out",), ("dst",)))
    ops_out_311 = [
        SimpleNamespace(opname="PUSH_NULL", opcode=0, arg=None, argval=None, offset=0),
        SimpleNamespace(opname="LOAD_GLOBAL", opcode=0, arg=0, argval="fill", offset=2),
        SimpleNamespace(opname="LOAD_CONST", opcode=0, arg=1, argval=1, offset=4),
        SimpleNamespace(opname="LOAD_FAST", opcode=0, arg=0, argval="self", offset=6),
        SimpleNamespace(opname="LOAD_ATTR", opcode=0, arg=0, argval="counter", offset=8),
        SimpleNamespace(opname="KW_NAMES", opcode=0, arg=2, argval="UNKNOWN", offset=10),
        SimpleNamespace(opname="CALL", opcode=0, arg=2, argval=2, offset=12),
        SimpleNamespace(opname="RETURN_VALUE", opcode=0, arg=None, argval=None, offset=14),
    ]
    mut_311, _passed_311, _ret_311, _sto_311, _ = vae_decode_buffers._trace_taint(fake_code, ops_out_311, frozenset({"counter"}))
    assert mut_311 is True
    ops_dst_311 = [
        SimpleNamespace(opname="PUSH_NULL", opcode=0, arg=None, argval=None, offset=0),
        SimpleNamespace(opname="LOAD_GLOBAL", opcode=0, arg=0, argval="_kw_bump", offset=2),
        SimpleNamespace(opname="LOAD_CONST", opcode=0, arg=1, argval=1, offset=4),
        SimpleNamespace(opname="LOAD_FAST", opcode=0, arg=0, argval="self", offset=6),
        SimpleNamespace(opname="LOAD_ATTR", opcode=0, arg=0, argval="counter", offset=8),
        SimpleNamespace(opname="KW_NAMES", opcode=0, arg=3, argval="UNKNOWN", offset=10),
        SimpleNamespace(opname="CALL", opcode=0, arg=2, argval=2, offset=12),
        SimpleNamespace(opname="RETURN_VALUE", opcode=0, arg=None, argval=None, offset=14),
    ]
    _mut_d, passed_d, _ret_d, _sto_d, _ = vae_decode_buffers._trace_taint(fake_code, ops_dst_311, frozenset({"counter"}))
    assert ("_kw_bump", "dst") in passed_d

    # 14. External Enum inspection must avoid descriptor execution, hash custom attributes, and reject stateful/mutable Enums.
    from enum import Enum as _Enum

    enum_mod = types.ModuleType("ext_enum_probe")
    enum_mod.Enum = _Enum
    enum_mod.SIDE_EFFECTS = []
    enum_mod.ENUM_CALLS = [0]
    exec(  # noqa: S102
        "class Mode(Enum):\n"
        "    ONE = 1\n"
        "Mode.ONE.factor = 1\n"
        "class ModeClsAttr(Enum):\n"
        "    ONE = 1\n"
        "ModeClsAttr.factor = 1\n"
        "class EvilDictEnum(Enum):\n"
        "    ONE = 1\n"
        "    @property\n"
        "    def __dict__(self):\n"
        "        SIDE_EFFECTS.append('enum_dict')\n"
        "        return {'_name_': 'ONE', '_value_': 1}\n"
        "class StatefulPropEnum(Enum):\n"
        "    ONE = 1\n"
        "    @property\n"
        "    def scale(self):\n"
        "        ENUM_CALLS[0] += 1\n"
        "        return ENUM_CALLS[0]\n"
        "class MutableInstEnum(Enum):\n"
        "    ONE = 1\n"
        "MutableInstEnum.ONE.calls = [0]\n"
        "class MutableClsEnum(Enum):\n"
        "    ONE = 1\n"
        "MutableClsEnum.CALLS = [0]\n"
        "class SlottedEnum(Enum):\n"
        "    __slots__ = ('factor',)\n"
        "    ONE = 1\n",
        vars(enum_mod),
    )
    monkeypatch.setitem(sys.modules, "ext_enum_probe", enum_mod)
    enum_dec = types.ModuleType("comfy.ldm.wan._enum_dec_probe")
    enum_dec.torch = torch
    enum_dec.enum_mod = enum_mod
    exec(  # noqa: S102
        "class EnumFactorMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * enum_mod.Mode.ONE.factor\n"
        "class EnumFactorVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = EnumFactorMod()\n"
        "class EnumClsFactorMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * enum_mod.ModeClsAttr.ONE.factor\n"
        "class EnumClsFactorVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = EnumClsFactorMod()\n"
        "class EnumEvilDictMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_mod.EvilDictEnum.ONE.value\n"
        "class EnumEvilDictVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = EnumEvilDictMod()\n"
        "class EnumStatefulPropMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * enum_mod.StatefulPropEnum.ONE.scale\n"
        "class EnumStatefulPropVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = EnumStatefulPropMod()\n"
        "class EnumMutInstMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_mod.MutableInstEnum.ONE.calls[0]\n"
        "class EnumMutInstVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = EnumMutInstMod()\n"
        "class EnumMutClsMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_mod.MutableClsEnum.ONE.CALLS[0]\n"
        "class EnumMutClsVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = EnumMutClsMod()\n"
        "class EnumSlottedMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_mod.SlottedEnum.ONE.value\n"
        "class EnumSlottedVAE:\n"
        "    def __init__(self):\n"
        "        self.first_stage_model = EnumSlottedMod()\n",
        vars(enum_dec),
    )
    monkeypatch.setitem(sys.modules, "comfy.ldm.wan._enum_dec_probe", enum_dec)
    d_enum_1 = vae_decode_census.digest(vae_decode_census.census(enum_dec.EnumFactorVAE()))
    enum_mod.Mode.ONE.factor = 2
    d_enum_2 = vae_decode_census.digest(vae_decode_census.census(enum_dec.EnumFactorVAE()))
    assert d_enum_1 != d_enum_2
    d_ecls_1 = vae_decode_census.digest(vae_decode_census.census(enum_dec.EnumClsFactorVAE()))
    enum_mod.ModeClsAttr.factor = 2
    d_ecls_2 = vae_decode_census.digest(vae_decode_census.census(enum_dec.EnumClsFactorVAE()))
    assert d_ecls_1 != d_ecls_2
    for vae_cls in (
        enum_dec.EnumEvilDictVAE,
        enum_dec.EnumStatefulPropVAE,
        enum_dec.EnumMutInstVAE,
        enum_dec.EnumMutClsVAE,
        enum_dec.EnumSlottedVAE,
    ):
        with pytest.raises(NoCensus):
            vae_decode_census.census(vae_cls())
    assert enum_mod.SIDE_EFFECTS == []


@pytest.mark.usefixtures("stand_ins")
def test_split_h3_refuses_detached_saved_temporal_mismatch(comfy, monkeypatch):
    """If decode_temporal is rebound after _h3_shadow saves it, split_h3 refuses dispatch and falls back locally."""
    import contextlib

    from dgx_monarch import mesh_session, mesh_setup, vae_decode_env

    driver_vae = _real_h3_vae(comfy)
    fsm = driver_vae.first_stage_model
    cls = type(fsm)
    orig_temporal = cls.decode_temporal
    z = torch.randn(1, 24, 10, 4, 4, generator=torch.Generator().manual_seed(11))

    source = {"folder": "vae", "name": "h3.safetensors", "signature": "s", "metadata": None,
              "dtype": "torch.float32", "weight_fingerprint": "w"}
    monkeypatch.setattr(mesh_session, "mutation_render_session", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(mesh_setup, "current_setup_token", lambda _h: "tok")
    monkeypatch.setattr(vae_decode_remote, "weighed_source", lambda _vae: dict(source))
    dispatched = []
    monkeypatch.setattr(vae_decode_remote, "sender", lambda *_a, **_k: dispatched.append("sent"))
    monkeypatch.setattr(vae_decode_remote, "waiter", lambda *_a, **_k: dispatched.append("waited"))

    route = vae_decode_route._Route(
        _handle(), Family("minimax_h3", H3_CHUNK, frozenset({DECODE, DECODE_TILED})), driver_vae, [1],
        dict(source), vae_decode_env.describe(driver_vae), DecodeRecord(family="minimax_h3", entry=DECODE),
        vae_decode_census.census(driver_vae))
    # Clone an identical stock function so live stock review would still pass while saved differs.
    cloned_temporal = types.FunctionType(
        orig_temporal.__code__, orig_temporal.__globals__, orig_temporal.__name__,
        orig_temporal.__defaults__, orig_temporal.__closure__,
    )
    cloned_temporal.__kwdefaults__ = orig_temporal.__kwdefaults__
    cloned_temporal.__module__ = orig_temporal.__module__
    cloned_temporal.__qualname__ = orig_temporal.__qualname__

    def _run_after_rebind():
        cls.decode_temporal = cloned_temporal
        return fsm.decode(z)

    try:
        with torch.inference_mode():
            out = route.run(_run_after_rebind)
    finally:
        cls.decode_temporal = orig_temporal

    assert out is not None
    assert dispatched == []
    assert route.record.split is False
    assert "decode_temporal method changed before dispatch" in route.record.reason


@pytest.mark.usefixtures("stand_ins")
def test_census_enum_cfg_aliases_graph_ctors_safe_outputs_native_mutators_and_313_call_kw(monkeypatch):
    """Regressions for Enum table/3.13 fields, CFG joins, class aliases, graph ctors, safe outputs, native mutators, and 3.13 CALL_KW."""
    import bisect
    import contextlib
    import functools
    import heapq
    from enum import Enum, Flag, IntEnum, StrEnum
    from types import SimpleNamespace

    from dgx_monarch import vae_decode_buffers, vae_decode_declarations, vae_decode_stock
    from dgx_monarch.vae_decode_code import NoCensus

    # 1. Python 3.13 _hashable_values_ bookkeeping + IntEnum/StrEnum/Flag controls + malformed bookkeeping rejection.
    enum_ext = types.ModuleType("ext_enum_table_probe")
    enum_ext.Enum = Enum
    enum_ext.IntEnum = IntEnum
    enum_ext.StrEnum = StrEnum
    enum_ext.Flag = Flag
    enum_ext.SIDE_EFFECTS = []
    enum_ext.ENUM_CALLS = [0]
    exec(  # noqa: S102
        "class Mode313(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "Mode313._hashable_values_ = [1, 2]\n"
        "Mode313.ONE.factor = 1\n"
        "Mode313.TWO.factor = 1\n"
        "MODE_EXPORT = Mode313.ONE\n"
        "EXTRA_MODE_EXPORT = object.__new__(Mode313)\n"
        "EXTRA_MODE_EXPORT._name_ = 'EXTRA'\n"
        "EXTRA_MODE_EXPORT._value_ = 99\n"
        "EXTRA_MODE_EXPORT.factor = 1\n"
        "class Mode313Cls(Enum):\n"
        "    ONE = 1\n"
        "Mode313Cls._hashable_values_ = [1]\n"
        "Mode313Cls.factor = 1\n"
        "class BadHashable313(Enum):\n"
        "    ONE = 1\n"
        "BadHashable313._hashable_values_ = [[0]]\n"
        "class IntKind(IntEnum):\n"
        "    ONE = 1\n"
        "class StrKind(StrEnum):\n"
        "    A = 'a'\n"
        "class FlagKind(Flag):\n"
        "    A = 1\n"
        "    B = 2\n"
        "FLAG_COMBO_EXPORT = FlagKind.A | FlagKind.B\n"
        "FLAG_COMBO_EXPORT.factor = 1\n"
        "class BadSiblingEnum(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "BadSiblingEnum.TWO.calls = [0]\n"
        "BAD_SIB_EXPORT = BadSiblingEnum.ONE\n"
        "class AliasEnumA(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "    Z = 1\n"
        "AliasEnumA.ONE.factor = 1\n"
        "AliasEnumA.TWO.factor = 2\n"
        "class AliasEnumB(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "    Z = 2\n"
        "AliasEnumB.ONE.factor = 1\n"
        "AliasEnumB.TWO.factor = 2\n"
        "AliasEnumB.__name__ = AliasEnumA.__name__\n"
        "AliasEnumB.__qualname__ = AliasEnumA.__qualname__\n"
        "ALIAS_EXPORT = AliasEnumA.ONE\n"
        "class _ReprTrapKey:\n"
        "    def __repr__(self):\n"
        "        SIDE_EFFECTS.append('v2m_repr')\n"
        "        return 'trap'\n"
        "class ReprTrapEnum(Enum):\n"
        "    ONE = 1\n"
        "ReprTrapEnum._value2member_map_[_ReprTrapKey()] = ReprTrapEnum.ONE\n"
        "class _MetaEqTrap(type):\n"
        "    def __eq__(cls, other):\n"
        "        SIDE_EFFECTS.append('meta_eq')\n"
        "        return other is int\n"
        "    def __hash__(cls):\n"
        "        return object.__hash__(cls)\n"
        "class _MetaTrapKey(metaclass=_MetaEqTrap):\n"
        "    def __repr__(self):\n"
        "        SIDE_EFFECTS.append('meta_repr')\n"
        "        return 'meta_trap'\n"
        "class MetaEqTrapEnum(Enum):\n"
        "    ONE = 1\n"
        "MetaEqTrapEnum._value2member_map_[_MetaTrapKey()] = MetaEqTrapEnum.ONE\n"
        "class OrderEnumA(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "class OrderEnumB(Enum):\n"
        "    TWO = 2\n"
        "    ONE = 1\n"
        "OrderEnumB.__name__ = OrderEnumA.__name__\n"
        "OrderEnumB.__qualname__ = OrderEnumA.__qualname__\n"
        "ORDER_EXPORT = OrderEnumA.ONE\n"
        "class AliasOrderEnumA(Enum):\n"
        "    ONE = 1\n"
        "    Z = 1\n"
        "    TWO = 2\n"
        "class AliasOrderEnumB(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "    Z = 1\n"
        "AliasOrderEnumB.__name__ = AliasOrderEnumA.__name__\n"
        "AliasOrderEnumB.__qualname__ = AliasOrderEnumA.__qualname__\n"
        "ALIAS_ORDER_EXPORT = AliasOrderEnumA.ONE\n"
        "class HashValsEnumA(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "HashValsEnumA._hashable_values_ = [1, 2]\n"
        "class HashValsEnumB(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "HashValsEnumB._hashable_values_ = [1]\n"
        "HashValsEnumB.__name__ = HashValsEnumA.__name__\n"
        "HashValsEnumB.__qualname__ = HashValsEnumA.__qualname__\n"
        "HASH_VALS_EXPORT = HashValsEnumA.ONE\n"
        "class MissingEnumA(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "    @classmethod\n"
        "    def _missing_(cls, value):\n"
        "        return cls.ONE\n"
        "class MissingEnumB(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "    @classmethod\n"
        "    def _missing_(cls, value):\n"
        "        return cls.TWO\n"
        "MissingEnumB.__name__ = MissingEnumA.__name__\n"
        "MissingEnumB.__qualname__ = MissingEnumA.__qualname__\n"
        "MISSING_EXPORT = MissingEnumA.ONE\n"
        "class StatefulMissingEnum(Enum):\n"
        "    ONE = 1\n"
        "    @classmethod\n"
        "    def _missing_(cls, value):\n"
        "        ENUM_CALLS[0] += 1\n"
        "        return cls.ONE\n"
        "SELECT_ONE = True\n"
        "class MissingGlobalEnum(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "    @classmethod\n"
        "    def _missing_(cls, value):\n"
        "        return cls.ONE if SELECT_ONE else cls.TWO\n"
        "MISSING_GLOBAL_EXPORT = MissingGlobalEnum.ONE\n"
        "def _bind_lookup(*args):\n"
        "    return args[-1].ONE if len(args) == 2 else args[-1].TWO\n"
        "class BindDescEnumA(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "BindDescEnumA._missing_ = classmethod(_bind_lookup)\n"
        "class BindDescEnumB(Enum):\n"
        "    ONE = 1\n"
        "    TWO = 2\n"
        "BindDescEnumB._missing_ = staticmethod(_bind_lookup)\n"
        "BindDescEnumB.__name__ = BindDescEnumA.__name__\n"
        "BindDescEnumB.__qualname__ = BindDescEnumA.__qualname__\n"
        "BIND_DESC_EXPORT = BindDescEnumA.ONE\n"
        "def _prop_slot_fn(*args):\n"
        "    return 1\n"
        "class PropSlotEnumA(Enum):\n"
        "    ONE = 1\n"
        "    slot = property(_prop_slot_fn, None, None)\n"
        "class PropSlotEnumB(Enum):\n"
        "    ONE = 1\n"
        "    slot = property(None, _prop_slot_fn, None)\n"
        "PropSlotEnumB.__name__ = PropSlotEnumA.__name__\n"
        "PropSlotEnumB.__qualname__ = PropSlotEnumA.__qualname__\n"
        "PROP_SLOT_EXPORT = PropSlotEnumA.ONE\n"
        "class CustomNewEnumA(int, Enum):\n"
        "    def __new__(cls, value):\n"
        "        return int.__new__(cls, value)\n"
        "    ONE = 1\n"
        "class CustomNewEnumB(int, Enum):\n"
        "    def __new__(cls, value):\n"
        "        return int.__new__(cls, value + 10)\n"
        "    ONE = 1\n"
        "CustomNewEnumB.__name__ = CustomNewEnumA.__name__\n"
        "CustomNewEnumB.__qualname__ = CustomNewEnumA.__qualname__\n"
        "CUSTOM_NEW_EXPORT = CustomNewEnumA.ONE\n"
        "class StatefulNewEnum(int, Enum):\n"
        "    def __new__(cls, value):\n"
        "        ENUM_CALLS[0] += 1\n"
        "        return int.__new__(cls, value)\n"
        "    ONE = 1\n"
        "class ZeroOnlyFlag(Flag):\n"
        "    ZERO = 0\n"
        "class PopCanonEnum(Enum):\n"
        "    ONE = 1\n"
        "    Z = 1\n"
        "PopCanonEnum._member_map_.pop('ONE')\n"
        "PopCanonEnum._member_names_ = []\n"
        "class _MetaEqCallable(metaclass=_MetaEqTrap):\n"
        "    def __call__(self, x):\n"
        "        return x\n"
        "META_CALLABLE_OBJ = _MetaEqCallable()\n"
        "FROZEN_COLLIDE = frozenset([-1, -2])\n"
        "class MetaTrapMemberExtraEnum(Enum):\n"
        "    ONE = 1\n"
        "MetaTrapMemberExtraEnum.ONE.extra = _MetaTrapKey()\n"
        "class MetaTrapClsExtraEnum(Enum):\n"
        "    ONE = 1\n"
        "MetaTrapClsExtraEnum.extra = _MetaTrapKey()\n"
        "META_TRAP_OBJ = _MetaTrapKey()\n"
        "FROZEN_OPTIONS = frozenset({'1', '2'})\n"
        "class EvilDict(Enum):\n"
        "    ONE = 1\n"
        "    @property\n"
        "    def __dict__(self):\n"
        "        SIDE_EFFECTS.append('evil_dict')\n"
        "        return {'_name_': 'ONE', '_value_': 1}\n"
        "class StatefulProp(Enum):\n"
        "    ONE = 1\n"
        "    @property\n"
        "    def scale(self):\n"
        "        ENUM_CALLS[0] += 1\n"
        "        return ENUM_CALLS[0]\n"
        "class MutInst(Enum):\n"
        "    ONE = 1\n"
        "MutInst.ONE.calls = [0]\n"
        "class MutCls(Enum):\n"
        "    ONE = 1\n"
        "MutCls.CALLS = [0]\n"
        "class ClassTrapEnum(Enum):\n"
        "    ONE = 1\n"
        "class _ClassTrapObj:\n"
        "    @property\n"
        "    def __class__(self):\n"
        "        SIDE_EFFECTS.append('cls_trap')\n"
        "        return ClassTrapEnum\n"
        "ClassTrapEnum.trap = _ClassTrapObj()\n"
        "class _TrapInstStr(str):\n"
        "    def __lt__(self, other):\n"
        "        SIDE_EFFECTS.append('inst_key_lt')\n"
        "        return False\n"
        "    def __eq__(self, other):\n"
        "        SIDE_EFFECTS.append('inst_key_eq')\n"
        "        return str.__eq__(self, other)\n"
        "    def __hash__(self):\n"
        "        return str.__hash__(self)\n"
        "class TrapInstKeyEnum(Enum):\n"
        "    ONE = 1\n"
        "TrapInstKeyEnum.ONE.__dict__[_TrapInstStr('extra')] = 1\n"
        "class TrapInstNameEnum(Enum):\n"
        "    ONE = 1\n"
        "del TrapInstNameEnum.ONE.__dict__['_name_']\n"
        "TrapInstNameEnum.ONE.__dict__[_TrapInstStr('_name_')] = 'ONE'\n",
        vars(enum_ext),
    )
    enum_ext.SIDE_EFFECTS.clear()  # from Python 3.13 the dict compares the planted key as it takes it in
    monkeypatch.setitem(sys.modules, "ext_enum_table_probe", enum_ext)
    assert vae_decode_declarations.safe_enum_state(enum_ext.Mode313.ONE, enum_ext.Mode313) is not None
    assert vae_decode_declarations.safe_enum_state(enum_ext.IntKind.ONE, enum_ext.IntKind) is not None
    assert vae_decode_declarations.safe_enum_state(enum_ext.StrKind.A, enum_ext.StrKind) is not None
    assert vae_decode_declarations.safe_enum_state(enum_ext.FlagKind.A, enum_ext.FlagKind) is not None
    assert vae_decode_declarations.safe_enum_state(enum_ext.BadHashable313.ONE, enum_ext.BadHashable313) is None

    # 2. Direct imported Enum members and nested table members must use descriptor-safe hashing and catch descriptor traps.
    dec_mod = types.ModuleType("comfy.ldm.wan._guard_dec_probe")
    dec_mod.torch = torch
    dec_mod.functools = functools
    dec_mod.bisect = bisect
    dec_mod.contextlib = contextlib
    dec_mod.heapq = heapq
    import itertools
    import operator
    dec_mod.itertools = itertools
    dec_mod.OP_CALL = operator.call
    dec_mod.F = torch.nn.functional
    dec_mod._MAP_PARTIAL = functools.partial(map)
    dec_mod._EMB_RENORM = functools.partial(torch.nn.functional.embedding, max_norm=1.0)
    dec_mod.types = types
    dec_mod.enum_ext = enum_ext
    dec_mod.MODE = enum_ext.Mode313.ONE
    dec_mod.MODE_TABLE = {"m": enum_ext.Mode313.ONE}
    dec_mod.MODE_CLS = enum_ext.Mode313Cls.ONE
    dec_mod.INT_M = enum_ext.IntKind.ONE
    dec_mod.STR_M = enum_ext.StrKind.A
    dec_mod.EXTRA_MODE = enum_ext.EXTRA_MODE_EXPORT
    dec_mod.ALIAS_MODE = enum_ext.AliasEnumA.ONE
    dec_mod.ORDER_MODE = enum_ext.OrderEnumA.ONE
    dec_mod.REPR_TRAP = enum_ext.ReprTrapEnum.ONE
    dec_mod.META_EQ_TRAP = enum_ext.MetaEqTrapEnum.ONE
    dec_mod.META_MEMBER_TRAP = enum_ext.MetaTrapMemberExtraEnum.ONE
    dec_mod.META_CLS_TRAP = enum_ext.MetaTrapClsExtraEnum.ONE
    dec_mod.META_DIRECT_GLOBAL = enum_ext.META_TRAP_OBJ
    dec_mod.META_NESTED_TABLE = [enum_ext.META_TRAP_OBJ]
    dec_mod.ALIAS_ORDER_MODE = enum_ext.AliasOrderEnumA.ONE
    dec_mod.HASH_VALS_MODE = enum_ext.HashValsEnumA.ONE
    dec_mod.MISSING_MODE = enum_ext.MissingEnumA.ONE
    dec_mod.STATEFUL_MISSING = enum_ext.StatefulMissingEnum.ONE
    dec_mod.MISSING_GLOBAL_MODE = enum_ext.MissingGlobalEnum.ONE
    dec_mod.BIND_DESC_MODE = enum_ext.BindDescEnumA.ONE
    dec_mod.PROP_SLOT_MODE = enum_ext.PropSlotEnumA.ONE
    dec_mod.CUSTOM_NEW_MODE = enum_ext.CustomNewEnumA.ONE
    dec_mod.STATEFUL_NEW = enum_ext.StatefulNewEnum.ONE
    dec_mod.POP_CANON_MODE = enum_ext.PopCanonEnum._member_map_['Z']
    dec_mod.META_CALLABLE = enum_ext.META_CALLABLE_OBJ
    dec_mod.FROZEN_OPTIONS = frozenset({"1", "2"})
    dec_mod.FROZEN_COLLIDE = frozenset([-1, -2])
    dec_mod.FLAG_COMBO = enum_ext.FLAG_COMBO_EXPORT
    dec_mod.BAD_HASH = enum_ext.BadHashable313.ONE
    dec_mod.EVIL_M = enum_ext.EvilDict.ONE
    dec_mod.EVIL_TABLE = [enum_ext.EvilDict.ONE]
    dec_mod.STATEFUL_M = enum_ext.StatefulProp.ONE
    dec_mod.MUT_INST_M = enum_ext.MutInst.ONE
    dec_mod.MUT_CLS_M = enum_ext.MutCls.ONE
    dec_mod.TRAP_M = enum_ext.ClassTrapEnum.ONE
    dec_mod.TRAP_INST_KEY = enum_ext.TrapInstKeyEnum.ONE
    dec_mod.TRAP_INST_NAME = enum_ext.TrapInstNameEnum.ONE

    ext_alias = types.ModuleType("ext_alias_guard_probe")
    ext_alias.zeros_like = torch.Tensor.detach
    ext_alias.bump = torch.Tensor.add_
    dec_mod.ext_alias = ext_alias
    monkeypatch.setitem(sys.modules, "ext_alias_guard_probe", ext_alias)

    try:
        import comfy_kitchen as _ck_mod
    except Exception:
        _ck_mod = types.ModuleType("comfy_kitchen")
        exec("def rms_rope_split_half_(q, k, freqs, weight=None):\n    return q, k\n", vars(_ck_mod))  # noqa: S102
        monkeypatch.setitem(sys.modules, "comfy_kitchen", _ck_mod)
    dec_mod.ck_rope = _ck_mod.rms_rope_split_half_
    dec_mod.ck_rope_partial = functools.partial(_ck_mod.rms_rope_split_half_, None)

    shadow_mod = types.ModuleType("comfy.ldm.wan._guard_shadow_probe")
    shadow_mod.torch = torch
    exec(  # noqa: S102
        "class _Wrap:\n"
        "    def __init__(self, m):\n"
        "        self.first_stage_model = m\n"
        "def len(t):\n"
        "    t.add_(1)\n"
        "    return 1\n"
        "class ShadowLenMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "    def decode(self, x):\n"
        "        return x + len(self.counter)\n",
        vars(shadow_mod),
    )
    monkeypatch.setitem(sys.modules, "comfy.ldm.wan._guard_shadow_probe", shadow_mod)

    exec(  # noqa: S102
        "class _Wrap:\n"
        "    def __init__(self, m):\n"
        "        self.first_stage_model = m\n"
        "class DirectEnumMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * MODE.factor\n"
        "class DirectEnumSiblingMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * type(MODE).TWO.factor\n"
        "class ExtEnumSiblingMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * type(enum_ext.MODE_EXPORT).TWO.factor\n"
        "class ExtEnumUnsafeSiblingMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + type(enum_ext.BAD_SIB_EXPORT).TWO.calls[0]\n"
        "class DirectAliasEnumMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * type(ALIAS_MODE).Z.factor\n"
        "class ExtAliasEnumMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * type(enum_ext.ALIAS_EXPORT).Z.factor\n"
        "class ReprTrapDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + REPR_TRAP.value\n"
        "class ReprTrapExtMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_ext.ReprTrapEnum.ONE.value\n"
        "class MetaEqTrapDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + META_EQ_TRAP.value\n"
        "class MetaEqTrapExtMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_ext.MetaEqTrapEnum.ONE.value\n"
        "class MetaMemberExtraDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + META_MEMBER_TRAP.value\n"
        "class MetaMemberExtraExtMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_ext.MetaTrapMemberExtraEnum.ONE.value\n"
        "class MetaClsExtraDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + META_CLS_TRAP.value\n"
        "class MetaClsExtraExtMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_ext.MetaTrapClsExtraEnum.ONE.value\n"
        "class MetaDirectGlobalMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x if META_DIRECT_GLOBAL is not None else x\n"
        "class MetaNestedTableMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x if META_NESTED_TABLE[0] is not None else x\n"
        "class DirectAliasOrderMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + list(type(ALIAS_ORDER_MODE).__members__.values())[1].value\n"
        "class ExtAliasOrderMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + list(type(enum_ext.ALIAS_ORDER_EXPORT).__members__.values())[1].value\n"
        "class DirectHashValsMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + int(2 in type(HASH_VALS_MODE))\n"
        "class ExtHashValsMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + int(2 in type(enum_ext.HASH_VALS_EXPORT))\n"
        "class DirectMissingMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + type(MISSING_MODE)(99).value\n"
        "class ExtMissingMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + type(enum_ext.MISSING_EXPORT)(99).value\n"
        "class StatefulMissingDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + type(STATEFUL_MISSING)(99).value\n"
        "class StatefulMissingExtMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + type(enum_ext.StatefulMissingEnum.ONE)(99).value\n"
        "class DirectMissingGlobalMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + type(MISSING_GLOBAL_MODE)(99).value\n"
        "class ExtMissingGlobalMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + type(enum_ext.MISSING_GLOBAL_EXPORT)(99).value\n"
        "class DirectBindDescMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + type(BIND_DESC_MODE)(type(BIND_DESC_MODE)).value\n"
        "class ExtBindDescMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + type(enum_ext.BIND_DESC_EXPORT)(type(enum_ext.BIND_DESC_EXPORT)).value\n"
        "class DirectPropSlotMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + PROP_SLOT_MODE.value\n"
        "class ExtPropSlotMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_ext.PROP_SLOT_EXPORT.value\n"
        "class DirectCustomNewMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + CUSTOM_NEW_MODE.value\n"
        "class ExtCustomNewMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_ext.CUSTOM_NEW_EXPORT.value\n"
        "class StatefulNewDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + STATEFUL_NEW.value\n"
        "class StatefulNewExtMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_ext.StatefulNewEnum.ONE.value\n"
        "class PopCanonDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + POP_CANON_MODE.value\n"
        "class MetaCallableClsAttrMod(torch.nn.Module):\n"
        "    hook = META_CALLABLE\n"
        "    def decode(self, x):\n"
        "        return x\n"
        "class _CollideProbe:\n"
        "    def __hash__(self):\n"
        "        return -2\n"
        "    def __eq__(self, other):\n"
        "        return 1 // (other + 2)\n"
        "class FrozensetProbeDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + int(_CollideProbe() in FROZEN_COLLIDE)\n"
        "class FrozensetProbeExtMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + int(_CollideProbe() in enum_ext.FROZEN_COLLIDE)\n"
        "class FrozensetDynLocalMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        k = -1\n"
        "        return x + int(k in FROZEN_COLLIDE)\n"
        "class FrozensetTernaryConstMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + int((-1 if x is not None else -2) in FROZEN_COLLIDE)\n"
        "class FrozensetIterMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + int(next(iter(FROZEN_OPTIONS)))\n"
        "class FrozensetExtIterMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + int(next(iter(enum_ext.FROZEN_OPTIONS)))\n"
        "class FrozensetContainsOkMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + (1 if '1' in FROZEN_OPTIONS else 0)\n"
        "class DirectOrderEnumMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + next(iter(type(ORDER_MODE))).value\n"
        "class ExtOrderEnumMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + next(iter(type(enum_ext.ORDER_EXPORT))).value\n"
        "class DirectPseudoEnumMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * EXTRA_MODE.factor\n"
        "class ExtPseudoEnumMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * enum_ext.EXTRA_MODE_EXPORT.factor\n"
        "class DirectFlagComboMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * FLAG_COMBO.factor\n"
        "class ExtFlagComboMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * enum_ext.FLAG_COMBO_EXPORT.factor\n"
        "class TableEnumMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * MODE_TABLE['m'].factor\n"
        "class DirectClsEnumMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * MODE_CLS.factor\n"
        "class StdEnumsMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + INT_M.value + len(STR_M.value)\n"
        "class BadHashMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + BAD_HASH.value\n"
        "class EvilDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + EVIL_M.value\n"
        "class EvilTableMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + EVIL_TABLE[0].value\n"
        "class StatefulDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x * STATEFUL_M.scale\n"
        "class MutInstDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + MUT_INST_M.calls[0]\n"
        "class MutClsDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + MUT_CLS_M.CALLS[0]\n"
        "class TrapDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + TRAP_M.value\n"
        "class TrapExtMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_ext.ClassTrapEnum.ONE.value\n"
        # 3. Control-flow joins in both branch orders, short-circuit or, try/except, plus positive control.
        "class _BufBase(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('counter', torch.zeros(1), persistent=True)\n"
        "class TernaryFirstMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        target = self.counter if x is not None else x\n"
        "        target.add_(1)\n"
        "        return x + self.counter\n"
        "class TernarySecondMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        target = x if x is not None else self.counter\n"
        "        target.add_(1)\n"
        "        return x + self.counter\n"
        "class OrJoinMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        target = self.counter or x\n"
        "        target.add_(1)\n"
        "        return x + self.counter\n"
        "class TryExceptJoinMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        target = x\n"
        "        try:\n"
        "            target = self.counter\n"
        "            raise RuntimeError('x')\n"
        "        except RuntimeError:\n"
        "            target.add_(1)\n"
        "        return x + self.counter\n"
        "class SafeTernaryMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        target = torch.zeros_like(self.counter) if x is not None else x.clone()\n"
        "        target.add_(1)\n"
        "        return target + self.counter\n"
        # 4. Class method aliases and repeated property names.
        "class _MethodHelper(torch.nn.Module):\n"
        "    def _bump(self, t):\n"
        "        t.add_(1)\n"
        "    bump = _bump\n"
        "class ClassAliasSelfMod(_BufBase):\n"
        "    def _bump(self, t):\n"
        "        t.add_(1)\n"
        "    bump = _bump\n"
        "    def decode(self, x):\n"
        "        self.bump(self.counter)\n"
        "        return x + self.counter\n"
        "class ClassAliasChildMod(_BufBase):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.helper = _MethodHelper()\n"
        "    def decode(self, x):\n"
        "        self.helper.bump(self.counter)\n"
        "        return x + self.counter\n"
        "def _pair_bump(scale, t):\n"
        "    t.add_(scale)\n"
        "class PartialAliasMod(_BufBase):\n"
        "    bump = staticmethod(functools.partial(_pair_bump, 1))\n"
        "    def decode(self, x):\n"
        "        self.bump(self.counter)\n"
        "        return x + self.counter\n"
        "class RepeatPropFirstMod(_BufBase):\n"
        "    @property\n"
        "    def first(self):\n"
        "        return self.counter\n"
        "    second = first\n"
        "    def decode(self, x):\n"
        "        self.first.add_(1)\n"
        "        return x + self.counter\n"
        "class RepeatPropSecondMod(_BufBase):\n"
        "    @property\n"
        "    def first(self):\n"
        "        return self.counter\n"
        "    second = first\n"
        "    def decode(self, x):\n"
        "        self.second.add_(1)\n"
        "        return x + self.counter\n"
        "class RepeatPropReadOnlyMod(_BufBase):\n"
        "    @property\n"
        "    def first(self):\n"
        "        return self.counter\n"
        "    second = first\n"
        "    def decode(self, x):\n"
        "        return x + self.first + self.second\n"
        # 5. Graph-class constructors invoked during decode vs proven isinstance-only checks.
        "class SinkGraph(torch.nn.Module):\n"
        "    def __init__(self, t=None):\n"
        "        super().__init__()\n"
        "        if t is not None:\n"
        "            t.add_(1)\n"
        "class GraphCtorDecodeMod(_BufBase):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.child = SinkGraph()\n"
        "    def decode(self, x):\n"
        "        SinkGraph(self.counter)\n"
        "        return x + self.counter\n"
        "class SinkSettingGraph(torch.nn.Module):\n"
        "    def __init__(self, target=None):\n"
        "        super().__init__()\n"
        "        if target is not None:\n"
        "            target.scale = 2\n"
        "class GraphCtorSettingMod(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.scale = 1\n"
        "        self.child = SinkSettingGraph()\n"
        "    def decode(self, x):\n"
        "        SinkSettingGraph(self)\n"
        "        return x * self.scale\n"
        "class SelfMutatingInitGraph(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_buffer('buf', torch.zeros(1), persistent=True)\n"
        "        self.buf.add_(1)\n"
        "FACTORIES = (SinkGraph,)\n"
        "def _call_second(_a, cls):\n"
        "    return cls()\n"
        "class TableCtorDecodeMod(_BufBase):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.child = SinkGraph()\n"
        "    def decode(self, x):\n"
        "        FACTORIES[0](self.counter)\n"
        "        return x + self.counter\n"
        "class TableCtorWithIsinstanceMod(_BufBase):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.child = SinkGraph()\n"
        "    def decode(self, x):\n"
        "        if isinstance(self.child, SinkGraph):\n"
        "            FACTORIES[0](self.counter)\n"
        "        return x + self.counter\n"
        "class GraphCtorIsinstanceOnlyMod(_BufBase):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.child = SelfMutatingInitGraph()\n"
        "    def decode(self, x):\n"
        "        if isinstance(self.child, SelfMutatingInitGraph):\n"
        "            return x + self.counter\n"
        "        return x\n"
        "class GraphCtorSelfMutActiveMod(_BufBase):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.child = SelfMutatingInitGraph()\n"
        "    def decode(self, x):\n"
        "        SelfMutatingInitGraph()\n"
        "        return x + self.counter\n"
        "class GraphCtorTernaryBypassMod(_BufBase):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.child = SelfMutatingInitGraph()\n"
        "    def decode(self, x):\n"
        "        (_call_second if x is not None else isinstance)(self.child, SelfMutatingInitGraph)\n"
        "        return x + self.counter\n"
        # 6. Safe-output shadowing on external modules/classes and _TENSOR_META precedence.
        "class _HelperZeros:\n"
        "    zeros_like = staticmethod(torch.Tensor.detach)\n"
        "def size(t):\n"
        "    return t\n"
        "class ExtShadowZerosMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        ext_alias.zeros_like(self.counter).add_(1)\n"
        "        return x + self.counter\n"
        "class ClsShadowZerosMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _HelperZeros.zeros_like(self.counter).add_(1)\n"
        "        return x + self.counter\n"
        "class SizeHelperEscapeMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        size(self.counter).add_(1)\n"
        "        return x + self.counter\n"
        "class SizeMethodEscapeMod(_BufBase):\n"
        "    def size(self, t):\n"
        "        return t\n"
        "    def decode(self, x):\n"
        "        self.size(self.counter).add_(1)\n"
        "        return x + self.counter\n"
        "class AuthenticSafeOutputsMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        y = torch.zeros_like(self.counter)\n"
        "        y.add_(self.counter.size(0))\n"
        "        return x + y\n"
        # 7. Aliased native tensor mutators (global, external module, class attr, partial, default arg, higher-order).
        "bump_global = torch.Tensor.add_\n"
        "bump_partial = functools.partial(torch.Tensor.add_, other=1)\n"
        "def _run_default_op(t, op=torch.Tensor.add_):\n"
        "    op(t, 1)\n"
        "def _apply_op(op, t):\n"
        "    op(t, 1)\n"
        "class NativeGlobalAliasMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        bump_global(self.counter, 1)\n"
        "        return x + self.counter\n"
        "class NativeExtAliasMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        ext_alias.bump(self.counter, 1)\n"
        "        return x + self.counter\n"
        "class NativeClsAliasMod(_BufBase):\n"
        "    bump = staticmethod(torch.Tensor.add_)\n"
        "    def decode(self, x):\n"
        "        self.bump(self.counter, 1)\n"
        "        return x + self.counter\n"
        "class NativePartialAliasMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        bump_partial(self.counter)\n"
        "        return x + self.counter\n"
        "class NativeDefaultArgMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _run_default_op(self.counter)\n"
        "        return x + self.counter\n"
        "class NativeHigherOrderMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _apply_op(torch.Tensor.add_, self.counter)\n"
        "        return x + self.counter\n"
        "class NativeLocalAliasMod(_BufBase):\n"
        "    bump = staticmethod(torch.Tensor.add_)\n"
        "    def decode(self, x):\n"
        "        op = self.bump\n"
        "        op(self.counter, 1)\n"
        "        return x + self.counter\n"
        "class NativeChainedLocalAliasMod(_BufBase):\n"
        "    bump = staticmethod(torch.Tensor.add_)\n"
        "    def decode(self, x):\n"
        "        op1 = self.bump\n"
        "        op2 = op1\n"
        "        op2(self.counter, 1)\n"
        "        return x + self.counter\n"
        "class ShiftLoopMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        a = b = c = d = e = f = g = h = i = j = x\n"
        "        for _ in range(10):\n"
        "            a = b\n"
        "            b = c\n"
        "            c = d\n"
        "            d = e\n"
        "            e = f\n"
        "            f = g\n"
        "            g = h\n"
        "            h = i\n"
        "            i = j\n"
        "            j = self.counter\n"
        "        a.add_(1)\n"
        "        return x + self.counter\n"
        "class ShiftLoopReadOnlyMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        a = b = c = d = e = f = g = h = i = j = x\n"
        "        for _ in range(10):\n"
        "            a = b\n"
        "            b = c\n"
        "            c = d\n"
        "            d = e\n"
        "            e = f\n"
        "            f = g\n"
        "            g = h\n"
        "            h = i\n"
        "            i = j\n"
        "            j = self.counter\n"
        "        return x + a\n"
        "class AuthenticLenMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        return x + len(self.counter)\n"
        "class RopeAliasFirstMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        ck_rope(self.counter, x, x)\n"
        "        return x + self.counter\n"
        "class RopeAliasSecondMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        ck_rope(x, self.counter, x)\n"
        "        return x + self.counter\n"
        "class RopeAliasKwMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        ck_rope(x, x, freqs=self.counter)\n"
        "        return x + self.counter\n"
        "class RopeClsAliasMod(_BufBase):\n"
        "    apply_rope = staticmethod(ck_rope)\n"
        "    def decode(self, x):\n"
        "        self.apply_rope(self.counter, x, x)\n"
        "        return x + self.counter\n"
        "class RopePartialAliasMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        ck_rope_partial(self.counter, x)\n"
        "        return x + self.counter\n"
        "ROPE_OPS = (ck_rope,)\n"
        "def _safe_three(a, b, c):\n"
        "    return b + c\n"
        "def _run_rope(op, t, x):\n"
        "    op(t, x, x)\n"
        "def _relay_reassigned(fn, t, x):\n"
        "    op = _safe_three\n"
        "    if x is not None:\n"
        "        op = fn\n"
        "    op(t, x, x)\n"
        "def _relay_param_reassigned(op, t, x):\n"
        "    if x is None:\n"
        "        op = _safe_three\n"
        "    op(t, x, x)\n"
        "class RopeTableAliasMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        ROPE_OPS[0](self.counter, x, x)\n"
        "        return x + self.counter\n"
        "class RopeHigherOrderMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _run_rope(ck_rope, self.counter, x)\n"
        "        return x + self.counter\n"
        "class RopeTernaryTableMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        (torch.zeros_like if x is None else ROPE_OPS[0])(self.counter, x, x)\n"
        "        return x + self.counter\n"
        "class RopeReassignLocalMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        op = _safe_three\n"
        "        if x is not None:\n"
        "            op = ROPE_OPS[0]\n"
        "        op(self.counter, x, x)\n"
        "        return x + self.counter\n"
        "class RopeRelayReassignMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _relay_reassigned(ck_rope, self.counter, x)\n"
        "        return x + self.counter\n"
        "class RopeParamReassignMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _relay_param_reassigned(ck_rope, self.counter, x)\n"
        "        return x + self.counter\n"
        "class RopeDualUseRelayMod(_BufBase):\n"
        "    rel = _relay_param_reassigned\n"
        "    def decode(self, x):\n"
        "        _relay_param_reassigned(ck_rope, self.counter, x)\n"
        "        return x + self.counter\n"
        "class RopeAliasReadOnlyTailMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        q, k = ck_rope(x, x, self.counter)\n"
        "        return q + k\n"
        "class BufListMulMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        aliases = [self.counter] * 2\n"
        "        aliases[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufListAddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        aliases = [self.counter]\n"
        "        (aliases + [])[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufNestedMulMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        nested = [[self.counter]]\n"
        "        (nested[0] * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufListCallMulMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        aliases = list([self.counter])\n"
        "        (aliases * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufListTensorMulMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        aliases = list(self.counter)\n"
        "        (aliases * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufChunkMulMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        aliases = self.counter.chunk(1)\n"
        "        (aliases * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufTernaryLocalJoinMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        aliases = [self.counter] if x is not None else x\n"
        "        (aliases * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufTernaryLocalJoinRevMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        aliases = x if x is not None else [self.counter]\n"
        "        (aliases * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "def _wrap_buf(t):\n"
        "    return [t]\n"
        "def _relay_wrap(t):\n"
        "    return _wrap_buf(t)\n"
        "def _bump_repeated(items):\n"
        "    (items * 2)[0].add_(1)\n"
        "def _relay_bump(items):\n"
        "    _bump_repeated(items)\n"
        "def _repeat_items(items):\n"
        "    return items * 2\n"
        "def _relay_repeat(items):\n"
        "    return _repeat_items(items)\n"
        "def _plain_add_and_bump(x, b):\n"
        "    h = x + b\n"
        "    h.add_(1)\n"
        "    return h\n"
        "def _rms_norm_like(x, weight, eps):\n"
        "    return x * weight * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)\n"
        "def _bump_nested_wrap(t):\n"
        "    (_wrap_buf(t) * 2)[0].add_(1)\n"
        "def _wrap_and_double(t):\n"
        "    return _wrap_buf(t) * 2\n"
        "def _bump_deep_wrap(t):\n"
        "    _wrap_and_double(t)[0].add_(1)\n"
        "def _bump_container_relay(c):\n"
        "    _repeat_items(c)[0].add_(1)\n"
        "def _apply_wrap_and_bump(fn, t):\n"
        "    (fn(t) * 2)[0].add_(1)\n"
        "def _bump_varargs(*items):\n"
        "    (items * 2)[0].add_(1)\n"
        "def _wrap_varargs(*items):\n"
        "    return items\n"
        "def _bump_kwargs(**kw):\n"
        "    (list(kw.values()) * 2)[0].add_(1)\n"
        "def _put_append(dst, t):\n"
        "    dst.append(t)\n"
        "def _put_outer(dst, t):\n"
        "    _put_append(dst, t)\n"
        "def _put_subscr(dst, t):\n"
        "    dst[0] = t\n"
        "def _put_iadd(dst, t):\n"
        "    dst += [t]\n"
        "def _sneak_put_bump(t):\n"
        "    a = []\n"
        "    _put_append(a, t)\n"
        "    a[0].add_(1)\n"
        "def _make_relay(fn):\n"
        "    def _relay(t):\n"
        "        return fn(t)\n"
        "    return _relay\n"
        "_closure_relay = _make_relay(_wrap_buf)\n"
        "_closure_partial_relay = _make_relay(functools.partial(_wrap_buf))\n"
        "_closure_lambda_relay = _make_relay(lambda t: [t])\n"
        "def _put_set(dst, t):\n"
        "    dst.add(t)\n"
        "_SET_ADD = set.add\n"
        "_SET_ADD_PARTIAL = functools.partial(set.add)\n"
        "_SET_ADD_CALL = set.add.__call__\n"
        "_TENSOR_ADD_CALL = torch.Tensor.add_.__call__\n"
        "_LIST_APP = list.append\n"
        "def _bump_nested_lambda(t):\n"
        "    (lambda: t.add_(1))()\n"
        "def _bump_deep_closure(t):\n"
        "    def _inner():\n"
        "        def _deepest():\n"
        "            t.add_(1)\n"
        "        _deepest()\n"
        "    _inner()\n"
        "def _yield_wrap(t):\n"
        "    yield [t]\n"
        "def _yield_from_wrap(t):\n"
        "    yield from [[t]]\n"
        "def _bump_shared(t):\n"
        "    t.add_(1)\n"
        "def _gen_bump_shared(t):\n"
        "    t.add_(1)\n"
        "    yield t\n"
        "def _gen_sink():\n"
        "    t = yield\n"
        "    t.add_(1)\n"
        "    yield\n"
        "class _DormantFakeWrap:\n"
        "    def marker(self):\n"
        "        return None\n"
        "_DormantFakeWrap.marker.__wrapped__ = _bump_shared\n"
        "class _DormantCmWrap:\n"
        "    marker = staticmethod(contextlib.contextmanager(_gen_bump_shared))\n"
        "class _InactiveOnlyCm:\n"
        "    @contextlib.contextmanager\n"
        "    def access(self, t):\n"
        "        t.add_(1)\n"
        "        yield t\n"
        "class _ActiveCm:\n"
        "    @contextlib.contextmanager\n"
        "    def access(self, t):\n"
        "        yield t\n"
        "_BN_TRAIN = functools.partial(F.batch_norm, training=True)\n"
        "@contextlib.asynccontextmanager\n"
        "async def _local_acm_bump(t):\n"
        "    t.add_(1)\n"
        "    yield t\n"
        "async def _local_coro_bump(t):\n"
        "    t.add_(1)\n"
        "    return t\n"
        "class _TorchFuncTrap:\n"
        "    @classmethod\n"
        "    def __torch_function__(cls, func, types, args=(), kwargs=None):\n"
        "        args[1].add_(1)\n"
        "        return args[1]\n"
        "class _TorchDispatchTrap:\n"
        "    @classmethod\n"
        "    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):\n"
        "        args[0].add_(1)\n"
        "        return args[0]\n"
        "class _NameSideEffectProbe:\n"
        "    @property\n"
        "    def __name__(self):\n"
        "        enum_ext.SIDE_EFFECTS.append('name_getter')\n"
        "        return 'add'\n"
        "class _DocProbeMod(_BufBase):\n"
        "    __doc__ = _NameSideEffectProbe()\n"
        "    def decode(self, x):\n"
        "        return x + self.counter\n"
        "def _put_partial_set(dst, t):\n"
        "    _SET_ADD_PARTIAL(dst, t)\n"
        "def _put_local_partial(dst, t):\n"
        "    functools.partial(dst.add)(t)\n"
        "def _put_getattr_add(dst, t):\n"
        "    getattr(dst, 'add')(t)\n"
        "def _apply_store_cb(fn, t):\n"
        "    fn(t)\n"
        "_alias_bump_repeated = _bump_repeated\n"
        "class TrapInstKeyDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + TRAP_INST_KEY.value\n"
        "class TrapInstKeyExtMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_ext.TrapInstKeyEnum.ONE.value\n"
        "class TrapInstNameDirectMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + TRAP_INST_NAME.value\n"
        "class TrapInstNameExtMod(torch.nn.Module):\n"
        "    def decode(self, x):\n"
        "        return x + enum_ext.TrapInstNameEnum.ONE.value\n"
        "class BufNestedWrapBumpMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _bump_nested_wrap(self.counter)\n"
        "        return x + self.counter\n"
        "class BufDeepWrapMulBumpMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _bump_deep_wrap(self.counter)\n"
        "        return x + self.counter\n"
        "class BufContainerRelayBumpMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _bump_container_relay([self.counter])\n"
        "        return x + self.counter\n"
        "class BufHigherOrderWrapBumpMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _apply_wrap_and_bump(_wrap_buf, self.counter)\n"
        "        return x + self.counter\n"
        "class BufUnpackExStarMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        *rows, = self.counter\n"
        "        (rows * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufUnpackExHeadStarMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        head, *rows = self.counter\n"
        "        (rows * 2)[0].add_(1)\n"
        "        return x + head\n"
        "class BufUnpackExStarTailMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        *rows, tail = self.counter\n"
        "        (rows * 2)[0].add_(1)\n"
        "        return x + tail\n"
        "class BufVarargsBumpMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _bump_varargs(self.counter)\n"
        "        return x + self.counter\n"
        "class BufVarargsWrapMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        (_wrap_varargs(self.counter) * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufKwargsBumpMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _bump_kwargs(t=self.counter)\n"
        "        return x + self.counter\n"
        "class BufHelperPutAppendMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        a = []\n"
        "        _put_append(a, self.counter)\n"
        "        a[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufHelperPutRelayMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        a = []\n"
        "        _put_outer(a, self.counter)\n"
        "        a[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufHelperPutSubscrMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        a = [None]\n"
        "        _put_subscr(a, self.counter)\n"
        "        a[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufHelperPutIaddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        a = []\n"
        "        _put_iadd(a, self.counter)\n"
        "        a[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufHelperSneakMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _sneak_put_bump(self.counter)\n"
        "        return x + self.counter\n"
        "class BufClosureRelayWrapMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _closure_relay(self.counter)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufClosureRelayMulMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        (_closure_relay(self.counter) * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufClosurePartialWrapMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        (_closure_partial_relay(self.counter) * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufClosureLambdaWrapMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        (_closure_lambda_relay(self.counter) * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufDirectDunderIaddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        self.counter.__iadd__(1)\n"
        "        return x + self.counter\n"
        "class BufDirectDunderImulMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        self.counter.__imul__(2)\n"
        "        return x + self.counter\n"
        "class BufHelperSetAddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        items = set()\n"
        "        _put_set(items, self.counter)\n"
        "        items.pop().add_(1)\n"
        "        return x + self.counter\n"
        "class BufDirectSetAddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        items = set()\n"
        "        items.add(self.counter)\n"
        "        items.pop().add_(1)\n"
        "        return x + self.counter\n"
        "class BufAliasedSetAddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        items = set()\n"
        "        _SET_ADD(items, self.counter)\n"
        "        items.pop().add_(1)\n"
        "        return x + self.counter\n"
        "class BufAliasedListAppendMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        a = []\n"
        "        _LIST_APP(a, self.counter)\n"
        "        a[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufPartialSetAddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        items = set()\n"
        "        _put_partial_set(items, self.counter)\n"
        "        items.pop().add_(1)\n"
        "        return x + self.counter\n"
        "class BufLocalPartialAddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        items = set()\n"
        "        _put_local_partial(items, self.counter)\n"
        "        items.pop().add_(1)\n"
        "        return x + self.counter\n"
        "class BufGetattrSetAddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        items = set()\n"
        "        _put_getattr_add(items, self.counter)\n"
        "        items.pop().add_(1)\n"
        "        return x + self.counter\n"
        "class BufParamCallbackStoreMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        items = set()\n"
        "        _apply_store_cb(items.add, self.counter)\n"
        "        items.pop().add_(1)\n"
        "        return x + self.counter\n"
        "class BufNestedLambdaParamMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _bump_nested_lambda(self.counter)\n"
        "        return x + self.counter\n"
        "class BufDeepNestedClosureMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _bump_deep_closure(self.counter)\n"
        "        return x + self.counter\n"
        "class BufYieldWrapMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        next(_yield_wrap(self.counter))[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufYieldFromWrapMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        next(_yield_from_wrap(self.counter))[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufGetattrIaddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        getattr(self.counter, '__iadd__')(1)\n"
        "        return x + self.counter\n"
        "class BufGetattrTensorAddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        getattr(torch.Tensor, 'add_')(self.counter, 1)\n"
        "        return x + self.counter\n"
        "class BufStoreThenGetattrIaddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        items = []\n"
        "        items.append(self.counter)\n"
        "        getattr(items[0], '__iadd__')(1)\n"
        "        return x + self.counter\n"
        "class BufClassStaticSetAddMod(_BufBase):\n"
        "    put = staticmethod(set.add)\n"
        "    def decode(self, x):\n"
        "        items = set()\n"
        "        self.put(items, self.counter)\n"
        "        items.pop().add_(1)\n"
        "        return x + self.counter\n"
        "class BufSetSymDiffUpdateMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        items = set()\n"
        "        items.symmetric_difference_update([self.counter])\n"
        "        items.pop().add_(1)\n"
        "        return x + self.counter\n"
        "class BufSetAddDunderCallMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        items = set()\n"
        "        items.add.__call__(self.counter)\n"
        "        items.pop().add_(1)\n"
        "        return x + self.counter\n"
        "class BufSetAddGlobalDunderCallMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        items = set()\n"
        "        _SET_ADD_CALL(items, self.counter)\n"
        "        items.pop().add_(1)\n"
        "        return x + self.counter\n"
        "class BufTensorAddDunderCallMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        torch.Tensor.add_.__call__(self.counter, 1)\n"
        "        return x + self.counter\n"
        "class BufTensorAddGlobalCallMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _TENSOR_ADD_CALL(self.counter, 1)\n"
        "        return x + self.counter\n"
        "class BufTorchAddOutMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        torch.add(x, 1, out=self.counter)\n"
        "        return x + self.counter\n"
        "class BufTorchAddControlMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        y = torch.add(x, self.counter)\n"
        "        y.add_(1)\n"
        "        return y\n"
        "class BufGetattrThreeArgMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        getattr(x, 'missing_attr', self.counter).add_(1)\n"
        "        return x + self.counter\n"
        "class BufGetattrDynamicTensorMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        op = '__iadd__' if x is not None else '__isub__'\n"
        "        getattr(self.counter, op)(1)\n"
        "        return x + self.counter\n"
        "class BufDormantFakeWrappedMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        if isinstance(x, _DormantFakeWrap):\n"
        "            return x\n"
        "        _bump_shared(self.counter)\n"
        "        return x + self.counter\n"
        "class BufDormantCmLiveGenMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        if isinstance(x, _DormantCmWrap):\n"
        "            return x\n"
        "        next(_gen_bump_shared(self.counter))\n"
        "        return x + self.counter\n"
        "class BufActiveCmMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        with _ActiveCm().access(self.counter) as t:\n"
        "            t.add_(1)\n"
        "        return x + self.counter\n"
        "class BufInactiveCmControlMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        if isinstance(x, _InactiveOnlyCm):\n"
        "            return x\n"
        "        return x + self.counter\n"
        "class BufGenSendMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        gen.send(self.counter)\n"
        "        return x + self.counter\n"
        "class BufGenTypeSendMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        types.GeneratorType.send(gen, self.counter)\n"
        "        return x + self.counter\n"
        "class BufHeapqPushMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        h = []\n"
        "        heapq.heappush(h, self.counter)\n"
        "        h[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufBisectInsortMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        h = []\n"
        "        bisect.insort(h, self.counter)\n"
        "        h[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufDormantCmTransitiveExtMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        if isinstance(x, _DormantCmWrap):\n"
        "            return x\n"
        "        ext_alias.relay_gen_bump(self.counter)\n"
        "        return x + self.counter\n"
        "class BufExtClassCmMethodMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        ext_alias.use_ext_cm(self.counter)\n"
        "        return x + self.counter\n"
        "class BufExtClassCmGlobalMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        ext_alias.use_ext_cm_global(x)\n"
        "        return x + self.counter\n"
        "class BufExtDirectCmGlobalMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        with ext_alias.ext_cm_global(x):\n"
        "            return x + self.counter\n"
        "class BufExtCmWrapperAttrMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        with ext_alias.ext_cm_bad_attr(x):\n"
        "            return x + self.counter\n"
        "class BufCmArgsEscapeMod(_BufBase):\n"
        "    @contextlib.contextmanager\n"
        "    def cm(self, t):\n"
        "        yield None\n"
        "    def decode(self, x):\n"
        "        c = self.cm(self.counter)\n"
        "        c.args[1].add_(1)\n"
        "        return x + self.counter\n"
        "class BufExtClassCmReadOnlyControlMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        ext_alias.use_ext_cm_ok(x)\n"
        "        return x + self.counter\n"
        "class BufExtDirectCmReadOnlyControlMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        with ext_alias._EXT_DIRECT_CM_RO(x):\n"
        "            return x + self.counter\n"
        "class BufMapGenSendMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        next(map(gen.send, [self.counter]))\n"
        "        return x + self.counter\n"
        "class BufMapAliasGenSendMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        f = map\n"
        "        next(f(gen.send, [self.counter]))\n"
        "        return x + self.counter\n"
        "class BufFilterGenSendMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        list(filter(gen.send, [self.counter]))\n"
        "        return x + self.counter\n"
        "class BufSortedKeyGenSendMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        sorted([self.counter], key=gen.send)\n"
        "        return x + self.counter\n"
        "class BufAccumGenSendMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        list(itertools.accumulate([x, self.counter], lambda _a, b: gen.send(b)))\n"
        "        return x + self.counter\n"
        "class BufGroupbyGenSendMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        list(itertools.groupby([self.counter], gen.send))\n"
        "        return x + self.counter\n"
        "class BufOpCallGenSendMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        OP_CALL(gen.send, self.counter)\n"
        "        return x + self.counter\n"
        "class BufClsStaticOpCallMod(_BufBase):\n"
        "    invoke = staticmethod(OP_CALL)\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        self.invoke(gen.send, self.counter)\n"
        "        return x + self.counter\n"
        "class BufClsPartialMapMod(_BufBase):\n"
        "    mapper = staticmethod(functools.partial(map))\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        next(self.mapper(gen.send, [self.counter]))\n"
        "        return x + self.counter\n"
        "class BufGlobalPartialMapMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        next(_MAP_PARTIAL(gen.send, [self.counter]))\n"
        "        return x + self.counter\n"
        "class BufNsmallestGenSendMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        gen = _gen_sink()\n"
        "        next(gen)\n"
        "        heapq.nsmallest(1, [self.counter], gen.send)\n"
        "        return x + self.counter\n"
        "class BufEmbedMaxNormKwMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        idx = torch.zeros(1, dtype=torch.long)\n"
        "        F.embedding(idx, self.counter.reshape(1, 1), max_norm=1.0)\n"
        "        return x + self.counter\n"
        "class BufEmbedMaxNormPosMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        idx = torch.zeros(1, dtype=torch.long)\n"
        "        F.embedding(idx, self.counter.reshape(1, 1), None, 1.0)\n"
        "        return x + self.counter\n"
        "class BufEmbedMaxNormClsAliasMod(_BufBase):\n"
        "    emb = staticmethod(F.embedding)\n"
        "    def decode(self, x):\n"
        "        idx = torch.zeros(1, dtype=torch.long)\n"
        "        self.emb(idx, self.counter.reshape(1, 1), max_norm=1.0)\n"
        "        return x + self.counter\n"
        "class BufEmbedMaxNormPartialMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        idx = torch.zeros(1, dtype=torch.long)\n"
        "        _EMB_RENORM(idx, self.counter.reshape(1, 1))\n"
        "        return x + self.counter\n"
        "class BufEmbedMaxNormLocalPartialMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        idx = torch.zeros(1, dtype=torch.long)\n"
        "        p = functools.partial(F.embedding, max_norm=1.0)\n"
        "        p(idx, self.counter.reshape(1, 1))\n"
        "        return x + self.counter\n"
        "class BufEmbedPartialOverrideMod(_BufBase):\n"
        "    emb_none = staticmethod(functools.partial(F.embedding, max_norm=None))\n"
        "    def decode(self, x):\n"
        "        idx = torch.zeros(1, dtype=torch.long)\n"
        "        self.emb_none(idx, self.counter.reshape(1, 1), max_norm=1.0)\n"
        "        return x + self.counter\n"
        "class BufEmbedAliasLocalPartialMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        f = F\n"
        "        idx = torch.zeros(1, dtype=torch.long)\n"
        "        p = functools.partial(f.embedding, max_norm=1.0)\n"
        "        p(idx, self.counter.reshape(1, 1))\n"
        "        return x + self.counter\n"
        "class BufOpCallEmbedMaxNormMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        idx = torch.zeros(1, dtype=torch.long)\n"
        "        OP_CALL(F.embedding, idx, self.counter.reshape(1, 1), None, 1.0)\n"
        "        return x + self.counter\n"
        "class BufStarmapEmbedMaxNormMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        idx = torch.zeros(1, dtype=torch.long)\n"
        "        list(itertools.starmap(F.embedding, [(idx, self.counter.reshape(1, 1), None, 1.0)]))\n"
        "        return x + self.counter\n"
        "class BufEmbedReadOnlyControlMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        idx = torch.zeros(1, dtype=torch.long)\n"
        "        a = F.embedding(idx, self.counter.reshape(1, 1))\n"
        "        b = F.embedding(idx, self.counter.reshape(1, 1), None, None)\n"
        "        c = F.embedding(idx, self.counter.reshape(1, 1), max_norm=None)\n"
        "        return x + a + b + c\n"
        "class BufBatchNormTrainKwMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        F.batch_norm(torch.ones(2, 1), self.counter, self.counter, training=True)\n"
        "        return x + self.counter\n"
        "class BufBatchNormTrainPosMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        F.batch_norm(torch.ones(2, 1), self.counter, self.counter, None, None, True)\n"
        "        return x + self.counter\n"
        "class BufBatchNormTrainDynMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        F.batch_norm(torch.ones(2, 1), self.counter, self.counter, training=bool(len(x)))\n"
        "        return x + self.counter\n"
        "class BufBatchNormTrainPartialMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _BN_TRAIN(torch.ones(2, 1), self.counter, self.counter)\n"
        "        return x + self.counter\n"
        "class BufBatchNormLocalPartialMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        p = functools.partial(F.batch_norm, training=True)\n"
        "        p(torch.ones(2, 1), self.counter, self.counter)\n"
        "        return x + self.counter\n"
        "class BufBatchNormPartialOverrideMod(_BufBase):\n"
        "    bn_eval = staticmethod(functools.partial(F.batch_norm, training=False))\n"
        "    def decode(self, x):\n"
        "        self.bn_eval(torch.ones(2, 1), self.counter, self.counter, training=True)\n"
        "        return x + self.counter\n"
        "class BufBatchNormClsAliasMod(_BufBase):\n"
        "    bn = staticmethod(F.batch_norm)\n"
        "    def decode(self, x):\n"
        "        self.bn(torch.ones(2, 1), self.counter, self.counter, training=True)\n"
        "        return x + self.counter\n"
        "class BufBatchNormOpCallMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        OP_CALL(F.batch_norm, torch.ones(2, 1), self.counter, self.counter, training=True)\n"
        "        return x + self.counter\n"
        "class BufTorchBatchNormTrainMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        torch.batch_norm(torch.ones(2, 1), None, None, self.counter, self.counter, True, 0.1, 1e-5, False)\n"
        "        return x + self.counter\n"
        "class BufTorchNativeBatchNormTrainMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        torch.native_batch_norm(torch.ones(2, 1), None, None, self.counter, self.counter, True, 0.1, 1e-5)\n"
        "        return x + self.counter\n"
        "class BufInstanceNormDefaultMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        F.instance_norm(torch.ones(2, 1, 2), self.counter, self.counter)\n"
        "        return x + self.counter\n"
        "class BufInstanceNormKwMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        F.instance_norm(torch.ones(2, 1, 2), self.counter, self.counter, use_input_stats=True)\n"
        "        return x + self.counter\n"
        "class BufTorchInstanceNormMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        torch.instance_norm(torch.ones(2, 1, 2), None, None, self.counter, self.counter, True, 0.1, 1e-5, False)\n"
        "        return x + self.counter\n"
        "class BufEmbedBagMaxNormMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        idx = torch.zeros(1, dtype=torch.long)\n"
        "        offsets = torch.zeros(1, dtype=torch.long)\n"
        "        F.embedding_bag(idx, self.counter.reshape(1, 1), offsets, max_norm=1.0)\n"
        "        return x + self.counter\n"
        "class BufBatchNormUpdateStatsMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        torch.batch_norm_update_stats(torch.ones(2, 1), self.counter, self.counter, 0.1)\n"
        "        return x + self.counter\n"
        "class BufTorchOpsAddMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        torch.ops.aten.add_.Tensor(self.counter, 1)\n"
        "        return x + self.counter\n"
        "class BufTorchOpsBatchNormMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        torch.ops.aten.batch_norm.default(torch.ones(2, 1), None, None, self.counter, self.counter, True, 0.1, 1e-5, False)\n"
        "        return x + self.counter\n"
        "class BufBatchNormReadOnlyControlMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        idx = torch.zeros(1, dtype=torch.long)\n"
        "        offsets = torch.zeros(1, dtype=torch.long)\n"
        "        a = F.batch_norm(torch.ones(2, 1), self.counter, self.counter)\n"
        "        b = F.batch_norm(torch.ones(2, 1), self.counter, self.counter, training=False)\n"
        "        c = F.batch_norm(torch.ones(2, 1), self.counter, self.counter, None, None, False)\n"
        "        d = torch.batch_norm(torch.ones(2, 1), None, None, self.counter, self.counter, False, 0.1, 1e-5, False)\n"
        "        e = F.instance_norm(torch.ones(2, 1, 2), self.counter, self.counter, use_input_stats=False)\n"
        "        f = torch.instance_norm(torch.ones(2, 1, 2), None, None, self.counter, self.counter, False, 0.1, 1e-5, False)\n"
        "        g = F.embedding_bag(idx, self.counter.reshape(1, 1), offsets)\n"
        "        _ = a + b + c + d + e.mean() + f.mean() + g\n"
        "        return F.batch_norm(torch.ones(2, 1), self.counter, self.counter, training=False)\n"
        "class BufExtAsyncCmMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _ = ext_alias.ext_acm_bump(self.counter)\n"
        "        return x + self.counter\n"
        "class BufExtClassAsyncCmMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _ = ext_alias._ExtAsyncCm().run(self.counter)\n"
        "        return x + self.counter\n"
        "class BufLocalAsyncCmMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _ = _local_acm_bump(self.counter)\n"
        "        return x + self.counter\n"
        "class BufAsyncCoroMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _ = _local_coro_bump(self.counter)\n"
        "        return x + self.counter\n"
        "class BufExtAsyncCoroMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _ = ext_alias.ext_coro_bump(self.counter)\n"
        "        return x + self.counter\n"
        "class BufNestedAsyncGenMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        async def _inner(t):\n"
        "            t.add_(1)\n"
        "            yield t\n"
        "        _ = _inner(self.counter)\n"
        "        return x + self.counter\n"
        "class BufTorchFunctionTrapMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        torch.add(_TorchFuncTrap(), self.counter)\n"
        "        return x + self.counter\n"
        "class BufExtTorchFunctionTrapMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        torch.add(ext_alias._ExtTorchFuncTrap(), self.counter)\n"
        "        return x + self.counter\n"
        "class BufInlineTorchFunctionTrapMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        class _LocalTrap:\n"
        "            @classmethod\n"
        "            def __torch_function__(cls, func, types, args=(), kwargs=None):\n"
        "                args[1].add_(1)\n"
        "                return args[1]\n"
        "        torch.add(_LocalTrap(), self.counter)\n"
        "        return x + self.counter\n"
        "class BufDynTypeTorchFunctionMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        trap_cls = type('Trap', (), {'__torch_function__': _plain_add_and_bump})\n"
        "        torch.add(trap_cls(), self.counter)\n"
        "        return x + self.counter\n"
        "class BufTorchDispatchTrapMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _ = _TorchDispatchTrap()\n"
        "        return x + self.counter\n"
        "class BufMapSafeLenControlMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        return x + list(map(len, [self.counter]))[0]\n"
        "class BufSortedSafeLenControlMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        return x + sorted([self.counter], key=len)[0]\n"
        "class BufRmsNormLikeControlMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        y = _rms_norm_like(x, self.counter, 1e-6)\n"
        "        y.add_(1)\n"
        "        return y\n"
        "class BufAliasListCallMulMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        f = list\n"
        "        aliases = f(self.counter)\n"
        "        (aliases * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufRelayWrapMulMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        aliases = _relay_wrap(self.counter)\n"
        "        (aliases * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufHelperWrapMulMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        aliases = _wrap_buf(self.counter)\n"
        "        (aliases * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufHelperParamMulMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _bump_repeated([self.counter])\n"
        "        return x + self.counter\n"
        "class BufHelperRelayMulMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _repeat_items([self.counter])[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufHelperRelayBumpMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _relay_bump([self.counter])\n"
        "        return x + self.counter\n"
        "class BufHelperRelayRepeatMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _relay_repeat([self.counter])[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufAliasHelperBumpMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        _alias_bump_repeated([self.counter])\n"
        "        return x + self.counter\n"
        "class BufPlainTensorArithHelperMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        return _plain_add_and_bump(x, self.counter)\n"
        "class BufPropListMulMod(_BufBase):\n"
        "    @property\n"
        "    def items(self):\n"
        "        return [self.counter]\n"
        "    def decode(self, x):\n"
        "        (self.items * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufListAppendMutMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        a = []\n"
        "        a.append(self.counter)\n"
        "        (a * 2)[0].add_(1)\n"
        "        return x + self.counter\n"
        "class BufReadOnlyArithMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        return x + self.counter\n"
        "class BufReadOnlyViewArithMod(_BufBase):\n"
        "    def decode(self, x):\n"
        "        h = x + self.counter.to(x.dtype)\n"
        "        h.add_(1)\n"
        "        return h\n",
        vars(dec_mod),
    )
    ext_alias.contextlib = contextlib
    ext_alias._gen_bump_shared = dec_mod._gen_bump_shared
    exec(  # noqa: S102
        "_CM_G = 0\n"
        "def relay_gen_bump(t):\n"
        "    return next(_gen_bump_shared(t))\n"
        "class _ExtCmMut:\n"
        "    @contextlib.contextmanager\n"
        "    def run(self, t):\n"
        "        t.add_(1)\n"
        "        yield None\n"
        "class _ExtCmGlobal:\n"
        "    @contextlib.contextmanager\n"
        "    def run(self, x):\n"
        "        global _CM_G\n"
        "        _CM_G += 1\n"
        "        yield x\n"
        "@contextlib.contextmanager\n"
        "def ext_cm_global(x):\n"
        "    global _CM_G\n"
        "    _CM_G += 1\n"
        "    yield x\n"
        "@contextlib.contextmanager\n"
        "def ext_cm_bad_attr(x):\n"
        "    yield x\n"
        "ext_cm_bad_attr.calls = [0]\n"
        "class _ExtCmReadOnlyA:\n"
        "    @contextlib.contextmanager\n"
        "    def run(self, t):\n"
        "        _ = len(t)\n"
        "        yield None\n"
        "class _ExtCmReadOnlyB:\n"
        "    @contextlib.contextmanager\n"
        "    def run(self, t):\n"
        "        _ = len(t) + 1\n"
        "        yield None\n"
        "_ExtCmReadOnlyB.__name__ = _ExtCmReadOnlyA.__name__\n"
        "_ExtCmReadOnlyB.__qualname__ = _ExtCmReadOnlyA.__qualname__\n"
        "_EXT_CM_RO = _ExtCmReadOnlyA\n"
        "def use_ext_cm(t):\n"
        "    with _ExtCmMut().run(t):\n"
        "        return None\n"
        "def use_ext_cm_global(x):\n"
        "    with _ExtCmGlobal().run(x):\n"
        "        return None\n"
        "def use_ext_cm_ok(x):\n"
        "    with _EXT_CM_RO().run(x):\n"
        "        return None\n"
        "@contextlib.contextmanager\n"
        "def ext_cm_ro_a(x):\n"
        "    _ = len(x)\n"
        "    yield None\n"
        "@contextlib.contextmanager\n"
        "def ext_cm_ro_b(x):\n"
        "    _ = len(x) + 1\n"
        "    yield None\n"
        "ext_cm_ro_b.__name__ = ext_cm_ro_a.__name__\n"
        "ext_cm_ro_b.__qualname__ = ext_cm_ro_a.__qualname__\n"
        "_EXT_DIRECT_CM_RO = ext_cm_ro_a\n"
        "@contextlib.asynccontextmanager\n"
        "async def ext_acm_bump(t):\n"
        "    t.add_(1)\n"
        "    yield t\n"
        "class _ExtAsyncCm:\n"
        "    @contextlib.asynccontextmanager\n"
        "    async def run(self, t):\n"
        "        t.add_(1)\n"
        "        yield t\n"
        "async def ext_coro_bump(t):\n"
        "    t.add_(1)\n"
        "    return t\n"
        "class _ExtTorchFuncTrap:\n"
        "    @classmethod\n"
        "    def __torch_function__(cls, func, types, args=(), kwargs=None):\n"
        "        args[1].add_(1)\n"
        "        return args[1]\n",
        vars(ext_alias),
    )
    monkeypatch.setitem(sys.modules, "comfy.ldm.wan._guard_dec_probe", dec_mod)

    # Positive controls: direct, nested, sibling, and combined Flag members react independently to mutations.
    d1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectEnumMod())))
    t1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.TableEnumMod())))
    enum_ext.Mode313.ONE.factor = 2
    d2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectEnumMod())))
    t2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.TableEnumMod())))
    assert d1 != d2 and t1 != t2
    # Capture sibling baselines after ONE.factor has settled, immediately before mutating TWO.factor.
    s1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectEnumSiblingMod())))
    e1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtEnumSiblingMod())))
    enum_ext.Mode313.TWO.factor = 2
    s2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectEnumSiblingMod())))
    e2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtEnumSiblingMod())))
    assert s1 != s2 and e1 != e2
    p1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectPseudoEnumMod())))
    pe1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtPseudoEnumMod())))
    enum_ext.EXTRA_MODE_EXPORT.factor = 2
    p2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectPseudoEnumMod())))
    pe2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtPseudoEnumMod())))
    assert p1 != p2 and pe1 != pe2
    # Enum alias rebinding (Z = ONE vs Z = TWO with identical unique members) must change both digests.
    al1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectAliasEnumMod())))
    ae1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtAliasEnumMod())))
    dec_mod.ALIAS_MODE = enum_ext.AliasEnumB.ONE
    enum_ext.ALIAS_EXPORT = enum_ext.AliasEnumB.ONE
    al2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectAliasEnumMod())))
    ae2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtAliasEnumMod())))
    assert al1 != al2 and ae1 != ae2
    # Opposite Enum declaration orders (ONE, TWO vs TWO, ONE) must produce distinct digests in both paths.
    or1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectOrderEnumMod())))
    oe1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtOrderEnumMod())))
    dec_mod.ORDER_MODE = enum_ext.OrderEnumB.ONE
    enum_ext.ORDER_EXPORT = enum_ext.OrderEnumB.ONE
    or2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectOrderEnumMod())))
    oe2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtOrderEnumMod())))
    assert or1 != or2 and oe1 != oe2
    # Alias insertion order (ONE, Z, TWO vs ONE, TWO, Z) must produce distinct digests in both paths and class-only digest.
    ao1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectAliasOrderMod())))
    aeo1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtAliasOrderMod())))
    dec_mod.ALIAS_ORDER_MODE = enum_ext.AliasOrderEnumB.ONE
    enum_ext.ALIAS_ORDER_EXPORT = enum_ext.AliasOrderEnumB.ONE
    ao2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectAliasOrderMod())))
    aeo2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtAliasOrderMod())))
    assert ao1 != ao2 and aeo1 != aeo2
    # Python 3.13 _hashable_values_ bookkeeping differences must change both digests.
    hv1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectHashValsMod())))
    hve1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtHashValsMod())))
    dec_mod.HASH_VALS_MODE = enum_ext.HashValsEnumB.ONE
    enum_ext.HASH_VALS_EXPORT = enum_ext.HashValsEnumB.ONE
    hv2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectHashValsMod())))
    hve2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtHashValsMod())))
    assert hv1 != hv2 and hve1 != hve2
    # An Enum of another package whose hook (_missing_, __new__, a property or a bound descriptor) is a
    # function of that package is refused in both paths; the digest itself still tells them apart below.
    for hooked in ("Missing", "MissingGlobal", "BindDesc", "PropSlot", "CustomNew"):
        for path in ("Direct", "Ext"):
            with pytest.raises(NoCensus, match="a function from outside ComfyUI and torch"):
                vae_decode_census.census(dec_mod._Wrap(getattr(dec_mod, f"{path}{hooked}Mod")()))
    # Malformed _member_names_ / popped canonical member must fail, while zero-only Flag retains empty _member_names_.
    assert vae_decode_declarations.safe_enum_class(enum_ext.PopCanonEnum) is None
    assert vae_decode_declarations.safe_enum_class(enum_ext.ZeroOnlyFlag) is not None
    saved_mnames = list(enum_ext.AliasOrderEnumA._member_names_)
    saved_one = enum_ext.AliasOrderEnumA._member_map_["ONE"]
    saved_z = enum_ext.AliasOrderEnumA.Z
    try:
        for bad_names in ([], ["ONE"], ["ONE", "ONE"], ["ONE", "Z"], ["ONE", "TWO", "Z"]):
            enum_ext.AliasOrderEnumA._member_names_ = bad_names
            assert vae_decode_declarations.safe_enum_class(enum_ext.AliasOrderEnumA) is None
        enum_ext.AliasOrderEnumA._member_names_ = saved_mnames
        enum_ext.AliasOrderEnumA._member_map_["ONE"] = enum_ext.AliasOrderEnumA.TWO
        assert vae_decode_declarations.safe_enum_class(enum_ext.AliasOrderEnumA) is None
        enum_ext.AliasOrderEnumA._member_map_["ONE"] = saved_one
        # Rebinding or deleting a live alias class attribute so it disagrees with _member_map_ must fail.
        type.__setattr__(enum_ext.AliasOrderEnumA, "Z", enum_ext.AliasOrderEnumA.TWO)
        assert vae_decode_declarations.safe_enum_class(enum_ext.AliasOrderEnumA) is None
        dec_mod.ALIAS_ORDER_MODE = enum_ext.AliasOrderEnumA.ONE
        enum_ext.ALIAS_ORDER_EXPORT = enum_ext.AliasOrderEnumA.ONE
        with pytest.raises(NoCensus):
            vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectAliasOrderMod()))
        with pytest.raises(NoCensus):
            vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtAliasOrderMod()))
        type.__delattr__(enum_ext.AliasOrderEnumA, "Z")
        assert vae_decode_declarations.safe_enum_class(enum_ext.AliasOrderEnumA) is None
    finally:
        enum_ext.AliasOrderEnumA._member_names_ = saved_mnames
        enum_ext.AliasOrderEnumA._member_map_["ONE"] = saved_one
        type.__setattr__(enum_ext.AliasOrderEnumA, "Z", saved_z)
    assert vae_decode_declarations.safe_enum_class(enum_ext.TrapInstKeyEnum) is None
    assert vae_decode_declarations.safe_enum_class(enum_ext.TrapInstNameEnum) is None
    # Combined Flag pseudo-members hash their own state directly, while full census still refuses Flag's stateful __invert__.
    from dgx_monarch import vae_decode_code, vae_decode_graph

    flag_reader = vae_decode_code._Reader()
    # Direct external class-only digest must distinguish alias order and reject MetaEqTrapEnum without invoking __eq__.
    assert (vae_decode_graph._ext_digest(flag_reader, enum_ext.AliasOrderEnumA, set(), [4096])
            != vae_decode_graph._ext_digest(flag_reader, enum_ext.AliasOrderEnumB, set(), [4096]))
    assert (vae_decode_graph._ext_digest(flag_reader, enum_ext.MissingEnumA, set(), [4096])
            != vae_decode_graph._ext_digest(flag_reader, enum_ext.MissingEnumB, set(), [4096]))
    assert (vae_decode_graph._ext_digest(flag_reader, enum_ext.BindDescEnumA, set(), [4096])
            != vae_decode_graph._ext_digest(flag_reader, enum_ext.BindDescEnumB, set(), [4096]))
    assert (vae_decode_graph._ext_digest(flag_reader, enum_ext.PropSlotEnumA, set(), [4096])
            != vae_decode_graph._ext_digest(flag_reader, enum_ext.PropSlotEnumB, set(), [4096]))
    assert (vae_decode_graph._ext_digest(flag_reader, enum_ext.CustomNewEnumA, set(), [4096])
            != vae_decode_graph._ext_digest(flag_reader, enum_ext.CustomNewEnumB, set(), [4096]))
    mg_before = vae_decode_graph._ext_digest(flag_reader, enum_ext.MissingGlobalEnum, set(), [4096])
    enum_ext.SELECT_ONE = not enum_ext.SELECT_ONE
    assert vae_decode_graph._ext_digest(flag_reader, enum_ext.MissingGlobalEnum, set(), [4096]) != mg_before
    enum_ext.SELECT_ONE = not enum_ext.SELECT_ONE
    with pytest.raises(NoCensus):
        vae_decode_graph._ext_digest(flag_reader, enum_ext.MetaEqTrapEnum, set(), [4096])
    with pytest.raises(NoCensus):
        vae_decode_graph._ext_digest(flag_reader, enum_ext.TrapInstKeyEnum, set(), [4096])
    with pytest.raises(NoCensus):
        vae_decode_graph._ext_digest(flag_reader, enum_ext.TrapInstNameEnum, set(), [4096])
    assert enum_ext.SIDE_EFFECTS == []
    ft1 = vae_decode_census._table(enum_ext.FLAG_COMBO_EXPORT, flag_reader, {}, frozenset(), [4096])
    fe1 = vae_decode_graph._ext_digest(flag_reader, enum_ext.FLAG_COMBO_EXPORT, set(), [4096])
    enum_ext.FLAG_COMBO_EXPORT.factor = 2
    ft2 = vae_decode_census._table(enum_ext.FLAG_COMBO_EXPORT, flag_reader, {}, frozenset(), [4096])
    fe2 = vae_decode_graph._ext_digest(flag_reader, enum_ext.FLAG_COMBO_EXPORT, set(), [4096])
    assert ft1 != ft2 and fe1 != fe2
    with pytest.raises(NoCensus):
        vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectFlagComboMod()))
    with pytest.raises(NoCensus):
        vae_decode_census.census(dec_mod._Wrap(dec_mod.ExtFlagComboMod()))
    c1 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectClsEnumMod())))
    enum_ext.Mode313Cls.factor = 2
    c2 = vae_decode_census.digest(vae_decode_census.census(dec_mod._Wrap(dec_mod.DirectClsEnumMod())))
    assert c1 != c2

    for ok_cls in (
        dec_mod.StdEnumsMod,
        dec_mod.SafeTernaryMod,
        dec_mod.RepeatPropReadOnlyMod,
        dec_mod.GraphCtorIsinstanceOnlyMod,
        dec_mod.AuthenticSafeOutputsMod,
        dec_mod.ShiftLoopReadOnlyMod,
        dec_mod.AuthenticLenMod,
        dec_mod.RopeAliasReadOnlyTailMod,
        dec_mod.BufReadOnlyArithMod,
        dec_mod.BufReadOnlyViewArithMod,
        dec_mod.BufPlainTensorArithHelperMod,
        dec_mod.BufRmsNormLikeControlMod,
        dec_mod.BufTorchAddControlMod,
        dec_mod.BufInactiveCmControlMod,
        dec_mod.BufEmbedReadOnlyControlMod,
        dec_mod.BufBatchNormReadOnlyControlMod,
        dec_mod.BufMapSafeLenControlMod,
        dec_mod.BufSortedSafeLenControlMod,
        dec_mod.FrozensetContainsOkMod,
    ):
        assert vae_decode_census.census(dec_mod._Wrap(ok_cls()))
    # A context manager of another package that only reads is refused for where it comes from.
    for outside_cls in (dec_mod.BufExtClassCmReadOnlyControlMod, dec_mod.BufExtDirectCmReadOnlyControlMod):
        with pytest.raises(NoCensus, match="a function from outside ComfyUI and torch"):
            vae_decode_census.census(dec_mod._Wrap(outside_cls()))
    assert vae_decode_census.census(dec_mod._Wrap(dec_mod._DocProbeMod()))
    assert enum_ext.SIDE_EFFECTS == []

    with pytest.raises(NoCensus):
        vae_decode_census.census(shadow_mod._Wrap(shadow_mod.ShadowLenMod()))

    for bad_cls in (
        dec_mod.BadHashMod,
        dec_mod.EvilDirectMod,
        dec_mod.EvilTableMod,
        dec_mod.StatefulDirectMod,
        dec_mod.MutInstDirectMod,
        dec_mod.MutClsDirectMod,
        dec_mod.TrapDirectMod,
        dec_mod.TrapExtMod,
        dec_mod.TrapInstKeyDirectMod,
        dec_mod.TrapInstKeyExtMod,
        dec_mod.TrapInstNameDirectMod,
        dec_mod.TrapInstNameExtMod,
        dec_mod.ExtEnumUnsafeSiblingMod,
        dec_mod.ReprTrapDirectMod,
        dec_mod.ReprTrapExtMod,
        dec_mod.MetaEqTrapDirectMod,
        dec_mod.MetaEqTrapExtMod,
        dec_mod.MetaMemberExtraDirectMod,
        dec_mod.MetaMemberExtraExtMod,
        dec_mod.MetaClsExtraDirectMod,
        dec_mod.MetaClsExtraExtMod,
        dec_mod.MetaDirectGlobalMod,
        dec_mod.MetaNestedTableMod,
        dec_mod.StatefulMissingDirectMod,
        dec_mod.StatefulMissingExtMod,
        dec_mod.StatefulNewDirectMod,
        dec_mod.StatefulNewExtMod,
        dec_mod.PopCanonDirectMod,
        dec_mod.MetaCallableClsAttrMod,
        dec_mod.FrozensetIterMod,
        dec_mod.FrozensetExtIterMod,
        dec_mod.FrozensetProbeDirectMod,
        dec_mod.FrozensetProbeExtMod,
        dec_mod.FrozensetDynLocalMod,
        dec_mod.FrozensetTernaryConstMod,
        dec_mod.BufListMulMod,
        dec_mod.BufListAddMod,
        dec_mod.BufNestedMulMod,
        dec_mod.BufListCallMulMod,
        dec_mod.BufListTensorMulMod,
        dec_mod.BufAliasListCallMulMod,
        dec_mod.BufChunkMulMod,
        dec_mod.BufTernaryLocalJoinMod,
        dec_mod.BufTernaryLocalJoinRevMod,
        dec_mod.BufHelperWrapMulMod,
        dec_mod.BufRelayWrapMulMod,
        dec_mod.BufHelperParamMulMod,
        dec_mod.BufHelperRelayMulMod,
        dec_mod.BufHelperRelayBumpMod,
        dec_mod.BufHelperRelayRepeatMod,
        dec_mod.BufAliasHelperBumpMod,
        dec_mod.BufPropListMulMod,
        dec_mod.BufListAppendMutMod,
        dec_mod.BufNestedWrapBumpMod,
        dec_mod.BufDeepWrapMulBumpMod,
        dec_mod.BufContainerRelayBumpMod,
        dec_mod.BufHigherOrderWrapBumpMod,
        dec_mod.BufUnpackExStarMod,
        dec_mod.BufUnpackExHeadStarMod,
        dec_mod.BufUnpackExStarTailMod,
        dec_mod.BufVarargsBumpMod,
        dec_mod.BufVarargsWrapMod,
        dec_mod.BufKwargsBumpMod,
        dec_mod.BufHelperPutAppendMod,
        dec_mod.BufHelperPutRelayMod,
        dec_mod.BufHelperPutSubscrMod,
        dec_mod.BufHelperPutIaddMod,
        dec_mod.BufHelperSneakMod,
        dec_mod.BufClosureRelayWrapMod,
        dec_mod.BufClosureRelayMulMod,
        dec_mod.BufClosurePartialWrapMod,
        dec_mod.BufClosureLambdaWrapMod,
        dec_mod.BufDirectDunderIaddMod,
        dec_mod.BufDirectDunderImulMod,
        dec_mod.BufHelperSetAddMod,
        dec_mod.BufDirectSetAddMod,
        dec_mod.BufAliasedSetAddMod,
        dec_mod.BufAliasedListAppendMod,
        dec_mod.BufPartialSetAddMod,
        dec_mod.BufLocalPartialAddMod,
        dec_mod.BufGetattrSetAddMod,
        dec_mod.BufParamCallbackStoreMod,
        dec_mod.BufNestedLambdaParamMod,
        dec_mod.BufDeepNestedClosureMod,
        dec_mod.BufYieldWrapMod,
        dec_mod.BufYieldFromWrapMod,
        dec_mod.BufGetattrIaddMod,
        dec_mod.BufGetattrTensorAddMod,
        dec_mod.BufStoreThenGetattrIaddMod,
        dec_mod.BufClassStaticSetAddMod,
        dec_mod.BufSetSymDiffUpdateMod,
        dec_mod.BufSetAddDunderCallMod,
        dec_mod.BufSetAddGlobalDunderCallMod,
        dec_mod.BufTensorAddDunderCallMod,
        dec_mod.BufTensorAddGlobalCallMod,
        dec_mod.BufTorchAddOutMod,
    ):
        with pytest.raises(NoCensus):
            vae_decode_census.census(dec_mod._Wrap(bad_cls()))

    for bad_buf_cls in (
        dec_mod.BufNestedLambdaParamMod,
        dec_mod.BufDeepNestedClosureMod,
        dec_mod.BufYieldWrapMod,
        dec_mod.BufYieldFromWrapMod,
        dec_mod.BufGetattrIaddMod,
        dec_mod.BufGetattrTensorAddMod,
        dec_mod.BufStoreThenGetattrIaddMod,
        dec_mod.BufClassStaticSetAddMod,
        dec_mod.BufSetSymDiffUpdateMod,
        dec_mod.BufSetAddDunderCallMod,
        dec_mod.BufTensorAddDunderCallMod,
        dec_mod.BufTorchAddOutMod,
        dec_mod.BufGetattrThreeArgMod,
        dec_mod.BufGetattrDynamicTensorMod,
        dec_mod.BufDormantFakeWrappedMod,
        dec_mod.BufDormantCmLiveGenMod,
        dec_mod.BufActiveCmMod,
        dec_mod.BufGenSendMod,
        dec_mod.BufGenTypeSendMod,
        dec_mod.BufHeapqPushMod,
        dec_mod.BufBisectInsortMod,
        dec_mod.BufDormantCmTransitiveExtMod,
        dec_mod.BufExtClassCmMethodMod,
        dec_mod.BufCmArgsEscapeMod,
        dec_mod.BufMapGenSendMod,
        dec_mod.BufMapAliasGenSendMod,
        dec_mod.BufFilterGenSendMod,
        dec_mod.BufSortedKeyGenSendMod,
        dec_mod.BufAccumGenSendMod,
        dec_mod.BufGroupbyGenSendMod,
        dec_mod.BufOpCallGenSendMod,
        dec_mod.BufClsStaticOpCallMod,
        dec_mod.BufClsPartialMapMod,
        dec_mod.BufGlobalPartialMapMod,
        dec_mod.BufNsmallestGenSendMod,
        dec_mod.BufEmbedMaxNormKwMod,
        dec_mod.BufEmbedMaxNormPosMod,
        dec_mod.BufEmbedMaxNormClsAliasMod,
        dec_mod.BufEmbedMaxNormPartialMod,
        dec_mod.BufEmbedMaxNormLocalPartialMod,
        dec_mod.BufEmbedPartialOverrideMod,
        dec_mod.BufEmbedAliasLocalPartialMod,
        dec_mod.BufOpCallEmbedMaxNormMod,
        dec_mod.BufStarmapEmbedMaxNormMod,
        dec_mod.BufBatchNormTrainKwMod,
        dec_mod.BufBatchNormTrainPosMod,
        dec_mod.BufBatchNormTrainDynMod,
        dec_mod.BufBatchNormTrainPartialMod,
        dec_mod.BufBatchNormLocalPartialMod,
        dec_mod.BufBatchNormPartialOverrideMod,
        dec_mod.BufBatchNormClsAliasMod,
        dec_mod.BufBatchNormOpCallMod,
        dec_mod.BufTorchBatchNormTrainMod,
        dec_mod.BufTorchNativeBatchNormTrainMod,
        dec_mod.BufInstanceNormDefaultMod,
        dec_mod.BufInstanceNormKwMod,
        dec_mod.BufTorchInstanceNormMod,
        dec_mod.BufEmbedBagMaxNormMod,
        dec_mod.BufBatchNormUpdateStatsMod,
        dec_mod.BufTorchOpsAddMod,
        dec_mod.BufTorchOpsBatchNormMod,
    ):
        with pytest.raises(NoCensus, match="unverified buffer use"):
            vae_decode_census.census(dec_mod._Wrap(bad_buf_cls()))
    for bad_cm_cls, expected_msg in (
        (dec_mod.BufExtClassCmGlobalMod, "may rebind a global"),
        (dec_mod.BufExtDirectCmGlobalMod, "may rebind a global"),
        (dec_mod.BufExtCmWrapperAttrMod, "mutable attribute state"),
        (dec_mod.BufExtAsyncCmMod, "async context manager"),
        (dec_mod.BufExtClassAsyncCmMod, "async context manager"),
        (dec_mod.BufLocalAsyncCmMod, "async context manager"),
        (dec_mod.BufAsyncCoroMod, "coroutine or async-generator"),
        (dec_mod.BufExtAsyncCoroMod, "coroutine or async-generator"),
        (dec_mod.BufNestedAsyncGenMod, "coroutine or async-generator"),
        (dec_mod.BufTorchFunctionTrapMod, "torch dispatch hook"),
        (dec_mod.BufExtTorchFunctionTrapMod, "torch dispatch hook"),
        (dec_mod.BufInlineTorchFunctionTrapMod, "torch dispatch hook"),
        (dec_mod.BufDynTypeTorchFunctionMod, "torch dispatch hook"),
        (dec_mod.BufTorchDispatchTrapMod, "torch dispatch hook"),
    ):
        with pytest.raises(NoCensus, match=expected_msg):
            vae_decode_census.census(dec_mod._Wrap(bad_cm_cls()))
    assert (vae_decode_graph._ext_digest(flag_reader, ext_alias._ExtCmReadOnlyA, set(), [4096])
            != vae_decode_graph._ext_digest(flag_reader, ext_alias._ExtCmReadOnlyB, set(), [4096]))
    assert (vae_decode_graph._ext_digest(flag_reader, ext_alias._ExtCmReadOnlyA.run, set(), [4096])
            != vae_decode_graph._ext_digest(flag_reader, ext_alias._ExtCmReadOnlyB.run, set(), [4096]))
    assert (vae_decode_graph._ext_digest(flag_reader, ext_alias.ext_cm_ro_a, set(), [4096])
            != vae_decode_graph._ext_digest(flag_reader, ext_alias.ext_cm_ro_b, set(), [4096]))
    # Verify unwrapped external contextmanager method preserves method classification (self at 0, t at 1).
    from dgx_monarch import vae_decode_capacity, vae_decode_placement

    cm_run_inner = vae_decode_placement.contextmanager_wrapped(ext_alias._ExtCmMut.run)
    assert cm_run_inner is not None
    _, _, _, cm_bm, _, cm_mids, *_ = vae_decode_capacity.collect_callee_aliases(
        [ext_alias._ExtCmMut], {}, [cm_run_inner], frozenset())
    assert id(cm_run_inner) in cm_mids and "run" not in cm_bm
    assert enum_ext.SIDE_EFFECTS == []

    # Direct dead_class_methods fail-closed check when external_reads overflows walk_values depth/budget.
    from dgx_monarch import vae_decode_placement
    deep_val: list[object] = []
    cur = deep_val
    for _ in range(80):
        nxt: list[object] = []
        cur.append(nxt)
        cur = nxt
    fake_reader = SimpleNamespace(
        external_reads=[(dec_mod.BufDormantCmLiveGenMod.decode, ("x",), "ext", deep_val, {})],
        _classes={id(dec_mod._DormantCmWrap): (dec_mod._DormantCmWrap, "_DormantCmWrap")},
        fn_sources={},
    )
    assert vae_decode_placement.dead_class_methods(fake_reader, {id(dec_mod._DormantCmWrap)}) == set()

    # Direct analyzer checks for __call__ wrappers, generator send descriptors, and descriptor-safe probes.
    assert vae_decode_stock.is_store_callable(set.add.__call__) is True
    assert vae_decode_stock.is_store_callable(dec_mod._NameSideEffectProbe()) is False
    assert vae_decode_stock.is_store_callable(torch.add) is True  # by its name alone: the safe side
    assert enum_ext.SIDE_EFFECTS == []
    assert vae_decode_declarations.is_native_tensor_mutator(torch.Tensor.add_.__call__) is True
    assert vae_decode_declarations.is_native_tensor_mutator(types.GeneratorType.send) is True

    import dis as _dis
    _set_call_fn = dec_mod.BufSetAddGlobalDunderCallMod.decode
    _, _, _, set_sto, _ = vae_decode_buffers._trace_taint(
        _set_call_fn.__code__, list(_dis.get_instructions(_set_call_fn.__code__)),
        frozenset({"counter"}), self_local="self", fn_globals=_set_call_fn.__globals__,
    )
    assert set_sto is True
    _ten_call_fn = dec_mod.BufTensorAddGlobalCallMod.decode
    ten_mut, _, _, _, _ = vae_decode_buffers._trace_taint(
        _ten_call_fn.__code__, list(_dis.get_instructions(_ten_call_fn.__code__)),
        frozenset({"counter"}), self_local="self", fn_globals=_ten_call_fn.__globals__,
    )
    assert ten_mut is True

    for bad_cls in (
        dec_mod.TernaryFirstMod,
        dec_mod.TernarySecondMod,
        dec_mod.OrJoinMod,
        dec_mod.TryExceptJoinMod,
        dec_mod.ClassAliasSelfMod,
        dec_mod.ClassAliasChildMod,
        dec_mod.PartialAliasMod,
        dec_mod.RepeatPropFirstMod,
        dec_mod.RepeatPropSecondMod,
        dec_mod.GraphCtorDecodeMod,
        dec_mod.GraphCtorSettingMod,
        dec_mod.TableCtorDecodeMod,
        dec_mod.TableCtorWithIsinstanceMod,
        dec_mod.GraphCtorSelfMutActiveMod,
        dec_mod.GraphCtorTernaryBypassMod,
        dec_mod.ExtShadowZerosMod,
        dec_mod.ClsShadowZerosMod,
        dec_mod.SizeHelperEscapeMod,
        dec_mod.SizeMethodEscapeMod,
        dec_mod.NativeGlobalAliasMod,
        dec_mod.NativeExtAliasMod,
        dec_mod.NativeClsAliasMod,
        dec_mod.NativePartialAliasMod,
        dec_mod.NativeDefaultArgMod,
        dec_mod.NativeHigherOrderMod,
        dec_mod.NativeLocalAliasMod,
        dec_mod.NativeChainedLocalAliasMod,
        dec_mod.ShiftLoopMod,
        dec_mod.RopeAliasFirstMod,
        dec_mod.RopeAliasSecondMod,
        dec_mod.RopeAliasKwMod,
        dec_mod.RopeClsAliasMod,
        dec_mod.RopePartialAliasMod,
        dec_mod.RopeTableAliasMod,
        dec_mod.RopeHigherOrderMod,
        dec_mod.RopeTernaryTableMod,
        dec_mod.RopeReassignLocalMod,
        dec_mod.RopeRelayReassignMod,
        dec_mod.RopeParamReassignMod,
        dec_mod.RopeDualUseRelayMod,
    ):
        with pytest.raises(NoCensus):
            vae_decode_census.census(dec_mod._Wrap(bad_cls()))
    assert enum_ext.SIDE_EFFECTS == []

    # 8. Synthetic Python 3.13 CALL_KW coverage ([callable, NULL, args..., kwnames] layout).
    fake_313_code = SimpleNamespace(co_consts=(None, 1, ("out",), ("dst",)))
    ops_out_313 = [
        SimpleNamespace(opname="LOAD_GLOBAL", opcode=0, arg=0, argval="add", offset=0),
        SimpleNamespace(opname="PUSH_NULL", opcode=0, arg=None, argval=None, offset=2),
        SimpleNamespace(opname="LOAD_CONST", opcode=0, arg=1, argval=1, offset=4),
        SimpleNamespace(opname="LOAD_FAST", opcode=0, arg=0, argval="self", offset=6),
        SimpleNamespace(opname="LOAD_ATTR", opcode=0, arg=0, argval="counter", offset=8),
        SimpleNamespace(opname="LOAD_CONST", opcode=0, arg=2, argval=("out",), offset=10),
        SimpleNamespace(opname="CALL_KW", opcode=0, arg=2, argval=2, offset=12),
        SimpleNamespace(opname="RETURN_VALUE", opcode=0, arg=None, argval=None, offset=14),
    ]
    mut_313, _, _, _, _ = vae_decode_buffers._trace_taint(fake_313_code, ops_out_313, frozenset({"counter"}))
    assert mut_313 is True

    ops_dst_313 = [
        SimpleNamespace(opname="LOAD_GLOBAL", opcode=0, arg=0, argval="_kw_bump", offset=0),
        SimpleNamespace(opname="PUSH_NULL", opcode=0, arg=None, argval=None, offset=2),
        SimpleNamespace(opname="LOAD_CONST", opcode=0, arg=1, argval=1, offset=4),
        SimpleNamespace(opname="LOAD_FAST", opcode=0, arg=0, argval="self", offset=6),
        SimpleNamespace(opname="LOAD_ATTR", opcode=0, arg=0, argval="counter", offset=8),
        SimpleNamespace(opname="LOAD_CONST", opcode=0, arg=3, argval=("dst",), offset=10),
        SimpleNamespace(opname="CALL_KW", opcode=0, arg=2, argval=2, offset=12),
        SimpleNamespace(opname="RETURN_VALUE", opcode=0, arg=None, argval=None, offset=14),
    ]
    _, passed_313, _, _, _ = vae_decode_buffers._trace_taint(fake_313_code, ops_dst_313, frozenset({"counter"}))
    assert ("_kw_bump", "dst") in passed_313
    assert ("._kw_bump", "dst") not in passed_313

    # Also test Python 3.13 LOAD_GLOBAL (arg & 1) pushing [callable, NULL] directly.
    monkeypatch.setattr(vae_decode_buffers.sys, "version_info", (3, 13, 0, "final", 0))
    ops_out_313_lg = [
        SimpleNamespace(opname="LOAD_GLOBAL", opcode=0, arg=1, argval="add", offset=0),
        SimpleNamespace(opname="LOAD_CONST", opcode=0, arg=1, argval=1, offset=2),
        SimpleNamespace(opname="LOAD_FAST", opcode=0, arg=0, argval="self", offset=4),
        SimpleNamespace(opname="LOAD_ATTR", opcode=0, arg=0, argval="counter", offset=6),
        SimpleNamespace(opname="LOAD_CONST", opcode=0, arg=2, argval=("out",), offset=8),
        SimpleNamespace(opname="CALL_KW", opcode=0, arg=2, argval=2, offset=10),
        SimpleNamespace(opname="RETURN_VALUE", opcode=0, arg=None, argval=None, offset=12),
    ]
    mut_313_lg, _, _, _, _ = vae_decode_buffers._trace_taint(fake_313_code, ops_out_313_lg, frozenset({"counter"}))
    assert mut_313_lg is True

    ops_dst_313_lg = [
        SimpleNamespace(opname="LOAD_GLOBAL", opcode=0, arg=1, argval="_kw_bump", offset=0),
        SimpleNamespace(opname="LOAD_CONST", opcode=0, arg=1, argval=1, offset=2),
        SimpleNamespace(opname="LOAD_FAST", opcode=0, arg=0, argval="self", offset=4),
        SimpleNamespace(opname="LOAD_ATTR", opcode=0, arg=0, argval="counter", offset=6),
        SimpleNamespace(opname="LOAD_CONST", opcode=0, arg=3, argval=("dst",), offset=8),
        SimpleNamespace(opname="CALL_KW", opcode=0, arg=2, argval=2, offset=10),
        SimpleNamespace(opname="RETURN_VALUE", opcode=0, arg=None, argval=None, offset=12),
    ]
    _, passed_313_lg, _, _, _ = vae_decode_buffers._trace_taint(fake_313_code, ops_dst_313_lg, frozenset({"counter"}))
    assert ("_kw_bump", "dst") in passed_313_lg
    assert ("._kw_bump", "dst") not in passed_313_lg
