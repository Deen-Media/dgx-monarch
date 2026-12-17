"""Compile can route an explicit slab request to the stock cast path."""
import json
import struct
import threading

import pytest

import test_cast_load_price as casts
import test_render_cast_price as rig
from dgx_monarch import capacity_fit, driver_footprint, family_select, mesh_safety
from dgx_monarch.actor import capacity_quote, store_detect, store_family, store_residency
from dgx_monarch.adapters import detect
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.nodes import (
    gate_capacity_stop,
    graph_load_price,
    loader_preflight,
    render_preflight,
    residency_record,
)
from test_driver_unload import _Fake, _h3_latent, _h3_need, _h3_request

_isolated, box, _fresh, h3, stock = rig._isolated, rig.box, rig._fresh, rig.h3, rig.stock
_KEYS = {
    "minimax_h3": ("video_patch_proj", "audio_patch_proj", "norm"),
    "wan_scail": ("patch_embedding_pose", "text_embedding", "norm"),
    "wan_animate2": ("patch_embedding", "text_embedding", "norm"),
    "ltx": ("adaln_single", "transformer_blocks", "patchify_proj"),
}


@pytest.fixture
def configure(stock, monkeypatch):
    base, file = stock
    loader_preflight.reset_memos()
    monkeypatch.setattr(render_preflight, "sniff_checkpoint", detect.sniff_checkpoint)

    def build(family, dtype, *, slab=True, compile_dit=True, forced=False, config=True):
        # Keep the mixed widths from the stock fixture, with the actual header
        # signatures and, where required, metadata for the override check.
        first, second, third = _KEYS[family]
        header = {
            first + ".weight": {"shape": [65536], "dtype": "F8_E4M3", "data_offsets": [0, 65536]},
            second + ".weight": {"shape": [16384], "dtype": "F16", "data_offsets": [65536, 98304]},
            third + ".weight": {"shape": [3], "dtype": "F32", "data_offsets": [98304, 98316]},
            "indices": {"shape": [4], "dtype": "I8", "data_offsets": [98316, 98320]},
        }
        if config and family in ("wan_animate2", "ltx"):
            kind = "animate2" if family == "wan_animate2" else "ltx"
            header["__metadata__"] = {"config": json.dumps({"transformer": {"model_type": kind}})}
        body = json.dumps(header).encode()
        with file.open("wb") as out:
            out.write(struct.pack("<Q", len(body)) + body)
            out.truncate(8 + len(body) + 98320)
        assert detect.sniff_checkpoint(file) == (family, "fp8")
        args = base.mesh.worker_args
        args.update(slab_weights=slab, compile_dit=compile_dit, lora_low_rss=True)
        if forced:
            args[family_select.WORKER_ARG_KEY] = family
        return rig._as(base, dtype), file

    yield build
    loader_preflight.reset_memos()


@pytest.mark.parametrize("dtype", [rig._WIDE, rig._NARROW])
@pytest.mark.parametrize("family,forced,compile_dit,slab", [
    ("minimax_h3", False, True, True),
    ("wan_scail", False, True, True),
    ("wan_animate2", False, True, True),
    ("ltx", True, True, True),
    ("ltx", True, False, True),
    ("ltx", False, True, True),
    ("ltx", False, True, False),
    ("minimax_h3", False, False, True),
    ("minimax_h3", False, False, False),
])
def test_only_predict_stock_when_both_memo_states_agree(
        configure, box, family, forced, compile_dit, slab, dtype):
    model, file = configure(family, dtype, slab=slab, compile_dit=compile_dit, forced=forced)
    path = str(file)
    options = store_detect._to_comfy_model_options(model.options)
    need = capacity_fit.stock_required_bytes(file.stat().st_size, rig._COPY[dtype])
    memo = file.with_suffix(".json")
    reads = []

    def lookup(name):
        result = store_family.memoized_family(
            name, identity=store_family.file_identity, memo_path=str(memo), lock=threading.RLock())
        reads.append(result)
        return result

    inputs = casts._ladder(
        path, options, family_override=family_select.override_for_model(model),
        compile_dit=lambda: compile_dit, memoized_family=lookup, slab_weights=slab)
    for warm in (False, True):
        if warm:
            memo.write_text(json.dumps({store_family.file_identity(path): family}))
        reads.clear()
        box.mem = need
        quote = capacity_quote.price(**inputs)
        assert reads == ([family if warm else None] if compile_dit and slab and not forced else [])
        if slab and (not compile_dit or (family == "ltx" and not forced and warm)):
            assert quote.verdict == capacity_quote.VERDICT_REFUSE
            with pytest.raises(mesh_safety.StockLoadCapacityError):
                store_residency.resolve(**inputs)
            continue
        assert quote.verdict == capacity_quote.VERDICT_FITS
        assert quote.measured["required_bytes"] == need
        decision = store_residency.resolve(**inputs)
        assert not decision.use_slab and decision.fit.required_bytes == need

        def check_load(decision=decision):
            store_residency.preload_capacity_check(
                decision, path, file.name, options, lora_low_rss=True,
                preflight=lambda *_: pytest.fail("unexpected fallback"))

        check_load()
        box.mem -= 1
        with pytest.raises(mesh_safety.StockLoadCapacityError):
            check_load()
        with pytest.raises(mesh_safety.StockLoadCapacityError):
            store_residency.resolve(**inputs)

    predicted = not slab or (compile_dit and (family != "ltx" or forced))
    price = rig._COPY[dtype] if predicted else None
    assert graph_load_price.render_cast_bytes(model, family, path) == price


@pytest.mark.parametrize("family", ["minimax_h3", "wan_scail", "wan_animate2", "ltx"])
@pytest.mark.parametrize("dtype", [rig._WIDE, rig._NARROW])
@pytest.mark.parametrize("check", [
    render_preflight.activation_footprint_preflight_for_request,
    gate_capacity_stop.ceremony_activation_preflight,
])
def test_pending_compile_cast_meets_the_sample_budget(configure, box, family, dtype, check):
    model, file = configure(family, dtype, forced=family == "ltx")
    copy = rig._COPY[dtype]
    request, latent = _h3_request(), _h3_latent()
    if family == "minimax_h3":
        box.mem = _h3_need(weights=copy)
    elif family == "ltx":
        box.mem = capacity_fit.stock_required_bytes(file.stat().st_size, copy)
    else:
        latent = {"samples": _Fake((1, 16, 24, 128, 128))}
        request = {"positive": [[_Fake((1, 20, 4096)), {
            "reference_latents": [_Fake((1, 16, 1, 4, 6))],
            "pose_video_latent": _Fake((1, 16, 2, 4, 6)),
        }]]}
        box.mem = (24 * 64 * 64 + 6 + 12) * 81920 + copy
    check(model, request, latent)
    box.mem -= 1
    with pytest.raises(mesh_safety.StockLoadCapacityError) as refused:
        check(model, request, latent)
    if family in ("minimax_h3", "ltx"):
        assert "less than 0.1 GiB more free memory" in str(refused.value)


@pytest.mark.parametrize("family", ["minimax_h3", "ltx"])
@pytest.mark.parametrize("dtype", [rig._WIDE, rig._NARROW])
def test_compiled_placement_also_pays_for_a_driver_model(configure, box, family, dtype):
    model, file = configure(family, dtype, forced=family == "ltx")
    # This fixture resolves both names to equally sized files.
    graph = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "other.safetensors"}},
        "2": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": file.name}},
        "3": {"class_type": "Sink", "inputs": {"a": ["1", 0], "b": ["2", 0]}},
    }
    size = file.stat().st_size
    box.mem = capacity_fit.stock_required_bytes(size, rig._COPY[dtype]) + size
    inputs = (model.mesh, file.name, model.options, graph)
    loader_preflight.preflight_loader_footprint(*inputs)
    loader_preflight.reset_memos()
    box.mem -= 1
    with pytest.raises(driver_footprint.DriverFootprintCapacityError) as refused:
        loader_preflight.preflight_loader_footprint(*inputs)
    assert "less than 0.1 GiB more free memory" in str(refused.value)
    assert "less than 0.1 GiB short" in str(refused.value)


def test_compilation_keeps_resident_credit_until_a_drop(configure, box):
    model, _ = configure("minimax_h3", rig._WIDE)
    residency_record.placed({"cond": model})
    box.mem = _h3_need(weights=0)
    assert rig._sample(model) is not None
    residency_record.note_unloaded()
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        rig._sample(model)


@pytest.mark.parametrize("managed", [False, True])
def test_compile_cannot_price_managed_or_declared_shard_placement(configure, box, managed):
    model, file = configure("minimax_h3", rig._WIDE)
    if managed:
        model.mesh.worker_args["comfy_managed"] = True
    else:
        model.mesh.topology_preset = "uly2+fsdp"
    assert graph_load_price.render_cast_bytes(model, "minimax_h3", str(file)) is None
    box.mem = _h3_need(weights=0)
    assert rig._sample(model) is None
    box.mem -= 1
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        rig._sample(model)


def test_compile_cannot_waive_a_missing_override_config(configure, box):
    model, file = configure("ltx", rig._WIDE, forced=True, config=False)
    with pytest.raises(UnsupportedModelError, match="config"):
        loader_preflight.preflight_loader_footprint(model.mesh, file.name, model.options)
    with pytest.raises(UnsupportedModelError, match="config"):
        rig._sample(model)
