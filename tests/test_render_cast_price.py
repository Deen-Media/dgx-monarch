"""Compare stock placement and the later sample with one synthetic mixed-width file."""
from dataclasses import replace
from pathlib import Path

import pytest

import test_cast_load_price as casts
import test_residency_rule as rule
from dgx_monarch import capacity_fit, driver_footprint, mesh_safety, swap_credit
from dgx_monarch.actor import store_detect, store_residency
from dgx_monarch.nodes import (
    gate_capacity_stop,
    graph_load_price,
    loader_preflight,
    render_preflight,
    residency_record,
)
from test_driver_unload import UNET, _Fake, _h3_latent, _h3_need, _h3_request

_isolated, box, _fresh, h3 = rule._isolated, rule.box, rule._fresh, rule.h3
_NARROW = "fp8_e4m3fn"
_WIDE = "bf16"
# 81,920 castable elements, three F32 values and four integer bytes.
_COPY = {_NARROW: 81_936, _WIDE: 163_856}


@pytest.fixture
def stock(h3, tmp_path, monkeypatch):
    file = tmp_path / UNET
    casts._write(file, {
        "first.weight": ("F8_E4M3", [65_536]),
        "second.weight": ("F16", [16_384]),
        "norm.weight": ("F32", [3]),
        "indices": ("I8", [4]),
    })
    monkeypatch.setattr(driver_footprint, "file_size_bytes", lambda p: Path(p).stat().st_size)
    h3.mesh.worker_args["slab_weights"] = False
    return h3, file


def _as(model, dtype):
    return replace(model, options={"weight_dtype": dtype} if dtype else {})


def _sample(model):
    return render_preflight.activation_footprint_preflight_for_request(
        model, _h3_request(), _h3_latent())


@pytest.mark.parametrize("dtype", [_NARROW, _WIDE])
def test_the_load_fits_and_the_settled_copy_beside_the_rows_does_not(stock, box, dtype):
    base, file = stock
    model = _as(base, dtype)
    path = str(file)
    copy = _COPY[dtype]
    size = file.stat().st_size
    assert _COPY[_NARROW] < size < _COPY[_WIDE]
    assert graph_load_price.cast_copy_bytes(path, model.options, mesh=model.mesh, slab=False) == copy
    box.mem = _h3_need(weights=copy) - 1
    floor = driver_footprint.reserve_bytes(None)
    shape = loader_preflight._Shape(
        profile=driver_footprint.DRIVER_STACK_FAMILIES["minimax_h3"],
        mem_available=box.mem, weight_bytes=size, weights_resident=False, co_resident=True,
        floor_reserve=floor, stack_bytes=_h3_need(weights=0) - floor, cast_bytes=copy)
    load, sample = loader_preflight._windows(shape, slab=False)
    fit = capacity_fit.stock_load_fit(path, store_detect._to_comfy_model_options(model.options))
    assert fit.applies and fit.required_bytes == load.projected + load.reserve <= box.mem
    assert load.arena_bytes == int(capacity_fit.STOCK_PLACEMENT_RATIO * size)
    assert sample.weight_bytes == copy and sample.arena_bytes == 0
    assert sample.shortfall == 1 and _h3_need(weights=0) <= box.mem
    box.mem += 1
    assert _sample(model) is None
    box.mem -= 1
    with pytest.raises(mesh_safety.StockLoadCapacityError, match="activation preflight"):
        _sample(model)


@pytest.mark.parametrize("before,after", [
    (None, _WIDE), (_WIDE, _NARROW), (_NARROW, _WIDE), (_NARROW, None),
])
def test_the_gate_prices_the_requested_copy_after_an_option_change(stock, box, before, after):
    base, file = stock
    residency_record.placed({"cond": _as(base, before)})
    model = _as(base, after)
    box.mem = _h3_need(weights=_COPY[after] if after else file.stat().st_size) - 1
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        gate_capacity_stop.ceremony_activation_preflight(model, _h3_request(), _h3_latent())
    box.mem += 1
    gate_capacity_stop.ceremony_activation_preflight(model, _h3_request(), _h3_latent())


@pytest.mark.parametrize("dtype", [_NARROW, _WIDE])
def test_matching_cast_is_credited_until_setup_drops_it(stock, box, dtype):
    base, _ = stock
    model = _as(base, dtype)
    residency_record.placed({"cond": model})
    box.mem = _h3_need(weights=0)
    with swap_credit.applying(swap_credit.SwapCredit(bytes=_COPY[dtype])) as credit:
        drops = _sample(model)
        assert drops is not None and not credit.used
    with residency_record.credited_at(drops):
        residency_record.note_unloaded()
        with pytest.raises(mesh_safety.StockLoadCapacityError):
            render_preflight.price_again_after_drop(model, _h3_request(), _h3_latent())


@pytest.mark.parametrize("family", ["wan_scail", "wan_animate2"])
@pytest.mark.parametrize("dtype", [_NARROW, _WIDE])
def test_ref_pose_uses_its_own_activation_budget_with_the_same_copy(
        stock, box, monkeypatch, family, dtype):
    base, file = stock
    model = _as(base, dtype)
    monkeypatch.setattr(render_preflight, "sniff_checkpoint", lambda _: (family, "fp8"))
    latent = {"samples": _Fake((1, 16, 24, 128, 128))}
    # The ref/pose check uses 8 bf16 buffers and no driver reserve.
    rows = 24 * 64 * 64
    box.mem = rows * 5120 * 2 * 8 + _COPY[dtype]
    assert capacity_fit.stock_required_bytes(file.stat().st_size, _COPY[dtype]) < box.mem
    check = render_preflight.activation_footprint_preflight_for_request
    assert check(model, {}, latent) is None
    box.mem -= 1
    with pytest.raises(mesh_safety.StockLoadCapacityError, match="activation footprint"):
        check(model, {}, latent)


@pytest.mark.parametrize("policy", [{"slab_weights": True}, {"comfy_managed": True}])
def test_unpriced_cast_preserves_the_activation_check(stock, box, policy):
    base, file = stock
    base.mesh.worker_args.update(policy)
    model = _as(base, _WIDE)
    slab = loader_preflight._effective_slab(base.mesh.worker_args, "minimax_h3")
    assert graph_load_price.cast_copy_bytes(str(file), model.options, mesh=model.mesh, slab=slab) is None
    box.mem = _h3_need(weights=0)
    assert _sample(model) is None
    box.mem -= 1
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        _sample(model)


@pytest.mark.parametrize("dtype", [_NARROW, _WIDE, "fp8_e5m2"])
def test_driver_placement_keeps_host_staging_at_the_original_width(stock, box, monkeypatch, dtype):
    base, file = stock
    model = _as(base, dtype)
    copy = _COPY[_NARROW] if dtype == "fp8_e5m2" else _COPY[dtype]
    box.mem = capacity_fit.stock_required_bytes(file.stat().st_size, copy)
    inputs = casts._ladder(str(file), store_detect._to_comfy_model_options(model.options), slab_weights=False)
    assert store_residency.resolve(**inputs).fit.required_bytes == box.mem
    monkeypatch.setattr(render_preflight, "sniff_checkpoint", lambda _: ("ltx", "fp8"))
    _sample(model)
    box.mem -= 1
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        store_residency.resolve(**inputs)
    with pytest.raises(driver_footprint.DriverFootprintCapacityError) as refusal:
        _sample(model)
    assert "more free memory" in str(refusal.value)
    assert "DiT artifact of" not in str(refusal.value)


def test_a_declared_shard_build_never_claims_the_stock_cast_price(stock, box):
    base, file = stock
    base.mesh.topology_preset = "uly2+fsdp"
    model = _as(base, _WIDE)
    assert graph_load_price.cast_copy_bytes(str(file), model.options, mesh=model.mesh, slab=False) is None
    box.mem = _h3_need(weights=0)
    assert _sample(model) is None
    box.mem -= 1
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        _sample(model)
