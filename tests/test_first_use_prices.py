"""Synthetic BF16 pricing at the p-h3-image shortfall in docs/VALIDATION.md.

Each control stops at a decision. No tensors are loaded and no request is
dispatched. The agreement uses two synthetic replies, not a proof render.
"""
from __future__ import annotations

import json
import struct
import sys
from functools import partial
from types import SimpleNamespace

import pytest

import test_cast_load_price as casts
import test_driver_unload as rig
import test_pending_load_relief as relief
from dgx_monarch import capacity_agreement, capacity_fit, driver_footprint, mesh_safety
from dgx_monarch.actor import capacity_quote, store_residency
from dgx_monarch.adapters import detect
from dgx_monarch.consent_descriptor import SlabResidencyRescueOffer
from dgx_monarch.nodes import pending_load_relief, render_preflight

_isolated, _rig = rig._isolated, relief._rig
GIB = 2 ** 30
FILE = 40_468_411_160
STOCK = 90_352_372_556  # file plus 1.1 times its size during placement plus 5 GiB


@pytest.fixture
def bf16(monkeypatch, tmp_path):
    """A sparse, header-only stand-in of the right size for the stock probe."""
    path = tmp_path / relief.UNET
    end = FILE - 8 - 256
    header = {
        "video_patch_proj.weight": {"dtype": "BF16", "shape": [(end - 2) // 2], "data_offsets": [0, end - 2]},
        "audio_patch_proj.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [end - 2, end]},
    }
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", 256) + json.dumps(header).encode().ljust(256, b" "))
        handle.truncate(FILE)
    assert detect.sniff_checkpoint(str(path)) == ("minimax_h3", "bf16")
    monkeypatch.setattr(capacity_quote.slab_posture, "gpu_is_discrete", lambda: False)
    monkeypatch.setattr(capacity_quote, "build_descriptor", partial(
        capacity_quote.build_descriptor, host=lambda: "box0", context=lambda *_args: {}))
    return str(path)


@pytest.mark.parametrize("slab", ["auto", False])
@pytest.mark.parametrize("available", [74 * GIB, STOCK - 1, STOCK])
def test_bf16_stock_price_and_two_rank_decision(monkeypatch, bf16, slab, available):
    """A cold, unconsented rescue offer still stops the load. Stock alone refuses."""
    kwargs = casts._ladder(bf16, {}, slab_weights=slab, world=2)
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: 100 * GIB)
    roomy = capacity_quote.price(**kwargs)
    assert roomy.verdict == capacity_quote.VERDICT_FITS and not roomy.use_slab

    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: available)
    fit = capacity_fit.stock_load_fit(bf16, {})
    assert fit.applies and fit.required_bytes == STOCK and fit.fits == (available >= STOCK)
    assert fit.required_gib == 84.1
    here = capacity_quote.price(**kwargs)
    assert here.priced and not here.use_slab
    answers = [casts._answer(0, here), casts._answer(1, roomy)]
    if available == STOCK:
        assert here.verdict == capacity_quote.VERDICT_FITS
        assert not store_residency.resolve(**kwargs).use_slab
        capacity_agreement.decide(answers, 2, unet_name=relief.UNET)
    elif slab == "auto":
        assert here.verdict == capacity_quote.VERDICT_RESCUE and here.descriptor is not None
        assert capacity_fit.slab_load_fit(bf16, {}).fits
        with pytest.raises(SlabResidencyRescueOffer):
            store_residency.resolve(**kwargs)
        with pytest.raises(SlabResidencyRescueOffer):
            capacity_agreement.decide(answers, 2, unet_name=relief.UNET)
    else:
        assert here.verdict == capacity_quote.VERDICT_REFUSE and here.descriptor is None
        with pytest.raises(mesh_safety.StockLoadCapacityError):
            store_residency.resolve(**kwargs)
        with pytest.raises(capacity_agreement.FleetCapacityError):
            capacity_agreement.decide(answers, 2, unet_name=relief.UNET)


@pytest.mark.parametrize("freed_gib", [1, 25])
def test_bf16_driver_checks_precede_pending_relief(monkeypatch, bf16, freed_gib):
    """The Worker stop and freed bytes are simulated. Relief never places the model."""
    driver = relief.Driver(monkeypatch, reading_gib=74, freed_gib=freed_gib, trimmable=False)
    model = relief._model(relief.Handle(driver), preset="uly2", worker_args={"slab_weights": "auto"})
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_full_path=lambda *_: bf16))
    latent = {"samples": rig._Nested((1, 24, 1, 182, 182), (1, 32, 2, 2))}
    footprints = []
    estimate = driver_footprint.estimate_driver_footprint

    def capture(**kwargs):
        footprints.append(estimate(**kwargs))
        return footprints[-1]

    monkeypatch.setattr(driver_footprint, "estimate_driver_footprint", capture)
    activations = rig._estimates(monkeypatch)
    assert not capacity_fit.stock_load_fit(bf16, {}).fits
    render_preflight.activation_footprint_preflight_for_request(model, {}, latent)

    footprint, = footprints
    assert footprint.fits and footprint.usable == 69 * GIB
    assert footprint.weight_bytes == footprint.projected == FILE
    activation, = activations
    assert activation.fits and activation.usable == 69 * GIB
    assert (activation.rows.video, activation.rows.audio, activation.sp_degree) == (8281, 4, 2)
    assert activation.weight_bytes == FILE
    assert activation.projected == FILE + 11 * GIB + 4143 * 12 * 5376 * 2 + 8285 * 73_728
    assert driver.steps == ["quote", "comfy-unload"] + (["quote"] if freed_gib == 1 else [])
    assert capacity_fit.stock_load_fit(bf16, {}).fits == (freed_gib == 25)
    assert pending_load_relief.load_pending(model, None)
