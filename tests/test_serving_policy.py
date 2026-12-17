"""Memory checks after a cached mesh has been replaced."""
import pytest

import test_local_worker_demand as local
from dgx_monarch import capacity_fit, driver_footprint, driver_unload, mesh_safety
from dgx_monarch.nodes import (
    consent_rescue,
    gate_capacity_stop,
    loader_preflight,
    recycle_drain,
    render_preflight,
    residency_record,
)
from test_driver_unload import DIT_BYTES, UNET, _h3_latent, _h3_need, _h3_request
from test_residency_status import _question

_isolated, box, _fresh, h3 = local._isolated, local.box, local._fresh, local.h3
_isolated_status = local._isolated_status
_GIB = 2**30


@pytest.fixture(params=[("a", "b"), ("b", "a")])
def healed(monkeypatch, h3, request):
    old = h3.mesh.handle
    old.defunct = True
    live = _question(request.param)[0].mesh.handle
    monkeypatch.setattr(recycle_drain, "attached_fleet", lambda _: live)
    monkeypatch.setenv(driver_unload.DRIVER_UNLOAD_DISABLE_ENV, "1")
    monkeypatch.setattr("dgx_monarch.adapters.detect.sniff_checkpoint", render_preflight.sniff_checkpoint)
    residency_record.note_unloaded()
    loader_preflight.reset_memos()
    yield h3, old, live
    loader_preflight.reset_memos()


@pytest.mark.parametrize("before,after", [(5, 8), (8, 5)])
@pytest.mark.parametrize("site", ["loader", "render", "ceremony", "explicit_stock"])
def test_the_serving_reserve_sets_the_refusal_boundary(healed, box, before, after, site):
    model, retired, live = healed
    if site in ("loader", "explicit_stock"):
        model.mesh.worker_args["slab_weights"] = False
    retired.effective_worker_args = lambda args: dict(args, uma_reserve_gb=before)
    live.effective_worker_args = lambda args: dict(args, uma_reserve_gb=after)
    required = (capacity_fit.stock_required_bytes(DIT_BYTES) if site in ("loader", "explicit_stock")
                else _h3_need(weights=DIT_BYTES))
    box.mem = required + (after - 5) * _GIB

    def check():
        if site == "loader":
            loader_preflight.reset_memos()
            loader_preflight.preflight_loader_footprint(model.mesh, UNET, {})
        elif site == "ceremony":
            gate_capacity_stop.ceremony_activation_preflight(model, _h3_request(), _h3_latent())
        else:
            render_preflight.activation_footprint_preflight_for_request(
                model, _h3_request(), _h3_latent())

    check()
    box.mem -= 1
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        check()


@pytest.mark.parametrize("policy", ["configured", "missing", "unavailable", "detached", "policy_only"])
def test_advisory_merge_cannot_import_retired_settings(monkeypatch, healed, policy):
    model, retired, live = healed
    model.mesh.worker_args.update(uma_reserve_gb=6, slab_weights=True)
    retired.effective_worker_args = lambda args: dict(args, uma_reserve_gb=8, slab_weights=False)
    expected = dict(model.mesh.worker_args)
    if policy == "configured":
        live.effective_worker_args = lambda args: dict(args, compile_dit=True)
        expected["compile_dit"] = True
    elif policy == "policy_only":
        live.config.worker_args = {"compile_dit": True, "uma_reserve_gb": 9}
        expected["compile_dit"] = True
    elif policy == "detached":
        monkeypatch.setattr(recycle_drain, "attached_fleet", lambda _: None)
    elif policy == "unavailable":
        def unavailable(*args):
            raise RuntimeError("policy unavailable")

        live.effective_worker_args = unavailable
    assert consent_rescue.mesh_worker_args(model.mesh) == expected
    assert loader_preflight.effective_worker_args(model.mesh) == expected
    slab = loader_preflight._effective_slab(expected, "minimax_h3", cast=True)
    assert slab is (policy not in ("configured", "policy_only"))
    assert driver_footprint.reserve_bytes(expected) == 6 * _GIB
