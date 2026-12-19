"""A load with lora_low_rss off is priced as the stock load the Worker makes.

The Worker turns slab off wherever lora_low_rss is off
(``actor/comfy_bridge._uma_memory_defaults``): baked LoRA mode keeps comfy's
whole original-weight backup, which slab would pin on the GPU. The driver's
prices must read the same rule, or they charge the cheaper slab load for a
load the Worker makes stock.
"""

from __future__ import annotations

import itertools

import pytest

from dgx_monarch import residency_mode
from dgx_monarch.actor import comfy_bridge
from dgx_monarch.nodes import loader_preflight, pending_load_relief
from test_loader_site_preflight import (  # noqa: F401  (the autouse rig)
    _GIB,
    DIT_FL2VA_BF16,
    FL2VA_BF16,
    _graph,
    _Mesh,
    _refuse,
    _rig,
)

_LOW_RSS = ("absent", True, False)
_SLAB = ("absent", True, False, "auto")


def _args(low_rss: object, slab: object) -> dict:
    args: dict = {}
    if low_rss != "absent":
        args["lora_low_rss"] = low_rss
    if slab != "absent":
        args["slab_weights"] = slab
    return args


@pytest.mark.parametrize(("low_rss", "slab"), list(itertools.product(_LOW_RSS, _SLAB)))
def test_the_driver_reads_the_workers_slab_rule(low_rss, slab):
    """For every spelling, the driver's slab answer is off exactly where the
    Worker turns slab off, and otherwise the value the Worker keeps."""
    args = _args(low_rss, slab)
    worker = comfy_bridge._uma_memory_defaults(dict(args), integrated=True)["slab_weights"]
    assert residency_mode.slab_request(args, "auto") == worker
    # The footprint estimators read an unset slab_weights as None, which they
    # treat as auto; an explicit value, or slab turned off, comes through.
    stated = "slab_weights" in args or worker is False
    assert residency_mode.pricing_value(args) == (worker if stated else None)
    if worker is False:
        assert loader_preflight._effective_slab(args, "krea2") is False
        assert pending_load_relief.no_quote_floor(args, "krea2") == pending_load_relief.FLOOR_STOCK


def test_a_load_with_lora_low_rss_off_is_charged_the_stock_host_copy():
    """Slab asked for, lora_low_rss off: the Worker loads stock, so the loader
    charges the stock host copy it pays, not the slab load it never makes."""
    from dgx_monarch import capacity_fit

    message = _refuse(_Mesh(worker_args={"slab_weights": True, "lora_low_rss": False}),
                      FL2VA_BF16, prompt=_graph(dit=FL2VA_BF16, refs="keyframes"))
    arena_gib = round(capacity_fit.STOCK_PLACEMENT_RATIO * DIT_FL2VA_BF16 / _GIB, 1)
    assert f"stock host copy {arena_gib} GiB" in message


@pytest.mark.parametrize(("worker_args", "stock"), [
    ({"slab_weights": True, "lora_low_rss": False}, True),
    ({"slab_weights": True}, False),
])
def test_a_lora_stack_is_priced_by_one_slab_rule_at_the_loader_and_the_render_site(
        monkeypatch, worker_args, stock):
    """A graph with a LoRA on the model, slab asked for. With lora_low_rss off
    the Worker bakes with comfy's weight backup and loads stock, so the loader
    node's load window and the render site's check must both price a stock
    load; with it on, both price the slab load that was asked for."""
    from types import SimpleNamespace

    from dgx_monarch import driver_footprint, mesh_safety
    from dgx_monarch.nodes import render_preflight, residency_record
    from test_driver_unload import _h3_latent, _h3_request

    asked: list = []
    estimate = driver_footprint.estimate_driver_footprint
    monkeypatch.setattr(driver_footprint, "estimate_driver_footprint",
                        lambda **kw: asked.append(kw["slab_weights"]) or estimate(**kw))
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: 2 ** 50)
    monkeypatch.setattr(render_preflight, "sniff_checkpoint", lambda _path: ("minimax_h3", "bf16"))
    mesh = _Mesh(worker_args=worker_args)
    graph = _graph(dit=FL2VA_BF16, refs="keyframes")
    graph["90"] = {"class_type": "DGXMonarchLoraLoader", "inputs": {
        "model": ["2", 0], "lora_name": "style.safetensors", "strength_model": 1.0}}
    loader_preflight.preflight_loader_footprint(mesh, FL2VA_BF16, {}, graph)
    loader, asked[:] = list(asked), []
    residency_record.reset()
    model = SimpleNamespace(unet_name=FL2VA_BF16, mesh=mesh, options={},
                            loras=({"name": "style.safetensors", "strength": 1.0},))
    render_preflight.activation_footprint_preflight_for_request(model, _h3_request(), _h3_latent())
    want = False if stock else True
    assert loader[0] is want, loader      # the load window; the settled window is always slab
    assert asked == [want]
