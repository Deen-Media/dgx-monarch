"""One reading says whether a Worker takes slab: the identity check and the prices ask it.

A load with lora_low_rss off is priced as the stock load the Worker makes.

The Worker turns slab off wherever lora_low_rss is off
(``actor/comfy_bridge._uma_memory_defaults``): baked LoRA mode keeps comfy's
whole original-weight backup, which slab would pin on the GPU. The driver's
prices must read the same rule, or they charge the cheaper slab load for a
load the Worker makes stock.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_fit, residency_mode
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


# Policies under which a Worker never takes slab for a vouched family.
_NO_SLAB = {
    "lora_low_rss off": {"lora_low_rss": False},
    "lora_low_rss off, slab asked for": {"lora_low_rss": False, "slab_weights": True},
    "forced family": {"family_override": "krea2"},
    "forced family, auto": {"family_override": "krea2", "slab_weights": "auto"},
}


@pytest.mark.parametrize("args", _NO_SLAB.values(), ids=list(_NO_SLAB))
def test_the_slab_answer_is_the_one_the_workers_ladder_gives(args, tmp_path):
    """The Worker's own rules, run: its settings after ``_uma_memory_defaults`` and the
    ladder that prices the load of a file its memo knows as Krea 2."""
    from dgx_monarch.actor import capacity_quote

    path = tmp_path / "m.safetensors"
    path.write_bytes(b"x" * 64)
    forced = args.get("family_override")

    def price(settings):
        worker = comfy_bridge._uma_memory_defaults(dict(settings), integrated=True)
        return capacity_quote.price(
            path=str(path), unet_name="m.safetensors", model_options={},
            slab_weights=worker["slab_weights"], slab_capable_path=True,
            lora_low_rss=bool(worker["lora_low_rss"]), fsdp_launch=False, blocked_reason="",
            authoritative_slab_retry=False, memoized_family=lambda _path: "krea2",
            vouched_families=capacity_fit.SLAB_VOUCHED_FAMILIES,
            fit_probe=lambda *_a, **_k: capacity_fit.StockFit(True, True, 64, 2 ** 40),
            compile_dit=lambda: False, comfy_managed=lambda: False,
            family_override=settings.get("family_override"))

    assert price(args).use_slab is residency_mode.slab_expected(args, forced or "krea2") is False
    assert price({}).use_slab is residency_mode.slab_expected({}, "krea2") is True


@pytest.mark.parametrize("args", _NO_SLAB.values(), ids=list(_NO_SLAB))
def test_the_identity_check_waits_for_no_slab_the_worker_never_takes(args):
    """It unloaded, rendered a second proof and ended INCONCLUSIVE on every first queue."""
    from dgx_monarch.nodes import slab_proof

    handle = SimpleNamespace(world=2, setup_generation=4,
                             call_all=lambda *_a, **_k: pytest.fail("no slab retry"))
    rows = [{"rank": rank, "world": 2, "setup_generation": 4, "conclusive": True,
             "family": "krea2", "slab_active": False} for rank in range(2)]

    def establish(rows):
        return slab_proof.establish(
            SimpleNamespace(), {"unet_name": "m.safetensors", "loras": []}, {}, {}, {}, {}, 1.0, 2,
            handle, args, {"samples": None}, rows, lambda *_a, **_k: pytest.fail("no second proof"))

    proof = establish(rows)
    assert (proof.expected, proof.conclusive, proof.error) == (False, True, None)
    proof = establish([{**row, "slab_active": True} for row in rows])
    assert not proof.conclusive and "outside the configured family policy" in proof.error


@pytest.mark.parametrize("args", _NO_SLAB.values(), ids=list(_NO_SLAB))
def test_a_render_that_cannot_run_slab_asks_for_no_slab_proof(monkeypatch, args):
    """The first-use check, the authorization of the dispatch and the driver's reading agree."""
    from dgx_monarch import mesh_residency
    from dgx_monarch.nodes import auto_gate, gate_nothing_to_gate
    from dgx_monarch.nodes.common import MeshSpec, ModelSpec
    from dgx_monarch.topology import Topology

    handle = SimpleNamespace(world=1, config=SimpleNamespace(worker_args={}), defunct=False,
                             effective_worker_args=lambda requested: dict(requested))
    model = ModelSpec(
        mesh=MeshSpec(handle=handle, topology_preset="single", attention="TORCH_FLASH",
                      sync_ulysses=False, worker_args=dict(args), auto_gate="first_use"),
        unet_name="krea2.safetensors")
    monkeypatch.setattr("dgx_monarch.nodes.common.ensure_live", lambda handle: handle)
    monkeypatch.setattr(gate_nothing_to_gate, "_rescue_consent_live", lambda _model: False)
    assert auto_gate.auto_gate_context(model, "ksampler") is None
    assert not mesh_residency.fleet_policy_is_risky(model.request_dict(), args)
    # A LoRA baked without a backup is still something to prove, forced family or not.
    lora = {"unet_name": "krea2.safetensors", "loras": [{"name": "a", "strength": 1.0}]}
    assert mesh_residency.fleet_policy_is_risky(lora, args) is args.get("lora_low_rss", True)
    assert mesh_residency.fleet_policy_is_risky(model.request_dict(), {})
    if "family_override" in args:
        reason = gate_nothing_to_gate.nothing_to_gate(model, {}, args, Topology(world=1))
        assert "the forced family krea2 takes no slab residency" in reason
        assert loader_preflight._effective_slab(args, "krea2") is False
