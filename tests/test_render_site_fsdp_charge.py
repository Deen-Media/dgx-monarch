"""Under a `*+fsdp` preset the render-site checks charge what the loader charges.

Where the loader's own rule proves a shard build on this host
(``loader_preflight.fsdp_shard_world``), each rank builds one shard of the
file, and the loader prices that shard. The render site charged the whole file
for the same load, so a render the loader admitted could be refused one node
later. Both render-site checks (the driver footprint and MiniMax H3) now call
that one rule; where it proves no shard build, both sites charge the whole file.

CPU only, on the loader-site rig (``test_loader_site_preflight``): tiny files
with pretend sizes, an H3 header sniff and a box with room for everything, so
only the charge is read.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from dgx_monarch import driver_footprint, h3_activation, mesh_safety, topology
from dgx_monarch.nodes import loader_preflight, render_preflight, residency_record
from test_driver_unload import _h3_latent, _h3_request
from test_loader_site_preflight import DIT_REF2VA_BF16, REF2VA_BF16, _Mesh, _rig  # noqa: F401

FSDP_PRESETS = sorted(name for name, spec in topology.PRESETS.items() if spec.get("fsdp"))
SHARD = driver_footprint.fsdp_shard_build_bytes(DIT_REF2VA_BF16, 2)


def _charges(monkeypatch, quant: str) -> list:
    """Every weight term either site estimates, in order."""
    seen: list = []
    footprint, h3 = driver_footprint.estimate_driver_footprint, h3_activation.estimate_h3_activation
    monkeypatch.setattr(driver_footprint, "estimate_driver_footprint",
                        lambda **kw: seen.append(("footprint", footprint(**kw))) or seen[-1][1])
    monkeypatch.setattr(h3_activation, "estimate_h3_activation",
                        lambda **kw: seen.append(("h3", h3(**kw))) or seen[-1][1])
    from dgx_monarch.adapters import detect

    monkeypatch.setattr(detect, "sniff_checkpoint", lambda _path: ("minimax_h3", quant))
    monkeypatch.setattr(render_preflight, "sniff_checkpoint", lambda _path: ("minimax_h3", quant))
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: 2 ** 50)
    return seen


def _loader_then_render(mesh, seen: list) -> tuple[set, list]:
    loader_preflight.preflight_loader_footprint(mesh, REF2VA_BF16, {}, None)
    loader = {estimate.weight_bytes for _site, estimate in seen}
    seen.clear()
    residency_record.reset()   # the first use: nothing has loaded yet
    render_preflight.activation_footprint_preflight_for_request(
        SimpleNamespace(unet_name=REF2VA_BF16, mesh=mesh, options={}), _h3_request(), _h3_latent())
    return loader, [(site, estimate.weight_bytes) for site, estimate in seen]


@pytest.mark.parametrize("preset", FSDP_PRESETS)
def test_the_render_site_charges_the_loaders_shard_for_each_fsdp_preset(monkeypatch, preset):
    seen = _charges(monkeypatch, "bf16")
    loader, render = _loader_then_render(_Mesh(topology_preset=preset), seen)
    assert loader == {SHARD}
    assert render == [("footprint", SHARD), ("h3", SHARD)]


@pytest.mark.parametrize(("preset", "quant", "world", "per_host"), [
    pytest.param("uly2+fsdp", "int8", 2, 1, id="a quantized file takes the direct wrap"),
    pytest.param("uly2+fsdp", "bf16", 1, 1, id="world one shards nothing"),
    pytest.param("uly2+fsdp", "bf16", 2, 2, id="this host holds both shards"),
    pytest.param("uly2", "bf16", 2, 1, id="no fsdp declared"),
])
def test_where_the_rule_proves_no_shard_build_both_sites_charge_the_file(
        monkeypatch, preset, quant, world, per_host):
    seen = _charges(monkeypatch, quant)
    mesh = _Mesh(topology_preset=preset, world=world, gpus_per_host=per_host)
    loader, render = _loader_then_render(mesh, seen)
    assert loader == {DIT_REF2VA_BF16}
    assert render == [("footprint", DIT_REF2VA_BF16), ("h3", DIT_REF2VA_BF16)]


@pytest.mark.parametrize("world", [3, 4])
def test_a_world_past_two_is_charged_the_pairs_shard_at_both_sites(monkeypatch, world):
    """No leg has measured a world past 2. The share one rank holds is held at
    the pair's half there (``driver_footprint.fsdp_shard_fraction``), so a
    larger world, or a stale handle's, never charges less than the pair costs,
    and both sites still read one figure."""
    seen = _charges(monkeypatch, "bf16")
    loader, render = _loader_then_render(_Mesh(topology_preset="uly2+fsdp", world=world), seen)
    assert driver_footprint.fsdp_shard_build_bytes(DIT_REF2VA_BF16, world) == SHARD
    assert loader == {SHARD}
    assert render == [("footprint", SHARD), ("h3", SHARD)]


@pytest.mark.parametrize(("world", "held"), [(3, "0.33"), (4, "0.25")])
def test_the_note_past_two_states_the_shard_and_the_larger_charge(monkeypatch, world, held):
    """A rank holds 1/world of the file. Charging it the pair's half is this
    price's own caution, so the note gives both shares and the reason."""
    seen = _charges(monkeypatch, "bf16")
    _loader_then_render(_Mesh(topology_preset="uly2+fsdp", world=world), seen)
    notes = {site: getattr(estimate, "weights_note", "") or estimate.notes["weights"]
             for site, estimate in seen}
    assert f"it holds {held} of the 61.7 GiB file at world {world}" in notes["footprint"]
    assert "charged at 1.05x a pair's 0.50 of it (no larger world has been measured)" in notes["footprint"]
    assert f"at world {world}" in notes["h3"] and "one rank's shard" not in notes["h3"]


@pytest.mark.parametrize(("preset", "charge"), [("uly2+fsdp", SHARD), ("uly2", DIT_REF2VA_BF16)])
def test_a_lora_stack_moves_the_dit_charge_at_neither_site(monkeypatch, preset, charge):
    """A LoRA stack on the model, in the graph the loader reads and on the spec
    the render dispatches, leaves the DiT's charge where it was at both sites:
    the shard under FSDP, where the sharded bake reads pristine weights from
    the file and keeps no backup (``adapters/fsdp.validate_fsdp_launch_loras``),
    and the file without. Neither site prices the stack's own bytes here, and
    no leg has read a sharded load's peak with a LoRA on it."""
    seen = _charges(monkeypatch, "bf16")
    mesh = _Mesh(topology_preset=preset)
    graph = {
        "2": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": REF2VA_BF16}},
        "3": {"class_type": "DGXMonarchLoraLoader",
              "inputs": {"model": ["2", 0], "lora_name": "style.safetensors",
                         "strength_model": 1.0}},
        "9": {"class_type": "DGXMonarchKSampler", "inputs": {"model": ["3", 0]}},
    }
    loader_preflight.preflight_loader_footprint(mesh, REF2VA_BF16, {}, graph)
    assert {estimate.weight_bytes for _site, estimate in seen} == {charge}
    seen.clear()
    residency_record.reset()
    stacked = SimpleNamespace(unet_name=REF2VA_BF16, mesh=mesh, options={},
                              loras=({"name": "style.safetensors", "strength": 1.0},))
    render_preflight.activation_footprint_preflight_for_request(stacked, _h3_request(), _h3_latent())
    assert [(site, estimate.weight_bytes) for site, estimate in seen] == [
        ("footprint", charge), ("h3", charge)]


def test_a_credited_load_is_charged_at_neither_site_under_fsdp(monkeypatch):
    seen = _charges(monkeypatch, "bf16")
    mesh = _Mesh(topology_preset="uly2+fsdp")
    residency_record.placed({"cond": REF2VA_BF16})
    render_preflight.activation_footprint_preflight_for_request(
        SimpleNamespace(unet_name=REF2VA_BF16, mesh=mesh, options={}), _h3_request(), _h3_latent())
    assert [estimate.weight_bytes for _site, estimate in seen] == [0, 0]
    assert dict(seen)["h3"].weights_note == "resident, credited"
    residency_record.reset()
