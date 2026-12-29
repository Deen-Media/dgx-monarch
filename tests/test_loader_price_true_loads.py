"""The loader's price charges the loads that happen, at what they take on this box.

Two loader nodes of one class with equal widgets are one load, since ComfyUI's
output cache answers the second. An fp8 or int8 file under a ``*+fsdp`` preset
takes FSDP2's direct wrap, which the Worker prices at 1.2 times the file
(``capacity_fit.fsdp_required_bytes``), and no FSDP load runs from a slab. The
driver charged the equal loader twice, the quantized load at a stock load's 2.1
times the file, and offered a slab card that changed nothing.

CPU only, on the loader-site rig (``test_loader_site_preflight``): tiny files
with pretend sizes, an H3 header sniff and a stated MemAvailable.
"""
from __future__ import annotations

import copy
import sys
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_fit, consent_pending, driver_footprint, mesh_safety, residency_mode
from dgx_monarch.nodes import consent_projection, fsdp_load_price, loader_graph, loader_preflight, render_preflight
from dgx_monarch.refusal import parse_refusal_tag
from test_loader_site_preflight import (  # noqa: F401  (the rig is an autouse fixture)
    DIT_REF2VA_INT8,
    REF2VA_INT8,
    TE_NAME,
    TE_NVFP4,
    VAE_AUDIO,
    VAE_VIDEO,
    VAE_VIDEO_NAME,
    _graph,
    _Mesh,
    _refuse,
    _rig,
)

_GIB = 2 ** 30
STEP = _GIB // 10
WORKER_ASKS = capacity_fit.fsdp_required_bytes(DIT_REF2VA_INT8, 2, "int8")


def _doubled() -> dict:
    """The shipped graph with a second copy of its text encoder and video VAE loader."""
    graph = _graph(dit=REF2VA_INT8)
    graph["30"], graph["31"] = copy.deepcopy(graph["3"]), copy.deepcopy(graph["4"])
    graph["6"]["inputs"].update(second_clip=["30", 0], second_vae=["31", 0])
    return graph


def test_two_equal_loader_nodes_are_one_load():
    terms = loader_graph.driver_stack_terms(_doubled())
    assert (terms.te_bytes, terms.vae_bytes) == (int(TE_NVFP4 * 1.15), VAE_VIDEO + VAE_AUDIO)
    assert terms.te_artifacts == (TE_NAME,)
    assert terms.vae_artifacts.count(VAE_VIDEO_NAME) == 1


@pytest.mark.parametrize("change", ["type", "class"])
def test_a_loader_node_that_differs_loads_again_and_its_file_is_named_once(change):
    graph = _doubled()
    if change == "type":
        graph["30"]["inputs"]["type"] = "wan"
    else:
        graph["30"]["class_type"] = "CLIPLoaderAnotherPack"
    terms = loader_graph.driver_stack_terms(graph)
    assert terms.te_bytes == int(2 * TE_NVFP4 * 1.15)
    assert terms.te_artifacts == (TE_NAME,)


def test_without_comfyuis_output_cache_both_loader_nodes_load(monkeypatch):
    options = SimpleNamespace(args=SimpleNamespace(cache_none=True))
    monkeypatch.setitem(sys.modules, "comfy.cli_args", options)
    assert loader_graph.driver_stack_terms(_doubled()).te_bytes == int(2 * TE_NVFP4 * 1.15)
    options.args.cache_none = False
    assert loader_graph.driver_stack_terms(_doubled()).te_bytes == int(TE_NVFP4 * 1.15)


@pytest.mark.parametrize("named", [
    {"INPUT_TYPES": classmethod(lambda cls: {"required": {}, "hidden": {"own": "UNIQUE_ID"}})},
    {"INPUT_TYPES": classmethod(lambda cls: {"required": {}}), "NOT_IDEMPOTENT": True},
], ids=["asks for its id", "not idempotent"])
def test_a_class_whose_cache_key_names_the_node_loads_once_a_node(monkeypatch, named):
    plain = {"INPUT_TYPES": classmethod(lambda cls: {"required": {}})}
    graph = {key: node for key, node in _doubled().items() if key in ("3", "30")}
    for declared, loads in ((plain, 1), (named, 2)):
        cls = type("CLIPLoader", (), {"OUTPUT_NODE": True, **declared})
        monkeypatch.setitem(sys.modules, "nodes", SimpleNamespace(NODE_CLASS_MAPPINGS={"CLIPLoader": cls}))
        assert loader_graph.driver_stack_terms(graph).te_bytes == int(loads * TE_NVFP4 * 1.15)


def _box(monkeypatch, free: int, kind: str = "int8") -> None:
    from dgx_monarch.adapters import detect

    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: free)
    monkeypatch.setattr(detect, "sniff_checkpoint", lambda _path: ("minimax_h3", kind))


def _admits(mesh, graph=None) -> bool:
    return loader_preflight.preflight_loader_footprint(mesh, REF2VA_INT8, {}, graph) is None


def test_a_graph_with_a_copied_loader_group_is_admitted_where_one_load_fits(monkeypatch):
    """The settled window: the DiT beside one encoder and its VAEs, and nothing twice."""
    once = loader_graph.driver_stack_terms(_graph(dit=REF2VA_INT8), family="minimax_h3", sp_degree=2)
    assert once.models_bytes == int(TE_NVFP4 * 1.15) + VAE_VIDEO + VAE_AUDIO
    need = DIT_REF2VA_INT8 + once.total + capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
    _box(monkeypatch, need + STEP)
    assert _admits(_Mesh({"slab_weights": True}), _doubled())
    loader_preflight.reset_memos()
    _box(monkeypatch, need - STEP)
    message = _refuse(_Mesh({"slab_weights": True}), REF2VA_INT8, prompt=_doubled())
    assert message.count(f"({TE_NAME}") == 1


def _fsdp(worker_args: dict | None = None, **layout) -> _Mesh:
    return _Mesh(worker_args, topology_preset="uly2+fsdp", **layout)


@pytest.mark.parametrize("kind", ["int8", "fp8"])
@pytest.mark.parametrize("policy", [{}, {"slab_weights": "auto"}, {"slab_weights": True}, {"slab_weights": False}],
                         ids=["unset", "auto", "on", "off"])
def test_a_quantized_fsdp_load_costs_what_the_worker_asks_for_it(monkeypatch, kind, policy):
    _box(monkeypatch, WORKER_ASKS, kind)
    assert _admits(_fsdp(policy))
    loader_preflight.reset_memos()
    _box(monkeypatch, WORKER_ASKS - STEP, kind)
    message = _refuse(_fsdp(policy), REF2VA_INT8)
    assert f"needs {WORKER_ASKS / _GIB:.1f} GiB" in message
    # No host copy stands behind that share, so neither sentence names one.
    assert "the weights beside FSDP's full-size blocks." in message and "; FSDP's full-size blocks " in message
    assert "host copy" not in message


def test_an_fsdp_refusal_offers_no_slab_card_even_where_a_slab_would_fit(monkeypatch):
    """Between the file and 1.2 times the file: a slab would fit there, and FSDP uses none."""
    _box(monkeypatch, DIT_REF2VA_INT8 + capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES + _GIB)
    message = _refuse(_fsdp(), REF2VA_INT8)
    tag = parse_refusal_tag(message)
    assert tag is not None and tag.waivable is False
    assert consent_pending.pending_cards() == []
    assert "Slab residency is not offered here: the topology uly2+fsdp shards the weights" in message


def test_without_fsdp_the_same_file_and_memory_still_get_the_slab_card(monkeypatch):
    _box(monkeypatch, WORKER_ASKS)
    tag = parse_refusal_tag(_refuse(_Mesh(), REF2VA_INT8))
    assert tag is not None and tag.waivable is True
    assert [card["kind"] for card in consent_pending.pending_cards()] == [loader_preflight.RESCUE_KIND]


@pytest.mark.parametrize("policy", [{}, {"slab_weights": "auto"}, {"slab_weights": True}, {"slab_weights": False}],
                         ids=["unset", "auto", "on", "off"])
@pytest.mark.parametrize("kind", ["int8", "bf16", "nvfp4"])
def test_two_ranks_on_this_box_keep_the_stock_price_and_get_no_card(monkeypatch, policy, kind):
    """FSDP runs no slab, so asking for one is no reason to price the load as one."""
    _box(monkeypatch, 60 * _GIB, kind)
    message = _refuse(_fsdp(policy, gpus_per_host=2), REF2VA_INT8)
    assert f"needs {(DIT_REF2VA_INT8 * 2.1) / _GIB + 5:.1f} GiB" in message
    assert consent_pending.pending_cards() == []


def test_a_kind_that_cannot_be_read_keeps_the_stock_price_under_fsdp():
    for asked in (True, False, None, "auto"):
        assert fsdp_load_price.placed_as(_fsdp(), {}, "", asked) is False
        assert fsdp_load_price.placed_as(_Mesh(), {}, "", asked) is asked
    managed = residency_mode.MODE_COMFY_MANAGED
    assert fsdp_load_price.placed_as(_fsdp(), {"comfy_managed": True}, "int8", managed) == managed


def test_the_ceiling_a_refusal_names_is_one_that_loads(monkeypatch):
    _box(monkeypatch, 30 * _GIB)
    mesh = _fsdp()
    estimate = loader_preflight.placement_estimate(
        driver_footprint.DRIVER_STACK_FAMILIES["minimax_h3"], mem_available=30 * _GIB,
        weight_bytes=DIT_REF2VA_INT8, weights_resident=False, co_resident=True,
        slab_weights=fsdp_load_price.placed_as(mesh, {}, "int8", False), reserve=5 * _GIB)
    largest = estimate.dit_ceiling
    assert capacity_fit.fsdp_required_bytes(largest, 2, "int8") <= 30 * _GIB
    assert capacity_fit.fsdp_required_bytes(largest + STEP, 2, "int8") > 30 * _GIB


def test_a_standing_slab_consent_is_not_projected_onto_an_fsdp_mesh(monkeypatch):
    """The projection wrote slab_weights on, the Worker turned it off again, and the row said slab."""
    grant = SimpleNamespace(id="standing")
    said: list = []
    monkeypatch.setattr(consent_projection, "log", SimpleNamespace(
        info=lambda text, *_args: said.append(("info", text)), warning=lambda text, *_args: said.append(("warning", text)),
        debug=lambda *_args: None))
    for mesh, projected in ((_fsdp(), False), (_Mesh(), True)):
        assert consent_projection.project_scoped(mesh, mesh.worker_args, grant, REF2VA_INT8) is projected
        assert mesh.worker_args.get("slab_weights", False) is projected
    # The topology is the user's choice, not a setting that stands in the way.
    assert [kind for kind, text in said if "was not projected" in text] == ["info"]
    blocked = _Mesh({"lora_low_rss": False})
    assert consent_projection.project_scoped(blocked, blocked.worker_args, grant, REF2VA_INT8) is False
    assert [kind for kind, text in said if "was not projected" in text] == ["info", "warning"]


@pytest.mark.parametrize(("preset", "share"), [("uly2+fsdp", 0.2), ("uly2", 1.1)])
def test_the_render_site_charges_the_same_load_the_same(monkeypatch, preset, share):
    """A family this check prices itself, with slab off on the Init node."""
    _box(monkeypatch, 2 ** 50)
    seen: list = []
    price = driver_footprint.estimate_driver_footprint
    monkeypatch.setattr(driver_footprint, "estimate_driver_footprint",
                        lambda **kw: seen.append(price(**kw)) or seen[-1])
    mesh = _Mesh({"slab_weights": False}, topology_preset=preset)
    path = sys.modules["folder_paths"].get_full_path("diffusion_models", REF2VA_INT8)
    render_preflight._driver_footprint_preflight_for_request(
        SimpleNamespace(unet_name=REF2VA_INT8, mesh=mesh), {}, "ltx", path, quant_kind="int8")
    assert [round(estimate.arena_bytes / estimate.weight_bytes, 6) for estimate in seen] == [share]
    text = driver_footprint.render_refusal(seen[0], REF2VA_INT8, driver_footprint.DRIVER_STACK_FAMILIES["ltx"])
    assert ("FSDP's full-size blocks" in text) is (preset == "uly2+fsdp")
    assert ("stock host copy" in text) is (preset == "uly2")
