"""The loader's graph walkers read only the nodes ComfyUI will run.

ComfyUI runs the ancestors of its output nodes and nothing else
(``graph_live.live_nodes``). Three walkers read the whole prompt instead:
the explicit-dp batch check refused a load for a sampler that never runs;
``unet_names`` took a stock loader's file and a dead loader's, which widened
the checkpoints a consent covers and kept a model out of the Old-Model card's
reach; and the loader node's H3 and LTX activation prices took a dead canvas,
which charged a larger clip than the graph renders or, for a dead LTX canvas
whose size sits on a link, charged nothing with no word outside a refusal.
The render-time tensor check is untouched: it validates every input that is
not provably dead.

CPU only, over a ComfyUI registry stub that says which classes are outputs.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from dgx_monarch import driver_footprint, h3_rows, ltx25_activation, mesh_safety
from dgx_monarch import h3_activation as h3
from dgx_monarch.nodes import loader_graph, render_validation

OUTPUTS = ("SaveImage", "SaveAnimatedWEBP")


@pytest.fixture(autouse=True)
def _registry(monkeypatch):
    """ComfyUI's registry as the driver process holds it: the save nodes are outputs."""
    classes = {name: type(name, (), {"OUTPUT_NODE": name in OUTPUTS}) for name in (
        *OUTPUTS, "DGXMonarchUNETLoader", "DGXMonarchUncondUNETLoader", "DGXMonarchKSampler",
        "UNETLoader", "KSampler", "EmptyLatentImage", "EmptyMiniMaxH3LatentAV",
        *ltx25_activation.LTX_VIDEO_CANVAS_CLASSES, "PrimitiveInt")}
    monkeypatch.setitem(sys.modules, "nodes", SimpleNamespace(NODE_CLASS_MAPPINGS=classes))
    monkeypatch.delenv(mesh_safety.ACTIVATION_PREFLIGHT_DISABLE_ENV, raising=False)
    monkeypatch.delenv(driver_footprint.DRIVER_PREFLIGHT_DISABLE_ENV, raising=False)


def _loader(name: str, kind: str = "DGXMonarchUNETLoader") -> dict:
    return {"class_type": kind, "inputs": {"unet_name": name, "weight_dtype": "default"}}


def _sampler(model: str, latent: str, kind: str = "DGXMonarchKSampler") -> dict:
    return {"class_type": kind, "inputs": {"model": [model, 0], "latent_image": [latent, 0]}}


def _save(source: str) -> dict:
    return {"class_type": "SaveImage", "inputs": {"images": [source, 0]}}


def _batch(size: int) -> dict:
    return {"class_type": "EmptyLatentImage",
            "inputs": {"width": 512, "height": 512, "batch_size": size}}


def _refuses(prompt: dict) -> bool:
    mesh = SimpleNamespace(topology_preset="dp2",
                           handle=SimpleNamespace(world=2, defunct=False))
    try:
        render_validation.preflight_graph_batch_divides_dp(mesh, prompt, "2")
    except ValueError as exc:
        assert "is not divisible by 2" in str(exc)
        return True
    return False


def test_a_sampler_that_never_runs_does_not_refuse_the_batch():
    prompt = {"2": _loader("dit.safetensors"), "8": _batch(2), "18": _batch(1),
              "9": _sampler("2", "8"), "10": _save("9"),
              "19": _sampler("2", "18")}                   # feeds nothing: ComfyUI never runs it
    assert not _refuses(prompt)
    prompt["20"] = _save("19")
    assert _refuses(prompt), "once it runs, its batch of one answers for the load"


def test_unet_names_are_the_files_of_the_dgx_monarch_loaders_that_run():
    prompt = {"1": _loader("new.safetensors"), "8": _batch(1),
              "9": _sampler("1", "8"), "10": _save("9"),
              "3": _loader("dead.safetensors", "DGXMonarchUncondUNETLoader"),   # feeds nothing
              "5": _loader("stock.safetensors", "UNETLoader"),               # loads on the driver
              "6": _sampler("5", "8", "KSampler"), "7": _save("6")}
    assert loader_graph.unet_names(prompt) == {"new.safetensors"}
    prompt["11"] = _sampler("3", "8")
    prompt["12"] = _save("11")
    assert loader_graph.unet_names(prompt) == {"new.safetensors", "dead.safetensors"}


def _h3_canvas(length: object) -> dict:
    return {"class_type": "EmptyMiniMaxH3LatentAV",
            "inputs": {"width": 1344, "height": 768, "length": length}}


def test_the_h3_price_takes_the_canvas_that_renders_not_a_dead_larger_one():
    prompt = {"1": _loader("h3.safetensors"), "8": _h3_canvas(124), "9": _sampler("1", "8"),
              "10": {"class_type": "SaveAnimatedWEBP", "inputs": {"images": ["9", 0]}},
              "18": _h3_canvas(362), "19": _sampler("1", "18")}     # 19 feeds nothing
    live = h3_rows.rows_from_prompt_graph({key: prompt[key] for key in ("8",)})
    terms = loader_graph.driver_stack_terms(prompt, family=h3.H3_FAMILY, sp_degree=2)
    assert terms.activation_bytes == h3.activation_bytes_for(live, 2)


def _ltx_canvas(width: object) -> dict:
    return {"class_type": ltx25_activation.LTX_VIDEO_CANVAS_CLASSES[0],
            "inputs": {"width": width, "height": 512, "length": 121, "batch_size": 1}}


def test_a_dead_ltx_canvas_with_a_linked_size_no_longer_hides_the_live_canvas():
    prompt = {"1": _loader("ltx.safetensors"), "8": _ltx_canvas(768), "9": _sampler("1", "8"),
              "10": _save("9"),
              "17": {"class_type": "PrimitiveInt", "inputs": {"value": 1024}},
              "18": _ltx_canvas(["17", 0]), "19": _sampler("1", "18")}   # 19 feeds nothing
    live = ltx25_activation.rows_from_prompt_graph({"8": prompt["8"]})
    assert live.resolved
    terms = loader_graph.driver_stack_terms(prompt, family=ltx25_activation.LTX_FAMILY, sp_degree=2)
    assert terms.activation_bytes == ltx25_activation.activation_bytes(live, 2) > 0
