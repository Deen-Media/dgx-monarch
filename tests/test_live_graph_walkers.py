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
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.nodes import adaptive_steps, graph_live, loader_graph, render_validation

OUTPUTS = ("SaveImage", "SaveAnimatedWEBP", "Teller", "LazyTeller")


def _declares(**options):
    """A node class of ComfyUI's first style, with one picture input of these options."""
    return classmethod(lambda cls: {"required": {"text": ("STRING", {})},
                                    "optional": {"picture": ("IMAGE", options)},
                                    "hidden": {"unique_id": "UNIQUE_ID"}})


@pytest.fixture(autouse=True)
def _registry(monkeypatch):
    """ComfyUI's registry as the driver process holds it: the save nodes are outputs."""
    classes = {name: type(name, (), {"OUTPUT_NODE": name in OUTPUTS, "INPUT_TYPES": _declares()})
               for name in (
        *OUTPUTS, "DGXMonarchUNETLoader", "DGXMonarchUncondUNETLoader", "DGXMonarchKSampler",
        "UNETLoader", "KSampler", "EmptyLatentImage", "EmptyMiniMaxH3LatentAV",
        *ltx25_activation.LTX_VIDEO_CANVAS_CLASSES, "PrimitiveInt", "PrimitiveBoolean",
        *graph_live.SWITCH_CLASSES)}
    classes["LazyTeller"].INPUT_TYPES = _declares(lazy=True)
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


def _two_samplers(show: dict) -> dict:
    """One loader, a sampler of batch two that is saved, and one of batch one that ``show`` shows."""
    second = _sampler("2", "18")
    second["inputs"]["sampler_name"] = "dpm_adaptive"
    return {"2": _loader("dit.safetensors"), "8": _batch(2), "18": _batch(1),
            "9": _sampler("2", "8"), "10": _save("9"), "19": second, "20": show}


def _refuses_the_adaptive_sampler(prompt: dict) -> bool:
    mesh = SimpleNamespace(topology_preset="dp2+fsdp",
                           handle=SimpleNamespace(world=2, defunct=False))
    try:
        adaptive_steps.preflight_loader_graph(mesh, prompt, "2")
    except UnsupportedModelError as exc:
        assert "dpm_adaptive" in str(exc)
        return True
    return False


@pytest.mark.parametrize("kind", graph_live.SWITCH_CLASSES)
def test_a_batch_behind_a_switch_the_graph_does_not_state_refuses_nothing(kind):
    """The choice comes from another node, so ComfyUI may never run the second sampler. The
    sampler node checks the real batch if it does."""
    prompt = _two_samplers(_save("21"))
    prompt["21"] = {"class_type": kind, "inputs": {
        "switch": ["22", 0], "on_true": ["9", 0], "on_false": ["19", 0]}}
    prompt["22"] = {"class_type": "PrimitiveBoolean", "inputs": {"value": True}}
    assert not _refuses(prompt) and not _refuses_the_adaptive_sampler(prompt)
    prompt["21"]["inputs"]["switch"] = True
    assert not _refuses(prompt) and not _refuses_the_adaptive_sampler(prompt)
    prompt["21"]["inputs"]["switch"] = False         # stated: the second sampler runs
    assert _refuses(prompt) and _refuses_the_adaptive_sampler(prompt)


def test_a_sampler_behind_another_nodes_lazy_input_refuses_nothing():
    """ComfyUI asks for a lazy input only when the node's own check wants it, as its Chat does
    for a picture its text names. The node says so itself, so a node pack's counts as well."""
    prompt = _two_samplers({"class_type": "LazyTeller",
                            "inputs": {"text": "no picture", "picture": ["19", 0]}})
    assert not _refuses(prompt) and not _refuses_the_adaptive_sampler(prompt)
    prompt["20"]["class_type"] = "Teller"            # the same input, not lazy: the sampler runs
    assert _refuses(prompt) and _refuses_the_adaptive_sampler(prompt)


def test_a_price_still_counts_what_a_lazy_input_may_load():
    prompt = _two_samplers({"class_type": "LazyTeller", "inputs": {"picture": ["19", 0]}})
    assert "19" in graph_live.live_nodes(prompt)
    assert "19" not in graph_live.live_nodes(prompt, sure=True)


def test_only_the_lazy_inputs_of_a_node_are_left_out_of_what_is_certain():
    node = {"class_type": "LazyTeller", "inputs": {"text": ["9", 0], "picture": ["19", 0]}}
    assert graph_live.lazy_inputs(node) == {"picture"}
    prompt = _two_samplers(node)
    assert "9" in graph_live.live_nodes(prompt, roots=["20"], sure=True)
    assert "19" not in graph_live.live_nodes(prompt, roots=["20"], sure=True)


def test_a_declaration_that_cannot_be_read_makes_no_input_certain(monkeypatch):
    def broken(cls):
        raise RuntimeError("no such list")

    monkeypatch.setattr(sys.modules["nodes"].NODE_CLASS_MAPPINGS["Teller"], "INPUT_TYPES",
                        classmethod(broken))
    prompt = _two_samplers({"class_type": "Teller", "inputs": {"picture": ["19", 0]}})
    assert graph_live.lazy_inputs(prompt["20"]) is None
    assert not _refuses(prompt)
    assert "19" in graph_live.live_nodes(prompt)


def _running(monkeypatch, *items: tuple[dict, list]) -> None:
    """ComfyUI running these (graph, outputs to execute) pairs under one prompt id, this node inside it."""
    utils = SimpleNamespace(get_executing_context=lambda: SimpleNamespace(prompt_id="p1", node_id="2"))
    monkeypatch.setitem(sys.modules, "comfy_execution", SimpleNamespace(utils=utils))
    monkeypatch.setitem(sys.modules, "comfy_execution.utils", utils)
    queue = SimpleNamespace(get_current_queue_volatile=lambda: (
        [(number, "p1", graph, {}, outputs, {}) for number, (graph, outputs) in enumerate(items)], []))
    monkeypatch.setitem(sys.modules, "server", SimpleNamespace(
        PromptServer=SimpleNamespace(instance=SimpleNamespace(prompt_queue=queue))))


def _bytes(prompt: dict) -> int:
    return loader_graph.driver_stack_terms(prompt, family=h3.H3_FAMILY, sp_degree=2).activation_bytes


@pytest.mark.parametrize("why", ["the page asked for one output node", "the other output failed validation"])
def test_an_output_comfyui_will_not_run_is_neither_priced_nor_refused(monkeypatch, why):
    """ "Execute to selected output nodes" and a save with a bad input leave the other
    save's sampler out of the run, while its nodes still stand in the graph."""
    prompt = _two_samplers(_save("19"))
    if why.endswith("validation"):
        prompt["20"]["inputs"]["filename_prefix"] = 7
    assert _refuses(prompt) and _refuses_the_adaptive_sampler(prompt)    # no queue: every output counts
    _running(monkeypatch, (dict(prompt), ["10"]))
    assert not _refuses(prompt) and not _refuses_the_adaptive_sampler(prompt)
    _running(monkeypatch, (dict(prompt), ["10", "20"]))
    assert _refuses(prompt) and _refuses_the_adaptive_sampler(prompt)

    clips = {"1": _loader("h3.safetensors"), "8": _h3_canvas(124), "9": _sampler("1", "8"), "10": _save("9"),
             "18": _h3_canvas(362), "19": _sampler("1", "18"), "20": _save("19")}
    small = _bytes({key: clips[key] for key in ("1", "8", "9", "10")})
    _running(monkeypatch, (dict(clips), ["10"]))
    assert _bytes(clips) == small
    _running(monkeypatch, (dict(clips), ["10", "20"]))
    assert _bytes(clips) > small


def test_two_runs_of_one_prompt_id_price_both_and_are_certain_of_what_they_share(monkeypatch):
    prompt = _two_samplers(_save("19"))
    _running(monkeypatch, (dict(prompt), ["10"]), (dict(prompt), ["10", "20"]))
    assert {"9", "19"} <= graph_live.live_nodes(prompt)
    assert "19" not in graph_live.live_nodes(prompt, sure=True)
    assert "9" in graph_live.live_nodes(prompt, sure=True)


@pytest.mark.parametrize("item", [
    pytest.param(lambda prompt: ({"99": _batch(1)}, ["99"]), id="another graph"),
    pytest.param(lambda prompt: ({"10": prompt["10"]}, ["10"]), id="another graph with one of its ids"),
    pytest.param(lambda prompt: (dict(prompt), []), id="no output named"),
    pytest.param(lambda prompt: (dict(prompt), ["99"]), id="an output the graph lacks"),
    pytest.param(lambda prompt: (dict(prompt), None), id="another shape"),
])
def test_a_queue_that_does_not_say_leaves_every_output_node(monkeypatch, item):
    prompt = _two_samplers(_save("19"))
    whole = graph_live.live_nodes(prompt)
    _running(monkeypatch, item(prompt))
    assert graph_live.live_nodes(prompt) == whole and "19" in whole
