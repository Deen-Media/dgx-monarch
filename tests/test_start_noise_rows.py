"""A latent whose ``batch_index`` list has another length than its rows refuses on the driver under dp.

ComfyUI draws one row of start noise for each entry of that list, so the ranks of
a data-parallel render cannot share the noise out. ``start_noise_rows.py`` refuses,
class P, inside ``validate_render_topology``: before the first-use check, its
setup and load, and again as the render is sent. The render paths run here over
the first-use rig (tests/first_use_gate_helpers.py), whose Workers record every
call. What the Workers themselves refuse, and that ComfyUI renders the ways out,
is tests/test_dp_rows_comfy.py.
"""
from __future__ import annotations

import copy
import inspect
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

import dgx_monarch.gate_ledger as ledger_mod
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.nodes import common, gate_process_state, gate_proof_request, guiders, render_submit, samplers
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.nodes.gate_node import DGXMonarchIdentityGate
from dgx_monarch.nodes.render_validation import validate_render_topology
from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag
from dgx_monarch.topology import Topology, topology_from_preset
from first_use_gate_helpers import (  # noqa: F401  # autouse fixture import.
    REPORTS,
    TEMPLATES,
    Sampler,
    _forget_classifications,
    doc,
    graph_model,
    mesh_rig,
    no_material_rows,
    proof_renders,
    rows,
)
from gate_orchestration_helpers import (  # noqa: F401  # autouse fixture import.
    _clear_process_gate_verdicts,
)

DP2 = Topology(dp=2, world=2)
LEVERS = {"lora_low_rss": True, "slab_weights": True}
KSAMPLER = {"kind": "ksampler"}
UNCOND = "uncond.safetensors"


class Noise_RandomNoise:  # ComfyUI's own name for RandomNoise's output.
    seed = 7


class Noise_EmptyNoise(Noise_RandomNoise):  # and for DisableNoise's.
    seed = 0


class Noise_FromLatent(Noise_EmptyNoise):  # Brings its own rows, whatever the list says.
    pass


def _latent(count: int, listed: int | None) -> dict:
    latent: dict = {"samples": torch.zeros(count, 4, 8, 8)}
    if listed is not None:
        latent["batch_index"] = list(range(3, 3 + listed))
    return latent


def _validate(preset: str, world: int, latent: dict, request: dict) -> None:
    mesh = MeshSpec(handle=SimpleNamespace(world=world), topology_preset=preset,
                    attention="TORCH_FLASH", sync_ulysses=False, worker_args={})
    validate_render_topology(ModelSpec(mesh=mesh, unet_name="model.safetensors"),
                             topology_from_preset(preset, world), latent["samples"], request,
                             latent.get("batch_index"))


@pytest.mark.parametrize(("preset", "world", "count", "listed"), [
    ("dp2", 2, 4, 2), ("dp2", 2, 2, 4), ("dp2", 2, 4, 1), ("dp2", 4, 8, 4), ("uly2", 4, 4, 1),
])
def test_a_list_that_does_not_fit_refuses_with_the_node_that_mends_it(preset, world, count, listed):
    with pytest.raises(UnsupportedModelError) as refused:
        _validate(preset, world, _latent(count, listed), KSAMPLER)
    text = str(refused.value)
    tag = parse_leading_refusal_tag(text)
    assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS and not tag.waivable
    assert f"got {listed} for {count}: the latent still carries the batch_index list" in text
    assert "#16" in text
    assert text.index("Latent Batch Seed Behavior") < text.index('"random"') < text.index('"fixed"')
    # One GPU stops at two entries or more, so only one entry has a layout that renders it.
    assert ("uly2 on two" in text) is (listed == 1)


@pytest.mark.parametrize(("preset", "count", "listed", "request_"), [
    pytest.param("dp2", 4, 4, KSAMPLER, id="one entry a latent"),
    pytest.param("dp2", 4, None, KSAMPLER, id="no list"),
    pytest.param("uly2", 4, 1, KSAMPLER, id="the whole batch on both GPUs"),
    pytest.param("dp2", 4, 2, {"kind": "ksampler_advanced", "advanced": {"add_noise": False}},
                 id="no noise added"),
    pytest.param("dp2", 4, 2, {"kind": "custom", "noise_object": Noise_EmptyNoise()}, id="DisableNoise"),
    pytest.param("dp2", 4, 2, {"kind": "custom", "noise_object": Noise_FromLatent()}, id="a latent as noise"),
])
def test_a_render_that_draws_no_noise_from_a_wrong_list_is_let_through(preset, count, listed, request_):
    _validate(preset, 2, _latent(count, listed), request_)


@pytest.mark.parametrize("request_", [
    {"kind": "ksampler_advanced", "advanced": {"add_noise": True}},
    {"kind": "custom", "noise_object": Noise_RandomNoise()},
])
def test_every_sampler_that_draws_from_the_list_is_asked(request_):
    with pytest.raises(UnsupportedModelError, match="got 2 for 4"):
        _validate("dp2", 2, _latent(4, 2), request_)


# --- Each path, before its first-use check ------------------------------------------------


@pytest.fixture
def rig(monkeypatch, tmp_path):
    """A model that has not earned its first-use check, on a dp2 mesh that records every call."""
    clean = torch.zeros(1, 4, 8, 8)
    handle, _topology, dispatched = mesh_rig(
        monkeypatch, tmp_path, no_material_rows(), [clean.clone(), clean.clone()], topology=DP2)
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(
        get_full_path=lambda _folder, name: str(tmp_path / name)))
    # The Sampler Custom node looks ComfyUI's noise classes up by this module.
    monkeypatch.setitem(sys.modules, "comfy_extras", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_custom_sampler", sys.modules[__name__])
    model = graph_model(doc(TEMPLATES / "dgx-monarch-p-h3-image.json"))
    for name in (model.unet_name, UNCOND):  # the first-use check reads what a checkpoint pins
        save_file({"weight": torch.zeros(1)}, str(tmp_path / name))

    def state():
        return copy.deepcopy((handle.calls, dispatched, rows(tmp_path, REPORTS),
                              rows(tmp_path, ledger_mod.LEDGER_NAME), model.mesh.worker_args,
                              gate_process_state._PROCESS_GATE_DENIALS, sorted(common._AUTO_GATE_SESSION)))

    return SimpleNamespace(model=model, handle=handle, dispatched=dispatched, state=state, path=tmp_path)


COND = [[torch.ones(1, 4, 8), {}]]


def _ksampler(model, latent):
    samplers.DGXMonarchKSampler().sample(model, 7, 4, 1.0, "euler", "simple", COND, COND, latent)


def _advanced(model, latent, add_noise="enable"):
    samplers.DGXMonarchKSamplerAdvanced().sample(
        model, add_noise, 7, 4, 1.0, "euler", "simple", COND, COND, latent, 0, 10000, "disable")


def _custom(model, latent, uncond=None):
    guider, = (guiders.DGXMonarchBasicGuider().get_guider(model, COND) if uncond is None else
               guiders.DGXMonarchDualModelGuider().get_guider(model, COND, 3.0, uncond))
    samplers.DGXMonarchSamplerCustom().sample(
        Noise_RandomNoise(), guider, Sampler("euler"), torch.linspace(1.0, 0.0, 5), latent)


def _two_models(model, latent):
    _custom(model, latent, ModelSpec(mesh=model.mesh, slot="uncond", unet_name=UNCOND))


def _pipeline(model, latent):
    samplers.DGXMonarchKSamplerPipeline().sample(
        model, "7, 8", 4, 1.0, "euler", "simple", COND, COND, latent)


def _gate_node(model, latent):
    DGXMonarchIdentityGate().gate(model, COND, COND, latent, 7, 2, 1.0, "euler", "simple")


@pytest.mark.parametrize("render", [_ksampler, _advanced, _custom, _two_models, _pipeline, _gate_node])
def test_a_refused_render_leaves_no_trace(rig, render):
    """No load, no proof, no row, no denial, and the graph keeps its slab weights and low-memory LoRAs."""
    rig.model.mesh.worker_args.update(LEVERS)
    before = rig.state()
    with pytest.raises(UnsupportedModelError, match="got 2 for 4"):
        render(rig.model, _latent(4, 2))
    assert rig.state() == before
    assert {key: rig.model.mesh.worker_args[key] for key in LEVERS} == LEVERS


def test_the_send_asks_again_before_its_setup():
    """A combination with its check behind it, and a topology that changed since, are answered there."""
    sent = inspect.getsource(render_submit._submit_render_guarded)
    asked = 'validate_render_topology(model, topo, latent["samples"], request, latent.get("batch_index"))'
    assert sent.index(asked) < sent.index("ensure_request_setup(")


@pytest.mark.parametrize("listed", [None, 2])
def test_a_render_without_noise_keeps_its_first_use_check(rig, listed):
    """The proof adds noise, so it starts from the latent without a list that does not fit."""
    latent = _latent(4, listed)
    _advanced(rig.model, latent, "disable")
    proofs = proof_renders(rig.handle)
    assert len(proofs) == 2 and all(proof["advanced"]["add_noise"] for proof in proofs)
    started = [args[2] for method, args in rig.handle.calls if method == "render"]
    assert len(started) == 2 and all("batch_index" not in start for start in started)
    (report,) = rows(rig.path, REPORTS)
    assert (report["origin"], report["verdict"]) == ("auto_first_use", "INCONCLUSIVE")
    (sent,) = rig.dispatched  # the user's own render, with its latent as it came
    assert sent["request"]["advanced"]["add_noise"] is False
    assert latent.get("batch_index") == (None if listed is None else [3, 4])


def test_a_proof_keeps_a_list_that_fits():
    latent = _latent(4, 4)
    assert gate_proof_request.proof_latent(latent)["batch_index"] == [3, 4, 5, 6]
