"""Model Sampling AuraFlow (DGX Monarch) against ComfyUI's own node (real ComfyUI, CPU)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from dgx_monarch.actor import effective_sampling, sampling
from dgx_monarch.graph_advisor import SWAPS
from dgx_monarch.model_sampling import ModelSamplingSpec, freeze_model_sampling, normalize_model_sampling
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.nodes.model_patch_preflight import preflight_shift_node
from dgx_monarch.nodes.model_sampling import DGXMonarchModelSamplingAuraFlow
from real_comfy_helpers import real_comfy

WIRE = {"kind": "aura_flow", "shift": 1.0, "sampling": "flow"}


@pytest.fixture(scope="module")
def comfy():
    with real_comfy("aura-flow-sampling", "comfy.model_base", "comfy.model_patcher", "comfy.samplers",
                    "comfy.supported_models", "comfy_extras.nodes_model_advanced") as (_ops, *modules):
        yield SimpleNamespace(**dict(zip(("base", "patcher", "samplers", "models", "nodes"), modules, strict=True)))


def _model() -> ModelSpec:
    mesh = MeshSpec(handle=SimpleNamespace(world=2), topology_preset="uly2", attention="TORCH_FLASH",
                    sync_ulysses=True)
    return ModelSpec(mesh=mesh, unet_name="chroma.safetensors")


def _patcher(comfy, name="Chroma"):
    config = getattr(comfy.models, name)({"image_model": "chroma", "disable_unet_model_creation": True})
    model = comfy.base.BaseModel(config, model_type=comfy.base.ModelType.FLUX)
    return comfy.patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))


def test_the_wire_round_trips_and_refuses_malformed_values():
    model, = DGXMonarchModelSamplingAuraFlow().patch(_model(), 1)
    assert model.request_dict()["model_sampling"] == WIRE
    assert freeze_model_sampling(WIRE).to_wire() == WIRE
    assert SWAPS["ModelSamplingAuraFlow"] == "DGXMonarchModelSamplingAuraFlow"
    for bad in ({"kind": "aura_flow", "shift": 1.0}, {**WIRE, "shift": 101}, {**WIRE, "sampling": "eps"},
                {**WIRE, "zsnr": True}, ModelSamplingSpec(kind="aura_flow", shift=1.0),
                ModelSamplingSpec(kind="aura_flow", shift=1.0, sampling="flow", zsnr=True),
                ModelSamplingSpec(kind="sd3", shift=1.0, sampling="flow")):
        with pytest.raises(ValueError):
            normalize_model_sampling(bad)


def test_the_shift_check_refuses_no_model_with_it():
    model, = DGXMonarchModelSamplingAuraFlow().patch(_model(), 1.0)
    preflight_shift_node(model)


def test_the_node_copies_the_stock_widgets(comfy):
    ours, stock = DGXMonarchModelSamplingAuraFlow.INPUT_TYPES(), comfy.nodes.ModelSamplingAuraFlow.INPUT_TYPES()
    assert ours["required"]["shift"] == stock["required"]["shift"]
    assert ours["optional"] == stock["optional"]
    assert {key: list(value) for key, value in ours.items()} == {key: list(value) for key, value in stock.items()}


@pytest.mark.parametrize("kind", ["flow", "img_to_img_velocity"])
def test_the_worker_clone_carries_what_a_stock_graph_gets(comfy, kind):
    resident = _patcher(comfy)
    own = resident.get_model_object("model_sampling")
    stock, = comfy.nodes.ModelSamplingAuraFlow().patch_aura(resident.clone(), 1.5, sampling=kind)
    clone = sampling.model_sampling_render_clone(resident, {**WIRE, "shift": 1.5, "sampling": kind})
    want, got = (patcher.get_model_object("model_sampling") for patcher in (stock, clone))
    assert torch.equal(want.sigmas, got.sigmas) and want.multiplier == got.multiplier == 1.0
    assert [base.__name__ for base in type(want).__mro__] == [base.__name__ for base in type(got).__mro__]
    assert sampling.model_sampling_render_clone(resident, None).get_model_object("model_sampling") is own


def test_chroma_keeps_its_first_step_and_spends_more_steps_on_detail(comfy):
    """A one-step comparison starts at sigma 1.0 with and without the node."""
    resident = _patcher(comfy)
    without, with_node = (sampling.model_sampling_render_clone(resident, wire).get_model_object("model_sampling")
                          for wire in (None, WIRE))
    one = [comfy.samplers.calculate_sigmas(model, "beta", 1).tolist() for model in (without, with_node)]
    assert one[0] == one[1] == [1.0, 0.0]
    fine = [int((comfy.samplers.calculate_sigmas(model, "beta", 26)[:-1] < 0.5).sum())
            for model in (without, with_node)]
    assert fine == [7, 12]


def test_two_models_read_as_equal_only_where_a_sampler_reads_the_same_from_both(comfy):
    """What the ranks of cfg2 compare for Ideogram4, whose two models can have a node each."""
    config = comfy.models.Ideogram4({"image_model": "ideogram4", "disable_unet_model_creation": True})
    model = comfy.base.BaseModel(config, model_type=comfy.base.ModelType.FLOW)
    resident = comfy.patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    def read(wire, noise_scale=None):
        clone = sampling.model_sampling_render_clone(resident, wire)
        if noise_scale is not None:
            own = comfy.base.model_sampling(config, comfy.base.ModelType.FLOW)
            own.noise_scale = noise_scale
            clone.add_object_patch("model_sampling", own)
        return effective_sampling.settings(clone.get_model_object("model_sampling"))

    without = read(None)
    assert read({**WIRE, "shift": 1.0}) == without  # the values the model has by itself
    others = [read({**WIRE, "shift": 3.0}), read({**WIRE, "sampling": "img_to_img_velocity"}),
              read({"kind": "sd3", "shift": 1.0}), read({"kind": "discrete", "sampling": "eps", "zsnr": False}),
              read({"kind": "discrete", "sampling": "eps", "zsnr": True}), read(None, noise_scale=0.8)]
    assert all(one != other for index, one in enumerate(others) for other in [without, *others[:index]])
