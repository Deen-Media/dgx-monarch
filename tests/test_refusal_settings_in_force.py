"""The render and the Basic Scheduler tell a refusal what the user asked for.

A Worker that refuses sees ``slab_weights`` and ``lora_low_rss`` arrive off and asks for them on.
``refusal_lead`` answers that only where the driver turned them off, so each of the two gives it
cluster.toml's settings and the attention kernel, and the render the LoRA stacks of the dispatch
too. The driver's own authorization and submit run here; the Workers' texts are the ones they
raise. The third caller, a recorded FAIL, is held by ``test_quarantine_scope``.

CPU only: no Worker process and no ComfyUI.
"""
from __future__ import annotations

import pytest

from dgx_monarch import mesh_safety
from dgx_monarch.nodes import (
    gate_identity,
    render_preflight,
    render_submit,
    sigma_load,
)
from dgx_monarch.topology import topology_from_preset
from test_consent_stack_and_kernel_scope import env_rig  # noqa: F401  (the fixture is used by name)
from test_forced_stock_words import FORCED, SOL, THEN_THE_GATE, _partial_load, _ranks_disagree, _read
from test_graph_load_price import _worker_stock_refusal
from test_sigma_authorization import _model, _sampled, rig  # noqa: F401  (the fixture is used by name)

CALLERS = pytest.mark.parametrize("caller", ["sampler", "scheduler"])


def _config_file(state, **settings):
    """Put these under the graph's own, as the driver's handle merges cluster.toml."""
    state.handle.effective_worker_args = lambda worker_args=None: {**settings, **dict(worker_args or {})}


def _dispatch(state, monkeypatch, model, caller):
    """The caller's own path up to its request, from inside the node call that then fails."""
    if caller == "sampler":
        return lambda: _sampled(state, monkeypatch, model)
    return lambda: sigma_load._authorize(model, state.handle, topology_from_preset("uly2", 2))


def _after_an_unfinished_check(state, loras=()):
    model = _model(state, policy={}, loras=loras)
    gate_identity.quarantine_unproven_paths(model, RuntimeError("the check stopped"))
    assert model.mesh.worker_args == {"slab_weights": False, "lora_low_rss": False}
    return model


@CALLERS
@pytest.mark.parametrize("off", ["slab_weights", "lora_low_rss"])
def test_a_setting_the_config_file_turned_off_is_not_blamed_on_a_check(rig, monkeypatch, caller, off):  # noqa: F811
    _config_file(rig, **{off: False})
    before = _dispatch(rig, monkeypatch, _after_an_unfinished_check(rig), caller)
    for lever, error in (
            ("slab_weights", mesh_safety.StockLoadCapacityError(_worker_stock_refusal(monkeypatch))),
            ("lora_low_rss", _partial_load(monkeypatch, "failed"))):
        text = _read(error, before)
        if lever == off:
            assert text == str(error)
        elif off == "lora_low_rss":  # a restart would leave it off, and slab with it
            assert THEN_THE_GATE in text and "restart ComfyUI" not in text
        else:
            assert "restart ComfyUI to clear it" in text


@CALLERS
def test_a_failed_authorization_under_a_sol_kernel_names_the_kernel(rig, monkeypatch, caller):  # noqa: F811
    def unreadable(_model):
        raise OSError("ledger")

    monkeypatch.setattr(gate_identity, "capture", unreadable)
    monkeypatch.setattr(render_preflight, "preflight_sol_attention", lambda *_a: None)
    before = _dispatch(rig, monkeypatch, _model(rig, policy={}, attention=SOL), caller)
    text = _read(_partial_load(monkeypatch, "failed"), before)
    assert f"{FORCED}no identity check runs under a SOL_ATTN attention kernel" in text


@pytest.mark.parametrize("stacked", [True, False], ids=["a stack", "no stack"])
def test_the_ranks_disagree_text_knows_the_stack_after_an_unfinished_check(rig, monkeypatch, stacked):  # noqa: F811
    (rig.env.lora_dir / "style.safetensors").write_bytes(b"0")
    model = _after_an_unfinished_check(rig, ({"name": "style.safetensors", "strength": 1.0},) if stacked else ())
    error = _ranks_disagree()
    text = _read(error, _dispatch(rig, monkeypatch, model, "sampler"))
    assert (FORCED in text) is stacked and (stacked or text == str(error))


@pytest.mark.parametrize("stacked", ["first", "second", "neither"])
def test_the_ranks_disagree_text_knows_a_stack_on_either_model_of_a_pair(rig, monkeypatch, stacked):  # noqa: F811
    (rig.env.lora_dir / "style.safetensors").write_bytes(b"0")
    stack = ({"name": "style.safetensors", "strength": 1.0},)
    model = _model(rig, policy={}, loras=stack if stacked == "first" else ())
    second = {"unet_name": model.unet_name, "options": {}, "loras": list(stack) if stacked == "second" else []}
    submit = render_submit.submit_render
    monkeypatch.setattr(render_submit, "submit_render", lambda model, request, *args: submit(
        model, {**request, "uncond_model": second}, *args))
    error = _ranks_disagree()
    text = _read(error, _dispatch(rig, monkeypatch, model, "sampler"))
    if stacked == "neither":
        assert text == str(error)
    else:
        assert f"{FORCED}this pair of models has no dual identity-gate PASS" in text
