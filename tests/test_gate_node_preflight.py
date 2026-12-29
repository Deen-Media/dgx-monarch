"""Identity Gate refuses a graph before it writes a row, unloads a Worker or prices a load.

A sampler asks the driver's checks above its own first-use check
(``attention_waiver_preflight.preflight_before_gate``). Where the gate node left
them to its first proof render, the refusal came after the RETESTING row and the
unload of every Worker: the combination lost its PASS and rendered on stock
residency for the rest of the session. CPU only, on the shared ceremony rig.
"""
from __future__ import annotations

import ast
import copy
import importlib
import inspect
import sys
import types
from dataclasses import replace

import pytest
import torch

from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.nodes import (
    attention_waiver_preflight,
    common,
    fleet,
    gate_process_state,
    model_patch_preflight,
    requeue_price,
)
from dgx_monarch.nodes import gate as gate_mod
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.nodes.gate_node import DGXMonarchIdentityGate
from dgx_monarch.nodes.h3_context_windows import DGXMonarchMiniMaxH3ContextWindows
from dgx_monarch.refusal import RefusalClass, refusal
from dgx_monarch.topology import Topology
from gate_orchestration_helpers import (  # noqa: F401  # autouse fixture import.
    _clear_process_gate_verdicts,
    _cross_mode_rig,
)

LEVERS = {"lora_low_rss": True, "slab_weights": True}
NODES = "dgx_monarch.nodes."


def _checks(function) -> list[str]:
    """Each check a preflight calls, as module.name. A check that joins it joins this list."""
    module = function.__module__.removeprefix(NODES)
    found = []
    for call in ast.walk(ast.parse(inspect.getsource(function))):
        if not isinstance(call, ast.Call):
            continue
        owner, _, name = ast.unparse(call.func).rpartition(".")
        if name.startswith(("preflight_", "refuse", "validate_render_topology")) or name == "_refuse_what_no_waiver_clears":
            found.append(f"{owner or module}.{name}")
    return found


ENTRY = _checks(attention_waiver_preflight.preflight_before_gate)
INNER = "attention_waiver_preflight._refuse_what_no_waiver_clears"
CHECKS = [
    *(name for name in ENTRY if name != INNER),
    *_checks(attention_waiver_preflight._refuse_what_no_waiver_clears)]


@pytest.fixture
def node(monkeypatch, tmp_path):
    """The node over the real ceremony, with what a refusal must leave alone."""
    handle, ledger, _model = _cross_mode_rig(monkeypatch, tmp_path, [], dict(LEVERS))
    model = ModelSpec(
        mesh=MeshSpec(handle=handle, topology_preset="auto", attention="TORCH_FLASH",
                      sync_ulysses=True, worker_args=dict(LEVERS)),
        unet_name="model.safetensors", loras=({"name": "test.safetensors", "strength": 1.0},))
    priced: list = []
    monkeypatch.setattr(requeue_price, "price_cached_loader", lambda *args, **_kwargs: priced.append(args))
    monkeypatch.setattr(gate_mod, "conditioning_for_wire", lambda conds: conds)
    monkeypatch.setattr(common, "_resolve_topology_for_latent",
                        lambda *_args, **_kwargs: (Topology(world=1), False, "test"))
    monkeypatch.setitem(sys.modules, "folder_paths", types.SimpleNamespace(
        get_full_path=lambda _folder, name: str(tmp_path / name)))

    def state():
        return copy.deepcopy((
            handle.calls, ledger.retests, ledger.records, ledger.withdrawals, priced,
            dict(gate_process_state._PROCESS_GATE_DENIALS), sorted(common._AUTO_GATE_SESSION),
            dict(model.mesh.worker_args)))

    def queue(subject=model):
        return DGXMonarchIdentityGate().gate(
            subject, [], [], {"samples": torch.zeros(1, 4, 8, 8)}, 42, 2, 1.0, "euler", "simple")

    return types.SimpleNamespace(queue=queue, state=state, model=model, handle=handle, ledger=ledger)


def _only(monkeypatch, refused: str | None) -> None:
    """Let every check pass but one."""
    for check in CHECKS:
        module, _, name = check.rpartition(".")

        def answer(*_args, _name=check, **_kwargs):
            if _name == refused:
                raise UnsupportedModelError(refusal(
                    RefusalClass.PHYSICS, "this graph cannot render. Use another graph instead."))

        monkeypatch.setattr(importlib.import_module(NODES + module), name, answer)


def test_the_list_of_checks_was_read():
    assert INNER in ENTRY
    assert {"model_patch_preflight.preflight_without_topology",
            "model_patch_preflight.preflight_model_patches",
            "attention_waiver_preflight.preflight_attention_waivers",
            "render_validation.validate_render_topology"} <= set(CHECKS)


@pytest.mark.parametrize("check", CHECKS)
def test_a_refused_graph_leaves_ledger_session_and_workers_alone(node, monkeypatch, check):
    _only(monkeypatch, check)
    before = node.state()
    with pytest.raises(UnsupportedModelError, match="this graph cannot render"):
        node.queue()
    assert node.state() == before


def test_a_graph_that_passes_every_check_reaches_the_proof(node, monkeypatch):
    """The rig does write and unload, so the test above can fail."""
    _only(monkeypatch, None)
    before = node.state()
    with pytest.raises(BaseException):  # noqa: B017  # the rig has no render to give
        node.queue()
    assert node.ledger.retests and ("unload", ()) in node.handle.calls
    assert node.state() != before


@pytest.fixture
def windowed(node, monkeypatch):
    """MiniMax H3 Context Windows (DGX Monarch) on a Wan checkpoint (#142)."""
    monkeypatch.setattr(model_patch_preflight, "_sniffed_checkpoint", lambda *_args: ("wan", "bf16"))
    defaults = {
        name: declared[1]["default"] if "default" in declared[1] else declared[0][0]
        for name, declared in DGXMonarchMiniMaxH3ContextWindows.INPUT_TYPES()["required"].items()
        if name != "model"}
    model, = getattr(DGXMonarchMiniMaxH3ContextWindows(), DGXMonarchMiniMaxH3ContextWindows.FUNCTION)(
        node.model, **defaults)
    return replace(model, loras=())


def test_a_real_refusal_comes_first_at_the_node(node, windowed):
    before = node.state()
    with pytest.raises(UnsupportedModelError, match="Without the node, the graph samples the clip whole"):
        node.queue(windowed)
    assert node.state() == before


def test_fleet_asks_the_same_checks_before_it_binds_the_fleet(windowed, monkeypatch):
    monkeypatch.setattr(fleet, "ensure_live", lambda _handle: pytest.fail("a refused graph reached the fleet"))
    with pytest.raises(UnsupportedModelError, match="Without the node, the graph samples the clip whole"):
        fleet.DGXMonarchFleetKSampler().fleet(
            [windowed], [object()], ["NEG"], [{"samples": torch.zeros(1, 4, 8, 8)}],
            [""], [42], [2], [1.0], ["euler"], ["simple"], positive=["POS"])
