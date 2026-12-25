"""A dual-model render runs the first-use identity gate over both of its model slots.

Before 1.5 a dual-model render (Ideogram 4) never ran the gate and always
dispatched on stock residency, because a ceremony proved one model. Now the
proof is the dual render itself, and a PASS binds both checkpoints and both
LoRA stacks under the dual row identity (gate_dual_identity.py), which only a
dual render reads. Three placements keep a dual render off the proof: a
cfg-parallel topology renders stock, an FSDP topology refuses under first_use,
and comfy-managed residency keeps its refusal (nodes/gate_dual.py).
"""
from __future__ import annotations

import copy

import pytest
import torch

import dgx_monarch.gate_ledger as ledger_mod
from dgx_monarch.actor import gate_cycle
from dgx_monarch.gate_dual_identity import (
    dual_artifact_signature,
    dual_combo_key,
    dual_identity_summary,
)
from dgx_monarch.mesh_safety import assert_normal_render_residency_grant
from dgx_monarch.nodes import auto_gate, common, gate_identity, refusal_lead
from dgx_monarch.nodes import gate as gate_mod
from dgx_monarch.nodes.gate_fsdp import FsdpGateProofError
from dgx_monarch.residency_mode import ComfyManagedResidencyError
from dgx_monarch.topology import Topology
from first_use_gate_helpers import (  # noqa: F401  # autouse fixture import.
    GENERATED,
    REPORTS,
    TEMPLATES,
    WORLD,
    _forget_classifications,
    cycle_rows,
    doc,
    fresh_process,
    graph_model,
    mesh_rig,
    no_material_rows,
    node,
    proof_renders,
    queue,
    rows,
    sigmas,
    swapped_rows,
    uncond_model,
)
from gate_orchestration_helpers import (  # noqa: F401  # autouse fixture import.
    _clear_process_gate_verdicts,
)

IDEOGRAM = TEMPLATES / "dgx-monarch-ideogram4-t2i.json"
IDEOGRAM_LORA = GENERATED / "dgx-monarch-test-ideogram4-lora.json"


def _ledger_keys(tmp_path, verdict: str) -> set[str]:
    return {row["key"] for row in rows(tmp_path, ledger_mod.LEDGER_NAME)
            if row.get("verdict") == verdict}


def _authorize(model, handle, uncond, topology, *, gate_active=False):
    return gate_identity.authorize_normal_render(
        model, handle, uncond_model_request=uncond, gate_active=gate_active,
        session_verdict=common._process_gate_verdict, resolved_topology=topology,
        resolved_attention=model.mesh.attention)


def test_the_ideogram_graph_gates_both_slots_on_first_use_then_renders_and_skips_after(
    monkeypatch, tmp_path,
):
    graph = doc(IDEOGRAM)
    latent = torch.zeros(1, 4, 8, 8)
    handle, _topology, dispatched = mesh_rig(
        monkeypatch, tmp_path, no_material_rows(), [latent.clone(), latent.clone()])
    model = graph_model(graph)
    uncond = uncond_model(graph, model)

    queue(graph, model, uncond)

    # The proof is the dual render itself, both slots bound, cut to two steps.
    proofs = dispatched[0]["proof_renders"]
    assert len(proofs) == 2
    for proof in proofs:
        assert proof["uncond_model"] == uncond.request_dict()
        assert proof["guider"]["kind"] == "dual_model"
        assert torch.equal(proof["sigmas"], sigmas(graph)[:3])
        binding = proof["_dgxm_artifact_binding"]
        assert binding["uncond_model_request"] == uncond.request_dict()
        assert len(binding["artifact_sets"]) == 2
    # Neither slot carries a LoRA stack, and each still reports its family and
    # residency: the unconditional slot's report comes with an empty stack.
    assert [kwargs.get("slot") for _args, kwargs in handle.cycle_calls] == [None, "uncond"]
    assert handle.cycle_calls[1][0][2] == []
    (report,) = rows(tmp_path, REPORTS)
    assert (report["origin"], report["verdict"]) == ("auto_first_use", "INCONCLUSIVE")
    # The verdict sits under the dual key, which no single-model lookup reads.
    dual_key = dual_combo_key(model.request_dict(), uncond.request_dict())
    assert _ledger_keys(tmp_path, "INCONCLUSIVE") == {dual_key}
    assert torch.equal(dispatched[0]["request"]["sigmas"], sigmas(graph))

    queue(graph, model, uncond)
    fresh_process()
    queue(graph, model, uncond)
    assert len(proof_renders(handle)) == 2 and len(dispatched) == 3


def test_a_dual_pass_writes_no_row_under_the_fleet_context(monkeypatch, tmp_path):
    """A PASS vouches for exactly the path its check exercised. Fleet renders one
    model per rank and never reads a dual key, so a dual check neither revokes nor
    writes the Fleet context; its own context (and any explicit-on sibling) only."""
    import json

    from dgx_monarch.mesh_residency import FLEET_RESIDENCY_CAPABILITY

    def is_fleet_context(context) -> bool:
        return json.loads(context).get("capability") == FLEET_RESIDENCY_CAPABILITY

    graph = doc(IDEOGRAM_LORA)
    (lora_name, strength) = node(graph, "DGXMonarchLoraLoader")["widgets_values"]
    latent = torch.zeros(1, 4, 8, 8)
    mesh_rig(monkeypatch, tmp_path, swapped_rows("ideogram4"), [latent.clone(), latent.clone()])
    model = graph_model(graph, loras=[(lora_name, strength)])
    uncond = uncond_model(graph, model)

    queue(graph, model, uncond)

    dual_key = dual_combo_key(model.request_dict(), uncond.request_dict())
    written = [row for row in rows(tmp_path, ledger_mod.LEDGER_NAME) if row["key"] == dual_key]
    assert [row["verdict"] for row in written if row["verdict"] != "RETESTING"] == ["PASS"]
    contexts = [context for row in written for context in (
        row.get("blocked_contexts") or [row.get("capability_context")])]
    assert contexts and not any(is_fleet_context(context) for context in contexts)


def test_a_conditional_lora_earns_a_dual_pass_and_a_grant_the_worker_accepts(
    monkeypatch, tmp_path,
):
    graph = doc(IDEOGRAM_LORA)
    (lora_name, strength) = node(graph, "DGXMonarchLoraLoader")["widgets_values"]
    latent = torch.zeros(1, 4, 8, 8)
    handle, topology, _dispatched = mesh_rig(
        monkeypatch, tmp_path, swapped_rows("ideogram4"), [latent.clone(), latent.clone()])
    model = graph_model(graph, loras=[(lora_name, strength)])
    uncond = uncond_model(graph, model)

    queue(graph, model, uncond)

    (report,) = rows(tmp_path, REPORTS)
    assert (report["verdict"], report["proof_kind"]) == ("PASS", "lora_low_rss_swap")
    granted = _authorize(model, handle, uncond.request_dict(), topology)
    assert granted.residency_mode == "required"
    grant = granted.residency_grant
    assert grant["combo_key"] == dual_combo_key(model.request_dict(), uncond.request_dict())
    assert grant["uncond_model_request"] == uncond.request_dict()
    assert len(grant["artifact_sets"]) == 2
    assert grant["artifact_digest"] == dual_artifact_signature(grant["artifact_sets"]).current
    # The Worker recomputes the same identity from the request's two specs.
    request = {"model": model.request_dict(), "uncond_model": uncond.request_dict(),
               "sage_kernel": model.mesh.attention, "sync_ulysses": model.mesh.sync_ulysses,
               "_dgxm_normal_residency_mode": "required", "_dgxm_normal_residency_grant": grant}
    effective = grant["capability_context"]["worker_args"]
    assert assert_normal_render_residency_grant(
        request, grant["artifact_sets"], effective_worker_args=effective)
    # A single-model render of the conditional model gets nothing from it.
    single = gate_identity.authorize_normal_render(
        model, handle, gate_active=False, session_verdict=common._process_gate_verdict,
        resolved_topology=topology, resolved_attention=model.mesh.attention)
    assert single.residency_mode == "stock"


@pytest.mark.parametrize("mutation", [
    lambda request: request.pop("uncond_model"),
    lambda request: request["uncond_model"].update(unet_name="other.safetensors"),
    lambda request: request["_dgxm_normal_residency_grant"]["artifact_sets"].pop(),
    lambda request: request["_dgxm_normal_residency_grant"].update(artifact_digest="forged"),
])
def test_the_worker_refuses_a_dual_grant_that_does_not_bind_both_slots(mutation):
    model = {"unet_name": "cond.safetensors", "options": {}, "loras": []}
    uncond = {"unet_name": "uncond.safetensors", "options": {}, "loras": []}
    sets = [{"comfy": "c", "digest": "d0", "artifacts": [{"signature": "s0"}]},
            {"comfy": "c", "digest": "d1", "artifacts": [{"signature": "s1"}]}]
    context = {"worker_args": {"slab_weights": True}}
    summary = dual_identity_summary(sets)
    key = dual_combo_key(model, uncond)
    grant = {"capability": "normal_render_residency",
             "gate_protocol": ledger_mod.GATE_PROTOCOL_VERSION,
             "dgx_monarch": __import__("dgx_monarch").__version__, "comfy": "c",
             "artifact_digest": summary["digest"],
             "gate_token": list(ledger_mod.gate_verdict_token(key, summary["digest"], "c", context)),
             "combo_key": key, "model_request": model, "uncond_model_request": uncond,
             "artifact_sets": sets, "capability_context": context}
    request = {"model": model, "uncond_model": uncond, "_dgxm_normal_residency_mode": "required",
               "_dgxm_normal_residency_grant": grant}
    assert assert_normal_render_residency_grant(
        copy.deepcopy(request), sets, effective_worker_args={"slab_weights": True})
    tampered = copy.deepcopy(request)
    mutation(tampered)
    with pytest.raises(RuntimeError):
        assert_normal_render_residency_grant(
            tampered, tampered["_dgxm_normal_residency_grant"]["artifact_sets"]
            if tampered.get("uncond_model") else sets[:1],
            effective_worker_args={"slab_weights": True})


@pytest.mark.parametrize(("swapped", "verdict"), [(True, "PASS"), (False, "INCONCLUSIVE")])
def test_an_unconditional_lora_runs_its_own_cycle_on_its_own_slot(
    monkeypatch, tmp_path, swapped, verdict,
):
    graph = doc(IDEOGRAM)
    latent = torch.zeros(1, 4, 8, 8)
    # The same family as the conditional slot's rows: one dual proof covers one family.
    uncond_rows = swapped_rows() if swapped else cycle_rows(
        conclusive=False, family="unvouched", slab_active=False, certificate=None,
        transitions={"load": "load", "nudge": "load", "back": "load"},
        reason="swaps fell back to reload")
    handle, _topology, _dispatched = mesh_rig(
        monkeypatch, tmp_path, no_material_rows(), [latent.clone(), latent.clone()],
        uncond_rows=uncond_rows)
    model = graph_model(graph)
    uncond = uncond_model(graph, model, loras=[("negative-style.safetensors", 0.5)])

    queue(graph, model, uncond)

    (cond_call, uncond_call) = handle.cycle_calls
    assert cond_call[1].get("slot") is None and cond_call[0][2] == []
    assert uncond_call[1]["slot"] == "uncond"
    assert uncond_call[0][0] == uncond.unet_name
    assert uncond_call[0][2] == [{"name": "negative-style.safetensors", "strength": 0.5}]
    (report,) = rows(tmp_path, REPORTS)
    assert report["verdict"] == verdict
    assert report["loras"] == 1


@pytest.mark.parametrize(("topology", "widgets"), [
    (Topology(cfg=2, world=2), {}),
    (Topology(ulysses=2, world=2), {"comfy_managed": "on"}),
])
def test_a_dual_render_the_gate_cannot_prove_runs_no_ceremony(
    monkeypatch, tmp_path, topology, widgets,
):
    graph = doc(IDEOGRAM)
    handle, _resolved, dispatched = mesh_rig(
        monkeypatch, tmp_path, no_material_rows(), [], topology=topology)
    monkeypatch.setattr(gate_mod, "run_identity_ceremony",
                        lambda *_args, **_kwargs: pytest.fail("no dual proof here"))
    model = graph_model(graph, widgets=widgets)
    uncond = uncond_model(graph, model)

    queue(graph, model, uncond)

    assert len(dispatched) == 1 and rows(tmp_path, REPORTS) == []
    granted = _authorize(model, handle, uncond.request_dict(), topology)
    assert granted.residency_mode == "stock" and granted.residency_grant is None


@pytest.mark.parametrize(("request_", "topology", "state"), [
    ({"uncond_model": {"unet_name": "u"}}, Topology(cfg=2, world=2), refusal_lead.DUAL_MODEL),
    ({"uncond_model": {"unet_name": "u"}}, Topology(ulysses=2, world=2),
     refusal_lead.DUAL_UNPROVEN),
    ({}, Topology(ulysses=2, world=2), "unknown"),
])
def test_a_stock_dual_dispatch_names_its_own_cause(request_, topology, state):
    """cfg2 can never prove the pair; elsewhere the pair's own first use can."""
    from dgx_monarch.nodes.gate_dual import forced_stock_state

    assert refusal_lead.forced_stock_state() is None

    @refusal_lead.lead_with_refusal
    def render():
        refusal_lead.note_if_slab_dropped(
            {"slab_weights": True}, {"slab_weights": False},
            state=forced_stock_state(request_, topology))
        assert refusal_lead.forced_stock_state() == state

    render()


def test_an_unproven_dual_grant_notes_the_dual_remedy(monkeypatch, tmp_path):
    graph = doc(IDEOGRAM)
    handle, topology, _dispatched = mesh_rig(monkeypatch, tmp_path, no_material_rows(), [])
    model = graph_model(graph, widgets={"slab_weights": "on"})
    uncond = uncond_model(graph, model).request_dict()

    @refusal_lead.lead_with_refusal
    def render():
        assert _authorize(model, handle, uncond, topology).residency_mode == "stock"
        assert refusal_lead.forced_stock_state() == refusal_lead.DUAL_UNPROVEN

    render()


def test_comfy_managed_dual_keeps_its_refusal_with_the_true_reason():
    from dgx_monarch.mesh_safety import assert_normal_render_residency_mode

    request = {"model": {"unet_name": "c", "loras": []}, "uncond_model": {"unet_name": "u"},
               "_dgxm_normal_residency_mode": "stock"}
    with pytest.raises(ComfyManagedResidencyError, match="no comfy-managed proof covers two"):
        assert_normal_render_residency_mode(request, {"comfy_managed": True})


def test_an_fsdp_dual_render_refuses_with_the_true_reason(monkeypatch, tmp_path):
    graph = doc(IDEOGRAM)
    fsdp = Topology(ulysses=2, fsdp=True, world=2)
    handle, _resolved, _dispatched = mesh_rig(
        monkeypatch, tmp_path, no_material_rows(), [], topology=fsdp)
    model = graph_model(graph)
    uncond = uncond_model(graph, model).request_dict()

    assert common._auto_gate_context(model, "custom", {"samples": torch.zeros(1)}, 7.0,
                                     uncond) is None
    with pytest.raises(FsdpGateProofError, match="reloads one model slot") as raised:
        _authorize(model, handle, uncond, fsdp)
    assert "dual-model" in str(raised.value)


def test_a_dual_ceremony_leg_keeps_the_levers_it_proves(monkeypatch, tmp_path):
    graph = doc(IDEOGRAM)
    handle, topology, _dispatched = mesh_rig(monkeypatch, tmp_path, no_material_rows(), [])
    model = graph_model(graph, widgets={"slab_weights": "on"})
    uncond = uncond_model(graph, model).request_dict()

    leg = _authorize(model, handle, uncond, topology, gate_active=True)
    assert leg.residency_mode == "gate_internal"
    assert leg.worker_args["slab_weights"] is True
    # The dispatch path no longer strips them before authorization decides.
    assert gate_identity.model_for_request(model, {"uncond_model": uncond}) is model


def test_auto_gate_off_keeps_a_dual_render_on_stock(monkeypatch, tmp_path):
    graph = doc(IDEOGRAM)
    handle, topology, _dispatched = mesh_rig(monkeypatch, tmp_path, no_material_rows(), [])
    model = graph_model(graph, widgets={"slab_weights": "on", "auto_gate": "off"})
    uncond = uncond_model(graph, model).request_dict()

    assert _authorize(model, handle, uncond, topology).residency_mode == "stock"
    clone = gate_identity.model_for_request(model, {"uncond_model": uncond})
    assert clone is not model and clone.mesh.worker_args["slab_weights"] is False


def test_a_single_model_proof_request_never_reaches_the_dual_identity(monkeypatch):
    seen = []
    monkeypatch.setattr(common, "_auto_gate_context", lambda *args: seen.append(args))
    auto_gate.maybe_auto_gate(
        type("Model", (), {"unet_name": "m"})(), {"kind": "ksampler", "steps": 4},
        {"samples": torch.zeros(1)}, 1.0, 4)
    assert [len(args) for args in seen] == [4]


class _Store:
    def __init__(self):
        self.current = self.uncond = None


def test_the_worker_cycle_swaps_and_reports_the_slot_it_was_given(monkeypatch):
    worker = type("Worker", (), {})()
    worker._setup_key, worker.rank, worker.world, worker._setup_generation = ("s",), 1, 2, 4
    worker._inject_for_topology = None
    worker.store = _Store()
    worker.store.lora_low_rss = True
    resident = type("Resident", (), {"family": "ideogram4", "slab": None,
                                     "artifact_identity": None})()
    slots = []

    def ensure(_worker, _unet, _options, stack, *, slot, on_base_loaded):
        slots.append(slot)
        setattr(worker.store, "uncond" if slot == "uncond" else "current", resident)
        return None, "load" if len(slots) == 1 else "hot-swap"

    monkeypatch.setattr(gate_cycle.store_fsdp, "ensure", ensure)
    report = gate_cycle.run(worker, "uncond.safetensors", {},
                            [{"name": "l", "strength": 1.0}], None, slot="uncond")
    assert slots == ["uncond"] * 3
    assert report["conclusive"] and report["family"] == "ideogram4"
    assert worker.store.current is None
    with pytest.raises(ValueError, match="cond or uncond"):
        gate_cycle.run(worker, "u", {}, [], None, slot="both")


def test_the_dual_row_identity_is_stable_and_apart_from_the_single_one():
    cond = {"unet_name": "c.safetensors", "options": {"a": 1},
            "loras": [{"name": "x", "strength": 1.0}]}
    uncond = {"unet_name": "u.safetensors", "options": {}, "loras": []}
    key = dual_combo_key(cond, uncond)
    assert key == dual_combo_key({**cond, "loras": [{"name": "x", "strength": 0.2}]}, uncond)
    assert key != dual_combo_key(uncond, cond)
    assert key != ledger_mod.combo_key("c.safetensors", {"a": 1}, ["x"])
    with pytest.raises(RuntimeError, match="different ComfyUI commits"):
        dual_identity_summary([{"comfy": "a", "artifacts": []}, {"comfy": "b", "artifacts": []}])
    assert WORLD == 2


def test_a_runtime_mismatch_refuses_a_dual_grant_instead_of_running_stock(monkeypatch, tmp_path):
    """Two torch builds hold no Gate authority, for two models as for one (worker_runtime.py)."""
    from dgx_monarch.worker_runtime import WorkerRuntimeMismatch

    graph = doc(IDEOGRAM)
    handle, topology, _dispatched = mesh_rig(monkeypatch, tmp_path, no_material_rows(), [])
    model = graph_model(graph)
    uncond = uncond_model(graph, model).request_dict()

    def mismatch(*_args, **_kwargs):
        raise WorkerRuntimeMismatch("the head runs one torch and the sibling another")

    monkeypatch.setattr(gate_identity, "gate_capability_context", mismatch)
    with pytest.raises(WorkerRuntimeMismatch):
        _authorize(model, handle, uncond, topology)


def test_an_unproven_dual_ceremony_quarantines_the_pair_not_its_conditional_model(
    monkeypatch, tmp_path, caplog,
):
    """An aborted proof touches only its own combination; a dual proof's is the pair."""
    import logging

    from dgx_monarch.nodes import gate_quarantine_scope

    gate_quarantine_scope.reset_quarantine_scope()
    graph = doc(IDEOGRAM)
    latent = torch.zeros(1, 4, 8, 8)
    fell_back = cycle_rows(conclusive=False, family="ideogram4", slab_active=False,
                           certificate=None, reason="swaps fell back to reload",
                           transitions={"load": "load", "nudge": "load", "back": "load"})
    _handle, _topology, dispatched = mesh_rig(
        monkeypatch, tmp_path, no_material_rows(), [latent.clone() for _ in range(4)],
        uncond_rows=fell_back)
    model = graph_model(graph)
    uncond = uncond_model(graph, model, loras=[("negative-style.safetensors", 0.5)])
    dual_key = dual_combo_key(model.request_dict(), uncond.request_dict())

    with caplog.at_level(logging.ERROR):
        queue(graph, model, uncond)
    assert rows(tmp_path, REPORTS)[-1]["verdict"] == "INCONCLUSIVE"
    assert model.mesh.worker_args["slab_weights"] is False  # the pair's quarantine
    assert any(f"(combination {dual_key})" in record.getMessage()
               for record in caplog.records if "could not complete" in record.getMessage())

    queue(graph, model)  # the conditional model alone, through the same Init node
    assert "slab_weights" not in dispatched[-1]["worker_args"]
    assert "lora_low_rss" not in dispatched[-1]["worker_args"]
    gate_quarantine_scope.reset_quarantine_scope()


@pytest.mark.parametrize("cond", ["fell back", "swapped"])
def test_the_conditional_cycle_is_classified_before_the_unconditional_call(
    monkeypatch, tmp_path, cond,
):
    """A lost Worker in the unconditional slot's cycle meets the conditional slot's
    report already in hand: swaps that fell back to reload count against the pair,
    so the retest stands and the levers go off; swaps that held withdraw it."""
    import json

    from dgx_monarch import worker_loss
    from dgx_monarch.nodes import gate_quarantine_scope, gate_retest

    gate_quarantine_scope.reset_quarantine_scope()
    gate_retest.reset_fleet_aborts()
    graph = doc(IDEOGRAM)
    latent = torch.zeros(1, 4, 8, 8)
    cond_rows = swapped_rows("ideogram4") if cond == "swapped" else cycle_rows(
        conclusive=False, family="ideogram4", slab_active=False, certificate=None,
        reason="swaps fell back to reload",
        transitions={"load": "load", "nudge": "load", "back": "load"})
    handle, _topology, _dispatched = mesh_rig(
        monkeypatch, tmp_path, cond_rows, [latent.clone() for _ in range(4)])
    inner = handle.call_all

    def call_all(method, *args, **kwargs):
        if method == "gate_swap_cycle" and kwargs.get("slot") == "uncond":
            raise worker_loss.WorkerLostError("The driver lost contact with the sibling.")
        return inner(method, *args, **kwargs)

    handle.call_all = call_all
    model = graph_model(graph, loras=[("style.safetensors", 0.5)])
    uncond = uncond_model(graph, model)
    try:
        queue(graph, model, uncond)
        with open(ledger_mod.GateLedger(str(tmp_path)).path, encoding="utf-8") as ledger:
            verdicts = [json.loads(line)["verdict"] for line in ledger]
        assert verdicts == (["RETESTING"] if cond == "fell back" else ["RETESTING", "WITHDRAWN"])
        assert (model.mesh.worker_args.get("slab_weights") is False) == (cond == "fell back")
    finally:
        gate_quarantine_scope.reset_quarantine_scope()
        gate_retest.reset_fleet_aborts()


class _FoldHandle:
    """A world-2 fleet whose every swap cycle answers ``rows`` and records the call."""

    world, setup_generation = 2, 3

    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def call_all(self, method, *args, **kwargs):
        self.calls.append((method, args, kwargs))
        return copy.deepcopy(self.rows)


def _slot_rows(**fields) -> list[dict]:
    return [{"rank": rank, "world": 2, "setup_generation": 3, "family": "ideogram4",
             "slab_active": False, "conclusive": True, **fields} for rank in range(2)]


def _fold(uncond_rows, *, cond_rows=None, uncond_loras=(("style.safetensors", 0.5),)):
    from dgx_monarch.nodes import gate_dual

    handle = _FoldHandle(uncond_rows)
    request = {"uncond_model": {"unet_name": "u.safetensors", "options": {}, "loras": [
        {"name": name, "strength": strength} for name, strength in uncond_loras]}}
    folded = gate_dual.fold_uncond_cycle(
        handle, cond_rows if cond_rows is not None else _slot_rows(), request,
        {"artifact_sets": [{}, {"digest": "u"}]}, None)
    return folded, handle


@pytest.mark.parametrize("field", ["conclusive", "slab_active"])
@pytest.mark.parametrize("words", ["false", "true", 1], ids=["'false'", "'true'", "1"])
def test_one_rank_that_reports_in_words_beside_valid_ranks_is_not_evidence(field, words):
    """A valid proof on every other rank does not carry one malformed row: each
    rank's field must be a real True, and a truthy stand-in on one rank leaves
    the proof not conclusive, or the slab path not proven active."""
    from types import SimpleNamespace

    from dgx_monarch.nodes import slab_proof

    handle = SimpleNamespace(world=2, setup_generation=3)
    valid = _slot_rows(slab_active=True)
    state = slab_proof._cycle_state(valid, handle)
    assert state[1:3] == (True, True) and state[4] is True  # the control: a valid proof
    malformed = [dict(valid[0]), {**valid[1], field: words}]
    _cycle, complete, conclusive, _reasons, active, any_active, _family = (
        slab_proof._cycle_state(malformed, handle))
    assert complete
    assert conclusive is (field != "conclusive")
    assert active is (field != "slab_active")
    assert any_active is True  # the valid rank still reports slab, so the ranks disagree


def test_a_swap_cycle_that_says_false_in_words_earns_no_pass(monkeypatch, tmp_path):
    """Through the ceremony: the text "false" where the Worker reports a
    conclusive swap is not a conclusive swap, so no PASS row is written."""
    from gate_orchestration_helpers import _cross_mode_rig, _run

    rows = [{"conclusive": "false", "transitions": ["lazy"], "family": "unvouched",
             "slab_active": False}]
    _handle, ledger, model = _cross_mode_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1), torch.zeros(1)],
        {"lora_low_rss": True, "slab_weights": False}, rows)
    result = _run(model)
    assert result["verdict"] != "PASS"
    assert not [record for record in ledger.records if "PASS" in record]

    control = [{**rows[0], "conclusive": True}]
    _handle, ledger, model = _cross_mode_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1), torch.zeros(1)],
        {"lora_low_rss": True, "slab_weights": False}, control)
    assert _run(model)["verdict"] == "PASS"


@pytest.mark.parametrize("field", ["conclusive", "slab_active", "no_material"])
def test_a_worker_report_that_says_true_in_words_is_not_true(field):
    """Only a real True counts as Worker evidence; the text "false" is not one."""
    from types import SimpleNamespace

    from dgx_monarch.nodes import gate_inconclusive, slab_proof

    handle = SimpleNamespace(world=2, setup_generation=3)
    words = _slot_rows(**{"slab_active": True, "no_material": True, field: "false"})
    _cycle, complete, conclusive, _reasons, active, _any, _family = slab_proof._cycle_state(
        words, handle)
    assert complete
    if field == "conclusive":
        assert conclusive is False
    if field == "slab_active":
        assert active is False
    if field == "no_material":
        proof = SimpleNamespace(cycle=words, complete=True, family="ideogram4")
        assert gate_inconclusive.cycle_had_nothing_to_swap(proof) is False
    if field == "conclusive":  # the dual fold reads both slots the same way
        folded, _handle = _fold(_slot_rows(), cond_rows=words)
        assert all(row["conclusive"] is False for row in folded)
        folded, _handle = _fold(words)
        assert all(row["conclusive"] is False for row in folded)


@pytest.mark.parametrize("uncond_rows", [
    "not a list",
    _slot_rows()[:1],
    [{**_slot_rows()[0]}, {**_slot_rows()[0]}],  # rank 0 twice, rank 1 missing
    _slot_rows(world=4),
    _slot_rows(setup_generation=2),
], ids=["not-a-list", "one-rank", "duplicate-rank", "wrong-world", "old-generation"])
def test_an_unconditional_report_that_does_not_cover_the_fleet_proves_nothing(uncond_rows):
    folded, _handle = _fold(uncond_rows)
    assert len(folded) == 2
    assert all(row["conclusive"] is False and row.get("reason") for row in folded)


@pytest.mark.parametrize(("fields", "words"), [
    ({"family": "krea2"}, "family"),
    ({"slab_active": True}, "residency"),
])
def test_two_slots_that_report_another_family_or_residency_earn_no_dual_proof(fields, words):
    """One proof covers one family and one residency; a cross-family pair stays unproven."""
    folded, _handle = _fold(_slot_rows(**fields))
    assert all(row["conclusive"] is False and words in row["reason"] for row in folded)
    folded, _handle = _fold(_slot_rows())  # the same family and residency: the control
    assert all(row["conclusive"] is True for row in folded)


def test_an_unconditional_slot_with_no_stack_still_reports_its_family_and_residency():
    """Its report has nothing to swap, so it neither proves nor spoils the fold."""
    nothing = _slot_rows(conclusive=False, no_material=True,
                         reason="no lora stack: lazy swap is not applicable")
    folded, handle = _fold(nothing, uncond_loras=())
    ((method, args, kwargs),) = handle.calls
    assert (method, args[2], kwargs["slot"]) == ("gate_swap_cycle", [], "uncond")
    assert all(row["conclusive"] is True for row in folded)  # the cond slot's swaps stand
    folded, _handle = _fold(_slot_rows(conclusive=False, no_material=True, family="krea2"),
                            uncond_loras=())
    assert all(row["conclusive"] is False and "family" in row["reason"] for row in folded)
    both_empty, _handle = _fold(nothing, cond_rows=nothing, uncond_loras=())
    assert all(row["conclusive"] is False and row["no_material"] is True for row in both_empty)
