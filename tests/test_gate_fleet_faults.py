"""A fault of the Worker fleet during an identity ceremony is no verdict about the model.

It withdraws the ceremony's retest (one appended row the reader pairs with its
RETESTING row), gives every process verdict back as it was, and takes no
residency lever; a comparison that already counted against the model keeps
today's rule. The automatic path renders on the ledger as it stood, stops
checking a combination after two such faults in a row once its proof renders
began, and a fault before any proof render counts for nothing
(nodes/gate_retest.py, gate_ledger_withdrawal.py).
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch

import dgx_monarch.gate_ledger as ledger_mod
import dgx_monarch.nodes.gate as gate_mod
from dgx_monarch import restart_reattach, worker_loss
from dgx_monarch.delivery_faults import WorkerDeliveryError
from dgx_monarch.gate_runtime import runtime_build_identity
from dgx_monarch.mesh import MeshAttachError
from dgx_monarch.mesh_setup_state import (
    SetupCleanupOutcome,
    SetupCleanupState,
    TopologyTransitionError,
)
from dgx_monarch.nodes import auto_gate, common, gate_inconclusive, gate_process_state, gate_retest
from dgx_monarch.refusal import RefusalClass, refusal
from gate_orchestration_helpers import (  # noqa: F401  # autouse fixture import.
    _clear_process_gate_verdicts,
    _cross_mode_rig,
    _run,
)

SLAB_ON = {"lora_low_rss": True, "slab_weights": True}
LAZY = {"lora_low_rss": True, "slab_weights": False}


@pytest.fixture(autouse=True)
def _fresh_counts():
    gate_retest.reset_fleet_aborts()
    yield
    gate_retest.reset_fleet_aborts()


def _lost() -> Exception:
    return worker_loss.WorkerLostError("The driver lost contact with the head.")


def _denials() -> tuple[dict, dict]:
    return dict(gate_process_state._PROCESS_GATE_DENIALS), dict(common._AUTO_GATE_SESSION)


# 1. The closed list.

@pytest.mark.parametrize("fault", [
    _lost(),
    TopologyTransitionError(SetupCleanupState(
        1, SetupCleanupOutcome.IN_PROGRESS, "shutdown group teardown", 30.0)),
    MeshAttachError("the driver is still stopping the previous Worker fleet"),
    WorkerDeliveryError(refusal(RefusalClass.CAPACITY, "the loops restarted; queue again",
                                guard="cross_rank_capacity", waivable=False)),
])
def test_a_fault_of_the_fleet_is_read_by_its_type(fault):
    assert gate_retest.fleet_fault(fault)
    wrapped = RuntimeError("the proof render failed")
    wrapped.__cause__ = fault
    assert gate_retest.fleet_fault(wrapped)


@pytest.mark.parametrize("fault", [
    RuntimeError("the ceremony's own check failed"),
    ValueError("anything else"),
    KeyboardInterrupt(),
    RuntimeError(refusal(RefusalClass.PHYSICS, "a typed answer. Use another topology")),
])
def test_anything_the_list_cannot_place_keeps_todays_rule(fault):
    assert not gate_retest.fleet_fault(fault)


# 2. The explicit ceremony, at each place a fleet fault can land.

def _fault_at(monkeypatch, tmp_path, where, fault=_lost):
    renders = [torch.zeros(1), torch.zeros(1), torch.zeros(1)]
    worker_args = dict(SLAB_ON if where == "cross" else LAZY)
    cycle = None
    if where == "stock":
        renders[0] = fault()
    elif where == "swap":
        cycle = fault()
    elif where == "lineage":
        renders[1] = fault()
    elif where == "cross":
        renders[2] = fault()
    handle, ledger, model = _cross_mode_rig(
        monkeypatch, tmp_path, renders, worker_args, cycle_error=cycle)
    if where == "cross":
        original = handle.call_all

        def call_all(method, *args, **kwargs):
            if method == "gate_swap_cycle":
                handle.calls.append((method, args))
                return [{"rank": 0, "world": 1, "setup_generation": 4, "conclusive": True,
                         "transitions": ["lazy"], "family": "krea2", "slab_active": True}]
            return original(method, *args, **kwargs)

        handle.call_all = call_all
    if where == "post":
        def provenance(call, generation):
            if call == 2:
                raise _lost()
            return [{"rank": 0, "world": 1, "setup_generation": generation,
                     "source_manifest_sha256": handle.provenance_source,
                     "runtime": runtime_build_identity()}]

        handle.provenance_response = provenance
    return handle, ledger, model, worker_args


@pytest.mark.parametrize("where", ["stock", "swap", "lineage", "cross", "post"])
def test_a_fleet_fault_in_any_leg_withdraws_the_retest_and_takes_no_lever(
        monkeypatch, tmp_path, where):
    _handle, ledger, model, worker_args = _fault_at(monkeypatch, tmp_path, where)
    asked = dict(worker_args)
    before = _denials()

    with pytest.raises(worker_loss.WorkerLostError) as raised:
        _run(model)

    assert gate_retest.recorded_nothing(raised.value)
    (retest,) = ledger.retests
    assert [withdrawal[4] for withdrawal in ledger.withdrawals] == [retest[4]["retest_id"]]
    assert ledger.records == []  # no verdict row of any kind
    assert model.mesh.worker_args == asked  # no lever
    assert _denials() == before  # every process verdict as it was
    tokens = [token for token, count in gate_retest._FLEET_ABORTS.items() if count]
    assert len(tokens) == 1  # a proof leg had reached the fleet, so it counts once


def test_the_count_lands_on_the_token_the_automatic_path_reads_and_a_pass_clears_it(
        monkeypatch, tmp_path):
    """Through the real ceremony: the retest also denies the Fleet context, yet
    the count lands on the ceremony's own token, which the automatic path reads
    (it takes a verdict only when the result's token equals its own)."""
    _handle, ledger, model, _worker_args = _fault_at(monkeypatch, tmp_path, "lineage")
    with pytest.raises(worker_loss.WorkerLostError):
        _run(model)
    (retest,) = ledger.retests
    assert len(retest[3]) >= 2  # the ceremony's own context, then the Fleet context
    counted = [token for token, count in gate_retest._FLEET_ABORTS.items() if count]

    _handle, _ledger, model = _cross_mode_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1), torch.zeros(1)], dict(LAZY))
    result = _run(model)
    assert result["verdict"] == "PASS"
    assert counted == [tuple(result["_gate_token"])]
    assert gate_retest.fleet_aborts(tuple(result["_gate_token"])) == 0  # the PASS cleared it


def test_a_fault_before_any_proof_leg_withdraws_and_counts_for_nothing(monkeypatch, tmp_path):
    handle, ledger, model = _cross_mode_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1)], dict(LAZY))

    def provenance(_call, _generation):
        raise _lost()

    handle.provenance_response = provenance
    with pytest.raises(worker_loss.WorkerLostError):
        _run(model)

    assert len(ledger.withdrawals) == 1 and ledger.records == []
    assert model.mesh.worker_args == LAZY
    assert gate_retest._FLEET_ABORTS == {}


def test_proof_renders_that_already_differ_keep_todays_rule(monkeypatch, tmp_path):
    """A comparison that counted against the model stands, whatever fault follows it."""
    _handle, ledger, model, _worker_args = _fault_at(monkeypatch, tmp_path, "post")
    queue = iter([torch.zeros(1), torch.ones(1)])
    monkeypatch.setattr(gate_mod, "run_render",
                        lambda *_args, **_kwargs: {"samples": next(queue)})

    with pytest.raises(worker_loss.WorkerLostError) as raised:
        _run(model)

    assert not gate_retest.recorded_nothing(raised.value)
    assert ledger.withdrawals == []
    assert model.mesh.worker_args == {"lora_low_rss": False, "slab_weights": False}


def test_swap_evidence_against_the_model_keeps_todays_rule(monkeypatch, tmp_path):
    _handle, ledger, model = _cross_mode_rig(
        monkeypatch, tmp_path, [torch.zeros(1), _lost()], dict(LAZY),
        [{"conclusive": False, "transitions": ["reload"], "family": "unvouched",
          "slab_active": False, "reason": "swaps fell back to reload"}])

    with pytest.raises(worker_loss.WorkerLostError):
        _run(model)

    assert ledger.withdrawals == []
    assert model.mesh.worker_args == {"lora_low_rss": False, "slab_weights": False}


def _slab_rig(monkeypatch, tmp_path, renders, *, cycles=None, fault_on=None):
    """Slab on, krea2 vouched; ``cycles`` answers each swap cycle in turn, and
    ``fault_on`` names the call (method, its n-th time) a lost Worker stops."""
    handle, ledger, model = _cross_mode_rig(monkeypatch, tmp_path, renders, dict(SLAB_ON))
    original, seen = handle.call_all, {}
    slab_rows = [{"rank": 0, "world": 1, "setup_generation": 4, "conclusive": True,
                  "transitions": ["lazy"], "family": "krea2", "slab_active": True}]
    answers = iter(cycles or [])

    def call_all(method, *args, **kwargs):
        seen[method] = seen.get(method, 0) + 1
        if (method, seen[method]) == fault_on:
            raise _lost()
        if method == "gate_swap_cycle":
            handle.calls.append((method, args))
            return next(answers, slab_rows)
        return original(method, *args, **kwargs)

    handle.call_all = call_all
    return handle, ledger, model


@pytest.mark.parametrize("reference", ["differs", "equal"])
def test_a_stock_reference_in_hand_is_compared_before_a_restore_fault(
        monkeypatch, tmp_path, reference):
    """The stock reference render returns inside the temporary stock policy; the
    policy's restore then meets a lost Worker. A reference that already differs
    from the slab render counts against the model: no withdrawal, levers off."""
    third = torch.ones(1) if reference == "differs" else torch.zeros(1)
    handle, ledger, model = _slab_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1), third],
        fault_on=("apply_worker_args", 2))

    with pytest.raises(worker_loss.WorkerLostError) as raised:
        _run(model)

    assert len([call for call in handle.calls if call[0] == "render"]) == 3  # it rendered
    if reference == "differs":
        assert ledger.withdrawals == [] and len(ledger.retests) == 1  # the denial stands
        assert not gate_retest.recorded_nothing(raised.value)
        assert model.mesh.worker_args == {"lora_low_rss": False, "slab_weights": False}
    else:
        assert len(ledger.withdrawals) == 1
        assert gate_retest.recorded_nothing(raised.value)
        assert model.mesh.worker_args == SLAB_ON


@pytest.mark.parametrize("retry", ["differs", "equal"])
def test_a_slab_retry_render_in_hand_is_compared_before_its_cycle_fault(
        monkeypatch, tmp_path, retry):
    """The first cycle shows slab not exercised, so the proof loads fresh and
    renders B again; the retry's swap cycle then meets a lost Worker. A retry
    render that differs from the first B counts against the model."""
    second = torch.ones(1) if retry == "differs" else torch.zeros(1)
    inactive = [{"rank": 0, "world": 1, "setup_generation": 4, "conclusive": True,
                 "transitions": ["lazy"], "family": "krea2", "slab_active": False}]
    handle, ledger, model = _slab_rig(
        monkeypatch, tmp_path, [torch.zeros(1), second, torch.zeros(1)],
        cycles=[inactive], fault_on=("gate_swap_cycle", 2))

    with pytest.raises(worker_loss.WorkerLostError):
        _run(model)

    assert len([call for call in handle.calls if call[0] == "render"]) == 2
    assert len(ledger.withdrawals) == (0 if retry == "differs" else 1)
    assert model.mesh.worker_args == (
        {"lora_low_rss": False, "slab_weights": False} if retry == "differs" else SLAB_ON)


def test_an_inconclusive_swap_cycle_in_hand_counts_before_a_later_fault(monkeypatch, tmp_path):
    """Swaps that fell back to reload are evidence, whichever call fails after them."""
    fell_back = [{"rank": 0, "world": 1, "setup_generation": 4, "conclusive": False,
                  "transitions": ["reload"], "family": "krea2", "slab_active": False,
                  "reason": "swaps fell back to reload"}]
    _handle, ledger, model = _slab_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1), torch.zeros(1)],
        cycles=[fell_back], fault_on=("unload", 2))  # the slab retry's fresh load

    with pytest.raises(worker_loss.WorkerLostError):
        _run(model)

    assert ledger.withdrawals == []
    assert model.mesh.worker_args == {"lora_low_rss": False, "slab_weights": False}


@pytest.mark.parametrize("recorded", [True, False], ids=["loss recorded", "nothing recorded"])
@pytest.mark.parametrize("where", ["after B", "at the cross leg's apply"])
def test_a_fleet_the_fault_hook_marked_defunct_withdraws_through_the_real_guards(
        monkeypatch, tmp_path, where, recorded):
    """The fault hook marks a lost fleet defunct at once, so the ceremony's next
    call meets the driver's own guard, not the fault: dispatch refuses in
    mesh_setup.require_endpoint, a policy apply in mesh_setup_transition's
    _refuse_defunct. Both refuse typed, from the loss the handle recorded, so the
    retest is withdrawn, no lever moves and no verdict row is written."""
    from dgx_monarch import mesh_setup, mesh_setup_transition
    from dgx_monarch.fault_cleanup import FleetLostError
    from dgx_monarch.mesh_setup_state import DefunctFleetError

    renders = [torch.zeros(1), torch.zeros(1), torch.zeros(1)]
    asked = dict(LAZY if where == "after B" else SLAB_ON)
    handle, ledger, model = _cross_mode_rig(monkeypatch, tmp_path, renders, dict(asked))
    original = handle.call_all

    def lose_a_rank():
        handle.defunct = True
        if recorded:  # the hook records the loss; a retire by a stop records none
            handle._supervision_death_report = "{'MeshFailure'} rank 1 on the sibling exited"

    def call_all(method, *args, **kwargs):
        if where == "after B" and method == "gate_swap_cycle":
            lose_a_rank()
            mesh_setup.require_endpoint(handle, method)
        if where != "after B" and method == "gate_swap_cycle":
            handle.calls.append((method, args))
            return [{"rank": 0, "world": 1, "setup_generation": 4, "conclusive": True,
                     "transitions": ["lazy"], "family": "krea2", "slab_active": True}]
        if where != "after B" and method == "apply_worker_args":
            lose_a_rank()
            mesh_setup_transition._refuse_defunct(handle, "apply worker arguments")
        return original(method, *args, **kwargs)

    handle.call_all = call_all
    with pytest.raises(DefunctFleetError) as raised:
        _run(model)

    assert isinstance(raised.value.__cause__, FleetLostError) is recorded
    assert gate_retest.recorded_nothing(raised.value)
    (retest,) = ledger.retests
    assert [withdrawal[4] for withdrawal in ledger.withdrawals] == [retest[4]["retest_id"]]
    assert ledger.records == []  # no verdict row of any kind
    assert model.mesh.worker_args == asked


# Every driver guard on a call the ceremony makes (dispatch, policy apply, unload,
# status, provenance, the render's collection), by module and function name.
_CEREMONY_CALL_GUARDS = {
    "mesh_setup.py": ("require_endpoint", "require_not_dirty", "dispatch_endpoint",
                      "_require_setup_token", "current_setup_token", "lifecycle_lock"),
    "mesh_setup_state.py": ("refuse_defunct",),
    "mesh_setup_transition.py": ("apply_worker_args", "_refuse_defunct",
                                 "temporary_worker_args", "ensure_setup"),
    "mesh_rpc.py": ("call_all", "call_all_bound", "read_values"),
    "mesh_session.py": ("bind", "require_mutation_authority", "activate", "track"),
    "mesh.py": ("ensure_live", "_await_or_evict", "call_all"),
    "mesh_lease.py": ("collect_with_liveness",),
    "rank_failure.py": ("raise_if_unanswered",),
    "restart_reattach.py": ("refuse_if_restarted", "refuse_undelivered", "_refuse"),
    "restart_pinned.py": ("refuse_pinned",),
}
_BUILTIN_RAISES = {"RuntimeError", "ValueError", "TimeoutError", "OSError", "Exception"}
_LOSS_WORDS = ("defunct", "retired", "replaced", "torn down", "lost")


def test_every_type_the_ceremonys_call_guards_raise_is_classified():
    """A driver change that raises a new type from a guard on a call the ceremony
    makes, or a plain error that names a lost fleet, must not reach the ceremony
    unread: each raised type is either a fault of the fleet (the closed list) or
    in NOT_FLEET_FAULTS with its reason, and no plain error names a loss."""
    import ast
    from pathlib import Path

    source_root = Path(gate_retest.__file__).resolve().parents[1]
    fleet = {kind.__name__ for kind in gate_retest._fleet_types()}
    unread, worded, missing = [], [], []
    for module, functions in _CEREMONY_CALL_GUARDS.items():
        text = (source_root / module).read_text()
        found = {node.name: node for node in ast.walk(ast.parse(text))
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for function in functions:
            if function not in found:
                missing.append(f"{module}:{function}")
                continue
            built = {}  # a variable the function binds to a new error: refused = SomeError(...)
            for node in ast.walk(found[function]):
                if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                        and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
                    made = node.value.func
                    built[node.targets[0].id] = getattr(made, "attr", None) or getattr(made, "id", None)
            for node in ast.walk(found[function]):
                if not isinstance(node, ast.Raise) or node.exc is None:
                    continue
                target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
                name = getattr(target, "attr", None) or getattr(target, "id", None)
                name = built.get(name, name) if isinstance(target, ast.Name) else name
                if name is None or name[:1].islower():
                    continue  # a re-raise of a caught or chosen error keeps its own type
                if name not in fleet and name not in gate_retest.NOT_FLEET_FAULTS:
                    unread.append(f"{module}:{function} raises {name}")
                words = " ".join(str(part.value).lower() for part in ast.walk(node)
                                 if isinstance(part, ast.Constant) and isinstance(part.value, str))
                if name in _BUILTIN_RAISES and any(word in words for word in _LOSS_WORDS):
                    worded.append(f"{module}:{function} raises a plain {name} naming a loss")
    assert not missing, f"a guard moved or was renamed; follow it here: {missing}"
    assert not unread, f"classify each in gate_retest (closed list or NOT_FLEET_FAULTS): {unread}"
    assert not worded, f"a loss needs a typed refusal the classifier reads: {worded}"


def test_a_real_ledger_reads_every_context_as_before_the_ceremony(monkeypatch, tmp_path):
    """As measured on the pair: a PASS another preset's ceremony earned on the
    shared Fleet context survives a ceremony a killed actor cut short."""
    _handle, _ledger, model, _worker_args = _fault_at(monkeypatch, tmp_path, "lineage")
    ledger = ledger_mod.GateLedger(str(tmp_path))
    monkeypatch.setattr(gate_mod, "GateLedger", lambda _directory: ledger)
    fleet = gate_mod.fleet_residency_capability_context(model, model.mesh.handle)
    artifacts = ledger_mod.artifact_set_signature(["model-sig", "lora-sig-0"])
    ceremony_key = gate_mod._gate_identity.capture(model)[1]
    ledger.record(ceremony_key, artifacts, "known", "PASS", {}, fleet)
    assert ledger.lookup(ceremony_key, artifacts, "known", fleet) == "pass"

    with pytest.raises(worker_loss.WorkerLostError):
        _run(model)

    assert ledger.lookup(ceremony_key, artifacts, "known", fleet) == "pass"
    assert [entry["verdict"] for entry in ledger.entries()] == ["PASS"]
    import json

    with open(ledger.path, encoding="utf-8") as handle:
        written = [json.loads(line) for line in handle]
    assert [row["verdict"] for row in written] == ["PASS", "RETESTING", "WITHDRAWN"]
    assert ledger._context_value(fleet) in written[1]["blocked_contexts"]  # it had been denied


# 3. The automatic path.

def _auto(monkeypatch, *, raises=None, context_raises=None, token=("auto-token",)):
    calls = []
    monkeypatch.setattr(gate_process_state, "_AUTO_GATE_ACTIVE", SimpleNamespace(on=False))
    monkeypatch.setattr(gate_process_state, "_AUTO_GATE_RUNNING", set())

    def context(*_args):
        if context_raises is not None:
            raise context_raises
        return "unknown", token

    def ceremony(*_args, **_kwargs):
        calls.append(1)
        exc = raises() if callable(raises) else raises
        gate_retest.Retest({}).withdraw(exc, origin="auto_first_use", run_id="", model="m")
        gate_retest._FLEET_ABORTS[token] = gate_retest._FLEET_ABORTS.get(token, 0) + 1
        raise exc

    monkeypatch.setattr(common, "_auto_gate_context", context)
    monkeypatch.setattr(gate_mod, "run_identity_ceremony", ceremony)
    model = SimpleNamespace(unet_name="m.safetensors", options={}, loras=(),
                            mesh=SimpleNamespace(worker_args=dict(SLAB_ON)))
    request = {"kind": "ksampler", "noise_seed": 1, "steps": 4, "cfg": 1.0}
    return model, request, calls, token


def test_the_automatic_path_renders_on_the_ledger_and_takes_no_lever(monkeypatch, caplog):
    model, request, calls, _token = _auto(monkeypatch, raises=_lost)
    with caplog.at_level(logging.ERROR):
        verdict = common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
    assert verdict == gate_inconclusive.FLEET_FAULT_DISPATCH_VERDICT
    assert verdict in gate_inconclusive.NO_QUARANTINE_VERDICTS
    assert calls == [1]
    assert model.mesh.worker_args == SLAB_ON
    assert not any("forcing stock residency" in record.getMessage()
                   for record in caplog.records)


def test_a_render_refused_at_attach_costs_the_graph_nothing(monkeypatch):
    """As measured on the pair: every render refused while the driver stopped a
    lost fleet also turned both levers off for the session."""
    model, request, calls, token = _auto(
        monkeypatch, context_raises=MeshAttachError(
            "the cached mesh cannot be used yet: the driver is still stopping the "
            "previous Worker fleet"))
    verdict = common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
    assert verdict == gate_inconclusive.FLEET_FAULT_DISPATCH_VERDICT
    assert calls == [] and model.mesh.worker_args == SLAB_ON
    assert gate_retest.fleet_aborts(token) == 0


def test_two_fleet_faults_in_a_row_stop_the_automatic_check_for_the_session(
        monkeypatch, caplog):
    model, request, calls, token = _auto(monkeypatch, raises=_lost)
    for _ in range(gate_retest.FLEET_ABORT_LIMIT):
        common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
    with caplog.at_level(logging.WARNING):
        verdict = common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
    assert calls == [1, 1]  # no third ceremony
    assert verdict == gate_inconclusive.FLEET_FAULT_DISPATCH_VERDICT
    assert model.mesh.worker_args == SLAB_ON  # stock comes from authorization, per dispatch
    assert any("Identity Gate node" in record.getMessage() for record in caplog.records)
    gate_retest.clear_fleet_aborts([token])  # a completed ceremony
    common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
    assert calls == [1, 1, 1]


def test_under_fsdp_each_fault_answers_itself_and_the_cap_refuses_class_p(monkeypatch):
    """FSDP has no stock residency to fall back to: each fault answers the render
    in its own words, and after two in a row the render refuses class P with the
    alternatives, never stock."""
    from dgx_monarch.nodes.gate_abort import FSDP_UNPROVEN_ALTERNATIVES
    from dgx_monarch.nodes.gate_fsdp import FsdpGateProofError

    model, request, calls, _token = _auto(monkeypatch, raises=_lost)
    model.mesh.topology_preset = "uly2+fsdp"
    monkeypatch.setattr(auto_gate, "token_resolves_fsdp", lambda _token: True)
    for _ in range(gate_retest.FLEET_ABORT_LIMIT):
        with pytest.raises(worker_loss.WorkerLostError):
            common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
    with pytest.raises(FsdpGateProofError) as raised:
        common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
    assert calls == [1, 1]  # no third ceremony
    text = str(raised.value)
    assert text.startswith("[dgxm:P") and "2 times in a row" in text
    assert "m.safetensors on topology uly2+fsdp" in text
    assert FSDP_UNPROVEN_ALTERNATIVES in text
    assert model.mesh.worker_args == SLAB_ON


def _supervision_error():
    # torchmonarch is a runtime dependency (test_absorb_fire.py imports this too).
    from monarch._rust_bindings.monarch_hyperactor.supervision import SupervisionError

    return SupervisionError("Actor dgxm_worker-a1b2 failed: the process exited.")


@pytest.mark.parametrize("fault", [
    _lost,
    _supervision_error,
    lambda: TopologyTransitionError(SetupCleanupState(
        4, SetupCleanupOutcome.IN_PROGRESS, "shutdown group teardown", 30.0)),
], ids=["WorkerLostError", "SupervisionError", "TopologyTransitionError"])
def test_under_fsdp_a_fault_keeps_its_type_and_tells_the_user_what_the_check_did(
        monkeypatch, fault):
    """A fleet fault is a fault, not a refusal: its type stays (the lost-Worker
    cleanup keys on it), and the text the user reads carries, beside the fault's
    own sentence, one Gate sentence naming the model and the preset."""
    original = fault()
    own_words = str(original)
    model, request, _calls, _token = _auto(monkeypatch, raises=lambda: original)
    model.mesh.topology_preset = "uly2+fsdp"
    monkeypatch.setattr(auto_gate, "token_resolves_fsdp", lambda _token: True)

    with pytest.raises(type(original)) as raised:
        common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)

    assert type(raised.value) is type(original)
    text = str(raised.value)
    assert own_words in text
    assert ("The identity check of m.safetensors on topology uly2+fsdp was cut short by "
            "this fault of the Worker fleet: it recorded no verdict and changed no setting, "
            "and it runs again on the next render.") in text


def test_under_comfy_managed_the_cap_refuses_class_p_and_names_the_ways_out(
        monkeypatch, caplog):
    """Comfy-managed residency has no stock to fall back to either: after the cap
    the driver refuses class P itself, naming the context, the Identity Gate node
    and the comfy_managed widget, where the Worker's refusal would send the user
    back to an automatic check that no longer runs."""
    import json

    from dgx_monarch.residency_mode import ComfyManagedResidencyError

    token = ("k", "a", "c", json.dumps({"topology_preset": "uly2",
                                         "worker_args": {"comfy_managed": True}}))
    model, request, calls, _token = _auto(monkeypatch, raises=_lost, token=token)
    model.mesh.topology_preset = "uly2"
    for _ in range(gate_retest.FLEET_ABORT_LIMIT):
        common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
    with caplog.at_level(logging.WARNING), pytest.raises(ComfyManagedResidencyError) as raised:
        common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)

    assert calls == [1, 1]
    text = str(raised.value)
    assert text.startswith("[dgxm:P") and "m.safetensors on topology uly2" in text
    assert "Identity Gate node" in text and "comfy_managed widget" in text
    assert "first_use" not in text  # no way back to the automatic check
    assert any("refuses its renders, since comfy-managed residency" in record.getMessage()
               for record in caplog.records)


def test_every_fsdp_denial_names_the_model_and_the_preset():
    """The refusal says what was denied, where, and what to do next."""
    from dgx_monarch.nodes.gate_abort import FSDP_UNPROVEN_ALTERNATIVES
    from dgx_monarch.nodes.gate_fsdp import FsdpGateProofError

    model = SimpleNamespace(unet_name="m.safetensors",
                            mesh=SimpleNamespace(topology_preset="uly2+fsdp"))
    texts = []
    for source in auto_gate._FSDP_DENIAL_REASONS:
        with pytest.raises(FsdpGateProofError) as raised:
            auto_gate._deny_automatic_fsdp(source, "INCONCLUSIVE", model)
        texts.append(str(raised.value))
    token = ("waited-token",)
    retest = gate_retest.Retest({})
    retest.tokens = [token]
    retest.withdraw(_lost(), origin="auto_first_use", run_id="", model="m")
    with pytest.raises(FsdpGateProofError) as waited:
        gate_retest.waited_on_withdrawal(token, fsdp=True, model=model)
    texts.append(str(waited.value))
    for text in texts:
        assert "m.safetensors on topology uly2+fsdp" in text, text
        assert FSDP_UNPROVEN_ALTERNATIVES in text and text.startswith("[dgxm:P")


def _once_a_render_waits(monkeypatch, end_the_claim):
    """The thread of another render's check: it ends its claim once a render waits for it."""
    import threading

    waiting = threading.Event()
    condition = gate_process_state._AUTO_GATE_CONDITION
    wait_for = condition.wait_for

    def noted(*args, **kwargs):
        waiting.set()
        return wait_for(*args, **kwargs)

    monkeypatch.setattr(condition, "wait_for", noted, raising=False)
    thread = threading.Thread(target=lambda: (waiting.wait(10), end_the_claim()))
    thread.start()
    return thread


@pytest.mark.parametrize(("withdrew", "fsdp"), [(True, False), (False, False), (True, True)])
def test_a_render_that_waited_for_a_withdrawn_check_follows_the_ledger(
        monkeypatch, withdrew, fsdp):
    """A render that waited on another thread's check reads that the check
    withdrew: it follows the ledger, or under FSDP refuses class P; a check
    that ended without a verdict for another cause keeps today's ERROR."""
    from dgx_monarch.nodes.gate_fsdp import FsdpGateProofError

    model, request, calls, token = _auto(monkeypatch)
    monkeypatch.setattr(auto_gate, "token_requires_fsdp_proof", lambda _token: fsdp)
    monkeypatch.setattr(gate_process_state, "_AUTO_GATE_WAIT_S", 5.0)
    gate_process_state._AUTO_GATE_RUNNING.add(token)

    def owner():
        retest = gate_retest.Retest({})
        retest.tokens = [token]
        if withdrew:
            retest.withdraw(_lost(), origin="auto_first_use", run_id="", model="m")
        with gate_process_state._AUTO_GATE_CONDITION:
            gate_process_state._AUTO_GATE_RUNNING.discard(token)
            gate_process_state._AUTO_GATE_CONDITION.notify_all()

    check = _once_a_render_waits(monkeypatch, owner)
    try:
        if fsdp:
            with pytest.raises(FsdpGateProofError) as raised:
                common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
            assert str(raised.value).startswith("[dgxm:P") and "waited for" in str(raised.value)
        else:
            verdict = common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
            assert verdict == (gate_inconclusive.FLEET_FAULT_DISPATCH_VERDICT if withdrew else "ERROR")
    finally:
        check.join()
    assert calls == []  # the waiter runs no check of its own


def test_a_withdrawal_the_ledger_did_not_take_says_it_could_not_be_confirmed(caplog):
    class Ledger:
        def withdraw_retest(self, *_args):
            return False

    retest = gate_retest.Retest({})
    retest.opened, retest.where = True, (Ledger(), "k", "a", "c", [])
    with caplog.at_level(logging.ERROR):
        retest.withdraw(_lost(), origin="auto_first_use", run_id="", model="m")
    said = " ".join(record.getMessage() for record in caplog.records)
    assert "could not confirm its retest withdrawal" in said
    assert "denial stands" not in said and "its retest withdrawn" not in said


# 4. The Gate's first call after `dgxm restart`.

def test_the_gates_first_call_after_a_restart_answers_with_the_restart_refusal(
        monkeypatch, tmp_path):
    handle, ledger, model = _cross_mode_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1)], dict(LAZY))
    handle.config = SimpleNamespace(hosts=(SimpleNamespace(address="tcp://127.0.0.1:1"),))
    pinned = []

    def refuse_pinned(_handle, refused):
        pinned.append(refused)
        raise WorkerDeliveryError(refusal(
            RefusalClass.CAPACITY, "The Worker loops restarted; queue again",
            guard="cross_rank_capacity", waivable=False))

    def provenance(_call, _generation):
        raise _lost()

    monkeypatch.setattr(restart_reattach, "refuse_pinned", refuse_pinned)
    handle.provenance_response = provenance
    with pytest.raises(WorkerDeliveryError, match="queue again") as raised:
        _run(model)

    assert isinstance(pinned[0], WorkerDeliveryError)
    assert isinstance(pinned[0].__cause__, worker_loss.WorkerLostError)
    assert "[dgxm:C" in str(pinned[0])
    assert gate_retest.recorded_nothing(raised.value)
    assert len(ledger.withdrawals) == 1 and ledger.records == []
    assert model.mesh.worker_args == LAZY


def test_the_notice_says_nothing_was_recorded(monkeypatch):
    from dgx_monarch import first_render

    sent = []
    monkeypatch.setattr(first_render, "notice", lambda *args, **kwargs: sent.append(args))
    first_render.gate_finished(None, False, True)
    assert "recorded no verdict" in sent[0][1]
    assert "stay off" not in sent[0][1]


def test_the_count_lives_in_the_auto_gate_module_it_names():
    assert auto_gate._gate_retest is gate_retest


# 5. A Worker whose I/O thread is stalled: a fault of that host, not of the model.

def _stalled_endpoint_error():
    """A stalled I/O thread as the driver receives it: the Worker's own typed
    answer, made by a real read stuck past its limit, pickled as it is between
    the processes, inside Monarch's real ``ActorError``. The file identity a
    proof render checks on every rank (``mesh_rpc.verify_request_artifacts``)
    is the call that brings it to a ceremony."""
    import asyncio
    import pickle
    import threading

    from monarch.actor import ActorError

    from dgx_monarch.actor import worker_io

    release = threading.Event()

    async def ask():
        try:
            await worker_io.off_loop(SimpleNamespace(), lambda: release.wait(timeout=20),
                                     limit=worker_io.Limit("the artifact identity", 0.05))
        except worker_io.IoThreadStalled as inner:
            return pickle.loads(pickle.dumps(  # noqa: S301 - trusted round-trip
                ActorError(inner, "Actor call dgxm_worker.artifact_identity failed.")))
        finally:
            release.set()
        raise AssertionError("the stuck read answered")

    return asyncio.run(ask())


def _endpoint_error(inner):
    from monarch.actor import ActorError

    try:
        raise inner
    except Exception as raised:
        return ActorError(raised)


def test_a_stalled_io_thread_is_a_fleet_fault_read_through_the_endpoint_error():
    from dgx_monarch.actor.worker_io import IoThreadStalled

    stalled = _stalled_endpoint_error()
    assert type(stalled).__name__ == "ActorError"
    assert isinstance(stalled.exception, IoThreadStalled)
    assert stalled.__cause__ is None and stalled.__context__ is None
    assert gate_retest.fleet_fault(stalled)
    wrapped = RuntimeError("the proof render failed")
    wrapped.__cause__ = stalled
    assert gate_retest.fleet_fault(wrapped)
    assert gate_retest.fault_name(stalled) == "IoThreadStalled"
    assert gate_retest.fault_name(_lost()) == "WorkerLostError"


_CLOSED_LIST = {
    "WorkerDeliveryError", "WorkerLostError", "MeshAttachError", "TopologyTransitionError",
    "LifecycleBusyError", "StaleSetupGenerationError", "RetiredRenderHandleError",
    "PriorTeardownUnknownError", "DefunctFleetError", "FleetLostError", "SupervisionError",
    "FleetQuoteStalledError", "CudaContextPoisonedError", "IoThreadStalled",
}


def test_the_closed_list_is_exactly_the_types_design_names():
    """The list is closed: a type added to it, dropped from it or lost to a failed
    import changes what costs a model its verdict, so the code, this set and
    docs/DESIGN.md must say the same fourteen names."""
    import re
    from pathlib import Path

    types = gate_retest._fleet_types()
    assert {kind.__name__ for kind in types} == _CLOSED_LIST and len(types) == len(_CLOSED_LIST)
    design = (Path(__file__).resolve().parents[1] / "docs" / "DESIGN.md").read_text()
    listed = design.split("The whole list:", 1)[1].split("That last one", 1)[0]
    named = {name.rpartition(".")[2] for name in re.findall(r"`([A-Za-z_.]+)`", listed)}
    assert named == _CLOSED_LIST


@pytest.mark.parametrize(("blocked", "lost"), [
    ("dgx_monarch.actor.worker_io", "IoThreadStalled"),
    ("dgx_monarch.actor.failure", "CudaContextPoisonedError"),
    ("monarch._rust_bindings.monarch_hyperactor.supervision", "SupervisionError"),
])
def test_one_import_that_fails_never_drops_the_other_type(monkeypatch, blocked, lost):
    """The optional types are imported apart: with one of them unimportable
    the list loses that one alone."""
    import sys

    monkeypatch.setitem(sys.modules, blocked, None)  # the import now raises ImportError
    assert {kind.__name__ for kind in gate_retest._fleet_types()} == _CLOSED_LIST - {lost}


def test_a_bare_stalled_io_thread_and_one_behind_a_driver_error_are_fleet_faults():
    """Off the endpoint error too: the stall as the Worker raised it, and as the
    cause of an error the driver raised from it."""
    stall = _stalled_endpoint_error().exception
    assert type(stall).__name__ == "IoThreadStalled"
    assert gate_retest.fleet_fault(stall) and gate_retest.fault_name(stall) == "IoThreadStalled"
    try:
        raise RuntimeError("the driver could not go on") from stall
    except RuntimeError as behind:
        assert gate_retest.fleet_fault(behind)
    try:
        raise RuntimeError("the driver could not go on") from TimeoutError("a plain timeout")
    except RuntimeError as plain:
        assert not gate_retest.fleet_fault(plain)


def test_the_drivers_own_call_path_hands_the_stall_to_the_check_unchanged(monkeypatch):
    """The route on the pair: a proof render's dispatch asks every rank for its
    file identity, one rank's read is stuck, and Monarch raises the endpoint
    error from the await. The driver's real call path (the parity step, the
    collective call, its error handler, the box naming, the eviction
    classifier) must hand that error on as it is: still the stall by type, and
    the fleet not marked lost, since the actor answered."""
    import threading

    from monarch.actor import ActorError

    from dgx_monarch import mesh_safety, mesh_setup
    from dgx_monarch.actor import model_store
    from dgx_monarch.actor.worker_io import IoThreadStalled
    from dgx_monarch.mesh import MeshHandle

    stalled = _stalled_endpoint_error()

    class Future:
        @staticmethod
        def get(timeout=None):
            raise stalled

    handle = MeshHandle.__new__(MeshHandle)
    handle.lock = threading.RLock()
    handle.owns_hosts, handle.defunct, handle.teardown_complete = False, False, False
    handle.replacement_blocked, handle.config = None, None
    handle.world, handle.gpus_per_host, handle.setup_generation = 2, 1, 3
    handle.setup_key, handle.worker_args_key, handle.active_worker_args = ("setup",), (), {}
    asked = []
    handle.workers = SimpleNamespace(artifact_identity=SimpleNamespace(
        call=lambda *args, **_kwargs: asked.append(args) or Future()))
    monkeypatch.setattr(mesh_setup, "dispatch_endpoint",
                        lambda _handle, _name, send, setup_token=None: send())
    monkeypatch.setattr(model_store, "request_artifact_identity", lambda *_a: {})
    monkeypatch.setattr(mesh_safety, "assert_request_artifact_binding", lambda *_a: None)
    monkeypatch.setattr(mesh_safety, "assert_normal_render_residency_mode", lambda *_a: None)

    with pytest.raises(ActorError) as raised:
        handle._verify_request_artifacts({"model": {"unet_name": "m.safetensors"}})

    assert len(asked) == 1  # the collective identity call went out once
    assert raised.value is stalled and isinstance(raised.value.exception, IoThreadStalled)
    assert handle.defunct is False and handle.teardown_complete is False
    assert gate_retest.fleet_fault(raised.value)
    assert gate_retest.fault_name(raised.value) == "IoThreadStalled"
    assert "I/O thread did not answer the artifact identity" in str(raised.value.exception)


def _class_c_price_refusal():
    from dgx_monarch import capacity_agreement
    from dgx_monarch.actor.worker_io import stalled_words

    words = stalled_words({"held_by": "the artifact identity", "held_s": 31.0})
    try:
        capacity_agreement._refuse_unavailable(f"rank 1 on the sibling {words}")
    except capacity_agreement.FleetQuoteUnavailableError as refused:
        return refused


def _quote_refusal(*ranks, unmarked=False, world=None):
    """A load's price refused for a fleet of ``world`` (one a given rank unless said), as the driver's own
    ``capacity_agreement.decide`` raises it. Each rank is "priced" (it has room),
    "stalled" (the Worker's reply says a stuck read holds its I/O thread, read
    by the driver's own reply reader) or "late" (it did not answer in time).
    ``unmarked`` gives the same answers without the stall's mark: the refusal as
    it read before the stall had a type of its own."""
    from dataclasses import replace

    from dgx_monarch import capacity_agreement
    from dgx_monarch.actor.capacity_quote import RankPrice
    from dgx_monarch.capacity_fit import StockFit

    answers = []
    for rank, kind in enumerate(ranks):
        if kind == "stalled":
            answers.append(capacity_agreement._answer_from(rank, {
                "host": f"host{rank}", "rank": rank,
                "stalled": {"held_by": "the artifact identity", "held_s": 31.0}}, 0.01))
        elif kind == "late":
            answers.append(capacity_agreement.RankAnswer(rank, silent="did not answer in time"))
        else:
            row = RankPrice(verdict="fits", rung="stock_fits", priced=True,
                            measured=dict(StockFit(True, True, 19 << 30, 200 << 30).measured()),
                            would_load="fresh", checkpoint_bytes=0, slot="cond", reason="fits")
            answers.append(capacity_agreement.RankAnswer(rank, f"host{rank}", (row,)))
    if unmarked:
        answers = [replace(answer, stalled=False) for answer in answers]
    try:
        capacity_agreement.decide(answers, len(ranks) if world is None else world)
    except capacity_agreement.FleetQuoteUnavailableError as refused:
        return refused
    raise AssertionError("the price was not refused")


def _stalled_quote():
    return _quote_refusal("priced", "stalled")


@pytest.mark.parametrize("ranks", [("priced", "stalled"), ("stalled", "stalled")])
def test_a_price_refused_only_for_stalled_io_threads_is_a_fleet_fault_with_the_same_words(ranks):
    """Every dispatch of the pair asks the price before the file identity, and a
    held I/O thread answers "stalled" there at once, so a stuck read can stop a
    proof render at its price. The refusal is typed for the identity check and
    is otherwise the class C refusal it was: same family, same tag, same words."""
    from dgx_monarch import capacity_agreement
    from dgx_monarch.nodes.gate_abort import settled_refusal_tag
    from dgx_monarch.refusal import RefusalClass

    refused = _quote_refusal(*ranks)
    assert gate_retest.fleet_fault(refused) and gate_retest.fault_name(refused) == "IoThreadStalled"
    from dgx_monarch.capacity_quote_errors import FleetQuoteStalledError

    assert type(refused) is FleetQuoteStalledError
    assert isinstance(refused, capacity_agreement.FleetQuoteUnavailableError)
    assert capacity_agreement.FleetQuoteStalledError is FleetQuoteStalledError
    assert settled_refusal_tag(refused).refusal_class is RefusalClass.CAPACITY
    text = str(refused)
    assert text.startswith("[dgxm:C") and "has held its I/O thread for 31 s" in text
    plain = _quote_refusal(*ranks, unmarked=True)
    assert type(plain) is capacity_agreement.FleetQuoteUnavailableError
    assert str(plain) == text  # the words a user reads are the plain refusal's, whole
    assert gate_retest.told(refused, SimpleNamespace(unet_name="m.safetensors")) is refused
    assert str(refused) == text  # the Gate adds nothing to a typed refusal


@pytest.mark.parametrize("ranks", [
    ("stalled", "late"), ("late", "late"), ("priced", "late"), ("stalled",),
    ("priced", "priced", "stalled"), ("priced", "priced", "priced")],
    ids=["one stalled, one late", "both late", "one late", "a rank missing",
         "a stalled rank too many", "a priced rank too many"])
def test_a_price_refused_for_a_rank_that_did_not_answer_keeps_todays_rule(ranks):
    """A Worker made deaf by the path under test must still be read against that
    path, as a plain timeout is: one rank that did not answer in time among the
    silent ones, or an inventory that is short, is no fault of the fleet."""
    from dgx_monarch import capacity_agreement

    refused = _quote_refusal(*ranks, world=2)  # one answer from each rank, or a short or a surplus one
    assert type(refused) is capacity_agreement.FleetQuoteUnavailableError
    assert not gate_retest.fleet_fault(refused)
    assert gate_retest.fault_name(refused) == "FleetQuoteUnavailableError"


@pytest.mark.parametrize("where", ["stock", "lineage", "cross"])
def test_a_stall_that_reaches_a_proof_render_through_its_price_withdraws_and_takes_no_lever(
        monkeypatch, tmp_path, where, caplog):
    """The same stuck read through the door a proof render meets first."""
    from dgx_monarch import capacity_agreement

    _handle, ledger, model, worker_args = _fault_at(
        monkeypatch, tmp_path, where, fault=_stalled_quote)
    asked, before = dict(worker_args), _denials()
    with caplog.at_level(logging.ERROR), pytest.raises(
            capacity_agreement.FleetQuoteUnavailableError) as raised:
        _run(model)

    assert gate_retest.recorded_nothing(raised.value)
    assert type(raised.value).__name__ == "FleetQuoteStalledError"
    assert str(raised.value).startswith("[dgxm:C")  # the user still reads the class C refusal
    (retest,) = ledger.retests
    (withdrawal,) = ledger.withdrawals
    assert withdrawal[4] == retest[4]["retest_id"]
    assert withdrawal[5]["fault"] == "IoThreadStalled"
    assert ledger.records == [] and model.mesh.worker_args == asked and _denials() == before
    said = " ".join(record.getMessage() for record in caplog.records)
    assert "stopped on a fault of the Worker fleet (IoThreadStalled)" in said
    assert "forcing stock residency" not in said
    # One render, one stall, one count, whichever door it came through.
    assert [count for count in gate_retest._FLEET_ABORTS.values() if count] == [1]


@pytest.mark.parametrize("where", ["stock", "lineage", "cross"])
def test_a_proof_render_whose_price_a_late_rank_refused_keeps_todays_rule(
        monkeypatch, tmp_path, where):
    from dgx_monarch import capacity_agreement

    _handle, ledger, model, worker_args = _fault_at(
        monkeypatch, tmp_path, where, fault=lambda: _quote_refusal("stalled", "late"))
    asked = dict(worker_args)
    try:
        _run(model)  # a failed cross-residency leg ends in INCONCLUSIVE rows, not a raise
    except capacity_agreement.FleetQuoteUnavailableError as raised:
        assert not gate_retest.recorded_nothing(raised)
    else:
        assert where == "cross"
    assert ledger.withdrawals == [] and len(ledger.retests) == 1
    assert ledger.records or model.mesh.worker_args != asked  # a row, or the levers off
    assert not any(gate_retest._FLEET_ABORTS.values())


def test_a_stall_through_each_door_in_turn_counts_once_a_render_and_rests_at_two(
        monkeypatch, tmp_path):
    """Two ceremonies of one combination, the first cut short at its price and
    the second at its file identity: each counts once, and two rest the
    automatic check as two of any fleet fault do."""
    from monarch.actor import ActorError

    from dgx_monarch import capacity_agreement

    for door, raised_type, expected in (
            (_stalled_quote, capacity_agreement.FleetQuoteUnavailableError, 1),
            (_stalled_endpoint_error, ActorError, 2)):
        _handle, _ledger, model, _args = _fault_at(
            monkeypatch, tmp_path / f"run-{expected}", "stock", fault=door)
        with pytest.raises(raised_type):
            _run(model)
        assert [count for count in gate_retest._FLEET_ABORTS.values() if count] == [expected]
    assert gate_retest.FLEET_ABORT_LIMIT == 2


class _StuckWorker:
    """One Worker with one read held on its real I/O thread, met through both doors."""

    def __init__(self):
        import threading

        from dgx_monarch.actor import worker_io

        self.worker = SimpleNamespace(rank=1, world=2, _setup_key=object())
        self.release, entered = threading.Event(), threading.Event()
        worker_io.executor(self.worker).submit(
            lambda: entered.set() or self.release.wait(timeout=20), worker_io.IDENTITY)
        assert entered.wait(timeout=10)  # the I/O thread holds the read, however late it was scheduled
        self.identity()  # the first caller behind it gives up, and the read stays held

    def identity(self):
        """The file identity's error, pickled as Monarch carries it to the driver."""
        import asyncio
        import pickle

        from monarch.actor import ActorError

        from dgx_monarch.actor import worker_io

        with pytest.raises(worker_io.IoThreadStalled) as raised:
            asyncio.run(worker_io.off_loop(self.worker, lambda: self.release.wait(timeout=20),
                                           limit=worker_io.Limit("the artifact identity", 0.05)))
        return pickle.loads(pickle.dumps(ActorError(raised.value)))  # noqa: S301 - trusted round-trip

    def price(self, *, named=True, beside=None):
        """The price's refusal, from the Worker's own reply and the driver's own reader."""
        import asyncio

        from dgx_monarch import capacity_agreement
        from dgx_monarch.actor import worker_capacity

        reply = asyncio.run(worker_capacity.quote_off_loop(
            self.worker, {"specs": [{"unet_name": "m.safetensors", "slot": "cond"}]}))
        if not named:
            reply["stalled"].pop("read", None)
        answers = [beside or capacity_agreement._answer_from(0, {**reply, "rank": 0}, 0.01),
                   capacity_agreement._answer_from(1, reply, 0.01)]
        with pytest.raises(capacity_agreement.FleetQuoteStalledError) as raised:
            capacity_agreement.decide(answers, 2)
        return raised.value


@pytest.fixture
def stuck_worker():
    made = []

    def make():
        made.append(_StuckWorker())
        return made[-1]

    yield make
    for worker in made:
        worker.release.set()


def _counts_after(monkeypatch, tmp_path, faults):
    """The automatic path's count after each ceremony of one combination that ``faults`` cut short."""
    counts = []
    for index, fault in enumerate(faults):
        _handle, _ledger, model, _args = _fault_at(
            monkeypatch, tmp_path / f"run-{index}", "stock", fault=fault)
        with pytest.raises(Exception) as raised:  # each door has its own type
            _run(model)
        assert gate_retest.recorded_nothing(raised.value)
        (count,) = gate_retest._FLEET_ABORTS.values()
        assert gate_retest.outcome_of(raised.value)["capped"] is (count >= gate_retest.FLEET_ABORT_LIMIT)
        counts.append(count)
    return counts


def test_one_stuck_read_met_by_several_renders_is_one_fault(monkeypatch, tmp_path, stuck_worker):
    """One read held on one Worker cuts four ceremonies short, at the price and at the file
    identity. It is one fault of that storage, so it does not rest the automatic check."""
    held = stuck_worker()
    assert _counts_after(monkeypatch, tmp_path, [
        held.price, held.identity, held.price, held.identity]) == [1, 1, 1, 1]


def test_two_separate_stalls_are_two_faults(monkeypatch, tmp_path, stuck_worker):
    assert _counts_after(monkeypatch, tmp_path, [
        stuck_worker().identity, stuck_worker().price]) == [1, 2]


def test_a_stuck_read_already_counted_hides_no_other_fault(monkeypatch, tmp_path, stuck_worker):
    """A lost Worker beside the counted read, or alone after it, is a new fault."""
    from dgx_monarch import capacity_agreement

    held = stuck_worker()
    lost = capacity_agreement.RankAnswer(0, silent="was lost", failure=_lost())
    assert _counts_after(monkeypatch, tmp_path, [
        held.price, lambda: held.price(beside=lost)]) == [1, 2]
    gate_retest.reset_fleet_aborts()
    assert _counts_after(monkeypatch, tmp_path / "alone", [held.price, _lost]) == [1, 2]
    # Another Worker's own stuck read, met beside the counted one, is a new fault too.
    gate_retest.reset_fleet_aborts()
    fresh = capacity_agreement.RankAnswer(0, silent="is stuck", stalled=True, stuck_read="another:0")
    assert _counts_after(monkeypatch, tmp_path / "fresh", [
        held.price, lambda: held.price(beside=fresh)]) == [1, 2]


def test_a_stall_that_names_no_read_counts_every_time(monkeypatch, tmp_path, stuck_worker):
    held = stuck_worker()
    assert _counts_after(monkeypatch, tmp_path, [
        held.price, lambda: held.price(named=False)]) == [1, 2]


def test_a_completed_check_forgets_the_reads_it_counted(monkeypatch, tmp_path, stuck_worker):
    held = stuck_worker()
    assert _counts_after(monkeypatch, tmp_path, [held.price]) == [1]
    gate_retest.clear_fleet_aborts(list(gate_retest._FLEET_ABORTS))
    assert gate_retest._COUNTED_READS == {}
    assert _counts_after(monkeypatch, tmp_path / "again", [held.price]) == [1]


def test_under_fsdp_a_stall_through_the_price_keeps_its_class_c_words_and_costs_nothing(
        monkeypatch):
    from dgx_monarch import capacity_agreement

    original = _stalled_quote()
    words = str(original)
    model, request, _calls, _token = _auto(monkeypatch, raises=lambda: original)
    model.mesh.topology_preset = "uly2+fsdp"
    monkeypatch.setattr(auto_gate, "token_resolves_fsdp", lambda _token: True)
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError) as raised:
        common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
    assert raised.value is original and str(raised.value) == words
    assert gate_retest.recorded_nothing(raised.value)
    assert type(raised.value).__name__ == "FleetQuoteStalledError"
    assert model.mesh.worker_args == SLAB_ON


def _sample_stall():
    from dgx_monarch.mesh_lease import SampleStallError

    return SampleStallError("the fleet reported no progress for 600 s")


@pytest.mark.parametrize("fault", [
    lambda: TimeoutError("a wait of the driver's own ran out"),
    lambda: _endpoint_error(TimeoutError("a read on the Worker timed out by itself")),
    lambda: _endpoint_error(RuntimeError("the model's own forward failed")),
    lambda: _endpoint_error(worker_loss.WorkerLostError("words a Worker's error carried")),
    _sample_stall,
    _class_c_price_refusal,
], ids=["TimeoutError", "endpoint TimeoutError", "endpoint RuntimeError",
        "endpoint error naming a loss", "SampleStallError", "class C price refusal"])
def test_an_endpoint_error_that_names_no_fleet_fault_keeps_todays_rule(fault):
    """An endpoint error is the Worker's own answer about the call. Only two types
    are read through it as a fault of the fleet, the stall of its I/O thread and
    a CUDA context an earlier render poisoned. A load's price the fleet could not give for any other reason than
    stalled I/O threads or errors the closed list places stays the plain class C
    refusal."""
    assert not gate_retest.fleet_fault(fault())


@pytest.mark.parametrize("where", ["stock", "lineage", "cross"])
def test_a_stalled_io_thread_in_a_proof_render_withdraws_and_takes_no_lever(
        monkeypatch, tmp_path, where, caplog):
    _handle, ledger, model, worker_args = _fault_at(
        monkeypatch, tmp_path, where, fault=_stalled_endpoint_error)
    asked = dict(worker_args)
    before = _denials()

    from monarch.actor import ActorError

    with caplog.at_level(logging.ERROR), pytest.raises(ActorError) as raised:
        _run(model)

    assert gate_retest.recorded_nothing(raised.value)
    (retest,) = ledger.retests
    (withdrawal,) = ledger.withdrawals
    assert withdrawal[4] == retest[4]["retest_id"]
    assert withdrawal[5]["fault"] == "IoThreadStalled"  # the row names the fault, not its wrapper
    assert ledger.records == []  # no verdict row of any kind
    assert model.mesh.worker_args == asked  # no lever
    assert _denials() == before  # every process verdict as it was
    said = " ".join(record.getMessage() for record in caplog.records)
    assert "stopped on a fault of the Worker fleet (IoThreadStalled)" in said
    assert "forcing stock residency" not in said
    # A proof render had reached the fleet, so the stall counts once toward the
    # two-in-a-row rest of the automatic check, as every fleet fault there does.
    assert [count for count in gate_retest._FLEET_ABORTS.values() if count] == [1]


def test_a_stalled_io_thread_after_swap_evidence_against_the_model_keeps_todays_rule(
        monkeypatch, tmp_path):
    """Evidence in hand against the model stands, as for every other fleet fault."""
    _handle, ledger, model = _cross_mode_rig(
        monkeypatch, tmp_path, [torch.zeros(1), _stalled_endpoint_error()], dict(LAZY),
        [{"conclusive": False, "transitions": ["reload"], "family": "unvouched",
          "slab_active": False, "reason": "swaps fell back to reload"}])

    from monarch.actor import ActorError

    with pytest.raises(ActorError) as raised:
        _run(model)

    assert not gate_retest.recorded_nothing(raised.value)
    assert ledger.withdrawals == []
    assert model.mesh.worker_args == {"lora_low_rss": False, "slab_weights": False}


def test_under_fsdp_a_stalled_io_thread_keeps_its_type_and_says_what_the_check_did(monkeypatch):
    """Monarch's wrapper takes its text from its own fields, so the Gate sentence
    joins the first line the user reads; the Worker's words and the inner error
    stay as they were."""
    from dgx_monarch.actor.worker_io import IoThreadStalled

    original = _stalled_endpoint_error()
    own_words = str(original.exception)
    model, request, _calls, _token = _auto(monkeypatch, raises=lambda: original)
    model.mesh.topology_preset = "uly2+fsdp"
    monkeypatch.setattr(auto_gate, "token_resolves_fsdp", lambda _token: True)

    with pytest.raises(type(original)) as raised:
        common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)

    assert type(raised.value) is type(original)
    assert isinstance(raised.value.exception, IoThreadStalled)
    assert gate_retest.recorded_nothing(raised.value)
    text = str(raised.value)
    assert own_words in text
    sentence = ("The identity check of m.safetensors on topology uly2+fsdp was cut short by "
                "this fault of the Worker fleet: it recorded no verdict and changed no setting, "
                "and it runs again on the next render.")
    assert text.count(sentence) == 1
    assert text.splitlines()[0] == f"Actor call dgxm_worker.artifact_identity failed. {sentence}"


# 6. A Worker lost at the price: the same fault of the fleet it is at any later call.

class _PriceFleet:
    """A fleet the driver's own ``capacity_agreement.collect`` asks for a price.

    Each rank's wait returns its reply or raises its failure, as
    ``MeshHandle._await_or_evict`` does: a Worker lost with its host up comes
    back from there as the supervision failure, after it evicts the fleet."""

    def __init__(self, waits):
        self.world, self.gpus_per_host, self.config = len(waits), 1, None
        self.defunct, self.setup_cleanup_state, self.setup_key = False, None, ("ready",)
        self.waits = waits
        self.workers = SimpleNamespace(extent=SimpleNamespace(labels=["hosts", "gpus"]),
                                       slice=self._slice)

    def _slice(self, **coords):
        rank = coords["hosts"] * self.gpus_per_host + coords["gpus"]
        return SimpleNamespace(capacity_quote=SimpleNamespace(
            call_one=lambda _request, r=rank: SimpleNamespace(
                rank=r, get=lambda *, timeout: self._await_or_evict(r, timeout))))

    def _await_or_evict(self, rank, _timeout_s):
        wait = self.waits[rank]
        if isinstance(wait, BaseException):
            raise wait
        return wait


_RANK_FAILURES = {
    "late": lambda: TimeoutError("the rank did not answer within the wait"),
    "lost": lambda: worker_loss.WorkerLostError("The driver lost contact with the sibling."),
    "supervised": _supervision_error,
    "stall raised": _stalled_endpoint_error,
    "broken": lambda: _endpoint_error(RuntimeError("the price's own code failed")),
    "named loss": lambda: _endpoint_error(worker_loss.WorkerLostError("words a Worker's error carried")),
}


def _priced_by(*kinds):
    """The answers the driver's own ``collect`` reads from a fleet whose ranks
    answer as ``kinds`` say, the waits they came from, and the refusal
    ``decide`` raises on them. A rank is "priced" (it has room), "stalled" (its
    reply says a stuck read holds its I/O thread) or fails as ``_RANK_FAILURES``
    names."""
    from dgx_monarch import capacity_agreement
    from dgx_monarch.actor.capacity_quote import RankPrice
    from dgx_monarch.capacity_fit import StockFit

    waits = {}
    for rank, kind in enumerate(kinds):
        if kind == "priced":
            row = RankPrice(verdict="fits", rung="stock_fits", priced=True,
                            measured=dict(StockFit(True, True, 19 << 30, 200 << 30).measured()),
                            would_load="fresh", checkpoint_bytes=19 << 30, slot="cond", reason="fits")
            waits[rank] = {"host": f"host{rank}", "rank": rank, "quotes": [row.to_row()]}
        elif kind == "stalled":
            waits[rank] = {"host": f"host{rank}", "rank": rank,
                           "stalled": {"held_by": "the artifact identity", "held_s": 31.0}}
        else:
            waits[rank] = _RANK_FAILURES[kind]()
    fleet = _PriceFleet(waits)
    answers = capacity_agreement.collect(fleet, {}, fleet.world)
    try:
        capacity_agreement.decide(answers, fleet.world)
    except capacity_agreement.FleetQuoteUnavailableError as refused:
        return answers, waits, refused
    raise AssertionError("the price was not refused")


@pytest.mark.parametrize(("kinds", "named"), [
    (("lost", "lost"), "WorkerLostError"),
    (("priced", "lost"), "WorkerLostError"),
    (("priced", "supervised"), "SupervisionError"),
    (("stalled", "lost"), "IoThreadStalled, WorkerLostError"),
    (("priced", "stall raised"), "IoThreadStalled"),
], ids=["both lost", "one lost", "one gone under supervision", "one stalled, one lost",
        "a stall raised"])
def test_a_price_refused_only_for_faults_of_the_fleet_is_a_fleet_fault_with_the_same_words(
        kinds, named):
    """A Worker lost at the price is the fault of the fleet it is at the file
    identity or the render. The price keeps each rank's error on its answer, and
    a price whose silent ranks each reported the stall or failed with a type on
    the closed list is the typed refusal, named for what each rank met. The
    words a user reads stay the plain refusal's, whole, with no remote text."""
    from dataclasses import replace

    from dgx_monarch import capacity_agreement
    from dgx_monarch.capacity_quote_errors import FleetQuoteStalledError
    from dgx_monarch.nodes.gate_abort import settled_refusal_tag

    answers, waits, refused = _priced_by(*kinds)
    assert gate_retest.fleet_fault(refused)
    assert type(refused) is FleetQuoteStalledError
    assert gate_retest.fault_name(refused) == named
    for answer in answers:  # each rank's own error, the very object its wait raised
        failed = waits[answer.rank] if isinstance(waits[answer.rank], BaseException) else None
        assert answer.failure is failed
    assert settled_refusal_tag(refused).refusal_class is RefusalClass.CAPACITY
    text = str(refused)
    assert text.startswith("[dgxm:C")
    assert "lost contact" not in text and "process exited" not in text
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError) as plain:
        capacity_agreement.decide([replace(answer, failure=None, stalled=False)
                                   for answer in answers], len(kinds))
    assert type(plain.value) is capacity_agreement.FleetQuoteUnavailableError
    assert str(plain.value) == text
    assert gate_retest.told(refused, SimpleNamespace(unet_name="m.safetensors")) is refused


@pytest.mark.parametrize("kinds", [
    ("lost", "late"), ("late", "lost"), ("lost", "broken"), ("priced", "broken"),
    ("priced", "named loss"), ("stalled", "broken")],
    ids=["lost, then late", "late, then lost", "one lost, one broken", "one broken",
         "an endpoint error naming a loss", "one stalled, one broken"])
def test_a_price_with_a_late_rank_or_a_failure_off_the_list_keeps_todays_rule(kinds):
    """One rank that did not answer in time, or whose error the closed list
    cannot place, keeps the whole price the plain refusal: a Worker the path
    under test made deaf or broke must still be read against that path."""
    from dgx_monarch import capacity_agreement

    _answers, _waits, refused = _priced_by(*kinds)
    assert type(refused) is capacity_agreement.FleetQuoteUnavailableError
    assert not gate_retest.fleet_fault(refused)
    assert gate_retest.fault_name(refused) == "FleetQuoteUnavailableError"


@pytest.mark.parametrize("third", ["stalled", "lost"])
def test_a_price_whose_priced_ranks_disagree_on_the_bytes_keeps_todays_rule(third):
    """Two ranks that priced the load but read different sizes for its file see
    different bytes. That is a fact about the files, not the fleet, whatever the
    third rank met, so the price stays the plain refusal; the same three ranks
    reading one size are the typed one."""
    from dataclasses import replace

    from dgx_monarch import capacity_agreement
    from dgx_monarch.capacity_quote_errors import FleetQuoteStalledError

    answers, _waits, _refused = _priced_by("priced", "priced", third)

    def refusal_when_read(*sizes):
        sized = [replace(answer, quotes=tuple(replace(quote, checkpoint_bytes=size)
                                              for quote in answer.quotes))
                 for answer, size in zip(answers, (*sizes, 0), strict=True)]
        with pytest.raises(capacity_agreement.FleetQuoteUnavailableError) as raised:
            capacity_agreement.decide(sized, 3)
        return raised.value

    refused = refusal_when_read(100 << 20, 200 << 20)
    assert type(refused) is capacity_agreement.FleetQuoteUnavailableError
    assert not gate_retest.fleet_fault(refused)
    agreed = refusal_when_read(100 << 20, 100 << 20)
    assert type(agreed) is FleetQuoteStalledError and gate_retest.fleet_fault(agreed)


@pytest.mark.parametrize("again", ["stalled", "lost"])
def test_a_price_where_one_rank_answered_twice_keeps_todays_rule(again):
    """Three answers from a fleet of three, one rank twice and one rank not at
    all: no answer stands for the missing rank, so nothing says its host was at
    fault, and the price stays the plain refusal. The same answers, one from
    each rank, are the typed refusal."""
    from dataclasses import replace

    from dgx_monarch import capacity_agreement
    from dgx_monarch.capacity_quote_errors import FleetQuoteStalledError

    answers, _waits, typed = _priced_by("priced", "priced", again)
    assert type(typed) is FleetQuoteStalledError
    twice = [*answers[:2], replace(answers[2], rank=1)]
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError) as raised:
        capacity_agreement.decide(twice, 3)
    assert type(raised.value) is capacity_agreement.FleetQuoteUnavailableError
    assert not gate_retest.fleet_fault(raised.value)


def test_a_price_whose_fault_reader_will_not_import_keeps_todays_rule(monkeypatch):
    """The price reads a failed rank with the identity check's own reader; when
    that will not import, nobody can place the error, so the price is the plain
    refusal it always was and never an import error."""
    import sys

    from dgx_monarch import capacity_agreement

    monkeypatch.setitem(sys.modules, "dgx_monarch.nodes.gate_retest", None)
    _answers, _waits, refused = _priced_by("lost", "lost")
    assert type(refused) is capacity_agreement.FleetQuoteUnavailableError
    assert "failed to answer (WorkerLostError)" in str(refused)


@pytest.mark.parametrize("where", ["stock", "lineage", "cross"])
def test_a_worker_lost_at_a_proof_renders_price_withdraws_and_takes_no_lever(
        monkeypatch, tmp_path, where, caplog):
    from dgx_monarch import capacity_agreement

    _handle, ledger, model, worker_args = _fault_at(
        monkeypatch, tmp_path, where, fault=lambda: _priced_by("priced", "lost")[2])
    asked, before = dict(worker_args), _denials()
    with caplog.at_level(logging.ERROR), pytest.raises(
            capacity_agreement.FleetQuoteUnavailableError) as raised:
        _run(model)

    assert gate_retest.recorded_nothing(raised.value)
    assert str(raised.value).startswith("[dgxm:C")
    (retest,) = ledger.retests
    (withdrawal,) = ledger.withdrawals
    assert withdrawal[4] == retest[4]["retest_id"]
    assert withdrawal[5]["fault"] == "WorkerLostError"
    assert ledger.records == [] and model.mesh.worker_args == asked and _denials() == before
    said = " ".join(record.getMessage() for record in caplog.records)
    assert "stopped on a fault of the Worker fleet (WorkerLostError)" in said
    assert "forcing stock residency" not in said
    assert [count for count in gate_retest._FLEET_ABORTS.values() if count] == [1]


@pytest.mark.parametrize("where", ["stock", "lineage", "cross"])
def test_a_proof_render_whose_price_a_lost_and_a_late_rank_refused_keeps_todays_rule(
        monkeypatch, tmp_path, where):
    from dgx_monarch import capacity_agreement

    _handle, ledger, model, worker_args = _fault_at(
        monkeypatch, tmp_path, where, fault=lambda: _priced_by("lost", "late")[2])
    asked = dict(worker_args)
    try:
        _run(model)  # a failed cross-residency leg ends in INCONCLUSIVE rows, not a raise
    except capacity_agreement.FleetQuoteUnavailableError as raised:
        assert not gate_retest.recorded_nothing(raised)
    else:
        assert where == "cross"
    assert ledger.withdrawals == [] and len(ledger.retests) == 1
    assert ledger.records or model.mesh.worker_args != asked  # a row, or the levers off
    assert not any(gate_retest._FLEET_ABORTS.values())


@pytest.mark.parametrize(("kinds", "withdrew"), [
    (("priced", "lost"), True), (("priced", "late"), False)], ids=["a lost Worker", "a late rank"])
def test_an_fsdp_proof_whose_price_a_lost_worker_refused_withdraws_and_writes_no_row(
        monkeypatch, tmp_path, kinds, withdrew):
    """The FSDP clean-reload ceremony, which has no stock to fall back to, reads
    the price the same way: a Worker lost at it withdraws the retest and writes
    no verdict row, where a price a late rank refused still ends INCONCLUSIVE."""
    from dgx_monarch import capacity_agreement
    from test_gate_fsdp_proof import _ceremony

    _handle, ledger, model, _published = _ceremony(
        monkeypatch, tmp_path, renders=[_priced_by(*kinds)[2], torch.zeros(1)])
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError) as raised:
        _run(model)
    assert str(raised.value).startswith("[dgxm:C")
    assert gate_retest.recorded_nothing(raised.value) is withdrew
    assert len(ledger.retests) == 1
    if withdrew:
        (withdrawal,) = ledger.withdrawals
        assert withdrawal[5]["fault"] == "WorkerLostError" and ledger.records == []
    else:
        assert ledger.withdrawals == [] and [row[3] for row in ledger.records] == ["INCONCLUSIVE"]


def test_gate_provenance_passes_watch_delivery_without_verdict_or_lever_change(monkeypatch, tmp_path):
    handle, ledger, model = _cross_mode_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1)], dict(LAZY))
    handle.config = SimpleNamespace(hosts=(SimpleNamespace(address="tcp://192.0.2.1:26600"),))
    seen_watch: list[bool] = []
    real_call_all = handle.call_all

    def spy_call_all(method, *args, **kwargs):
        if method == "provenance_baseline":
            seen_watch.append(bool(kwargs.get("watch_delivery", False)))
            raise WorkerDeliveryError(refusal(
                RefusalClass.CAPACITY, "The Worker loops restarted; queue again",
                guard="cross_rank_capacity", waivable=False))
        return real_call_all(method, *args, **kwargs)

    monkeypatch.setattr(handle, "call_all", spy_call_all)
    monkeypatch.setattr(restart_reattach, "refuse_pinned", lambda _h, refused: (_ for _ in ()).throw(refused))
    with pytest.raises(WorkerDeliveryError, match="queue again") as raised:
        _run(model)
    assert seen_watch == [True]
    assert gate_retest.recorded_nothing(raised.value)
    assert len(ledger.withdrawals) == 1 and ledger.records == []
    assert model.mesh.worker_args == LAZY


@pytest.mark.parametrize(("boundary", "opening"), [("pre", "before it could compare"), ("post", "after the proof render")])
def test_a_gate_refusal_names_the_other_renders_before_the_restart(monkeypatch, boundary, opening):
    # `dgxm restart` ends every actor on every host, whoever started it.
    from dgx_monarch.nodes import gate_provenance

    handle = SimpleNamespace(
        config=SimpleNamespace(hosts=(SimpleNamespace(address="tcp://192.0.2.1:26600"),)),
        defunct=False, teardown_complete=False, replacement_blocked=None)
    monkeypatch.setattr(restart_reattach, "read_moves", lambda *_a, **_k: restart_reattach.Moves(
        kept=("tcp://192.0.2.1:26600",)))
    monkeypatch.setattr(restart_reattach, "_record", lambda *_a, **_k: 0.0)
    with pytest.raises(WorkerDeliveryError) as raised:
        gate_provenance._refuse_if_restarted(handle, _lost(), boundary=boundary)
    text = str(raised.value)
    assert opening in text
    assert "finish or stop every other render on these Workers, then run `dgxm restart`" in text


def test_post_proof_provenance_restart_omits_nothing_loaded_claim(monkeypatch):
    # Post-proof provenance delivery failure must not claim "Nothing was loaded" or
    # "no residency setting changed" on non-restart refusal, retired restart, or failed retirement.
    from dgx_monarch.nodes import gate_provenance as gp_mod

    post_handle = SimpleNamespace(
        config=SimpleNamespace(hosts=(SimpleNamespace(address="tcp://192.0.2.1:26600"),)),
        defunct=False,
        teardown_complete=False,
        replacement_blocked=None,
    )
    # 1. Partial/non-restart preserves post-proof wording from gate_provenance._refuse_if_restarted.
    with monkeypatch.context() as mp:
        mp.setattr(restart_reattach, "read_moves", lambda *_a, **_k: restart_reattach.Moves(
            kept=("tcp://192.0.2.1:26600",)))
        mp.setattr(restart_reattach, "_record", lambda *_a, **_k: 0.0)
        with pytest.raises(WorkerDeliveryError) as partial_exc:
            gp_mod._refuse_if_restarted(post_handle, _lost(), boundary="post")
        msg = str(partial_exc.value)
        assert "after the proof render" in msg
        assert "Nothing was loaded" not in msg
        assert "no residency setting changed" not in msg

    # 2. All loops restarted + retirement succeeds -> restart_pinned omits "Nothing was loaded".
    with monkeypatch.context() as mp:
        mp.setattr(restart_reattach, "read_moves", lambda *_a, **_k: restart_reattach.Moves(
            moved=("tcp://192.0.2.1:26600",)))
        mp.setattr(restart_reattach, "_record", lambda *_a, **_k: 0.0)
        mp.setattr("dgx_monarch.restart_pinned._held", lambda _h: "")
        mp.setattr(restart_reattach, "_retire", lambda *_a, **_k: "stop_confirmed")
        with pytest.raises(WorkerDeliveryError) as retired_exc:
            gp_mod._refuse_if_restarted(post_handle, _lost(), boundary="post")
        msg = str(retired_exc.value)
        assert "retired the stale mesh" in msg
        assert "Nothing was loaded" not in msg
        assert "no residency setting changed" not in msg

    # 3. All loops restarted + retirement fails -> _refuse_retire omits "Nothing was loaded".
    with monkeypatch.context() as mp:
        mp.setattr(restart_reattach, "read_moves", lambda *_a, **_k: restart_reattach.Moves(
            moved=("tcp://192.0.2.1:26600",)))
        mp.setattr(restart_reattach, "_record", lambda *_a, **_k: 0.0)
        mp.setattr("dgx_monarch.restart_pinned._held", lambda _h: "")
        mp.setattr("dgx_monarch.cleanup_wait.join_running", lambda _h: None)
        mp.setattr("dgx_monarch.mesh_helpers.publish_supervision_failure_state",
                   lambda *_a, **_k: (object(), True, False, False))
        mp.setattr("dgx_monarch.residency_doors.announce", lambda *_a: None)
        with pytest.raises(WorkerDeliveryError) as failed_retire_exc:
            gp_mod._refuse_if_restarted(post_handle, _lost(), boundary="post")
        msg = str(failed_retire_exc.value)
        assert "could not retire the stale mesh" in msg
        assert "Nothing was loaded" not in msg
        assert "no residency setting changed" not in msg

    # 4. Driver exiting during post-proof refuse_pinned and refuse_if_restarted omits "nothing was loaded".
    from dgx_monarch import driver_exit

    with monkeypatch.context() as mp:
        mp.setattr(driver_exit, "exiting", lambda: True)
        with pytest.raises(WorkerDeliveryError) as pinned_exit_exc:
            gp_mod._refuse_if_restarted(post_handle, _lost(), boundary="post")
        assert "nothing was loaded" not in str(pinned_exit_exc.value).lower()
        with pytest.raises(WorkerDeliveryError) as sup_exit_exc:
            restart_reattach.refuse_if_restarted(
                post_handle, RuntimeError("supervision"), 1.0, 30.0, what="provenance_baseline",
            )
        assert "nothing was loaded" not in str(sup_exit_exc.value).lower()

    # 5. Driver exiting inside join_running during post-proof _retire omits "nothing was loaded".
    exiting_flag = [False]
    with monkeypatch.context() as mp:
        mp.setattr(driver_exit, "exiting", lambda: exiting_flag[0])
        mp.setattr(restart_reattach, "read_moves", lambda *_a, **_k: restart_reattach.Moves(
            moved=("tcp://192.0.2.1:26600",)))
        mp.setattr(restart_reattach, "_record", lambda *_a, **_k: 0.0)
        mp.setattr("dgx_monarch.restart_pinned._held", lambda _h: "")
        mp.setattr("dgx_monarch.cleanup_wait.join_running", lambda _h: exiting_flag.__setitem__(0, True))
        with pytest.raises(WorkerDeliveryError) as join_exit_exc:
            gp_mod._refuse_if_restarted(post_handle, _lost(), boundary="post")
        assert "nothing was loaded" not in str(join_exit_exc.value).lower()


def _poisoned_endpoint_error():
    import pickle

    from monarch.actor import ActorError

    from dgx_monarch.actor.failure import _POISON_TEXT, CudaContextPoisonedError

    inner = CudaContextPoisonedError(_POISON_TEXT)
    return pickle.loads(pickle.dumps(  # noqa: S301 - trusted round-trip
        ActorError(inner, "Actor call dgxm_worker.sample failed.")))


def test_preexisting_cuda_poison_qualifies_while_fresh_kernel_faults_and_adverse_evidence_stand(
        monkeypatch, tmp_path, caplog):
    """Pre-existing CudaContextPoisonedError qualifies across forms; fresh faults and adverse evidence do not."""
    from monarch.actor import ActorError

    from dgx_monarch.actor.failure import _POISON_TEXT, CudaContextPoisonedError
    from dgx_monarch.actor.rank_readiness import PeerLoadFailureError
    from dgx_monarch.nodes import gate_fleet_types

    bare = CudaContextPoisonedError(_POISON_TEXT)
    wrapped = RuntimeError("driver wrapper around pre-existing poison")
    wrapped.__cause__ = bare
    endpoint = _poisoned_endpoint_error()
    wrapped_endpoint = RuntimeError("driver wrapper around endpoint poison")
    wrapped_endpoint.__cause__ = endpoint

    for candidate in (bare, wrapped, endpoint, wrapped_endpoint):
        assert gate_retest.fleet_fault(candidate)
        assert gate_retest.fault_name(candidate) == "CudaContextPoisonedError"

    # Fresh sticky kernel faults and peer refusal inside ActorError are never fleet faults.
    for rejected in (
        RuntimeError("CUDA error: misaligned address"),
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        _endpoint_error(RuntimeError("CUDA error: an illegal memory access was encountered")),
        _endpoint_error(RuntimeError("NCCL error: unhandled cuda error")),
        _endpoint_error(PeerLoadFailureError(refusal(RefusalClass.PHYSICS, "peer rank failed"))),
    ):
        assert not gate_retest.fleet_fault(rejected)

    # Interleaving peer refusal, NCCL error, loss and supervision in either cause order preserves primary.
    nccl = RuntimeError("NCCL error: unhandled system error")
    peer_refusal = PeerLoadFailureError(refusal(RefusalClass.PHYSICS, "peer rank failed"))
    lost = _lost()
    sup = _supervision_error()
    for outer, inner, expected in (
        (nccl, lost, True),
        (nccl, sup, True),
        (nccl, endpoint, True),
        (peer_refusal, lost, False),  # typed physics refusal settles for itself
        (peer_refusal, endpoint, False),
        (lost, nccl, True),
        (sup, peer_refusal, True),
    ):
        chained = type(outer)(*outer.args)
        chained.__cause__ = inner
        assert gate_retest.fleet_fault(chained) is expected
        if not expected:
            assert gate_retest.fault_name(chained) == type(outer).__name__

    # Non-ActorError objects exposing `.exception` never match worker_fleet_fault.
    class _FakeEndpoint(RuntimeError):
        def __init__(self, inner: BaseException) -> None:
            super().__init__("not an ActorError")
            self.exception = inner

    for fake_inner in (_stalled_endpoint_error().exception, bare):
        fake_ep = _FakeEndpoint(fake_inner)
        assert gate_fleet_types.worker_fleet_fault(fake_ep) is None
        assert not gate_retest.fleet_fault(fake_ep)
        assert gate_retest.fault_name(fake_ep) == "_FakeEndpoint"

    # Real ceremony withdrawal on pre-existing CudaContextPoisonedError across proof legs.
    _handle, ledger, model, worker_args = _fault_at(
        monkeypatch, tmp_path / "withdraw", "lineage", fault=_poisoned_endpoint_error)
    asked = dict(worker_args)
    before = _denials()
    with caplog.at_level(logging.ERROR), pytest.raises(ActorError) as raised:
        _run(model)
    assert gate_retest.recorded_nothing(raised.value)
    (withdrawal,) = ledger.withdrawals
    assert withdrawal[5]["fault"] == "CudaContextPoisonedError"
    assert ledger.records == [] and model.mesh.worker_args == asked and _denials() == before
    assert "stopped on a fault of the Worker fleet (CudaContextPoisonedError)" in caplog.text

    # Adverse evidence in hand is never excused by a later CudaContextPoisonedError.
    _handle2, ledger2, model2 = _cross_mode_rig(
        monkeypatch, tmp_path / "adverse", [torch.zeros(1), _poisoned_endpoint_error()], dict(LAZY),
        [{"conclusive": False, "transitions": ["reload"], "family": "unvouched",
          "slab_active": False, "reason": "swaps fell back to reload"}])
    with pytest.raises(ActorError) as adverse:
        _run(model2)
    assert not gate_retest.recorded_nothing(adverse.value)
    assert ledger2.withdrawals == []
    assert model2.mesh.worker_args == {"lora_low_rss": False, "slab_weights": False}


def test_fault_name_traverses_cause_chains_for_endpoint_and_mixed_quote_errors(
        monkeypatch, tmp_path, caplog):
    """fault_name names ordered underlying fleet faults rather than outer RuntimeError or remote text."""
    from dgx_monarch import capacity_quote_errors

    def _wrapped_stall():
        outer = RuntimeError("driver wrapper secret-remote-payload")
        outer.__cause__ = _stalled_endpoint_error()
        return outer

    assert gate_retest.fleet_fault(_wrapped_stall())
    assert gate_retest.fault_name(_wrapped_stall()) == "IoThreadStalled"

    # Mixed typed quote built from wrapped per-rank faults preserves rank order without remote text.
    lost_wrap = RuntimeError("outer wait wrapper remote-text")
    lost_wrap.__cause__ = _lost()
    answers = [
        SimpleNamespace(rank=0, stalled=False, failure=_wrapped_stall()),
        SimpleNamespace(rank=1, stalled=False, failure=lost_wrap),
    ]
    faults = capacity_quote_errors.fleet_faults(answers, answers, world=2, disagree={})
    assert faults == ("IoThreadStalled", "WorkerLostError")
    mixed_quote = capacity_quote_errors.FleetQuoteStalledError(
        refusal(RefusalClass.CAPACITY, "quote unavailable", guard="cross_rank_capacity", waivable=False),
        faults=faults,
    )
    wrapped_mixed = RuntimeError("driver wrapper over mixed quote")
    wrapped_mixed.__cause__ = mixed_quote
    assert gate_retest.fleet_fault(wrapped_mixed)
    assert gate_retest.fault_name(wrapped_mixed) == "IoThreadStalled, WorkerLostError"

    # Plain TimeoutError behind RuntimeError remains excluded.
    plain_timeout = RuntimeError("wrapper")
    plain_timeout.__cause__ = TimeoutError("plain timeout")
    assert not gate_retest.fleet_fault(plain_timeout)

    # Real ceremony withdrawal logs and writes the underlying ordered names without remote text.
    _handle, ledger, model, _args = _fault_at(
        monkeypatch, tmp_path / "wrapped-stall", "stock", fault=_wrapped_stall)
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError):
        _run(model)
    (withdrawal,) = ledger.withdrawals
    assert withdrawal[5]["fault"] == "IoThreadStalled"
    assert "secret-remote-payload" not in caplog.text
    assert "stopped on a fault of the Worker fleet (IoThreadStalled)" in caplog.text

    caplog.clear()
    _handle2, ledger2, model2, _args2 = _fault_at(
        monkeypatch, tmp_path / "wrapped-mixed", "stock", fault=lambda: wrapped_mixed)
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError):
        _run(model2)
    (withdrawal2,) = ledger2.withdrawals
    assert withdrawal2[5]["fault"] == "IoThreadStalled, WorkerLostError"
    assert "stopped on a fault of the Worker fleet (IoThreadStalled, WorkerLostError)" in caplog.text


def test_typed_refusals_keep_identity_and_outcomes_never_overstate_verdict_or_retry(
        monkeypatch, caplog):
    """Ceremony-ending typed refusals stay unchanged, and logs/messages only claim true outcomes."""
    from dgx_monarch import first_render

    # 1. Uniform presentation across all ceremony-ending typed refusals under FSDP:
    # price refusal, delivery refusal, and ordinary tagged refusal all keep exact identity,
    # type, leading tag, and remedy, while fleet faults log a separate accurate outcome line.
    delivery = WorkerDeliveryError(refusal(
        RefusalClass.CAPACITY, "the loops restarted; queue again",
        guard="cross_rank_capacity", waivable=False))
    ordinary_tagged = RuntimeError(refusal(
        RefusalClass.PHYSICS, "typed physics answer. Use another topology"))
    for typed_exc in (_stalled_quote(), delivery):
        gate_retest.reset_fleet_aborts()
        words = str(typed_exc)
        caplog.clear()
        model, request, _calls, _token = _auto(monkeypatch, raises=lambda e=typed_exc: e)
        model.mesh.topology_preset = "uly2+fsdp"
        monkeypatch.setattr(auto_gate, "token_resolves_fsdp", lambda _token: True)
        with caplog.at_level(logging.ERROR), pytest.raises(type(typed_exc)) as raised:
            common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
        assert raised.value is typed_exc and str(raised.value) == words
        assert str(raised.value).startswith("[dgxm:C")
        assert "took no residency lever" in caplog.text

    # Ordinary tagged refusal also preserves exact identity and text under FSDP without wrapping.
    gate_retest.reset_fleet_aborts()
    ord_words = str(ordinary_tagged)
    model_o, request_o, _calls_o, _token_o = _auto(monkeypatch, raises=lambda: ordinary_tagged)
    model_o.mesh.topology_preset = "uly2+fsdp"
    monkeypatch.setattr(auto_gate, "token_resolves_fsdp", lambda _token: True)
    with pytest.raises(RuntimeError) as raised_ord:
        common._maybe_auto_gate(model_o, request_o, {"samples": torch.zeros(1)}, 1.0, 4)
    assert raised_ord.value is ordinary_tagged and str(raised_ord.value) == ord_words

    # 2. When ledger.withdraw_retest returns False, neither withdraw(), told(), fleet_dispatch(),
    # waited_on_withdrawal(), nor first_render.gate_finished() may falsely claim "recorded no verdict"
    # or overstate disk certainty, and FSDP gate_finished never claims ledger-following fallback.
    class _RefusingLedger:
        def withdraw_retest(self, *_args):
            return False

    gate_retest.reset_fleet_aborts()
    fsdp_model = SimpleNamespace(
        unet_name="m.safetensors", mesh=SimpleNamespace(topology_preset="uly2+fsdp"))
    retest = gate_retest.Retest({})
    retest.opened, retest.where = True, (_RefusingLedger(), "k", "a", "c", [])
    retest.tokens = [("tok-deny",)]
    retest.dispatched = True
    fault_deny = _lost()
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        retest.withdraw(fault_deny, origin="auto_first_use", run_id="", model="m.safetensors")
    assert "could not confirm its retest withdrawal" in caplog.text
    assert "denial stands" not in caplog.text and "recorded no verdict" not in caplog.text
    told_deny = gate_retest.told(fault_deny, fsdp_model)
    assert "could not confirm its retest withdrawal" in str(told_deny)
    assert "stands on disk" not in str(told_deny) and "recorded no verdict" not in str(told_deny)
    with pytest.raises(RuntimeError) as waited_deny:
        gate_retest.waited_on_withdrawal(("tok-deny",), fsdp=True, model=fsdp_model)
    assert "could not confirm its retest withdrawal" in str(waited_deny.value)
    assert "recorded no verdict" not in str(waited_deny.value)

    # Resolved FSDP (e.g. FSDP with LoRA, fsdp_proof_required=False, fsdp_resolved=True) waiting on
    # a running ceremony whose withdrawal failed must also refuse via waited_on_withdrawal.
    model_wait, request_wait, _calls_wait, tok_wait = _auto(monkeypatch, raises=_lost, token=("tok-deny",))
    model_wait.mesh.topology_preset = "uly2+fsdp"
    monkeypatch.setattr(auto_gate, "token_requires_fsdp_proof", lambda _token: False)
    monkeypatch.setattr(auto_gate, "token_resolves_fsdp", lambda _token: True)
    with gate_process_state._AUTO_GATE_CONDITION:
        gate_process_state._AUTO_GATE_RUNNING.add(tok_wait)

    def _release_waiter():
        with gate_process_state._AUTO_GATE_CONDITION:
            gate_process_state._AUTO_GATE_RUNNING.discard(tok_wait)
            gate_process_state._AUTO_GATE_CONDITION.notify_all()

    check = _once_a_render_waits(monkeypatch, _release_waiter)
    try:
        with pytest.raises(RuntimeError) as resolved_wait:
            common._maybe_auto_gate(model_wait, request_wait, {"samples": torch.zeros(1)}, 1.0, 4)
    finally:
        check.join()
    assert str(resolved_wait.value).startswith("[dgxm:P")
    assert "could not confirm its retest withdrawal" in str(resolved_wait.value)
    assert "recorded no verdict" not in str(resolved_wait.value)

    # Successful withdrawal waiter still truthfully reports recorded no verdict.
    class _AcceptingLedger:
        def withdraw_retest(self, *_args):
            return True

    retest_ok = gate_retest.Retest({})
    retest_ok.opened, retest_ok.where = True, (_AcceptingLedger(), "k", "a", "c", [])
    retest_ok.tokens = [("tok-ok",)]
    retest_ok.withdraw(_lost(), origin="auto_first_use", run_id="", model="m.safetensors")
    with pytest.raises(RuntimeError) as waited_ok:
        gate_retest.waited_on_withdrawal(("tok-ok",), fsdp=True, model=fsdp_model)
    assert "recorded no verdict" in str(waited_ok.value)

    sent: list[tuple] = []
    monkeypatch.setattr(first_render, "notice", lambda *args, **kwargs: sent.append(args))
    first_render.gate_finished(None, False, True, gate_retest.outcome_of(fault_deny))
    assert "could not confirm its retest withdrawal" in sent[-1][1]
    assert "stands on disk" not in sent[-1][1] and "recorded no verdict" not in sent[-1][1]
    assert "follows the gate ledger as it stood" in sent[-1][1]
    first_render.gate_finished(None, False, True, gate_retest.outcome_of(fault_deny, fsdp=True))
    assert "under FSDP there is no stock fallback" in sent[-1][1]
    assert "follows the gate ledger as it stood" not in sent[-1][1]

    # End-to-end auto_gate passes fsdp=True to first_render.gate_finished on FSDP fleet faults.
    gate_retest.reset_fleet_aborts()
    sent.clear()
    monkeypatch.setattr(first_render, "notice", lambda *args, **kwargs: sent.append(args))
    model_f, request_f, _calls_f, _tok_f = _auto(monkeypatch, raises=_lost)
    model_f.mesh.topology_preset = "uly2+fsdp"
    monkeypatch.setattr(auto_gate, "token_resolves_fsdp", lambda _token: True)
    with pytest.raises(type(_lost())):
        common._maybe_auto_gate(model_f, request_f, {"samples": torch.zeros(1)}, 1.0, 4)
    assert any("under FSDP there is no stock fallback" in msg[1] for msg in sent)
    assert not any("follows the gate ledger as it stood" in msg[1] for msg in sent)

    # 3. On the FLEET_ABORT_LIMIT-th dispatched fault, neither told(), fleet_dispatch(), nor
    # gate_finished() may falsely promise automatic retry on the next render.
    gate_retest.reset_fleet_aborts()
    token = ("tok-cap",)
    for idx in range(gate_retest.FLEET_ABORT_LIMIT):
        r = gate_retest.Retest({})
        r.tokens, r.dispatched = [token], True
        err = _lost()
        r.withdraw(err, origin="auto_first_use", run_id="", model="m.safetensors")
        told_err = gate_retest.told(err, SimpleNamespace(
            unet_name="m.safetensors", mesh=SimpleNamespace(topology_preset="uly2+fsdp")))
        if idx + 1 < gate_retest.FLEET_ABORT_LIMIT:
            assert "runs again on the next render" in str(told_err)
        else:
            assert "paused for this combination" in str(told_err)
            assert "runs again on the next render" not in str(told_err)
            caplog.clear()
            with caplog.at_level(logging.ERROR):
                gate_retest.fleet_dispatch(
                    SimpleNamespace(unet_name="m.safetensors", mesh=SimpleNamespace(topology_preset="uly2")),
                    None, err, fsdp=False)
            assert "paused for this combination" in caplog.text
            assert "checks again" not in caplog.text
            sent.clear()
            first_render.gate_finished(None, False, True, gate_retest.outcome_of(err))
            assert "paused for this combination" in sent[-1][1] and "checks again" not in sent[-1][1]


def test_dispatched_withdrawal_cap_control_across_modes_and_pre_dispatch_exemption(monkeypatch):
    """Dispatched withdrawals count per capability across modes; pre-dispatch faults stay exempt."""
    import json

    from monarch.actor import ActorError

    from dgx_monarch.nodes.gate_fsdp import FsdpGateProofError
    from dgx_monarch.residency_mode import ComfyManagedResidencyError

    # Pre-dispatch withdrawal never increments the capability counter, regardless of repeated stalls.
    pre_tok = ("k-pre", "a", "c", json.dumps({"topology_preset": "uly2", "worker_args": {}}))
    for _ in range(4):
        r = gate_retest.Retest({})
        r.tokens, r.dispatched = [pre_tok], False
        r.withdraw(_stalled_endpoint_error(), origin="auto_first_use", run_id="", model="m")
    assert gate_retest.fleet_aborts(pre_tok) == 0

    # Two counted withdrawals reach the cap in ordinary, comfy_managed and FSDP modes, and
    # clear_fleet_aborts restores the automatic check. ``_auto`` counts each one by hand;
    # that one held read counts once is tested above.
    for mode, worker_args, fsdp_flag, cap_exc in (
        ("ordinary", {}, False, None),
        ("managed", {"comfy_managed": True}, False, ComfyManagedResidencyError),
        ("fsdp", {}, True, FsdpGateProofError),
    ):
        gate_retest.reset_fleet_aborts()
        tok = (f"k-{mode}", "a", "c", json.dumps({
            "topology_preset": "uly2+fsdp" if fsdp_flag else "uly2",
            "worker_args": worker_args,
        }))
        model, request, calls, _tok = _auto(monkeypatch, raises=_stalled_endpoint_error, token=tok)
        model.mesh.topology_preset = "uly2+fsdp" if fsdp_flag else "uly2"
        monkeypatch.setattr(auto_gate, "token_resolves_fsdp", lambda _t, f=fsdp_flag: f)
        for _ in range(gate_retest.FLEET_ABORT_LIMIT):
            if fsdp_flag:
                with pytest.raises(ActorError):
                    common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
            else:
                verdict = common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
                assert verdict == gate_inconclusive.FLEET_FAULT_DISPATCH_VERDICT
        assert gate_retest.fleet_aborts(tok) == gate_retest.FLEET_ABORT_LIMIT
        if cap_exc is None:
            verdict = common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
            assert verdict == gate_inconclusive.FLEET_FAULT_DISPATCH_VERDICT
        else:
            with pytest.raises(cap_exc):
                common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
        assert len(calls) == gate_retest.FLEET_ABORT_LIMIT
        gate_retest.clear_fleet_aborts([tok])
        assert gate_retest.fleet_aborts(tok) == 0
