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

def _fault_at(monkeypatch, tmp_path, where):
    renders = [torch.zeros(1), torch.zeros(1), torch.zeros(1)]
    worker_args = dict(SLAB_ON if where == "cross" else LAZY)
    cycle = None
    if where == "stock":
        renders[0] = _lost()
    elif where == "swap":
        cycle = _lost()
    elif where == "lineage":
        renders[1] = _lost()
    elif where == "cross":
        renders[2] = _lost()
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

def _auto(monkeypatch, *, raises=None, context_raises=None):
    token = ("auto-token",)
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
    monkeypatch.setattr(auto_gate, "token_resolves_fsdp", lambda _token: True)
    for _ in range(gate_retest.FLEET_ABORT_LIMIT):
        with pytest.raises(worker_loss.WorkerLostError):
            common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
    with pytest.raises(FsdpGateProofError) as raised:
        common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
    assert calls == [1, 1]  # no third ceremony
    text = str(raised.value)
    assert text.startswith("[dgxm:P") and "twice in a row" in text
    assert FSDP_UNPROVEN_ALTERNATIVES in text
    assert model.mesh.worker_args == SLAB_ON


@pytest.mark.parametrize(("withdrew", "fsdp"), [(True, False), (False, False), (True, True)])
def test_a_render_that_waited_for_a_withdrawn_check_follows_the_ledger(
        monkeypatch, withdrew, fsdp):
    """A render that waited on another thread's check reads that the check
    withdrew: it follows the ledger, or under FSDP refuses class P; a check
    that ended without a verdict for another cause keeps today's ERROR."""
    import threading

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

    timer = threading.Timer(0.2, owner)
    timer.start()
    try:
        if fsdp:
            with pytest.raises(FsdpGateProofError) as raised:
                common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
            assert str(raised.value).startswith("[dgxm:P") and "waited for" in str(raised.value)
        else:
            verdict = common._maybe_auto_gate(model, request, {"samples": torch.zeros(1)}, 1.0, 4)
            assert verdict == (gate_inconclusive.FLEET_FAULT_DISPATCH_VERDICT if withdrew else "ERROR")
    finally:
        timer.join()
    assert calls == []  # the waiter runs no check of its own


def test_a_withdrawal_the_ledger_did_not_take_says_the_denial_stands(caplog):
    class Ledger:
        def withdraw_retest(self, *_args):
            return False

    retest = gate_retest.Retest({})
    retest.opened, retest.where = True, (Ledger(), "k", "a", "c", [])
    with caplog.at_level(logging.ERROR):
        retest.withdraw(_lost(), origin="auto_first_use", run_id="", model="m")
    said = " ".join(record.getMessage() for record in caplog.records)
    assert "denial stands" in said and "its retest withdrawn" not in said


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
