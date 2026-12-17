"""A previous positive decision cannot replace a current driver check."""
from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dgx_monarch import gate_ledger, mesh_residency, mesh_safety, runtime_provenance
from dgx_monarch.actor import model_store
from dgx_monarch.mesh_safety import ArtifactBindingError
from dgx_monarch.nodes import (
    dual_bake_candidate,
    gate,
    gate_identity,
    gate_inconclusive,
    gate_process_state,
    gate_process_verdicts,
    in_place_bake_permission,
)
from dual_bake_examples import canonical, example, signature

_FLAG = "_dgxm_in_place_bake_proven"
_CANDIDATE = "_dgxm_dual_bake_candidate"
_BINDING = "_dgxm_dual_bake_binding"


def _row(token, verdict):
    key, digest, commit, context, source, protocol, version = token
    return canonical({"key": key, "artifacts": digest, "comfy": commit, "verdict": verdict,
                      "capability_context": context, "dgx_source": source,
                      "gate_protocol": int(protocol), "dgx_monarch": version}).encode()


@pytest.fixture
def decision(monkeypatch):
    case = example()
    candidate = json.loads(case.candidate)
    token = candidate["gate_token"]
    rows = [_row(token, "PASS")]
    requested = candidate["context"]
    physical = {name: requested[name] for name in (
        "mesh_mode", "config_source", "config_fingerprint", "hosts", "gpus_per_host", "runtime")}
    physical["physical_world"] = requested["world"]
    policy = requested["worker_args"]
    topology = requested["resolved_topology"]
    handle = SimpleNamespace(
        world=requested["world"], active_worker_args=policy.copy(), setup_generation=3,
        setup_key=tuple(case.context["setup_key"]), topology=SimpleNamespace(**topology),
        worker_args_key=tuple(tuple(row) for row in case.context["worker_args_key"]))
    mesh = SimpleNamespace(handle=handle, worker_args=policy, topology_preset="local",
                           attention="TORCH_FLASH", sync_ulysses=True, auto_gate="first_use")
    first = case.facts["specs"][0]
    model = SimpleNamespace(**first, mesh=mesh, request_dict=lambda: deepcopy(first))
    reads = []
    sampled = []
    contents = {}
    build = {"source": token[4], "comfy": token[2]}

    def read(path):
        reads.append(path)
        assert not gate_process_state._AUTO_GATE_LOCK.locked()
        assert not gate_inconclusive._LOCK.locked()
        return rows.copy()

    def sample(name):
        sampled.append(name)
        return signature(contents.get(name, name))

    for module in (gate_identity, gate, mesh_residency, mesh_safety):
        monkeypatch.setattr(module, "physical_capability_context", lambda handle: deepcopy(physical))
    monkeypatch.setattr(gate, "_ledger_dir", lambda: "synthetic")
    monkeypatch.setattr(gate_ledger.gate_ledger_io, "read_lines", read)
    monkeypatch.setattr(gate_ledger, "artifact_signature", sample)
    monkeypatch.setattr(gate_ledger, "comfy_commit", lambda: build["comfy"])
    monkeypatch.setattr(runtime_provenance, "cached_dgx_source_manifest_sha256", lambda: build["source"])
    monkeypatch.setattr(model_store, "resolve_model_path", lambda kind, name: name)
    monkeypatch.setattr(gate_process_state._AUTO_GATE_ACTIVE, "on", False, raising=False)
    monkeypatch.setattr(gate_process_state, "_PROCESS_GATE_DENIALS", {})
    monkeypatch.setattr(gate_process_state, "_AUTO_GATE_SESSION", {})
    monkeypatch.setattr(gate_inconclusive, "_NO_MATERIAL_TOKENS", {})
    monkeypatch.setattr(gate_inconclusive, "_KNOWN_WRONG_ABORT_TOKENS", {})

    def stamp():
        in_place_bake_permission.stamp(case.request, model, handle, resolved_topology=topology,
                                       resolved_attention="TORCH_FLASH")

    case.request.pop(_FLAG)
    case.request.pop(_CANDIDATE)
    stamp()
    assert case.request[_CANDIDATE] == case.candidate
    assert case.request[_FLAG] is True
    assert len(reads) == 1
    reads.clear()
    sampled.clear()
    return SimpleNamespace(case=case, stamp=stamp, handle=handle, physical=physical, build=build,
                           rows=rows, sampled=sampled, reads=reads, contents=contents, token=token)


def _verify(decision, phase):
    case = decision.case
    if phase == "binding":
        case.request[_BINDING] = case.binding
    return dual_bake_candidate.require_evidence(decision.handle, case.request, getattr(case, phase))


@pytest.mark.parametrize("phase", ["core", "binding"])
def test_matching_evidence_is_checked_again_without_mutating_the_wire(decision, phase):
    case = decision.case
    before = deepcopy(case.request)
    if phase == "binding":
        before[_BINDING] = case.binding
    assert _verify(decision, phase) is None
    assert case.request == before
    assert len(decision.reads) == 1
    assert decision.sampled == ["base.sft", "one.sft", "other.sft", "two.sft", "three.sft"]


@pytest.mark.parametrize("origin", ["ledger", "session"])
@pytest.mark.parametrize("target", ["pair", "cond", "uncond"])
@pytest.mark.parametrize("switch", ["on", "auto", "absent"])
def test_every_late_veto_blocks_an_earlier_seal_and_clears_a_retry(decision, origin, target, switch):
    case = decision.case
    token = decision.token.copy()
    if target != "pair":
        slot = int(target == "uncond")
        token[0] = mesh_residency.request_combo_key(case.facts["specs"][slot])
        token[1] = case.facts["artifact_sets"][slot]["digest"]
    context = json.loads(token[3])
    if switch == "absent":
        del context["worker_args"]["lora_low_rss"]
    elif switch == "auto":
        context["worker_args"]["lora_low_rss"] = "auto"
    token[3] = canonical(context)
    if origin == "ledger":
        decision.rows.append(_row(token, "FAIL"))
    else:
        gate_process_verdicts.record_process_gate_verdicts([tuple(token)], "FAIL")
    with pytest.raises(ArtifactBindingError):
        _verify(decision, "binding")
    decision.stamp()
    assert {_FLAG, _CANDIDATE, _BINDING}.isdisjoint(case.request)


@pytest.mark.parametrize("phase", ["core", "binding"])
@pytest.mark.parametrize("change", [
    lambda d: d.contents.update({"base.sft": "changed"}),
    lambda d: d.contents.update({"three.sft": "changed"}),
    lambda d: d.physical.update(config_fingerprint="other"),
    lambda d: d.physical["runtime"].update(torch="2"),
    lambda d: d.build.update(source="b" * 64),
    lambda d: d.build.update(comfy="def56789"),
    lambda d: d.rows.clear(),
    lambda d: d.rows.append(b"{"),
    lambda d: d.case.request["uncond_model"]["loras"][0].update(strength=1.0000001),
    lambda d: d.case.request["model"]["options"].update(dtype="bf16"),
])
def test_fresh_evidence_cannot_rebind_an_existing_operation(decision, change, phase):
    change(decision)
    with pytest.raises(ArtifactBindingError):
        _verify(decision, phase)


def test_a_restore_during_the_read_invalidates_even_equal_verdicts(decision, monkeypatch):
    saved = gate_process_verdicts.snapshot_process_gate_verdicts([tuple(decision.token)])
    read = gate_ledger.gate_ledger_io.read_lines

    def restore(path):
        result = read(path)
        gate_process_verdicts.restore_process_gate_verdicts(saved)
        return result

    monkeypatch.setattr(gate_ledger.gate_ledger_io, "read_lines", restore)
    with pytest.raises(ArtifactBindingError):
        _verify(decision, "binding")
    assert len(decision.reads) == 1


@pytest.mark.parametrize("outcome", ["success", "missing", "ceremony"])
def test_restamping_discards_every_old_seal_even_on_a_failed_capture(decision, outcome, monkeypatch):
    request = decision.case.request
    request[_BINDING] = decision.case.binding
    if outcome == "missing":
        def missing(kind, name):
            raise OSError("unavailable")

        monkeypatch.setattr(model_store, "resolve_model_path", missing)
    elif outcome == "ceremony":
        monkeypatch.setattr(gate_process_state._AUTO_GATE_ACTIVE, "on", True)
    decision.stamp()
    assert _BINDING not in request
    if outcome == "success":
        assert request[_CANDIDATE] == decision.case.candidate
        assert request[_FLAG] is True
    else:
        assert {_FLAG, _CANDIDATE}.isdisjoint(request)
