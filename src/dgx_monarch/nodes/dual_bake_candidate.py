"""Freeze the driver's dual Gate evidence before setup and rank pricing.

The candidate describes what the Gate covered. It cannot establish the
eventual setup, rank-local file opens or the identity of a retained base.
"""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

from .. import refusal
from ..dual_bake_binding import BINDING, canonical, driver_candidate
from ..gate_ledger import GateLedger, GateLedgerView, gate_verdict_token
from ..mesh_safety import ArtifactBindingError
from ..worker_runtime import WorkerRuntimeMismatch
from . import dual_gate_read

CANDIDATE = "_dgxm_dual_bake_candidate"


def select(model: Any, uncond: dict, handle: Any, effective: dict,
           topology: Any, attention: str | None, request: dict | None) -> str | None:
    """Only the ordered pair grants. Every individual and pair FAIL vetoes."""
    from . import gate, gate_dual

    if (gate_dual.skip_reason(topology, effective) is not None
            or effective.get("safetensors_backend", "pread") != "pread"):
        return None
    requested = deepcopy(gate.gate_capability_context(
        model, handle, effective_worker_args=effective,
        resolved_topology=topology, resolved_attention=attention))
    return _evaluate(dual_gate_read.capture(model, uncond), requested, request)


def _evaluate(pair: dual_gate_read.Pair, requested: dict, request: dict | None) -> str | None:
    from . import gate
    from .common import _process_gate_verdict

    specs, sets, commit, keys = pair
    if commit == "unknown":
        return None
    generation = dual_gate_read.ProcessGeneration()
    view = GateLedgerView.from_ledger(GateLedger(gate._ledger_dir()))
    own = requested["worker_args"]
    rest = {name: value for name, value in own.items() if name != "lora_low_rss"}
    winner = None
    # The render's own settings come last: a FAIL there counts and a PASS does not.
    for args in ({**rest, "lora_low_rss": True}, {**rest, "lora_low_rss": "auto"}, rest, own):
        context = {**requested, "worker_args": args}
        for index, (combo, artifacts) in enumerate(keys):
            result = view.lookup_with_integrity(combo, artifacts, commit, context)
            if result.state in ("fail", "error"):
                return None
            token = gate_verdict_token(combo, artifacts.current, commit, context, view=view)
            if _process_gate_verdict(token) == "FAIL":
                return None
            if index == 0 and result.state == "pass" and winner is None and args is not own:
                winner = token
    if winner is None:
        return None
    if request is not None:
        current = [request.get("model", specs[0]), request.get("uncond_model")]
        if canonical(current) != canonical(specs):
            return None
    generation.require_current()
    return canonical({"specs": specs, "artifact_sets": sets, "context": requested, "gate_token": list(winner)})


def _current_candidate(handle: Any, request: dict, proof: str) -> dict:
    """Compare the proof against the real setup, including the final stock projection."""
    topology = {key: getattr(handle.topology, key) for key in ("ulysses", "ring", "cfg", "dp", "fsdp")}
    active = {
        "worker_args": handle.active_worker_args, "resolved_topology": topology, "world": handle.world,
        "resolved_attention": request["sage_kernel"], "sync_ulysses": request["sync_ulysses"],
        "mode": request["_dgxm_normal_residency_mode"],
    }
    if (type(handle.setup_key) is not tuple or type(handle.worker_args_key) is not tuple
            or not all(type(row) is tuple for row in handle.worker_args_key)):
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual bake setup is incomplete." + refusal.BINDING_ALTERNATIVE))
    context = {"active_context": active, "setup_key": list(handle.setup_key),
               "worker_args_key": [list(row) for row in handle.worker_args_key]}
    candidate, sealed = driver_candidate(
        proof, specs=[request["model"], request["uncond_model"]],
        artifact_sets=request["_dgxm_artifact_sets"], context=context,
        render_id=request["_dgxm_render_id"], setup_generation=handle.setup_generation)
    if sealed:
        if type(request.get(BINDING)) is not str or request[BINDING] != proof:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual bake seal changed during dispatch." + refusal.BINDING_ALTERNATIVE))
    elif BINDING in request:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual bake seal present before rank collection." + refusal.BINDING_ALTERNATIVE))
    if not sealed or CANDIDATE in request:
        if type(request.get(CANDIDATE)) is not str or request[CANDIDATE] != canonical(candidate):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual bake candidate changed during dispatch." + refusal.BINDING_ALTERNATIVE))
    return candidate


def require_evidence(handle: Any, request: dict, proof: str) -> None:
    """Recheck physical identity, both artifact sets and every veto outside mesh locks.

    The original requested policy and topology preset belong to the Gate
    query. The active setup can establish only their resolved projection.
    Never infer either original value from that projection.
    """
    from . import gate_identity
    from .common import _AUTO_GATE_ACTIVE

    try:
        candidate = _current_candidate(handle, request, proof)
        expected = canonical(candidate)
        if getattr(_AUTO_GATE_ACTIVE, "on", False):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual bake operation changed during dispatch." + refusal.BINDING_ALTERNATIVE))
        requested = candidate["context"]
        physical = dict(gate_identity.physical_capability_context(handle))
        physical["world"] = physical.pop("physical_world")
        if canonical(physical) != canonical({k: requested[k] for k in (
                "mesh_mode", "config_source", "config_fingerprint", "hosts", "gpus_per_host", "runtime", "world")}):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual bake physical context changed during dispatch." + refusal.BINDING_ALTERNATIVE))
        # Gate capture accepts a model's request_dict. At dispatch the graph
        # is gone and the wire holds that complete specification.
        model = SimpleNamespace(request_dict=lambda: request["model"])
        pair = dual_gate_read.capture(model, request["uncond_model"])
        if _evaluate(pair, requested, request) != expected:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual bake Gate evidence changed during dispatch." + refusal.BINDING_ALTERNATIVE))
        _current_candidate(handle, request, proof)
    except (ArtifactBindingError, WorkerRuntimeMismatch):
        raise
    except (AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "could not verify current dual bake evidence." + refusal.BINDING_ALTERNATIVE)) from exc
