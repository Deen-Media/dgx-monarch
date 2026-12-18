"""The ordered keys and process boundary shared by two dual Gate decisions."""
from __future__ import annotations

from typing import Any, NamedTuple

from ..gate_artifacts import refuse_unresolved
from ..gate_dual_identity import dual_identity_summary
from ..gate_ledger import ArtifactSetSignature, GateLedgerReadError, artifact_set_signature
from ..mesh_residency import request_combo_key
from . import gate_inconclusive
from . import gate_process_state as state


class Pair(NamedTuple):
    specs: list[dict]
    sets: list[dict]
    commit: str
    keys: list[tuple[str, ArtifactSetSignature]]


def capture(model: Any, uncond: dict) -> Pair:
    """Derive both single keys from the exact sets that formed the pair."""
    from . import gate_identity

    first, key, _, pair, binding = gate_identity.capture(model, uncond)
    specs = [first, binding["uncond_model_request"]]
    sets = binding["artifact_sets"]
    commit = dual_identity_summary(sets)["comfy"]
    keys = [(key, pair)]
    for spec, identity in zip(specs, sets, strict=True):
        items = identity["artifacts"]
        expected = [("diffusion_models", spec["unet_name"])]
        expected.extend(("loras", entry["name"]) for entry in spec.get("loras") or [])
        if [(item["kind"], item["name"]) for item in items] != expected:
            raise GateLedgerReadError("dual Gate artifact order changed during capture")
        refuse_unresolved((item["name"], item["signature"]) for item in items)
        signature = artifact_set_signature(item["signature"] for item in items)
        if signature.current != identity["digest"]:
            raise GateLedgerReadError("dual Gate artifact digest changed during capture")
        keys.append((request_combo_key(spec), signature))
    return Pair(specs, sets, commit, keys)


def _stores() -> tuple[dict, ...]:
    return (state._PROCESS_GATE_DENIALS, state._AUTO_GATE_SESSION,
            gate_inconclusive._NO_MATERIAL_TOKENS, gate_inconclusive._KNOWN_WRONG_ABORT_TOKENS)


class ProcessGeneration:
    """Bracket a ledger scan without holding either process lock over I/O.

    Keep the published objects alive so equal replacements still invalidate
    the decision. Values also matter when a restore or classification update
    mutates a map before publishing a new denial map.
    """

    def __init__(self) -> None:
        with state._AUTO_GATE_LOCK, gate_inconclusive._LOCK:
            self.before = [(store, store.copy()) for store in _stores()]

    def require_current(self) -> None:
        with state._AUTO_GATE_LOCK, gate_inconclusive._LOCK:
            for (original, values), current in zip(self.before, _stores(), strict=True):
                if current is not original or current != values:
                    raise GateLedgerReadError("process Gate verdicts changed during the ledger scan")
