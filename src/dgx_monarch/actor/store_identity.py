"""Bounded artifact identities used by the worker model-store cache."""
from __future__ import annotations

import socket
from collections.abc import Callable
from typing import Any

from .failure import mark_rank


def build_request_artifact_identity(
    unet_name: str,
    lora_stack: list[dict] | None,
    resolver: Callable[[str, str], str],
) -> dict:
    """Build bounded fingerprints for the checkpoint/LoRAs a request consumes."""
    from ..gate_ledger import artifact_set_signature, artifact_signature, comfy_commit

    artifacts = [{
        "kind": "diffusion_models",
        "name": unet_name,
        "signature": artifact_signature(resolver("diffusion_models", unet_name)),
    }]
    for entry in lora_stack or []:
        name = str(entry["name"])
        artifacts.append({
            "kind": "loras",
            "name": name,
            "signature": artifact_signature(resolver("loras", name)),
        })
    unresolved = [
        f"{item['kind']}/{item['name']}"
        for item in artifacts
        if item["signature"] in {"unreadable", "unstable"}
    ]
    if unresolved:
        raise RuntimeError(
            "cannot establish a stable model artifact identity for "
            + ", ".join(unresolved)
        )
    digest = artifact_set_signature(item["signature"] for item in artifacts).current
    return {"digest": digest, "comfy": comfy_commit(), "artifacts": artifacts}


def opened_stat_keys(unet_name: str, lora_stack: list[dict] | None,
                     resolver: Callable[[str, str], str]) -> tuple:
    """The stat keys of the checkpoint and each LoRA, in the identity's order, as a
    load or swap is about to read them (resident-adoption evidence binds to these)."""
    from ..gate_artifacts import opened_stat_keys as keys

    def resolved(kind: str, name: str) -> str | None:
        try:
            return resolver(kind, name)
        except Exception:  # no key binds nothing: the evidence then refuses that file
            return None

    return keys([resolved("diffusion_models", unet_name),
                 *(resolved("loras", str(entry.get("name"))) for entry in lora_stack or [])])


def swapped_stat_keys(stored: Any, unet_name: str, lora_stack: list[dict] | None) -> tuple:
    """A swap re-reads only the new stack: the checkpoint keeps the key its load read."""
    from .model_store import resolve_model_path

    kept = tuple(getattr(stored, "artifact_stat_keys", ()) or ())
    return (kept[0] if kept else None,
            *opened_stat_keys(unet_name, lora_stack, resolve_model_path)[1:])


def base_artifact_identity(identity: dict) -> tuple | None:
    """Checkpoint/Comfy portion of a request identity (LoRAs excluded)."""
    artifacts = identity.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return None
    return identity.get("comfy"), artifacts[0]


def assert_stable_identity(current: dict, expected: dict, phase: str) -> None:
    if current != expected:
        from ..mesh_safety import ArtifactBindingError

        raise ArtifactBindingError(f"model/LoRA identity changed while {phase}")


def identity_reply(worker: Any, model_specs: list[dict],
                   identity: Callable[[str, list[dict] | None], dict]) -> dict:
    """The ``artifact_identity`` endpoint's reply: this box's identity for each spec.

    A spec whose file this box cannot read raises, and the error carries this
    rank's mark (``failure.mark_rank``) so the driver can say which box lacks it.
    """
    try:
        return {
            "host": socket.gethostname(),
            "rank": worker.rank,
            "artifact_sets": [identity(spec["unet_name"], spec.get("loras"))
                              for spec in model_specs],
        }
    except Exception as exc:
        mark_rank(worker, exc)
        raise
