"""Ordered LoRA stack file-identity helpers shared across consent registration, click, and use.

Standard library only at module scope so driver consent modules stay light and
never import torch or ComfyUI when a render carries no LoRAs.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_DISPATCH_LOCK = threading.Lock()
_DISPATCH_WAIVER_BINDINGS: dict[str, dict[str, Any]] = {}
_DISPATCH_BINDING_LIMIT = 512


def lora_names_from_stack(loras: Sequence[Any] | None) -> tuple[str, ...]:
    """Extract ordered LoRA names from a request/model LoRA stack."""
    names: list[str] = []
    for entry in loras or ():
        if isinstance(entry, Mapping):
            name = entry.get("name")
            if isinstance(name, str) and name:
                names.append(name)
        elif isinstance(entry, str) and entry:
            names.append(entry)
    return tuple(names)


def resolve_lora_names(names: Sequence[str] | None) -> tuple[str, ...]:
    """Resolve ordered LoRA names to local paths; raise FileNotFoundError if any is missing."""
    ordered = tuple(name for name in (names or ()) if isinstance(name, str) and name)
    if not ordered:
        return ()
    import folder_paths

    paths: list[str] = []
    for name in ordered:
        resolved = folder_paths.get_full_path("loras", name)
        if not resolved:
            raise FileNotFoundError(f"LoRA file could not be resolved: {name!r}")
        paths.append(str(resolved))
    return tuple(paths)


def resolve_lora_paths(loras: Sequence[Any] | None) -> tuple[str, ...]:
    """Resolve an ordered LoRA stack to local paths without importing folder_paths when empty."""
    return resolve_lora_names(lora_names_from_stack(loras))


def stack_identities(
    lora_paths: Sequence[str] | None,
    identity_fn: Callable[[str], str],
) -> tuple[str, ...]:
    """Snapshot ``identity_fn`` for each ordered LoRA path."""
    return tuple(identity_fn(str(path)) for path in (lora_paths or ()))


def current_stack_matches(
    path: str,
    file_identity: str,
    lora_paths: Sequence[str],
    lora_identities: Sequence[str],
    identity_fn: Callable[[str], str],
) -> bool:
    """True only when the checkpoint and every ordered LoRA still match their recorded identities."""
    if len(lora_paths) != len(lora_identities):
        return False
    try:
        if identity_fn(path) != file_identity:
            return False
        return all(
            identity_fn(lora_path) == expected
            for lora_path, expected in zip(lora_paths, lora_identities, strict=True)
        )
    except OSError:
        return False


def snapshots_match(snapshots: Mapping[str, Mapping[str, Any]]) -> bool:
    """True only when every bound slot snapshot still matches disk."""
    from . import consent_store

    if not snapshots:
        return False
    return all(
        current_stack_matches(
            str(snap["path"]), str(snap["file_identity"]),
            tuple(snap["lora_paths"]), tuple(snap["lora_identities"]),
            consent_store.file_identity,
        )
        for snap in snapshots.values()
    )


def bind_dispatch_waivers(
    render_id: str,
    snapshots: Mapping[str, Mapping[str, Any]],
    *,
    primary: Mapping[str, Mapping[str, str]] | None = None,
    extras: Sequence[Mapping[str, str]] | None = None,
) -> bool:
    """Record driver-local accuracy-waiver slot snapshots and exact stamped grants."""
    key = str(render_id)
    entry = {
        "snapshots": {str(slot): dict(snap) for slot, snap in snapshots.items()},
        "primary": {str(k): dict(v) for k, v in (primary or {}).items()},
        "extras": [dict(v) for v in (extras or ())],
    }
    with _DISPATCH_LOCK:
        if key not in _DISPATCH_WAIVER_BINDINGS and len(_DISPATCH_WAIVER_BINDINGS) >= _DISPATCH_BINDING_LIMIT:
            return False
        _DISPATCH_WAIVER_BINDINGS[key] = entry
    return True


def retire_dispatch_waivers(render_id: object) -> None:
    """Drop one dispatch's driver-local accuracy-waiver binding."""
    with _DISPATCH_LOCK:
        _DISPATCH_WAIVER_BINDINGS.pop(str(render_id), None)


def has_dispatch_waivers(render_id: object) -> bool:
    """True when this process holds a live accuracy-waiver binding for ``render_id``."""
    key = str(render_id or "")
    if not key:
        return False
    with _DISPATCH_LOCK:
        return key in _DISPATCH_WAIVER_BINDINGS


def clear_dispatch_waivers() -> None:
    """Forget every driver-local accuracy-waiver binding (tests)."""
    with _DISPATCH_LOCK:
        _DISPATCH_WAIVER_BINDINGS.clear()


def _resolve_current_stack(unet_name: str, lora_names: Sequence[str]) -> tuple[str, tuple[str, ...]] | None:
    """Resolve current checkpoint and ordered LoRA paths through the Worker/parity resolver."""
    from .actor.model_store import resolve_model_path

    try:
        ckpt_path = str(resolve_model_path("diffusion_models", unet_name))
        lora_paths = tuple(str(resolve_model_path("loras", name)) for name in lora_names)
    except Exception:
        return None
    return ckpt_path, lora_paths


def assert_dispatch_waivers(request: Mapping[str, Any], expected: Sequence[Mapping[str, Any]]) -> None:
    """Refuse dispatch if stamped accuracy waivers or their resolved files drifted."""
    from . import accuracy_waiver, consent_store, mesh_safety, refusal

    has_keys = accuracy_waiver.REQUEST_KEY in request or accuracy_waiver.EXTRA_REQUEST_KEY in request
    render_id = str(request.get("_dgxm_render_id") or "")
    with _DISPATCH_LOCK:
        bound = _DISPATCH_WAIVER_BINDINGS.get(render_id) if render_id else None
    if not has_keys and bound is None:
        return
    snapshots = bound.get("snapshots") if isinstance(bound, Mapping) else None
    if not isinstance(bound, Mapping) or not isinstance(snapshots, Mapping) or not snapshots:
        raise mesh_safety.ArtifactBindingError(refusal.refusal(
            refusal.RefusalClass.PHYSICS,
            "accuracy waiver dispatch lacks its bound artifact snapshot." + refusal.BINDING_ALTERNATIVE))
    primary = request.get(accuracy_waiver.REQUEST_KEY)
    extras = request.get(accuracy_waiver.EXTRA_REQUEST_KEY)
    cur_primary: object = (dict(primary) if isinstance(primary, Mapping)
                           else ({} if accuracy_waiver.REQUEST_KEY not in request else object()))
    cur_extras: object = ([dict(e) if isinstance(e, Mapping) else e for e in extras]
                          if isinstance(extras, list)
                          else ([] if accuracy_waiver.EXTRA_REQUEST_KEY not in request else object()))
    if cur_primary != bound["primary"] or cur_extras != bound["extras"]:
        raise mesh_safety.ArtifactBindingError(refusal.refusal(
            refusal.RefusalClass.PHYSICS,
            "accuracy waiver payload changed after dispatch stamping." + refusal.BINDING_ALTERNATIVE))
    required_slots: set[str] = set()
    for entry in (bound["primary"].values() if isinstance(bound["primary"], Mapping) else ()):
        required_slots.add(str(entry.get("slot") or "cond"))
    for entry in bound["extras"]:
        required_slots.add(str(entry.get("slot") or "cond"))
    if not required_slots or not required_slots.issubset(snapshots):
        raise mesh_safety.ArtifactBindingError(refusal.refusal(
            refusal.RefusalClass.PHYSICS,
            "accuracy waiver dispatch is missing a slot artifact snapshot." + refusal.BINDING_ALTERNATIVE))
    for slot, snap in snapshots.items():
        idx = 0 if slot == "cond" else 1 if slot == "uncond" else -1
        spec = request.get("model") if slot == "cond" else request.get("uncond_model") if slot == "uncond" else None
        resolved = (
            _resolve_current_stack(str(snap["unet_name"]), tuple(snap["lora_names"]))
            if idx >= 0 and isinstance(spec, Mapping) else None
        )
        if (idx < 0 or idx >= len(expected) or not isinstance(spec, Mapping) or resolved is None
                or spec.get("unet_name") != snap.get("unet_name")
                or lora_names_from_stack(spec.get("loras")) != snap.get("lora_names")
                or mesh_safety.request_combo_key(dict(spec)) != snap.get("combo_key")
                or expected[idx].get("digest") != snap.get("artifacts")
                or not current_stack_matches(
                    str(snap["path"]), str(snap["file_identity"]),
                    tuple(snap["lora_paths"]), tuple(snap["lora_identities"]),
                    consent_store.file_identity)
                or not current_stack_matches(
                    resolved[0], str(snap["file_identity"]),
                    resolved[1], tuple(snap["lora_identities"]),
                    consent_store.file_identity)):
            raise mesh_safety.ArtifactBindingError(refusal.refusal(
                refusal.RefusalClass.PHYSICS,
                f"accuracy waiver for {slot} slot no longer matches the current model/LoRA files."
                + refusal.BINDING_ALTERNATIVE))
