"""Checked stock loads and swaps at the model store's consumption boundaries."""
from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from .. import capacity_classic_bake, dual_bake_binding, refusal
from ..mesh_safety import ArtifactBindingError
from . import dual_open as opens


@dataclass(eq=False)
class _Grant:
    request: Any
    scope: opens.Scope | None
    slot: str | None
    dual: bool
    live: bool


_building: ContextVar[opens.Build | None] = ContextVar("stock_stack_build", default=None)
_permission: ContextVar[_Grant | None] = ContextVar("stock_bake_permission", default=None)


@contextmanager
def permission(request: Any) -> Iterator[None]:
    """The original request, revalidated after dispatch, authorizes one store call."""
    from . import dual_bake_use

    dual = dual_bake_use.require_permission(request)
    single = (isinstance(request, dict) and request.get("uncond_model") is None
              and dual_bake_binding.BINDING not in request
              and request.get(capacity_classic_bake.IN_PLACE_BAKE_PROVEN) is True)
    scope = opens.current()
    grant = _Grant(request, scope, scope.active if scope is not None else None, dual, dual or single)
    token = _permission.set(grant)
    try:
        yield
    finally:
        grant.live = False
        _permission.reset(token)


def permitted() -> bool:
    scope = opens.current()
    grant = _permission.get()
    if grant is None or not grant.live or grant.scope is not scope:
        return False
    if scope is None:
        return True
    return (grant.dual and scope.valid and scope.active is not None and scope.active == grant.slot
            and scope.projection is not None and not scope.complete)


def check_guard(scope: opens.Scope, *, effect: bool = False) -> None:
    """A checked pair alone can observe an ordinary load, never authorize a bake."""
    grant = _permission.get()
    if grant is not None:
        from . import dual_bake_use

        opens._require(grant.live and grant.dual and grant.scope is scope and grant.slot == scope.active)
        if grant.slot is None:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "missing stock load slot." + refusal.BINDING_ALTERNATIVE))
        dual_bake_use.require_active(scope, grant.request, grant.slot)
    elif effect:
        opens._require(not scope.managed and scope.guard is None)
    elif scope.guard is not None:
        # The use also checks preparation and the gap between the two store calls.
        scope.guard()


def guard(*, bake: bool = False) -> None:
    scope = opens.current()
    if scope is None:
        grant = _permission.get()
        opens._require(grant is None or not grant.dual)
        return
    scope.check_active()
    opens._require(not bake or permitted())
    scope.check(effect=True)


def match(store: Any, slot: str, name: str, options: Any, stack: Any, fsdp: bool, consent: Any) -> None:
    scope = opens.current()
    if scope is not None:
        opens._require(not fsdp and consent is None)
        check_guard(scope, effect=True)
        scope.match(store, slot, name, options, stack)


def drop(store: Any, slot: str) -> None:
    guard()
    store._drop(slot)
    scope = opens.current()
    if scope is not None:
        scope.dropped(slot)


def revoke(stored: Any) -> None:
    pin = getattr(stored, "stock_pin", None)
    if pin is not None:
        pin.revoked = True


def _ordinary(store: Any, name: str, options: Any, stack: Any, identity: dict) -> tuple | None:
    """Record actual opens on an eligible eager stock load, without granting a bake."""
    if (getattr(store, "slab_weights", None) is not False
            or getattr(store, "lora_low_rss", None) is not False
            or sys.platform != "linux" or "comfy.memory_management" not in sys.modules
            or "safetensors" not in sys.modules or not isinstance(identity, dict) or not identity.get("comfy")
            or identity["comfy"] == "unknown"):
        return None
    try:
        backend = opens._backend()
        if backend is not None and getattr(opens._files, "available", True):
            spec = {"unet_name": name, "options": options, "loras": stack or []}
            sources = opens._sources(spec, identity, identity["comfy"])
            if sources:
                return backend, opens._load_spec(spec), sources
    except (AttributeError, KeyError, TypeError, ValueError, OSError, ArtifactBindingError):
        return None
    return None


def requires_fresh(store: Any, held: Any, name: str, options: Any, stack: Any, identity: dict) -> bool:
    """Change readers before building a stack, never publish clones of a revoked factory."""
    pin = getattr(held, "stock_pin", None)
    if pin is None or opens.current() is not None:
        return False
    proof = getattr(held, "opened_proof", None)
    if proof is None or pin.revoked or not pin.owns(held, proof):
        return True
    try:
        pin.verify()
        opens.verify_sources(proof.sources[1:])
    except (ArtifactBindingError, ImportError, AttributeError):
        return True
    facts = _ordinary(store, name, options, stack, identity)
    return facts is None or facts[0] != pin.backend or facts[2][0] != pin.source


def why_fresh(store: Any) -> str:
    """Why ``requires_fresh`` set the held copy aside, for the log line above its reload."""
    if getattr(store, "slab_weights", None) is not False or getattr(store, "lora_low_rss", None) is not False:
        return ("the copy it holds was opened with slab_weights and lora_low_rss off, and that checked "
                "file reader serves no other residency setting")
    return ("the checked file reader of the copy it holds no longer matches this request: a file, the "
            "reader or the LoRA stack changed")


def fresh_pin(store: Any, slot: str, name: str, options: Any, stack: Any, identity: dict,
              path: str, eligible: bool, handoff: list[Any]) -> tuple[opens.Pin, str, tuple] | None:
    scope = opens.current()
    if scope is not None:
        item = scope.match(store, slot, name, options, stack)
        opens._require(eligible and item.sources[0].path == path)
        backend, spec, sources = scope.pair.backend, item.spec, item.sources
    else:
        # An unbound single-model fallback is loading a bare base for a stack
        # whose format this nested call cannot prove. Keep its ordinary factory.
        if not stack and permitted():
            return None
        facts = _ordinary(store, name, options, stack, identity) if eligible else None
        if facts is None or facts[2][0].path != path:
            return None
        backend, spec, sources = facts
    pin = opens.Pin(sources[0], backend)
    pin.acquire(handoff)
    return pin, spec, sources


def swap(store: Any, slot: str, held: Any, name: str, stack: Any, identity: dict) -> opens.Build | None:
    scope = opens.current()
    pin = getattr(held, "stock_pin", None)
    proof = getattr(held, "opened_proof", None)
    if scope is not None:
        item = scope.pair.slots[scope.index]
        options = scope.projection[1] if scope.projection is not None else json.loads(item.spec)[1]
        scope.match(store, slot, name, options, stack)
        opens._require(held is store._stored(slot) and proof is item.resident and pin is not None)
        if pin is None:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "stock reader pin missing during swap." + refusal.BINDING_ALTERNATIVE))
        return opens.Build(slot, item.spec, item.sources, pin)
    if pin is None:
        return None
    opens._require(proof is not None and not pin.revoked and pin.owns(held, proof))
    if proof is None:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "stock reader proof missing during swap." + refusal.BINDING_ALTERNATIVE))
    _, options, _ = json.loads(proof.spec)
    facts = _ordinary(store, name, options, stack, identity)
    if facts is None or facts[0] != pin.backend or facts[2][0] != pin.source:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "stock reader changed while preparing a stack swap." + refusal.BINDING_ALTERNATIVE))
    return opens.Build(slot, facts[1], facts[2], pin)


@contextmanager
def building(build: opens.Build | None) -> Iterator[None]:
    guard()
    token = _building.set(build)
    try:
        yield
        guard()
    finally:
        _building.reset(token)


def publish(held: Any, build: opens.Build | None) -> None:
    if build is None:
        if getattr(held, "opened_proof", None) is not None:
            held.opened_proof = None
        return
    opens._require(held.artifact_stat_keys == tuple(source.key for source in build.sources))
    opens.verify_sources(build.sources[1:])
    build.pin.revoked = True
    held.stock_pin = build.pin
    build.publish(held)


def adopted(slot: str, held: Any, *, reuse: bool = False) -> None:
    scope = opens.current()
    if scope is not None:
        scope.adopted(slot, held.opened_proof, reuse=reuse)
    if not reuse and getattr(held, "opened_proof", None) is not None:
        held.stock_pin.revoked = False


def build_active(store: Any, base_patcher: Any, lora_stack: list[dict] | None) -> Any:
    """Apply each occurrence in order, through its own pin when the load is checked."""
    import comfy.sd as comfy_sd
    import comfy.utils as comfy_utils

    from .model_store import resolve_model_path

    build = _building.get()

    if lora_stack and getattr(base_patcher, "_dgxm_fsdp", False):
        from ..adapters.fsdp import validate_fsdp_launch_loras

        # comfy's merge cannot patch a DTensor; the shard-aware bake
        # (actor/fsdp_lora.py) can, and only under lora_low_rss.
        validate_fsdp_launch_loras(lora_stack, lora_low_rss=bool(store.lora_low_rss))

    active = base_patcher.clone()
    entries = json.loads(build.spec)[2] if build is not None else []
    for index, entry in enumerate(lora_stack or []):
        if build is None:
            lora_path = resolve_model_path("loras", entry["name"])
            lora_sd = comfy_utils.load_torch_file(lora_path, safe_load=True)
        else:
            lora_sd = build.stack_file(entry["name"], comfy_utils.load_torch_file)
            opens._require(opens._canonical(entries[index]) == opens._canonical(entry))
        if store.lora_low_rss:
            # Pre-stage the adapter tensors on the compute device: the bake
            # otherwise uploads each lora's matrices host to device once per
            # patched key (~1900 small copies on a 7-lora full-coverage stack).
            # Values are unchanged, so the bake stays identical; the memory
            # is held only until patches.clear() at bake end.
            import comfy.model_management as mm

            dev = mm.get_torch_device()
            # A per-block attention config stays on the host: ComfyUI
            # decodes its JSON with Tensor.numpy() (attention_pins.py).
            lora_sd = {k: v.to(dev) if hasattr(v, "to") and not k.endswith(".config") else v
                       for k, v in lora_sd.items()}
        active, _ = comfy_sd.load_lora_for_models(active, None, lora_sd, float(entry["strength"]), 0)
    return active
