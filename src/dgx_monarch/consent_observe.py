"""Turn worker refusal descriptors, and the Old model in the way refusal, into panel cards.

Pending collection, bound RPC calls and the cross-rank capacity agreement all
route here. A refusal with no consent descriptor raises no card. The
cross-residency gate's stock leg loads under explicit stock, so its capacity
refusal carries none; the ceremony records it in the gate ledger instead, as a
CAPACITY cross-mode verdict and, when the slab leg's certificates and the
refusal's measured numbers are both complete, a certificate row
(``gate_audit.record_ceremony_certificate``). Card registration
is best effort and must never replace the typed refusal; incomplete local
identity grants nothing. A card carries the load scope of the policy the
offering actors ran, the scope the loader node stamps on its own card, so the
panel reads quarantine for an actor's offer exactly as for the loader's.
"""
from __future__ import annotations

import inspect
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from . import consent_descriptor, consent_pending, consent_stack_identity, consent_store
from .log import get_logger

log = get_logger(__name__)
_DISPATCH_CTX = threading.local()


@contextmanager
def dispatch_capability_context(context: Mapping[str, Any] | None) -> Iterator[None]:
    """Bind the current render's Gate capability context during synchronous capacity prequotes."""
    previous = getattr(_DISPATCH_CTX, "value", None)
    _DISPATCH_CTX.value = dict(context) if isinstance(context, Mapping) else None
    try:
        yield
    finally:
        _DISPATCH_CTX.value = previous


def current_dispatch_capability_context() -> dict[str, Any] | None:
    value = getattr(_DISPATCH_CTX, "value", None)
    return dict(value) if isinstance(value, Mapping) else None


def _accepted_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    if not kwargs:
        return {}
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return kwargs
    accepted = {
        p.name for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {k: v for k, v in kwargs.items() if k in accepted}


def observe_for_dispatch(
    exc: object,
    worker_args: object = None,
    *,
    residency_mode: str | None = None,
    capability_context: Mapping[str, Any] | None = None,
    observer: Any = None,
) -> dict[str, Any] | None:
    """Forward only dispatch context accepted by ``observer`` so legacy stubs stay compatible."""
    fn = observe_refusal if observer is None else observer
    cap = capability_context if capability_context is not None else current_dispatch_capability_context()
    kwargs: dict[str, Any] = {}
    if residency_mode is not None:
        kwargs["residency_mode"] = residency_mode
    if cap is not None:
        kwargs["capability_context"] = cap
    filtered = _accepted_kwargs(fn, kwargs)
    if filtered:
        return fn(exc, worker_args, **filtered)
    return fn(exc, worker_args)


def _local_path(unet_name: str) -> str | None:
    """Resolve the refused checkpoint in the driver's local model tree."""
    import folder_paths

    path = folder_paths.get_full_path("diffusion_models", unet_name)
    return str(path) if path else None


def _artifacts(path: str, unet_name: str = "", lora_names: Sequence[str] = (),
               lora_paths: Sequence[str] = ()) -> Any:
    """Build the ordered checkpoint + LoRA artifact-set digest named by the refusal."""
    from .gate_artifacts import refuse_unresolved
    from .gate_ledger import artifact_set_signature, artifact_signature

    labelled = [(f"diffusion_models/{unet_name or path}", artifact_signature(path))]
    for name, lora_path in zip(lora_names, lora_paths, strict=True):
        labelled.append((f"loras/{name}", artifact_signature(lora_path)))
    refuse_unresolved(labelled)
    return artifact_set_signature(sig for _label, sig in labelled)


def refusal_text(exc: object) -> str:
    """Read the inner refusal without formatting the ActorError wrapper."""
    inner = getattr(exc, "exception", None)
    target = exc if inner is None else inner
    try:
        return target if isinstance(target, str) else str(target)
    except Exception:  # An unreadable message cannot carry usable authority.
        return ""


def _already_granted(kind: str, path: str, memo_context: dict[str, Any],
                     lora_paths: Sequence[str] = ()) -> bool:
    """Return whether this exact class-K question already has a memo."""
    from .consent_kinds import KIND_SPECS

    spec = KIND_SPECS.get(kind)
    if spec is None or spec.refusal_class != "K":
        return False
    try:
        return (consent_store.lookup(kind, path, memo_context, lora_paths=lora_paths)
                if lora_paths else consent_store.lookup(kind, path, memo_context)) is not None
    except Exception as exc:
        log.warning("consent memo lookup failed while raising a card (%r)", exc)
        return False


def _has_exact_slab_pass(combo_key: str, artifacts: Any,
                         capability_context: Mapping[str, Any] | None) -> bool | None:
    """Return True if an authoritative exact slab PASS exists, False if proven absent, None if unreadable."""
    try:
        import json

        import folder_paths

        from .gate_ledger import GateLedger, GateLedgerView, comfy_commit

        ledger = GateLedger(folder_paths.get_output_directory())
        comfy = comfy_commit()
        if isinstance(capability_context, Mapping):
            slab_ctx = dict(capability_context)
            slab_ctx["worker_args"] = {**dict(slab_ctx.get("worker_args") or {}), "slab_weights": True}
            lookup = ledger.lookup_with_integrity(combo_key, artifacts, comfy, slab_ctx)
            if lookup.state == "pass":
                return True
            return None if not lookup.session_pass_safe else False
        view = GateLedgerView.from_ledger(ledger)
        if view.last_damage_line:
            return None
        if not comfy or comfy == "unknown":
            return False
        slab_contexts: list[str] = []
        seen_contexts: set[str] = set()
        for _line, entry in reversed(view.entries):
            if entry.get("key") != combo_key or not GateLedger._artifact_matches(entry, artifacts):
                continue
            raw_ctx = entry.get("capability_context")
            if not isinstance(raw_ctx, str) or raw_ctx in seen_contexts:
                continue
            seen_contexts.add(raw_ctx)
            parsed = json.loads(raw_ctx)
            if isinstance(parsed, dict) and isinstance(parsed.get("worker_args"), dict):
                if parsed["worker_args"].get("slab_weights") is True:
                    slab_contexts.append(raw_ctx)
        unreadable = False
        for raw_ctx in slab_contexts:
            lookup = ledger.lookup_with_integrity(combo_key, artifacts, comfy, raw_ctx)
            if lookup.state == "pass":
                return True
            if not lookup.session_pass_safe:
                unreadable = True
        return None if unreadable else False
    except Exception:
        return None


def _suppress_useless_rescue(
    descriptor: consent_descriptor.ConsentDescriptor,
    combo_key: str,
    artifacts: Any,
    scope: dict[str, Any] | None,
    lora_paths: Sequence[str],
    *,
    auto_gate: str | None,
    residency_mode: str | None,
    capability_context: Mapping[str, Any] | None,
) -> bool:
    """Suppress only rescue offers demonstrated useless by quarantine or Gate rules."""
    if descriptor.kind != consent_descriptor.KIND_RESCUE_SLAB:
        return False
    from .mesh_residency import RESIDENCY_MODE_CAPACITY_CONSENT
    from .nodes import consent_quarantine

    decision = consent_quarantine.quarantine_decision_for_load(combo_key, artifacts, scope)
    if decision.state in ("fail", "denied"):
        log.warning("suppressing %s card for %s: %s",
                    descriptor.kind, descriptor.unet_name, decision.reason)
        return True
    first_use_active = (
        auto_gate == "first_use"
        if auto_gate is not None
        else residency_mode in ("stock", "required", RESIDENCY_MODE_CAPACITY_CONSENT)
    )
    if lora_paths and first_use_active:
        has_pass = _has_exact_slab_pass(combo_key, artifacts, capability_context)
        if has_pass is False:
            log.warning(
                "suppressing %s card for %s with %d LoRA(s): auto_gate=first_use requires "
                "an exact Gate PASS before slab residency can be authorized for a LoRA stack",
                descriptor.kind, descriptor.unet_name, len(lora_paths))
            return True
    return False


def observe_refusal(
    exc: object,
    worker_args: object = None,
    *,
    auto_gate: str | None = None,
    residency_mode: str | None = None,
    capability_context: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Register and return the requested card, or return None.

    ``worker_args`` is the policy the refusing actors ran (the handle's
    ``active_worker_args``); the card's scope is its slab-resident load.
    """
    try:
        from .old_model import OldModelRefusal

        if isinstance(exc, OldModelRefusal):
            from .nodes import old_model_clear

            return old_model_clear.observe(exc)
        text = refusal_text(exc)
        if consent_descriptor.DESCRIPTOR_BEGIN not in text:
            return None
        descriptor = consent_descriptor.parse(text)
        if descriptor is None or not consent_descriptor.valid_kind(descriptor.kind):
            return None
        path = _local_path(descriptor.unet_name)
        if path is None:
            log.warning("consent offer names %r, which this driver cannot resolve",
                        descriptor.unet_name)
            return None
        lora_names = tuple(descriptor.lora_names)
        try:
            ckpt_identity = consent_store.file_identity(path)
            lora_paths = consent_stack_identity.resolve_lora_names(lora_names)
            lora_identities = consent_stack_identity.stack_identities(
                lora_paths, consent_store.file_identity)
        except OSError as exc_lora:
            log.warning("consent offer for %s names unreadable model/LoRA stack (%s)",
                        descriptor.unet_name, exc_lora)
            return None
        memo_context = dict(descriptor.memo_context or {})
        if not memo_context:
            log.warning(
                "a worker raised a consent offer for %s with no memo context, so this "
                "driver cannot key a grant; the refusal stands and no card was raised. "
                "This is version skew: restart the Worker service (`dgxm restart`) so both "
                "sides run one build", descriptor.unet_name)
            return None
        if _already_granted(descriptor.kind, path, memo_context, lora_paths=lora_paths):
            log.warning("%s is already granted for %s in this context; the refusal "
                        "stands for this render and no card was raised",
                        descriptor.kind, descriptor.unet_name)
            return None
        artifacts = _artifacts(path, descriptor.unet_name, lora_names, lora_paths)
        combo_key = str(memo_context.get("combo_key", ""))
        scope = consent_pending.load_scope(worker_args if isinstance(worker_args, dict) else None)
        if _suppress_useless_rescue(
            descriptor, combo_key, artifacts, scope, lora_paths,
            auto_gate=auto_gate, residency_mode=residency_mode,
            capability_context=capability_context,
        ):
            return None
        card = consent_pending.register_pending(
            consent_pending.descriptor_from_refusal(
                descriptor,
                path=path,
                combo_key=combo_key,
                artifacts=artifacts.current,
                artifacts_legacy=artifacts.legacy,
                artifacts_legacy_complete=artifacts.legacy_complete,
                memo_context=memo_context,
                loras=len(lora_paths),
                file_identity=ckpt_identity,
                lora_paths=lora_paths,
                lora_identities=lora_identities,
                scope=scope,
            ))
        if card is not None:
            log.info("consent card raised for %s (%s)", descriptor.unet_name, descriptor.kind)
        return card
    except Exception as exc_info:  # Card registration must not replace the refusal.
        log.warning("worker consent offer not turned into a card (%r)", exc_info)
        return None
