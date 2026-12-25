"""Resolve class-K accuracy waivers per dispatch and stamp affected output.

Waivers ride the request, not cached worker policy, and are re-resolved for each
dispatch. Gate ceremonies never receive them because waived known-wrong math
cannot earn PASS. A permanent use row is written only when a guard uses the
waiver; dispatch facts join to the result by render id.
"""
from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any

from .. import accuracy_waiver
from ..accuracy_waiver import REQUEST_KEY, RESULT_KEY, STAMPED_RESULT_KEY
from ..log import get_logger
from ..transfer_utils import safe_call

log = get_logger(__name__)

# Render lifetime: facts needed to join a dispatch to its WAIVER use row.
# _LOCK makes each bounded table's check and insert one step.
_PENDING_AUDIT: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()
# Entries retire on every render close and on every abandoned submit. Nothing
# evicts a live one: that would lose a stamped result's mandatory use row.
_PENDING_AUDIT_LIMIT = 512


def topology_wire(topo: Any) -> dict[str, Any]:
    """Normalize topology to the shape shared by driver grants and workers."""
    if isinstance(topo, Mapping):
        return dict(topo)
    return {"ulysses": getattr(topo, "ulysses", 1), "ring": getattr(topo, "ring", 1),
            "cfg": getattr(topo, "cfg", 1), "dp": getattr(topo, "dp", 1),
            "fsdp": bool(getattr(topo, "fsdp", False))}


def _combo(unet_name: str, options: Any, path: str,
           loras: Sequence[Any]) -> tuple[str, Any]:
    from .consent_rescue import combo_identity

    return combo_identity(unet_name, options, path, loras)


def live_grants(*, path: str, combo_key: str, topo: Any, world: object,
                lora_paths: Sequence[str] = (),
                sol_kernel: str | None = None) -> dict[str, dict[str, str]]:
    """Return class-K grants for this context without writing or raising."""
    from . import attention_waiver_preflight

    return attention_waiver_preflight.resolve_live_grants(
        path=path, combo_key=combo_key, topo=topo, world=world,
        lora_paths=lora_paths, sol_kernel=sol_kernel)[0]


_FSDP_ABORT = "automatic FSDP clean-reload Gate aborted before PASS"


def ceremony_abort_reason(exc: BaseException) -> str:
    """Explain an automatic FSDP ceremony abort without raising."""
    try:
        from ..refusal import RefusalClass, parse_refusal_tag

        seen: BaseException | None = exc
        for _ in range(8):  # Bound potentially cyclic cause chains.
            if seen is None:
                break
            tag = parse_refusal_tag(str(seen))
            if tag is not None and tag.refusal_class is RefusalClass.KNOWN_WRONG:
                return (
                    f"{_FSDP_ABORT}: the class-K guard {tag.guard or 'unnamed'} "
                    "refused inside the ceremony. A ceremony renders without "
                    "accuracy waivers on purpose, so a granted waiver does not "
                    "clear it there and an fsdp topology cannot be proven for "
                    "this shape. Render it on a topology without fsdp, or, for ring_pad, at "
                    "token counts that need no divisibility padding, or, for sol_attn, with a "
                    "SAGE_* or TORCH_FLASH kernel, or, for a pinned attention kernel, on uly2+fsdp, "
                    "where dgx-monarch drops the pin (docs/TROUBLESHOOTING.md #55).")
            seen = seen.__cause__ if seen.__cause__ is not None else seen.__context__
    except BaseException as exc2:  # Diagnostics cannot replace the refusal.
        safe_call(log.warning, "ceremony abort reason not read (%r)", exc2)
    return _FSDP_ABORT


def _gate_ceremony_active() -> bool:
    try:
        from .common import _AUTO_GATE_ACTIVE

        return bool(getattr(_AUTO_GATE_ACTIVE, "on", False))
    except Exception:  # Unknown activity is treated as an active ceremony.
        return True


# Process lifetime: the class-K guard the last first-use ceremony for one
# combination refused on, keyed by that combination. A ceremony carries no
# waiver, so a guard that stops one proof render stops every later one, and the
# residency check below reads this to name the blocker.
_CEREMONY_BLOCKERS: dict[str, str] = {}
_CEREMONY_BLOCKER_LIMIT = 64


def _walk_causes(exc: BaseException):
    """Yield an exception and its bounded cause chain, oldest raise last."""
    seen: BaseException | None = exc
    for _ in range(8):  # Bound potentially cyclic cause chains.
        if seen is None:
            return
        yield seen
        seen = seen.__cause__ if seen.__cause__ is not None else seen.__context__


def blocking_guard(exc: BaseException) -> str | None:
    """The waivable class-K guard an aborted ceremony refused on, or None."""
    from ..consent_observe import refusal_text
    from ..refusal import GUARDS, RefusalClass, parse_refusal_tag

    for item in _walk_causes(exc):
        text = refusal_text(item)
        tag = parse_refusal_tag(text) if isinstance(text, str) else None
        guard = getattr(tag, "guard", None)
        spec = GUARDS.get(guard) if isinstance(guard, str) else None
        if (tag is not None and tag.refusal_class is RefusalClass.KNOWN_WRONG
                and tag.waivable and spec is not None and spec.waivable_now):
            return guard
    return None


def blocking_descriptor(exc: BaseException):
    """The consent descriptor a class-K ceremony abort carried, or None."""
    from .. import consent_descriptor
    from ..consent_observe import refusal_text

    for item in _walk_causes(exc):
        text = refusal_text(item)
        if not isinstance(text, str) or consent_descriptor.DESCRIPTOR_BEGIN not in text:
            continue
        parsed = consent_descriptor.parse(text)
        if parsed is not None and consent_descriptor.valid_kind(parsed.kind):
            return parsed
    return None


def remember_ceremony_blocker(combo_key: str, guard: str) -> None:
    """Record which class-K guard blocks this combination's ceremony."""
    if not combo_key or not guard:
        return
    with _LOCK:
        if combo_key not in _CEREMONY_BLOCKERS and len(_CEREMONY_BLOCKERS) >= _CEREMONY_BLOCKER_LIMIT:
            _CEREMONY_BLOCKERS.pop(next(iter(_CEREMONY_BLOCKERS)), None)
        _CEREMONY_BLOCKERS[combo_key] = guard


def ceremony_blocker(combo_key: object) -> str | None:
    """The remembered class-K blocker for one combination, or None."""
    return _CEREMONY_BLOCKERS.get(str(combo_key or ""))


def reset_ceremony_blockers() -> None:
    """Forget every remembered blocker (tests)."""
    _CEREMONY_BLOCKERS.clear()


def _comfy_managed(model: Any, handle: Any = None) -> bool:
    from .. import residency_mode
    from .gate_identity import resolve_effective_worker_args

    return residency_mode.requested(resolve_effective_worker_args(model, handle))


def _blocker_is_granted(descriptor: Any) -> bool:
    """Whether a live grant already answers the card this abort would offer."""
    import folder_paths

    from .. import consent_pending, consent_stack_identity

    path = folder_paths.get_full_path("diffusion_models", descriptor.unet_name)
    if not path:
        return True
    try:
        lora_paths = consent_stack_identity.resolve_lora_names(getattr(descriptor, "lora_names", ()))
    except OSError:
        return False
    return (consent_pending.resolve(kind=descriptor.kind, path=str(path),
                                    context=dict(descriptor.memo_context), lora_paths=lora_paths)
            if lora_paths else consent_pending.resolve(
                kind=descriptor.kind, path=str(path), context=dict(descriptor.memo_context))) is not None


def settle_aborted_ceremony(model: Any, exc: BaseException) -> None:
    """Record the class-K blocker and surface it when no stock fallback exists."""
    try:
        guard = blocking_guard(exc)
        descriptor = None if guard is None else blocking_descriptor(exc)
        if guard is None or descriptor is None:
            return
        remember_ceremony_blocker(str(descriptor.memo_context.get("combo_key", "") or ""), guard)
        if not _comfy_managed(model) or _blocker_is_granted(descriptor):
            return
        name = descriptor.unet_name
    except Exception as diag:  # A diagnosis never replaces the caller's answer.
        log.warning("an aborted ceremony's class-K blocker was not read (%r)", diag)
        return
    log.error("the first-use ceremony for %s refuses on the class-K guard %s, and a "
              "ceremony never renders under a waiver, so this render gets that refusal "
              "and its card instead of the comfy-managed residency refusal", name, guard)
    raise exc


def assert_ceremony_not_blocked(model: Any, handle: Any, authorization: Any) -> None:
    """Refuse a comfy-managed render whose ceremony a class-K guard blocks."""
    from .. import mesh_safety, residency_mode
    from ..refusal import RefusalClass, refusal

    if getattr(authorization, "residency_mode", "") != "stock":
        return
    try:
        if not _comfy_managed(model, handle):
            return
        guard = ceremony_blocker(mesh_safety.request_combo_key(authorization.model_request))
    except Exception as exc:  # The generic refusal still answers this render.
        log.warning("a comfy-managed ceremony blocker was not read (%r)", exc)
        return
    if guard is None:
        return
    raise residency_mode.ComfyManagedResidencyError(refusal(
        RefusalClass.PHYSICS,
        residency_mode.COMFY_MANAGED_KNOWN_WRONG_REFUSAL.format(
            guard=guard, headless=_headless_spelling(guard)),
        troubleshooting=residency_mode.TROUBLESHOOTING))


def _headless_spelling(guard: str) -> str:
    """The variable that grants this guard, for a card that has expired."""
    try:
        action = accuracy_waiver.panel_action(guard)
        return f"{action.env}={action.env_value} on the driver"
    except Exception as exc:  # An unknown guard leaves the panel as the route.
        log.debug("no headless spelling for %s (%r)", guard, exc)
        return "from the environment variable this guard's own card names"


def stamp_request(request: dict, model: Any, topo: Any, world: object, render_id: str) -> int:
    """Stamp live waivers onto one dispatch and return the count."""
    request.pop(REQUEST_KEY, None)
    request.pop(accuracy_waiver.EXTRA_REQUEST_KEY, None)
    try:
        import folder_paths

        from ..consent_stack_identity import resolve_lora_paths
        from . import attention_waiver_preflight

        unet_name = getattr(model, "unet_name", None)
        if not isinstance(unet_name, str) or not unet_name:
            return 0
        path = folder_paths.get_full_path("diffusion_models", unet_name)
        if not path:
            return 0
        options, loras = getattr(model, "options", None) or {}, getattr(model, "loras", ()) or ()
        combo, artifacts = _combo(unet_name, options, str(path), loras)
        grants, extras, by_consent, snapshots = attention_waiver_preflight.collect_dispatch_grants(
            model, request, unet_name, str(path), combo, resolve_lora_paths(loras), topo, world)
        total_grants = len(grants) + len(extras)
        if not total_grants or not attention_waiver_preflight.snapshots_match(snapshots):
            return 0
        if _gate_ceremony_active():
            log.warning("an accuracy waiver covers %s but a first-use ceremony is running; "
                        "the ceremony renders without it and the guard still refuses", unet_name)
            return 0
        cond_snap = snapshots.get("cond")
        if not _remember_audit(
            render_id, model, unet_name, str(path), combo,
            cond_snap["artifacts"] if cond_snap else artifacts, topo, world, len(loras),
            by_consent=by_consent, waiver_snapshots=snapshots,
            primary_grants=grants, extra_grants=extras,
            file_identity=cond_snap["file_identity"] if cond_snap else None,
        ):
            log.error("accuracy waiver for render %s was not dispatched because the %d-entry audit "
                      "window is full; wait for an outstanding render to close and queue again",
                      render_id, _PENDING_AUDIT_LIMIT)
            return 0
        if not attention_waiver_preflight.snapshots_match(snapshots):
            retire_audit(render_id)
            return 0
        if grants:
            request[REQUEST_KEY] = dict(grants)
        if extras:
            request[accuracy_waiver.EXTRA_REQUEST_KEY] = extras
        log.warning("render %s carries %d accuracy waiver(s) for %s: output produced under one "
                    "will be stamped rendered-under-waiver", render_id, total_grants, unet_name)
        return total_grants
    except Exception as exc:  # Store failure cannot block an unwaived render.
        log.warning("accuracy waivers not stamped onto the dispatch (%r)", exc)
        request.pop(REQUEST_KEY, None)
        request.pop(accuracy_waiver.EXTRA_REQUEST_KEY, None)
        return 0


def assert_dispatch_waivers(request: Mapping[str, Any], expected: Sequence[Mapping[str, Any]]) -> None:
    """Verify every accuracy waiver stamped on this dispatch still matches the resolved artifact snapshot."""
    from .. import consent_stack_identity

    consent_stack_identity.assert_dispatch_waivers(request, expected)


def _remember_audit(render_id: str, model: Any, unet_name: str, path: str,
                    combo: str, artifacts: Any, topo: Any, world: object, loras: int,
                    *, by_consent: dict[str, dict[str, Any]] | None = None,
                    waiver_snapshots: dict[str, dict[str, Any]] | None = None,
                    primary_grants: Mapping[str, Mapping[str, str]] | None = None,
                    extra_grants: Sequence[Mapping[str, str]] | None = None,
                    file_identity: str | None = None) -> bool:
    from .. import consent_stack_identity
    from . import attention_waiver_preflight

    attention = str(getattr(getattr(model, "mesh", None), "attention", ""))
    key = str(render_id)
    facts = attention_waiver_preflight.slot_audit_facts(
        unet_name, path, combo, artifacts, topo, world, loras, attention,
        file_identity=file_identity)
    if by_consent:
        facts["by_consent"] = by_consent
    with _LOCK:
        if key not in _PENDING_AUDIT and len(_PENDING_AUDIT) >= _PENDING_AUDIT_LIMIT:
            return False
        if waiver_snapshots and not consent_stack_identity.bind_dispatch_waivers(
            key, waiver_snapshots, primary=primary_grants, extras=extra_grants,
        ):
            return False
        _PENDING_AUDIT[key] = facts
    return True


def _stamp_identity(entry: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(entry.get("run_id", "") or ""),
        str(entry.get("guard", "") or ""),
        str(entry.get("kernel", "") or ""),
        str(entry.get("consent_id", "") or ""),
        str(entry.get("slot", "") or ""),
    )


def fold_result_stamps(results: object, *, expected_run_id: str | None = None) -> list[dict[str, Any]]:
    """Union rank-reported waiver use for this dispatch, deduplicated by run, guard, kernel, consent, and slot."""
    folded: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    if not isinstance(results, (list, tuple)):
        return []
    for row in results:
        if not isinstance(row, Mapping):
            continue
        for entry in row.get(RESULT_KEY) or ():
            if not isinstance(entry, Mapping):
                continue
            run_id = str(entry.get("run_id", "") or "")
            if expected_run_id is not None and run_id != expected_run_id:
                log.warning("ignoring foreign waiver stamp for run %r (expected %r)",
                            run_id, expected_run_id)
                continue
            guard = str(entry.get("guard", "") or "")
            ident = _stamp_identity(entry)
            if guard and ident not in folded:
                folded[ident] = dict(entry)
    return [folded[ident] for ident in sorted(folded)]


def validate_inherited_stamps(source: object) -> list[dict[str, Any]]:
    """Validate input-latent waiver provenance and mark it inherited."""
    if not isinstance(source, Mapping) or STAMPED_RESULT_KEY not in source:
        return []
    entries = source[STAMPED_RESULT_KEY]
    if type(entries) not in (list, tuple):
        raise RuntimeError("inherited waiver provenance must be a list or tuple")
    carried: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise RuntimeError(f"inherited waiver provenance entry {index} must be a mapping")
        normalized = dict(entry)
        run_id, guard = normalized.get("run_id"), normalized.get("guard")
        if not isinstance(run_id, str) or not run_id or not isinstance(guard, str) or not guard:
            raise RuntimeError(
                f"inherited waiver provenance entry {index} must carry nonempty string 'run_id' and 'guard'")
        identity = _stamp_identity(normalized)
        if identity in seen:
            continue
        seen.add(identity)
        normalized["inherited"] = True
        carried.append(normalized)
    return carried


def prepare_result_stamps(
    results: object, source: object = None, *, strict: bool = False,
    expected_run_id: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Validate and fold result provenance without publishing audit effects."""
    carried = validate_inherited_stamps(source)
    try:
        spent = fold_result_stamps(results, expected_run_id=expected_run_id)
        seen = {_stamp_identity(e) for e in spent}
        carried = [entry for entry in carried if _stamp_identity(entry) not in seen]
    except Exception as exc:  # Existing pixels do not depend on audit preparation.
        if strict:
            raise
        log.error("a waived render could not be stamped (%r)", exc)
        return None
    return spent, carried


def publish_result_stamps(
    out: dict, prepared: tuple[list[dict[str, Any]], list[dict[str, Any]]] | None,
    *, expected_run_id: str | None = None,
) -> dict:
    """Publish prevalidated provenance and its permanent use rows."""
    if prepared is None:
        return out
    spent, carried = prepared
    if expected_run_id is not None:
        spent = [e for e in spent if str(e.get("run_id", "") or "") == expected_run_id]
    try:
        if not spent and not carried:
            return out
        out[STAMPED_RESULT_KEY] = spent + carried
        for entry in spent:
            log.error("RENDERED UNDER WAIVER: %s (guard %s, consent %s, source %s)",
                      entry.get("stamp"), entry.get("guard"), entry.get("consent_id"),
                      entry.get("consent_source"))
            _record_use_row(entry)
        from .. import consent_stack_identity

        for retired in {str(entry.get("run_id", "") or "") for entry in spent}:
            _PENDING_AUDIT.pop(retired, None)
            consent_stack_identity.retire_dispatch_waivers(retired)
    except Exception as exc:  # Existing pixels do not depend on audit-row success.
        log.error("a waived render could not be stamped (%r)", exc)
    return out


def stamp_result(out: dict, results: object, source: object = None,
                 *, expected_run_id: str | None = None) -> dict:
    """Publish waiver provenance and write use rows for waivers used here."""
    prepared = prepare_result_stamps(results, source, expected_run_id=expected_run_id)
    return publish_result_stamps(out, prepared, expected_run_id=expected_run_id)


def _record_use_row(entry: Mapping[str, Any]) -> None:
    """Write one permanent row for a waiver this render used."""
    from ..consent_kinds import KIND_SPECS
    from ..gate_audit_vocab import unsynced_words
    from ..gate_ledger_withdrawal import NAME_NOT_DURABLE
    from .consent_routes import _reason_for, record_waiver

    run_id, kind = str(entry.get("run_id", "") or ""), str(entry.get("kind", "") or "")
    facts, spec = _PENDING_AUDIT.get(run_id), KIND_SPECS.get(kind)
    if facts is None or spec is None:
        log.error("a waived render (%s, guard %s) could not be joined to its dispatch, "
                  "so no WAIVER use row was written; the render result still carries the stamp",
                  run_id or "no run id", entry.get("guard"))
        return
    cid, slot_name = str(entry.get("consent_id", "") or ""), str(entry.get("slot", "") or "")
    by_consent = facts.get("by_consent", {})
    slot_facts = (by_consent.get(f"{slot_name}:{cid}") if slot_name else None) or by_consent.get(cid) or facts
    memo_ctx = dict(slot_facts["memo_context"])
    fired_kernel = entry.get("kernel")
    if isinstance(fired_kernel, str) and fired_kernel and "kernel" in spec.context_fields:
        memo_ctx["kernel"] = fired_kernel
    recorded = record_waiver(
        action="use", kind=kind, target_guard=str(entry.get("guard", "") or "") or None,
        consent_id=str(entry.get("consent_id", "") or ""),
        consent_source=str(entry.get("consent_source", "") or "panel"),
        reason=_reason_for(spec, None), combo_key=str(slot_facts["combo_key"]),
        artifacts=str(slot_facts["artifacts"]), memo_context=memo_ctx,
        capability_context=dict(slot_facts["capability_context"]),
        unet_name=str(slot_facts["unet_name"]), file_identity=str(slot_facts["file_identity"]),
        loras=int(slot_facts["loras"]), stamp=str(entry.get("stamp", "") or ""), run_id=run_id)
    if recorded == NAME_NOT_DURABLE:
        log.error("a render under waiver %s: %s", entry.get("consent_id"), unsynced_words("its use row"))
    elif recorded is None:
        log.error("a render under waiver %s was not written to the identity-gate ledger, for the reason logged "
                  "above; check that the ComfyUI output directory is there and writable", entry.get("consent_id"))


def retire_audit(render_id: object) -> None:
    """Idempotently drop one render's audit join facts on every close path."""
    try:
        from .. import consent_stack_identity

        _PENDING_AUDIT.pop(str(render_id), None)
        consent_stack_identity.retire_dispatch_waivers(render_id)
    except BaseException:  # Cleanup must not add a new failure.
        pass


def reset_pending_audit() -> None:
    """Forget the dispatch facts this process is holding (tests)."""
    from .. import consent_stack_identity

    _PENDING_AUDIT.clear()
    consent_stack_identity.clear_dispatch_waivers()
