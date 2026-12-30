"""Project granted capacity consent into worker residency policy.

Projection sets slab residency in the worker args published to every rank and
binds the grant to the render authorization envelope. It applies only to the
authorized checkpoint and only when residency is undecided; explicit policy and
quarantine outrank consent. Cached projections are removed before unrelated
loads. Standing and environment grants write audit rows when their bypass fires.
"""
from __future__ import annotations

import copy
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from .. import refusal, residency_mode
from ..gate_audit_vocab import unsynced_words
from ..gate_ledger import GateLedgerLookup
from ..gate_ledger_withdrawal import NAME_NOT_DURABLE
from ..log import get_logger
from . import fsdp_load_price, gate_inconclusive
from .consent_rescue import (
    QUARANTINE_LEVER,
    RESCUE_KIND,
    SLAB_PRECONDITION_LEVER,
    RescueLoad,
    artifacts_digest,
    combo_identity,
    live_grant,
    memo_context,
    mesh_load_scope,
    mesh_worker_args,
)

log = get_logger(__name__)


@dataclass
class ProjectionState:
    """One shared graph policy, including any temporary change it owns."""

    policy: dict
    checkpoint: str = ""
    combo_key: str = ""
    artifacts: str = ""
    file_identities: tuple[str, ...] = ()
    present: bool = False
    previous: Any = None

    def release(self) -> None:
        self.checkpoint = self.combo_key = self.artifacts = ""
        self.file_identities = ()
        self.present, self.previous = False, None


# Session lifetime: record one non-memo WAIVER per kind, combination, channel
# and consent id per fleet generation. Recycle clears the map for the next
# context. Each value is the claim object of the audit call that owns the
# token, so a call that failed to write releases its own claim and never a
# newer one.
_AUDITED_NON_MEMO_GRANTS: dict[tuple[str, str, str, str], object] = {}
# Guards the check and claim of a token in the map above, its release after a
# failed write, and the recycle's clear, which runs on an executor thread.
_AUDIT_LOCK = threading.Lock()


def projection_blocker(worker_args: Mapping[str, Any], mesh: Any = None) -> str:
    """Return why this policy cannot accept projected rescue, or ``""``.

    A session quarantine in the graph's own policy dict is named by the
    ceremony that wrote it (``gate_quarantine_scope.session_blocker``).
    """
    if residency_mode.requested(worker_args):
        return ("this worker runs comfy-managed residency, which places the weights "
                "through ComfyUI's own DynamicVRAM and forces slab_weights off; it is "
                "a bootstrap policy, so it cannot be turned off for one render "
                "(docs/TROUBLESHOOTING.md #62)")
    if worker_args.get(QUARANTINE_LEVER) is False:
        from .gate_quarantine_scope import session_blocker

        return (session_blocker(worker_args)
                or "slab residency is explicitly off for this graph (the Init node's "
                "slab_weights=off, or an identity-gate quarantine)")
    if worker_args.get(SLAB_PRECONDITION_LEVER) is False:
        return ("lora_low_rss is explicitly off for this graph and slab residency "
                "requires it")
    return fsdp_load_price.slab_blocker(mesh)


def project(worker_args: dict, grant: Any, unet_name: str, mesh: Any = None) -> bool:
    """Project granted slab residency into shared worker args in place; return whether it changed."""
    if grant is None or not isinstance(worker_args, dict):
        return False
    if worker_args.get(QUARANTINE_LEVER) is True:
        return False
    blocker = projection_blocker(worker_args, mesh)
    if blocker:
        # A topology without slabs is no setting left wrong, so it is no warning.
        say = log.info if blocker == fsdp_load_price.slab_blocker(mesh) else log.warning
        say("a capacity-rescue consent for %s was not projected: %s", unet_name, blocker)
        return False
    worker_args[QUARANTINE_LEVER] = True
    log.info("capacity rescue consent %s projects slab residency for %s",
             getattr(grant, "id", "?"), unet_name)
    return True


def _state(mesh: Any, worker_args: dict) -> ProjectionState:
    state = getattr(mesh, "_projection_state", None)
    if not isinstance(state, ProjectionState) or state.policy is not worker_args:
        state = ProjectionState(worker_args)
        object.__setattr__(mesh, "_projection_state", state)
    if state.checkpoint and worker_args.get(QUARANTINE_LEVER) is not True:
        state.release()
    return state


def quarantine_request(mesh: Any, requested: dict[str, Any], absent: object) -> None:
    """Pass the original graph request to a quarantine that takes over slab."""
    state = getattr(mesh, "_projection_state", None)
    if (requested.get(QUARANTINE_LEVER) is True and isinstance(state, ProjectionState)
            and state.policy is mesh.worker_args and state.checkpoint):
        requested[QUARANTINE_LEVER] = state.previous if state.present else absent
        state.release()


def _stack_file_identities(path: str, loras: Sequence[Any] = (), *, strict: bool = False) -> tuple[str, ...]:
    if not path:
        return ()
    from .. import consent_stack_identity, consent_store

    try:
        lora_paths = consent_stack_identity.resolve_lora_paths(loras)
        return (consent_store.file_identity(path), *(consent_store.file_identity(lp) for lp in lora_paths))
    except OSError:
        if strict:
            raise
        return ()


def verify_grant_snapshot(grant: Any, path: str, loras: Sequence[Any] = ()) -> tuple[bool, tuple[str, ...]]:
    """Verify current files still match a resolved grant's snapshot before projecting."""
    if grant is None:
        return False, _stack_file_identities(path, loras)
    file_id = getattr(grant, "file_identity", None)
    if isinstance(file_id, str) and file_id:
        expected = (file_id, *(str(item) for item in (getattr(grant, "lora_identities", ()) or ())))
        try:
            current = _stack_file_identities(path, loras, strict=True)
        except OSError:
            return False, ()
        return (True, expected) if current and current == expected else (False, ())
    return True, _stack_file_identities(path, loras)


def project_scoped(mesh: Any, worker_args: dict, grant: Any, unet_name: str, *,
                   covered: frozenset[str] = frozenset(), combo_key: str = "",
                   artifacts: str = "", file_identities: Sequence[str] = ()) -> bool:
    """Project one grant and restore policy before unrelated checkpoints or stacks.

    ``covered`` keeps a dual-model graph's first projection active while its
    second loader runs. Without restoration, the cached MeshSpec could apply one
    checkpoint or LoRA stack's consent to later unrelated or modified loads.
    """
    state = _state(mesh, worker_args)
    identities = tuple(file_identities)
    if grant is not None:
        present = QUARANTINE_LEVER in worker_args
        previous = worker_args.get(QUARANTINE_LEVER)
        changed = project(worker_args, grant, unet_name, mesh)
        if changed:
            state.present, state.previous = present, previous
        if changed or state.checkpoint:
            state.checkpoint, state.combo_key, state.artifacts, state.file_identities = (
                unet_name, combo_key, artifacts, identities)
        return changed
    name = state.checkpoint
    if not name or (name != unet_name and name in covered):
        return False
    if name == unet_name and (
        (not state.combo_key or not combo_key or state.combo_key == combo_key)
        and (not state.artifacts or not artifacts or state.artifacts == artifacts)
        and (not state.file_identities or not identities or state.file_identities == identities)
    ):
        return False
    _restore(state)
    log.info("the slab-residency consent for %s does not cover %s. "
             "Restored the graph policy for this load", name, unet_name)
    return False


def _restore(state: ProjectionState) -> None:
    if state.present:
        state.policy[QUARANTINE_LEVER] = state.previous
    else:
        state.policy.pop(QUARANTINE_LEVER, None)
    state.release()


def withdraw_stale_projection(model: Any) -> bool:
    """Restore policy when a projected grant no longer matches this model's stack or files."""
    mesh = getattr(model, "mesh", None)
    worker_args, state = getattr(mesh, "worker_args", None), getattr(mesh, "_projection_state", None)
    if (not isinstance(worker_args, dict) or not isinstance(state, ProjectionState)
            or state.policy is not worker_args or not state.checkpoint):
        return False
    if worker_args.get(QUARANTINE_LEVER) is not True:
        state.release()
        return False
    unet_name = getattr(model, "unet_name", None)
    try:
        import folder_paths

        path = folder_paths.get_full_path("diffusion_models", unet_name) if isinstance(unet_name, str) else None
        if not path or unet_name != state.checkpoint:
            _restore(state)
            return True
        options, loras = getattr(model, "options", None) or {}, getattr(model, "loras", ()) or ()
        combo, artifacts = combo_identity(unet_name, options, str(path), loras)
        identities = _stack_file_identities(str(path), loras, strict=True)
    except Exception:
        _restore(state)
        return True
    if ((state.combo_key and combo != state.combo_key)
            or (state.artifacts and artifacts_digest(artifacts) != state.artifacts)
            or (state.file_identities and identities != state.file_identities)):
        _restore(state)
        return True
    return False


def restore_before_price(mesh: Any, unet_name: str, covered: frozenset[str]) -> None:
    """Undo an unrelated projection without looking up or spending a new grant."""
    state = getattr(mesh, "_projection_state", None)
    if (isinstance(state, ProjectionState) and state.checkpoint
            and state.policy is getattr(mesh, "worker_args", None)):
        project_scoped(mesh, state.policy, None, unet_name, covered=covered)


def _projection_grant(model_or_mesh: Any, unet_name: str, options: Any,
                      loras: Sequence[Any] = ()) -> tuple[Any, str, Any, str] | None:
    """(grant, combo key, artifacts, path) for one stack, or None."""
    import folder_paths

    path = folder_paths.get_full_path("diffusion_models", unet_name)
    if not path:
        return None
    combo, artifacts = combo_identity(unet_name, options, str(path), loras)
    grant = live_grant(path=str(path), unet_name=unet_name, options=options,
                       loras=loras, combo=(combo, artifacts),
                       scope=mesh_load_scope(model_or_mesh))
    return grant, combo, artifacts, str(path)


def _apply_resolved_projection(
    mesh: Any, worker_args: dict, grant: Any, unet_name: str,
    combo: str, artifacts: Any, path: str, loras: Sequence[Any] = (),
    *, covered: frozenset[str] = frozenset(),
) -> tuple[bool, bool]:
    """Apply a resolved grant after snapshot verification; return ``(ok, changed)``."""
    ok, identities = verify_grant_snapshot(grant, path, loras)
    if grant is not None and not ok:
        state = _state(mesh, worker_args)
        if state.checkpoint:
            _restore(state)
        log.warning("rescue consent snapshot changed before projection for %s", unet_name)
        return False, False
    if grant is None and not identities and _state(mesh, worker_args).file_identities:
        _restore(_state(mesh, worker_args))
        return True, False
    art_sig = artifacts_digest(artifacts) if artifacts is not None else ""
    changed = project_scoped(
        mesh, worker_args, grant, unet_name, covered=covered,
        combo_key=combo, artifacts=art_sig, file_identities=identities,
    )
    return True, changed


def project_for_render(model: Any) -> bool:
    """Project standing rescue before topology and quarantine resolution."""
    try:
        mesh = getattr(model, "mesh", None)
        worker_args = getattr(mesh, "worker_args", None)
        unet_name = getattr(model, "unet_name", None)
        if not isinstance(worker_args, dict) or not isinstance(unet_name, str):
            return False
        options = getattr(model, "options", None) or {}
        loras = getattr(model, "loras", ()) or ()
        resolved = _projection_grant(mesh, unet_name, options, loras)
        if resolved is None:
            withdraw_stale_projection(model)
            return False
        grant, combo, artifacts, path = resolved
        ok, changed = _apply_resolved_projection(
            mesh, worker_args, grant, unet_name, combo, artifacts, path, loras)
        if not ok:
            return False
        if worker_args.get(QUARANTINE_LEVER) is True:
            audit_non_memo_grant(grant, combo_key=combo, artifacts=artifacts,
                                 unet_name=unet_name, path=path,
                                 context=memo_context(unet_name, options, loras),
                                 loras=len(loras))
        return changed
    except Exception as exc:  # never block a render on the consent store
        withdraw_stale_projection(model)
        log.warning("rescue consent not projected (%r)", exc)
        return False


def project_for_loader(mesh: Any, unet_name: str, options: Any,
                       covered: frozenset[str] = frozenset()) -> RescueLoad | None:
    """Project standing rescue before eager load, or restore prior policy."""
    try:
        worker_args = getattr(mesh, "worker_args", None)
        if not isinstance(worker_args, dict) or not isinstance(unet_name, str):
            return None
        resolved = _projection_grant(mesh, unet_name, options)
    except Exception as exc:  # a consent-store fault never blocks a load
        log.warning("rescue consent not projected at the loader node (%r)", exc)
        return None
    if resolved is None:
        return None
    grant, combo, artifacts, path = resolved
    ok, _ = _apply_resolved_projection(mesh, worker_args, grant, unet_name, combo, artifacts, path, covered=covered)
    if not ok or grant is None or worker_args.get(QUARANTINE_LEVER) is not True:
        return None
    if projection_blocker(mesh_worker_args(mesh), mesh):  # the Worker turns slab off, so this is no rescue
        release_projection(mesh, unet_name)
        return None
    audit_non_memo_grant(grant, combo_key=combo, artifacts=artifacts, unet_name=unet_name,
                         path=path, context=memo_context(unet_name, options))
    return standing_rescue_load(mesh, grant, combo=combo, artifacts=artifacts, unet_name=unet_name, path=path)


def require_current_rescue(load: RescueLoad, mesh: Any, handle: Any, name: str, options: dict) -> None:
    """Recheck the original approval on the fleet about to receive the request."""
    from .. import consent_store, mesh_safety
    from .gate_identity import resolve_effective_worker_args

    message = f"The capacity rescue for {name} changed before placement. Check the checkpoint and grant again."
    try:
        bound = SimpleNamespace(handle=handle, worker_args=mesh.worker_args)
        policy = resolve_effective_worker_args(None, handle, requested_worker_args=mesh.worker_args)
        resolved = _projection_grant(bound, name, options)
        if resolved is not None:
            grant, combo, artifacts, path = resolved
            if (grant is not None and grant == load.grant and grant.id == load.consent_id
                    and grant.file_identity and grant.file_identity == consent_store.file_identity(path)
                    and int(grant.file_identity.split(":")[2]) > 0
                    and (name, path, combo, artifacts_digest(artifacts))
                    == (load.unet_name, load.path, load.combo_key, load.artifacts)
                    and policy == load.worker_args and policy.get(QUARANTINE_LEVER) is True
                    and not projection_blocker(policy, mesh)):
                return
    except Exception as exc:
        raise mesh_safety.ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, message + refusal.BINDING_ALTERNATIVE)) from exc
    raise mesh_safety.ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, message + refusal.BINDING_ALTERNATIVE))


def release_projection(mesh: Any, name: str) -> bool:
    """Withdraw only this checkpoint's projection, never a graph setting or a sibling's grant."""
    state = getattr(mesh, "_projection_state", None)
    if (isinstance(state, ProjectionState) and state.policy is mesh.worker_args
            and state.checkpoint == name and state.policy.get(QUARANTINE_LEVER) is True):
        _restore(state)
        return True
    return False


def standing_rescue_load(mesh: Any, grant: Any, *, combo: str, artifacts: Any,
                         unet_name: str, path: str) -> RescueLoad:
    """The grant requires proof even if the host cannot supply a measurement."""
    from .. import driver_footprint, mesh_safety

    measured: dict[str, Any] = {}
    try:
        avail = mesh_safety.mem_available_bytes()
        checkpoint_bytes = int(driver_footprint.file_size_bytes(path))
        if avail is not None and checkpoint_bytes > 0:
            measured = {
                "probe": "loader_footprint_preflight",
                "checkpoint_bytes": checkpoint_bytes,
                "mem_available_bytes": int(avail),
                "headroom_bytes": int(avail) - checkpoint_bytes,
            }
    except Exception as exc:  # the load still happens; the row is evidence
        log.warning("standing rescue row not prepared for %s (%r)", unet_name, exc)
    return RescueLoad(
        combo_key=combo, artifacts=artifacts_digest(artifacts), unet_name=unet_name,
        path=path, consent_id=str(getattr(grant, "id", "")), grant=grant, measured=measured,
        worker_args={**mesh_worker_args(mesh), QUARANTINE_LEVER: True})


def audit_non_memo_grant(grant: Any, *, combo_key: str, artifacts: Any, unet_name: str,
                         path: str, context: Mapping[str, Any], loras: int = 0) -> None:
    """Audit a standing or environment bypass when it first fires.

    A memo grant wrote its row at click time. Audit failure is logged but must
    not rewrite the authorized load to stock residency.
    """
    if grant is None or getattr(grant, "key", None):
        return
    source = str(getattr(grant, "consent_source", "") or "")
    kind = str(getattr(grant, "kind", "") or RESCUE_KIND)
    consent_id = str(getattr(grant, "id", "") or "")
    # The id is part of the token: a headless memo remade after eviction or a
    # checkpoint replacement carries a new id that later rows cite, so each id
    # needs its own grant row, and one id still writes one row.
    token = (kind, combo_key, source, consent_id)
    # Claim the token before the slow ledger write; finally releases only this call's own claim.
    claim = object()
    recorded = None
    try:
        with _AUDIT_LOCK:
            if token in _AUDITED_NON_MEMO_GRANTS:
                return
            _AUDITED_NON_MEMO_GRANTS[token] = claim
        from .. import consent_store
        from ..consent_kinds import KIND_SPECS
        from .consent_routes import record_waiver

        spec = KIND_SPECS[kind]
        recorded = record_waiver(
            action="grant", kind=kind, target_guard=spec.default_guard,
            consent_id=consent_id, consent_source=source,
            reason=str(getattr(grant, "reason", "") or spec.risk),
            combo_key=combo_key, artifacts=artifacts_digest(artifacts),
            memo_context=dict(context), capability_context=None,
            unet_name=unet_name, file_identity=(grant.file_identity if hasattr(grant, "file_identity")
                                                else consent_store.file_identity(path)),
            loras=loras)
    except Exception as exc:
        log.error("a capacity bypass from %s for %s could not be audited (%r)", source, unet_name, exc)
    finally:
        if recorded is None or recorded == NAME_NOT_DURABLE:  # the next bypass tries again
            with _AUDIT_LOCK:
                if _AUDITED_NON_MEMO_GRANTS.get(token) is claim:
                    del _AUDITED_NON_MEMO_GRANTS[token]
    if recorded == NAME_NOT_DURABLE:
        log.error("a capacity bypass from %s for %s still applies; %s", source, unet_name,
                  unsynced_words("its grant row", ", so the next bypass writes its row again"))
    elif recorded is None:
        log.error("a capacity bypass from %s for %s was not written to the identity-gate ledger, for the reason "
                  "logged above; check that the ComfyUI output directory is there and writable", source, unet_name)


def reset_grant_audit() -> None:
    """Forget which non-memo bypasses this process has already audited."""
    with _AUDIT_LOCK:
        _AUDITED_NON_MEMO_GRANTS.clear()


def capacity_consent_authorization(
    model: Any, requested: dict, model_request: dict, identity: dict, combo_key: str,
    context: dict, lookup: GateLedgerLookup, token: tuple[str, ...], process_verdict: str | None,
) -> Any:
    """Preserve the class-U rescue exemption at the final residency authorization boundary."""
    from .. import __version__
    from ..mesh_residency import (
        CAPACITY_CONSENT_CONTRACT,
        CAPACITY_RESCUE_CONSENT_CAPABILITY,
        RESIDENCY_MODE_CAPACITY_CONSENT,
    )
    from .consent_rescue import render_consent_wire
    from .gate_identity import NormalRenderAuthorization

    wire = (render_consent_wire(model)
            if requested.get("slab_weights") is True and not model_request.get("loras")
            else None)
    from ..gate_contexts import context_label

    state, where = lookup.state, context_label(context)  # one verdict per context
    if wire is None:
        if gate_inconclusive.dispatch_grants_skip(lookup, token, process_verdict):
            log.info("normal render: the identity gate found nothing to gate for this "
                     "combination in %s, so it keeps that verdict; this dispatch runs on stock "
                     "residency and the session's levers stay as configured", where)
            return None
        log.warning("normal render has no exact Gate PASS for the current %s state in %s; "
                    "forcing stock residency for this dispatch", state, where)
        from .refusal_lead import note_if_slab_dropped

        note_if_slab_dropped(requested, residency_mode.quarantine_values(requested), state=state,
                             context=where, effective=context.get("worker_args"),
                             attention=context.get("resolved_attention"), models=(model_request,))
        return None
    log.warning("normal render has no exact Gate PASS for the current %s state in %s; a "
                "capacity-rescue consent keeps slab residency for this dispatch (the "
                "consent lets the load fit; it proves nothing about accuracy)", state, where)
    return NormalRenderAuthorization(
        requested, model_request,
        {"capability": CAPACITY_RESCUE_CONSENT_CAPABILITY, "consent_contract": CAPACITY_CONSENT_CONTRACT,
         "dgx_monarch": __version__, "consent": dict(wire), "comfy": identity["comfy"],
         "artifact_digest": identity["digest"], "combo_key": combo_key,
         "model_request": copy.deepcopy(model_request), "uncond_model_request": None,
         "artifact_sets": [copy.deepcopy(identity)], "capability_context": copy.deepcopy(context)},
        RESIDENCY_MODE_CAPACITY_CONSENT,
    )
