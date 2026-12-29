"""Driver-side preflight for uncovered approximate attention kernels before Worker load.

Refuses known uncovered widget Sol-Attn selections and safetensors-declared
approximate attention pins (including unwaivable Spark pins) before mesh setup
or checkpoint loading, while leaving Worker-side checks authoritative for actual
loaded/patched modules.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .. import (
    accuracy_waiver,
    attention_pin_scope,
    attention_pins,
    consent_observe,
    family_select,
    render_models,
)
from ..log import get_logger
from ..refusal import RefusalClass, refusal
from . import consent_waiver, model_patch_preflight

log = get_logger(__name__)

_SOL_ATTN_FAMILIES = frozenset({"minimax_h3"})
_SOL_ATTN_H3_GUARD = "sol_attn:minimax_h3"
_SOL_ATTN_PIN_GUARD = "sol_attn:checkpoint_pin"


def _sniff_family(model: Any, unet_name: str | None = None) -> str | None:
    """The family of the render's model, or of the second one that ``unet_name`` names."""
    try:
        import folder_paths

        from ..adapters.detect import sniff_checkpoint

        unet_name = unet_name or getattr(model, "unet_name", None)
        if not isinstance(unet_name, str) or not unet_name:
            return None
        path = folder_paths.get_full_path("diffusion_models", unet_name)
        if not path:
            return None
        return family_select.effective_family(
            sniff_checkpoint(str(path))[0],
            family_select.override_for_model(model),
        )
    except Exception:
        return None


def sol_guard_waived_for(
    model: Any, topo: Any, world: object, *, guard: str, kernel: str,
    unet_name: str | None = None, options: Mapping[str, Any] | None = None,
    loras: Any = None,
) -> bool:
    """Whether ``stamp_request`` would carry a live grant for this exact slot, guard & kernel."""
    kind = accuracy_waiver.KNOWN_WRONG_GUARDS.get(guard)
    if kind is None or not kernel or consent_waiver._gate_ceremony_active():
        return False
    try:
        import folder_paths

        from ..consent_stack_identity import resolve_lora_paths

        target_unet = unet_name if unet_name is not None else getattr(model, "unet_name", None)
        if not isinstance(target_unet, str) or not target_unet:
            return False
        path = folder_paths.get_full_path("diffusion_models", target_unet)
        if not path:
            return False
        target_options = options if options is not None else (getattr(model, "options", None) or {})
        target_loras = loras if loras is not None else (getattr(model, "loras", ()) or ())
        combo, _artifacts = consent_waiver._combo(target_unet, target_options, str(path), target_loras)
        lora_paths = resolve_lora_paths(target_loras)
        return kind in consent_waiver.live_grants(
            path=str(path), combo_key=combo, topo=topo, world=world,
            lora_paths=lora_paths, sol_kernel=kernel,
        )
    except Exception as exc:
        log.warning("accuracy-waiver lookup for guard %s failed (%r)", guard, exc)
        return False


def _preflight_widget_sol(
    model: Any, request: Mapping[str, Any] | None, topo: Any, resolved_attention: str, world: object,
) -> None:
    """Ask for each model the render runs: the Init widget's kernel serves them all."""
    if not attention_pin_scope.is_widget_sol_kernel(resolved_attention):
        return
    sp = int(getattr(topo, "ulysses", 1) or 1) * int(getattr(topo, "ring", 1) or 1)
    if sp < 2:
        return
    for item in render_models.models_that_run(model, request):
        _require_widget_waiver(model, item, topo, resolved_attention, world)


def _require_widget_waiver(
    model: Any, item: render_models.RenderModel, topo: Any, resolved_attention: str, world: object,
) -> None:
    family = _sniff_family(model) if item.slot == "cond" else _sniff_family(model, item.unet_name)
    if family not in _SOL_ATTN_FAMILIES:
        return
    try:
        from ..adapters.sol_attention import parse_sol_tau, tau_is_vouched

        tau = parse_sol_tau(resolved_attention)
        if tau_is_vouched(family, tau):
            return
        kernel_scope = attention_pin_scope.widget_sol_scope(tau)
    except Exception:
        return
    if sol_guard_waived_for(
        model, topo, world, guard=_SOL_ATTN_H3_GUARD, kernel=kernel_scope,
        unet_name=item.unet_name, options=item.options, loras=item.loras,
    ):
        return
    from ..adapters.base import UnsupportedModelError

    try:
        raise UnsupportedModelError(refusal(
            RefusalClass.KNOWN_WRONG,
            "the sol-attn kernel is approximate by construction and is NOT "
            "identity preserving: it re-weights which key blocks are computed "
            "exactly, which moves the sampling trajectory. Measured on this "
            "hardware, a render under it is coherent and sharp but a different "
            "composition from the same seed under exact attention (2026-08-15). "
            "No tau has passed a render ceremony, so this is known-wrong math and "
            "refuses by default. Render it under an accuracy waiver, which stamps "
            "the output, or pick a SAGE_* kernel or TORCH_FLASH for exact framing."
            f"{render_models.whose(item.slot, item.unet_name)}",
            guard=_SOL_ATTN_H3_GUARD,
            waivable=True,
            panel_action=accuracy_waiver.panel_action(_SOL_ATTN_H3_GUARD),
            troubleshooting=84,
        ) + accuracy_waiver.card_tail_for(
            _SOL_ATTN_H3_GUARD,
            unet_name=item.unet_name,
            options=item.options,
            lora_stack=list(item.loras),
            topology=consent_waiver.topology_wire(topo),
            world=world,
            family_hint=family,
            detail="the unconditional model of the render" if item.slot == "uncond" else None,
            kernel=kernel_scope,
        ))
    except UnsupportedModelError as exc:
        consent_observe.observe_refusal(
            exc, getattr(getattr(model, "mesh", None), "worker_args", None),
        )
        raise


def _preflight_pinned_attention(
    model: Any, request: Mapping[str, Any] | None, topo: Any, world: object,
) -> None:
    from ..adapters.base import UnsupportedModelError
    from ..attention_pins_source import ALONE_SOURCE, PIN_REMEDIES

    try:
        entries = attention_pin_scope.predict_request_pin_scopes(model, request, topo, world)
    except attention_pin_scope.SafetensorsPinReadError as exc:
        raise UnsupportedModelError(refusal(
            RefusalClass.PHYSICS,
            f"could not read comfy_attention pin metadata before loading ({exc}). "
            "Use a valid checkpoint and LoRA stack with readable safetensors headers instead.",
            troubleshooting=117,
        )) from exc
    if not entries:
        return
    alone = isinstance(world, int) and not isinstance(world, bool) and world < 2
    topo_wire = consent_waiver.topology_wire(topo)
    label = accuracy_waiver.topology_label(topo_wire)

    for entry in entries:
        summary, pinned_by = entry.summary, entry.pinned_by
        if alone and summary.checkpoint_only:
            continue
        approximate = summary.approximate_running if alone else summary.approximate_live
        if not approximate:
            continue
        attention_pins._refuse_unwaivable(approximate, label, alone=alone, pinned_by=pinned_by)
        kernel_scope = summary.approximate_scope(alone=alone)
        if sol_guard_waived_for(
            model, topo, world, guard=_SOL_ATTN_PIN_GUARD, kernel=kernel_scope,
            unet_name=entry.unet_name, options=entry.options, loras=entry.loras,
        ):
            continue
        total = f", {attention_pins._modules(sum(approximate.values()))} in all" if len(approximate) > 1 else ""
        kernels = sorted({name.split(" ", 1)[0] for name in approximate})
        risks = "; ".join(
            attention_pins._KERNEL_RISK.get(
                name,
                f"{name} is a kernel this project has not classified, so it counts as approximate",
            )
            for name in kernels
        )
        try:
            raise UnsupportedModelError(refusal(
                RefusalClass.KNOWN_WRONG,
                "this model pins an approximate kernel on its attention modules: "
                f"{attention_pins._phrase(approximate)}{total}, set by "
                f"{attention_pins._source(pinned_by)} or a LoRA in its stack through "
                f"ComfyUI's comfy_attention config. Topology {label} runs no sequence "
                "parallelism, so ComfyUI runs each pinned kernel as it does on one GPU. "
                f"{ALONE_SOURCE if alone else ''}What each kernel does: {risks}. An "
                "approximate kernel is known-wrong math by construction, so this refuses by "
                f"default. {PIN_REMEDIES}",
                guard=_SOL_ATTN_PIN_GUARD,
                waivable=True,
                panel_action=accuracy_waiver.panel_action(_SOL_ATTN_PIN_GUARD),
                troubleshooting=117,
            ) + accuracy_waiver.card_tail_for(
                _SOL_ATTN_PIN_GUARD,
                unet_name=entry.unet_name,
                options=entry.options,
                lora_stack=list(entry.loras),
                topology=topo_wire,
                world=world,
                family_hint=_sniff_family(model) if entry.slot == "cond" else None,
                detail=attention_pins.card_detail(approximate, label, pinned_by),
                kernel=kernel_scope,
            ))
        except UnsupportedModelError as exc:
            consent_observe.observe_refusal(
                exc, getattr(getattr(model, "mesh", None), "worker_args", None),
            )
            raise


def preflight_attention_waivers(
    model: Any,
    request: Mapping[str, Any] | None,
    topo: Any,
    resolved_attention: str,
    world: object,
) -> None:
    """Refuse known uncovered approximate attention kernels before setup or Worker load."""
    _preflight_widget_sol(model, request, topo, resolved_attention, world)
    _preflight_pinned_attention(model, request, topo, world)


def _has_preflight_candidates(
    model: Any,
    request: Mapping[str, Any] | None,
    mesh: Any,
) -> bool:
    """Whether widget Sol-Attn or any resolvable slot file can trigger preflight."""
    if attention_pin_scope.is_widget_sol_kernel(getattr(mesh, "attention", "")):
        return True
    slots: list[tuple[object, Sequence[Any] | None]] = [
        (getattr(model, "unet_name", None), getattr(model, "loras", ()) or ()),
    ]
    uncond_spec = request.get("uncond_model") if isinstance(request, Mapping) else None
    if isinstance(uncond_spec, Mapping) and uncond_spec.get("unet_name"):
        slots.append((uncond_spec.get("unet_name"), uncond_spec.get("loras") or ()))
    for unet_name, loras in slots:
        try:
            path, lora_paths = attention_pin_scope._resolve_model_files(unet_name, loras)
        except Exception:
            return True  # Preserve fail-closed SafetensorsPinReadError on broken lookups.
        if path or lora_paths:
            return True
    return False


def _refuse_what_no_waiver_clears(
    model: Any, request: Mapping[str, Any], latent: Mapping[str, Any], topo: Any, resolved_attention: str,
) -> None:
    """Ask the submit's class P checks before a card: a grant for a render that cannot run helps nobody.

    ``render_submit`` runs them again, in this order, with the topology it resolves.
    The one left out is a Sol-Attn kernel missing on a box: the Workers' report can
    be older than the install, and only the submit's setup reports anew.
    """
    from . import render_preflight, render_validation

    references = request.get("_dgxm_krea2_ref_preflight")
    render_preflight.preflight_krea2_reference_latents(model, references, topo)
    model_patch_preflight.preflight_moss_image_reference_images(model, references, topo)
    model_patch_preflight.preflight_moss_image_attention_bias(model, request, topo)
    model_patch_preflight.preflight_flux_views(model, request, topo)
    render_preflight.preflight_minimax_h3_topology(model, topo)
    model_patch_preflight.preflight_model_patches(model, topo, {**request, "latent": latent}, False)
    render_preflight.preflight_sol_attention(model, topo, resolved_attention)
    render_validation.validate_render_topology(model, topo, latent["samples"], request, latent.get("batch_index"))


def preflight_before_gate(
    model: Any,
    request: Mapping[str, Any] | None,
    latent: Mapping[str, Any],
    cfg_value: float | None,
) -> None:
    """Run the driver's model patch and attention waiver preflights before automatic Gate setup or loads."""
    if isinstance(request, Mapping):  # these need no topology; the render asks again as it is sent, and logs then
        model_patch_preflight.preflight_without_topology(model, {**request, "latent": latent}, False)
        model_patch_preflight.preflight_h3_sigma_shift(model, request, latent, False)
    mesh = getattr(model, "mesh", None)
    handle = getattr(mesh, "handle", None)
    world = getattr(handle, "world", None)
    if not isinstance(world, int) or isinstance(world, bool) or world <= 0:
        return
    try:
        from .common import _resolve_topology_for_latent, model_for_request, resolve_sample_attention

        effective_model = model_for_request(model, dict(request)) if isinstance(request, Mapping) else model
    except Exception:
        return
    effective_mesh = getattr(effective_model, "mesh", mesh)
    if not _has_preflight_candidates(effective_model, request, effective_mesh):
        return
    try:
        topo, sage, _reason = _resolve_topology_for_latent(effective_model, dict(latent), cfg_value, world)
        resolved_attention = resolve_sample_attention(getattr(effective_mesh, "attention", ""), sage)
    except Exception:
        return
    if isinstance(request, Mapping):
        _refuse_what_no_waiver_clears(effective_model, request, latent, topo, resolved_attention)
    preflight_attention_waivers(effective_model, request, topo, resolved_attention, world)


def resolve_live_grants(
    *, path: str, combo_key: str, topo: Any, world: object,
    lora_paths: Sequence[str] = (), sol_kernel: str | None = None,
) -> tuple[dict[str, dict[str, str]], tuple[str, tuple[str, ...]] | None]:
    """Return class-K grants with their resolved checkpoint and LoRA file-identity snapshot."""
    from .. import consent_pending, consent_stack_identity, consent_store
    from ..consent_kinds import KIND_SPECS

    topo_wire = consent_waiver.topology_wire(topo)
    ordered_loras = tuple(str(p) for p in lora_paths)
    grants: dict[str, dict[str, str]] = {}
    snapshot: tuple[str, tuple[str, ...]] | None = None
    for kind in accuracy_waiver.KNOWN_WRONG_KINDS:
        spec = KIND_SPECS[kind]
        if "kernel" in spec.context_fields:
            if not isinstance(sol_kernel, str) or not sol_kernel:
                continue
            context = accuracy_waiver.waiver_context(
                combo_key=combo_key, topology=topo_wire, world=world, kernel=sol_kernel)
        else:
            context = accuracy_waiver.waiver_context(combo_key=combo_key, topology=topo_wire, world=world)
        try:
            grant = (consent_pending.resolve(kind=kind, path=path, context=context, lora_paths=ordered_loras)
                     if ordered_loras else consent_pending.resolve(kind=kind, path=path, context=context))
        except Exception as exc:  # A store fault grants no waiver.
            log.warning("accuracy-waiver lookup failed for %s (%r)", kind, exc)
            continue
        if grant is None:
            continue
        if grant.file_identity is not None:
            g_ckpt = grant.file_identity
            g_loras = tuple(grant.lora_identities)
            if len(g_loras) != len(ordered_loras):
                return {}, None
        else:
            try:
                g_ckpt = consent_store.file_identity(path)
                g_loras = consent_stack_identity.stack_identities(ordered_loras, consent_store.file_identity)
            except OSError:
                return {}, None
        if snapshot is not None and snapshot != (g_ckpt, g_loras):
            return {}, None
        snapshot = (g_ckpt, g_loras)
        grants[kind] = consent_pending.grant_wire(grant)
    return (grants, snapshot) if grants and snapshot is not None else ({}, None)


def _bound_slot_snapshot(
    slot: str, unet_name: str, path: str, options: Mapping[str, Any] | None,
    loras: Sequence[Any], lora_paths: tuple[str, ...], expected_combo: str,
    snap: tuple[str, tuple[str, ...]],
) -> dict[str, Any] | None:
    """Bracket artifact hashing with file-identity checks so digest and identities match one stack."""
    from .. import consent_stack_identity, consent_store
    from .consent_rescue import artifacts_digest

    ckpt_id, lora_ids = snap
    if not consent_stack_identity.current_stack_matches(
        path, ckpt_id, lora_paths, lora_ids, consent_store.file_identity,
    ):
        return None
    fresh_combo, fresh_artifacts = consent_waiver._combo(unet_name, options, path, loras)
    digest = artifacts_digest(fresh_artifacts)
    if (fresh_combo != expected_combo or not digest
            or not consent_stack_identity.current_stack_matches(
                path, ckpt_id, lora_paths, lora_ids, consent_store.file_identity)):
        return None
    return {
        "slot": slot, "unet_name": unet_name, "path": path, "combo_key": fresh_combo,
        "file_identity": ckpt_id, "lora_paths": lora_paths, "lora_identities": lora_ids,
        "lora_names": consent_stack_identity.lora_names_from_stack(loras),
        "artifacts": digest,
    }


def snapshots_match(snapshots: Mapping[str, Mapping[str, Any]]) -> bool:
    """True only when every bound slot snapshot still matches disk."""
    from .. import consent_stack_identity

    return consent_stack_identity.snapshots_match(snapshots)


def slot_audit_facts(
    unet_name: str, path: str, combo: str, artifacts: Any,
    topo: Any, world: object, loras: int, attention: str,
    *, file_identity: str | None = None,
) -> dict[str, Any]:
    """Build per-slot audit join facts for WAIVER use rows."""
    from .. import consent_store
    from .consent_rescue import artifacts_digest

    return {
        "combo_key": combo, "artifacts": artifacts_digest(artifacts),
        "unet_name": unet_name,
        "file_identity": file_identity if file_identity is not None else consent_store.file_identity(path),
        "loras": int(loras),
        "memo_context": accuracy_waiver.waiver_context(
            combo_key=combo, topology=consent_waiver.topology_wire(topo), world=world),
        "capability_context": {
            "worker_topology": consent_waiver.topology_wire(topo),
            "world": int(world) if isinstance(world, int) else 0,
            "attention": attention,
        },
    }


def collect_dispatch_grants(
    model: Any, request: Mapping[str, Any], cond_unet: str, cond_path: str,
    cond_combo: str, cond_loras: tuple[str, ...], topo: Any, world: object,
) -> tuple[dict[str, dict[str, str]], list[dict[str, str]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Collect per-slot accuracy waiver grants, audit join facts, and bound snapshots for one dispatch."""
    import folder_paths

    from ..consent_stack_identity import resolve_lora_paths

    dual = isinstance(request.get("uncond_model"), Mapping) and bool(request["uncond_model"].get("unet_name"))
    grants, cond_snap = resolve_live_grants(
        path=cond_path, combo_key=cond_combo, topo=topo, world=world,
        lora_paths=cond_loras, sol_kernel=None)
    extras: list[dict[str, str]] = []
    by_consent: dict[str, dict[str, Any]] = {}
    snapshots: dict[str, dict[str, Any]] = {}
    if grants:
        if cond_snap is None:
            return {}, [], {}, {}
        bound = _bound_slot_snapshot(
            "cond", cond_unet, cond_path, getattr(model, "options", None) or {},
            getattr(model, "loras", ()) or (), cond_loras, cond_combo, cond_snap)
        if bound is None:
            return {}, [], {}, {}
        snapshots["cond"] = bound
    attention = str(getattr(getattr(model, "mesh", None), "attention", ""))
    for slot, target_unet, target_opts, target_loras, kernel_scope in (
        attention_pin_scope.predicted_request_sol_targets(model, request, topo, world)
    ):
        t_path = cond_path if slot == "cond" else folder_paths.get_full_path("diffusion_models", target_unet)
        if not t_path:
            continue
        t_combo, _ = consent_waiver._combo(target_unet, target_opts, str(t_path), target_loras)
        t_lora_paths = cond_loras if slot == "cond" else resolve_lora_paths(target_loras)
        found, t_snap = resolve_live_grants(
            path=str(t_path), combo_key=t_combo, topo=topo, world=world,
            lora_paths=t_lora_paths, sol_kernel=kernel_scope)
        wire = found.get(attention_pin_scope.SOL_ATTN_KIND)
        if wire is None:
            continue
        if t_snap is None:
            return {}, [], {}, {}
        if slot in snapshots:
            existing = snapshots[slot]
            if (existing["file_identity"], existing["lora_identities"]) != t_snap or not snapshots_match({slot: existing}):
                return {}, [], {}, {}
            bound = existing
        else:
            bound = _bound_slot_snapshot(
                slot, target_unet, str(t_path), target_opts, target_loras, t_lora_paths, t_combo, t_snap)
            if bound is None:
                return {}, [], {}, {}
            snapshots[slot] = bound
        stamped = dict(wire)
        if dual:
            stamped["slot"] = slot
            stamped["unet_name"] = target_unet
        if slot == "cond" and attention_pin_scope.SOL_ATTN_KIND not in grants:
            grants[attention_pin_scope.SOL_ATTN_KIND] = stamped
        else:
            extras.append(stamped)
        cid = str(stamped.get("id", "") or "")
        if cid:
            facts = slot_audit_facts(
                target_unet, str(t_path), t_combo, bound["artifacts"], topo, world, len(target_loras), attention,
                file_identity=bound["file_identity"])
            if dual:
                by_consent[f"{slot}:{cid}"] = facts
            by_consent.setdefault(cid, facts)
    return grants, extras, by_consent, snapshots
