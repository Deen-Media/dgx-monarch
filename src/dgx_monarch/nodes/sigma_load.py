"""Admission and reply checks for the BasicScheduler's conditional load."""
from __future__ import annotations

from typing import Any

from .. import box_names, capacity_agreement, capacity_reply, mesh_setup
from ..actor.sigma_load import validate_inputs as validate_inputs
from ..adapters import family_supports_dual_model_cfg
from ..loader_options import validate_model_spec_weight_dtype
from ..mesh_residency import RESIDENCY_MODE_CAPACITY_CONSENT
from . import (
    attention_waiver_preflight,
    consent_projection,
    consent_waiver,
    gate_identity,
    model_patch_preflight,
    render_preflight,
    render_quarantine,
    residency_record,
)
from .common import _process_gate_verdict, resolve_sample_attention


def _authorize(model, handle, topo):
    # No latent, second model, guidance or sampling ceremony exists at this point.
    projection = getattr(model.mesh, "_projection_state", None)
    original = model.mesh.worker_args
    model = gate_identity.model_with_worker_overrides(model, {}, handle=handle)
    # A grant projected by an earlier loader must not enable this load by itself.
    projected = (isinstance(projection, consent_projection.ProjectionState)
                 and projection.policy is original and original.get("slab_weights") is True
                 and bool(projection.checkpoint))
    if projected and isinstance(projection, consent_projection.ProjectionState) and projection.checkpoint != model.unet_name:
        if projection.present:
            model.mesh.worker_args["slab_weights"] = projection.previous
        else:
            model.mesh.worker_args.pop("slab_weights", None)
    attention = resolve_sample_attention(model.mesh.attention, False)
    model_patch_preflight.preflight_shift_node(model)
    model_patch_preflight.preflight_lora_quant(model)
    model_patch_preflight.preflight_sharded_quant(model, topo)
    render_preflight.preflight_sol_attention(model, topo, attention, handle)
    attention_waiver_preflight.preflight_attention_waivers(model, None, topo, attention, handle.world)
    model = render_quarantine._enforce_persisted_quarantine(
        model, handle, resolved_topology=topo, resolved_attention=attention) or model
    authorization = gate_identity.authorize_normal_render(
        model, handle, gate_active=False, session_verdict=_process_gate_verdict,
        resolved_topology=topo, resolved_attention=attention)
    consent_waiver.assert_ceremony_not_blocked(model, handle, authorization)
    if (authorization.residency_mode == RESIDENCY_MODE_CAPACITY_CONSENT
            or (projected and isinstance(projection, consent_projection.ProjectionState)
                and projection.checkpoint == model.unet_name
                and authorization.residency_mode != "required")):
        raise RuntimeError(
            "Basic Scheduler (DGX Monarch) needs the model before the render and cannot "
            "verify a capacity rescue. For a supported single-model graph, use KSampler "
            "(DGX Monarch) to apply the grant during rendering. If you need custom SIGMAS, "
            "use a checkpoint that fits without capacity rescue.")
    if (authorization.residency_mode not in ("stock", "required", "operator_off")
            or (authorization.residency_mode == "required") != (authorization.residency_grant is not None)):
        raise RuntimeError("No single-model authorization for this scheduler load")
    validate_model_spec_weight_dtype(authorization.model_request)
    return authorization, attention


def _request(spec, topo, attention, authorization, token):
    request = {
        "model": authorization.model_request,
        "sage_kernel": attention,
        "sync_ulysses": spec.sync_ulysses,
        "_dgxm_normal_residency_mode": authorization.residency_mode,
    }
    if authorization.residency_grant is not None:
        request["_dgxm_normal_residency_grant"] = dict(
            authorization.residency_grant,
            setup_generation=token.generation,
            setup_key=token.key,
            worker_args_key=token.worker_args_key,
            worker_topology=consent_waiver.topology_wire(topo),
        )
        request["_dgxm_normal_policy"] = {
            "topology_preset": spec.topology_preset, "attention": spec.attention, "sync_ulysses": spec.sync_ulysses}
    return request


def _schedule(handle, replies, token, price, operation, steps, denoise):
    import torch

    world = handle.world
    if (type(world) is not int or world <= 0 or world != price.world or len(price.actors) != world
            or not isinstance(replies, (list, tuple)) or len(replies) != world):
        raise RuntimeError("Missing or unexpected scheduler replies")
    split = token.key[:6] == (1, 1, 2, 1, False, 2)
    seen: set[int] = set()
    owners: set[int] = set()
    result = None
    for row in replies:
        if not isinstance(row, dict):
            raise RuntimeError("Malformed scheduler reply")
        rank, skip = row.get("rank"), row.get("skipped")
        if (type(rank) is not int or rank in seen or type(skip) is not bool
                or type(row.get("operation")) is not str or row["operation"] != operation
                or type(row.get("generation")) is not int or row["generation"] != token.generation
                or not capacity_reply.actor_matches(handle, rank, row.get("host"), rank, row.get("world"))):
            raise RuntimeError("Stale, duplicate or mismatched scheduler rank")
        seen.add(rank)
        actor = price.actors[rank]
        if (actor.rank != rank or actor.host != row["host"]
                or (split and (type(actor.cfg_rank) is not int or actor.cfg_rank != rank))):
            raise RuntimeError("Scheduler reply does not belong to its priced actor")
        # A full price can include a known nonleader. Charging it does not
        # transfer the conditional checkpoint to it.
        expected_skip = (split and rank == 1 and actor.family is not None
                         and family_supports_dual_model_cfg(actor.family))
        if skip is not expected_skip or (rank in price.skipped and not skip):
            raise RuntimeError("Scheduler owner does not match the role verified at pricing")
        values = row.get("sigmas")
        if (not isinstance(values, torch.Tensor) or values.device.type != "cpu"
                or values.layout != torch.strided or values.is_nested or values.ndim != 1
                or values.numel() > steps + 1 or not values.is_floating_point()
                or not torch.isfinite(values).all()):
            raise RuntimeError("Malformed sigma tensor")
        if skip:
            if values.numel():
                raise RuntimeError("A skipped scheduler rank returned sigmas")
            continue
        owners.add(rank)
        if (values.numel() > 0) != (denoise > 0):
            raise RuntimeError("Scheduler owner returned inconsistent sigmas for this denoise")
        if result is not None and (values.shape != result.shape or values.dtype != result.dtype
                                   or not torch.equal(values, result)):
            raise RuntimeError("Scheduler owners returned different sigma tensors")
        if result is None or rank == 0:
            result = values
    if result is None:
        raise RuntimeError("No scheduler owner returned sigmas")
    return result, owners


def compute(handle: Any, model, topo, scheduler, steps: int, denoise: float):
    """Run inside the healed handle's mutation session. A retry starts from authorization."""
    validate_inputs(scheduler, steps, denoise)
    authorization, attention = _authorize(model, handle, topo)
    spec = model.mesh
    token = mesh_setup.ensure_request_setup(
        handle, topo, spec.attention, spec.sync_ulysses, authorization.worker_args)
    if (not isinstance(token, mesh_setup.SetupToken) or type(token.generation) is not int
            or token.generation < 0
            or token.key != mesh_setup.nccl_setup_key(topo, spec.attention, spec.sync_ulysses)):
        raise RuntimeError("The scheduler requires a current setup token")
    request = _request(spec, topo, attention, authorization, token)
    wire = request["model"]
    price = capacity_agreement.agree_sigma_load(handle, wire, setup_token=token)
    handle._verify_request_artifacts(request)
    price.require_current(handle, wire, setup_token=token)
    request["_dgxm_sigma_price"] = price.wire()
    operation = request["_dgxm_sigma_price"]["operation"]
    local = set(box_names.local_actor_indices(handle))
    with residency_record.publication() as owner:
        pending = None
        if local - set(price.skipped):
            pending = residency_record.dispatched({"cond": wire}, independent=True, owner=owner)
        replies = handle.call_all(
            "compute_sigmas", wire, scheduler, steps, denoise, timeout_s=1800,
            setup_token=token, sigma_request=request)
        if (mesh_setup.current_setup_token(handle) != token
                or set(box_names.local_actor_indices(handle)) != local):
            raise RuntimeError("Scheduler setup changed during dispatch")
        result, owners = _schedule(handle, replies, token, price, operation, steps, denoise)
        price.require_current(handle, wire, setup_token=token)
        if local and local <= owners:
            residency_record.settled(pending)
        else:
            residency_record.failed(pending)
        return result
