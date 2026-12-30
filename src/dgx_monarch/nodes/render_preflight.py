"""Render validations that must finish before mesh lifecycle side effects."""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

from .. import (
    accuracy_waiver,
    box_names,
    driver_footprint,
    driver_unload,
    family_select,
    h3_activation,
    latent_scale,
    mesh_safety,
    residency_mode,
    swap_credit,
)
from ..adapters.detect import CheckpointSniffError, sniff_checkpoint
from ..adapters.flux_views import VIEWS_METADATA_KEY
from ..log import get_logger
from ..refusal import RefusalClass, refusal
from ..sampling_contract import latent_size_tags
from . import fsdp_load_price, pending_load_relief, residency_record
from .latent_outputs import is_direct_nested_tensor
from .reference_preflight import (  # noqa: F401  (reached through this module too)
    krea2_ref_preflight_summary,
    preflight_krea2_reference_latents,
)
from .render_rows import ref_pose_shapes
from .render_validation import validate_render_topology
from .resolved_topology import data_parallel_degree

log = get_logger(__name__)
LATENT_DOWNSCALE_METADATA_KEY = "_dgxm_latent_downscale"
# Set by the sampler nodes when the sampler keeps the uncond pass at CFG 1.0,
# so every site that resolves the topology from this latent reads the same.
CFG_KEEPS_UNCOND_METADATA_KEY = "_dgxm_cfg_keeps_uncond"
# A Custom pass counts for H3, but never opts a graph into a cfg topology.
CUSTOM_UNCOND = "custom"
# Set beside it when the prompt pair's text rows differ (cfg_pair); a guider
# carries the same key for Sampler Custom, which sees no conditioning.
CFG_PAIR_DIFFERS_METADATA_KEY = "_dgxm_cfg_pair_rows_differ"
# Set beside them when the family's sharded forward refuses what the pair carries
# where cfg2 runs it (reference_preflight.sequence_split_refused).
CFG_PAIR_SEQUENCE_REFUSED_METADATA_KEY = "_dgxm_cfg_pair_sequence_refused"
# Each latent tag and the resolve_topology argument it sets; the third marks UltraTex views.
TOPOLOGY_TAGS = ((CFG_KEEPS_UNCOND_METADATA_KEY, "keeps_uncond"), (CFG_PAIR_DIFFERS_METADATA_KEY, "pair_differs"),
                 (VIEWS_METADATA_KEY, "views"),
                 (CFG_PAIR_SEQUENCE_REFUSED_METADATA_KEY, "sequence_refused"))
RESIDENT_ADOPTION_EVIDENCE_KEY = "_dgxm_adoption_evidence"


def validate_latent_downscale(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("latent_downscale must be an integer")
    if value <= 0:
        raise ValueError("latent_downscale must be a positive integer")
    return value


def sampler_latent(latent: dict, sampler_name: object, pair_differs: bool = False,
                   views: bool = False, sequence_refused: bool = False, *,
                   calls: object = None, cfg_value: object = None, custom_pass: bool = False) -> dict:
    """A copy of a sampler node's input latent, tagged for its sampler and pair.

    One tag marks a sampler that keeps the uncond pass at CFG 1.0
    (topology.sampler_keeps_uncond_at_cfg1), one a prompt pair whose text rows
    differ (cfg_pair.text_rows_differ), one a pair that carries UltraTex
    view inputs (adapters/flux_views), and one a pair the family's sharded
    forward refuses (reference_preflight.sequence_split_refused). Every site that resolves this render's
    topology reads them off the latent, so the Gate token and the render
    agree; inherited tags are dropped first, so a plain sampler never keeps
    one. ``calls`` (the pair, or a guider's spec) and ``cfg_value`` add the
    rows of every entry the model is called on (nodes/called_rows.py).
    latent_without_topology_metadata strips them before the wire.
    """
    from ..topology import sampler_keeps_uncond_at_cfg1
    from .called_rows import CALLED_ROWS_METADATA_KEY, called_rows

    tagged = dict(latent)
    for (key, _name), on in zip(TOPOLOGY_TAGS, (
            sampler_keeps_uncond_at_cfg1(sampler_name), pair_differs, views, sequence_refused),
            strict=True):
        tagged.pop(key, None)
        if on:
            tagged[key] = True
    if custom_pass:
        tagged[CFG_KEEPS_UNCOND_METADATA_KEY] = CUSTOM_UNCOND
    tagged.pop(CALLED_ROWS_METADATA_KEY, None)
    entries = called_rows(calls, tagged, cfg_value) if calls is not None else None
    if entries is not None:
        tagged[CALLED_ROWS_METADATA_KEY] = entries
    return tagged


def latent_without_topology_metadata(latent: dict) -> dict:
    """Remove private input metadata before building the next result.

    Waiver provenance belongs to the render that produced the input.
    ``consent_waiver.stamp_result`` carries it forward as inherited instead of
    letting a clean chained render claim or overwrite that waiver.
    """
    clean = dict(latent)
    clean.pop(LATENT_DOWNSCALE_METADATA_KEY, None)
    for key, _name in TOPOLOGY_TAGS:
        clean.pop(key, None)
    clean.pop("_dgxm_called_text_rows", None)  # called_rows.CALLED_ROWS_METADATA_KEY
    clean.pop(RESIDENT_ADOPTION_EVIDENCE_KEY, None)
    clean.pop(accuracy_waiver.STAMPED_RESULT_KEY, None)
    return clean


def preflight_packed_render_topology(
    model: Any,
    latent: dict,
    cfg_value: float | None,
    resolve_topology: Any,
    world: int | None = None,
) -> None:
    """Surface packed-DP refusal before Gate or session side effects."""
    samples = latent.get("samples")
    if (not is_direct_nested_tensor(samples, "input latent samples")
            or not hasattr(model.mesh, "topology_preset")):
        return  # a mesh stand-in without topology_preset cannot resolve a topology to validate
    if world is None:
        handle = getattr(model.mesh, "handle", None)
        world = getattr(model.mesh, "world", getattr(handle, "world", None))
    topo, _sage, _reason = resolve_topology(model, latent, cfg_value, world)
    validate_render_topology(model, topo, samples)


def _model_with_bound_handle(model: Any, handle: Any) -> Any:
    """Clone only the graph handle while preserving its shared policy dict."""
    if getattr(getattr(model, "mesh", None), "handle", None) is handle:
        return model
    if (hasattr(model, "__dataclass_fields__")
            and hasattr(model.mesh, "__dataclass_fields__")):
        return replace(model, mesh=replace(model.mesh, handle=handle))
    cloned = copy.copy(model)
    mesh = copy.copy(model.mesh)
    object.__setattr__(mesh, "handle", handle)
    object.__setattr__(cloned, "mesh", mesh)
    return cloned


def bind_packed_render_model(
    model: Any,
    latent: dict,
    cfg_value: float | None,
    *,
    resolve_topology: Any,
    ensure_live_fn: Any,
) -> tuple[Any, Any | None]:
    """Bind packed validation to the exact mesh resolution that it guards."""
    samples = latent.get("samples")
    mesh = getattr(model, "mesh", None)

    # Project consent before the packed-latent guard so every render path and
    # rank sees the same residency policy. Later quarantine enforcement may
    # overwrite it in the fail-closed direction. Residency belongs to the
    # checkpoint, not to the latent container type.
    from . import consent_projection

    consent_projection.project_for_render(model)

    if (not is_direct_nested_tensor(samples, "input latent samples")
            or mesh is None or not hasattr(mesh, "topology_preset")):
        return model, None

    handle = mesh.handle
    # Cluster config is mutable, so its cached world is advisory. Local GPU
    # count is fixed across healing and can retain the zero-lifecycle fast path.
    if not getattr(getattr(handle, "config", None), "hosts", ()):
        preflight_packed_render_topology(
            model, latent, cfg_value, resolve_topology)

    def validate_current_world(_config: Any, world: int) -> None:
        preflight_packed_render_topology(
            model, latent, cfg_value, resolve_topology, world=int(world))

    handle = ensure_live_fn(handle, mesh_preflight=validate_current_world)
    return _model_with_bound_handle(model, handle), handle


def preflight_minimax_h3_topology(model: Any, topo: Any) -> None:
    """Refuse H3 and MiniMax-H3-Image cfg/dp topology before mesh setup or worker RPC.

    H3 conditionings remain separate batch-1 calls, so cfg parallel has no
    batch to split. Packed data parallel is refused earlier; this predicate is
    its backstop. Sniff failures leave the earlier and worker-side guards in
    place. ``sniff_checkpoint`` is memoized by path metadata.
    """
    from ..adapters.minimax_h3 import MINIMAX_H3_BATCH_CAPPED_MESSAGE, minimax_h3_topology_would_reject
    from ..adapters.minimax_h3_image import FAMILY as H3_IMAGE
    from ..adapters.minimax_h3_image import MINIMAX_H3_IMAGE_BATCH_CAPPED_MESSAGE

    if not minimax_h3_topology_would_reject(
            int(getattr(topo, "cfg", 1)), int(getattr(topo, "dp", 1))):
        return
    try:
        import folder_paths

        from ..adapters.detect import sniff_checkpoint

        path = folder_paths.get_full_path("diffusion_models", model.unet_name)
        if path is None:
            return
        family = family_select.effective_family(
            sniff_checkpoint(path)[0], family_select.override_for_model(model))
    except Exception:
        return  # fail open: the packed-DP guard and the stock batch cap remain
    from ..adapters.base import UnsupportedModelError

    if family == H3_IMAGE:
        raise UnsupportedModelError(MINIMAX_H3_IMAGE_BATCH_CAPPED_MESSAGE)
    if family == "minimax_h3":
        raise UnsupportedModelError(MINIMAX_H3_BATCH_CAPPED_MESSAGE)


def _driver_footprint_preflight_for_request(
    model: Any, request: dict, family: str, path: str, credit: bool = False, doubt: str = "",
    fsdp_world: int = 0, cast_bytes: int | None = 0, quant_kind: str = "",
) -> None:
    """Check a pending driver-host DiT load (docs/TROUBLESHOOTING.md #52).

    Packed conditioning proves the driver stack is already in ``MemAvailable``,
    so this site reports but does not charge it. ``credit`` is the record's
    word for every preset alike (``nodes/residency_record``), and ``doubt`` the
    weights note where it could not credit a model the Workers may hold.
    ``fsdp_world`` is the shard build the loader's rule proves (``shard_world``).
    A stock cast uses the loader's device copy and host staging prices.
    """
    try:
        profile = driver_footprint.DRIVER_STACK_FAMILIES.get(family)
        if (profile is None or driver_footprint.preflight_disabled()
                or not mesh_safety.gpu_is_integrated() or cast_bytes is None):
            return
        avail = mesh_safety.mem_available_bytes()
        if avail is None:
            return  # off Linux: host MemAvailable bounds nothing here
        unet_name = getattr(model, "unet_name", "") or family
        mesh = getattr(model, "mesh", None)
        from .consent_rescue import mesh_worker_args

        worker_args = mesh_worker_args(mesh)
        weights_resident = credit or driver_footprint.weights_owned_by_activation_preflight(family)
        pixels, blocks, frames = driver_footprint.ref_pixel_volume_from_latents(
            request, profile)
        from .loader_preflight import placement_estimate

        estimate = placement_estimate(
            profile=profile,
            mem_available=avail if weights_resident else swap_credit.credited(avail),
            weight_bytes=driver_footprint.file_size_bytes(path),
            weights_resident=weights_resident,
            co_resident=box_names.driver_has_worker(mesh),
            slab_weights=False if cast_bytes else fsdp_load_price.placed_as(
                mesh, worker_args, quant_kind, residency_mode.pricing_value(worker_args)),
            cast_bytes=cast_bytes, ref_pixels=pixels, ref_blocks=blocks, ref_frames=frames,
            reserve=driver_footprint.reserve_bytes(worker_args), fsdp_world=fsdp_world)
        if doubt and estimate.weight_bytes:
            estimate = replace(estimate, notes={**estimate.notes, "weights": doubt})
        driver_footprint.driver_footprint_preflight(
            estimate, unet_name=unet_name, profile=profile)
    except driver_footprint.DriverFootprintCapacityError:
        raise
    except Exception as exc:  # a broken estimator must never block a render
        driver_footprint.unpriced("the render", getattr(model, "unet_name", "") or family, exc)


def shard_world(model: Any, quant_kind: str) -> int:
    """The world of the FSDP shard build this render's load will run, or 0.

    The loader's own rule (``loader_preflight.fsdp_shard_world``) with the
    loader's own worker args, so both sites price one load at one figure;
    0, the whole file, wherever it cannot prove a shard build on this host.
    """
    try:
        from .loader_preflight import effective_worker_args, fsdp_shard_world

        mesh = getattr(model, "mesh", None)
        return fsdp_shard_world(mesh, effective_worker_args(mesh), quant_kind)
    except Exception:
        return 0


def activation_footprint_preflight_for_request(
    model: Any, request: dict, latent: dict, *, weights_loaded: bool | None = None,
) -> int | None:
    """Run family-scoped capacity checks before worker RPC.

    Shared family/path resolution feeds the render-memory price and the driver-load,
    H3 render-fit and reference/pose activation checks (docs/TROUBLESHOOTING.md #52, #56,
    #47); a missing shape, file type or header with no forced family fails
    open. Before a check refuses, ``driver_unload`` frees what it can and runs
    it again; once all pass, ``pending_load_relief`` frees the driver for a load
    still to come that will not fit, refusing nothing. ``weights_loaded``
    stands in for the residency record for an explicit load decision. Returns the
    record's drop count where the price credited a resident or a swap, for
    ``price_again_after_drop``, else None."""
    unet_name = getattr(model, "unet_name", None)
    if not isinstance(unet_name, str):
        return None
    samples = latent.get("samples") if isinstance(latent, dict) else None
    if getattr(samples, "shape", None) is None:
        return None
    try:
        import folder_paths
    except ImportError:
        return None
    path = folder_paths.get_full_path("diffusion_models", unet_name)
    if path is None:
        return None  # resolve_topology's own FileNotFoundError covers this later
    if not path.lower().endswith((".safetensors", ".sft")):
        return None  # no safetensors header to sniff; conservative no-op
    forced_family = family_select.override_for_model(model)
    quant_kind = ""  # an unread kind proves no shard build: the whole file is charged
    try:
        sniffed, quant_kind = sniff_checkpoint(path)
        family = family_select.effective_family(sniffed, forced_family)
    except CheckpointSniffError:
        if forced_family is None:
            return None  # unreadable/implausible header; degrade rather than crash
        # A forced family stands on its own: an unreadable header is the case
        # the override exists to cover, so the preflights still run.
        family = forced_family
    if forced_family is not None:
        family_select.assert_override_admits_checkpoint(forced_family, path)
    family_select.warn_auto_admits_checkpoint(family, path)
    # Sampled once, before any check: where a failed dispatch left the record in
    # doubt, this asks the Workers on this box and settles it (nodes/residency_record).
    # The read and this render's dispatch hold no lock in common, and need none.
    # Both run inside one call of a synchronous pack node, and ComfyUI hands the
    # prompt thread to another prompt only between nodes, even with several
    # workflows in flight, so no other prompt's dispatch lands between them.
    # Each dispatch carries its own token, and its settle or failure touches
    # only the slots that token still owns. A door can still open after this
    # read: the render's own setup (a route or policy change), a heal inside its
    # submit, or the recycle route's drain on another thread. The load that then
    # follows can lose resident credit or the old model a swap would free.
    # A price that took either credit
    # returns the record's drop count. Its caller carries it to the submit
    # (``residency_record.credited_at``), and the submit prices again where
    # the count moved (``price_again_after_drop``).
    drops = residency_record.drops()
    credit, doubt = bool(weights_loaded), ""
    if weights_loaded is None:
        credit, doubt = pending_load_relief.credit(model)
    from .consent_rescue import mesh_worker_args
    from .graph_load_price import render_cast_bytes

    cast = 0 if credit else render_cast_bytes(model, family, path)
    fsdp_world = shard_world(model, quant_kind)
    from ..render_memory_price import pending_load_bytes, preflight_render_memory, rank_latent_shape, shared_render

    pending = None if credit else pending_load_bytes(path, fsdp_world=fsdp_world, cast_bytes=cast)
    # The grid the workers will sample, size tags applied, computed once for
    # every estimate below (the latent's own shape when comfy names no config).
    video_shape = latent_scale.rendered_latent_shape(
        path, samples, *latent_size_tags(latent))
    dp = data_parallel_degree(model, request, latent)
    shared = shared_render(model, request, latent, family=family, pending=pending, cast=cast)
    here = h3_activation._co_resident_enough(getattr(model, "mesh", None))   # else nothing samples on this box
    # In order: after an unload the run restarts at the check that refused.
    steps = [
        lambda: _driver_footprint_preflight_for_request(
            model, request, family, path, credit, doubt, fsdp_world, cast, quant_kind),
        lambda: h3_activation.preflight_h3_activation_for_request(
            model, request, latent, family=family, path=path, unet_name=unet_name,
            credit=credit, latent_shape=video_shape, doubt=doubt, fsdp_world=fsdp_world, cast_bytes=cast,
            worker_args=(mesh_worker_args(getattr(model, "mesh", None))
                         if family in (h3_activation.H3_FAMILY, h3_activation.H3_IMAGE_FAMILY) else None)),
    ]
    if here:
        steps.insert(0, lambda: preflight_render_memory(path, unet_name, video_shape, dp, pending, shared))
    if here and family in mesh_safety.REF_POSE_TOKEN_FAMILIES:
        steps.append(lambda: _ref_pose_activation_preflight(
            family, path, unet_name, request, rank_latent_shape(video_shape, dp), credit, cast))
    swapped = driver_unload.check_with_unload(
        steps, subject=unet_name, swap=(model, request), handle=getattr(getattr(model, "mesh", None), "handle", None))
    pending_load_relief.relieve(model, request, family=family, path=path, weights_loaded=weights_loaded)
    return drops if swapped or (weights_loaded is None and credit) else None


def price_again_after_drop(model: Any, request: dict, latent: dict) -> None:
    """Recheck once if setup removed a credited resident or swap source.

    The caller of the submit carries that price's word to it
    (``residency_record.credited_at``); a price that credited nothing is
    changed by no door. The submit calls this once its own setup is done and
    before it dispatches, so a load the setup made necessary is charged, and
    the driver's models are freed for it, as on a first render."""
    if residency_record.dropped_since_credit():
        log.info("render preflight: the Workers' models went after %s was priced as loaded; "
                 "pricing the render again before its dispatch", getattr(model, "unet_name", None))
        activation_footprint_preflight_for_request(model, request, latent)


def _ref_pose_activation_preflight(family: str, path: str, unet_name: str,
                                   request: dict, video_shape: Any, credit: bool,
                                   cast_bytes: int | None = 0) -> None:
    """The reference/pose check (#47) over every positive entry's extras, as
    ``render_rows.ref_pose_shapes`` reads them. ``video_shape`` is one
    data-parallel rank's. ``credit``: the residency record's word, as every check reads it."""
    ref_shapes, pose_shape = ref_pose_shapes(request)
    mesh_safety.activation_footprint_preflight(
        family, path, unet_name,
        video_shape=video_shape,
        ref_shapes=ref_shapes,
        pose_shape=pose_shape,
        sp_degree=1,  # sharding only shrinks the true footprint: never a
                      # false pass, at worst an over-eager refusal.
        weights_resident=credit, cast_bytes=cast_bytes,
    )


def preflight_sol_sequence_parallel(topo: Any, resolved_attention: object) -> None:
    """Refuse a sol-attn selection on a topology that keeps stock attention.

    Its own function because the eager-setup sites reach a worker before any
    render does: worker setup builds the sol implementation, which refuses
    sp 1 at construction, and a raise there unwinds through the setup rollback
    instead of telling the operator what to change.
    """
    from ..adapters.base import UnsupportedModelError
    from ..adapters.sol_attention import is_sol_kernel

    if not is_sol_kernel(resolved_attention):
        return
    sp_degree = int(getattr(topo, "ulysses", 1)) * int(getattr(topo, "ring", 1))
    if sp_degree >= 2:
        return
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        "the sol-attn kernel is sequence-parallel only and this render "
        f"resolves to a sequence-parallel degree of {sp_degree}, where the "
        "model keeps ComfyUI's own attention. Selecting it here would "
        "record a kernel that never ran. Run this workflow on a uly* "
        "topology, or use a SAGE_* kernel or TORCH_FLASH instead.",
    ))


def preflight_sol_attention(model: Any, topo: Any, resolved_attention: str,
                            handle: Any = None) -> None:
    """Refuse a sol-attn selection this topology, mesh or family cannot host.

    All three are known before dispatch, so refuse there: no lease is taken,
    no rank enters a collective, and the operator sees the reason instead of a
    worker error.

    Topology is the driver's own fact and is checked hard, as is a worker that
    reported no sol-attn kernel. The family is sniffed: a family outside the
    lever's scope refuses here; a failed sniff falls through to the worker's
    scope binding, because the worker's adapter comes from the loaded model and
    is the authority.
    """
    from ..adapters.base import UnsupportedModelError
    from ..adapters.sol_attention import (
        SOL_ATTN_FAMILIES,
        assert_family_supported,
        is_sol_kernel,
    )
    from ..adapters.sol_attention_guards import SOL_INSTALL_SPEC

    if not is_sol_kernel(resolved_attention):
        return
    preflight_sol_sequence_parallel(topo, resolved_attention)
    missing = [
        str(report.get("host") or f"rank {report.get('rank')}")
        for report in (getattr(handle, "worker_capabilities", None) or ())
        if isinstance(report, dict) and report.get("sol_attn") is False
    ]
    if missing:
        raise UnsupportedModelError(refusal(
            RefusalClass.PHYSICS,
            f"the sol-attn kernel is missing on {', '.join(sorted(set(missing)))}, as the "
            "Workers reported at their last setup, and every box in the mesh needs it: a rank "
            "that refuses inside a collective abandons the render and strands its peers. Install "
            "it into the Python that each named box's Worker runs (`python` in cluster.toml, "
            f"ComfyUI's own in local mode) with `{SOL_INSTALL_SPEC}`, then click Reset attached "
            "mesh in the DGX Monarch panel or restart ComfyUI, because only a new setup reports "
            "it again. Or use a SAGE_* kernel or TORCH_FLASH instead.",
            troubleshooting=84,
        ))
    try:
        import folder_paths

        from ..adapters.detect import sniff_checkpoint

        path = folder_paths.get_full_path("diffusion_models", model.unet_name)
        if path is None:
            return
        family = family_select.effective_family(
            sniff_checkpoint(path)[0], family_select.override_for_model(model))
    except Exception:
        return  # fail open: the worker's own adapter is the authority
    if family not in SOL_ATTN_FAMILIES:
        assert_family_supported(family)
