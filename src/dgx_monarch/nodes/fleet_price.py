"""Price the local part of one wave of independent, world-one renders."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from .. import (
    box_names,
    capacity_agreement,
    capacity_fit,
    capacity_lora_change,
    capacity_reply,
    driver_footprint,
    driver_unload,
    family_select,
    h3_activation,
    h3_rows,
    latent_scale,
    mesh_safety,
    render_memory_price,
    residency_mode,
    swap_credit,
)
from ..actor import capacity_quote
from ..refusal import RefusalClass, refusal
from ..sampling_contract import latent_size_tags
from . import graph_load_price, pending_load_relief, render_preflight, residency_record
from .render_rows import ref_pose_shapes


@dataclass(frozen=True)
class Phase:
    """Additional bytes with and without the shared host floor."""

    total: int
    floor: int = 0

    @property
    def private(self) -> int:
        return max(self.total - self.floor, 0)


def wave_bytes(jobs: list[list[Phase]]) -> int:
    """Any job can be loading while another samples.

    Choose each job's largest private demand. Then allow one job to take
    its largest floor-inclusive price instead. Maximizing over that choice
    gives the largest simultaneous sum with the highest active floor once.
    """
    private = [max(p.private for p in phases) for phases in jobs]
    return sum(private) + max((max(p.total for p in phases) - base
                               for phases, base in zip(jobs, private, strict=True)), default=0)


def _sample(model: Any, family: str, path: str, request: dict, latent: dict,
            shape: Any, weights: int) -> list[Phase]:
    phases = [Phase(0)]
    if h3_activation.preflight_disabled():
        return phases
    bound = render_memory_price.comfy_render_memory_bound(path, shape)
    if bound is not None:
        floor = render_memory_price._floors_bytes()
        phases.append(Phase(weights + bound[0] + floor, floor))
    if family in (h3_activation.H3_FAMILY, h3_activation.H3_IMAGE_FAMILY):
        image = family == h3_activation.H3_IMAGE_FAMILY
        rows = h3_rows.rows_from_request(request, latent, video_shape=shape, image=image)
        if not image:
            rows = h3_activation.largest_window_rows(rows, h3_activation.model_windows(model))
        if rows.resolved:
            reserve = driver_footprint.reserve_bytes(model.mesh.worker_args)
            phases.append(Phase(weights + h3_activation.activation_bytes_for(rows, 1) + reserve, reserve))
    elif family in mesh_safety.REF_POSE_TOKEN_FAMILIES:
        try:
            count = sum(mesh_safety.ref_pose_token_counts(shape, *ref_pose_shapes(request)))
        except (TypeError, ValueError, OverflowError):
            return phases
        width = mesh_safety.REF_POSE_TOKEN_FAMILIES[family]
        phases.append(Phase(weights + count * width * mesh_safety._ACTIVATION_BF16_BYTES
                            * mesh_safety._ACTIVATION_BLOCK_FACTOR))
    return phases


def _quotes(model: Any, wire: dict, targets: tuple[int, ...], local: tuple[int, ...]) -> dict:
    """A capacity reply says what ensure would do. Status also checks eviction."""
    handle = model.mesh.handle
    request = capacity_reply.quote_request([dict(wire, slot="cond")])
    answers = capacity_agreement.collect(handle, request, handle.world, actor_indices=targets)
    if (tuple(a.rank for a in answers) != targets
            or any(a.silent or len(a.quotes) != 1 or a.quotes[0].slot != "cond" for a in answers)):
        capacity_agreement._refuse_unavailable(
            "Fleet could not confirm the conditional load on every local Worker in this wave. "
            "Check Worker health and retry the queue.")
    quotes = {a.rank: a.quotes[0] for a in answers}
    reuse = {index for index, q in quotes.items() if q.would_load == capacity_quote.WOULD_LOAD_REUSE}
    if reuse:
        rows = pending_load_relief.status_rows_here(model.mesh)
        held = (model.unet_name, residency_mode.normalize_options(model.options))
        for i, index in enumerate(local):
            if index in reuse and (not rows or len(rows) != len(local)
                                   or residency_record._row_base(rows[i], "cond") != held):
                del quotes[index]
    return quotes


def _measured(quote: Any, size: int) -> tuple[Phase, int] | None:
    """The Worker's own peak includes casts, staging, bakes and any credit.

    A release can fund its own job's later sample. Another job could already
    be sampling before this one drops its slot, so each job contributes at
    least zero to the wave.
    """
    block = quote.slab_measured if quote.use_slab else quote.measured
    if not isinstance(block, dict) or block.get("checkpoint_bytes") != size:
        return None
    required = block.get("required_bytes")
    if type(required) is not int or required < 0:
        return None
    if (quote.would_load == capacity_quote.WOULD_LOAD_REUSE
            and quote.verdict == capacity_quote.VERDICT_FITS and not quote.priced
            and block.get("probe") == capacity_quote.PROBE_REUSE and required == 0):
        return Phase(0), 0
    if not quote.priced or block.get("applies") is not True:
        return None
    if quote.use_slab:
        slab_floor = block.get("floor_bytes")
        if type(slab_floor) is int and 0 <= slab_floor <= required and block.get(capacity_lora_change.IN_PLACE):
            return Phase(required, slab_floor), 0  # a LoRA change in the slab this Worker already holds
        if (block.get("probe") != capacity_fit.PROBE_SLAB_LOAD_FIT or type(slab_floor) is not int
                or slab_floor < 0 or required < size + slab_floor):
            return None
        return Phase(required, slab_floor), size
    floor = capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
    if block.get("probe") == capacity_fit.PROBE_PREFLIGHT_WALL:
        if "stack_read_bytes" not in block:
            return Phase(required, floor), size
        cast = block.get("cast_bytes", 0)
        if type(cast) is not int or cast < 0:
            return None
        resident = cast or size
        child = block.get("read_stock_v1")
        if child is not None:
            if (not isinstance(child, dict)
                    or child.get("probe") != capacity_fit.PROBE_STOCK_LOAD_FIT
                    or child.get("checkpoint_bytes") != size
                    or child.get("cast_bytes", 0) != cast
                    or child.get("mem_available_bytes") != block.get("mem_available_bytes")
                    or type(child.get("required_bytes")) is not int
                    or child["required_bytes"] >= required
                    or "dropped" in child
                    or "bake" in child
                    or "bake_bytes" in child):
                return None
            credit = child.get("credit_bytes", 0)
            if type(credit) is not int or credit < 0:
                return None
            if credit and not quote.resident_names.get(quote.slot):
                return Phase(required, floor), resident
            return Phase(required, floor), resident - min(credit, resident)
        if mesh_safety.env_enabled(swap_credit.DISABLE_ENV):
            held = quote.resident_bytes.get(quote.slot)
            if not quote.resident_names.get(quote.slot) or type(held) is not int or held <= 0:
                capacity_agreement._refuse_unavailable(
                    "Fleet cannot bound a disabled swap credit without underlying stock evidence. "
                    "Re-enable swap credit or update the Worker before retrying the queue.")
            required = max(required, required - 1 + held)
        return Phase(required, floor), resident
    if block.get("probe") != capacity_fit.PROBE_STOCK_LOAD_FIT:
        return None
    if block.get("bake") == "in_place":
        return Phase(required, floor), 0
    cast = block.get("cast_bytes", 0)
    credit = block.get("credit_bytes", 0)
    if (type(cast) is not int or cast < 0 or type(credit) is not int or credit < 0
            or (credit and quote.would_load != capacity_quote.WOULD_LOAD_SWAP)
            or required + credit < capacity_fit.stock_required_bytes(size, cast)):
        return None
    dropped, _ = swap_credit._row_credit(quote, quote.slot)
    if dropped and mesh_safety.env_enabled(swap_credit.DISABLE_ENV):
        required = capacity_fit.stock_required_bytes(size, cast) + block.get("bake_bytes", 0)
        dropped = credit = 0
    # A change on the same base also credits the old stack's backup in the
    # load price. That backup cannot fund activations on the new stack.
    resident = cast or size
    return Phase(required, floor), resident - (dropped or min(credit, resident))


def _placement(quote: Any, size: int, cast: int | None, args: dict, family: str) -> tuple[Phase, int]:
    """Return the peak load and the additional resident bytes at sample time."""
    resident = 0 if cast is None else cast or size
    floor = capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
    if quote is not None and size > 0 and quote.checkpoint_bytes == size:
        measured = _measured(quote, size)
        if measured is not None:
            return measured
    # A skipped or unmatched probe cannot establish a swap, a cast or a bake.
    # Keep any independently sized terms, even if the activation is unknown.
    if resident and not residency_mode.requested(args):
        route = pending_load_relief.no_quote_floor(args, family)
        if route == pending_load_relief.FLOOR_STOCK or cast:
            return Phase(capacity_fit.stock_required_bytes(size, cast or 0), floor), resident
        if route == pending_load_relief.FLOOR_SLAB:
            floor = capacity_fit.slab_floor_bytes(size, driver_footprint.reserve_bytes(args))
            return Phase(size + floor, floor), resident
    return Phase(resident), resident


def preflight(spec: Any, handle: Any, authorization: Any, jobs: list, local: tuple[int, ...],
              latent: dict, cfg: float, sampler: str) -> Callable[[], None] | None:
    """Check this wave on the handle that actually completed Fleet setup."""
    targets = tuple(i for i in local if i < len(jobs))
    if not targets:
        return None
    skip_load = driver_footprint.preflight_disabled()
    if skip_load and h3_activation.preflight_disabled():
        return None
    try:
        import folder_paths
    except ImportError:
        return None
    wire = authorization.model_request
    path = folder_paths.get_full_path("diffusion_models", wire["unet_name"])
    if not path or not mesh_safety.gpu_is_integrated() or mesh_safety.mem_available_bytes() is None:
        return None
    layout = box_names.actor_layout(handle)
    stamp = capacity_reply.setup_stamp(handle)
    args = dict(handle.active_worker_args)
    reserve = driver_footprint.reserve_bytes(args)
    model = replace(spec, mesh=replace(spec.mesh, handle=handle, topology_preset="auto", worker_args=args),
                    unet_name=wire["unet_name"], options=wire.get("options") or {}, slot="cond",
                    loras=tuple(wire.get("loras") or ()), context_windows=wire.get("context_windows"))
    family = family_select.override_for_model(model)
    if not family:
        try:
            family = render_preflight.sniff_checkpoint(path)[0]
        except render_preflight.CheckpointSniffError:
            family = ""
    size = driver_footprint.file_size_bytes(path)
    cast = graph_load_price.render_cast_bytes(model, family, path)
    tagged = render_preflight.sampler_latent(latent, sampler)
    try:
        shape = latent_scale.rendered_latent_shape(path, latent.get("samples"), *latent_size_tags(latent))
    except (TypeError, ValueError, AttributeError, OverflowError):
        shape = ()  # keep the price of the load on an unreadable grid

    drops = residency_record.drops()

    def require_current() -> None:
        if (layout.local != local or not layout.setup or layout.setup[-1] != "fleet"
                or capacity_reply.setup_stamp(handle) != stamp or handle.active_worker_args != args
                or box_names.actor_layout(handle) != layout):
            capacity_agreement._refuse_unavailable(
                "Fleet setup changed while pricing a wave. Retry the queue on the current Workers.")

        if residency_record.drops() != drops:
            capacity_agreement._refuse_unavailable(
                "Worker residency changed while pricing this Fleet wave. Retry the queue.")

    def check() -> None:
        require_current()
        quotes = _quotes(model, wire, targets, local)
        phases = []
        for index in targets:
            load, weights = _placement(quotes.get(index), size, cast, args, family)
            if skip_load:
                load = Phase(0)
            elif load.total and family in driver_footprint.DRIVER_STACK_FAMILIES and reserve > load.floor:
                load = Phase(load.total + reserve - load.floor, reserve)
            sample = _sample(model, family, path, dict(jobs[index], cfg=cfg), tagged, shape, weights)
            phases.append([load, *sample])
        needed = wave_bytes(phases)
        available = mesh_safety.mem_available_bytes()
        require_current()
        if available is not None and needed > available:
            raise mesh_safety.StockLoadCapacityError(refusal(
                RefusalClass.CAPACITY,
                f"Fleet cannot start this wave of {len(targets)} local jobs. "
                f"The estimated load and sample peak is {needed:,} bytes with {available:,} bytes "
                f"available. Free at least {needed - available:,} more "
                f"{'byte' if needed - available == 1 else 'bytes'}, reduce resolution "
                "or run fewer simultaneous jobs on this host.",
                guard="cross_rank_capacity", waivable=False))

    driver_unload.check_with_unload([check], subject=model.unet_name, handle=handle)
    return require_current
