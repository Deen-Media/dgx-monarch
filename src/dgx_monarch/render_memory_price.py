"""Preflight ComfyUI's sample-time memory estimate on the driver.

Header-only model detection supplies ``memory_usage_factor`` to the stock
flash-path ``BaseModel.memory_required`` formula. Using two-byte inference
dtype and omitting conditioning extras yields a lower bound of ComfyUI's own
figure. Refuse a complete over-budget estimate before workers load weights;
missing or broken estimation makes no claim.

One render can be priced lower on a Worker than this bound: where every cond
carries UltraTex token masks the Flux forward drops background tokens in
every call, and a Worker prices the kept rows (``actor/held_rows_price.py``).
This preflight still counts the whole latent, so there it is a bound on
stock's figure, not on the Worker's. A negative with no masks holds the whole
latent, and the Worker's price is then at or above this one.

The check uses driver-host MemAvailable at every world size. It catches
sample-time overcommit that a successful weight load cannot exclude,
including single-rank renders with no cross-rank divergence guard. See
docs/VALIDATION.md, Memory calibration, for the measured partial-load refusal.

The estimate is one rank's. A sequence-parallel or cfg-parallel rank hands
ComfyUI the whole latent, and a data-parallel rank only its own slice of the
batch (``actor/sampling.split_batch_for_dp``), so the batch divides by the
data-parallel degree and by nothing else. The weights are not in the estimate.
Where the render's load first drops an old model, the reading counts what that
drop frees beyond the new model's own bytes (``swap_credit.credited``).

Where a load is still to come and ranks share the render, the check adds both
the model's bytes and what a Worker holds beside it (``shared_render``), keeps
the driver's reserve free, and counts the whole of the drop.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from . import box_names, capacity_fit, capacity_memory, driver_footprint, residency_mode, swap_credit
from .log import get_logger
from .memory_amounts import ceiling_gib, max_fitting_bytes, shortfall_gib
from .mesh_safety import (
    ACTIVATION_PREFLIGHT_DISABLE_ENV,
    env_enabled,
    gpu_is_integrated,
    mem_available_bytes,
)
from .refusal import RefusalClass, refusal
from .safetensors_header import MAX_HEADER_BYTES

log = get_logger(__name__)

_MIN_DTYPE_BYTES = 2  # bf16/fp16: the smallest inference dtype comfy selects
_MB = 1024 * 1024
_GUARD = "activation_footprint_preflight"

# WHAT A WORKER HOLDS BESIDE ITS MODEL where ranks share one render, before any activation:
# the shared memory of the exchange, 5.5 to 6.0 GiB, and its own private memory. Records of
# November 2026 on two DGX Sparks, with this release's development builds, read 162 fresh
# Workers in such renders of models other than LTX and MiniMax H3, without a LoRA: median 8.5
# GiB, and 132 at or under 9.0. Another 24 held up to 12.0 (MOSS-Image BF16 the most), which the
# reserve covers: it stays free above this price, and ComfyUI's own floor counts as part of
# it. Of the last six, four are first renders of FLUX.1 with 14.7 to 17.5 GiB of private
# memory, for no known reason, and two are slab loads that the count cannot split.
# Beside them dp2 read 5.0 to 5.5 and one GPU 1.8 to 3.0, which no price adds. ComfyUI's
# estimate covers the GPU memory of the render itself, so it is no part of this figure.
SHARED_RENDER_BYTES = 9 * 2 ** 30
# These have a figure of their own in their price at the loader or at the render.
_OWN_FIGURE_FAMILIES = frozenset({"ltx", "minimax_h3", "minimax_h3_image"})


@dataclass(frozen=True, slots=True)
class SharedRender:
    """What a load still to come adds where ranks share the render, and what must stay free."""

    held: int
    reserve: int
    sharded: bool = False  # an FSDP preset, whose load is one shard and not the whole file
    stock: bool = True  # a load of the whole file holds a host copy beside it, as it does without slab
    # What a stock load keeps free: 5 GiB in the Worker. Where the driver's loader prices the family
    # too, it asks for the reserve.
    floor: int = capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES


class RenderMemoryPriceError(RuntimeError):
    """Typed capacity refusal: comfy's own sample-time estimate exceeds the box.

    Never a ``StockLoadCapacityError``: that family routes to the residency
    rescue ladder, to the ceremony's "cross-residency reference cannot load
    under stock residency" verdict (``nodes/gate_cross_mode.py``) and to its
    capacity-stop conversion (``nodes/gate_ceremony.py``), and all three are
    false here. The weights load; what does not fit is ComfyUI's sample-time
    estimate for the latent size asked for (batch, frames and resolution), so a
    ledger row saying stock residency cannot load the checkpoint would mislead.
    """


def _header_bytes(f: Any, header_len: int) -> bytes:
    """The header a safetensors file declares, read only once its length is
    held to the strict parser's bound and to the file: a damaged length field
    would otherwise read the weights behind it into the driver's memory. A
    plain ValueError, not a refusal: every caller reads it as no claim."""
    size = os.fstat(f.fileno()).st_size
    if not 0 < header_len <= min(MAX_HEADER_BYTES, size - 8):
        raise ValueError(
            f"implausible safetensors header length {header_len} in a file of {size} bytes")
    raw = f.read(header_len)
    if len(raw) != header_len:
        raise ValueError(f"truncated safetensors header ({len(raw)} of {header_len} bytes)")
    return raw


def _meta_state_dict(path: str) -> dict[str, Any]:
    """Build a shapes-only meta state dict from the safetensors header."""
    return _meta_header(path)[0]


def _meta_header(path: str) -> tuple[dict[str, Any], dict[str, str] | None]:
    """The shapes-only meta state dict and the ``__metadata__`` strings of a header.

    The metadata is what comfy's loader hands its detection (``load_torch_file``
    with ``return_metadata``): None where the header carries none.
    """
    import torch

    from .safetensors_header import open_regular_file

    with os.fdopen(open_regular_file(path), "rb") as f:  # a FIFO raises, never blocks
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(_header_bytes(f, header_len))
    out: dict[str, Any] = {}
    for key, spec in header.items():
        if key == "__metadata__" or not isinstance(spec, dict):
            continue
        shape = spec.get("shape")
        if isinstance(shape, list):
            out[key] = torch.empty(shape, device="meta")
    metadata = header.get("__metadata__")
    return out, (dict(metadata) if isinstance(metadata, dict) else None)


def detect_comfy_model_config(path: str) -> Any:
    """The model config comfy's own detection names for this checkpoint header.

    Shapes only: no tensor is read. Raises when comfy is not importable or the
    header cannot be read, and returns ``None`` when comfy names no config.
    The render-memory price below and ``latent_scale`` (the auto-topology
    latent ratio and the rendered latent shape) need the same answer, so they
    share one detection, cached by path, mtime, ctime and size, the identity
    the header sniff uses (adapters/detect.py).
    """
    stat = os.stat(path)
    return _detect_by_identity(
        str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)


@lru_cache(maxsize=64)
def _detect_by_identity(
    path: str, _mtime_ns: int, _ctime_ns: int, _size: int
) -> Any:
    # Exceptions escape uncached, so a transient read failure is retried; a
    # header comfy names no config for is cached as None like any answer.
    return _detect_uncached(path)


def _detect_uncached(path: str) -> Any:
    return _detect_header(path)[0]


def _detect_header(path: str) -> tuple[Any, dict[str, Any]]:
    """Hand stock detection the loader's metadata and only shapes it can use."""
    sd, metadata = _meta_header(path)
    return _detect_from(_without_input_scales(sd, metadata), metadata)


def _without_input_scales(sd: dict[str, Any], metadata: dict[str, str] | None) -> dict[str, Any]:
    if "scaled_fp8" in sd and "_quantization_metadata" not in (metadata or {}):
        # Legacy conversion reads each input scale by value. Neither model
        # detection nor the latent format needs it. Preserve the weight scales.
        return {key: value for key, value in sd.items() if not key.endswith(".scale_input")}
    return sd


def detect_loadable_model_config(path: str) -> Any:
    """``detect_comfy_model_config`` for every file ComfyUI's model loader takes.

    A ``.ckpt``, ``.pt`` or ``.bin`` file has no safetensors header. ComfyUI's
    own reader names its shapes, on the meta device, so no weight is held.
    Raises where ComfyUI could not read the file either.
    """
    if path.lower().endswith((".safetensors", ".sft")):
        return detect_comfy_model_config(path)
    import comfy.utils
    import torch

    sd = comfy.utils.load_torch_file(path, safe_load=True, device=torch.device("meta"))
    return _detect_from(_without_input_scales(sd, None), None)[0]


def _detect_from(sd: dict[str, Any], metadata: dict[str, str] | None) -> tuple[Any, dict[str, Any]]:
    import comfy.model_detection as model_detection
    import comfy.utils

    # These steps follow comfy.sd.load_diffusion_model_state_dict's detection
    # and fallbacks, because callers must model what the loader will build: for
    # a drifted header that can be a different class than the artifact intends
    # (measured 2026-08-27: an l2p pixel-space file that comfy detects as latent
    # ZImage, factor 2.8). They do not match comfy exactly: the quant conversion
    # and fallbacks differ.
    sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)
    prefix = model_detection.unet_prefix_from_state_dict(sd)
    stripped = comfy.utils.state_dict_prefix_replace(
        sd, {prefix: ""}, filter_keys=True)
    if stripped:
        sd = stripped
    config = model_detection.model_config_from_unet(sd, "", metadata=metadata)
    if config is None:
        converted = model_detection.convert_diffusers_mmdit(sd, "")
        if converted is not None:
            config = model_detection.model_config_from_unet(converted, "")
    if config is None:
        config = model_detection.model_config_from_diffusers_unet(sd)
    return config, sd


def loader_config(path: str) -> tuple[Any, dict[str, Any]]:
    """The config comfy's loader builds for this header, and the state dict it builds from.

    Detection uses the file's own ``__metadata__``, as
    ``load_torch_file`` hands it to the loader: a class such as
    MiniMax-H3-Image's takes a value only the metadata holds. A legacy
    scaled-fp8 file's input scales are left out: the loader reads them by
    value, to drop the unit ones, and no class or count depends on them, so
    the read stays shapes-only. The four-Spark fold's stream readers and head
    read take this (adapters/stream_rows.unet_config,
    nodes/auto_streams.header_heads); the price and latent scale share
    that detection without retaining the state dict. Raises where comfy or the header cannot be read; the
    config is None where comfy names none. Cached by file identity.
    """
    stat = os.stat(path)
    return _loader_by_identity(str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)


@lru_cache(maxsize=16)
def _loader_by_identity(
    path: str, _mtime_ns: int, _ctime_ns: int, _size: int
) -> tuple[Any, dict[str, Any]]:
    return _detect_header(path)


def comfy_render_memory_bound(path: str, latent_shape: Any) -> tuple[int, dict] | None:
    """Comfy's flash-path render-memory estimate, lower-bounded, in bytes.

    Mirrors ``BaseModel.memory_required`` for the flash/xformers branch:
    ``area * dtype_size * 0.01 * memory_usage_factor * 1MB`` on the undoubled
    batch, evaluated on the config comfy's own detection names for this
    header. Returns ``None`` when comfy or the detection is unavailable.
    """
    try:
        shape = [int(s) for s in latent_shape]
        if len(shape) < 3 or any(s < 1 for s in shape):
            return None
        config = detect_comfy_model_config(path)
        if config is None:
            return None
        factor = float(getattr(config, "memory_usage_factor", 0.0))
        if factor <= 0:
            return None
        # The single-batch shape: comfy's placement decision compares free
        # memory against minimum_memory_required (sampler_helpers passes the
        # undoubled batch there), so the price mirrors that quantity; the
        # doubled cond+uncond estimate only sizes the optional headroom.
        area = shape[0]
        for s in shape[2:]:
            area *= s
        bound = int(area * _MIN_DTYPE_BYTES * 0.01 * factor * _MB)
        return bound, {
            "config": type(config).__name__, "memory_usage_factor": factor,
            "area": area, "dtype_bytes": _MIN_DTYPE_BYTES,
        }
    except Exception as exc:
        log.debug("render memory bound unavailable for %s: %r", path, exc)
        return None


def _floors_bytes() -> int:
    """Comfy's reserve-inclusive inference floor, or a fixed floor."""
    try:
        import comfy.model_management as mm

        # Comfy's minimum_inference_memory already includes
        # extra_reserved_memory; adding it again doubles --reserve-vram.
        return int(mm.minimum_inference_memory())
    except Exception:
        return 9 * 2**30


def rank_latent_shape(latent_shape: Any, dp: int) -> tuple[int, ...]:
    """The latent one rank samples where ``dp`` data-parallel ranks split the batch.

    A batch the degree does not divide rounds up: the submit refuses that render
    (``nodes/render_validation``), so the price only has to not go under it."""
    batch, *rest = (int(size) for size in latent_shape)
    return (-(-batch // max(int(dp), 1)), *rest)


def pending_load_bytes(path: str, *, fsdp_world: int = 0, cast_bytes: int | None = 0) -> int | None:
    """The bytes a load still to come puts on this host, or None where nothing can size it.

    The figure ``h3_activation`` charges for the same load: a stock cast's own
    copy, one rank's shard where the loader's rule proves an FSDP shard build,
    else the file."""
    if cast_bytes is None or cast_bytes > 0:
        return cast_bytes
    size = driver_footprint.file_size_bytes(path)
    if fsdp_world >= 2 and size:
        return driver_footprint.fsdp_shard_build_bytes(size, fsdp_world)
    return size or None


def shared_render(model: Any, request: Any, latent: Any, *, family: str,
                  pending: int | None, cast: int | None = 0) -> SharedRender | None:
    """What this box's Worker will hold beside a model it has yet to load, or None for no charge.

    Only where sequence or cfg ranks share the render, on a box that has a Worker, and never
    where the Workers hold the model (``pending`` is None), since the reading has it by then. A
    Worker that rendered another model has most of it already. The driver cannot see that and
    charges all of it, so the price is up to about 10 GiB high there. A model that ComfyUI
    manages need not fit whole, so it is left out, and so is a topology nothing can resolve.
    """
    if not pending or family in _OWN_FIGURE_FAMILIES:
        return None
    try:
        from .nodes.common import _resolve_topology_for_latent
        from .nodes.consent_rescue import mesh_worker_args
        from .nodes.loader_preflight import _effective_slab

        worker_args = mesh_worker_args(model.mesh)
        if residency_mode.requested(worker_args) or not box_names.driver_has_worker(model.mesh):
            return None
        guider = request.get("guider")  # its CFG as in ``resolved_topology.data_parallel_degree``
        cfg = guider.get("cfg", 1.0) if isinstance(guider, dict) else request.get("cfg")
        world = int(getattr(box_names.pricing_handle(model.mesh), "world", None) or model.mesh.world)
        topology = _resolve_topology_for_latent(model, latent, cfg, world)[0]
        if topology.sequence_parallel <= 1 and topology.cfg <= 1:
            return None
        reserve = driver_footprint.reserve_bytes(worker_args)
        return SharedRender(
            SHARED_RENDER_BYTES, reserve, sharded=topology.fsdp,
            stock=not _effective_slab(worker_args, family, cast=bool(cast)),
            floor=reserve if family in driver_footprint.DRIVER_STACK_FAMILIES else capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES)
    except Exception as exc:
        log.debug("no shared-render charge: %r", exc)
        return None


def refuse_shared_render(
    *, unet_name: str, file: int, pending: int, shared: SharedRender, bound: int, detail: dict,
    kept: int, avail: int, swapped: bool, sampled: str,
) -> None:
    """Raise the same refusal where the model's load is still to come and ranks share the render.

    The load has a price of its own, which the Worker asks for next: a stock load holds the file
    and the host copy it is placed from. So each way out is priced at the larger of the two and
    named only where it fits both: memory, up to what the box has in all, a file, a sampling
    estimate, and one GPU, which loads the whole file and holds no shared part."""
    from .nodes.render_validation import _ONE_GPU

    def gib(value: int) -> str:
        return f"{value / 2**30:.1f}"

    def load(size: int, copy: int) -> int:
        """What loading ``size`` bytes asks for, ``copy`` the device's bytes under a dtype cast."""
        if not shared.stock:
            return (copy or size) + kept
        return capacity_fit.stock_required_bytes(size, copy) - capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES + shared.floor

    cast = 0 if shared.sharded or pending == file else pending
    whole = load(file, cast)
    loading = pending + kept if shared.sharded else whole
    need = pending + shared.held + bound + kept
    beside = avail - shared.held - bound - kept
    total = (capacity_memory.read_meminfo() or {}).get("MemTotal", 0)
    ways = []
    if not total or max(need, loading) <= total:
        ways.append(f"{shortfall_gib(max(need, loading) - avail)} GiB more free memory (stop co-resident LLM "
                    "servers, dgxm reap)")
    if pending == file:
        room = max_fitting_bytes(avail - shared.floor, 1.0, capacity_fit.STOCK_PLACEMENT_RATIO) \
            if shared.stock else avail - kept
        if (largest := min(beside, room)) >= 2**30:
            ways.append(f"a file of this model of at most {ceiling_gib(largest)} GiB")
    if loading <= avail and avail - need + bound >= 2**30 // 10:
        ways.append("a lower resolution, frame count or batch size, for an estimate of at most "
                    f"{ceiling_gib(avail - need + bound)} GiB")
    one_gpu = max((cast or file) + bound + kept, whole)
    if one_gpu <= avail:
        ways.append(f"{_ONE_GPU}, which needs about {gib(one_gpu)} GiB here")
    fits = ("What would fit here: " + "; ".join([*ways[:-1], ("or " if ways[1:] else "") + ways[-1]]) if ways
            else f"Nothing that this check can name fits here: the box has {gib(total)} GiB of memory in all")
    peak = (f"The load alone needs {gib(loading)} GiB, for the file and the host copy it is placed from. "
            if loading > need else "")  # a slab load or a shard never does
    raise RenderMemoryPriceError(refusal(
        RefusalClass.CAPACITY,
        f"render memory preflight refuses {unet_name}: this render needs {gib(need)} GiB on this "
        f"box and {gib(avail)} GiB is available{' once the old model is dropped' if swapped else ''}. "
        f"The load still to come takes {gib(pending)} GiB, a Worker that shares a render holds about "
        f"{gib(shared.held)} GiB beside its model, ComfyUI's own sample-time estimate for {sampled} is at "
        f"least {gib(bound)} GiB (model config {detail.get('config')}), and {gib(kept)} GiB must stay "
        f"free. {peak}{fits}. If these Workers have rendered another "
        f"model, recycle them first: they hold most of the {gib(shared.held)} GiB already. "
        f"Set {ACTIVATION_PREFLIGHT_DISABLE_ENV}=1 to bypass this preflight (docs/TROUBLESHOOTING.md #79).",
        guard=_GUARD, waivable=False))


def refuse_render_memory(
    *, unet_name: str, bound: int, detail: dict, floors: int, avail: int,
    sampled: str = "this latent size", after_swap: str = "",
) -> None:
    """Raise the typed capacity refusal for an over-box render estimate.

    ``sampled`` names what the estimate covers, and ``after_swap`` the new
    model's bytes where ``avail`` counts an old model's drop."""
    raise RenderMemoryPriceError(refusal(
        RefusalClass.CAPACITY,
        f"render memory preflight refuses {unet_name}: ComfyUI's own sample-"
        f"time estimate needs at least {bound / 2**30:.1f} GiB for "
        f"{sampled} (model config {detail.get('config')}, "
        f"memory_usage_factor {detail.get('memory_usage_factor')}, smallest "
        f"inference dtype) plus {floors / 2**30:.1f} GiB of inference floor "
        f"and reserve, against {avail / 2**30:.1f} GiB available{after_swap}. At sample "
        "time ComfyUI would offload every weight, then stream and cast every "
        "block on every step. On 2026-09-02 a single-box render whose estimate did "
        "not fit filled the host's memory with no OOM kill. Across ranks the partial loads "
        "also diverge, and the cross-rank divergence guard refuses only after "
        "every rank has loaded. Reduce the resolution, frame count "
        "or batch size, use a smaller model (a lower-precision file of the same "
        "model does not lower this estimate; it helps only where the available "
        "figure is the room left with the model's weights loaded), or set "
        f"{ACTIVATION_PREFLIGHT_DISABLE_ENV}=1 to bypass this preflight "
        "(docs/TROUBLESHOOTING.md #79).",
        guard=_GUARD, waivable=False))


def preflight_render_memory(
    path: str, unet_name: str, latent_shape: Any, dp: int = 1,
    pending_bytes: int | None = None, shared: SharedRender | None = None,
) -> None:
    """Refuse before dispatch when comfy's estimate for one rank cannot fit the host.

    Reads no world size on purpose: the price reads the driver host's own
    MemAvailable at every world size, and a single-box render has no cross-rank
    guard behind it. ``latent_shape`` is the whole batch and ``dp`` the
    data-parallel ranks that split it. ``pending_bytes`` is the size of a load
    still to come, or None where the weights are resident or cannot be sized;
    then no swap credit is taken. With ``shared`` that load is charged too, so the
    credit is the whole of what the drop frees.
    """
    try:
        if not gpu_is_integrated() or env_enabled(ACTIVATION_PREFLIGHT_DISABLE_ENV):
            return
        shape = rank_latent_shape(latent_shape, dp)
        found = comfy_render_memory_bound(path, shape)
        if found is None:
            return
        bound, detail = found
        read = mem_available_bytes()
        if read is None:
            return
        floors = _floors_bytes()
        whole = int(latent_shape[0])
        sampled = "this latent size" if shape[0] == whole else (
            f"one data-parallel rank's {shape[0]} of the {whole} latents in this batch")
        if shared is not None and pending_bytes:
            avail, kept = swap_credit.credited(read), max(floors, shared.reserve)
            if pending_bytes + shared.held + bound + kept > avail:
                refuse_shared_render(
                    unet_name=unet_name, file=driver_footprint.file_size_bytes(path), pending=pending_bytes,
                    shared=shared, bound=bound, detail=detail, kept=kept, avail=avail,
                    swapped=avail != read, sampled=sampled)
            return
        avail = read if pending_bytes is None else swap_credit.credited(read, pending_bytes)
        if bound + floors <= avail:
            return
        refuse_render_memory(
            unet_name=unet_name, bound=bound, detail=detail, floors=floors, avail=avail,
            sampled=sampled,
            after_swap="" if avail == read else (
                " once the old model is dropped and this one's "
                f"{(pending_bytes or 0) / 2**30:.1f} GiB is loaded"))
    except RenderMemoryPriceError:
        raise
    except Exception as exc:
        log.debug("render memory preflight failed open: %r", exc)
        return
