"""Driver-side UMA footprint estimation and capacity refusal.

The render price charges a pending DiT load. The driver stack is reflected in
``MemAvailable`` by then (docs/TROUBLESHOOTING.md #52). Which configured host is
this box, and so whose weights the driver charges, is host_locality's answer.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from . import box_names, capacity_fit, mesh_safety, residency_mode
from .box_names import driver_has_worker as driver_has_worker
from .capacity_floor import ABSOLUTE_HOST_FLOOR_BYTES
from .h3_rows import positive_entries
from .host_locality import host_is_local as host_is_local  # callers ask through this name
from .loader_options import weight_dtype_from_options
from .log import get_logger
from .memory_amounts import ceiling_gib, max_fitting_bytes
from .memory_amounts import reported_shortfall_gib as reported_shortfall_gib
from .memory_amounts import shortfall_gib as shortfall_gib
from .refusal import RefusalClass, refusal

log = get_logger(__name__)

_GIB = 2 ** 30

# The activation estimator has a separate bypass.
DRIVER_PREFLIGHT_DISABLE_ENV = "DGXM_DISABLE_DRIVER_PREFLIGHT"

# A larger operator reserve takes precedence over the shared host floor.
_DEFAULT_RESERVE_BYTES = ABSOLUTE_HOST_FLOOR_BYTES

# What a stock load holds above the file while it places the weights (the host copy beside
# the device copy), shared with the worker's stock price in ``capacity_fit`` so both charge
# one placement once. Charged only when ``slab_weights`` is explicitly off: under auto and
# comfy-managed residency this module cannot prove which placement path ran.
_STOCK_PLACEMENT_RATIO = capacity_fit.STOCK_PLACEMENT_RATIO

# What this host commits while it builds one FSDP shard: 1.05 of the shard (docs/VALIDATION.md,
# FSDP calibration). It sits below the worker's
# ``capacity_fit.fsdp_materialize_factor``, measured on 2026-08-26, before the copy-on-write fix
# (the same section), when the build's device copy broke the checkpoint mapping
# and a rank paid its shard twice. With the bounce copy a rank holds its shard once; the 0.05
# covers allocator slack and the fp32 islands a rank replicates (0.1 and 0.045 percent of the
# file for H3 and LTX 2.5). A family near the admitted 5 percent island cap (Krea2's islands
# are 4.9 percent of its file) would sit about 3 percent of its shard above this estimate; the
# worker capacity check can refuse it. This assumes the bounce copy is deployed on every box
# that loads; without it a rank pays about twice its shard. The worker's walls keep the higher
# factor, so nothing here admits a 60 GiB-class load a worker would refuse.
FSDP_SHARD_BUILD_FACTOR = 1.05

# The one pinned bounce buffer a build allocates for the row copy and frees
# when it closes (``adapters/fsdp_shard_build.DeviceCopier``).
FSDP_BOUNCE_BUFFER_BYTES = 256 * 1024 * 1024


def fsdp_shard_fraction(world: int) -> float:
    """The share of the file the price charges one rank, never under a pair's half.

    A rank's own shard is 1/world. No leg has measured a world past 2, and the
    clamp keeps a stale handle's world from charging under what the pair costs.
    """
    return max(1.0 / max(int(world), 1), 0.5)


def fsdp_shard_build_share(world: int) -> float:
    """The multiple of the file one rank commits: its share times the build factor."""
    return fsdp_shard_fraction(world) * FSDP_SHARD_BUILD_FACTOR


def fsdp_shard_build_bytes(size_bytes: int, world: int) -> int:
    """One rank's shard, what the build holds above it, and the bounce buffer."""
    return (int(max(size_bytes, 0) * fsdp_shard_build_share(world))
            + FSDP_BOUNCE_BUFFER_BYTES)


SMALLER_TE = "use a smaller text-encoder artifact"
PRUNED_DIT = "use a pruned or quantized DiT artifact"
FEWER_REFS = (
    "cut the number or size of reference blocks, the canvas, or the clip "
    "length (the reference node truncates every reference video to the "
    "generation frame count, so submitting fewer frames alone changes nothing)"
)
# No page-cache step: MemAvailable, the figure these checks read, already counts it.
FREE_MEMORY = "free host memory (stop co-resident LLM servers, dgxm reap)"
SMALLER_CANVAS = (
    "shrink the canvas or the clip length: video rows are latent frames times "
    "(height//32) times (width//32), so both axes are linear"
)
SPLIT_SEQUENCE = (
    "split the rows over more Sparks than this render uses, with a uly* or ring* preset "
    "whose degree is the whole world (uly2 on two, uly4 on four): only sequence parallel "
    "divides the rows of one clip. For video without audio whose prompt and negative run in "
    "one call, a cfg2 preset gives each Spark one of the two clips. From one Spark, either "
    "helps on a large canvas only: a Spark that shares a render holds about 7 GiB more. From "
    "a dp preset neither helps on the same number of Sparks"
)


class DriverFootprintCapacityError(mesh_safety.StockLoadCapacityError):
    """Capacity refusal recognized by the stock-load gate classification.

    Gate details are truncated to 200 characters, so refusal messages put the
    budget before the artifact name and leave the full options in the log.
    """


@dataclass(frozen=True, slots=True)
class DriverStackProfile:
    """One family's driver-side row. A new family is one DRIVER_STACK_FAMILIES
    entry, as in REF_POSE_TOKEN_FAMILIES; an unregistered family is unchecked."""

    family: str
    ref_extras_keys: tuple[str, ...]
    fitting_options: tuple[str, ...]
    dit_note: str = ""


DRIVER_STACK_FAMILIES: dict[str, DriverStackProfile] = {
    # H3 options omit multi-host splitting: Ulysses and Ring replicate the weights. FSDP does
    # not, and the loader refusal names a pair's uly2+fsdp preset, whose first render runs the
    # gate's clean-reload proof, wherever that price fits (nodes/graph_load_price);
    # p-h3-image's BF16 uly2+fsdp render matched resident uly2 pixel for pixel on 2026-11-05.
    "minimax_h3": DriverStackProfile(
        family="minimax_h3",
        ref_extras_keys=("minimax_refs", "minimax_keyframes"),
        fitting_options=(SMALLER_TE, PRUNED_DIT, FEWER_REFS, FREE_MEMORY),
        # One row for both models ComfyUI builds as MiniMaxH3: H3 video and
        # p-h3-image (docs/MODELS.md), so the note names each one's files.
        dit_note="for MiniMax H3 video, the pruned int8 and fp8 reference-to-video "
                 "artifacts are 19.5 GiB each against bf16's 61.7; for p-h3-image, "
                 "the int8_convrot DiT is 19.8 GiB and the w4a8 DiT 12.4 GiB against "
                 "bf16's 37.7",
    ),
    # MiniMax-H3-Image: H3's reference pictures beside a Qwen3-VL 32B text encoder.
    "minimax_h3_image": DriverStackProfile(
        family="minimax_h3_image", ref_extras_keys=("minimax_refs",),
        fitting_options=(SMALLER_TE, PRUNED_DIT, FEWER_REFS, FREE_MEMORY),
        dit_note="the int8_convrot DiT is 19.5 GiB and the w4a8 DiT 11.7 GiB against bf16's "
                 "37.5; the Qwen3-VL 32B encoder is 14.6 GiB at nvfp4_awq, 25.3 at int8_convrot"),
    # LTX prices two token streams rather than reference blocks, so it declares no
    # ref_extras_keys: the row charge arrives from ltx25_activation through the loader-site
    # driver-stack window.
    "ltx": DriverStackProfile(
        family="ltx",
        ref_extras_keys=(),
        fitting_options=(SMALLER_CANVAS, SPLIT_SEQUENCE, PRUNED_DIT,
                         SMALLER_TE, FREE_MEMORY),
        dit_note="the int8-convrot 22B artifact is 20.0 GiB against bf16's "
                 "39.1, and its gemma4 text encoder is 14.3 GiB at int8 "
                 "against 24.5 at bf16",
    ),
    # MOSS-Image, its Base and Kromoss: no reference or activation rows, but the
    # 18.0 GiB encoder is the largest file their graphs load on the driver.
    "moss_image": DriverStackProfile(
        family="moss_image",
        ref_extras_keys=(),
        fitting_options=(SMALLER_TE, PRUNED_DIT, FREE_MEMORY),
        dit_note="the int8_convrot DiT is 5.0 GiB against bf16's 9.5, and the "
                 "Qwen3.5-9B encoder is 9.1 GiB at int8_convrot against 18.0 at bf16",
    ),
}


@dataclass(frozen=True, slots=True)
class DriverFootprintEstimate:
    """Pending driver bytes, available budget, and already-encoded reference geometry."""

    weight_bytes: int = 0
    arena_bytes: int = 0
    ref_pixels: int = 0
    ref_blocks: int = 0
    ref_frames: int = 0
    mem_available: int = 0
    reserve: int = 0
    co_resident: bool = False
    # Whole-file placement uses 1.0. A shard build uses one rank's share times its build factor.
    weight_share: float = 1.0
    fsdp_world: int = 0
    notes: Mapping[str, str] = field(default_factory=dict)
    cast_bytes: int = 0
    # What a load places beside the file, as a share of it, where ``arena_bytes`` is charged.
    arena_ratio: float = _STOCK_PLACEMENT_RATIO

    @property
    def projected(self) -> int:
        return self.weight_bytes + self.arena_bytes

    @property
    def usable(self) -> int:
        return max(self.mem_available - self.reserve, 0)

    @property
    def fits(self) -> bool:
        return self.projected <= self.usable

    @property
    def shortfall(self) -> int:
        """Shortfall against the unclamped budget, including the reserve."""
        return max(self.projected + self.reserve - self.mem_available, 0)

    @property
    def dit_ceiling(self) -> int:
        """Largest DiT artifact that would clear this budget, honoring the
        arena multiplier when the arena term is charged and the shard share
        when this host commits only part of the file. A non-positive share
        falls back to the whole-file divisor, which never invents headroom.
        """
        share = self.weight_share if self.weight_share > 0 else 1.0
        head = self.usable
        if self.fsdp_world >= 2:
            # The bounce buffer does not scale with the artifact, so it comes
            # off the budget before the share divides what is left.
            head = max(head - FSDP_BOUNCE_BUFFER_BYTES, 0)
        ratio = self.arena_ratio if self.weight_bytes and self.arena_bytes else 0.0
        return max_fitting_bytes(head, share, ratio)


def _gib(value: float) -> str:
    return f"{value / _GIB:.1f}"


def estimate_driver_footprint(
    *,
    profile: DriverStackProfile,
    mem_available: int,
    weight_bytes: int = 0,
    weights_resident: bool = False,
    co_resident: bool = True,
    slab_weights: bool | str | None = None,
    ref_pixels: int = 0,
    ref_blocks: int = 0,
    ref_frames: int = 0,
    reserve: int = _DEFAULT_RESERVE_BYTES,
    fsdp_world: int = 0,
) -> DriverFootprintEstimate:
    """Return a pure, replayable estimate from caller-supplied evidence.

    ``co_resident`` is a flag, not a rank count. Multiple local ranks can make
    this estimate pass too readily, but cannot create a false refusal.

    ``fsdp_world`` is the world of a shard build this host will run; the caller
    owns the proof that the build is the placement (``nodes/loader_preflight``).
    At world 2 or more the weight term becomes the shard price and the legacy
    arena drops. Anything else keeps the whole-file price: a share applied to
    any other placement would admit a load the box cannot hold.
    """
    notes: dict[str, str] = {}
    charged_weights = 0
    file_bytes = max(weight_bytes, 0)
    sharded = co_resident and not weights_resident and int(fsdp_world) >= 2
    share = fsdp_shard_build_share(fsdp_world) if sharded else 1.0
    if not co_resident:
        notes["weights"] = "the first Worker is on another box, not charged"
    elif weights_resident:
        notes["weights"] = "already loaded, inside this MemAvailable reading"
    elif sharded:
        charged_weights = fsdp_shard_build_bytes(
            file_bytes, fsdp_world)
        held, priced = 1.0 / int(fsdp_world), fsdp_shard_fraction(fsdp_world)
        basis = "that shard" if held == priced else (
            f"a pair's {priced:.2f} of it (no larger world has been measured)")
        notes["weights"] = (
            f"a Worker on this box, FSDP shard build: it holds {held:.2f} of the "
            f"{_gib(file_bytes)} GiB file at world {int(fsdp_world)}, charged "
            f"at {FSDP_SHARD_BUILD_FACTOR:.2f}x {basis} plus a "
            f"{FSDP_BOUNCE_BUFFER_BYTES // 2 ** 20} MiB pinned bounce buffer "
            f"(this price assumes the bounce copy is deployed)")
    else:
        # Charge the file size, an upper bound over the one measured settled
        # cost of 0.87x (docs/VALIDATION.md, H3 capacity): one leg is too few to
        # apply that ratio, and with no catchable OOM the high side is safer.
        charged_weights = file_bytes
        notes["weights"] = "a Worker on this box, not yet loaded"
    arena, arena_ratio = 0, _STOCK_PLACEMENT_RATIO
    if charged_weights and sharded:
        notes["arena"] = residency_mode.arena_omitted_note(
            residency_mode.MODE_FSDP_SHARD)
    elif charged_weights and slab_weights == residency_mode.MODE_FSDP_WRAP:
        arena_ratio = capacity_fit.FSDP_MATERIALIZE_FACTOR - 1.0
        arena = int(file_bytes * capacity_fit.FSDP_MATERIALIZE_FACTOR) - file_bytes
        notes["arena_term"] = "FSDP's full-size blocks"
        notes["arena"] = ("the blocks FSDP moves at full size beside a quantized file, "
                          "the share the Worker's own price adds")
    elif charged_weights and residency_mode.charges_legacy_arena(slab_weights):
        arena = int(_STOCK_PLACEMENT_RATIO * charged_weights)
        notes["arena"] = "stock load host copy while it places the weights, with no slab"
    elif charged_weights:
        notes["arena"] = residency_mode.arena_omitted_note(slab_weights)

    blocks = ref_blocks or (1 if ref_pixels > 0 else 0)
    if blocks:
        # Encoded, never submitted: the node truncates every reference video
        # to the generation frame count, so reporting the submitted count
        # would invite the operator to cut frames and see no change.
        notes["ref"] = (f"{blocks} reference block(s), {ref_frames} encoded "
                        f"frame(s), {ref_pixels} encoded pixels")
    else:
        notes["ref"] = "no reference blocks in this request"

    return DriverFootprintEstimate(
        weight_bytes=charged_weights, arena_bytes=arena,
        ref_pixels=max(ref_pixels, 0), ref_blocks=blocks,
        ref_frames=max(ref_frames, 0), mem_available=max(mem_available, 0),
        reserve=max(reserve, 0), co_resident=bool(co_resident),
        weight_share=share, fsdp_world=int(fsdp_world) if sharded else 0,
        notes=notes, arena_ratio=arena_ratio)


def what_would_fit(estimate: DriverFootprintEstimate,
                   profile: DriverStackProfile) -> str:
    """Describe a reachable artifact or memory adjustment for this budget."""
    if estimate.cast_bytes:
        return f"What would fit here: {shortfall_gib(estimate.shortfall)} GiB more free memory. "
    if estimate.dit_ceiling < _GIB // 10:   # anything that prints as 0.0 GiB
        return (f"What would fit here: no DiT artifact of any size clears a "
                f"{_gib(estimate.usable)} GiB budget, so this load needs "
                f"{shortfall_gib(estimate.shortfall)} GiB more free memory. ")
    dit_note = f" ({profile.dit_note})" if profile.dit_note else ""
    # A ceiling from a shard price holds only for a shard build: staged as a whole-file load,
    # an artifact that size refuses. The text names the charged share (fraction times build
    # factor), not the weights note's shard fraction, so the two numbers never share a name.
    sharded = (f" charged at {estimate.weight_share:.2f} of the file across "
               f"world {estimate.fsdp_world}"
               if estimate.fsdp_world >= 2 else "")
    return (f"What would fit here: a DiT artifact of at most "
            f"{ceiling_gib(estimate.dit_ceiling)} GiB{sharded}{dit_note}, or "
            f"{shortfall_gib(estimate.shortfall)} GiB more free memory. ")


def render_refusal(estimate: DriverFootprintEstimate, unet_name: str,
                   profile: DriverStackProfile) -> str:
    """Build the complete capacity message, with budget first for Gate truncation."""
    n = estimate.notes
    return (
        f"driver-side footprint preflight: {_gib(estimate.projected)} GiB to "
        f"place on the driver host, {_gib(estimate.usable)} GiB usable "
        f"({_gib(estimate.mem_available)} GiB MemAvailable minus a {_gib(estimate.reserve)} GiB reserve, "
        f"{'your uma_reserve_gb' if estimate.reserve > _DEFAULT_RESERVE_BYTES else 'the driver floor'}). "
        f"Refuses {unet_name}. Charged: DiT weights {_gib(estimate.weight_bytes)} GiB "
        f"({n.get('weights', 'not charged')}); {n.get('arena_term', 'stock host copy')} "
        f"{_gib(estimate.arena_bytes)} GiB ({n.get('arena', 'not charged')}). "
        f"Already spent by the driver, and inside that MemAvailable reading: "
        f"its text encoder, its VAEs and this request's reference encodes "
        f"({n.get('ref', '')}). "
        f"{what_would_fit(estimate, profile)}"
        f"Options: {'; '.join(profile.fitting_options)}. "
        f"Set {DRIVER_PREFLIGHT_DISABLE_ENV}=1 to bypass this "
        "preflight (docs/TROUBLESHOOTING.md #52).")


_DISABLE_LOGGED = False


def preflight_disabled() -> bool:
    """Return the escape-hatch state and warn once per driver process."""
    global _DISABLE_LOGGED
    if not mesh_safety.env_enabled(DRIVER_PREFLIGHT_DISABLE_ENV):
        return False
    if not _DISABLE_LOGGED:
        _DISABLE_LOGGED = True
        log.warning(
            "driver footprint preflight DISABLED by %s; driver-side capacity "
            "refusals are off for this driver process",
            DRIVER_PREFLIGHT_DISABLE_ENV)
    return True


def driver_footprint_preflight(estimate: DriverFootprintEstimate, *,
                               unet_name: str,
                               profile: DriverStackProfile) -> None:
    """Raise only on a successfully computed, over-budget estimate. The env
    escape and integrated-device guard are re-checked here so no caller can
    reach the raise around them."""
    if estimate.fits or preflight_disabled() or not mesh_safety.gpu_is_integrated():
        return
    # Class C, non-waivable here: the stack is already allocated, so
    # slab prices the same. The rescue card belongs to the loader site (GUARDS).
    raise DriverFootprintCapacityError(refusal(
        RefusalClass.CAPACITY, render_refusal(estimate, unet_name, profile),
        guard="driver_footprint_preflight", waivable=False))


def dtype_cast_requested(options: Mapping[str, Any] | None) -> bool:
    """Whether a cast makes file size an unsafe refusing estimate."""
    try:
        return weight_dtype_from_options(options) != "default"
    except (TypeError, ValueError):
        return True


def weights_owned_by_activation_preflight(family: str) -> bool:
    """Whether activation_footprint_preflight already charges the weight term:
    a family in both registries is charged once, not twice
    (tests/test_driver_footprint_preflight.py guards the double charge)."""
    return family in mesh_safety.REF_POSE_TOKEN_FAMILIES


def rank0_co_resident(mesh: Any) -> bool:
    """Does rank 0 share the driver host? Resolved from the handle with no
    probing beyond one cached local-address check: a this_host() local mesh
    (owns_hosts False) puts every rank in a child of the driver process, so
    co-residency is certain; a cluster puts rank 0 on config.hosts[0];
    anything unresolvable charges nothing."""
    handle = box_names.pricing_handle(mesh)
    if handle is None:
        return False
    if getattr(handle, "owns_hosts", True) is False:
        return True
    hosts = getattr(getattr(handle, "config", None), "hosts", None) or ()
    if not hosts:
        return False
    return host_is_local(getattr(hosts[0], "name", None))


def reserve_bytes(worker_args: Mapping[str, Any] | None) -> int:
    """Apply the larger of the driver floor and operator ``uma_reserve_gb``."""
    try:  # an unreadable or infinite figure reads as none asked
        return max(_DEFAULT_RESERVE_BYTES, int(float((worker_args or {}).get("uma_reserve_gb") or 0.0) * _GIB))
    except (TypeError, ValueError, AttributeError, OverflowError):
        return _DEFAULT_RESERVE_BYTES


def unpriced(what: str, name: object, exc: Exception) -> None:
    """Say that ``what`` goes on without its memory price: a broken estimate never blocks one."""
    log.warning("%s of %s goes on without a memory price, because the estimate failed (%s: %s)",
                what, name, type(exc).__name__, exc)


def file_size_bytes(path: object) -> int:
    try:
        return os.path.getsize(str(path)) if path else 0
    except OSError:
        return 0


def _entry_geometry(entry: Mapping[str, Any]) -> tuple[int, int, int]:
    """(frames, pixel_height, pixel_width) for one reference or keyframe
    block. Prefers the declared latent_h/latent_w, falls back to the encoded
    latent's trailing dims, and inverts comfy's video_latent_t for the frame
    count: video_latent_t(n) = 2 for n <= 5 else ((n - 5) // 17) * 5 + 2, and
    the node trims every reference video to n % 17 == 5, so it is exact."""
    shape = getattr(entry.get("latent"), "shape", None)
    h, w = entry.get("latent_h"), entry.get("latent_w")
    if not isinstance(h, int) or not isinstance(w, int):
        if shape is None or len(shape) < 2:
            return 0, 0, 0   # an audio-only reference block has no pixels
        h, w = int(shape[-2]), int(shape[-1])
    latent_t = entry.get("latent_t")
    if not isinstance(latent_t, int):
        return 1, int(h) * 16, int(w) * 16   # image and keyframe blocks
    return (5 if latent_t <= 2 else 17 * (latent_t - 2) // 5 + 5,
            int(h) * 16, int(w) * 16)


def ref_pixel_volume_from_latents(
    request: Mapping[str, Any] | None, profile: DriverStackProfile,
) -> tuple[int, int, int]:
    """Return encoded reference pixels, blocks, and frames from a packed request.

    ``pack_conditioning`` preserves shape. These bytes
    are already allocated, so report them without charging them again. Malformed
    extras contribute zero; a guider's entries count (``h3_rows.positive_entries``).
    """
    pixels = blocks = frames = 0
    for cond in positive_entries(request):
        extra = cond[1] if isinstance(cond, (list, tuple)) and len(cond) > 1 else None
        if not isinstance(extra, Mapping):
            continue
        for key in profile.ref_extras_keys:
            for entry in extra.get(key) or ():
                if not isinstance(entry, Mapping):
                    continue
                blocks += 1
                n, height, width = _entry_geometry(entry)
                frames += n
                pixels += n * height * width
    return pixels, blocks, frames
