"""LTX dual-stream activation pricing for the loader-site preflight.

LTX runs two token streams at two hidden widths, video at 4096 and audio at
2048, coupled per block by bidirectional cross attention. ``adapters/ltx.py``
shards each stream with its own ``shard_seq`` call, so each axis divides by the
sequence-parallel degree on its own and each pads on its own. Nothing here
packs them onto one row axis the way ``h3_rows`` does.

The charge is the graph's unspent render activations plus the per-rank worker
floor. ``nodes/loader_graph`` folds it into the settled driver-stack window, so
an oversized request is refused at the loader node, before the DiT is placed.
Both preflight kill switches stand this leaf down, and every parse failure
omits the charge rather than raising: uncertain evidence must not invent a
capacity refusal.

Calibration lives in ``ltx25_calibration``. Keep this leaf free of
runtime-heavy dependencies.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from . import driver_footprint, mesh_safety
from .ltx25_calibration import (
    LTX_EVEN_MASK_ROW_BYTES,
    LTX_MASK_FILL_ROW_BYTES,
    LTX_MASK_PAD_ROW_BYTES,
    LTX_MASK_POOL_TENTHS,
    LTX_MASK_ROW_BYTES,
    LTX_RANK_FLOOR_BYTES,
    LTX_REPLICATED_AUDIO_ROW_BYTES,
    LTX_REPLICATED_VIDEO_ROW_BYTES,
    LTX_SHARDED_AUDIO_ROW_BYTES,
    LTX_SHARDED_VIDEO_ROW_BYTES,
    LTX_SHARED_RENDER_BYTES,
)
from .ltx25_cfg_pair import cfg_pairs
from .ltx25_degree import (
    LTX_FAMILY,
    rank_split,
    shares_render,
    sp_degree_for_mesh,  # noqa: F401  (loader_graph pairs it with the charge below)
)
from .ltx25_noise_mask import Mask, guide_reduction, masked_canvases, unplaced_mask_clauses, video_only_checkpoint
from .ltx25_noise_mask import link_target as _link_target

# Latent grid, from comfy's latent_formats.LTXV and EmptyLTXVLatentVideo.
LTX_SPATIAL_DOWNSCALE: Final = 32
LTX_TEMPORAL_DOWNSCALE: Final = 8
# 16000 Hz / 160 mel hop / 4 = 25 audio latents per second, read from the 2.5
# audio VAE's own metadata and comfy/ldm/lightricks/vae/audio_vae.py.
LTX_AUDIO_LATENTS_PER_SECOND: Final = 25

# Matched on class_type. Both nodes carry a literal pixel canvas; every other
# LTX latent node derives its geometry from a link this leaf cannot follow.
LTX_VIDEO_CANVAS_CLASSES: Final[tuple[str, ...]] = (
    "EmptyLTXVLatentVideo", "LTXVImgToVideo")
LTX_AUDIO_CANVAS_CLASSES: Final[tuple[str, ...]] = ("LTXVEmptyLatentAudio",)

# A guide appends rows the canvas node never declared. LTXV Add Guide always
# appends rather than replacing (comfy nodes_lt.py LTXVAddGuide.append_keyframe)
# and encodes the guide at the canvas latent resolution (LTXVAddGuide.encode),
# so a guide costs whole grids of its canvas: 510 rows per latent frame at 960x544, 880 at
# 1280x704, less by the square of the factor for one that an IC-LoRA asks for smaller.
LTX_GUIDE_CLASSES: Final[tuple[str, ...]] = ("LTXVAddGuide",)
# These append frames too, as many as an interval, a list or another latent says. Named, not priced.
LTX_UNPRICED_FRAME_CLASSES: Final[tuple[str, ...]] = (
    "LTXVAddGeneratedKeyframes", "LTXVAddLatentGuide", "LTXVGeneratedKeyframesToGuides")
# Pixel frames a guide's image source declares in a widget, by class. A still
# image is one frame; a clip's length reaches the guide over an image link, and
# nothing in comfy core states it statically except a batch repeat. An
# unreadable source charges the one frame a still costs and the note says so.
LTX_GUIDE_FRAME_WIDGETS: Final[Mapping[str, str]] = {"RepeatImageBatch": "amount"}
# Add Guide chains through its own latent output, so a first-and-last-frame
# graph is two guides deep. The cap bounds the walk on a malformed graph.
LTX_GUIDE_CHAIN_LIMIT: Final = 16

@dataclass(frozen=True, slots=True)
class LTXRows:
    """Rows by stream; unresolved geometry charges nothing.

    ``degree`` divides them, and ``dp`` is how many ranks split the batch first.
    ``masked`` is one clip's video rows where the noise mask gives each its own
    timestep row, else zero, and ``even_mask`` says that the mask holds one value in every
    frame (``ltx25_noise_mask``). ``video_only`` says that the model is LTXV. ``pair`` says
    that ``video`` counts a clip of the prompt and one of the negative (``ltx25_cfg_pair``).
    """

    video: int = 0
    audio: int = 0
    latent_t: int = 0
    frame_rows: int = 0
    guides: int = 0
    guide_video: int = 0
    guide_frames: int = 0
    unattributed_guides: int = 0
    masked: int = 0
    even_mask: bool = False
    video_only: bool = False
    unplaced_masks: int = 0
    pair: bool = False
    unread_cfg: int = 0
    unpriced_frames: int = 0
    resolved: bool = False
    degree: int = 1
    dp: int = 1

    @property
    def total(self) -> int:
        return self.video + self.audio

    def video_per_rank(self, sp_degree: int) -> int:
        """Ceiling rows per rank; a pad row leaves attention but still costs."""
        return -(-self.video // max(int(sp_degree), 1))

    def audio_per_rank(self, sp_degree: int) -> int:
        return -(-self.audio // max(int(sp_degree), 1))

    def stream_summary(self) -> str:
        return f"{self.video} video, {self.audio} audio"


def _dim(value: object) -> int:
    """Return one non-negative integer input, or zero."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _rate(value: object) -> float:
    """Return a positive frame rate, or zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value) if value > 0 else 0.0


def latent_frames(length: int) -> int:
    """Latent frames for a generation frame count (comfy nodes_lt.py:82)."""
    return (max(int(length), 1) - 1) // LTX_TEMPORAL_DOWNSCALE + 1


def video_rows(width: int, height: int, length: int, batch: int = 1) -> int:
    """Video rows: latent frames times the 32-pixel latent grid, times batch.

    The DiT patchifies 1x1 on the LTX latent grid, so a latent cell is a row.
    """
    grid = (_dim(height) // LTX_SPATIAL_DOWNSCALE) * (
        _dim(width) // LTX_SPATIAL_DOWNSCALE)
    return max(int(batch), 1) * latent_frames(length) * grid


def audio_rows(frames: int, frame_rate: object, batch: int = 1) -> int:
    """Audio rows: seconds of clip times 25 latents per second, times batch."""
    rate = _rate(frame_rate)
    if not rate:
        return 0
    return max(int(batch), 1) * round(
        _dim(frames) / rate * LTX_AUDIO_LATENTS_PER_SECOND)


def mask_bytes(rows: LTXRows, sp_degree: int) -> int:
    """Per-rank bytes of the timestep rows a noise mask makes for every video token of the clip.

    Under an even mask they do not change with the degree. Otherwise a clip the degree does
    not divide is padded, and a rank then holds its own rows apart from the whole clip's.
    What torch's pool keeps beside them is counted for LTX 2.3 and 2.5 alone.
    """
    degree = max(int(sp_degree), 1)
    if rows.even_mask:
        held = rows.video * LTX_EVEN_MASK_ROW_BYTES
    elif rows.masked:
        held = rows.video * LTX_MASK_ROW_BYTES
        if degree > 1:
            held += rows.video * LTX_MASK_FILL_ROW_BYTES
        if rows.masked % degree:
            held += rows.video_per_rank(degree) * LTX_MASK_PAD_ROW_BYTES
    else:
        return 0
    return held if rows.video_only else held * LTX_MASK_POOL_TENTHS // 10


def floor_bytes(sp_degree: int) -> int:
    """Per-rank bytes that no row count moves: the worker floor, and what a Worker
    holds beside it where ranks share one render."""
    return LTX_RANK_FLOOR_BYTES + (LTX_SHARED_RENDER_BYTES if shares_render(sp_degree) else 0)


def activation_bytes(rows: LTXRows, sp_degree: int) -> int:
    """Per-rank bytes: both sharded axes, both replicated axes, a noise mask's
    timestep rows, the floor."""
    degree = max(int(sp_degree), 1)
    return (rows.video_per_rank(degree) * LTX_SHARDED_VIDEO_ROW_BYTES
            + rows.audio_per_rank(degree) * LTX_SHARDED_AUDIO_ROW_BYTES
            + rows.video * LTX_REPLICATED_VIDEO_ROW_BYTES
            + rows.audio * LTX_REPLICATED_AUDIO_ROW_BYTES
            + mask_bytes(rows, degree)
            + floor_bytes(sp_degree))


def max_video_rows(budget: int, sp_degree: int, audio: int = 0) -> int:
    """Largest unmasked video-row total that clears ``budget`` at this topology.

    The closed form omits ``ceil(video/N)``; a bounded walk of at most ``N - 1``
    rows corrects the floor-division result.
    """
    degree = max(int(sp_degree), 1)
    left = (int(budget) - floor_bytes(sp_degree)
            - (-(-max(audio, 0) // degree)) * LTX_SHARDED_AUDIO_ROW_BYTES
            - max(audio, 0) * LTX_REPLICATED_AUDIO_ROW_BYTES)
    if left <= 0:
        return 0
    rows = (left * degree
            // (LTX_SHARDED_VIDEO_ROW_BYTES
                + LTX_REPLICATED_VIDEO_ROW_BYTES * degree))
    while rows > 0 and (-(-rows // degree) * LTX_SHARDED_VIDEO_ROW_BYTES
                        + rows * LTX_REPLICATED_VIDEO_ROW_BYTES) > left:
        rows -= 1
    return rows


def _is_class(node: object, classes: tuple[str, ...]) -> bool:
    """Whether the node declares one of ``classes``, inputs or not."""
    return isinstance(node, Mapping) and node.get("class_type") in classes


def _canvas_inputs(node: object, classes: tuple[str, ...]) -> Mapping[str, Any] | None:
    """A node's inputs when its class_type is one of ``classes``."""
    if not _is_class(node, classes):
        return None
    inputs = node.get("inputs") if isinstance(node, Mapping) else None
    return inputs if isinstance(inputs, Mapping) else None


def guide_pixel_frames(prompt: Mapping[str | int, Any], guide: object) -> int:
    """Pixel frames the guide's image source declares, defaulting to one.

    Only a source whose own widget states the count is read. Guessing a longer
    clip would invent a charge, and this leaf refuses a render it over-prices.
    """
    source_id = _link_target(prompt, guide, "image")
    source = prompt.get(source_id) if source_id is not None else None
    if not isinstance(source, Mapping):
        return 1
    widget = LTX_GUIDE_FRAME_WIDGETS.get(str(source.get("class_type")))
    inputs = source.get("inputs")
    if widget is None or not isinstance(inputs, Mapping):
        return 1
    return _dim(inputs.get(widget)) or 1


def guide_canvas_id(
    prompt: Mapping[str | int, Any], guide_id: str | int,
) -> str | int | None:
    """The video canvas a guide attaches to, following its latent chain.

    Add Guide takes the latent it appends to and returns the longer one, so a
    first-and-last-frame graph reaches its canvas through the guide ahead of it.
    """
    return guide_chain(prompt, guide_id)[0]


def guide_chain(
    prompt: Mapping[str | int, Any], guide_id: str | int,
) -> tuple[str | int | None, list[str | int]]:
    """The canvas a guide attaches to, and the guides its latent carries.

    The chain is this guide and every guide ahead of it on the way to the
    canvas: a render that samples this guide's latent carries all of them.
    """
    chain = [guide_id]
    current: object = prompt.get(guide_id)
    for _ in range(LTX_GUIDE_CHAIN_LIMIT):
        next_id = _link_target(prompt, current, "latent")
        if next_id is None or next_id in chain:
            return None, chain
        candidate = prompt.get(next_id)
        if _is_class(candidate, LTX_VIDEO_CANVAS_CLASSES):
            return next_id, chain
        if not _is_class(candidate, LTX_GUIDE_CLASSES):
            return None, chain
        chain.append(next_id)
        current = candidate
    return None, chain


def rows_from_prompt_graph(prompt: Any, sp_degree: int = 1, *,
                           video_only: bool = False) -> LTXRows:
    """Return the costliest declared canvas on each stream, plus its own guides.

    Canvases in one graph are alternative or sequential renders, so peak memory
    is their maximum rather than their sum, exactly as ``h3_rows`` treats an H3
    graph. Guides are charged to the canvas they attach to, the largest chain
    one render carries (``guide_chain``), and the maximum is taken over those
    totals, so a guide never inflates a canvas or a branch it never touches. A sampler that
    runs the prompt and the negative in one call holds its latent twice (``ltx25_cfg_pair``).
    Comfy crops a guide clip to 8n + 1 pixel frames before encoding
    (nodes_lt.py LTXVAddGuide.encode), which is exactly the rounding
    ``latent_frames`` already applies, so the crop moves no rows.

    Six permissive undercounts remain, all deliberate: a clip whose source
    states no length charges one frame; a guide whose canvas is ambiguous
    charges nothing; a noise mask on a latent whose size the graph does not
    state charges nothing; a two-stage graph hides its second canvas behind
    ``LTXVLatentUpsampler``, whose output geometry lives on a link rather than
    in a widget; the frames that ``LTX_UNPRICED_FRAME_CLASSES`` append charge
    nothing; and a sampler charges one clip where the graph does not show that
    it runs the negative beside the prompt, as with a linked CFG, a guider this
    pack does not know or a prompt of more than 1,000 bytes. An undercount
    omits a charge; an invented one would refuse a render that fits.

    A latent noise mask is charged to the canvas whose latent carries it to a
    sampler (``ltx25_noise_mask``); ``video_only`` says the model is LTXV.

    A video canvas whose own geometry cannot be read is not one of those six.
    It leaves nothing to undercount from, so the whole graph reads unresolved
    and the caller charges nothing and says so.
    """
    if not isinstance(prompt, Mapping):
        return LTXRows()
    # Per canvas: batch, one clip's rows, latent frames, rows of one latent frame.
    canvases: dict[str | int, tuple[int, int, int, int]] = {}
    best_audio = 0
    unreadable_canvas = False
    guide_ids: list[str | int] = []
    for node_id, node in prompt.items():
        if _is_class(node, LTX_GUIDE_CLASSES):
            guide_ids.append(node_id)
            continue
        inputs = _canvas_inputs(node, LTX_VIDEO_CANVAS_CLASSES)
        if inputs is not None:
            width = _dim(inputs.get("width"))
            height = _dim(inputs.get("height"))
            length = _dim(inputs.get("length"))
            batch = _dim(inputs.get("batch_size")) or 1
            if width and height and length:
                canvases[node_id] = (
                    batch, video_rows(width, height, length),
                    latent_frames(length),
                    (height // LTX_SPATIAL_DOWNSCALE) * (width // LTX_SPATIAL_DOWNSCALE),
                )
            else:
                # A widget converted to an input is a link, not a dimension. Skipping an
                # unreadable video canvas would omit its guides while an audio canvas
                # still made the graph appear resolved.
                unreadable_canvas = True
            continue
        inputs = _canvas_inputs(node, LTX_AUDIO_CANVAS_CLASSES)
        if inputs is None:
            continue
        rows = audio_rows(_dim(inputs.get("frames_number")),
                          inputs.get("frame_rate"),
                          _dim(inputs.get("batch_size")) or 1)
        best_audio = max(best_audio, rows)

    # A render carries one chain of guides, those on its latent's way to the
    # canvas, so guides that fork from one canvas to two samplers feed two
    # renders: each canvas is charged its largest chain, not every guide.
    # A guide whose chain reaches no canvas is still unambiguous when the graph
    # declares exactly one, because there is nothing else to attach to; it is
    # added whole, since nothing shows it forks. With several canvases,
    # charging a guess would price a canvas it never touched.
    lone_canvas = next(iter(canvases)) if len(canvases) == 1 else None

    def charge(links: Sequence[str | int], canvas: str | int) -> tuple[int, int, int]:
        clips = [(latent_frames(pixels := guide_pixel_frames(prompt, prompt.get(link))),
                  guide_reduction(prompt, prompt.get(link)) if pixels > 1 else 1)  # one frame may stand for a clip
                 for link in links]
        rows = sum(frames * canvases[canvas][3] // smaller ** 2 for frames, smaller in clips)
        return len(links), rows, sum(frames for frames, _smaller in clips)

    none = (0, 0, 0)
    charged: dict[str | int, tuple[int, int, int]] = {}   # per canvas: (guides, rows, latent frames)
    loose: list[str | int] = []                           # guides off any chain, on the lone canvas
    unattributed = 0
    for guide_id in guide_ids:
        canvas_id, chain = guide_chain(prompt, guide_id)
        if canvas_id is None and lone_canvas is not None:
            loose.append(guide_id)
        elif canvas_id is None or canvas_id not in canvases:
            unattributed += 1
        else:
            held = charged.get(canvas_id, none)
            charged[canvas_id] = max(held, charge(chain, canvas_id), key=lambda sums: (sums[1], sums[0]))
    if loose and lone_canvas is not None:
        held, more = charged.get(lone_canvas, none), charge(loose, lone_canvas)
        charged[lone_canvas] = (held[0] + more[0], held[1] + more[1], held[2] + more[2])

    grids = {key: grid for key, (_batch, _clip, _latent_t, grid) in canvases.items()}
    masks, unplaced = masked_canvases(prompt, grids, video_only=video_only)
    pairs, unread_cfg = cfg_pairs(prompt, grids, sp_degree)
    unpriced = sum(_is_class(node, LTX_UNPRICED_FRAME_CLASSES) for node in prompt.values())
    if unreadable_canvas or (not canvases and not best_audio):
        return LTXRows(unplaced_masks=unplaced)
    base = best = LTXRows(audio=best_audio, video_only=video_only, unattributed_guides=unattributed,
                          unplaced_masks=unplaced, unread_cfg=unread_cfg, unpriced_frames=unpriced,
                          resolved=True, degree=sp_degree)
    # Each canvas at one clip, then each sampler that holds two, whose latent has no audio.
    renders = [(key, *charged.get(key, none), masks.get(key, Mask.NONE), best_audio, 1) for key in canvases]
    renders += [(pair.canvas, *charge(pair.guides, pair.canvas), pair.mask, 0, 2) for pair in pairs]
    for canvas_id, count, guide_video, guide_frames, mask, audio, clips in renders:
        batch, clip, latent_t, grid = canvases[canvas_id]
        # Batch stays out of the guide charge: a guide appends a batch-1 latent
        # and comfy's concatenate rejects any wider canvas.
        dp, degree = rank_split(batch, sp_degree, audio)
        canvas = replace(
            base, video=clips * (batch // dp * clip + guide_video), audio=audio,
            latent_t=latent_t, frame_rows=grid, guides=count, guide_video=guide_video, guide_frames=guide_frames,
            masked=clip + guide_video if mask is Mask.UNEVEN else 0, even_mask=mask is Mask.EVEN,
            pair=clips > 1, degree=degree, dp=dp)
        # By price, not by rows: two batches of one graph can split differently.
        if activation_bytes(canvas, degree) > activation_bytes(best, best.degree):
            best = canvas
    return best


_DISABLE_LOGGED = False


def preflight_disabled() -> bool:
    """Return the shared override and log the disabled boundary once."""
    global _DISABLE_LOGGED
    if not mesh_safety.env_enabled(mesh_safety.ACTIVATION_PREFLIGHT_DISABLE_ENV):
        return False
    if not _DISABLE_LOGGED:
        _DISABLE_LOGGED = True
        from .log import get_logger

        get_logger(__name__).warning(
            "ltx activation preflight DISABLED by %s; for this driver process the "
            "loader-site footprint charges no LTX render activations and cannot refuse on them",
            mesh_safety.ACTIVATION_PREFLIGHT_DISABLE_ENV)
    return True


def _extras_clause(rows: LTXRows) -> str:
    """Name the mask and guide charges, and what geometry still escapes this leaf."""
    parts = []
    mask = f"adds {mask_bytes(rows, rows.degree) / 2 ** 30:.1f} GiB"
    if rows.masked:
        parts.append(f"the noise mask {mask}, one timestep row for each video token of the clip on every rank")
    if rows.even_mask:
        parts.append(f"the noise mask, which a start image or a guide also sets, {mask} for timestep rows that "
                     "every rank makes for each video token of the clip before it keeps one a frame")
    parts += unplaced_mask_clauses(rows.unplaced_masks)
    if rows.pair:
        parts.append("the prompt and the negative run in one call, so every rank holds the clip twice")
    if rows.unread_cfg:
        parts.append(f"{rows.unread_cfg} sampler(s) are priced at one clip, but this graph does not "
                     "show whether a rank holds a negative beside the prompt, which takes two")
    if rows.guides:
        parts.append(f"{rows.guides} guide(s) add {rows.guide_video * (2 if rows.pair else 1)} of those "
                     f"video rows over {rows.guide_frames} latent frame(s), counting a "
                     "clip whose source states no length as one frame")
    if rows.unattributed_guides:
        parts.append(f"{rows.unattributed_guides} further guide(s) reach no "
                     "canvas this preflight can identify and are not charged")
    if rows.unpriced_frames:
        parts.append(f"{rows.unpriced_frames} node(s) append keyframes or a guide latent whose frames are not charged")
    parts.append("latent-upsampler geometry is not visible in the graph")
    return "; ".join(parts)


def graph_activation_bytes(prompt: Any, sp_degree: int, *,
                           family: str) -> tuple[int, str]:
    """Return graph-declared bytes for the loader's settled memory window.

    Both guard overrides apply. This helper is total because propagation would
    discard the complete loader-site footprint refusal.
    """
    try:
        if family != LTX_FAMILY:
            return 0, "not a dual-stream LTX family"
        if preflight_disabled():
            return 0, f"{mesh_safety.ACTIVATION_PREFLIGHT_DISABLE_ENV} is set"
        if driver_footprint.preflight_disabled():
            return 0, f"{driver_footprint.DRIVER_PREFLIGHT_DISABLE_ENV} is set"
        degree = int(sp_degree)
        if degree < 1:
            return 0, "no sequence-parallel degree resolved"
        rows = rows_from_prompt_graph(prompt, sp_degree,
                                      video_only=video_only_checkpoint(prompt))
        if not rows.resolved:
            return 0, "; ".join(["no LTX canvas node with readable geometry in this graph",
                                 *unplaced_mask_clauses(rows.unplaced_masks)])
        degree = rows.degree
        share = f" (one of {rows.dp} data-parallel shares of the batch)" if rows.dp > 1 else ""
        more = floor_bytes(degree) - LTX_RANK_FLOOR_BYTES
        shared = f" and {more / 2 ** 30:.1f} GiB that a Worker holds where ranks share one render" if more else ""
        return activation_bytes(rows, degree), (
            f"{rows.video} video and {rows.audio} audio rows{share} over {degree} "
            f"rank(s), {rows.video_per_rank(degree)} video rows/rank; a video "
            f"row costs {LTX_SHARDED_VIDEO_ROW_BYTES // 1024} KiB per rank "
            f"plus {LTX_REPLICATED_VIDEO_ROW_BYTES // 1024} KiB that no "
            f"topology divides, over a "
            f"{LTX_RANK_FLOOR_BYTES / 2 ** 30:.1f} GiB per-rank worker floor{shared}, "
            f"so the shortfall converts straight into rows; {_extras_clause(rows)}")
    except Exception:
        return 0, "row extraction failed; activations not charged"
