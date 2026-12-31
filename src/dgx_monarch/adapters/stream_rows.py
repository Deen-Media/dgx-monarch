"""The rows each family's sharded forward splits, counted on the driver.

Auto at four Sparks reads these (nodes/auto_streams.py, topology_fold.py) and
takes pure Ulysses, not ring, for a render it can count. Where the
sequence-parallel degree does not divide a stream's rows, the forward pads it,
ring or hybrid attention refuses the pad rows, and pure Ulysses leaves them out
exactly. OmniGen2's forward refuses instead (``undivided_rows``), so auto
takes cfg2 where ring2 would refuse (topology_table row 81), and any other layout
is refused before the first step (nodes/h3_ring_pad.py). One reader per family, from what the sampler tagged for one
call (nodes/called_rows.py: the text rows of one conditioning entry and the
shapes of its extras) and the grid the sampler runs (``shape``, after stock's
empty-latent fix), with comfy's detected ``unet_config`` for the patch sizes a
file may set. Each reader mirrors the family's sharded forward in this package
and the stock code that builds its input, and returns every stream that
forward shards, or None for anything it does not model: an extra it does not
know (it may add rows), a text row count it cannot read, a grid of another
rank. None never moves a render; tests/test_stream_rows.py holds each reader
against the lengths the real forward hands ``shard_seq`` on real ComfyUI.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from . import cfg_list_plan

Shapes = tuple[tuple[int, ...], ...] | None
Reader = Callable[[Mapping[str, Any], tuple[int, ...], int | None, dict[str, Shapes]],
                  tuple[int, ...] | None]

# Extras that never add rows to a stream: Flux's pooled CLIP vector and its
# distilled guidance scale ride beside the text, not in it.
ROW_NEUTRAL = frozenset({"pooled_output", "guidance"})
REFERENCES = "reference_latents"


def _up(size: int, patch: int) -> int:
    return -(-int(size) // int(patch))


def _grid2d(shape: tuple[int, ...], patch: int) -> int | None:
    """Patched tokens of a [B, C, H, W] grid, padded to the patch as stock pads it."""
    if len(shape) != 4:
        return None
    return _up(shape[-2], patch) * _up(shape[-1], patch)


def _grid3d(shape: tuple[int, ...], patch: tuple[int, int, int]) -> int | None:
    """Patched tokens of a [B, C, T, H, W] grid, padded to the patch."""
    if len(shape) != 5:
        return None
    return _up(shape[2], patch[0]) * _up(shape[3], patch[1]) * _up(shape[4], patch[2])


def _only(extras: dict[str, Shapes], allowed: frozenset[str]) -> bool:
    return set(extras) <= ROW_NEUTRAL | allowed


MASK = "attention_mask"
MASK_ALL_ONES = "attention_mask.all_ones"  # nodes/called_rows.py adds it beside a mask of ones
SIDES_ALIKE = "sides_alike"  # and this to a pair's first entry: a note on the pair, not an input
# Families whose model base never reads the conditioning's text keep-mask
# (comfy/model_base.py: their extra_conds, BaseModel's included, never name it),
# so the mask most text encoders ship adds no row and reaches no forward.
MASK_NEVER_READ = frozenset({"ernie", "flux3", "moss_image", "minimax_h3_image", "krea2",
                             "cogvideo", "wan", "anima"})
# Kandinsky 5's base hands the mask on, and its forward never reads it.
MASK_UNREAD_BY_FORWARD = frozenset({"kandinsky5"})
# Families whose model base drops a mask that keeps every row (Flux's
# extra_conds), or whose forward trims nothing for it (Lens), or whose encoder
# pops it (Qwen-Image, Mage Flow): a mask of ones adds no row; any other may.
MASK_OF_ONES_ONLY = frozenset({"flux", "flux2", "longcat", "chroma", "lens", "qwen_image",
                               "mage_flow"})
# Per family, the encoder's other row-free extras: Lens's layer count, and the
# T5 ids Anima's model base turns into its cross-attention context.
FAMILY_NEUTRAL = {"lens": frozenset({"num_layers_stacked"}),
                  "anima": frozenset({"t5xxl_ids", "t5xxl_weights"})}


def normalized_extras(family: str, extras: dict[str, Shapes]) -> dict[str, Shapes]:
    """``extras`` less what adds no row for this family; anything left is the reader's."""
    drop = {SIDES_ALIKE, cfg_list_plan.TAG, *FAMILY_NEUTRAL.get(family, ())}
    if (family in MASK_NEVER_READ | MASK_UNREAD_BY_FORWARD
            or (family in MASK_OF_ONES_ONLY and MASK_ALL_ONES in extras)):
        drop |= {MASK, MASK_ALL_ONES}
    return {key: value for key, value in extras.items() if key not in drop}


def _reference_rows(extras: dict[str, Shapes], count: Callable[[tuple[int, ...]], int | None]
                    ) -> int | None:
    """The tokens every reference latent adds to the image stream, or None if unread."""
    if REFERENCES not in extras:
        return 0
    shapes = extras[REFERENCES]
    if shapes is None:
        return None
    total = 0
    for ref in shapes:
        rows = count(ref)
        if rows is None:
            return None
        total += rows
    return total


def _flux(config, shape, text, extras, *, references: bool = True):
    """Flux, Flux 2, LongCat, Chroma and Chroma Radiance (adapters/flux_family.py).

    The double blocks shard the image tokens (references appended, as stock's
    ``_forward`` appends them) and the text separately; the single blocks
    shard the joint [text, image] stream.
    """
    allowed = frozenset({REFERENCES}) if references else frozenset()
    if text is None or not _only(extras, allowed):
        return None
    patch = int(config.get("patch_size", 2))
    image = _grid2d(shape, patch)
    refs = _reference_rows(extras, lambda ref: _grid2d(ref, patch))
    if image is None or refs is None:
        return None
    image += refs
    return image, text, image + text


def _chroma(config, shape, text, extras):
    # Chroma Radiance (patch 16 on pixels) shards through its own NeRF head, which
    # no case here runs, so it is not counted.
    if int(config.get("patch_size", 2)) != 2:
        return None
    return _flux(config, shape, text, extras, references=False)


# Flux 2's model base pads a shorter text on the left to this many rows in
# extra_conds (comfy/model_base.py ``Flux2.extra_conds``); a longer one stays.
FLUX2_TEXT_ROWS = 512


def _flux2(config, shape, text, extras):
    return _flux(config, shape, None if text is None else max(text, FLUX2_TEXT_ROWS), extras)


def _qwen_image(config, shape, text, extras):
    """Qwen-Image (adapters/qwen_image.py): image plus references, and the text, apart."""
    if text is None or not _only(extras, frozenset({REFERENCES})):
        return None
    if len(shape) == 4:  # its latent format is 3D; stock lifts a 4D grid to one frame
        shape = (shape[0], shape[1], 1, shape[2], shape[3])
    image = _grid3d(shape, (1, 2, 2))
    refs = _reference_rows(extras, lambda ref: _grid3d(ref if len(ref) == 5 else
                                                       (ref[0], ref[1], 1, *ref[2:]), (1, 2, 2)))
    if image is None or refs is None:
        return None
    return image + refs, text


def _image_text(patched: Callable[[tuple[int, ...]], int | None], references: bool = False):
    """A family that shards its image tokens and its text apart (no joint stream)."""
    def read(config, shape, text, extras):
        if text is None or not _only(extras, frozenset({REFERENCES}) if references else frozenset()):
            return None
        image = patched(shape)
        refs = _reference_rows(extras, patched) if references else 0
        if image is None or refs is None:
            return None
        return image + refs, text
    return read


def _wan(config, shape, text, extras):
    """Wan 2.1 and 2.2 text and image to video (adapters/wan_family.py): the video tokens.

    The text is cross-attention context every rank holds whole, so only the
    patched video shards. Image to video concatenates its start image on the
    channel axis, which adds no row.
    """
    if not _only(extras, frozenset({"concat_latent_image", "concat_mask"})):
        return None
    patch = tuple(int(p) for p in config.get("patch_size", (1, 2, 2)))
    rows = _grid3d(shape, patch)  # type: ignore[arg-type]
    return None if rows is None else (rows,)


def _kandinsky5(config, shape, text, extras):
    """Kandinsky 5 (adapters/kandinsky5.py): the visual tokens; its text blocks run whole."""
    if not _only(extras, frozenset()):
        return None
    if len(shape) == 4:
        shape = (shape[0], shape[1], 1, shape[2], shape[3])
    if len(shape) != 5 or shape[3] % 2 or shape[4] % 2:
        return None  # stock's view needs whole patches
    return (shape[2] * (shape[3] // 2) * (shape[4] // 2),)


def _anima(config, shape, text, extras):
    """Anima (adapters/anima.py): the patched height, the one axis it shards."""
    if not _only(extras, frozenset()):
        return None
    patch = int(config.get("patch_spatial", 2))
    if len(shape) not in (4, 5):
        return None
    return (_up(shape[-2], patch),)


def _cogvideo(config, shape, text, extras):
    """CogVideoX (adapters/cogvideo.py): the text and the patched video, apart."""
    if text is None or not _only(extras, frozenset()) or len(shape) != 5:
        return None
    patch = int(config.get("patch_size", 2))
    frames = int(config.get("patch_size_t") or 1)
    return _grid3d(shape, (frames, patch, patch)), text


def _ernie(config, shape, text, extras):
    """Ernie-Image (adapters/ernie.py): one joint [image, text] stream."""
    if text is None or not _only(extras, frozenset()) or len(shape) != 4:
        return None
    patch = int(config.get("patch_size", 1))  # its convolution's stride
    return ((shape[-2] // patch) * (shape[-1] // patch) + text,)


def _flux3(config, shape, text, extras):
    """FLUX.3 (adapters/flux3.py): the image alone in its double blocks, then
    [image, references, text] in its single blocks. Its latent packs the patch."""
    if text is None or not _only(extras, frozenset({REFERENCES})) or len(shape) != 4:
        return None
    image = shape[-2] * shape[-1]
    refs = _reference_rows(extras, lambda ref: ref[-2] * ref[-1] if len(ref) == 4 else None)
    if refs is None:
        return None
    return image, image + refs + text


def _omnigen2(config, shape, text, extras):
    """OmniGen2 (adapters/omnigen2.py): one joint [text, references, image] stream. The
    text keep-mask reaches the text refiner alone, so it hides no row of the stream."""
    if text is None or not _only(extras, frozenset({REFERENCES, MASK, MASK_ALL_ONES})):
        return None
    patch = int(config.get("patch_size", 2))
    image = _grid2d(shape, patch)
    refs = _reference_rows(extras, lambda ref: _grid2d(ref, patch))
    if image is None or refs is None:
        return None
    return (text + refs + image,)


def _moss_image(config, shape, text, extras):
    """MOSS-Image (adapters/moss_image.py): one joint [image, text] stream."""
    if text is None or not _only(extras, frozenset()) or len(shape) != 4:
        return None
    return (shape[-2] * shape[-1] + text,)


def _minimax_h3_image(config, shape, text, extras):
    """MiniMax-H3-Image (adapters/minimax_h3_image.py): one packed [text, frame] stream.

    Stock's ``PackedLayout`` (h3_rows.exact_call_total): the text rows, then
    the frame's rows. Its token tags mark text rows and add none; its
    reference blocks are not modelled here.
    """
    from ..h3_rows import frame_rows

    if text is None or not _only(extras, frozenset({"minimax_token_tags"})):
        return None
    if len(shape) == 4:
        shape = (shape[0], shape[1], 1, shape[2], shape[3])
    if len(shape) != 5:
        return None
    return (text + shape[2] * frame_rows(shape[3], shape[4]),)


READERS: dict[str, Reader] = {
    "ernie": _ernie,
    "flux3": _flux3,
    "moss_image": _moss_image,
    "minimax_h3_image": _minimax_h3_image,
    "flux": _flux,
    "flux2": _flux2,
    "longcat": _flux,
    "chroma": _chroma,
    "qwen_image": _qwen_image,
    "lens": _image_text(lambda shape: (shape[-2] * shape[-1]) if len(shape) == 4 else None),
    "mage_flow": _image_text(lambda shape: (shape[-2] * shape[-1]) if len(shape) == 4 else None,
                             references=True),
    # Krea2's single-stream blocks attend [text, image] per rank, each stream sharded apart.
    # Its latent format is 3D, so the driver hands it [B, C, 1, H, W]; its forward folds
    # the frames into the batch, and each frame is one image stream.
    "krea2": _image_text(lambda shape: _grid2d(
        shape if len(shape) == 4 else (shape[0] * shape[2], *shape[1:2], *shape[3:]), 2)),
    "wan": _wan,
    "kandinsky5": _kandinsky5,
    "anima": _anima,
    "cogvideo": _cogvideo,
}

# Families whose sharded forward takes no pad row on any layout, so a stream that the
# degree does not divide is refused there. The fold never reads these.
UNPADDED_READERS: dict[str, Reader] = {"omnigen2": _omnigen2}


# Families whose sharded text keeps BaseModel's CONDCrossAttn: when ComfyUI batches
# a pair of different rows into one call it repeats each to their least common
# multiple (comfy/conds.py), and whether it batches depends on free memory, so a
# render whose calls' rows differ is not counted.
CROSS_ATTENTION_TEXT = frozenset({"cogvideo"})


def unet_config(path: str) -> dict[str, Any]:
    """The unet_config of the class comfy's loader builds for this header, its metadata
    included (render_memory_price.loader_config), or {} where comfy names none."""
    try:
        from ..render_memory_price import loader_config

        config = loader_config(path)[0]
    except Exception:
        return {}
    return dict(getattr(config, "unet_config", None) or {})


def sharded_stream_rows(family: str, path: str, shape: tuple[int, ...],
                        entries: list[Any]) -> tuple[int, ...]:
    """Every stream row count the family's forward shards on these calls, or ().

    ``entries`` are the tagged calls ComfyUI makes whole (called_rows.runs_whole).
    A call the reader cannot model adds nothing: the fold moves a render only
    on a stream it counted.
    """
    reader = READERS.get(family)
    if reader is None or not entries:
        return ()
    if family in CROSS_ATTENTION_TEXT and len({entry[1] for entry in entries}) > 1:
        return ()
    return _count(reader, family, path, shape, entries)


def undivided_rows(family: str, path: str, shape: tuple[int, ...],
                   entries: list[Any], degree: int) -> int | None:
    """The rows of the first stream that ``degree`` does not divide, in a family that
    takes no pad rows; None where every counted stream divides, and for any other family."""
    reader = UNPADDED_READERS.get(family)
    if reader is None or degree < 2:
        return None
    return next((rows for rows in _count(reader, family, path, shape, entries) if rows % degree), None)


def _count(reader: Reader, family: str, path: str, shape: tuple[int, ...],
           entries: list[Any]) -> tuple[int, ...]:
    config = unet_config(path) if entries else {}
    rows: list[int] = []
    for _side, text, extras, _runs in entries:
        read = reader(config, tuple(int(size) for size in shape), text,
                      normalized_extras(family, dict(extras)))
        if read:
            rows.extend(int(count) for count in read)
    return tuple(rows)
