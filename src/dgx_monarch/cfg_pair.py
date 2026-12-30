"""Whether a render's prompt pair runs as two calls on one GPU, read on the driver.

A cfg record measured only on prompt pairs of different text rows
(topology_cfg_evidence, ``pairs="unequal"``) grants its row only when this
answer is true. ComfyUI batches cond and uncond into one call when its concat
rule allows (comfy/samplers.py ``can_concat_cond``). cfg2 runs that pair as two
batch-1 calls, which one GPU does not, and on the families measured the two
did not match (docs/VALIDATION.md, Campaign K). A pair that cannot fold runs as
two batch-1 calls on one GPU too, and cfg2's per-cond dispatch
(adapters/cfg_dispatch.py) reproduces them.

The records that carry the scope, as the table stands, each for the kinds in
its ``pair_quants``: Chroma row 20 (BF16, FP8 storage and INT8), Chroma row 19
(BF16 and INT8), Krea2 row 15 (BF16), Qwen-Image row 68 (FP8 storage), OmniGen2
row 81 (FP16, the one kind it grants) and Boogu row 79 (FP8 storage). Each of
those families wraps its text as
``CONDRegular``, which concatenates only at equal shape: Chroma's T5 rows
through Flux's ``extra_conds`` (its cfg2 pads the pair to one length and trims
each row back to stock's unpadded call), Krea2's and Qwen-Image's rows through
their own ``extra_conds`` (their cfg2 pads the pair and cuts each entry back by
its stamped count, adapters/cfg_pad_rows.py), and OmniGen2's rows beside its
``num_tokens`` constant (its cfg2 pads nothing), which Boogu's Qwen3-VL rows share
with its ``extra_conds``. Different row counts therefore never fold, and
that is the one fact read here. Anima is not one of them: stock pads its text to 512
rows in ``extra_conds``, which every Worker runs as stock does since
2026-11-10, so its Qwen3 rows decide nothing about the fold, and its cfg2 row
was withdrawn. Equal rows may fold or may not, and anything this cannot read
answers false too: that costs speed, never fidelity. A family whose text is a
``CONDCrossAttn`` folds some unequal lengths as well
(``cfg_dispatch.cross_attn_pair_folds``), so its record needs that rule before
it can take the scope.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

# Present on either side, these change what comfy runs or how it groups the
# pair, and no cfg record was measured on such a pair. Nor was one on a pair with
# a step window (``runs_at_every_step``).
_CHANGING_KEYS = ("default", "area", "mask", "gligen")
# The same for these, read by value because the key can hold None.
_GROUPING_VALUES = ("hooks", "control")
# Values every entry has a model input for, given or not, or that no model input is made of.
NEVER_JOINED_BY = frozenset({"pooled_output", "guidance", "strength", "mask", "mask_strength",
                              "set_area_to_bounds", "control_apply_to_uncond"})

# A step window on an entry, as ComfyUI keys it: Conditioning Set Timestep
# Range sets ``start_percent`` and ``end_percent``, a CLIP hook schedule the
# ``clip_`` pair (comfy/sd.py). Only a start at or under 0 and an end at or
# over 1 mean the whole schedule (``percent_to_sigma`` reads them as its ends).
_WINDOW_STARTS = ("start_percent", "clip_start_percent")
_WINDOW_ENDS = ("end_percent", "clip_end_percent")
# The sigmas ComfyUI converts a window into at sampling, on a copy; present on
# an entry a node reads only if something else set them, and no value is read as whole.
_WINDOW_SIGMAS = ("timestep_start", "timestep_end")


def runs_at_every_step(extras: Mapping) -> bool:
    """Whether a conditioning's step window, if it has one, is the whole schedule.

    A window that cannot be read, or whose bound is no number, is not."""
    if any(key in extras for key in _WINDOW_SIGMAS):
        return False
    try:
        return (all(float(extras[key]) <= 0.0 for key in _WINDOW_STARTS if key in extras)
                and all(float(extras[key]) >= 1.0 for key in _WINDOW_ENDS if key in extras))
    except (TypeError, ValueError, OverflowError):  # an int too large for a float too
        return False


def compared(value: object) -> str:
    """What ComfyUI compares of an input: a plain value itself, the shape of a tensor, or
    each item of a list; empty for anything else."""
    if isinstance(value, str | int | float):
        return repr(value)
    if isinstance(value, list | tuple):
        return f"[{', '.join(map(compared, value))}]"
    shape = getattr(value, "shape", None)
    return "" if shape is None else str(tuple(shape))


def _joined_by(extras: object) -> tuple:
    """What ComfyUI joins and schedules a conditioning by, beside its text: entries
    with one answer run at the same steps and may share a call. Objects count by
    identity, as ComfyUI compares them, and anything else by its name and its shape or
    plain value: where and at which steps the entry runs (samplers.py
    ``get_area_and_mult``, ``calculate_start_end_timesteps``; a CLIP hook schedule sets
    ``clip_start_percent`` and ``clip_end_percent``; a window over the whole schedule is
    none, ``runs_at_every_step``), and inputs such as reference latents and their method. An entry with gligen boxes has no equal: ComfyUI makes a patch of
    its own of them."""
    extras = extras if isinstance(extras, Mapping) else {}
    objects = [*_GROUPING_VALUES]
    if extras.get("set_area_to_bounds"):  # ComfyUI makes an area of this mask
        objects.append("mask")
    apart = {*NEVER_JOINED_BY, *_GROUPING_VALUES, "gligen"}
    if runs_at_every_step(extras):
        apart.update(_WINDOW_STARTS, _WINDOW_ENDS)
    return (*((key, id(extras[key])) for key in objects if extras.get(key) is not None),
            *sorted((str(key), compared(value)) for key, value in extras.items()
                    if value is not None and key not in apart),
            *((object(),) if extras.get("gligen") is not None else ()))


def sides_alike(positive: object, negative: object) -> bool:
    """Whether the two sides hold the same text lengths, each as often, on entries that
    ComfyUI runs at the same steps and may join.

    It then joins each length's entries in calls that the cfg ranks split evenly, so the
    Worker leaves the pair unpadded (actor/sampling.equalize_cond_lengths). The driver asks
    here too, for auto (nodes/called_rows.py)."""
    def facts(entry: object) -> tuple:
        if not isinstance(entry, list | tuple) or not entry:
            return (None, ())
        shape = getattr(entry[0], "shape", None)
        rows = int(shape[1]) if shape is not None and len(shape) == 3 else None
        return rows, _joined_by(entry[1] if len(entry) > 1 else None)

    return (isinstance(positive, list | tuple) and isinstance(negative, list | tuple)
            and Counter(map(facts, positive)) == Counter(map(facts, negative)))


def unpadded_because(rule: str, positive: list, negative: list) -> str | None:
    """Why the Worker's pad for cfg2 leaves two sides as they came, or None where it pads.

    ``rule`` is the family's ``cfg_cond_padding``: "none" pads nothing, "equal" says that
    the lengths are alike already, on every entry or on both sides (``sides_alike``), "mask"
    that an entry ships a keep-mask where the pad would set its own, and "control" that a
    ControlNet reads the text as ComfyUI sends it. The Worker pads by this answer
    (actor/sampling.equalize_cond_lengths) and the driver reads a list by it
    (adapters/cfg_list_plan.py)."""
    shapes = [tuple(getattr(entry[0], "shape", ())) for entry in (*positive, *negative)]
    extras = [entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {} for entry in (*positive, *negative)]
    lengths = {int(shape[1]) for shape in shapes if len(shape) == 3}
    if rule == "none":
        return "none"
    if len(lengths) < 2 or sides_alike(positive, negative):
        return "equal"
    if rule == "pad+mask" and any(extra.get("attention_mask") is not None for extra in extras):
        return "mask"
    return "control" if any(extra.get("control") is not None for extra in extras) else None


def _text_rows(conditioning: object) -> int | None:
    """The text rows of a one-entry conditioning list, or None when unread."""
    if not isinstance(conditioning, list | tuple) or len(conditioning) != 1:
        return None
    entry = conditioning[0]
    if not isinstance(entry, list | tuple) or len(entry) != 2:
        return None
    tensor, options = entry
    if not isinstance(options, dict):
        return None
    if any(key in options for key in _CHANGING_KEYS) or not runs_at_every_step(options) \
            or any(options.get(key) is not None for key in _GROUPING_VALUES):
        return None
    shape = getattr(tensor, "shape", None)
    if shape is None or len(shape) != 3:  # [batch, rows, width]
        return None
    return int(shape[1])


def text_rows_differ(positive: object, negative: object) -> bool:
    """True only when each side is one plain entry and their text rows differ."""
    pos, neg = _text_rows(positive), _text_rows(negative)
    return pos is not None and neg is not None and pos != neg


def text_rows_equal(positive: object, negative: object) -> bool:
    """True only when each side is one plain entry and their text rows are equal.

    Such a pair can fold into one call on one GPU, where cfg2 makes two
    (nodes/cfg_pair_notice.py tells the user). Unread is neither equal nor
    different.
    """
    pos, neg = _text_rows(positive), _text_rows(negative)
    return pos is not None and pos == neg
