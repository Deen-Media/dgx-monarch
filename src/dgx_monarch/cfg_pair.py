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
(BF16 and INT8), Krea2 row 15 (BF16), Qwen-Image row 68 (FP8 storage) and Boogu
row 79 (FP8 storage). Each of those families wraps its text as
``CONDRegular``, which concatenates only at equal shape: Chroma's T5 rows
through Flux's ``extra_conds`` (its cfg2 pads the pair to one length and trims
each row back to stock's unpadded call), Krea2's and Qwen-Image's rows through
their own ``extra_conds`` (their cfg2 pads the pair and cuts each entry back by
its stamped count, adapters/cfg_pad_rows.py), and Boogu's Qwen3-VL rows beside
its ``num_tokens`` constant. Different row counts therefore never fold, and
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

# Present on either side, these change what comfy runs or how it groups the
# pair, and no cfg record was measured on such a pair.
_CHANGING_KEYS = ("default", "area", "mask", "gligen", "timestep_start", "timestep_end")
# The same for these, read by value because the key can hold None.
_GROUPING_VALUES = ("hooks", "control")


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
    if any(key in options for key in _CHANGING_KEYS) \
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
