"""MAGI-2's forward pass for my rows, in the order of chapter 3 of the specification."""
from __future__ import annotations

import torch

from ... import ops
from ...loop.contract import BankSource, RowWork
from ...maths.contract import Maths
from .choices import FIRST, Choices
from .feed_forward import dense, expert_layer
from .rows import NO_WORD, PICTURE, SOUND, TEXT, ClipRows
from .sheet import AXES, Magi2Sheet
from .sublayers import ATTENTION, FEED_FORWARD, STATE, Pass, attention, needs_source, stream_recipe

# The bands of O19: the constant, and whether the last band reaches one over that constant.
_BANDS = {
    f"{base} {reach}": (float(base), reach == "to the end")
    for base in (10000, 1000, 256, 100, 1000000) for reach in ("by count", "to the end")
}
_TOP_FACTOR = 112.0  # its base 2 logarithm is the 6.807 of S-ROPE-2


def forward(
    sheet: Magi2Sheet,
    weights: BankSource,
    maths: Maths,
    work: RowWork,
    rows: ClipRows,
    features: torch.Tensor,
    text: torch.Tensor,
    times: torch.Tensor,
    choices: Choices = FIRST,
) -> torch.Tensor:
    """Return the velocity of my rows, [my rows, widest channel count], in FP32.

    ``rows``, ``features`` (the channels of picture and sound rows) and
    ``times`` are my share. ``text`` holds all text features, [text rows,
    channels]; ``rows.words`` names the one of each row. Text and reference
    rows have no output and give 0, as do channels that a kind does not have.
    ``maths`` is made for this clip and this share.
    """
    here = Pass(sheet, choices, weights, work, maths, rows.classes, turning_angles(sheet, rows.places, choices))
    walk = maths.walk(stream_recipe(sheet, choices), first_state(sheet, weights, rows, features, text, times, choices),
                      rows.classes, needs_source(choices))
    answer: torch.Tensor | None = None
    for layer in range(sheet.layers):
        work.next_layer()
        wanted = here.wanted(layer, ATTENTION)
        row = walk.start(wanted) if answer is None else walk.cross(answer, wanted)
        row = walk.cross(attention(here, layer, row), here.wanted(layer, FEED_FORWARD))
        answer = (dense if sheet.is_dense(layer) else expert_layer)(here, layer, row)
    if answer is None:
        raise ValueError("a network needs at least one layer")
    found = velocity(sheet, weights, rows, walk.finish(answer), choices)
    work.need_finite(f"layer {sheet.layers - 1} or in the output heads", found)
    return found


def first_state(
    sheet: Magi2Sheet,
    weights: BankSource,
    rows: ClipRows,
    features: torch.Tensor,
    text: torch.Tensor,
    times: torch.Tensor,
    choices: Choices,
) -> torch.Tensor:
    """Project each row with the matrix of its kind and write its time over the first channels, S-IN-1 and S-TIME-3."""
    if text.dim() != 2 or text.shape[1] != sheet.text_channels:
        raise ValueError(f"text features {tuple(text.shape)} do not have {sheet.text_channels} channels")
    picture, sound, words = (
        ops.affine(weights[f"pre_adapter.{kind}_embedder.weight"], weights[f"pre_adapter.{kind}_embedder.bias"])
        for kind in ("video", "audio", "text"))
    table = torch.cat([text.float(), text.new_zeros((1, sheet.text_channels)).float()])  # the last row is NO_WORD's
    state = ops.in_blocks_by_class(
        (
            lambda block, _: picture(block[:, : sheet.picture_channels]),
            lambda block, _: sound(block[:, : sheet.sound_channels]),
            lambda _, index: words(table[index]),
        ),
        rows.kinds, features, torch.where(rows.words == NO_WORD, len(text), rows.words))
    state[:, : sheet.time_channels] = ops.waves(
        times, sheet.time_channels // 2, choices.time_scale, choices.time_base,
        choices.time_first == "sine", choices.time_spread == "alternating")
    return state.to(STATE)


def turning_angles(sheet: Magi2Sheet, places: torch.Tensor, choices: Choices) -> torch.Tensor:
    """Return the angle of every turned channel pair, [rows, pairs], S-ROPE-1 to S-ROPE-4."""
    order = choices.axis_order.split()
    bands = frequencies(choices.frequencies, sheet.turned_pairs // len(order))
    angles = ops.band_angles(places[:, [AXES.index(axis) for axis in order]], [bands] * len(order))
    return -angles if choices.turn == "backward" else angles


def frequencies(form: str, count: int) -> list[float]:
    """Return the factor of each band of one axis, S-ROPE-2."""
    last = max(count - 1, 1)
    if form == "scaled up to 112":
        return [torch.pi * _TOP_FACTOR ** (band / last) for band in range(count)]
    if form == "scaled octaves":
        return [torch.pi * 2.0**band for band in range(count)]
    base, to_the_end = _BANDS[form]
    return [base ** (-band / (last if to_the_end else count)) for band in range(count)]


def velocity(
    sheet: Magi2Sheet, weights: BankSource, rows: ClipRows, state: torch.Tensor, choices: Choices
) -> torch.Tensor:
    """Normalize the whole state of each generated row and apply its output head, S-OUT-1 to S-OUT-3."""
    widest = max(sheet.picture_channels, sheet.sound_channels)
    eps = choices.norm_small if choices.output_norm == "present" else None
    heads = state.new_zeros((3, widest, sheet.state_width), dtype=torch.float32)
    for kind, name in ((PICTURE, "video"), (SOUND, "audio")):
        matrix = weights[f"post_adapter.final_linear_{name}.weight"]
        heads[kind, : len(matrix)] = matrix
    found = ops.rms_linear_by_class(state, heads, rows.heads, None, eps)
    found[rows.heads == TEXT] = 0.0  # whatever their state holds, these rows say nothing
    return -found if choices.velocity == "clean minus noise" else found
