"""MAGI-2's rounding points and its odd clip shapes, sublayer by sublayer, against the second version in FP64.

A missing or an extra rounding changes a clip so little that no picture shows
it, and no comparison of whole clips can find it behind the changed expert
choices. So every sublayer here starts from the engine's own state.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

import pytest

from dgx_monarch.engine.models.magi2 import feed_forward, network, sublayers
from dgx_monarch.engine.models.magi2.choices import FIRST, Choices
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
from engine_magi2_helpers import REFERENCES, RICH, gap, here_for, make_clip, round_nothing, run_fine, states_of
from engine_magi2_reference import exact, next_state, to_bf16, velocity
from engine_rank_helpers import seeded

# A value may lie right between two BF16 numbers. FP32 and FP64 part there, and so do two kinds of processor. One turned
# digit before an expert layer changes a whole row, which is 0.009 of the numbers here, and one in a key reaches all rows.
# The right version keeps 0.993 or more on ARM and on x86. One rounding too few or too many leaves at most 0.94 in every
# sublayer that it touches.
LEAST_EQUAL = 0.97


@pytest.mark.parametrize(("choices", "coefficient"), [(FIRST, exact), (Choices(coefficient_type="BF16"), to_bf16)])
def test_every_rounding_point_is_where_the_table_says(choices: Choices, coefficient) -> None:
    """S-TYPE-1, S-ATT-4, S-ATT-10, S-EXP-4 and S-HC-6: with the same input, nearly every BF16 number is the same one."""
    clip, weights = make_clip(RICH, REFERENCES), RandomWeights(SMALL, 1)
    states = states_of(clip, choices)
    assert len(states) == 1 + 2 * 4
    for at, (before, after) in enumerate(pairwise(states)):
        layer, part = at // 2, ("mhc_attn", "mhc_mlp")[at % 2]
        wanted = next_state(weights, clip.rows, layer, part, before.double(), to_bf16, coefficient)
        equal = float((after.double() == wanted).double().mean())
        assert equal > LEAST_EQUAL, (layer, part, equal)


@pytest.mark.parametrize("change", [
    {"text": 1}, {"text": 0}, {"sound": 0}, {"slices": 1, "written_frames": 2, "seconds": 0.08}, {"height": 1, "width": 1},
    {"frames_per_second": 12.5, "written_frames": 9, "seconds": 0.72, "locked_first": False},
], ids=["one text row", "no text", "no sound", "one slice", "one cell", "12.5 frames per second"])
def test_odd_clips_match_the_second_version_too(change: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    for references in (REFERENCES, ()):
        clip = make_clip(replace(RICH, **change), references)
        assert gap(run_fine(monkeypatch, clip), velocity(RandomWeights(SMALL, 1), *clip)) < 1e-4


def test_the_small_number_stands_in_every_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    """S-NORM-1, S-HC-1 and S-OUT-1. Only a row whose mean square is itself near 1e-6 can show it."""
    round_nothing(monkeypatch)
    clip, weights = make_clip(RICH, REFERENCES), RandomWeights(SMALL, 1)
    faint = 1e-3 * seeded(9, len(clip.features), SMALL.state_width)
    here, recipe = here_for(clip), sublayers.stream_recipe(SMALL, FIRST)
    for layer, feed in ((0, feed_forward.dense), (1, feed_forward.expert_layer)):
        for names, sublayer in ((sublayers.ATTENTION, sublayers.attention), (sublayers.FEED_FORWARD, feed)):
            walk = here.maths.walk(recipe, faint, clip.rows.classes, False)
            got = walk.finish(sublayer(here, layer, walk.start(here.wanted(layer, names))))
            assert gap(got, next_state(weights, clip.rows, layer, names[0], faint.double(), exact, exact)) < 1e-4
    got = network.velocity(SMALL, weights, clip.rows, faint, FIRST)[0, : SMALL.picture_channels]
    wide = faint[0].double()
    head = weights["post_adapter.final_linear_video.weight"].double()
    assert gap(got, head @ wide / (wide.square().mean() + 1e-6).sqrt()) < 1e-4
