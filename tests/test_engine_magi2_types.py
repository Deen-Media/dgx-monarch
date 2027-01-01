"""MAGI-2's rounding points and its odd clip shapes, sublayer by sublayer, against the second version in FP64.

A missing or an extra rounding changes a clip so little that no picture shows
it, and no comparison of whole clips can find it behind the changed expert
choices. So every sublayer here starts from the engine's own state.
"""
from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from dgx_monarch.engine.models.magi2 import feed_forward, network, sublayers
from dgx_monarch.engine.models.magi2.choices import FIRST, Choices
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
from engine_magi2_helpers import REFERENCES, RICH, WholeWork, gap, make_clip, run, run_fine
from engine_magi2_reference import exact, next_state, to_bf16, velocity
from engine_rank_helpers import seeded


# In BF16 the products of coefficients and states are short enough to lie right between two BF16 numbers now and
# then. FP32 and FP64 part there, and one turned digit in a key reaches every row of that sublayer.
@pytest.mark.parametrize(("choices", "coefficient", "least"), [
    (FIRST, exact, 0.995), (Choices(coefficient_type="BF16"), to_bf16, 0.97)])
def test_every_rounding_point_is_where_the_table_says(
    choices: Choices, coefficient, least: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-TYPE-1, S-ATT-4, S-ATT-10, S-EXP-4 and S-HC-6: with the same input, nearly every BF16 number is the same one."""
    states, straight = [], network.connect

    def noted(*given):
        states.append((given[1], given[2], given[3], straight(*given)))
        return states[-1][3]

    monkeypatch.setattr(network, "connect", noted)
    clip, weights = make_clip(RICH, REFERENCES), RandomWeights(SMALL, 1)
    run(clip, choices)
    assert [(layer, part) for layer, part, _, _ in states] == [
        (layer, part) for layer in range(4) for part in ("mhc_attn", "mhc_mlp")]
    for layer, part, before, after in states:
        wanted = next_state(weights, clip.rows, layer, part, before.double(), to_bf16, coefficient)
        equal = float((after.double() == wanted).double().mean())
        assert equal > least, (layer, part, equal)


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
    for module in (sublayers, feed_forward):
        monkeypatch.setattr(module, "STATE", torch.float32)
    clip, weights = make_clip(RICH, REFERENCES), RandomWeights(SMALL, 1)
    faint = 1e-3 * seeded(9, len(clip.features), SMALL.state_width)
    here = sublayers.Pass(
        SMALL, FIRST, weights, WholeWork(), clip.rows.classes, network.turning_angles(SMALL, clip.rows.places, FIRST))
    for layer, feed in ((0, feed_forward.dense), (1, feed_forward.expert_layer)):
        for part, sublayer in (("mhc_attn", sublayers.attention), ("mhc_mlp", feed)):
            got = sublayers.connect(here, layer, part, faint, sublayer)
            assert gap(got, next_state(weights, clip.rows, layer, part, faint.double(), exact, exact)) < 1e-4
    got = network.velocity(SMALL, weights, clip.rows, faint, FIRST)[0, : SMALL.picture_channels]
    wide = faint[0].double()
    head = weights["post_adapter.final_linear_video.weight"].double()
    assert gap(got, head @ wide / (wide.square().mean() + 1e-6).sqrt()) < 1e-4
