"""INT4 in groups of 64: the zero point layout and the smoothed layout, on numbers worked out by hand."""

from __future__ import annotations

import pytest
import torch

from dgx_monarch.engine.formats import int4_groups as fmt
from dgx_monarch.engine.formats.reader import Part, Stored
from dgx_monarch.engine.formats.refusals import FormatRefusalError
from dgx_monarch.engine.models.magi2.weight_sets import FORMAT_WORD

MANIFEST = {"format": "magi2-int4.s4-g64-v1", "banks": {}, "rank": 0, "smooth": True, "smooth_alpha": 0.5, "mse_fit": True}


def _zero_planes(outputs: int, inputs: int, experts: int = 1) -> dict[str, torch.Tensor]:
    groups = inputs // 64
    return {"weight_q": torch.full((experts, outputs, inputs // 2), 0x88, dtype=torch.uint8),
            "weight_s": torch.ones(experts, groups, outputs, dtype=torch.bfloat16),
            "weight_z": torch.full((experts, groups, outputs), 8, dtype=torch.uint8)}


def test_zero_point_golden() -> None:
    """Byte 2F: the even column has code 15, the odd one code 2."""
    planes = _zero_planes(2, 128)
    planes["weight_q"][0, 1, 32] = 0x2F  # row 1, columns 64 and 65, so group 1
    planes["weight_s"][0, 1, 1] = 0.5
    weight = fmt.slow_zero_point(planes, [0]).weight()[0]
    assert weight[1, 64:67].tolist() == [3.5, -3.0, 0.0]
    assert int(weight.count_nonzero()) == 2


def test_zero_point_gate_and_up_rows_alternate() -> None:
    """In a bank with more rows than inputs the even rows are gate and come out first."""
    planes = _zero_planes(128, 64)
    for row in range(4):
        planes["weight_q"][0, row, 0] = 0x80 + 9 + row
    first = fmt.slow_zero_point(planes, [0]).weight()[0, :, 0]
    assert first[:2].tolist() == [1.0, 3.0]
    assert first[64:66].tolist() == [2.0, 4.0]


def test_by_expert_puts_rows_and_groups_of_one_expert_together() -> None:
    """Expert e of head h comes to place 256 h + e."""
    heads, outputs = 2, 3
    row = torch.arange(heads * 256 * outputs).reshape(heads, 256 * outputs)
    stored = {"weight_q": row[..., None].expand(-1, -1, 32), "weight_s": row[:, None], "weight_z": row[:, None]}
    cut = fmt.by_expert(stored)
    place = 256 + 7
    want = [place * outputs + n for n in range(outputs)]
    assert cut["weight_q"].shape == (512, outputs, 32)
    assert cut["weight_q"][place, :, 0].tolist() == want
    assert cut["weight_s"][place, 0].tolist() == want == cut["weight_z"][place, 0].tolist()


def _zero_stored(**change: Part) -> Stored:
    parts = {"weight_q": Part("U8", (16, 131072, 1024)), "weight_s": Part("BF16", (16, 32, 131072)),
             "weight_z": Part("U8", (16, 32, 131072))}
    return Stored("X", {**parts, **change})


def test_zero_point_is_recognised_by_its_parts() -> None:
    """Without a marker all three shapes must fit."""
    assert fmt.matches_zero_point(_zero_stored())
    assert not fmt.matches_zero_point(Stored("X", {"weight": Part("BF16", (2, 2))}))
    with pytest.raises(FormatRefusalError, match="weight_s"):
        fmt.matches_zero_point(_zero_stored(weight_s=Part("BF16", (16, 64, 131072))))


def test_zero_point_above_15_is_refused() -> None:
    """A zero point is a code, so it has four bits."""
    planes = _zero_planes(2, 64)
    planes["weight_z"][0, 0, 0] = 16
    with pytest.raises(FormatRefusalError, match="weight_z"):
        fmt.slow_zero_point(planes, [0])


def _smooth_planes() -> dict[str, torch.Tensor]:
    planes = {"q": torch.zeros(1, 2, 3, 32, dtype=torch.uint8),
              "scale": torch.ones(1, 2, 3, dtype=torch.bfloat16), "inv": torch.ones(1, 128, dtype=torch.bfloat16)}
    planes["q"][0, 1, 2, 0] = 0xF1  # group 1, row 2, columns 64 and 65
    planes["scale"][0, 1, 2] = 0.5
    planes["inv"][0, 65] = 2.0
    return planes


def test_smooth_golden() -> None:
    """Code 1 and code -1, times 0.5, and the factor 2 on column 65 only."""
    planes = _smooth_planes()
    weight = fmt.slow_smooth(planes, [0]).weight()[0]
    assert weight[2, 64:66].tolist() == [0.5, -1.0]
    assert int(weight.count_nonzero()) == 2
    del planes["inv"]
    assert fmt.slow_smooth(planes, [0]).weight()[0, 2, 64:66].tolist() == [0.5, -0.5]


def _smooth_stored(manifest: dict[str, object], inv: bool = True) -> Stored:
    parts = {"q": Part("U8", (256, 32, 512, 32)), "scale": Part("BF16", (256, 32, 512))}
    return Stored("X", {**parts, **({"inv": Part("BF16", (256, 2048))} if inv else {})}, manifest=manifest, model=FORMAT_WORD)


def test_smooth_follows_the_manifest() -> None:
    """Both versions of the set are read. A file that lacks its factors is not."""
    assert fmt.matches_smooth(_smooth_stored(MANIFEST))
    assert fmt.matches_smooth(_smooth_stored({"format": "magi2-int4.s4-g64-v1", "rank": 0, "smooth": False}, inv=False))
    assert not fmt.matches_smooth(_smooth_stored({"format": "other"}))
    with pytest.raises(FormatRefusalError, match="inv"):
        fmt.matches_smooth(_smooth_stored(MANIFEST, inv=False))


@pytest.mark.parametrize("change", [{"rank": 8}, {"after_route": True}, {"smooth": None}])
def test_smooth_refuses_what_the_rule_does_not_explain(change: dict[str, object]) -> None:
    """Another rank, an unknown entry, or no word about smoothing."""
    with pytest.raises(FormatRefusalError, match="manifest"):
        fmt.matches_smooth(_smooth_stored({**MANIFEST, **change}))
