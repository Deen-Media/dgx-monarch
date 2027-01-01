"""MXFP4 and NVFP4 with the Sylvester turn of 32, on numbers worked out by hand."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from dgx_monarch.engine.formats import turn32 as fmt
from dgx_monarch.engine.formats.reader import Part, Stored
from dgx_monarch.engine.formats.refusals import FormatRefusalError
from dgx_monarch.engine.models.magi2.weight_sets import FORMAT_WORD

ROOT = math.sqrt(32)
MX = {"format": "magi2-mxfp4-h32-g32-v1", "banks": {}, "block_size": 32, "hadamard": 32, "smooth_dn": "none",
      "smooth_gu": "head025"}
NV = {**MX, "format": "magi2-nvfp4-h32-g16-v1", "block_size": 16}


def test_mx_golden() -> None:
    """Byte A2 at input 0: row 0 has 1 and row 1 has -1. Input 33 has code 7, which is 6, in the second half."""
    codes = torch.zeros(1, 64, 1, dtype=torch.uint8)
    codes[0, 0, 0], codes[0, 33, 0] = 0xA2, 0x07
    scale = torch.tensor([[[[126, 128], [127, 127]]]], dtype=torch.uint8)  # [1, 1 pair, 2 rows, 2 halves]
    landing = fmt.slow_mx({"qw": codes, "sw": scale}, [0])
    turned = landing.turned()[0]
    assert turned[:, 0].tolist() == [0.5, -1.0]
    assert turned[0, 33] == 12.0
    weight = landing.weight()[0] * ROOT
    # Column 0 of the turn is all plus. Column 1 changes sign at every step.
    assert torch.allclose(weight[0, :32], torch.full((32,), 0.5))
    assert torch.allclose(weight[0, 32:36], torch.tensor([12.0, -12.0, 12.0, -12.0]))
    assert torch.allclose(weight[1, :32], torch.full((32,), -1.0))


def test_nv_golden_and_factor_after_the_turn() -> None:
    """Byte A2 is 1 and then -1. The factor multiplies the column of the restored weight."""
    codes = torch.zeros(1, 64, 16, dtype=torch.uint8)
    codes[0, 0, 0] = 0xA2
    scale = torch.tensor([0x40, 0x38], dtype=torch.uint8).repeat(1, 64, 1)  # 2 and 1
    factor = torch.ones(1, 32, dtype=torch.bfloat16)
    factor[0, 3] = 4.0
    planes = {"q": codes, "scale": scale, "global_scale": torch.tensor([0.25]), "inv": factor}
    landing = fmt.slow_nv(planes, [0])
    assert landing.turned()[0, 0, :3].tolist() == [0.5, -0.5, 0.0]
    # 0.5 x (1 - sign of column 1): nothing at even places and 1 at odd ones.
    weight = landing.weight()[0, 0] * ROOT
    assert torch.allclose(weight[:6], torch.tensor([0.0, 1.0, 0.0, 4.0, 0.0, 1.0]))


def _mx(gate_up: bool = True, **manifest: object) -> Stored:
    inputs, outputs = (512, 4096) if gate_up else (2048, 512)
    parts = {"qw": Part("U8", (256, inputs, outputs // 2)), "sw": Part("U8", (256, inputs // 64, outputs, 2))}
    if gate_up:
        parts["inv"] = Part("BF16", (1, inputs))
    return Stored("X", parts, manifest={**MX, **manifest}, model=FORMAT_WORD)


def _nv(**change: Part) -> Stored:
    parts = {"q": Part("U8", (256, 512, 1024)), "scale": Part("U8", (256, 512, 128)),
             "global_scale": Part("F32", (256,))}
    return Stored("X", {**parts, **change}, manifest=NV, model=FORMAT_WORD)


def test_the_manifest_names_the_format() -> None:
    """Each reader takes its own format only."""
    assert fmt.matches_mx(_mx()) and fmt.matches_mx(_mx(gate_up=False)) and fmt.matches_nv(_nv())
    assert not fmt.matches_nv(_mx()) and not fmt.matches_mx(_nv())


@pytest.mark.parametrize("change", [{"hadamard": 64}, {"smooth_dn": "head025"}, {"block_size": 16}, {"extra": 1}])
def test_other_settings_are_refused(change: dict[str, Any]) -> None:
    """The rule is proven for one group of settings."""
    with pytest.raises(FormatRefusalError, match="manifest"):
        fmt.matches_mx(_mx(**change))


def test_planes_of_gate_and_up_without_their_factor_are_refused() -> None:
    """Left out, the weights would look right and be wrong in every column."""
    planes = {"q": torch.zeros(1, 64, 16, dtype=torch.uint8), "scale": torch.full((1, 64, 2), 0x38, dtype=torch.uint8),
              "global_scale": torch.ones(1)}
    with pytest.raises(FormatRefusalError, match="inv"):
        fmt.slow_nv(planes, [0])
    assert fmt.slow_nv({**planes, "inv": torch.ones(1, 32, dtype=torch.bfloat16)}, [0]).numbers.shape == (1, 64, 32)


def test_a_missing_or_surplus_factor_is_refused() -> None:
    """Only the gate and up bank has input factors, and it must have them."""
    stored = _mx()
    lacking = Stored("X", {k: v for k, v in stored.parts.items() if k != "inv"}, manifest=stored.manifest, model=FORMAT_WORD)
    with pytest.raises(FormatRefusalError, match="input factors"):
        fmt.matches_mx(lacking)
    with pytest.raises(FormatRefusalError, match="input factors"):
        fmt.matches_nv(_nv(inv=Part("BF16", (1, 2048))))


def test_scale_bytes_that_are_no_numbers_are_refused() -> None:
    """E8M0 has no byte 255, and FP8 has no byte 7F."""
    with pytest.raises(FormatRefusalError):
        fmt.slow_mx({"qw": torch.zeros(1, 64, 1, dtype=torch.uint8),
                     "sw": torch.full((1, 1, 2, 2), 255, dtype=torch.uint8)}, [0])
    with pytest.raises(FormatRefusalError):
        fmt.slow_nv({"q": torch.zeros(1, 1, 16, dtype=torch.uint8), "global_scale": torch.ones(1),
                     "scale": torch.full((1, 1, 2), 0x7F, dtype=torch.uint8)}, [0])
