"""Eight weights from a table row and a byte of signs, worked out by hand."""

from __future__ import annotations

import pytest
import torch

from dgx_monarch.engine.formats import e8p as fmt
from dgx_monarch.engine.formats.reader import Part, Stored
from dgx_monarch.engine.formats.refusals import FormatRefusalError


def _planes() -> dict[str, torch.Tensor]:
    table = torch.zeros(256, 8)
    table[3] = torch.arange(1, 9)
    planes = {"weight_idx": torch.zeros(1, 1, 32, dtype=torch.uint8),
              "weight_signs": torch.zeros(1, 1, 32, dtype=torch.uint8), "weight_codebook_e8p": table,
              "weight_s_rel": torch.tensor([[[0x38, 0x40, 0x38, 0x38]]], dtype=torch.uint8),  # 1, 2, 1, 1
              "weight_s_channel": torch.tensor([[0.5]])}
    planes["weight_idx"][0, 0, 8] = 3  # inputs 64 to 71, in the group with scale 2
    planes["weight_signs"][0, 0, 8] = 0x05
    return planes


def test_golden() -> None:
    """Bits 0 and 2 are set, so the first and the third number are negative. 2 x 0.5 changes nothing."""
    turned = fmt.slow(_planes(), [0]).turned()[0, 0]
    assert turned[64:72].tolist() == [-1.0, 2.0, -3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    assert int(turned.count_nonzero()) == 8


def test_a_negative_table_is_refused() -> None:
    """The signs are in their own plane. A table with signs belongs to another rule."""
    planes = _planes()
    planes["weight_codebook_e8p"][0, 0] = -1.0
    with pytest.raises(FormatRefusalError, match="codebook"):
        fmt.slow(planes, [0])


def _stored(**marker: object) -> Stored:
    return Stored("X", {"weight_idx": Part("U8", (4096, 512, 256)), "weight_signs": Part("U8", (4096, 512, 256)),
                        "weight_codebook_e8p": Part("F32", (256, 8)), "weight_s_rel": Part("F8_E4M3", (4096, 512, 32)),
                        "weight_s_channel": Part("F32", (4096, 512)), "comfy_quant": Part("U8", (92,))},
                  marker={"format": fmt.MARK, "group_size": 64, "convrot_groupsize": 256, "num_experts": 4096,
                          **marker})


def test_matches() -> None:
    """The marker decides, and its numbers must fit."""
    assert fmt.matches(_stored())
    assert not fmt.matches(_stored(format="other"))
    for change in ({"group_size": 16}, {"num_experts": 3072}, {"shift": 0.25}):
        with pytest.raises(FormatRefusalError):
            fmt.matches(_stored(**change))
