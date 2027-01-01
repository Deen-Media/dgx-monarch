"""Trellis codes that run along a whole row, on windows worked out by hand."""

from __future__ import annotations

from functools import partial
from typing import Any

import pytest
import torch

from dgx_monarch.engine.formats import qtip_rows as fmt
from dgx_monarch.engine.formats.reader import Part, Stored
from dgx_monarch.engine.formats.refusals import FormatRefusalError


def _bytes(text: str) -> torch.Tensor:
    return torch.tensor(list(bytes.fromhex(text)), dtype=torch.uint8)


def test_symbols_and_windows_of_2_bits() -> None:
    """Low half first. 291 x 16 + 4 is 4660, and 4660 mod 1024 is 564."""
    symbol = fmt.symbols(_bytes("2143"), 4)
    assert symbol.tolist() == [1, 2, 3, 4]
    assert fmt.windows(symbol, 4).tolist() == [1, 18, 291, 564]


def test_symbols_and_windows_of_15_bits() -> None:
    """001 010 011 100 101 110 111 000 is 29 CB B8. 668 x 8 + 5 is 5349, and mod 1024 that is 229."""
    symbol = fmt.symbols(_bytes("29CBB8"), 3)
    assert symbol.tolist() == [1, 2, 3, 4, 5, 6, 7, 0]
    assert fmt.windows(symbol, 3).tolist()[:5] == [1, 10, 83, 668, 229]


def _planes(name: str, channel: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    """One row of 256 inputs. The table gives the number of its row, and that number plus a half."""
    row = torch.arange(1024, dtype=torch.float32)
    return {"weight": torch.zeros(1, 1, 16 * fmt.SYMBOL[name], dtype=torch.uint8),
            "weight_codebook_qtip": torch.stack([row, row + 0.5], dim=1),
            "weight_s_rel": torch.tensor([[[0x38, 0x40, 0x38, 0x38]]], dtype=torch.uint8),  # 1, 2, 1, 1
            "weight_s_channel": torch.tensor([[0.25]], dtype=channel)}


@pytest.mark.parametrize("channel", [torch.float32, torch.float16])
def test_the_path_goes_on_over_the_edge_of_a_group(channel: torch.dtype) -> None:
    """The last symbol of group 0 is 1. In group 1 it still counts 16 and 256, and then it is gone."""
    planes = _planes("qtip_2bit", channel)
    planes["weight"][0, 0, 15] = 0x10
    turned = fmt.slow(planes, [0], "qtip_2bit").turned()[0, 0]
    assert turned[:2].tolist() == [0.0, 0.125]
    assert turned[62:64].tolist() == [0.25, 0.375]
    # Scale 2 from here on: 2 x 16 / 4 and 2 x 256 / 4.
    assert turned[64:70].tolist() == [8.0, 8.25, 128.0, 128.25, 0.0, 0.25]


def test_15_bits_remember_three_steps() -> None:
    """A 1 in the first symbol counts 1, 8, 64, 512 and then leaves the window."""
    planes = _planes("qtip_15bit")
    planes["weight"][0, 0, 0] = 0x20
    turned = fmt.slow(planes, [0], "qtip_15bit").turned()[0, 0]
    assert turned[0:10:2].tolist() == [0.25, 2.0, 16.0, 128.0, 0.0]


def _stored(name: str, experts: int = 3072, **marker: object) -> Stored:
    bits = fmt.SYMBOL[name]
    says = {"format": fmt.MARKS[name], "group_size": 64, "convrot_groupsize": 256, "trellis_l": 10,
            "trellis_s": 1024 // 2**bits, "trellis_v": 2, "trellis_r": bits / 2, "num_experts": experts, **marker}
    return Stored("X", {"weight": Part("U8", (experts, 512, 128 * bits)),
                        "weight_codebook_qtip": Part("F32", (1024, 2)),
                        "weight_s_rel": Part("F8_E4M3", (experts, 512, 32)),
                        "weight_s_channel": Part("F16", (experts, 512)), "comfy_quant": Part("U8", (158,))},
                  marker=says)


@pytest.mark.parametrize("name", list(fmt.SYMBOL))
def test_the_marker_names_the_format(name: str) -> None:
    """Any number of experts is fine when marker and shapes agree."""
    mine = partial(fmt.matches, name=name)
    other = next(n for n in fmt.SYMBOL if n != name)
    assert mine(_stored(name)) and mine(_stored(name, convrot=True))
    assert not mine(_stored(other))


@pytest.mark.parametrize("change", [{"num_experts": 4096}, {"trellis_l": 12}, {"trellis_s": 32}, {"convrot": False},
                                    {"convrot_groupsize": 64}, {"seed": 1}])
def test_a_marker_that_does_not_fit_is_refused(change: dict[str, Any]) -> None:
    """Wrong count, window, states or turn, and an unknown entry."""
    with pytest.raises(FormatRefusalError):
        fmt.matches(_stored("qtip_2bit", **change), "qtip_2bit")
