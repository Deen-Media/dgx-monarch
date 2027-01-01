"""The plain readers on golden numbers worked out by hand: INT8, INT4, FP8, NVFP4, MXFP4, W3A8 to W6A8."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
import torch

from dgx_monarch.engine.formats import (
    fp8_row,
    int4_row,
    int8_row,
    int8_smooth,
    level_codes,
    mxfp4_words,
    nvfp4,
    registry,
)
from dgx_monarch.engine.formats.reader import Part, Stored, turn
from dgx_monarch.engine.formats.refusals import FormatRefusalError

ROTATED = {"convrot": True, "convrot_groupsize": 256}


def u8(*values: int) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.uint8)


def noise(*shape: int, high: int = 256) -> torch.Tensor:
    return torch.randint(0, high, shape, generator=torch.Generator().manual_seed(1), dtype=torch.uint8)


def stored(parts: dict[str, tuple[str, tuple[int, ...]]], marker: dict[str, Any] | None = None,
           **metadata: str) -> Stored:
    return Stored("layer.W", {k: Part(*v) for k, v in parts.items()}, marker=marker, metadata=metadata)


def with_part(what: Stored, name: str, dtype: str, shape: tuple[int, ...]) -> Stored:
    return dataclasses.replace(what, parts={**what.parts, name: Part(dtype, shape)})


def with_marker(what: Stored, **entries: Any) -> Stored:
    return dataclasses.replace(what, marker={**(what.marker or {}), **entries})


# What a file of each format says, for 4 experts of 128 rows x 256 inputs.
INT8 = stored({"weight": ("I8", (4, 128, 256)), "weight_scale": ("F32", (4, 128, 1))},
              {"format": "int8_tensorwise", **ROTATED, "num_experts": 4})
INT4 = stored({"weight": ("I8", (4, 128, 128)), "weight_scale": ("F32", (4, 128))},
              {"format": "convrot_w4a4", **ROTATED, "quant_group_size": 64, "num_experts": 4})
FP8 = stored({"weight": ("F8_E4M3", (4, 128, 256)), "weight_scale": ("F32", (4, 128, 1))})
TILED = stored({"weight": ("U8", (4, 128, 128)), "weight_scale": ("F8_E4M3", (4, 128, 16)),
                "weight_scale_2": ("F32", (4,))}, {"format": "nvfp4", "num_experts": 4})
PLAIN = dataclasses.replace(with_marker(TILED, group_size=16), metadata={"tela_nvfp4_layout": "row_major_low_even"})
PARTS = stored({"qweight": ("U8", (4, 128, 128)), "scales_swizzled": ("U8", (4, 2048))},
               format="rba_sm120_nvfp4_v1", scale_layout="cute_32x4x4_swizzled", gain="1024.0")
MXFP4 = stored({"weight": ("U32", (4, 128, 32)), "scales": ("U8", (4, 128, 8))},
               quant_mode="mxfp4", quant_bits="4", quant_group_size="32")
SMOOTH = stored({"qweight": ("I8", (4, 256, 128)), "weight_scale": ("F32", (4, 128)),
                 "inverse_smooth": ("F32", (4, 256))})


def level_file(bits: int) -> Stored:
    table = {"weight_codebook": ("F32", (2**bits,))} if bits < 5 else {}
    return stored({"weight": ("I8", (4, 128, 32 * bits)), "weight_s_rel": ("F8_E4M3", (4, 128, 16)),
                   "weight_s_channel": ("F32", (4, 128)), **table},
                  {"format": level_codes.MARKS[bits], "group_size": 16, "convrot_groupsize": 256, "num_experts": 4})


FILES = {"int8_row": INT8, "int4_row": INT4, "fp8_row": FP8, "nvfp4_tiled": TILED, "nvfp4_plain": PLAIN,
         "nvfp4_parts": PARTS, "mxfp4_words": MXFP4, "int8_smooth": SMOOTH,
         **{f"w{bits}a8": level_file(bits) for bits in (3, 4, 5, 6)},
         "int8_row_unturned": with_marker(INT8, convrot=False)}


# Signs in the file

@pytest.mark.parametrize("name", FILES)
def test_the_registry_finds_one_reader(name: str) -> None:
    assert registry.identify(FILES[name], unproven=True).card.name == name


@pytest.mark.parametrize("name", ["w5a8", "int8_row_unturned"])
def test_a_reading_that_was_never_proven_is_not_handed_out(name: str) -> None:
    with pytest.raises(FormatRefusalError) as caught:
        registry.identify(FILES[name])
    assert caught.value.code == "format_not_proven" and "Open point" in caught.value.text


@pytest.mark.parametrize("name", FILES)
def test_an_unknown_part_is_refused(name: str) -> None:
    with pytest.raises(FormatRefusalError):
        registry.identify(with_part(FILES[name], "correction", "F32", (4, 128)), unproven=True)


@pytest.mark.parametrize("what", [
    with_marker(INT8, convrot_groupsize=64),
    with_marker(INT8, num_experts=8),
    with_marker(INT8, extra=1),
    with_part(INT8, "weight_scale", "F32", (4, 1, 256)),
    with_marker(INT4, convrot=False),
    with_part(FP8, "weight_scale", "F32", (4, 1, 1)),
    with_part(TILED, "weight_scale", "F8_E4M3", (4, 128, 8)),
    with_marker(level_file(4), group_size=32),
    with_part(level_file(3), "weight_codebook", "F32", (16,)),
    with_part(level_file(6), "weight", "I8", (4, 128, 128)),
    dataclasses.replace(PARTS, metadata={**PARTS.metadata, "gain": "512.0"}),
    with_part(with_part(PARTS, "qweight", "U8", (128, 128)), "scales_swizzled", "U8", (2048,)),
    dataclasses.replace(MXFP4, metadata={**MXFP4.metadata, "quant_group_size": "64"}),
    with_part(SMOOTH, "inverse_smooth", "F32", (4, 64)),
    stored({"qweight": ("I8", (4, 128, 128)), "weight_scale": ("F32", (4, 128)), "inverse_smooth": ("F32", (4, 128))}),
])
def test_signs_that_contradict_each_other_are_damage(what: Stored) -> None:
    with pytest.raises(FormatRefusalError) as caught:
        registry.identify(what)
    assert caught.value.code == "damaged_weight_file"


@pytest.mark.parametrize("what", [
    with_marker(TILED, group_size=16),
    dataclasses.replace(TILED, metadata=PLAIN.metadata),
    dataclasses.replace(INT8, marker=None),
    dataclasses.replace(INT8, marker={"format": "int8_tensorwise"}),
])
def test_signs_that_fit_two_readings_are_unclear(what: Stored) -> None:
    with pytest.raises(FormatRefusalError) as caught:
        registry.identify(what)
    assert caught.value.code == "unclear_weight_format"


def test_int8_without_a_marker_is_turned_when_the_file_text_says_so() -> None:
    text = {"notice": "its large matrices were rotated and stored in 8 bits."}
    assert registry.identify(dataclasses.replace(INT8, marker=None, metadata=text)).card is int8_row.CARD


# INT8, INT4 and FP8 by row

def test_int8_golden() -> None:
    codes = torch.zeros(1, 1, 256, dtype=torch.int8)
    codes[0, 0, 0] = 2
    weight = int8_row.slow({"weight": codes, "weight_scale": torch.tensor([[[8.0]]])}, [0]).weight()[0, 0]
    assert weight[:4].tolist() == [1, 1, 1, -1] and weight[[12, 15]].tolist() == [-1, 1]
    small = {"weight": torch.tensor([[[2, -3]]], dtype=torch.int8), "weight_scale": torch.tensor([[0.5]])}
    assert int8_row.slow_flat(small, [0]).weight().tolist() == [[[1, -1.5]]]
    small["weight"][0, 0, 0] = -128
    with pytest.raises(FormatRefusalError, match="1 codes of -128"):
        int8_row.slow_flat(small, [0])


def test_int4_golden() -> None:
    raw = u8(0xF1, 0x78, *[0] * 126).to(torch.int8).reshape(1, 1, 128)
    landing = int4_row.slow({"weight": raw, "weight_scale": torch.tensor([[3.0]])}, [0])
    assert landing.numbers[0, 0, :5].tolist() == [1, -1, -8, 7, 0] and landing.scale.item() == 3
    assert torch.equal(landing.weight(), turn(3 * landing.numbers, "regular", 256))


def test_fp8_golden() -> None:
    planes = {"weight": u8(0x38, 0xBC).reshape(1, 1, 2), "weight_scale": torch.tensor([[[0.5]]])}
    assert fp8_row.slow(planes, [0]).weight().tolist() == [[[0.5, -0.75]]]
    planes["weight"][0, 0, 1] = 0xFF
    with pytest.raises(FormatRefusalError, match="7F or FF"):
        fp8_row.slow(planes, [0])


# NVFP4

def test_tiled_order_uses_each_place_once_and_equals_the_published_turn_of_axes() -> None:
    order = nvfp4.place(512, 128)
    assert torch.equal(order.flatten().sort().values, torch.arange(512 * 128))
    assert nvfp4.place(128, 8)[33, 5] == 533
    # The maker of the eight part files writes the same order as a change of axes.
    tiled = torch.arange(512 * 128).reshape(4, 32, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(512, 128)
    assert torch.equal(order, tiled)
    with pytest.raises(FormatRefusalError, match="whole tiles"):
        nvfp4.place(100, 8)


def test_nvfp4_golden_in_three_orders() -> None:
    raw, scales = torch.full((1, 128, 64), 0x3A, dtype=torch.uint8), torch.full((1, 128, 8), 0x38, dtype=torch.uint8)
    scales[0].view(-1)[533] = 0x40  # the value 2, all others are 1
    planes = {"weight": raw, "weight_scale": scales, "weight_scale_2": torch.tensor([0.5])}
    weight = nvfp4.slow_tiled(planes, [0]).weight()[0]
    assert weight[0, :2].tolist() == [0.75, -0.5]
    assert weight[33, 78:82].tolist() == [0.75, -0.5, 1.5, -1] and float(weight.abs().sum()) == 128 * 64 * 1.25 + 10
    plain = nvfp4.slow_plain(planes, [0]).weight()[0]
    assert plain[0, :2].tolist() == [-0.5, 0.75]
    assert plain[533 // 8, 16 * (533 % 8):][:2].tolist() == [-1, 1.5]
    parts = {"qweight": raw, "scales_swizzled": torch.full((1, 1024), 0x78, dtype=torch.uint8)}
    assert nvfp4.slow_parts(parts, [0]).weight()[0, 5, :2].tolist() == [-0.25, 0.375]


def test_nvfp4_picks_experts_with_their_own_factor() -> None:
    scales = noise(3, 128, 8, high=127)
    planes = {"weight": noise(3, 128, 64), "weight_scale": scales, "weight_scale_2": torch.tensor([1.0, 2, 3])}
    every, some = nvfp4.slow_tiled(planes, [0, 1, 2]).weight(), nvfp4.slow_tiled(planes, [2, 0]).weight()
    assert torch.equal(some, every[[2, 0]])


# MXFP4

def test_mxfp4_golden() -> None:
    words = torch.tensor([0x76543210, 0xFEDCBA98, 0, 0], dtype=torch.uint32).reshape(1, 1, 4)
    weight = mxfp4_words.slow({"weight": words, "scales": u8(126).reshape(1, 1, 1)}, [0]).weight()[0, 0]
    assert weight[:8].tolist() == [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]
    assert weight[8:16].tolist() == [0, -0.25, -0.5, -0.75, -1, -1.5, -2, -3]
    for byte, reason in ((255, "255"), (254, "BF16 can hold")):
        with pytest.raises(FormatRefusalError, match=reason):
            mxfp4_words.slow({"weight": words, "scales": u8(byte).reshape(1, 1, 1)}, [0])


# Packed codes with levels

def planes_of(bits: int, head: dict[int, int]) -> torch.Tensor:
    """One row of 256 inputs with a harmless code everywhere, and the given bytes."""
    raw = torch.zeros(32 * bits, dtype=torch.uint8)
    if bits >= 5:
        raw[:128] = 0x11
    for at, value in head.items():
        raw[at] = value
    return raw.to(torch.int8).reshape(1, 1, -1)


@pytest.mark.parametrize(("bits", "head", "want"), [
    (3, {0: 0xE4, 1: 0x1B, 64: 0xF0}, [0, 1, 2, 3, 7, 6, 5, 4]),
    (4, {0: 0x21, 1: 0xF8}, [1, 2, 8, 15]),
    (5, {0: 0x21, 128: 0x02}, [1, 18, 1, 1]),
    (6, {0: 0x21, 128: 0x09}, [17, 34, 1, 1]),
])
def test_codes_golden(bits: int, head: dict[int, int], want: list[int]) -> None:
    code = level_codes.codes(planes_of(bits, head), bits)
    assert code.shape == (1, 1, 256) and code[0, 0, :len(want)].tolist() == want


def test_levels_without_a_table_are_the_code_less_the_middle() -> None:
    for bits in (5, 6):
        level = level_codes.levels(level_codes.codes(planes_of(bits, {0: 0x21, 128: {5: 2, 6: 9}[bits]}), bits), bits,
                                   None)
        assert level[0, 0, :2].tolist() == [-15, 2]
        with pytest.raises(FormatRefusalError, match="1 codes of 0"):
            level_codes.levels(level_codes.codes(planes_of(bits, {0: 0x10}), bits), bits, None)


def test_rounding_is_to_even_and_limited_before_the_row_scale() -> None:
    table = torch.zeros(16)
    table[1:6] = torch.tensor([2.5, 3.5, -2.5, 300, -300])
    raw = planes_of(4, {0: 0x21, 1: 0x43, 2: 0x05, 8: 0x01})
    relative = torch.full((1, 1, 16), 0x38, dtype=torch.uint8)
    relative[0, 0, 1] = 0x40
    planes = {"weight": raw, "weight_codebook": table, "weight_s_rel": relative, "weight_s_channel": torch.tensor([[2.0]])}
    landing = level_codes.slow(planes, [0], 4)
    assert landing.numbers[0, 0, :6].tolist() == [2, 4, -2, 127, -127, 0] and landing.numbers[0, 0, 16] == 5
    assert torch.equal(landing.weight(), turn(2 * landing.numbers.float(), "regular", 256))


def test_a_file_that_was_not_made_for_int8_is_refused() -> None:
    table = torch.full((16,), 100.0)
    table[1] = 128
    planes = {"weight": planes_of(4, {0: 0x11, 1: 0x11, 2: 0x11}), "weight_codebook": table,
              "weight_s_rel": torch.full((1, 1, 16), 0x38, dtype=torch.uint8), "weight_s_channel": torch.ones(1, 1)}
    with pytest.raises(FormatRefusalError, match="not made for INT8"):
        level_codes.slow(planes, [0], 4)
    planes["weight"] = planes_of(4, {0: 0x11})
    assert level_codes.slow(planes, [0], 4).numbers[0, 0, :3].tolist() == [127, 127, 100]


def test_the_limit_is_asked_of_each_expert_alone() -> None:
    """One bad expert among many good ones is refused, also when it is a small share of what was asked for."""
    table = torch.full((16,), 100.0)
    table[1] = 128
    raw = torch.cat([planes_of(4, {0: 0x11, 1: 0x11, 2: 0x11}), *[planes_of(4, {})] * 9])
    planes = {"weight": raw, "weight_codebook": table, "weight_s_rel": torch.full((10, 1, 16), 0x38, dtype=torch.uint8),
              "weight_s_channel": torch.ones(10, 1)}
    for experts in ([0], range(10)):
        with pytest.raises(FormatRefusalError, match=r"2\.3%, so the file was not made for INT8"):
            level_codes.slow(planes, experts, 4)
    assert level_codes.slow(planes, range(1, 10), 4).numbers.shape == (9, 1, 256)


def test_a_missing_or_wrong_table_is_refused() -> None:
    planes = {"weight": planes_of(4, {}), "weight_s_rel": torch.full((1, 1, 16), 0x38, dtype=torch.uint8),
              "weight_s_channel": torch.ones(1, 1)}
    with pytest.raises(FormatRefusalError, match="16 levels"):
        level_codes.slow(planes, [0], 4)
    with pytest.raises(FormatRefusalError, match=r"F32 \[16\]"):
        level_codes.slow({**planes, "weight_codebook": torch.ones(8)}, [0], 4)
    with pytest.raises(FormatRefusalError, match="16 finite"):
        level_codes.slow({**planes, "weight_codebook": torch.full((16,), float("nan"))}, [0], 4)


# INT8 with smoothing

def test_smoothing_golden_for_both_axis_orders() -> None:
    codes = torch.tensor([[[2, 4, 6], [1, 3, 5]]], dtype=torch.int8)
    scale, smooth = torch.tensor([[0.5, 1, 2]]), torch.tensor([[3.0, 10]])
    want = [[3, 5], [12, 30], [36, 100]]
    for code in (codes, codes.mT.contiguous()):
        landing = int8_smooth.slow({"qweight": code, "weight_scale": scale, "inverse_smooth": smooth}, [0])
        assert landing.weight()[0].tolist() == want


def test_gather_brings_the_expert_names_together() -> None:
    tensors = {"m.W_gate": Part("I8", (4, 16, 64)), "m.scale_gate": Part("F32", (4, 64)),
               "m.inverse_smooth_gateup": Part("F32", (4, 16)), "m.W_up": Part("I8", (4, 16, 64))}
    assert registry.identify(int8_smooth.gather("m", tensors, "gate")).card is int8_smooth.CARD
    with pytest.raises(FormatRefusalError):
        registry.identify(dataclasses.replace(
            int8_smooth.gather("m", tensors, "gate"), parts={"qweight": Part("I8", (4, 16, 64)),
                                                             "inverse_smooth": Part("F32", (4, 16))}))
