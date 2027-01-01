"""FITQ, the nested trellis and the SN formats against numbers worked out by hand.

Every expected number comes from the rule text by pencil, or from a second,
slow decoder in this file that walks value by value over whole Python numbers.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random

import pytest
import torch

from dgx_monarch.engine.formats import fitq, nested_trellis, packing, sn_lm, sn_qtip, swiglu_535
from dgx_monarch.engine.formats.reader import Part, Stored, turn
from dgx_monarch.engine.formats.refusals import FormatRefusalError
from dgx_monarch.engine.formats.registry import identify
from dgx_monarch.engine.models.magi2.weight_sets import FORMAT_WORD


def _marker(**entries: object) -> torch.Tensor:
    return torch.tensor(list(json.dumps(entries).encode()), dtype=torch.uint8)


def _stored(planes: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> Stored:
    names = {torch.uint8: "U8", torch.int8: "I8", torch.float32: "F32", torch.float16: "F16", torch.int32: "I32",
             torch.int16: "I16"}
    marker = packing.marker_of(planes) if "comfy_quant" in planes else None
    return Stored("bank", {n: Part(names[p.dtype], tuple(p.shape)) for n, p in planes.items()}, marker=marker,
                  metadata=metadata or {}, model=FORMAT_WORD)


def _random_bytes(*shape: int) -> torch.Tensor:
    return torch.randint(0, 256, shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(7))


# Packing

def test_fields_and_windows_by_hand() -> None:
    """61 is 0011 1101: nibbles 13 and 3, pairs 1 3 3 0, bits 1 0 1 1 1 1 0 0."""
    raw = torch.tensor([61], dtype=torch.uint8)
    assert packing.fields(raw, 4).tolist() == [13, 3]
    assert packing.fields(raw, 2).tolist() == [1, 3, 3, 0]
    bits = packing.fields(raw, 1)
    assert bits.tolist() == [1, 0, 1, 1, 1, 1, 0, 0]
    # From place -2 the circle gives 0 0 1 0, from place 6 the same.
    assert packing.windows(bits, torch.tensor([-2, 6]), 4, "low").tolist() == [4, 4]
    assert packing.windows(bits, torch.tensor([-2, 6]), 4, "high").tolist() == [2, 2]


# SwiGLU 5-3-5

def _swiglu() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    lut5, lut3 = torch.arange(32, dtype=torch.int8) - 16, torch.arange(8, dtype=torch.int8) * 10
    gate_up = {"weight": _random_bytes(1, 2048, 512), "weight_lut5": lut5, "weight_lut3": lut3,
               "weight_scale": torch.ones(1, 4096),
               "comfy_quant": _marker(format=swiglu_535.GATE_UP, convrot=True, convrot_groupsize=256)}
    down = {"weight": _random_bytes(1, 512, 1024), "weight_hi": _random_bytes(1, 512, 256), "weight_lut5": lut5,
            "weight_scale": torch.ones(1, 512),
            "comfy_quant": _marker(format=swiglu_535.DOWN, convrot=True, convrot_groupsize=256)}
    return gate_up, down


def test_swiglu_by_hand() -> None:
    """Byte 97 is 011 00001: gate code 1, up code 3. Down: nibble 2 with top bit 1 is code 18."""
    gate_up, down = _swiglu()
    gate_up["weight"][0, 5, 9], gate_up["weight_scale"][0, 2053] = 97, 0.5
    read = swiglu_535.slow(gate_up, [0])
    assert (int(read.numbers[0, 5, 9]), int(read.numbers[0, 2053, 9])) == (1 - 16, 30)
    assert float(read.turned()[0, 2053, 9]) == 15.0
    # Columns 10 and 11 are the low and high half of byte 5; their top bits are bits 2 and 3 of byte 1.
    down["weight"][0, 7, 5], down["weight_hi"][0, 7, 1] = 0xF2, 0b0100
    read = swiglu_535.slow(down, [0])
    assert read.numbers[0, 7, 10:12].tolist() == [18 - 16, 15 - 16]
    for planes in _swiglu():
        assert identify(_stored(planes)).card.name == "swiglu_535"


def test_swiglu_refuses_a_wrong_shape() -> None:
    """A missing plane or another turn is named, not guessed."""
    _, down = _swiglu()
    del down["weight_hi"]
    with pytest.raises(FormatRefusalError, match="weight_hi"):
        swiglu_535.matches(_stored(down))


# SN-LM

def _luts() -> torch.Tensor:
    """Each entry holds its own place."""
    return torch.arange(64, dtype=torch.int8)


def _sn_lm(down: bool, widths: list[int], bits: list) -> dict[str, torch.Tensor]:
    columns = 512
    size = sum(w * columns * (b if down else sum(b)) // 8 for w, b in zip(widths, bits, strict=True))
    marker = {"format": sn_lm.DOWN if down else sn_lm.GATE_UP, "convrot": True, "convrot_groupsize": 256,
              "num_experts": 1, "n_dim" if down else "k_dim": columns, "f_active": sum(widths),
              "tier_widths": widths, "tier_bits": bits, "bytes_per_expert": size}
    scale = torch.ones(1, len(widths), columns) if down else torch.ones(1, 2 * sum(widths))
    return {"weight": torch.zeros(1, size, dtype=torch.uint8), "weight_luts": _luts(),
            "weight_scale": scale.to(torch.float16), "comfy_quant": _marker(**marker)}


def test_sn_lm_gate_up_by_hand() -> None:
    """One value in each plane of four tiers, placed by counting bytes."""
    planes = _sn_lm(False, [512] * 4, [[5, 4], [4, 3], [3, 2], [5, 3]])
    raw, half = planes["weight"][0], 512 * 512
    start = [0, half * 9 // 8, half * 2, half * 21 // 8]
    raw[3] = 0x21                          # tier 0, row 0, column 3: gate low 1, up 2
    raw[half] = 0b1000                     # its top bit for gate
    raw[start[1] + 1] = 0x50               # tier 1, row 0, column 3: gate 5
    raw[start[1] + half // 2] = 0b11000000         # up, low bits 3
    raw[start[1] + half * 3 // 4] = 0b1000         # up, top bit
    raw[start[2] + 1] = 0xB0               # tier 2, column 3: 1011 is gate low 3 and up 2
    raw[start[2] + half // 2] = 0b1000     # gate, top bit
    raw[start[3] + 3] = 0b10100100         # tier 3, column 3: gate 4, up 5
    numbers = sn_lm.slow(planes, [0]).numbers[0]
    assert numbers[[0, 512, 1024, 1536], 3].tolist() == [17, 32 + 5, 48 + 7, 4]
    assert numbers[[2048, 2560, 3072, 3584], 3].tolist() == [32 + 2, 48 + 7, 56 + 2, 48 + 5]
    assert identify(_stored(planes)).card.name == "sn_lm"


def test_sn_lm_down_by_hand() -> None:
    """Tiers stand side by side in the inputs, each with its own scale."""
    planes = _sn_lm(True, [1024, 512, 512], [5, 4, 3])
    raw, rows = planes["weight"][0], 512
    raw[512 + 1] = 0x70                                # row 1 of tier 0, column 3: low 7
    raw[rows * 512 + 128] = 0b1000                     # its top bit
    second = rows * (512 + 128)
    raw[second + 256 + 1] = 0x90                       # row 1 of tier 1, column 3
    third = second + rows * 256
    raw[third + 128], raw[third + rows * 128 + 64] = 0b10000000, 0b1000    # row 1 of tier 2, column 3
    planes["weight_scale"][0, :, 1] = torch.tensor([1.0, 2.0, 4.0])
    read = sn_lm.slow(planes, [0])
    assert read.numbers[0, 1, [3, 1027, 1539]].tolist() == [23, 32 + 9, 48 + 6]
    assert read.scale[0, 1].tolist() == [1.0, 1.0, 2.0, 4.0]
    assert read.weight().shape == (1, 512, 2048)
    assert identify(_stored(planes)).card.name == "sn_lm"


def test_sn_lm_refuses_a_marker_that_does_not_add_up() -> None:
    """The byte count follows from widths and bits."""
    planes = _sn_lm(True, [1024, 512, 512], [5, 4, 3])
    planes["weight"] = planes["weight"][:, :-1]
    with pytest.raises(FormatRefusalError, match="bank"):
        sn_lm.matches(_stored(planes))


# SN-QTIP

def _sn_qtip(role: str, widths: list[int], rates: list[float]) -> dict[str, torch.Tensor]:
    marker: dict = {"format": "sn_qtip_l12", "L": 12, "block_size": 256, "tail_biting": True, "convrot": True,
                    "convrot_groupsize": 256, "num_experts": 1, "tier_widths": widths, "f_active": sum(widths),
                    "role": role, "k_dim" if role == "gate_up" else "n_dim": 512}
    at = 0
    for part in ("gate", "up") if role == "gate_up" else ("down",):
        marker[f"tier_rates_{part}"], marker[f"tier_offsets_{part}"], marker[f"row_bytes_{part}"] = rates, [], []
        for width, rate in zip(widths, rates, strict=True):
            inner, rows = (512, width) if role == "gate_up" else (width, 512)
            marker[f"tier_offsets_{part}"].append(at)
            marker[f"row_bytes_{part}"].append(int(inner * rate / 8))
            at += int(inner * rate / 8) * rows
    marker["bytes_per_expert"] = at
    scale = torch.ones(1, 2 * sum(widths)) if role == "gate_up" else torch.ones(1, len(widths), 512)
    generator = torch.Generator().manual_seed(3)
    return {"weight": _random_bytes(1, at), "weight_scale": scale, "comfy_quant": _marker(**marker),
            "weight_lut_v1": torch.randint(-127, 128, (4096,), dtype=torch.int8, generator=generator),
            "weight_lut_v2": torch.randint(-127, 128, (4096, 2), dtype=torch.int8, generator=generator)}


def test_sn_qtip_window_by_hand() -> None:
    """Rate 2, only bit 0 set. Window t starts at 2 t - 10, so bit 0 has weight 2^(10 - 2 t) up to t = 5."""
    table = torch.zeros(4096, dtype=torch.int8)
    for step in range(6):
        table[1 << 10 - 2 * step] = step + 1
    raw = torch.zeros(64, dtype=torch.uint8)
    raw[0] = 1
    seen = sn_qtip.blocks(raw, 2.0, table, torch.zeros(4096, 2, dtype=torch.int8))
    assert seen.tolist() == [1, 2, 3, 4, 5, 6] + [0] * 250


@pytest.mark.parametrize("rate", [1.5, 2.0, 2.5, 3.0, 3.5])
def test_sn_qtip_block_by_big_numbers(rate: float) -> None:
    """A block as one whole Python number, turned round for each step."""
    planes, size = _sn_qtip("down", [512], [rate]), int(256 * rate)
    raw = _random_bytes(size // 8)
    circle, whole = int.from_bytes(bytes(raw.tolist()), "little"), float(rate).is_integer()
    step, expected = int(rate if whole else 2 * rate), []
    for t in range(size // step):
        start = ((t + 1) * step - 12) % size
        window = ((circle >> start) | (circle << size - start)) & 4095
        entry = planes["weight_lut_v1" if whole else "weight_lut_v2"][window]
        expected += entry.reshape(-1).tolist()
    assert sn_qtip.blocks(raw, rate, planes["weight_lut_v1"], planes["weight_lut_v2"]).tolist() == expected


def test_sn_qtip_tiers_and_scales() -> None:
    """Each tier is read at its offset, and down keeps one scale for each tier."""
    planes = _sn_qtip("down", [1024, 512], [3.0, 2.5])
    planes["weight_scale"][0, :, 1] = torch.tensor([1.0, 2.0])
    read, offset = sn_qtip.slow(planes, [0]), 384 * 512
    second = sn_qtip.blocks(planes["weight"][0, offset + 160:offset + 320], 2.5, planes["weight_lut_v1"],
                            planes["weight_lut_v2"])
    assert torch.equal(read.numbers[0, 1, 1024:], second)
    assert read.scale[0, 1].tolist() == [1.0, 1.0, 2.0]
    gate_up = _sn_qtip("gate_up", [1024, 512], [3.0, 2.5])
    assert sn_qtip.slow(gate_up, [0]).numbers.shape == (1, 3072, 512)
    assert {identify(_stored(p)).card.name for p in (planes, gate_up)} == {"sn_qtip"}
    other = {**planes, "weight_lut_v1": planes["weight_lut_v1"][:2048]}
    with pytest.raises(FormatRefusalError, match="lut_v1"):
        sn_qtip.matches(_stored(other))


# Nested trellis

def _nested(level: str, down: bool) -> dict[str, torch.Tensor]:
    generator, rows = torch.Generator().manual_seed(5), 512 if down else 4096
    planes = {f"scale_{level}bit": torch.ones(1, rows)}
    if level == "4":
        planes |= {"codes_2bit": _random_bytes(1, 786432), "codes_4bit": _random_bytes(1, 786432).flip(1),
                   "table_4bit": torch.randint(-3300, 3300, (2, 4096), dtype=torch.int16, generator=generator),
                   "mix_4bit": _random_bytes(1, rows)}
    else:
        planes |= {f"codes_{level}bit": _random_bytes(1, 393216 * int(level)),
                   f"table_{level}bit": torch.randint(-127, 128, (4096,), dtype=torch.int8, generator=generator)}
    return planes


def _nested_window(raw: bytes, start: int, columns: int, bits: int, row: int, column: int) -> int:
    """The last 12 bits of the column down to the row, as a text of bits."""
    stream = ""
    for strip in range(row // 512 * 32, row // 16 + 1):
        for word in range(bits):
            at = start + 2 * ((strip * columns + column) * bits + word)
            stream += f"{int.from_bytes(raw[at:at + 2], 'little'):016b}"
    return int(("0" * 12 + stream[:(row % 512 + 1) * bits])[-12:], 2)


@pytest.mark.parametrize("down", [False, True])
@pytest.mark.parametrize("level", ["1", "2", "4"])
def test_nested_by_walking(level: str, down: bool) -> None:
    """Corners, the first rows after a restart and random places."""
    planes, chance = _nested(level, down), random.Random(1)  # noqa: S311
    rows, columns = (512, 2048) if down else (4096, 512)
    numbers, bits = nested_trellis.slow(planes, [0]).numbers[0], 1 if level == "1" else 2
    start = 4096 * 512 * bits // 8 if down else 0
    places = [(0, 0), (15, 1), (16, 1), (rows - 1, columns - 1), (rows - 512, 3), (rows - 510, 3)]
    places += [(chance.randrange(rows), chance.randrange(columns)) for _ in range(40)]
    raw = {name: bytes(planes[name][0].tolist()) for name in planes if name.startswith("codes")}
    for row, column in places:
        seen = {name: _nested_window(data, start, columns, bits, row, column) for name, data in raw.items()}
        if level == "4":
            base = int(planes["table_4bit"][0][seen["codes_2bit"]])
            extra = int(planes["table_4bit"][1][seen["codes_4bit"]])
            expected = max(-127, min(127, (base * 128 + extra * int(planes["mix_4bit"][0, row]) + 4096) // 8192))
        else:
            expected = int(planes[f"table_{level}bit"][seen[f"codes_{level}bit"]])
        assert int(numbers[row, column]) == expected, (row, column)


def test_nested_needs_its_level_and_its_rule_text() -> None:
    """No quiet step down to fewer bits, and no reading of a file with another rule."""
    planes = _nested("4", True)
    del planes["codes_4bit"]
    with pytest.raises(FormatRefusalError, match="codes_4bit"):
        nested_trellis.slow(planes, [0])
    with pytest.raises(ValueError, match="one level"):
        nested_trellis.slow({**_nested("1", True), **_nested("2", True)}, [0])
    scales = {"scale_1bit": torch.ones(4096, 512)}
    assert not nested_trellis.matches(_stored(scales))
    with pytest.raises(FormatRefusalError, match="rule text"):
        nested_trellis.matches(_stored(scales, {"decode_1bit": "something else"}))
    assert all(len(text) == hashlib.sha256().digest_size * 2 for texts in nested_trellis.RULES.values() for text in texts)


# FITQ

def test_fitq_keys_by_hand() -> None:
    """Window 1 returns the keys themselves. A4B0A0D3 is D3 A0 B0 A4 from the lowest byte, CA260199 is 99 01 26 CA."""
    one = torch.ones(1, dtype=torch.int64)
    assert fitq.coarse_values(one, "Q3").tolist() == [[13 + 3 + 9, 10 + 0 + 1, 11 + 0 + 6, 10 + 4 + 10]]
    assert fitq.coarse_values(one, "Q4").tolist() == [[16 + 18, 10 + 1, 11 + 8, 14 + 22]]
    assert fitq.coarse_values(one, "Q2").tolist() == [[16, 10, 11, 14, 18, 1, 8, 22]]
    assert fitq.coarse_values(one, "U4").tolist() == [[3, 0, 0, 4, 13, 10, 11, 10]]
    # D3 is 11 01 00 11: pairs 3 0 1 3 from below. A0 gives 0 0 2 2, B0 gives 0 0 3 2, A4 gives 0 1 2 2.
    assert fitq.coarse_values(one, "linear").tolist() == [[3, 0, 0, 0, 0, 0, 0, 1, 1, 2, 3, 2, 3, 2, 2, 2]]
    assert fitq.coarse_values(one, "ternary").tolist() == [[2, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 1, 2, 1, 1, 1]]


def _tile(words: list[int], name: str) -> list[int]:
    """One tile by whole numbers, the fine bits found by the sentence of the format text."""
    code, out = fitq.CODES[name], []
    text = "".join(f"{w:032b}" for w in words[:code.coarse_words])
    fine = words[code.coarse_words:]
    for t in range(256 // code.values):
        end = (t + 1) * code.step
        window = int((text + text)[len(text) + end - code.window:len(text) + end], 2)
        a, b = (window * key[t % 4] % 2**32 for key in (fitq.K0, fitq.K1))
        for v in range(code.values):
            low, high = (a >> 8 * (v % 4)) % 256, (b >> 8 * (v % 4)) % 256
            second = high if v >= 4 else low
            value = {"linear": low // 4**(v // 4) % 4, "ternary": (0, 1, 1, 2)[low // 4**(v // 4) % 4],
                     "U4": low // 16**(v // 4) % 16, "Q2": second % 16 + second // 16,
                     "Q3": low % 16 + low // 16 + high % 16,
                     "Q4": low % 16 + low // 16 + high % 16 + high // 16}[code.family]
            extra = 0
            if code.fine == 3:
                u0, u1, u2 = ((fine[t // 8 * 3 + n] >> 8 * v) % 256 for n in range(3))
                s = t % 8
                extra = ((u0, u1, u2)[s // 2] >> 3 * (s % 2)) % 8 if s < 6 else (
                    u0 // 64 + 4 * (u1 // 64 % 2) if s == 6 else u1 // 128 + 2 * (u2 // 64))
            elif code.fine:
                per_word = 8 // code.fine
                extra = ((fine[t // per_word] >> 8 * v) % 256 >> code.fine * (t % per_word)) % 2**code.fine
            out.append(code.coarse_factor * value + code.fine_factor * extra)
    return out


@pytest.mark.parametrize("name", list(fitq.CODES))
def test_fitq_tiles_by_whole_numbers(name: str) -> None:
    """All fifteen codes, two output blocks and three input blocks."""
    chance, words = random.Random(name), fitq.CODES[name].words  # noqa: S311
    tiles = [[[chance.randrange(2**32) for _ in range(words)] for _ in range(3)] for _ in range(2)]
    signed = torch.tensor(tiles, dtype=torch.int64).flatten(1)[None].to(torch.int32)
    q = fitq.decode_tiles(signed, name)[0]
    assert q.shape == (32, 48)
    for out in range(2):
        for column in range(3):
            block = q[16 * out:16 * out + 16, 16 * column:16 * column + 16]
            assert block.flatten().tolist() == _tile(tiles[out][column], name)
    assert words * 32 / 256 == float(name[2:].replace("p", "."))


def test_fitq_signs_scale_and_turn() -> None:
    """All words zero give q 0, so each row is one number before the turn: minus centre x unit x scale."""
    sign = torch.zeros(16, dtype=torch.int32)
    sign[0] = 0b10
    planes = {"streams": torch.zeros(1, 1, 32 * 16, dtype=torch.int32), "s_row": torch.full((1, 16), 2.0),
              "sign_in": sign, "comfy_quant": _marker(format="fitq2", code="fq2", unit=0.125, rot_in=512, rot_out=1,
                                                      version="2.0")}
    read = fitq.slow(planes, [0])
    assert read.numbers.dtype == torch.int8
    assert int(read.numbers[0, 0, 0]) == -45
    assert float(read.turned()[0, 0, 0]) == -22.5 * 0.125 * 2
    expected = turn(torch.full((1, 512), -5.625), "sylvester", 512)
    expected[0, 1] *= -1
    assert torch.allclose(read.weight()[0, :1], expected)
    assert identify(_stored(planes)).card.name == "fitq"
    planes["comfy_quant"] = _marker(format="fitq2", code="fq2p5", unit=0.125, rot_in=512, rot_out=1, version="2.0")
    with pytest.raises(FormatRefusalError, match="streams"):
        fitq.matches(_stored(planes))


def test_fitq_wide_codes_do_not_wrap() -> None:
    """Twice the value of fq5 reaches 229, so it must not land in INT8."""
    words = torch.zeros(1, 1, 32 * 40, dtype=torch.int32)
    read = fitq.land(words, "fq5", 1.0, torch.ones(1, 16), torch.zeros(1, 16, dtype=torch.int32))
    assert read.numbers.dtype == torch.float32
    assert float(read.turned()[0, 0, 0]) == -114.5


def test_fitq_per_expert_slots() -> None:
    """The place of an expert is the count of earlier experts with its code, and its signs are those of its head."""
    code = torch.zeros(4096, dtype=torch.uint8)
    code[[3, 700, 900]] = 2
    assert fitq.slot_of(code, 900) == ("fq2", 2)
    assert fitq.slot_of(code, 901) == ("fq1", 898)
    sign = torch.zeros(16, 16, dtype=torch.int32)
    sign[3, 0] = 1
    planes = {"code": code, "fq2": torch.zeros(3, 1, 512, dtype=torch.int32), "fq1": torch.zeros(4093, 1, 256, dtype=torch.int32),
              "s_row": torch.ones(4096, 16), "sign_in": sign}
    planes["fq2"][2] = -1
    read = fitq.slow_per_expert(planes, [900, 3])
    ones = fitq.decode_tiles(torch.full((1, 1, 512), -1, dtype=torch.int32), "fq2")
    assert torch.equal(read.numbers[0].int(), (2 * ones[0] - 45).int())
    assert read.input_factor is not None
    assert read.input_factor[:, 0].tolist() == [-1.0, 1.0]
    listed = {"format": "magi2-expert-bits-v1", "codes": json.dumps(list(fitq.PER_EXPERT))}
    assert identify(_stored(planes, listed)).card.name == "fitq_per_expert"
    with pytest.raises(FormatRefusalError, match="one slot"):
        fitq.matches_per_expert(_stored({**planes, "fq2": planes["fq2"][:2]}, listed))
    assert not fitq.matches_per_expert(dataclasses.replace(_stored(planes, listed), model=""))


def test_fitq_per_expert_counts_every_block() -> None:
    """A block that is one expert short gave no row for the last one, and a code above 7 has no name."""
    code = torch.zeros(4096, dtype=torch.uint8)
    code[[3, 700]] = 2
    planes = {"code": code, "fq2": torch.zeros(2, 1, 512, dtype=torch.int32), "fq1": torch.zeros(4094, 1, 256, dtype=torch.int32),
              "s_row": torch.ones(4096, 16), "sign_in": torch.zeros(16, 16, dtype=torch.int32)}
    assert fitq.slow_per_expert(planes, [700]).numbers.shape == (1, 16, 512)
    for value in (0, 1, 9):  # the block of fq2 holds one too many, fq2p5 has no block, no such code
        other = code.clone()
        other[700] = value
        # Expert 5 is not touched by the fault, but a rank that reads only it must stop as well.
        for experts in ([5], [700]):
            with pytest.raises(FormatRefusalError, match="as many experts of each code"):
                fitq.slow_per_expert({**planes, "code": other}, experts)


def _fitq_bank(**change: Part | None) -> Stored:
    parts = {"streams": Part("I32", (256, 32, 2048)), "s_row": Part("F32", (256, 512)), "sign_in": Part("I32", (64,)),
             **change}
    marker = {"format": "fitq2", "version": "2.0", "code": "fq2", "unit": 0.125, "rot_in": 1024, "rot_out": 1,
              "num_experts": 256}
    return Stored("bank", {name: part for name, part in parts.items() if part}, marker=marker)


@pytest.mark.parametrize("change", [
    {"s_row": Part("F32", (128, 512))}, {"s_row": Part("F16", (256, 512))}, {"streams": Part("F32", (256, 32, 2048))},
    {"streams": Part("I32", (128, 32, 2048)), "s_row": Part("F32", (128, 512))}, {"sign_in": Part("I32", (2, 64))},
    {"sign_in": None}, {"gain": Part("F32", (256,))},
    {"s_row": Part("F32", (256, 520))},
])
def test_fitq_refuses_types_counts_and_parts_that_do_not_fit(change: dict[str, Part | None]) -> None:
    """Fewer scales than experts, another type, an unknown part, and rows that leave a part of a tile."""
    assert fitq.matches(_fitq_bank())
    with pytest.raises(FormatRefusalError) as caught:
        fitq.matches(_fitq_bank(**change))
    assert caught.value.code == "damaged_weight_file"


def test_an_unknown_part_or_type_is_refused_by_the_formats_with_tiers_and_tables() -> None:
    """A part that the rule does not explain could change the result. The same bytes in another type would."""
    files = [*_swiglu(), _sn_lm(True, [1024, 512, 512], [5, 4, 3]), _sn_lm(False, [512] * 2, [[5, 4], [4, 3]]),
             _sn_qtip("down", [1024, 512], [3.0, 2.5]), _sn_qtip("gate_up", [512], [3.0])]
    for planes in files:
        good = _stored(planes)
        identify(good)
        for name, part in {"gain": Part("F32", (1,)), "weight": Part("I8", good.parts["weight"].shape),
                           "weight_scale": Part("I32", good.parts["weight_scale"].shape)}.items():
            with pytest.raises(FormatRefusalError) as caught:
                identify(dataclasses.replace(good, parts={**good.parts, name: part}))
            assert caught.value.code == "damaged_weight_file"


@pytest.mark.parametrize(("level", "name"), [
    ("1", "codes_1bit"), ("2", "table_2bit"), ("4", "codes_4bit"), ("4", "table_4bit"), ("4", "mix_4bit")])
def test_nested_planes_of_another_size_or_type_are_refused(level: str, name: str) -> None:
    planes = _nested(level, True)
    for other in (planes[name][..., :-1], planes[name].to(torch.int32)):
        with pytest.raises(FormatRefusalError, match=name):
            nested_trellis.slow({**planes, name: other}, [0])
