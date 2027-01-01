"""Sizes, entries and numbers at the edge of what a format can hold, each in the smallest file that shows it."""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from dgx_monarch.engine.formats import (
    checks,
    e8p,
    entropack,
    fitq,
    int8_row,
    int8_smooth,
    level_codes,
    nested_trellis,
    packing,
    registry,
    sn_qtip,
)
from dgx_monarch.engine.formats.cards import Form
from dgx_monarch.engine.formats.number_types import to_bf16, to_int8
from dgx_monarch.engine.formats.reader import Landing, Part, Stored
from test_engine_formats_damage import FILES, marker, refused, slab, u8
from test_engine_formats_entropack import encode, made, reader_of, table, write
from test_engine_formats_windows import _sn_qtip, _stored

TOOLS = Path(__file__).resolve().parents[1] / "benchmark" / "engine" / "formats"
LARGEST = torch.finfo(torch.float32).max


# Sizes and entries

@pytest.mark.parametrize("says", [
    {"marker": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}},
    {"metadata": {"notice": "large matrices were rotated and stored in 8 bits"}},
])
def test_int8_needs_whole_turns_whoever_says_that_it_is_turned(says: dict[str, Any]) -> None:
    planes = {"weight": torch.ones(1, 2, 300, dtype=torch.int8), "weight_scale": torch.ones(1, 2)}
    refused(lambda: registry.identify(checks.as_stored(planes, **says)), "whole groups of 256", "300")
    refused(lambda: int8_row.slow(planes, [0]), "300")


def test_a_landing_refuses_a_turn_that_does_not_divide_its_axis() -> None:
    """The last check, for every format, before the turn is undone."""
    numbers, scale = torch.ones(1, 130, 300, dtype=torch.int8), torch.ones(1, 130, 1)
    refused(lambda: Landing(Form.INT8_ROW, numbers, scale, turn_in=("regular", 256)), "300 inputs")
    refused(lambda: Landing(Form.INT8_ROW, numbers, scale, turn_out=("sylvester", 128)), "130 outputs")


def test_the_text_false_does_not_turn_an_int8_matrix() -> None:
    good = FILES["int8_row"].stored()
    for flag in ("false", "true", 0, 1, None):
        refused(lambda flag=flag: registry.identify(dataclasses.replace(
            good, marker={**(good.marker or {}), "convrot": flag})), "convrot as true or false")
    for entries, turned in (({"convrot": False}, False), ({"convrot": False, "convrot_groupsize": 256}, False),
                            ({"convrot": True, "convrot_groupsize": 256}, True), ({"convrot_groupsize": 256}, True), ({}, None)):
        assert checks.turn_of_marker(Stored("x", {}, marker=entries)) is turned


def test_same_asks_for_the_json_type_too() -> None:
    assert checks.same(256, 256) and checks.same(2, 2.0) and checks.same([5, 4], (5, 4)) and checks.same({"a": [1]}, {"a": [1]})
    for found, wanted in ((1, True), (True, 1), (256.0, 256), ("256", 256), ([5.0, 4], (5, 4)), ({"a": 1}, {"a": True}),
                          ({}, {"a": 1}), (None, 0), (True, 1.0)):
        assert not checks.same(found, wanted)


@pytest.mark.parametrize("change", [
    {"s_row": Part("F32", (256, 17))},
    {"sign_in": Part("I32", (1, 15)), "fq1": Part("I32", (256, 1, 240))},
    {"sign_in": Part("I32", (1, 24)), "fq1": Part("I32", (256, 1, 384))},
])
def test_fitq_with_a_code_for_each_expert_needs_whole_tiles_and_turns(change: dict[str, Part]) -> None:
    """17 rows are a tile and a rest. 480 and 768 inputs are no whole turn of 1024."""
    good = FILES["fitq_per_expert"].stored()
    refused(lambda: registry.identify(dataclasses.replace(good, parts={**good.parts, **change})), "whole tiles")


@pytest.mark.parametrize("unit", [0, 0.0, -0.125, 1e-60, 1e39, 10**400, True, "0.125", None])
def test_fitq_refuses_a_unit_that_fp32_cannot_hold(unit: object) -> None:
    """Rounded to FP32, 1e-60 is 0 and 1e39 is infinity, and true would count as 1."""
    planes = FILES["fitq"].planes
    said = {**packing.marker_of(planes), "unit": unit}
    refused(lambda: fitq.slow({**planes, "comfy_quant": marker(**said)}, [0]), "unit above 0")


def test_whole_numbers_of_every_fitq_code_fit_their_landing() -> None:
    """The largest coarse and fine values give the largest q. Only fq5 and fq5p5 pass 127, and they land as BF16."""
    most = {"linear": 3, "ternary": 2, "U4": 15, "Q2": 30, "Q3": 45, "Q4": 60}
    for name, code in fitq.CODES.items():
        top = code.coarse_factor * most[code.family] + code.fine_factor * (2**code.fine - 1)
        twice = 1 if code.centre == int(code.centre) else 2
        assert (twice * max(top - code.centre, code.centre) > 127) == (name in ("fq5", "fq5p5"))


@pytest.mark.parametrize("rate", [1.25, 0, -2.0, 12.5, "2", True, None])
def test_sn_qtip_refuses_a_rate_without_a_table(rate: object) -> None:
    """1.25 bits would be cut to one step of 2 bits, and 1,280 weights come out of a row of 1,024."""
    planes = _sn_qtip("gate_up", [256], [1.5])
    said = packing.marker_of(planes)
    for name in ("tier_rates_gate", "tier_rates_up"):
        said[name] = [rate]
    if rate == 1.25:  # every count follows the rate
        said |= {"k_dim": 1024, "row_bytes_gate": [160], "row_bytes_up": [160], "tier_offsets_up": [256 * 160],
                 "bytes_per_expert": 512 * 160}
        planes["weight"] = u8(1, 512 * 160)
    planes["comfy_quant"] = marker(**said)
    refused(lambda: sn_qtip.slow(planes, [0]), "tier_rates_gate")
    refused(lambda: registry.identify(_stored(planes)), "tier_rates_gate")


def test_nested_planes_must_agree_on_the_experts() -> None:
    """Two scales and one code stream: expert 0 is there, and the file is still damaged."""
    planes = FILES["nested_trellis 4"].planes
    for name in ("codes_2bit", "codes_4bit", "mix_4bit", "scale_4bit"):
        refused(lambda name=name: nested_trellis.slow({**planes, name: planes[name][:1]}, [0]), "bit")
    header = Stored("bank", {"scale_2bit": Part("F32", (2, 512)), "scale_1bit": Part("F32", (3, 512))})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nested_trellis, "RULES", dict.fromkeys("124", (nested_trellis.hashlib.sha256(b"rule").hexdigest(),)))
        refused(lambda: nested_trellis.matches(dataclasses.replace(header, metadata={"decode": "rule"})), "every level")


def test_a_marker_is_one_row_of_bytes() -> None:
    """Two axes gave a TypeError, and a row of FP32 numbers was cast to bytes and accepted."""
    good = marker(format="fitq2")
    assert packing.marker_of({"comfy_quant": torch.cat([good, torch.zeros(3, dtype=torch.uint8)])}) == {"format": "fitq2"}
    for bad in (good[None], good.to(torch.float32), good.to(torch.int8), good[0]):
        refused(lambda bad=bad: packing.marker_of({"comfy_quant": bad}), "one row of bytes")
        refused(lambda bad=bad: fitq.slow({**FILES["fitq"].planes, "comfy_quant": bad}, [0]), "one row of bytes")


@pytest.mark.parametrize("text", [
    '{"convrot": false, "convrot": true}', '{"unit": NaN}', '{"unit": Infinity}', "[1]", "{", "", "\xff", "[" * 100000])
def test_json_that_says_two_things_or_nothing_is_refused(text: str) -> None:
    refused(lambda: packing.json_entries(text.encode("latin-1"), "comfy_quant", "part.safetensors"), "JSON", "part.safetensors")


def test_two_names_for_one_slab_are_refused() -> None:
    """``ep_slab_0`` and ``ep_slab_000`` are the same number, and one of them would be forgotten."""
    chunk = {"shape": [4, 64], "dtype": "bfloat16", "bytes": 500}
    entry = {"kind": "linear_entropack", "orig_shape": [4, 64], "chunks": [chunk]}
    text = {"entropack_meta": json.dumps({"a": entry})}
    good = Stored("a", {"ep_slab_000": Part("U8", (500,))}, metadata=text)
    assert entropack.matches(good)
    refused(lambda: entropack.matches(dataclasses.replace(good, parts={**good.parts, "ep_slab_0": Part("U8", (500,))})), "slabs")
    for change in ({"bytes": 500.0}, {"shape": [4.0, 64]}, {"experts": [0, True]}, {"experts": [0]}, {"experts": "01"}):
        other = {"entropack_meta": json.dumps({"a": {**entry, "chunks": [{**chunk, **change}]}})}
        refused(lambda other=other: entropack.matches(dataclasses.replace(good, metadata=other)))


# Numbers that do not fit

def test_narrowing_never_cuts_in_silence() -> None:
    """The largest FP32 number is finite and would round to infinity in BF16."""
    most = torch.finfo(torch.bfloat16).max
    assert to_bf16(torch.tensor([most, -most])).tolist() == [most, -most]
    for bad in (LARGEST, -LARGEST, float("inf"), float("nan")):
        refused(lambda bad=bad: to_bf16(torch.tensor([1.0, bad])), "BF16 can hold", "1 that")
    whole = torch.ones(1, 1, 256)
    for bad in (float("inf"), float("-inf"), float("nan")):
        refused(lambda bad=bad: to_int8(torch.cat([whole, torch.full((1, 1, 1), bad)], dim=2)), "FP32 can hold")
    landing = Landing(Form.BF16_ROW, torch.full((1, 1, 2), LARGEST), torch.ones(1, 1, 1))
    assert float(landing.weight()[0, 0, 0]) == LARGEST
    refused(landing.bf16, "BF16 can hold")


def test_a_level_that_overflows_is_no_limited_number() -> None:
    """One weight of 256 is below the 2 percent that the limit may cut, so the share does not show it."""
    planes = dict(FILES["w4a8"].planes)
    planes["weight"] = torch.zeros(1, 1, 128, dtype=torch.uint8)
    planes["weight"][0, 0, 0] = 1
    planes |= {"weight_s_rel": u8(1, 1, 16, value=0x40), "weight_s_channel": torch.ones(1, 1)}
    table = torch.ones(16)
    table[1] = LARGEST
    refused(lambda: level_codes.slow({**planes, "weight_codebook": table}, [0], 4), "FP32 can hold")
    table[1] = 300.0
    assert int(level_codes.slow({**planes, "weight_codebook": table}, [0], 4).numbers[0, 0, 0]) == 127


def test_a_table_value_that_overflows_is_refused_by_the_formats_without_rounding() -> None:
    planes = dict(FILES["e8p"].planes)
    refused(lambda: e8p.slow({**planes, "weight_codebook_e8p": torch.full((256, 8), LARGEST),
                              "weight_s_rel": u8(2, 2, 4, value=0x40)}, [0]), "finite")


def test_nested_4_bit_numbers_are_limited_only_here_and_there() -> None:
    """The rule limits to 127. Good files need that for 0.2 percent of the numbers, and a broken table for most."""
    planes = dict(FILES["nested_trellis 4"].planes)
    refused(lambda: nested_trellis.slow({**planes, "table_4bit": torch.full((2, 4096), 32767, dtype=torch.int16)}, [0]),
            "beyond 127")


def test_entropack_symbols_that_would_wrap_are_refused() -> None:
    """2^30 fits INT32. Twice the number of the last place is four times that, and came back as another number."""
    fields, scales = made(4, 64)
    good = write(fields, 64, 288, scales)
    assert reader_of(good).largest_doubled() <= entropack.MOST
    tables = [table([v[0] for v in fields])] + [table([v[1 + d] for v in fields if v[0] == h]) for d in range(8) for h in (0, 1)]
    meta = reader_of(good)._buffer("stream_meta").tolist()
    for stream, smallest in ((16, 1 << 30), (15, -(1 << 31)), (1, (1 << 31) - 1), (3, 1 << 23)):
        other = [row if n != stream else [row[0], smallest, *row[2:]] for n, row in enumerate(meta)]
        refused(lambda other=other: reader_of(write(fields, 64, 288, scales, stream_meta=other)), "doubled numbers")
    assert len(encode(fields[:32], tables)[1]) == entropack.LANES


def test_entropack_lengths_and_tile_sizes_are_checked() -> None:
    fields, scales = made(4, 64)
    meta = reader_of(write(fields, 64, 288, scales))._buffer("stream_meta").tolist()
    for one, two in ((meta[1][0] + 1, meta[2][0] - 1), (-1, 33)):
        other = [meta[0], [one, *meta[1][1:]], [two, *meta[2][1:]], *meta[3:]]
        refused(lambda other=other: reader_of(write(fields, 64, 288, scales, stream_meta=other)), "streams for 32 vectors")
    refused(lambda: reader_of(write(fields, 64, 288, scales, layout=[64, 10, -288])), "layout")


def test_entropack_never_limits_a_weight() -> None:
    """A finite scale that makes the product too large: refused as INT8 and as BF16, where it was cut to the largest number."""
    for spread in (3.0, 40.0):
        good, large = entropack.slow(slab(spread=spread), [0]), slab(scale=2e38, spread=spread)
        assert good.form is (Form.INT8_ROW if spread == 3.0 else Form.BF16_ROW)
        refused(lambda large=large: entropack.slow(large, [0]).bf16(), "can hold")
    refused(lambda: entropack.slow(slab(scale=2e38, spread=40.0), [0]), "BF16 can hold")


# What no rule explains

@pytest.mark.parametrize("name", ["fitq", "sn_lm", "sn_lm down", "sn_qtip", "sn_qtip down", "swiglu_535", "swiglu_535 down"])
def test_an_entry_of_the_marker_that_no_rule_explains_is_refused(name: str) -> None:
    """These four formats took any entry, so a name with one wrong letter was left out in silence."""
    file = FILES[name]
    said = packing.marker_of(file.planes)
    planes = {**file.planes, "comfy_quant": marker(**said, surprise=1)}
    refused(lambda: registry.identify(file.stored(planes)), "known entries only", "surprise")
    refused(lambda: registry.readers()[name.partition(" ")[0]].slow(planes, [0]), "surprise")


@pytest.mark.parametrize(("name", "entry"), [("sn_lm", "interleave_block"), ("sn_qtip", "intra_tier_interleave")])
def test_another_order_of_the_neurons_is_refused(name: str, entry: str) -> None:
    file = FILES[name]
    said = packing.marker_of(file.planes)
    for step, good in ((256, True), (128, False), (256.0, False), (None, False)):
        stored = file.stored({**file.planes, "comfy_quant": marker(**said, **{entry: step})})
        if good:
            assert registry.identify(stored).card.name == name
        else:
            refused(lambda stored=stored: registry.identify(stored), f"{entry} 256")


@pytest.mark.parametrize("name", ["fp8_row", "int8_smooth", "mxfp4_words", "nvfp4_parts", "mxfp4_turn32", "nvfp4_turn32",
                                  "int4_zero_point", "int4_smooth", "exl3", "entropack", "fitq_per_expert", "nested_trellis 1"])
def test_a_marker_beside_a_format_without_one_is_refused(name: str) -> None:
    """It speaks of another format, and was not looked at."""
    planes = {**FILES[name].planes, "comfy_quant": marker(format="foreign")}
    refused(lambda: registry.readers()[name.partition(" ")[0]].slow(planes, [0]))


def test_the_marker_beside_the_planes_is_asked_too() -> None:
    """The reader with the turn got a marker that says that there is no turn, and turned."""
    planes = dict(FILES["int8_row"].planes)
    said = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256, "num_experts": 4096}
    good = int8_row.slow(planes, [0])
    assert torch.equal(int8_row.slow({**planes, "comfy_quant": marker(**said)}, [0]).weight(), good.weight())
    for change in ({"convrot": False}, {"num_experts": 1}, {"format": "nvfp4"}):
        refused(lambda change=change: int8_row.slow({**planes, "comfy_quant": marker(**{**said, **change})}, [0]))


def test_a_plane_that_the_reader_does_not_know_is_refused() -> None:
    for name in ("entropack", "nested_trellis 1", "nested_trellis 4"):
        step = registry.readers()[name.partition(" ")[0]].slow
        refused(lambda name=name, step=step: step({**FILES[name].planes, "bias": torch.ones(2)}, [0]), "the parts", "bias")


@pytest.mark.parametrize("shape", [None, 7, "12", {1: 2}])
def test_a_shape_that_is_no_list_is_refused(shape: Any) -> None:
    """The header of a file is JSON, so anything can stand there."""
    entry = SimpleNamespace(dtype="BF16", shape=shape)
    refused(lambda: Stored.collect("a", {"a.weight": entry}, file="part.safetensors"), "a.weight", "part.safetensors")
    refused(lambda: int8_smooth.gather("a", {"a.W_up": entry}, "up"), "whole numbers")


def test_an_input_factor_of_0_is_refused() -> None:
    """It would undo a smoothing by clearing the input, as in the two other formats with such a factor."""
    planes = dict(FILES["int8_smooth"].planes)
    planes["inverse_smooth"] = planes["inverse_smooth"].clone()
    planes["inverse_smooth"][0, 3] = 0
    refused(lambda: int8_smooth.slow(planes, [0]), "other than 0", "1 of 0")


def test_entropack_with_two_entries_or_two_buffers_of_one_name_is_refused() -> None:
    chunk = {"shape": [4, 64], "dtype": "bfloat16", "bytes": 500}
    entry = {"kind": "linear_entropack", "orig_shape": [4, 64], "chunks": [chunk]}
    stored = Stored("a", {"ep_slab_000": Part("U8", (500,))})
    for names, good in ((("a",), True), (("a.weight",), True), (("a", "a.weight"), False), (("b",), False)):
        text = {"entropack_meta": json.dumps(dict.fromkeys(names, entry))}
        if good:
            assert entropack.matches(dataclasses.replace(stored, metadata=text))
        else:
            refused(lambda text=text: entropack.matches(dataclasses.replace(stored, metadata=text)), "one entry")
    raw = write(*made(4, 64)[:1], 64, 288, made(4, 64)[1])
    length = int.from_bytes(raw[:8], "little")
    said = json.loads(raw[8:8 + length])
    for key in ("buffer_names", "buffer_shapes", "buffer_dtypes"):
        said[key].append(said[key][-1])
    text = json.dumps(said).encode()
    head = len(text).to_bytes(8, "little") + text
    body = raw[math.ceil((8 + length) / 16) * 16:]
    refused(lambda: reader_of(head + bytes(-len(head) % 16) + body), "the buffers")


# The proof scripts

@pytest.fixture()
def tool(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    monkeypatch.syspath_prepend(str(TOOLS))
    before = set(sys.modules)
    yield importlib.import_module
    for name in {path.stem for path in TOOLS.glob("*.py")} - before:
        sys.modules.pop(name, None)


@pytest.mark.parametrize("spread", [3.0, 40.0])
def test_the_entropack_proof_starts_from_what_the_reader_returns(tool: Any, spread: float) -> None:
    """Both landings of the reader are taken as they are, and a landing with another number, scale or rounding stops it."""
    prove: ModuleType = tool("prove_coded")
    fields, scales = made(4, 64, spread)
    landing = reader_of(write(fields, 64, 288, scales)).landing(4, [0])
    nine = torch.tensor(fields)
    rivals = prove.lattice_rivals(nine, scales, landing, 2)
    assert "rule" not in rivals and {"parity left out", "scales of the next row", "numbers one higher"} <= set(rivals)
    numbers = landing.numbers.clone()
    numbers[0, 0, 0] += 2
    spoiled = [dataclasses.replace(landing, numbers=numbers), dataclasses.replace(landing, scale=landing.scale * 1.01)]
    if landing.form is Form.BF16_ROW:  # left in FP32: the rounding of the reader is missing
        exact = entropack.doubled(nine).reshape(1, 4, 64).float() / 2 * scales[None, :, None]
        spoiled.append(dataclasses.replace(landing, numbers=exact))
    for other in spoiled:
        with pytest.raises(ValueError, match="other numbers than the reader"):
            prove.lattice_rivals(nine, scales, other, 2)


@pytest.mark.parametrize("name", ["fitq", "fitq_per_expert"])
def test_the_fitq_proof_asks_the_reader_itself(tool: Any, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    prove: ModuleType = tool("prove_fitq")
    file, asked = FILES[name], []
    planes = {**file.planes}
    if name == "fitq_per_expert":  # one expert with its slot and the signs of its head
        planes = {part: plane[:1] for part, plane in planes.items()}
    slow = fitq.slow if name == "fitq" else fitq.slow_per_expert
    monkeypatch.setattr(fitq, slow.__name__, lambda *given: asked.append(1) or slow(*given))
    streams, code = ("streams", "fq2") if name == "fitq" else ("fq1", "fq1")
    case = prove.Case("made up", code, planes, streams, "sign_in")
    read = case.readings()
    assert len(asked) == len(read) == 5 and torch.equal(read["rule"].weight(), slow(planes, [0]).weight())
