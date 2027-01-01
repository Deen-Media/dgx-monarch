"""Damaged files of every format: each plane and each entry is spoiled in turn, and the answer is always a refusal.

One small good file of each reader stands in ``FILES``. A new reader needs a
line there, or the first test fails.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from typing import Any

import pytest
import torch

from dgx_monarch.engine.formats import checks, level_codes, mxfp4_words, nvfp4, qtip_rows, registry, turn32
from dgx_monarch.engine.formats.fitq import PER_EXPERT
from dgx_monarch.engine.formats.reader import Landing, Reader, Stored
from dgx_monarch.engine.formats.refusals import FormatRefusalError
from test_engine_formats_entropack import made, write
from test_engine_formats_windows import _sn_lm, _sn_qtip, _swiglu

Planes = dict[str, torch.Tensor]
TURNED = {"convrot": True, "convrot_groupsize": 256}


def u8(*shape: int, value: int = 0x38) -> torch.Tensor:
    return torch.full(shape, value, dtype=torch.uint8)


def ones(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.ones(shape, dtype=dtype)


@dataclasses.dataclass(frozen=True)
class File:
    """The planes of two experts, and what the file says beside them."""

    planes: Planes
    says: dict[str, Any] = dataclasses.field(default_factory=dict)
    fp8: tuple[str, ...] = ()
    experts: int = 2
    # Axes that this format leaves free, so that one place less is another good matrix.
    free: tuple[tuple[str, int], ...] = ()

    def stored(self, planes: Planes | None = None, **says: Any) -> Stored:
        planes = self.planes if planes is None else planes
        said = {**self.says, **says}
        if "comfy_quant" in planes and "marker" not in said:
            said["marker"] = json.loads(bytes(planes["comfy_quant"].tolist()))
        return dataclasses.replace(checks.as_stored(planes, self.fp8, **said), name="bank", file="part.safetensors")


def marker(**entries: Any) -> torch.Tensor:
    return torch.tensor(list(json.dumps(entries).encode()), dtype=torch.uint8)


def twice(planes: Planes, *shared: str) -> Planes:
    """Two equal experts from one. ``shared`` planes serve the whole bank."""
    out = {name: plane if name in shared or name == "comfy_quant" else torch.cat([plane, plane])
           for name, plane in planes.items()}
    said = json.loads(bytes(planes["comfy_quant"].tolist()))
    return {**out, "comfy_quant": marker(**{**said, "num_experts": 2})}


def packed(bits: int) -> File:
    planes = {"weight": u8(2, 2, 32 * bits, value=0x11), "weight_s_rel": u8(2, 2, 16), "weight_s_channel": ones(2, 2)}
    if bits < 5:
        planes["weight_codebook"] = ones(2**bits)
    says = {"format": level_codes.MARKS[bits], "group_size": 16, **TURNED, "num_experts": 2}
    return File(planes, {"marker": says}, ("weight_s_rel",))


def rows(name: str) -> File:
    return File({"weight": u8(2, 2, 16 * qtip_rows.SYMBOL[name]), "weight_codebook_qtip": ones(1024, 2),
                 "weight_s_rel": u8(2, 2, 4), "weight_s_channel": ones(2, 2)},
                {"marker": {"format": qtip_rows.MARKS[name], **qtip_rows._says(name), **TURNED, "num_experts": 2}},
                ("weight_s_rel",))


def small(form: str, block: int) -> dict[str, Any]:
    return {"model": "made", "manifest": {"format": f"made-{form}", **turn32.SAYS, "block_size": block}}


def nested(level: str) -> Planes:
    planes = {f"scale_{level}bit": ones(2, 512)}
    if level == "4":
        return {**planes, "codes_2bit": u8(2, 786432), "codes_4bit": u8(2, 786432), "mix_4bit": u8(2, 512),
                "table_4bit": ones(2, 4096, dtype=torch.int16)}
    return {**planes, f"codes_{level}bit": u8(2, 393216 * int(level)), f"table_{level}bit": ones(4096, dtype=torch.int8)}


def slab(scale: float = 1.0, spread: float = 3.0) -> Planes:
    fields, scales = made(4, 64, spread)
    raw = torch.frombuffer(bytearray(write(fields, 64, 288, scales * scale)), dtype=torch.uint8)
    return {"ep_slab": raw, "orig_shape": torch.tensor([2, 2, 64])}


NV = {"weight": u8(2, 128, 32), "weight_scale": u8(2, 128, 4), "weight_scale_2": ones(2)}
FILES = {
    "bf16": File({"weight": ones(2, 4, 8, dtype=torch.bfloat16)}, free=(("weight", 0), ("weight", 1), ("weight", 2))),
    "fp8_row": File({"weight": u8(2, 4, 8), "weight_scale": ones(2, 4, 1)}, fp8=("weight",), free=(("weight", 2),)),
    "int8_row": File({"weight": ones(2, 2, 256, dtype=torch.int8), "weight_scale": ones(2, 2)},
                     {"marker": {"format": "int8_tensorwise", **TURNED, "num_experts": 2}}),
    "int8_row_unturned": File({"weight": ones(2, 2, 8, dtype=torch.int8), "weight_scale": ones(2, 2)},
                              {"marker": {"format": "int8_tensorwise", "convrot": False, "num_experts": 2}},
                              free=(("weight", 2),)),
    "int8_smooth": File({"qweight": ones(2, 8, 4, dtype=torch.int8), "weight_scale": ones(2, 4), "inverse_smooth": ones(2, 8)}),
    "int4_row": File({"weight": ones(2, 2, 128, dtype=torch.int8), "weight_scale": ones(2, 2)},
                     {"marker": {"format": "convrot_w4a4", **TURNED, "num_experts": 2}}),
    **{f"w{bits}a8": packed(bits) for bits in level_codes.MARKS},
    "nvfp4_tiled": File(NV, {"marker": {"format": "nvfp4", "num_experts": 2}}, ("weight_scale",)),
    "nvfp4_plain": File(NV, {"marker": {"format": "nvfp4", "group_size": 16, "num_experts": 2},
                             "metadata": {nvfp4.LAYOUT: nvfp4.PLAIN_LAYOUT}}, ("weight_scale",)),
    "nvfp4_parts": File({"qweight": u8(2, 128, 32), "scales_swizzled": u8(2, 512)}, {"metadata": nvfp4.PARTS_SAY}),
    "mxfp4_words": File({"weight": ones(2, 2, 4, dtype=torch.uint32), "scales": u8(2, 2, 1, value=127)},
                        {"metadata": mxfp4_words.SAYS}),
    "mxfp4_turn32": File({"qw": u8(2, 64, 1), "sw": u8(2, 1, 2, 2, value=127)}, small(turn32.MX_FORMAT, 32)),
    "nvfp4_turn32": File({"q": u8(2, 64, 16), "scale": u8(2, 64, 2), "global_scale": ones(2),
                          "inv": ones(1, 32, dtype=torch.bfloat16)}, small(turn32.NV_FORMAT, 16)),
    # As the reader gets them, which is with the experts cut out of their heads.
    "int4_zero_point": File({"weight_q": u8(2, 256, 32), "weight_s": ones(2, 1, 256, dtype=torch.bfloat16),
                             "weight_z": u8(2, 1, 256, value=8)}),
    "int4_smooth": File({"q": u8(2, 1, 4, 32), "scale": ones(2, 1, 4, dtype=torch.bfloat16),
                         "inv": ones(2, 64, dtype=torch.bfloat16)},
                        {"model": "made", "manifest": {"format": "made-int4.s4-g64-v1", "rank": 0, "smooth": True}}),
    "e8p": File({"weight_idx": u8(2, 2, 32), "weight_signs": u8(2, 2, 32), "weight_codebook_e8p": ones(256, 8),
                 "weight_s_rel": u8(2, 2, 4), "weight_s_channel": ones(2, 2)},
                {"marker": {"format": "quip_e8p_2bit", "group_size": 64, **TURNED, "num_experts": 2}}, ("weight_s_rel",)),
    **{name: rows(name) for name in qtip_rows.SYMBOL},
    "exl3": File({"trellis": ones(2, 8, 8, 32, dtype=torch.int16), "suh": ones(2, 128, dtype=torch.float16),
                  "svh": ones(2, 128, dtype=torch.float16)}),
    "entropack": File(slab()),
    "swiglu_535": File(twice(_swiglu()[0], "weight_lut5", "weight_lut3")),
    "swiglu_535 down": File(twice(_swiglu()[1], "weight_lut5")),
    "sn_lm": File(twice(_sn_lm(False, [256, 256], [[5, 4], [3, 2]]), "weight_luts")),
    "sn_lm down": File(twice(_sn_lm(True, [512, 512], [5, 3]), "weight_luts")),
    "sn_qtip": File(twice(_sn_qtip("gate_up", [256, 256], [3.0, 2.5]), "weight_lut_v1", "weight_lut_v2")),
    "sn_qtip down": File(twice(_sn_qtip("down", [512, 512], [2.0, 1.5]), "weight_lut_v1", "weight_lut_v2")),
    "fitq": File({"streams": torch.zeros(2, 1, 512, dtype=torch.int32), "s_row": ones(2, 16),
                  "sign_in": torch.zeros(16, dtype=torch.int32),
                  "comfy_quant": marker(format="fitq2", version="2.0", code="fq2", unit=0.125, rot_in=512, rot_out=1,
                                        num_experts=2, in_features=512, out_features=16)}),
    "fitq_per_expert": File({"code": u8(256, value=0), "fq1": torch.zeros(256, 1, 256, dtype=torch.int32),
                             "s_row": ones(256, 16), "sign_in": torch.zeros(1, 16, dtype=torch.int32)},
                            {"model": "made", "metadata": {"format": "made-expert-bits-v1", "codes": json.dumps(PER_EXPERT)}},
                            experts=256),
    **{f"nested_trellis {level}": File(nested(level)) for level in ("1", "2", "4")},
}
# Files whose header holds more than the planes that the reader takes, so the registry has its own tests for them.
OTHER_HEADER = ("int4_zero_point", "entropack", "nested_trellis")


def reader(name: str) -> Reader:
    return registry.readers()[name.partition(" ")[0]]


def refused(step: Callable[[], object], *words: str) -> None:
    with pytest.raises(FormatRefusalError) as caught:
        step()
    assert caught.value.code == "damaged_weight_file"
    for word in words:
        assert word in str(caught.value)


def test_every_reader_has_a_good_file_here() -> None:
    assert {name.partition(" ")[0] for name in FILES} == set(registry.readers())


@pytest.mark.parametrize("name", FILES)
def test_the_good_file_is_read(name: str) -> None:
    file = FILES[name]
    if not name.startswith(OTHER_HEADER):
        assert registry.identify(file.stored(), unproven=True) is reader(name)
    landing = reader(name).slow(file.planes, [1, 0])
    assert len(landing.weight()) == 2 and bool(landing.bf16().isfinite().all())


@pytest.mark.parametrize("name", FILES)
def test_an_expert_without_a_place_is_refused(name: str) -> None:
    """Python counts -1 from the end, which is another expert."""
    for expert in (-1, FILES[name].experts):
        refused(lambda expert=expert: reader(name).slow(FILES[name].planes, [0, expert]))


@pytest.mark.parametrize("name", FILES)
def test_a_plane_that_is_spoiled_is_refused(name: str) -> None:
    """Left out, in another type, one place short on each axis, with one axis more, and as a single number."""
    file = FILES[name]
    for part, plane in file.planes.items():
        less = {f"{part} short on axis {axis}": plane.narrow(axis, 0, size - (32 if part == "ep_slab" else 1))
                for axis, size in enumerate(plane.shape) if (part, axis) not in file.free}
        for what, other in {**less, f"{part} with one axis more": plane[None], f"{part} as a number": plane.flatten()[0],
                            f"{part} as FP64": plane.to(torch.float64), f"{part} as I64": plane.to(torch.int64),
                            f"{part} left out": None}.items():
            if what in ("orig_shape as I64", "inv left out", "comfy_quant left out"):
                continue  # the type it has, and two parts that a good file of another kind does not have
            planes = {key: value for key, value in {**file.planes, part: other}.items() if value is not None}
            with pytest.raises(FormatRefusalError) as caught:
                raise AssertionError(f"{what} was read: {reader(name).slow(planes, [0])}")
            assert caught.value.code == "damaged_weight_file", what


def other_values(value: object) -> list[object]:
    """What a broken writer puts in place of a value: another type, another size, nothing."""
    out: list[object] = [None, "false", "", [], {}, [value], -1, 0.5, 10**400]
    if isinstance(value, bool):
        return [*out, str(value).lower(), int(value)]
    if isinstance(value, int):
        return [*out, str(value), value + 1, float(value), value == 1]
    if isinstance(value, list):
        first = value[0]
        return [*out, first, value[1:], [*value, first], [str(first), *value[1:]], [True, *value[1:]]]
    return out


# The rule explains these, but no weight depends on them.
WITHOUT_EFFECT = ("format",)


@pytest.mark.parametrize("name", [name for name in FILES if not name.startswith(OTHER_HEADER)])
def test_an_entry_of_another_type_or_size_is_refused(name: str) -> None:
    """The text "false" is true in Python, true is 1, and 256.0 is 256. None of them is what the rule says."""
    file = FILES[name]
    good = file.stored()
    for where in ("marker", "manifest"):
        entries = dict(getattr(good, where) or {})
        for key, value in entries.items():
            if key in WITHOUT_EFFECT:
                continue
            for other in other_values(value):
                if key == "unit" and other == 0.5:
                    continue
                if type(value) is float and type(other) is int and other == value:
                    continue  # JSON may write 2 for 2.0
                changed = dataclasses.replace(good, **{where: {**entries, key: other}})
                with pytest.raises(FormatRefusalError) as caught:
                    raise AssertionError(f"{key} = {other!r} was read as {registry.identify(changed, unproven=True)}")
                # Without the one entry that tells two formats apart, the file is unclear.
                known = {"damaged_weight_file", *(["unclear_weight_format"] if name == "nvfp4_plain" else [])}
                assert caught.value.code in known, (key, other)


@pytest.mark.parametrize("name", FILES)
def test_a_size_of_another_type_in_the_header_is_refused(name: str) -> None:
    good = FILES[name].stored()
    for part, (dtype, shape) in good.parts.items():
        for size in (1.0, True, -1, "1", None):
            refused(lambda part=part, dtype=dtype, shape=shape, size=size: dataclasses.replace(
                good, parts={**good.parts, part: type(good.parts[part])(dtype, (size, *shape[1:]))}), part)


def test_what_a_reader_cannot_take_apart_is_damage_and_no_crash() -> None:
    """The last net, for a fault that no check of a format names."""
    def broken(*_: object) -> Landing:
        return {}["nothing"]
    bad = dataclasses.replace(registry.readers()["bf16"], matches=broken, slow=broken)
    refused(lambda: bad.matches(FILES["bf16"].stored()), "bank", "part.safetensors", "KeyError")
    refused(lambda: bad.slow(FILES["bf16"].planes, [0]), "bf16", "KeyError")
