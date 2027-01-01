"""One thing damaged at a time, for every format: each answer is a refusal of class P or a right reading.

The small files come from ``test_engine_formats_damage``. ``FREE`` holds the axes that no other part of a file
fixes, so a whole number of steps there is another good file. Nothing here is random, so a failure comes back.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
from collections.abc import Callable, Iterator
from fractions import Fraction
from typing import Any

import pytest
import torch

from dgx_monarch.engine.formats import nested_trellis, registry
from dgx_monarch.engine.formats.reader import Landing, Part, Stored, turn_table
from dgx_monarch.engine.formats.refusals import CODES, FormatRefusalError
from test_engine_formats_damage import FILES, OTHER_HEADER, marker, ones, reader

FREE = {
    "bf16": {("weight", 0): 1, ("weight", 1): 1, ("weight", 2): 1},
    "fp8_row": {("weight", 2): 1},
    "int8_row": {("weight", 2): 256},
    "int8_row_unturned": {("weight", 2): 1},
    "int4_row": {("weight", 2): 128},
    "swiglu_535": {("weight", 2): 256},
    "exl3": {("trellis", 3): 16},
    **{f"nested_trellis {level}": {(f"scale_{level}bit", 0): 1} for level in ("1", "2")},
}
# A type that holds the same numbers, so the file is as good as before.
SAME = {("int4_row", "weight", "U8"), ("int4_row", "weight", torch.uint8),
        *((f"w{bits}a8", "weight", kind) for bits in (3, 4, 5, 6) for kind in ("I8", torch.int8)),
        *((name, "weight_s_channel", kind) for name in ("qtip_2bit", "qtip_15bit") for kind in ("F16", torch.float16))}
KINDS = ("U8", "I8", "I16", "U16", "I32", "U32", "I64", "U64", "F16", "BF16", "F32", "F64", "F8_E4M3", "F8_E5M2", "BOOL",
         "f32", "", None, 5, ("U8",))
DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.uint32, torch.int64, torch.float16, torch.bfloat16,
          torch.float32, torch.float64, torch.bool)


@pytest.fixture(autouse=True)
def _known_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """The nested format names its rule by the hash of a long text. Here the text is one word."""
    monkeypatch.setattr(nested_trellis, "RULES", dict.fromkeys("124", (hashlib.sha256(b"rule").hexdigest(),)))


def header(name: str) -> Stored:
    """What the header says of the good file, for the formats whose reader gets other planes too."""
    file = FILES[name]
    if name == "entropack":
        size = file.planes["ep_slab"].numel()
        chunk = {"shape": [4, 64], "dtype": "bfloat16", "bytes": size, "experts": [0, 2]}
        meta = {"bank": {"kind": "moe_entropack", "orig_shape": [2, 2, 64], "chunks": [chunk]}}
        return Stored("bank", {"ep_slab_000": Part("U8", (size,))}, metadata={"entropack_meta": json.dumps(meta)})
    if name == "int4_zero_point":
        return Stored("bank", {"weight_q": Part("U8", (16, 1024, 32)), "weight_s": Part("BF16", (16, 1, 1024)),
                               "weight_z": Part("U8", (16, 1, 1024))})
    if name.startswith("nested"):
        names = [f"scale_{name[-1]}bit", *(["mix_4bit"] if name[-1] == "4" else [])]
        return Stored("bank", {n: Part(*p) for n, p in file.stored().parts.items() if n in names}, metadata={"decode": "rule"})
    return file.stored()


def answer(step: Callable[[], Any]) -> Any:
    """What the step returns, or None after a refusal. Any other exception fails the test."""
    try:
        return step()
    except FormatRefusalError as error:
        assert error.code in CODES and "[dgxm:P]" in str(error)
        return None


def named(good: Stored, **change: Any) -> str | None:
    return answer(lambda: registry.identify(dataclasses.replace(good, **change), unproven=True).card.name)


def checked(landing: Landing) -> Landing:
    """The weights must be finite and agree with the same product in FP64."""
    def turned(values: torch.Tensor, kind: str, size: int) -> torch.Tensor:
        return (values.unflatten(-1, (-1, size)) @ turn_table(kind, size).double() / math.sqrt(size)).flatten(-2)
    weight = landing.weight()
    assert bool(weight.isfinite().all()) and bool(landing.bf16().isfinite().all())
    wide = landing.scale.double().repeat_interleave(landing.numbers.shape[2] // landing.scale.shape[2], 2)
    exact = landing.numbers.double() * wide
    exact = turned(exact, *landing.turn_in) if landing.turn_in else exact
    exact = exact if landing.input_factor is None else exact * landing.input_factor.double()[:, None]
    exact = turned(exact.mT, *landing.turn_out).mT if landing.turn_out else exact
    exact = exact if landing.output_factor is None else exact * landing.output_factor.double()[:, :, None]
    assert float((exact - weight.double()).abs().max()) <= 1e-5 * float(exact.abs().max()) + 1e-40
    return landing


def read(name: str, planes: dict[str, torch.Tensor]) -> Landing | None:
    return answer(lambda: checked(reader(name).slow(planes, [0])))


def equal(one: Landing, other: Landing) -> bool:
    return one.form is other.form and torch.equal(one.numbers, other.numbers) and torch.equal(one.scale, other.scale)


def grown(plane: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """The same numbers again and again in another shape."""
    size = math.prod(shape)
    return plane.flatten().repeat(math.ceil(size / plane.numel()))[:size].reshape(shape).clone()


def sizes(shape: tuple[int, ...]) -> Iterator[tuple[int, int, tuple[int, ...]]]:
    """Each axis one shorter, one longer, empty, halved, a multiple, and longer by a group, a tile or a turn."""
    for axis, old in enumerate(shape):
        for new in dict.fromkeys((old - 1, old + 1, 0, old // 2, 2 * old, 3 * old, old + 16, old + 256)):
            if new != old:
                yield axis, new, (*shape[:axis], new, *shape[axis + 1:])


def is_free(name: str, part: str, axis: int, new: int) -> bool:
    step = FREE.get(name, {}).get((part, axis), 0)
    return bool(step) and new > 0 and new % step == 0 and (name != "exl3" or new <= 128)


# What the header says

@pytest.mark.parametrize("name", FILES)
def test_a_size_in_the_header(name: str) -> None:
    """Exactly the free axes may change, in whole steps. An axis more or less, or a shape that is no shape, is refused."""
    good = header(name)
    assert named(good) == reader(name).card.name
    for part, (dtype, shape) in good.parts.items():
        for axis, new, other in sizes(shape) if part != "comfy_quant" else ():
            found = named(good, parts={**good.parts, part: Part(dtype, other)})
            assert (found is not None) == is_free(name, part, axis, new), (part, other, found)
        for odd in ((1, *shape), (*shape, 1), shape[1:], (), None, 7, "12", (None,), (2.0,), list(shape)):
            if (name == "bf16" and odd == shape[1:]) or (name.startswith("int8_row") and part == "weight_scale" and odd == (*shape, 1)):
                continue  # one matrix in place of a bank, and the other way to write a scale for each row
            assert named(good, parts={**good.parts, part: Part(dtype, odd)}) is None, (part, odd)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", FILES)
def test_a_type_in_the_header(name: str) -> None:
    good = header(name)
    for part, (dtype, shape) in good.parts.items():
        for kind in KINDS:
            if kind != dtype and (name, part, kind) not in SAME:
                assert named(good, parts={**good.parts, part: Part(kind, shape)}) is None, (part, kind)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", FILES)
def test_a_part_that_is_missing_doubled_or_not_known(name: str) -> None:
    good = header(name)
    for part, held in good.parts.items():
        rest = {key: value for key, value in good.parts.items() if key != part}
        if part != "comfy_quant":
            assert named(good, parts=rest) is None, part
        assert named(good, parts={**rest, f"{part}x": held}) is None, part
        assert named(good, parts={**good.parts, f"{part}_2": held}) is None, part
    for extra in ("bias", "weight_nvfp4_scale", "comfy_quant"):
        if extra not in good.parts:
            assert named(good, parts={**good.parts, extra: Part("F32", (2, 2))}) is None, extra


@pytest.mark.parametrize("name", FILES)
def test_a_marker_or_a_text_that_speaks_of_something_else(name: str) -> None:
    """Another format, an entry that no rule explains, and a marker, manifest or text that is no list of entries."""
    good = header(name)
    for other in ({}, {"format": "foreign"}, [], [1], "x", 5, True, {**(good.marker or {}), "surprise": 1}):
        assert named(good, marker=other) is None, other
    for where in ("manifest", "metadata"):
        entries = getattr(good, where)
        for other in ([1], "x", 5, True):
            found = named(good, **{where: other})
            assert found is None or not entries, (where, other)
        for key in entries or {}:
            for value in (None, [], "", 1, {}):
                assert named(good, **{where: {**entries, key: value}}) is None, (where, key, value)
            if key != "banks":
                assert named(good, **{where: {k: v for k, v in entries.items() if k != key}}) is None, (where, key)


# What the planes hold

@pytest.mark.parametrize("name", FILES)
def test_a_plane_of_another_size_or_type(name: str) -> None:
    planes = FILES[name].planes
    good = read(name, planes)
    assert good is not None
    for part, plane in planes.items():
        if part in ("comfy_quant", "ep_slab", "orig_shape"):
            continue
        for axis, new, shape in sizes(tuple(plane.shape)):
            free = is_free(name, part, axis, new) and not name.startswith("nested")
            assert (read(name, {**planes, part: grown(plane, shape)}) is not None) == free, (part, shape)
        for dtype in DTYPES:
            fp8 = part in FILES[name].fp8 and dtype in (torch.int8, torch.uint8)
            if dtype != plane.dtype:
                found = read(name, {**planes, part: plane.to(dtype)})
                assert (found is not None) == (fp8 or (name, part, dtype) in SAME), (part, dtype)
                assert found is None or equal(found, good), (part, dtype)
        assert read(name, {**planes, f"{part}_2": plane}) is None, part
    if "comfy_quant" not in planes:
        for other in (marker(format="foreign"), ones(2, 2)):
            assert read(name, {**planes, "comfy_quant": other}) is None


@pytest.mark.parametrize("name", FILES)
def test_numbers_at_the_limits(name: str) -> None:
    """What is no finite number is refused wherever it stands. Every other number gives its own product or a refusal."""
    planes = FILES[name].planes
    large = sum(plane.numel() for plane in planes.values()) > 100000  # seconds for each reading, so only the ends
    for part, plane in planes.items():
        if part in ("comfy_quant", "ep_slab", "orig_shape"):
            continue
        real = plane.is_floating_point()
        info = torch.finfo(plane.dtype) if real else torch.iinfo(plane.dtype)
        plain = (info.max, info.min, info.tiny, 0.0, -1.0) if isinstance(info, torch.finfo) else (info.max, info.min, 0, 1, 127)
        plain = plain[:1] if large else plain
        for value in (math.inf, -math.inf, math.nan, *plain) if real else plain:
            one = plane.clone()
            one.view(-1)[0] = value
            for other in (one,) if large else (one, torch.full_like(plane, value)):
                found = read(name, {**planes, part: other})
                assert found is None or math.isfinite(value), (part, value)


@pytest.mark.parametrize("name", [name for name, file in FILES.items() if "comfy_quant" in file.planes])
def test_each_byte_of_a_marker(name: str) -> None:
    """A marker with one wrong byte is refused, or says the same. Only the digits of the unit are numbers of their own."""
    planes = FILES[name].planes
    good, raw = read(name, planes), planes["comfy_quant"]
    text = bytes(raw.tolist())
    unit = range(text.find(b'"unit"') + 8, text.find(b",", text.find(b'"unit"'))) if b'"unit"' in text else range(0)
    assert good is not None
    for place, flip in itertools.product(range(len(raw)), (1, 4, 128)):
        other = raw.clone()
        other[place] ^= flip
        found = read(name, {**planes, "comfy_quant": other})
        assert found is None or place in unit or equal(found, good), text[max(0, place - 12):place + 3]


def test_each_byte_of_a_slab() -> None:
    """The lengths, the tables and the words of the coder hang together. A wrong byte never ends in a crash."""
    planes = FILES["entropack"].planes
    raw, good = planes["ep_slab"], read("entropack", planes)
    preamble = 8 + int.from_bytes(bytes(raw[:8].tolist()), "little")
    assert good is not None
    for place in range(len(raw)):
        other = raw.clone()
        other[place] ^= 1 << place * 5 % 8
        found = read("entropack", {**planes, "ep_slab": other})
        assert found is None or place >= preamble, place


LIGHT = [name for name in FILES if not name.startswith((*OTHER_HEADER, "swiglu", "sn_", "fitq"))]


@pytest.mark.parametrize("name", LIGHT)
def test_sizes_that_agree_with_each_other(name: str) -> None:
    """Up to three axes changed alike. What the matcher accepts is a file that the reader can take apart, and no other."""
    file, good = FILES[name], header(name)
    axes = [(part, axis) for part, plane in file.planes.items() for axis in range(plane.ndim)]
    for factor in (Fraction(1, 2), Fraction(5, 4), Fraction(3, 2), Fraction(17, 16), Fraction(2)):
        whole = [(part, axis) for part, axis in axes if (file.planes[part].shape[axis] * factor).denominator == 1]
        for count in (1, 2, 3):
            for chosen in itertools.combinations(whole, count):
                shapes = {part: tuple(int(size * factor) if (part, axis) in chosen else size
                                      for axis, size in enumerate(plane.shape)) for part, plane in file.planes.items()}
                parts = {part: Part(held.dtype, shapes[part]) for part, held in good.parts.items()}
                if named(good, parts=parts):
                    assert read(name, {part: grown(plane, shapes[part]) for part, plane in file.planes.items()}), chosen
