"""Small fields, bit streams and sliding windows, as plain functions.

Shared by the formats that read a code through a window (S-FMT-30, 31, 43) and
by those that store a code in planes of 4, 2 and 1 bits (S-FMT-35, 36).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, NoReturn

import torch

from .refusals import refuse_damaged


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """The entries of one JSON object. Of two with the same name, one would hide the other."""
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("the same entry twice")
    return found


def _no_number(text: str) -> NoReturn:
    raise ValueError(f"{text}, which is no number")


def json_of(text: str | bytes, tensor: str, file: str = "") -> Any:
    """What a piece of JSON in a weight file says. Broken text, a repeated entry and NaN are damage."""
    try:
        return json.loads(text, object_pairs_hook=_once, parse_constant=_no_number)
    except (ValueError, RecursionError) as error:
        refuse_damaged(tensor, "text in JSON", str(error), file=file)


def json_entries(text: str | bytes, tensor: str, file: str = "") -> dict[str, Any]:
    """The same, where only named entries make sense."""
    said = json_of(text, tensor, file)
    if not isinstance(said, dict):
        refuse_damaged(tensor, "JSON with named entries", type(said).__name__, file=file)
    return said


def marker_of(planes: Mapping[str, torch.Tensor], part: str = "comfy_quant") -> dict[str, Any]:
    """The JSON marker, stored as a row of bytes beside the planes."""
    if part not in planes:
        refuse_damaged(part, "the marker beside the planes", "none")
    raw = planes[part]
    if raw.dtype != torch.uint8 or raw.ndim != 1:
        refuse_damaged(part, "the marker as one row of bytes", f"{raw.dtype} {list(raw.shape)}")
    return json_entries(bytes(raw.tolist()).rstrip(b"\0"), part)


def fields(raw: torch.Tensor, width: int) -> torch.Tensor:
    """Cut each byte into fields of ``width`` bits. The first field is in the lowest bits."""
    if width not in (1, 2, 4):
        raise ValueError(f"expected a width of 1, 2 or 4, not {width}")
    if raw.dtype != torch.uint8:
        refuse_damaged("codes", "bytes", f"{raw.dtype}")
    parts = [raw >> shift & (1 << width) - 1 for shift in range(0, 8, width)]
    return torch.stack(parts, dim=-1).flatten(-2)


def word_bits(words: torch.Tensor, size: int) -> torch.Tensor:
    """The bits of whole words of ``size`` bits, highest bit first, on the last axis."""
    wide = words.to(torch.int64)
    return torch.stack([wide >> shift & 1 for shift in range(size - 1, -1, -1)], dim=-1).flatten(-2).to(torch.uint8)


def windows(bits: torch.Tensor, starts: torch.Tensor, length: int, first: str) -> torch.Tensor:
    """The number in each window of ``length`` bits. The last axis of ``bits`` is a circle.

    ``starts`` may be negative or run past the end. ``first`` says whether the
    first bit of a window is its ``low`` or its ``high`` one.
    """
    place = {"low": range(length), "high": range(length - 1, -1, -1)}[first]
    out = torch.zeros(*bits.shape[:-1], len(starts), dtype=torch.int64)
    for step, shift in enumerate(place):
        out += bits[..., (starts + step) % bits.shape[-1]].to(torch.int64) << shift
    return out
