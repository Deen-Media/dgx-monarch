"""The expert bank of one layer as a published file stores it: which planes it has, where they are, and how one head is decoded.

Only the formats that the kernels read where the drive put them are described
here. The slow reader of the format decodes the same bytes, for the plain maths
and for every comparison.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from typing import NamedTuple

import torch

from ...loop.contract import FusedExpertHead
from .published_set import Found, Place
from .sheet import Magi2Sheet

CODES, SCALES, FACTOR = "weight", "weight_scale", "weight_scale_2"  # the parts of a bank in the files
IN_PLACE = ("nvfp4_tiled", "nvfp4_plain")  # the formats with these parts. The kernels have a form of the same name
NAMES = ("gate_up", "down")  # of the two matrices of an expert
# The planes by the names that the kernels have for them: of which matrix each is, and which part. A slot has this order.
PLANES = {"gate_up": ("gate_up", CODES), "gate_up_scale": ("gate_up", SCALES),
          "down": ("down", CODES), "down_scale": ("down", SCALES)}
SCALE_PLACES = frozenset(place for place, (_, part) in enumerate(PLANES.values()) if part == SCALES)
_AT_ONCE = 16  # experts that the slow reader unpacks together; it bounds the memory and changes no number


class StoredBank(NamedTuple):
    """The bank of one layer: how it is stored, where its planes are, and the FP32 factors [heads, experts]."""

    form: str
    found: dict[str, Found]
    factors: dict[str, torch.Tensor]

    def places(self, heads: range, experts: int) -> dict[str, tuple[Place, int, int]]:
        """The bytes of these heads in every plane, as (place of the whole plane, start in the file, count)."""
        cuts = {}
        for plane, (name, part) in PLANES.items():
            place = self.found[name].parts[part]
            each = experts * (place.entry.nbytes // place.entry.shape[0])  # the first axis counts the experts
            cuts[plane] = place, place.entry.start + heads.start * each, len(heads) * each
        return cuts


class LentBank:
    """Implements ``ExpertBank``. Once its ``with`` block has ended it gives nothing any more."""

    def __init__(self, layer: int, heads: range, form: str, factors: Mapping[str, torch.Tensor],
                 planes: Callable[[], Mapping[str, torch.Tensor]], plain: Callable[[int], FusedExpertHead]) -> None:
        self.layer, self.heads, self.form = layer, heads, form
        self._factors, self._planes, self._plain = factors, cache(planes), plain
        self._over = False

    @property
    def planes(self) -> Mapping[str, torch.Tensor]:
        self._need_open()
        return self._planes()

    @property
    def factors(self) -> Mapping[str, torch.Tensor]:
        self._need_open()
        return self._factors

    def plain(self, head: int) -> FusedExpertHead:
        """Decode one head with the slow reader of the format. ``head`` counts within the bank."""
        self._need_open()
        if not 0 <= head < len(self.heads):
            raise IndexError(f"head {head} is not among the {len(self.heads)} heads of this bank")
        return self._plain(head)

    def end(self) -> None:
        """Forget the views, so that nobody reads a slot that the drive fills again."""
        self._over = True
        self._planes.cache_clear()

    def _need_open(self) -> None:
        if self._over:
            raise ValueError(f"the experts of layer {self.layer} were given back; queue every kernel inside the with block")


def why_not(layer: int, found: Mapping[str, Found]) -> str | None:
    """Why the experts of a layer cannot be read where the drive puts them, or None."""
    forms = {name: found[name].form.split()[0] for name in NAMES}
    if set(forms.values()) - set(IN_PLACE):
        said = " and ".join(f"{found[name].name} as {form}" for name, form in forms.items())
        return f"layer {layer} stores {said}, and the formats that can be read in place are {', '.join(IN_PLACE)}"
    if len(set(forms.values())) > 1:
        return f"layer {layer} stores the two matrices of its experts in two formats, {' and '.join(forms.values())}"
    return None


def in_place(layer: int, found: dict[str, Found], sheet: Magi2Sheet, device: torch.device) -> StoredBank:
    """The facts of a bank that can be read in place, with its factors read from the file. Every other is refused."""
    if why := why_not(layer, found):
        raise ValueError(f"These weights cannot be streamed: {why}. Name the folder of such a set, or read each bank "
                         "when it is asked for, which is slow")
    factors = {}
    for name in NAMES:
        place = found[name].parts[FACTOR]
        factor = read_bytes(place.file, place.entry.start, place.entry.nbytes).view(torch.float32)
        if not bool(torch.isfinite(factor).all()):
            raise ValueError(f"{found[name].name}.{FACTOR} in {place.file.name} holds a number that is not finite. The "
                             "file is damaged; get it again")
        factors[name] = factor.view(sheet.expert_heads, sheet.experts).to(device)
    return StoredBank(found[NAMES[0]].form.split()[0], found, factors)


def read_bytes(path: Path, start: int, count: int) -> torch.Tensor:
    """Read some bytes with ordinary reads."""
    held = torch.empty(count, dtype=torch.uint8)
    view, done = memoryview(held.numpy()), 0
    with open(path, "rb", buffering=0) as file:
        file.seek(start)
        while done < count:
            got = file.readinto(view[done:])
            if not got:
                raise ValueError(f"{path.name} ends {count - done} bytes early. The file is not complete; get it again")
            done += got
    return held


def decode(found: Mapping[str, Found], planes: Mapping[str, torch.Tensor], factors: Mapping[str, torch.Tensor],
            device: torch.device, head: int) -> FusedExpertHead:
    """One head of a bank through the slow reader of its format, rounded once to BF16."""
    experts, answers = factors[NAMES[0]].shape[1], []
    for name in NAMES:
        reader = found[name].reader
        if reader is None:
            raise TypeError(f"{found[name].name} has no reader")
        out = torch.empty((experts, *found[name].facts.shape[1:]), dtype=torch.bfloat16, device=device)
        for first in range(0, experts, _AT_ONCE):
            some = slice(first, min(first + _AT_ONCE, experts))
            own = slice(head * experts + some.start, head * experts + some.stop)
            few = {CODES: planes[name][own], SCALES: planes[f"{name}_scale"][own], FACTOR: factors[name][head, some]}
            with device:  # the tables that a reader makes for itself go there too
                out[some] = reader.slow(few, range(some.stop - some.start)).weight()
        answers.append(out)
    return FusedExpertHead(*answers)
