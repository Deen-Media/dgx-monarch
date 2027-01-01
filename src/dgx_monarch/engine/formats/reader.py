"""What a format reader gets, what it returns, and the tail that all share.

A reader turns the stored planes of some experts into a ``Landing``: numbers,
scales, and the turns that still have to be undone. ``Landing.weight`` does the
shared rest in one way for every format: scale, turn back, factors.

Everything here is plain CPU code in FP32. It is the truth that fast routines
are compared with, so it is written from the rules and not for speed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, NamedTuple

import torch

from .cards import Form, FormatCard

Planes = Mapping[str, torch.Tensor]


class Part(NamedTuple):
    """Type and shape of one stored tensor."""

    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class Stored:
    """Everything a file says about one matrix or one bank of experts."""

    name: str
    # By what follows the matrix name: "weight", "weight_scale", "comfy_quant".
    parts: Mapping[str, Part]
    marker: Mapping[str, Any] | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)
    manifest: Mapping[str, Any] | None = None
    file: str = ""

    @classmethod
    def collect(cls, name: str, tensors: Mapping[str, Any], **more: Any) -> Stored:
        """Gather the parts of ``name`` from a header (entries with ``dtype`` and ``shape``).

        Names differ: ``X.weight`` beside ``X.weight_scale``, or ``X`` beside
        ``X_scale``. Both become ``weight`` and ``weight_scale``.
        """
        parts = {}
        for full, entry in tensors.items():
            rest = full.removeprefix(name)
            if rest == full and full != name:
                continue
            if rest == "" or rest[0] in "._":
                key = rest[1:] if rest.startswith(".") else f"weight{rest}"
                parts[key] = Part(entry.dtype, tuple(entry.shape))
        return cls(name, parts, **more)


@lru_cache(maxsize=8)
def turn_table(kind: str, size: int) -> torch.Tensor:
    """The table of a turn, plus and minus 1 (S-FMT-5, S-I8-5).

    ``regular``: minus where an odd number of base 4 digit pairs add up to 3.
    ``sylvester``: minus where the two numbers share an odd number of 1 bits.
    """
    row = torch.arange(size)[:, None]
    col = torch.arange(size)[None, :]
    step = {"regular": 4, "sylvester": 2}[kind]
    minus = torch.zeros(size, size, dtype=torch.int64)
    place = 1
    while place < size:
        a, b = row // place % step, col // place % step
        minus += (a + b == 3) if kind == "regular" else (a * b == 1)
        place *= step
    if place != size:
        raise ValueError(f"no {kind} table of size {size}")
    return (1 - 2 * (minus % 2)).to(torch.float32)


def turn(values: torch.Tensor, kind: str, size: int) -> torch.Tensor:
    """Turn the last axis in groups of ``size``. The same call turns back."""
    if values.shape[-1] % size:
        raise ValueError(f"an axis of {values.shape[-1]} has no whole groups of {size}")
    groups = values.to(torch.float32).unflatten(-1, (-1, size))
    return (groups @ turn_table(kind, size) / math.sqrt(size)).flatten(-2)


@dataclass(frozen=True)
class Landing:
    """Experts in the common form, before the turns are undone.

    ``numbers`` is [experts, out, in]. ``scale`` is FP32 [experts, out, groups]:
    one group for a scale per row, else one scale for each equal part of the
    inputs. The turn over the inputs comes first, then ``input_factor``, then
    the turn over the outputs and ``output_factor``.
    """

    form: Form
    numbers: torch.Tensor
    scale: torch.Tensor
    turn_in: tuple[str, int] | None = None
    input_factor: torch.Tensor | None = None  # [experts or 1, in]
    turn_out: tuple[str, int] | None = None
    output_factor: torch.Tensor | None = None  # [experts or 1, out]

    def __post_init__(self) -> None:
        """Refuse a landing that the shared tail could not read."""
        if self.numbers.ndim != 3 or self.scale.ndim != 3 or self.scale.shape[:2] != self.numbers.shape[:2]:
            raise ValueError(f"numbers {list(self.numbers.shape)} and scale {list(self.scale.shape)} do not fit")
        if self.numbers.shape[2] % self.scale.shape[2] or self.scale.dtype != torch.float32:
            raise ValueError(f"scale {self.scale.dtype} {list(self.scale.shape)} does not divide the inputs")
        whole = self.numbers.dtype == torch.int8
        if whole != (self.form in (Form.INT8_ROW, Form.INT8_GROUP)):
            raise ValueError(f"form {self.form.value} does not hold {self.numbers.dtype}")
        if self.form is not Form.INT8_GROUP and self.scale.shape[2] != 1:
            raise ValueError(f"form {self.form.value} has one scale per row")

    def turned(self) -> torch.Tensor:
        """Numbers times scales in FP32, still turned. Compare group edges here."""
        wide = self.scale.repeat_interleave(self.numbers.shape[2] // self.scale.shape[2], dim=2)
        return self.numbers.to(torch.float32) * wide

    def weight(self) -> torch.Tensor:
        """The weights [experts, out, in] in FP32, with every turn undone."""
        out = self.turned()
        if self.turn_in:
            out = turn(out, *self.turn_in)
        if self.input_factor is not None:
            out = out * self.input_factor[:, None, :]
        if self.turn_out:
            out = turn(out.mT, *self.turn_out).mT
        if self.output_factor is not None:
            out = out * self.output_factor[:, :, None]
        return out

    def bf16(self) -> torch.Tensor:
        """The weights rounded once to BF16, nearest, ties to even (S-FMT-11)."""
        return self.weight().to(torch.bfloat16)


@dataclass(frozen=True)
class Reader:
    """One format: its card and its plain reader.

    ``matches(stored)`` is True, False, or raises a refusal when the file names
    this format and breaks its rule. ``slow(planes, experts)`` gets the stored
    tensors by part name, each with the experts on its first axis, and the
    places on that axis to decode.
    """

    card: FormatCard
    matches: Callable[[Stored], bool]
    slow: Callable[[Planes, Sequence[int]], Landing]
