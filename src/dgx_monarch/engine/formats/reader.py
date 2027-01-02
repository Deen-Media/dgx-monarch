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
from functools import lru_cache, wraps
from typing import Any, NamedTuple

import torch

from .cards import Form, FormatCard
from .number_types import to_bf16
from .refusals import FormatRefusalError, refuse_damaged

Planes = Mapping[str, torch.Tensor]


class Part(NamedTuple):
    """Type and shape of one stored tensor."""

    dtype: str
    shape: tuple[int, ...]


def part_of(entry: Any) -> Part:
    """Type and shape of a header entry. A shape that is no list stays as it is, and ``Stored`` refuses it."""
    return Part(entry.dtype, tuple(entry.shape) if isinstance(entry.shape, (list, tuple)) else entry.shape)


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
    # The word of the model before the name of a format of its makers, from the model's folder.
    model: str = ""

    def __post_init__(self) -> None:
        """Sizes are whole numbers. In JSON they could also be 4.0 or true, which Python counts as equal to 4 and 1."""
        for part, (dtype, shape) in self.parts.items():
            if (not isinstance(dtype, str) or not isinstance(shape, tuple)
                    or any(type(size) is not int or size < 0 for size in shape)):
                refuse_damaged(f"{self.name}.{part}", "a type and a shape of whole numbers", f"{dtype} {shape}", file=self.file)

    def own_format(self, text: object) -> str:
        """``text`` without the word of the model, or nothing if the format is not one of its makers."""
        word = f"{self.model}-"
        return str(text)[len(word):] if self.model and str(text).startswith(word) else ""

    @classmethod
    def collect(cls, name: str, tensors: Mapping[str, Any], **more: Any) -> Stored:
        """Gather the parts of ``name`` from a header (entries with ``dtype`` and ``shape``).

        Names differ: ``X.weight`` beside ``X.weight_scale``, or ``X`` beside
        ``X_scale``. Both become ``weight`` and ``weight_scale``, and a header that
        holds both for one matrix is refused.
        """
        parts: dict[str, Part] = {}
        for full, entry in tensors.items():
            rest = full.removeprefix(name)
            if rest == full and full != name:
                continue
            if rest == "" or rest[0] in "._":
                key = rest[1:] if rest.startswith(".") else f"weight{rest}"
                if key in parts:
                    refuse_damaged(name, f"one tensor for the part {key}", f"another one, {full}",
                                   file=str(more.get("file", "")))
                parts[key] = part_of(entry)
        return cls(name, parts, **more)


@lru_cache(maxsize=8)
def turn_table(kind: str, size: int) -> torch.Tensor:
    """The table of a turn, plus and minus 1 (S-FMT-5, S-I8-5). It is kept, so it always lies in host memory.

    ``regular``: minus where an odd number of base 4 digit pairs add up to 3.
    ``sylvester``: minus where the two numbers share an odd number of 1 bits.
    """
    row = torch.arange(size, device="cpu")[:, None]
    col = torch.arange(size, device="cpu")[None, :]
    step = {"regular": 4, "sylvester": 2}[kind]
    minus = torch.zeros(size, size, dtype=torch.int64, device="cpu")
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
    return (groups @ turn_table(kind, size).to(groups.device) / math.sqrt(size)).flatten(-2)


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
        """Refuse a landing that the shared tail could not read, and stored numbers that are not finite."""
        if self.numbers.ndim != 3 or self.scale.ndim != 3 or self.scale.shape[:2] != self.numbers.shape[:2]:
            raise ValueError(f"numbers {list(self.numbers.shape)} and scale {list(self.scale.shape)} do not fit")
        if self.numbers.shape[2] % self.scale.shape[2] or self.scale.dtype != torch.float32:
            raise ValueError(f"scale {self.scale.dtype} {list(self.scale.shape)} does not divide the inputs")
        whole = self.numbers.dtype == torch.int8
        if whole != (self.form in (Form.INT8_ROW, Form.INT8_GROUP)):
            raise ValueError(f"form {self.form.value} does not hold {self.numbers.dtype}")
        if self.form is not Form.INT8_GROUP and self.scale.shape[2] != 1:
            raise ValueError(f"form {self.form.value} has one scale per row")
        factors = {"input factors": (self.input_factor, 2), "output factors": (self.output_factor, 1)}
        for name, (factor, axis) in factors.items():
            if factor is not None and (factor.ndim != 2 or factor.shape[0] not in (1, self.numbers.shape[0])
                                       or factor.shape[1] != self.numbers.shape[axis]):
                raise ValueError(f"{name} {list(factor.shape)} do not fit numbers {list(self.numbers.shape)}")
        stored = {"weights": None if whole else self.numbers, "scales": self.scale,
                  **{name: factor for name, (factor, _) in factors.items()}}
        for name, values in stored.items():
            if values is not None and not bool(torch.isfinite(values).all()):
                refuse_damaged(name, "finite numbers", "a number that is not finite")
        for what, turned, length in (("inputs", self.turn_in, self.numbers.shape[2]),
                                     ("outputs", self.turn_out, self.numbers.shape[1])):
            if turned and length % turned[1]:
                refuse_damaged("weights", f"{what} in whole turns of {turned[1]}", f"{length} {what}")

    def turned(self) -> torch.Tensor:
        """Numbers times scales in FP32, still turned. Compare group edges here."""
        groups = self.scale.shape[2]
        wide = self.scale if groups == 1 else self.scale.repeat_interleave(self.numbers.shape[2] // groups, dim=2)
        return self.numbers.to(torch.float32) * wide

    def weight(self) -> torch.Tensor:
        """The weights [experts, out, in] in FP32, with every turn undone. A product too large for FP32 is refused."""
        out = self.turned()
        if self.turn_in:
            out = turn(out, *self.turn_in)
        if self.input_factor is not None:
            out = out * self.input_factor[:, None, :]
        if self.turn_out:
            out = turn(out.mT, *self.turn_out).mT
        if self.output_factor is not None:
            out = out * self.output_factor[:, :, None]
        if not bool(torch.isfinite(out).all()):
            refuse_damaged("weights", "products that FP32 can hold", "a scale or a factor that is too large")
        return out

    def bf16(self) -> torch.Tensor:
        """The weights rounded once to BF16, nearest, ties to even (S-FMT-11). One that is too large is refused."""
        return to_bf16(self.weight())


# What damaged entries or planes raise in Python where no check of the format came first.
BROKEN = (LookupError, TypeError, ValueError, AttributeError, ArithmeticError)


def _refusing(step: Callable[..., Any], name: str) -> Callable[..., Any]:
    """A step of a reader that never crashes on a file it cannot take apart: that is damage, with the words for it."""
    @wraps(step)
    def run(first: Any, *rest: Any) -> Any:
        try:
            return step(first, *rest)
        except FormatRefusalError:
            raise
        except BROKEN as error:
            tensor, file = (first.name, first.file) if isinstance(first, Stored) else (name, "")
            refuse_damaged(tensor, f"the entries and shapes of `{name}`",
                           f"a file that the reader cannot take apart ({type(error).__name__}: {error})", file=file)
    return run


@dataclass(frozen=True)
class Reader:
    """One format: its card and its plain reader.

    ``matches(stored)`` is True, False, or raises a refusal when the file names
    this format and breaks its rule. ``slow(planes, experts)`` gets the stored
    tensors by part name, each with the experts on its first axis, and the
    places on that axis to decode. Hand over every part that ``matches`` saw: a
    part that is left out, such as input factors, can look like a file without it.
    """

    card: FormatCard
    matches: Callable[[Stored], bool]
    slow: Callable[[Planes, Sequence[int]], Landing]

    def __post_init__(self) -> None:
        """Both steps refuse what they cannot take apart."""
        for step in ("matches", "slow"):
            object.__setattr__(self, step, _refusing(getattr(self, step), self.card.name))
