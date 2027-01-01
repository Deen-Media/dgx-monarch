"""Checks that several readers make on the description of a matrix before they say yes.

Each raises the refusal for a damaged file with the name of the tensor, what
the format asks for and what was found (S-FMT-3, S-FMT-12).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import torch

from .reader import Part, Planes, Stored
from .refusals import refuse_damaged

MARKER = "comfy_quant"
TURN = ("regular", 256)


def only_parts(stored: Stored, names: Collection[str]) -> None:
    """Exactly these parts, and perhaps the marker. An unknown part could change the result."""
    found = set(stored.parts) - {MARKER}
    if found != set(names):
        refuse_damaged(stored.name, f"the parts {sorted(names)}", f"{sorted(found)}", file=stored.file)


def need(stored: Stored, name: str, dtypes: Collection[str], shape: Sequence[int] | None = None) -> Part:
    """One part with its type and, if given, its shape."""
    part = stored.parts[name]
    if part.dtype not in dtypes or (shape is not None and part.shape != tuple(shape)):
        want = f"{' or '.join(dtypes)}{'' if shape is None else f' {list(shape)}'}"
        refuse_damaged(f"{stored.name}.{name}", want, f"{part.dtype} {list(part.shape)}", file=stored.file)
    return part


def matrix_shape(stored: Stored, name: str, dtypes: Collection[str]) -> tuple[int, ...]:
    """The shape of the codes: a matrix, or a bank whose count fits the marker."""
    shape = need(stored, name, dtypes).shape
    if len(shape) not in (2, 3) or 0 in shape:
        refuse_damaged(f"{stored.name}.{name}", "a matrix, or a bank of matrices", f"{list(shape)}", file=stored.file)
    count = (stored.marker or {}).get("num_experts")
    if count is not None and (len(shape) != 3 or shape[0] != count):
        refuse_damaged(stored.name, f"{count} experts, as the marker says", f"shape {list(shape)}", file=stored.file)
    return shape


def whole_groups(stored: Stored, inputs: int, size: int) -> None:
    """The inputs must divide into groups without a rest."""
    if inputs % size:
        refuse_damaged(stored.name, f"whole groups of {size} inputs", f"{inputs} inputs", file=stored.file)


def marker_keys(stored: Stored, known: Collection[str]) -> None:
    """No entry in the marker that the rule does not explain."""
    extra = sorted(set(stored.marker or {}) - set(known) - {"format", "num_experts"})
    if extra:
        refuse_damaged(stored.name, "a marker with known entries only", f"{extra}", file=stored.file)


def turn_of_marker(stored: Stored) -> bool | None:
    """True or False if the marker says whether the matrix is turned, None if it does not say."""
    marker = stored.marker or {}
    size = marker.get("convrot_groupsize")
    flag = marker.get("convrot", None if size is None else True)
    if flag and size != TURN[1]:
        refuse_damaged(stored.name, f"a turn in groups of {TURN[1]}", f"groups of {size}", file=stored.file)
    return None if flag is None else bool(flag)


def must_turn(stored: Stored) -> None:
    """For formats that always have the regular turn of 256."""
    if turn_of_marker(stored) is not True:
        refuse_damaged(stored.name, f"a turn in groups of {TURN[1]}", "a marker without one", file=stored.file)


def pick(planes: Planes, name: str, experts: Sequence[int]) -> torch.Tensor:
    """One plane, only the wanted experts."""
    if name not in planes:
        refuse_damaged(name, "this plane", "nothing")
    return planes[name][list(experts)]


def row_scale(planes: Planes, name: str, experts: Sequence[int], outputs: int) -> torch.Tensor:
    """An FP32 scale per row, stored as [OUT] or [OUT, 1], as [experts, OUT, 1]."""
    scale = pick(planes, name, experts)
    if scale.dtype != torch.float32 or scale.shape[1:] not in ((outputs,), (outputs, 1)):
        refuse_damaged(name, f"FP32 [experts, {outputs}]", f"{scale.dtype} {list(scale.shape)}")
    if not bool(torch.isfinite(scale).all()):
        refuse_damaged(name, "finite scales", "a scale that is not a finite number")
    return scale.reshape(len(scale), outputs, 1)


def count_of(found: torch.Tensor, tensor: str, expected: str, what: str) -> None:
    """Refuse when any place of ``found`` is true, and say how many."""
    number = int(found.sum())
    if number:
        refuse_damaged(tensor, expected, f"{number} {what}")
