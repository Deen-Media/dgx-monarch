"""Checks that several readers make on the description of a matrix before they say yes.

Each raises the refusal for a damaged file with the name of the tensor, what
the format asks for and what was found (S-FMT-3, S-FMT-12).

``check_planes`` puts the same questions to the planes themselves. So a reader
has one list of types and shapes, and decodes nothing that does not follow it.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

import torch

from .packing import marker_of
from .reader import Part, Planes, Stored
from .refusals import refuse_damaged

MARKER = "comfy_quant"
TURN = ("regular", 256)
TURNED = {"convrot": True, "convrot_groupsize": TURN[1]}
# Stands for the word of the model where the planes are described again.
OWN = "own"
TYPES = {torch.uint8: "U8", torch.int8: "I8", torch.int16: "I16", torch.int32: "I32", torch.uint32: "U32",
         torch.int64: "I64", torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}


def same(found: object, wanted: object) -> bool:
    """Equal in value and in JSON type. To Python, true is 1 and 256.0 is 256, but a file that says so is not ours.

    Only where the rule has a number with a point may the file write 2 for 2.0.
    """
    if isinstance(wanted, Mapping):
        return isinstance(found, Mapping) and set(found) == set(wanted) and all(same(found[k], wanted[k]) for k in wanted)
    if isinstance(wanted, (list, tuple)):
        return (isinstance(found, (list, tuple)) and len(found) == len(wanted)
                and all(same(a, b) for a, b in zip(found, wanted, strict=True)))
    if isinstance(wanted, float) and type(found) is int:
        return found == wanted
    return type(found) is type(wanted) and found == wanted


def is_whole(value: object, least: int = 1) -> bool:
    """A JSON whole number of at least ``least``, and not true or 4.0."""
    return type(value) is int and value >= least


def count_in(stored: Stored, name: str, least: int = 1) -> int:
    """A whole number that the marker must have."""
    value = (stored.marker or {}).get(name)
    if not is_whole(value, least):
        refuse_damaged(stored.name, f"{name} as a whole number from {least} up", f"{value!r}", file=stored.file)
    return int(value)  # type: ignore[arg-type]


def counts_in(stored: Stored, name: str, length: int | None = None, least: int = 1) -> list[int]:
    """A list of whole numbers that the marker must have, with one for each tier."""
    value = (stored.marker or {}).get(name)
    if (not isinstance(value, list) or not value or not all(is_whole(number, least) for number in value)
            or (length is not None and len(value) != length)):
        refuse_damaged(stored.name, f"{name} as {length or 'some'} whole numbers from {least} up", f"{value!r}",
                       file=stored.file)
    return value


def is_factor(value: object) -> bool:
    """A JSON number above 0 that FP32 holds: not too large, and not so small that it would become 0."""
    small, large = torch.finfo(torch.float32).smallest_normal, torch.finfo(torch.float32).max
    return type(value) in (int, float) and small <= value <= large  # type: ignore[operator]


def as_stored(planes: Planes, fp8: Collection[str] = (), **says: Any) -> Stored:
    """The planes as a file would describe them. ``fp8`` names those that come as plain bytes and are FP8.

    ``says`` holds the marker, the file text or the manifest of the format.
    """
    parts = {name: Part("F8_E4M3" if name in fp8 and plane.dtype in (torch.uint8, torch.int8)
                        else TYPES.get(plane.dtype, str(plane.dtype)), tuple(plane.shape)) for name, plane in planes.items()}
    return Stored("planes", parts, **says)


def own_marker(planes: Planes, bank: str) -> dict[str, Any]:
    """The marker that lies beside the planes, with the number of experts that are here.

    The planes may be a few experts of a bank, so the count in the marker must
    only be as large as theirs.
    """
    marker = marker_of(planes)
    if "num_experts" in marker:
        whole, here = marker["num_experts"], len(planes[bank]) if bank in planes and planes[bank].ndim else 0
        if not is_whole(whole) or here > whole:
            refuse_damaged(MARKER, f"num_experts from {here} up", f"{whole!r}")
        marker["num_experts"] = here
    return marker


def check_experts(experts: Sequence[int], count: int) -> None:
    """Every expert that is asked for has its place. Python would count -1 from the end."""
    beyond = [expert for expert in experts if not 0 <= expert < count]
    if beyond:
        refuse_damaged("planes", f"the experts that are asked for, among the {count} that are here", f"{beyond[:4]} are not")


def check_planes(planes: Planes, experts: Sequence[int], matches: Callable[[Stored], bool], bank: str, *,
                 axes: int = 3, fp8: Collection[str] = (), **says: Any) -> None:
    """Ask ``matches`` about the planes themselves, and for a place for each expert on the first axis of ``bank``.

    A marker that lies beside the planes is asked in place of the one in ``says``.
    """
    if MARKER in planes:
        says["marker"] = own_marker(planes, bank)
    stored = as_stored(planes, fp8, **says)
    if bank not in stored.parts or len(stored.parts[bank].shape) != axes:
        refuse_damaged(bank, f"a plane with {axes} axes, experts first",
                       f"{list(stored.parts[bank].shape) if bank in stored.parts else 'none'}")
    if not matches(stored):
        refuse_damaged(bank, "the planes of this format", f"{dict(stored.parts)}")
    check_experts(experts, stored.parts[bank].shape[0])


def only_parts(stored: Stored, names: Collection[str], *, marked: bool = True) -> None:
    """Exactly these parts, and the marker where the format has one. An unknown part could change the result.

    ``marked`` is False for a format without a marker. One beside it speaks of another format.
    """
    found = set(stored.parts) - ({MARKER} if marked else set())
    if found != set(names):
        refuse_damaged(stored.name, f"the parts {sorted(names)}", f"{sorted(found)}", file=stored.file)
    if not marked and stored.marker is not None:
        refuse_damaged(stored.name, "no marker, because this format has none", f"{stored.marker!r}", file=stored.file)
    if MARKER in stored.parts and len(need(stored, MARKER, ("U8",)).shape) != 1:
        refuse_damaged(f"{stored.name}.{MARKER}", "the marker as one row of bytes", f"{list(stored.parts[MARKER].shape)}",
                       file=stored.file)


def need(stored: Stored, name: str, dtypes: Collection[str], shape: Sequence[int] | None = None) -> Part:
    """One part with its type and, if given, its shape."""
    part = stored.parts.get(name)
    if part is None:
        refuse_damaged(f"{stored.name}.{name}", " or ".join(dtypes), "nothing", file=stored.file)
    if part.dtype not in dtypes or (shape is not None and part.shape != tuple(shape)):
        want = f"{' or '.join(dtypes)}{'' if shape is None else f' {list(shape)}'}"
        refuse_damaged(f"{stored.name}.{name}", want, f"{part.dtype} {list(part.shape)}", file=stored.file)
    return part


def matrix_shape(stored: Stored, name: str, dtypes: Collection[str]) -> tuple[int, ...]:
    """The shape of the codes: a matrix, or a bank whose count fits the marker."""
    shape = need(stored, name, dtypes).shape
    if len(shape) not in (2, 3) or 0 in shape:
        refuse_damaged(f"{stored.name}.{name}", "a matrix, or a bank of matrices", f"{list(shape)}", file=stored.file)
    marker = stored.marker or {}
    count = marker.get("num_experts")
    if "num_experts" in marker and (len(shape) != 3 or not same(count, shape[0])):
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
    """True or False if the marker says whether the matrix is turned, None if it does not say.

    The text "false" counts as true in Python, so only true and false are an answer.
    """
    marker = stored.marker or {}
    turned = marker["convrot"] if "convrot" in marker else "convrot_groupsize" in marker or None
    if "convrot" in marker and not isinstance(turned, bool):
        refuse_damaged(stored.name, "convrot as true or false", f"{turned!r}", file=stored.file)
    size = marker.get("convrot_groupsize", None if turned else TURN[1])
    if not is_whole(size) or (turned and size != TURN[1]):
        refuse_damaged(stored.name, f"a turn in groups of {TURN[1]}", f"groups of {size!r}", file=stored.file)
    return turned


def must_turn(stored: Stored, said: bool = False) -> None:
    """For formats that always have the regular turn of 256. ``said``: the marker must say so in both entries."""
    if turn_of_marker(stored) is not True or (said and "convrot" not in (stored.marker or {})):
        refuse_damaged(stored.name, f"a turn in groups of {TURN[1]}", "a marker without one", file=stored.file)


def pick(planes: Planes, name: str, experts: Sequence[int]) -> torch.Tensor:
    """One plane, only the wanted experts."""
    if name not in planes:
        refuse_damaged(name, "this plane", "nothing")
    check_experts(experts, len(planes[name]) if planes[name].ndim else 0)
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
