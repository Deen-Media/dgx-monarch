"""The refusals of the format readers, with the words a user reads.

Every one is class P (``dgx_monarch.refusal``, docs/DESIGN.md section 5.9): the
reader cannot tell the right weights from this file, so no consent could make
the result right. There is no fallback to a similar reader and no setting that
forces one, and each text names what works. ``code`` says which case it is.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, NoReturn

from dgx_monarch.refusal import RefusalClass, refusal

CODES: Final = frozenset({
    "unknown_weight_format",
    "unclear_weight_format",
    "format_not_proven",
    "other_version",
    "damaged_weight_file",
    "missing_companion_file",
    "closed_weight_format",
})
NOTHING: Final = "Nothing was loaded."


class FormatRefusalError(RuntimeError):
    """A weight file that is not read. ``text`` tells the user why, after its class tag, and ``code`` tells a program."""

    def __init__(self, text: str, code: str) -> None:
        if code not in CODES:
            raise ValueError(f"unknown refusal code {code!r}")
        self.code = code
        self.text = text
        super().__init__(text, code)

    def __str__(self) -> str:
        return self.text


def _tensor(file: str, tensor: str) -> str:
    return f"`{file}`: tensor `{tensor}`" if file else f"Tensor `{tensor}`"


def refuse_unknown(tensor: str, readable: Sequence[str], *, file: str = "", named: str = "",
                   dtype: str = "", shape: Sequence[int] = ()) -> NoReturn:
    """No card matches. ``named`` is the format name in the marker, if there is one."""
    if named:
        what = f"is stored as `{named}`. This engine cannot read that format."
    else:
        what = (f"has type {dtype or 'unknown'} and shape {list(shape)}, and the file does not name its format. "
                "This engine does not recognise it.")
    raise FormatRefusalError(refusal(
        RefusalClass.PHYSICS,
        f"{_tensor(file, tensor)} {what} {NOTHING} Use a weight set in a format that it can read: "
        f"{', '.join(readable)}."), "unknown_weight_format")


def refuse_unclear(tensor: str, readings: Sequence[str], decides: str, *, file: str = "") -> NoReturn:
    """More than one card matches. ``decides`` is what in the file would settle it."""
    raise FormatRefusalError(refusal(
        RefusalClass.PHYSICS,
        f"{_tensor(file, tensor)} can be read in {len(readings)} ways: {'; '.join(readings)}. "
        f"The file does not say which one is right. {decides} {NOTHING} "
        "Use a weight set whose files name their format."), "unclear_weight_format")


def refuse_unproven(name: str, open_point: str, command: str = "") -> NoReturn:
    """The format is known, but nobody has proven our reading on real bytes.

    ``command`` is the one that compares two experts, if there is a file to run it on.
    """
    check = f" This command compares two experts with the original weights: {command}" if command else ""
    raise FormatRefusalError(refusal(
        RefusalClass.PHYSICS,
        f"Our reading of the format `{name}` is not proven on real weights. Open point: {open_point} "
        f"{NOTHING} Use a weight set in a format whose reading is proven.{check}"), "format_not_proven")


def refuse_damaged(tensor: str, expected: str, found: str, *, file: str = "") -> NoReturn:
    """A shape, a table, a code or a hash breaks the rule of the format."""
    raise FormatRefusalError(refusal(
        RefusalClass.PHYSICS,
        f"{_tensor(file, tensor)} does not follow its format. Expected: {expected}. Found: {found}. {NOTHING} "
        "Use another copy of the file, or another weight set."), "damaged_weight_file")


def refuse_missing_companion(companion: str, holds: str, effect: str) -> NoReturn:
    """A file beside the weights is missing, and the result would be wrong without it."""
    raise FormatRefusalError(refusal(
        RefusalClass.PHYSICS,
        f"The file `{companion}` is missing. It holds {holds}. Without it {effect}. {NOTHING} "
        "Use the complete weight set, with this file beside the weights."), "missing_companion_file")


def refuse_other_version(repository: str, known: Sequence[str], found: str) -> NoReturn:
    """The headers fit a known set, but the hash is another version."""
    raise FormatRefusalError(refusal(
        RefusalClass.PHYSICS,
        f"The headers fit the weight set `{repository}`, but the file is another version ({found}). "
        f"The proof and the measured error belong to one version only. {NOTHING} "
        f"Use a known version instead: {', '.join(known)}."), "other_version")


def refuse_closed(repository: str, why: str, instead: str = "") -> NoReturn:
    """A payload in a form that nobody documents. ``instead`` is another set with the same content."""
    other = f"`{instead}`, which holds the same content" if instead else "a weight set in a documented format"
    raise FormatRefusalError(refusal(
        RefusalClass.PHYSICS,
        f"`{repository}` cannot be read. {why} {NOTHING} Use {other}."), "closed_weight_format")
