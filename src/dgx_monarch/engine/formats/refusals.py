"""The refusals of the format readers, with the words a user reads.

Two refusal classes are used (``dgx_monarch.refusal``): unproven, where the
file may be fine and we cannot tell, and known wrong, where reading it would
give a wrong result. There is no fallback to a similar reader and no setting
that forces one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from dgx_monarch.refusal import RefusalClass

CODES: Final = {
    "unknown_weight_format": RefusalClass.UNPROVEN,
    "unclear_weight_format": RefusalClass.UNPROVEN,
    "format_not_proven": RefusalClass.UNPROVEN,
    "other_version": RefusalClass.UNPROVEN,
    "damaged_weight_file": RefusalClass.KNOWN_WRONG,
    "missing_companion_file": RefusalClass.KNOWN_WRONG,
    "closed_weight_format": RefusalClass.KNOWN_WRONG,
}
NOTHING = "Nothing was loaded."


class FormatRefusalError(RuntimeError):
    """A weight file that is not read. ``code`` says why and ``text`` tells the user."""

    def __init__(self, code: str, text: str) -> None:
        self.code = code
        self.refusal_class = CODES[code]
        self.text = text
        super().__init__(code, text)

    def __str__(self) -> str:
        return self.text


def _tensor(file: str, tensor: str) -> str:
    return f"`{file}`: tensor `{tensor}`" if file else f"Tensor `{tensor}`"


def unknown_format(tensor: str, readable: Sequence[str], *, file: str = "", named: str = "",
                   dtype: str = "", shape: Sequence[int] = ()) -> FormatRefusalError:
    """No card matches. ``named`` is the format name in the marker, if there is one."""
    if named:
        what = f"is stored as `{named}`. This engine cannot read that format."
    else:
        what = (f"has type {dtype or 'unknown'} and shape {list(shape)}, and the file does not name its format. "
                "This engine does not recognise it.")
    return FormatRefusalError(
        "unknown_weight_format",
        f"{_tensor(file, tensor)} {what} {NOTHING} It can read: {', '.join(readable)}.")


def unclear_format(tensor: str, readings: Sequence[str], decides: str, *, file: str = "") -> FormatRefusalError:
    """More than one card matches. ``decides`` is what in the file would settle it."""
    return FormatRefusalError(
        "unclear_weight_format",
        f"{_tensor(file, tensor)} can be read in {len(readings)} ways: {'; '.join(readings)}. "
        f"The file does not say which one is right. {decides} {NOTHING}")


def not_proven(name: str, open_point: str, command: str = "") -> FormatRefusalError:
    """The format is known, but nobody has proven our reading on real bytes.

    ``command`` is the one that compares two experts, if there is a file to run it on.
    """
    check = f" This command compares two experts with the original weights: {command}" if command else ""
    return FormatRefusalError(
        "format_not_proven",
        f"Our reading of the format `{name}` is not proven on real weights. Open point: {open_point} "
        f"{NOTHING}{check}")


def damaged(tensor: str, expected: str, found: str, *, file: str = "") -> FormatRefusalError:
    """A shape, a table, a code or a hash breaks the rule of the format."""
    return FormatRefusalError(
        "damaged_weight_file",
        f"{_tensor(file, tensor)} does not follow its format. Expected: {expected}. Found: {found}. {NOTHING}")


def missing_companion(companion: str, holds: str, effect: str) -> FormatRefusalError:
    """A file beside the weights is missing, and the result would be wrong without it."""
    return FormatRefusalError(
        "missing_companion_file",
        f"The file `{companion}` is missing. It holds {holds}. Without it {effect}. {NOTHING}")


def other_version(repository: str, known: Sequence[str], found: str) -> FormatRefusalError:
    """The headers fit a known set, but the hash is another version."""
    return FormatRefusalError(
        "other_version",
        f"The headers fit the weight set `{repository}`, but the file is another version ({found}). "
        f"Known versions: {', '.join(known)}. The proof and the measured error belong to one version only. {NOTHING}")


def closed_format(repository: str, why: str, instead: str = "") -> FormatRefusalError:
    """A payload in a form that nobody documents."""
    other = f" The same content is in `{instead}`." if instead else ""
    return FormatRefusalError(
        "closed_weight_format", f"`{repository}` cannot be read. {why}{other} {NOTHING}")
