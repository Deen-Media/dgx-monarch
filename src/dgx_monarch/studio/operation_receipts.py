"""What an operation's receipt says of a refusal, of a failure's cause and of a command's printed lines."""
from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

from ..cli.receipt_sanitize import sanitize_note
from .contracts import StudioError

REFUSED = "Refused before any change; review again."
# What a check or a backend ends in when it fails; a command that ran into its time limit is none of the first three.
FAULTS = (OSError, ValueError, RuntimeError, subprocess.SubprocessError)
OUTPUT_BYTES = 262144
OUTPUT_LINES = 200
# Far more of one line than a cleaned note keeps, and little enough to clean at once.
LINE_CHARACTERS = 4096


def refused(action: str, exc: StudioError) -> tuple[str, dict[str, Any]]:
    """The state and receipt of an action that a check refused before it changed anything."""
    return "failed", {"source": "studio", "action": action,
                      "refusal": {"code": exc.code, "message": str(exc)}, "recovery": REFUSED}


def cause(exc: BaseException) -> str:
    """An exception's own words, cleaned and bounded; its type's name when it has none."""
    return sanitize_note(str(exc).strip() or type(exc).__name__)


def not_checked(exc: BaseException) -> StudioError:
    """The refusal of an action whose last check before any change ended in an error of its own."""
    return StudioError("operation_changed", f"The check just before the action failed: {cause(exc)}", 409)


@contextmanager
def last_check() -> Iterator[None]:
    """Hold only what is read before any change: an error in here is a refusal, with its cause."""
    try:
        yield
    except StudioError:
        raise
    except FAULTS as exc:
        raise not_checked(exc) from exc


async def drain(stream: Any) -> tuple[bytes, int]:
    """Read a child's stream to its end: its last 256 KiB, and how many bytes it wrote in all."""
    kept, total = bytearray(), 0
    while stream is not None and (chunk := await stream.read(8192)):
        total += len(chunk)
        kept += chunk
        del kept[:-OUTPUT_BYTES]
    return bytes(kept), total


def _labels(hosts: Iterable[str]) -> dict[str, str]:
    """Words for the names that the note cleaner would redact.

    It redacts host names of common shapes, such as every ``spark-`` name, so a
    fleet's lines would no longer say which host they are about. Those hosts
    are named by their place in cluster.toml; the other names stay. The Worker
    unit goes without its suffix, which systemctl accepts, because the cleaner
    takes the full name for a host's.
    """
    labels = {"dgxm-worker.service": "dgxm-worker"}
    for place, name in enumerate(hosts, 1):
        if sanitize_note(f"{name}: up") != f"{name}: up":
            labels[name] = f"host {place}"
    return labels


def printed_lines(output: bytes, hosts: Iterable[str] = (), *, total: int | None = None) -> dict[str, Any]:
    """The last lines a command printed, each cleaned, and whether they are all it printed.

    ``total`` is how many bytes the command wrote when ``output`` may hold only
    the last of them.
    """
    lines = output.decode("utf-8", "replace").splitlines()
    cut = total is not None and total > len(output)
    if cut:
        lines = lines[1:]  # it may start in the middle of a line
    lines = [line for line in lines if line.strip()]
    labels = _labels(hosts)
    names = "|".join(re.escape(name) for name in sorted(labels, key=len, reverse=True))
    # Not inside a Worker address, which the cleaner hides whole; an IPv6 address stands in brackets there.
    known = re.compile(rf"(?<![\w.-])(?<!//)(?<!//\[)(?:{names})(?![\w-]|\.\w)")
    return {"lines": [sanitize_note(known.sub(lambda match: labels[match[0]], line[:LINE_CHARACTERS]))
                      for line in lines[-OUTPUT_LINES:]],
            "complete": not cut and len(lines) <= OUTPUT_LINES}
