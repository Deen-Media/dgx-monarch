"""A withdrawn identity-gate retest: the row that withdraws one, and the reader's pairing.

A ceremony opens a retest with one RETESTING row before its first side effect,
so a crash leaves a denial and never the PASS it was re-examining. A fault of
the fleet (a lost or restarted Worker, an undeliverable call, a mesh torn down
under it) is no verdict about the model, so a ceremony such a fault cut short
before any comparison counted against the model withdraws its retest with one
appended WITHDRAWN row (``nodes/gate_retest``). The ledger stays append-only.

``drop_withdrawn`` reads the pair as if that retest never ran: it drops a
withdrawal and the RETESTING row it names only when the two agree on the
combination, the artifacts, the ComfyUI commit, the gate protocol, the package
version, the package source and the exact list of contexts. Anything else
drops the withdrawal alone, so the RETESTING denial stands. A process killed
between the two rows leaves that denial too.

The row's key sits in the audit namespace, so a build that does not know it
reads an audit row: never a trust row and never a match for a combination, and
the RETESTING denial stands there as well. Leaf module: standard library only.
"""
from __future__ import annotations

import re
from typing import Any

WITHDRAWN = "WITHDRAWN"
KEY_PREFIX = "audit:retest-withdrawn:"
RETEST_ID = "retest_id"
WITHDRAWS = "withdraws"
# ``GateLedger.withdraw_retest``'s third answer, beside True and False: the row is
# in the ledger and readers pair it, but the directory sync after it failed, so a
# power cut could lose it (the RETESTING denial would then stand).
NAME_NOT_DURABLE = "written, name not known durable"
# The fields a withdrawal must carry exactly as its RETESTING row wrote them.
_PAIRED = ("artifacts", "comfy", "gate_protocol", "dgx_monarch", "dgx_source", "blocked_contexts")
_ID = re.compile(r"[0-9a-f]{32}")


def withdrawal_row(retest: dict[str, Any], detail: dict[str, Any], when: str) -> dict[str, Any]:
    """The WITHDRAWN row for one RETESTING row as it was written."""
    return {**detail, "key": KEY_PREFIX + str(retest["key"]), "verdict": WITHDRAWN,
            WITHDRAWS: retest[RETEST_ID], "time": when,
            **{field: retest[field] for field in _PAIRED}}


def _withdraws(entry: dict[str, Any]) -> str | None:
    """The retest id a well-formed withdrawal names, or None."""
    if entry.get("verdict") != WITHDRAWN or not str(entry.get("key", "")).startswith(KEY_PREFIX):
        return None
    named = entry.get(WITHDRAWS)
    return named if isinstance(named, str) and _ID.fullmatch(named) else None


def drop_withdrawn(entries: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
    """``entries`` without any withdrawal, nor any RETESTING row one withdraws exactly."""
    retests = {entry.get(RETEST_ID): (line, entry) for line, entry in entries
               if entry.get("verdict") == "RETESTING" and isinstance(entry.get(RETEST_ID), str)}
    dropped: set[int] = set()
    for line, entry in entries:
        if entry.get("verdict") != WITHDRAWN:
            continue
        dropped.add(line)
        paired = retests.get(_withdraws(entry))
        if (paired is not None and paired[0] < line
                and KEY_PREFIX + str(paired[1].get("key")) == entry.get("key")
                and all(paired[1].get(field) == entry.get(field) for field in _PAIRED)):
            dropped.add(paired[0])
    return [(line, entry) for line, entry in entries if line not in dropped]
