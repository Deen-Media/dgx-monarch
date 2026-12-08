"""The capacity quote's "could not be asked" refusals, and which of them is a stalled host.

Kept out of ``capacity_agreement`` for that module's line limit; it raises both and
re-exports both names. Leaf module: standard library only.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class FleetQuoteUnavailableError(RuntimeError):
    """The fleet could not be asked, so nothing about the load is known.

    It stays outside the stock-load capacity family: a liveness fault must never
    be recorded as a capacity verdict.
    """


class FleetQuoteStalledError(FleetQuoteUnavailableError):
    """Every rank that gave no price said why: its I/O thread is stalled on a stuck read.

    The same class C refusal with the same words for the user. The type is for
    an identity check: a proof render's dispatch asks the quote first, and a
    Worker whose I/O thread is held answers "stalled" there at once, so this is
    the usual way a stuck read reaches a ceremony. It is a fault of that host
    and on the closed list of fleet faults (``nodes/gate_fleet_types``). A rank
    that did not answer in time is not this: a Worker made deaf by the path
    under test must still be read against that path, so one such rank among the
    silent ones keeps the plain refusal.
    """


def only_stalled(answers: Sequence[Any], silent: Sequence[Any], world: int,
                 disagree: dict[str, list[int]]) -> bool:
    """Whether a refused quote is refused for stalled I/O threads and nothing else.

    Every rank answered once, the ranks that priced agree on the bytes, and each
    rank that gave no price reported the stall itself.
    """
    ranks = [answer.rank for answer in answers]
    return (bool(silent) and all(answer.stalled for answer in silent)
            and len(answers) == world and len(set(ranks)) == len(ranks) and not disagree)
