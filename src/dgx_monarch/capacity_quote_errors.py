"""The capacity quote's "could not be asked" refusals, and which of them is a fault of the fleet.

Kept out of ``capacity_agreement`` for that module's line limit; it raises both and
re-exports both names. Standard library only at import; ``fleet_faults`` reads a
failed rank's error with the identity check's own reader, imported when it runs.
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
    """Every rank that gave no price met a fault of its host, not of the load.

    Each such rank reported that a stuck read holds its I/O thread, or failed
    with a type on the closed list of fleet faults (a Worker lost, say). The
    type keeps the name of its first case, the stall. It is the same class C
    refusal with the same words for the user. The type is for an identity
    check, whose proof render's dispatch asks the price before the file
    identity: it is on the closed list of fleet faults
    (``nodes/gate_fleet_types``), and ``faults`` names what each silent rank
    met, in rank order. A rank that did not answer in time, or failed with any
    other type, is not this: a Worker made deaf or broken by the path under test
    must still be read against that path, so one such rank among the silent
    ones keeps the plain refusal. ``reads`` identifies the stuck read of each
    silent rank, and is empty unless every one of them named its own.
    """

    def __init__(self, *args: object, faults: Sequence[str] = (), reads: Sequence[str] = ()) -> None:
        super().__init__(*args)
        self.faults = tuple(faults)
        self.reads = tuple(reads)


def stuck_reads(silent: Sequence[Any]) -> tuple[str, ...]:
    """The stuck read each silent rank met, or nothing when one met another fault or named none.

    Asked only once ``fleet_faults`` has placed every rank, so its reader imports.
    """
    from .nodes.gate_retest import fleet_fault_cause

    reads: list[str] = []
    for answer in silent:
        named = ((answer.stuck_read,) if answer.stalled
                 else getattr(fleet_fault_cause(answer.failure), "reads", ()))
        if not any(named):
            return ()
        reads.extend(named)
    return tuple(reads)


def fleet_faults(answers: Sequence[Any], silent: Sequence[Any], world: int,
                 disagree: dict[str, list[int]]) -> tuple[str, ...]:
    """What each silent rank met, when a refused quote is refused for faults of the fleet alone.

    Every rank answered once, the ranks that priced agree on the bytes, and each
    rank that gave no price reported the stall itself or failed with an error the
    identity check reads as a fault of the fleet (``gate_retest.fleet_fault``,
    the reader of every other call of a ceremony). Otherwise, or when that reader
    cannot be imported, the empty tuple: an error nobody can place is no fault of
    the fleet.
    """
    ranks = [answer.rank for answer in answers]
    if not silent or len(answers) != world or len(set(ranks)) != len(ranks) or disagree:
        return ()
    try:
        from .nodes.gate_fleet_types import fault_name
        from .nodes.gate_retest import fleet_fault
    except Exception:  # the node package will not import: no reader, today's rule
        return ()
    met = []
    for answer in silent:
        failure = getattr(answer, "failure", None)
        if answer.stalled:
            met.append("IoThreadStalled")
        elif failure is not None and fleet_fault(failure):
            met.append(fault_name(failure))
        else:
            return ()
    return tuple(met)
