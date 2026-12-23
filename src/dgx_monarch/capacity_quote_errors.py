"""The capacity quote's "could not be asked" refusals, and which of them is a fault of the fleet.

Kept out of ``capacity_agreement`` for that module's line limit; it raises both and
re-exports both names. Only the standard library and the box names at import;
``fleet_faults`` reads a failed rank's error with the identity check's own reader,
imported when it runs.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from . import box_names

_NEEDS_EVERY_RANK = (
    "this render needs every rank to price the load before any rank allocates"
)
_NOTHING_LOADED = (
    "Nothing was loaded on any rank. If the driver found a Worker lost, it stops the fleet and the "
    "next render attaches a fresh one. Otherwise, if a rank did not answer, click Reset attached mesh "
    "in the DGX Monarch panel. Then queue again. This refusal is capacity-protective (class C)."
)
# A shared deadline can leave a question less than the loader gives the same one
# (nodes/old_model_clear.LOADER_QUOTE_DEADLINE_S). Silence that short says nothing about the box.
_FAIR_WAIT_S = 10.0
_ASKED_LATE = (
    "This render's earlier checks had used the rest of the time they share with "
    "this answer, so a rank that ran out of time may be slow and not gone. Nothing was "
    "loaded on any rank. If the driver found a Worker lost, it stops the fleet and "
    "the next render attaches a fresh one. Queue again. If a rank "
    "is named again, click Reset attached mesh in the DGX Monarch panel, then "
    "queue again. This refusal is capacity-protective (class C)."
)
NO_ANSWER = "did not answer in time"
# What a silent rank left unanswered in a two-model render's own rounds, which share the price's deadline.
_SILENT_ROUNDS = {
    "dual_bake_prequote": "did not answer the LoRA bake check in time",
    "artifact_identity": "did not confirm its model files in time",
}
# A rank silent for any other reason, such as an error or a stuck read, was not short of time.
_RAN_OUT_OF_TIME = frozenset({NO_ANSWER, *_SILENT_ROUNDS.values()})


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


def _unavailable_text(answers: Sequence[Any], silent: Sequence[Any], world: int,
                      disagree: dict[str, list[int]], deadline_s: float) -> str:
    """Why the fleet could not be asked, naming each box that did not answer and each that did.

    ``deadline_s`` is the time this question had, not the whole of a deadline it shared.
    """
    if silent:
        named = "; ".join(f"{answer.where} {answer.silent}" for answer in silent)
        heard = box_names.opening("; ".join(
            f"{answer.where} answered in {answer.elapsed_s:.2f} s"
            for answer in answers if not answer.silent))
        asked = (f"{_NEEDS_EVERY_RANK}, and {named} (deadline {round(deadline_s, 1):g} s). "
                 f"{heard or 'No other rank answered either'}.")
        if deadline_s < _FAIR_WAIT_S and any(answer.silent in _RAN_OUT_OF_TIME for answer in silent):
            return f"{asked} {_ASKED_LATE}"
        return (
            f"{asked} A rank that cannot "
            "answer a memory question in that time is starved or gone, and "
            "placing a checkpoint beside it is how a box stops answering at "
            f"all. {_NOTHING_LOADED}")
    if disagree:
        return (
            "this render needs every rank to price the same bytes, and the "
            f"ranks report different checkpoint file sizes ({disagree!r}, in "
            "bytes per slot), so the worker hosts hold different files under "
            f"the same checkpoint name. {_NOTHING_LOADED} Stage the same "
            "artifact on every host first.")
    named = ", ".join(answer.where for answer in sorted(answers, key=lambda a: a.rank))
    return (
        f"{_NEEDS_EVERY_RANK}, and the fleet of {world} returned "
        f"{len(answers)} answers, from {named}. A rank inventory "
        "that is short or duplicated cannot say what the leanest box holds. "
        f"{_NOTHING_LOADED}")


def refuse_silent_round(guard: Any, endpoint: str, observed: Mapping[int, Any], started: float, now: float) -> None:
    """Refuse a two-model render's receipt or file check that a rank left unanswered at the deadline.

    These rounds and the price share one deadline, so a rank that is starved or
    gone can go silent in any of them. The refusal is the price's own, and names
    the box, whichever round met it. A spent deadline with every answer in stays
    the caller's to raise, and so does a missing answer before the deadline.
    """
    from . import capacity_agreement

    if now < guard.deadline:
        return
    answers = []
    for rank, (box, gpu) in enumerate(box_names.fleet_boxes(guard.handle, guard.world)):
        seen = observed.get(rank)
        failure = None if seen is None else seen.failure
        if seen is None or isinstance(failure, TimeoutError):
            silent, failure = _SILENT_ROUNDS[endpoint], None
        else:
            silent = "" if failure is None else f"failed to answer ({type(failure).__name__})"
        answers.append(capacity_agreement.RankAnswer(
            rank, silent=silent, failure=failure, elapsed_s=0.0 if seen is None else seen.elapsed, box=box, gpu=gpu))
    if any(answer.silent for answer in answers):
        capacity_agreement._require_coverage(answers, guard.world, guard.deadline - started, None, None)
