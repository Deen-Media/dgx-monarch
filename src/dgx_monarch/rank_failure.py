"""What a rank that failed inside a render tells the driver, before its peers can answer.

Monarch answers a collective call only once every rank has replied, and a rank
whose peer raised inside a step they share waits in that step's collective for
good. So a rank of a fleet also says so on the render's progress port, which
waits for no other rank (``actor/sample_fleet.tell_driver``). The pump keeps
the report (``progress.ProgressReceiver.failures``), and the two waits for a
sample (``mesh_lease.collect_with_liveness``, ``sample_drain.wait``) read it
here. A report names the ranks that need the failed one, and while one of them
has not reported a failure of its own, they get a short grace to answer. They
usually do (a vote, or the same error on every rank), and then the Worker's own
error comes out as it always did, with its type. Past the grace the wait raises
``RankFailedError``. A failure that no rank waits for sets no grace: a whole
data-parallel group that fails alike leaves the other groups to finish. Once
every rank has reported, the same grace runs from the last report, since a
cleanup can wait for good on an exchange its rank had already queued.

The report is diagnosis, never authority: it carries words, no refusal class
and no exception, and the readers that know a remote error by its class name
skip it (``names_remote_class``), so nothing downstream can take it for a typed refusal
or a fault of the fleet (``nodes/gate_retest.NOT_FLEET_FAULTS``).
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from . import box_names
from .error_utils import failure_summary, failure_text, safe_call
from .log import get_logger
from .refusal import escape_body_tags, read_rank, untagged

log = get_logger(__name__)

# The message's key on the progress channel; no leader's step or done carries it.
KEY = "dgxm_rank_failed"
# Set on an exception whose cause this rank's journal already names (rank_readiness.not_ready).
JOURNALED = "_dgxm_journaled"
# How long the ranks that need a failed one may take to answer, counted from the
# latest report among them (each rank reports once, so the wait has an end). The
# report leaves before that rank's cleanup, and on the pair a refusal both ranks
# raised reached the driver 2.3 s after the failing line in the journal, cleanup,
# gc and context probe included. The rest is room for a peer that meets the same
# error later, after a first compile say. Too short costs a fleet that was about
# to answer, and its loaded model: a cleanup first waits for the GPU's queue, so
# errors deep in a very heavy step can take longer. The error still names the
# cause then. Too long costs only these seconds. It must not be shorter than
# mesh_lease._STALL_SLICE_S: the slice under way when the report lands then ends
# inside the grace, and the next one is cut to its end.
GRACE_S = 30.0
# An answer that came in before this wait began still gets this long to be read.
_READ_S = 5.0
_WORDS_LIMIT = 600
_CUT = " (cut)"


class RankFailedError(RuntimeError):
    """One rank failed inside a render, and the ranks that need it never answered, or all failed and none did.

    Its own type, neither a stall (the cause is known) nor the Worker's error
    (that object never arrived): the driver retires the fleet for it as for a
    stall, and an identity check reads it as it reads any Worker's error.
    """


def names_remote_class(exc: BaseException, name: str) -> bool:
    """Whether a Monarch-wrapped failure names the class ``name``, which a rank's report only does in words."""
    return not isinstance(exc, RankFailedError) and name in failure_summary(exc)


@dataclass(frozen=True)
class Report:
    """One rank's failure as the driver keeps it; ``waiting``: the ranks whose next exchange needs it."""

    rank: int
    host: str
    words: str
    waiting: tuple[int, ...]
    at: float


@dataclass(frozen=True)
class Unanswered:
    """A reported failure, the waiting ranks that still owe an answer (none once every rank failed), and the end."""

    report: Report
    owing: tuple[int, ...]
    end: float


# What the driver's wait reads: every failure the ranks of this render reported, in the order they came.
Reports = Callable[[], Sequence[Report]]


def words(exc: BaseException) -> str:
    """The class and text of ``exc`` on one line, bounded, with nothing a parser reads.

    That is no refusal tag, no rank mark and no consent block, which only a
    refusal that answers its call may carry.
    """
    from .consent_descriptor import DESCRIPTOR_BEGIN

    prose = read_rank(failure_text(exc))[0].split(DESCRIPTOR_BEGIN, 1)[0]
    text = " ".join(escape_body_tags(untagged(prose)).split())
    said = f"{type(exc).__name__}: {text}" if text else type(exc).__name__
    return said if len(said) <= _WORDS_LIMIT else said[:_WORDS_LIMIT - len(_CUT)].rstrip() + _CUT


def note_journaled(exc: BaseException) -> None:
    """Mark ``exc`` as named in this rank's journal, so its report does not name it twice."""
    try:
        setattr(exc, JOURNALED, True)
    except Exception:  # an exception that takes no attribute is journaled again
        pass


def message(rank: int, host: str, exc: BaseException, waiting: Iterable[int]) -> dict:
    """The report as it crosses the progress port."""
    return {KEY: {"rank": int(rank), "host": str(host), "error": words(exc),
                  "waiting": [int(peer) for peer in waiting]}}


def read(msg: Any) -> Report | None:
    """The report in a progress message, stamped with its arrival, or None; never raises."""
    try:
        said = msg[KEY]
        return Report(int(said["rank"]), str(said["host"]), str(said["error"]),
                      tuple(int(peer) for peer in said["waiting"]), time.monotonic())
    except Exception as err:
        log.debug("could not read a rank's failure report (%r)", err)
        return None


def unanswered(handle: Any, failures_fn: Reports | None, since: float) -> Unanswered | None:
    """The failure whose waiting ranks run out of time first, or None while no grace runs.

    A rank that reported its own failure waits for nobody: its answer follows
    its cleanup. That cleanup gets the grace too once every rank of ``handle``
    has reported, when no rank is left that could still render. ``since`` is
    when this wait began.
    """
    reports = () if failures_fn is None else tuple(failures_fn())
    told = {report.rank for report in reports}

    def end(latest: float) -> float:
        return max(latest + GRACE_S, since + min(_READ_S, GRACE_S))

    if reports and len(told) == _world(handle):
        return Unanswered(reports[0], (), end(max(report.at for report in reports)))
    found = []
    for report in reports:
        owing = tuple(rank for rank in report.waiting if rank not in told)
        if owing:
            latest = max(other.at for other in reports if other is report or other.rank in report.waiting)
            found.append(Unanswered(report, owing, end(latest)))
    return min(found, key=lambda one: one.end, default=None)


def grace_left(handle: Any, failures_fn: Reports | None, since: float) -> float:
    """Seconds until ``raise_if_unanswered`` raises; infinite while no grace runs."""
    one = unanswered(handle, failures_fn, since)
    return math.inf if one is None else max(one.end - time.monotonic(), 0.0)


def raise_if_unanswered(handle: Any, failures_fn: Reports | None, since: float) -> None:
    """Raise ``RankFailedError`` once a reported failure has gone unanswered for the grace."""
    one = unanswered(handle, failures_fn, since)
    if one is None or time.monotonic() < one.end:
        return
    names = _names(handle)
    owing = box_names.join(names[rank] if 0 <= rank < len(names) else f"rank {rank}" for rank in one.owing)
    needs, has = ("needs", "has") if len(one.owing) == 1 else ("need", "have")
    silence = (f"{box_names.opening(owing)} {needs} that Worker for a step that they share and {has} not answered"
               if owing else "Every Worker of this render failed, and no answer came")
    failed = RankFailedError(
        f"{cause(handle, one.report)}. {silence}, so the driver stopped waiting. This render is lost. The next "
        "render starts new Worker processes, which load the model again. The Worker journal of a box that "
        "failed names its error, with a traceback unless it is a refusal or a failed load "
        "(docs/TROUBLESHOOTING.md #86).")
    # The render's error can show only once the old fleet has stopped, which a stranded rank draws out.
    safe_call(log.warning, "%s", failed)
    raise failed from None


def first_cause(handle: Any, failures_fn: Reports | None) -> str:
    """The first reported failure as a sentence that ends a stall's text, or nothing."""
    reports = () if failures_fn is None else tuple(failures_fn())
    return f" {cause(handle, reports[0])}." if reports else ""


def cause(handle: Any, report: Report) -> str:
    """'On the sibling, this render failed: <the error>', with no full stop."""
    names = _names(handle)
    box = names[report.rank] if 0 <= report.rank < len(names) else report.host
    where = box_names.on_box(box)
    return f"{where}{'this' if where else 'This'} render failed: {report.words.rstrip('. ')}"


def _world(handle: Any) -> int:
    return int(getattr(handle, "world", 0) or 0)


def _names(handle: Any) -> list[str]:
    try:
        return box_names.fleet_labels(handle, _world(handle))
    except Exception as err:  # Wording must never replace the failure it words.
        log.debug("could not name the boxes of a failed render (%r)", err)
        return []
