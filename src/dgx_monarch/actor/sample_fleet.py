"""The sample endpoint's body as a fleet runs it: ``sample_protocol.run_sample`` with an FSDP vote.

FSDP takes no readiness exchange. A rank that fails or is cancelled before its
failure vote is spent votes once, one flag, in the next exchange its peers
reach (the adoption vote, the compile agreement or the guard's), which reads it
as the peer's failure or cancel; a peer that raises before that exchange votes
too, so the two votes meet and neither waits. The load-plan vote comes earlier
and does not spend it while every rank goes on
(``partial_load_guard.fsdp_plan_verdict``): a load that fails after a plan all
agreed on still votes. After any later exchange the peers are past that point
and the rank votes nothing. A whole-model topology crosses its readiness flag
instead, inside ``run_sample``.

A rank that fails after those exchanges, inside a step, has no vote left to
cast, and Monarch gives the driver no answer until every rank has one. So every
failure that is not a cancel is also told to the driver at once
(``tell_driver``), after the vote: a vote can wait for a peer that still loads,
and the driver's grace must not run out meanwhile.
"""
from __future__ import annotations

import socket
from typing import Any

from .. import rank_failure
from ..error_utils import failure_text, safe_call
from ..log import get_logger
from ..refusal import parse_leading_refusal_tag
from . import cancel_agreement, cond_batch_agreement, partial_load_guard, render_stage

log = get_logger(__name__)

_TOLD = "_dgxm_failure_told"  # on the render's cancel event: its body reported the failure


def run_sample_in_fleet(worker: Any, request: dict, progress_port: Any, cancel_event: Any, **seams: Any) -> dict:
    """``run_sample``, and this rank's vote and report where a fleet would otherwise wait for it."""
    from .sample_protocol import run_sample

    partial_load_guard.begin_render()
    render_stage.begin()
    try:
        return run_sample(worker, request, progress_port, cancel_event, **seams)
    except Exception as exc:
        from .sampling import RenderCancelledError

        cancelled = isinstance(exc, RenderCancelledError)
        if (int(getattr(worker, "world", 0) or 0) > 1 and bool((getattr(worker, "topology", {}) or {}).get("fsdp"))
                and not partial_load_guard.exchanged()):
            if cancelled:
                cancel_agreement.cross_cancel(worker, exc)
            else:
                partial_load_guard.vote_prepare_failed(False)
        if not cancelled:
            tell_driver(worker, progress_port, exc, cancel_event)
        raise


def tell_driver(worker: Any, progress_port: Any, exc: Exception, cancel_event: Any, *, began: bool = True) -> None:
    """Report this rank's failure on the progress port and in its journal, once a render; never raises.

    Only a rank of a fleet: with one rank the call's own answer is as quick.
    It runs before the failure's cleanup, whose cache release and context probe
    can wait on a collective a peer never joined. The report names the ranks
    that need this one: every other rank until the partial-load guard passed on
    the render's last preparation (two checkpoints on a rank prepare twice;
    ``began`` is False for a failure ahead of the body, which every peer still
    enters), then the ranks that share its model calls, which pure data
    parallelism has none of, and nobody once the sampler returned. No vote is
    cast for a failure between the readiness exchange and the guard: a peer may
    next reach the compile, the adoption or the guard's exchange, which send
    different counts, and a vote of the wrong count would itself hang the fleet.
    """
    try:
        world = getattr(worker, "world", None)
        if type(world) is not int or world < 2 or getattr(cancel_event, _TOLD, False):
            return
        if cancel_event is not None:
            setattr(cancel_event, _TOLD, True)
        rank = int(getattr(worker, "rank", 0) or 0)
        waiting: tuple[int, ...]
        if began and render_stage.sampled():
            waiting = ()
        elif began and render_stage.passed():
            waiting = cond_batch_agreement.ranks_that_share_calls(getattr(worker, "topology", {}) or {}, world, rank)
        else:
            waiting = tuple(peer for peer in range(world) if peer != rank)
        if progress_port is not None:
            try:
                progress_port.send(rank_failure.message(rank, socket.gethostname(), exc, waiting))
            except BaseException as err:  # a native panic is no Exception
                safe_call(log.debug, "failure report not sent: %r", err)
        _journal(exc)
    except BaseException as err:  # A report must never replace the failure it reports.
        safe_call(log.debug, "failure report not made: %r", err)


def _journal(exc: Exception) -> None:
    """Name the cause in this box's journal: with its traceback, or in one line for a refusal."""
    if getattr(exc, rank_failure.JOURNALED, False):
        return
    if parse_leading_refusal_tag(failure_text(exc)) is not None:
        log.warning("this rank refused the render: %r", exc)
    else:
        log.error("this rank failed inside a render: %s", rank_failure.words(exc), exc_info=exc)
