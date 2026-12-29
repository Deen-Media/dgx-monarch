"""Exchange post-load readiness before non-FSDP sampling collectives.

Capacity agreement precedes allocation, so memory changes, file errors, and
identity failures can still stop one rank during loading. Without another
exchange, healthy ranks would enter ``partial_load_guard.check`` and wait for
the failed peer until the process-group timeout.

Each rank joins ``partial_load_guard.all_ranks_true`` with its load outcome.
Failed ranks then re-raise their local cause; healthy ranks proceed only when
all are ready, otherwise raising ``PeerLoadFailureError``. This covers dm-cfg2
through ``dm_cfg2_residency`` and every other non-FSDP multi-rank topology.
Even ranks loading identical checkpoints can fail independently.

The topology predicate must be raise-free and rank-identical. No earlier
collective may run between loading and this exchange. FSDP is excluded because
its load can contain collectives; a readiness exchange could then meet a
different collective on a peer. An FSDP rank that fails before sampling votes
instead in the first one-flag exchange its peers reach
(``partial_load_guard.vote_prepare_failed``), so they refuse rather than wait.

The exchange inherits the default group's timeout (``nccl_timeout_s``, 600 s
by default). It promptly releases peers only when every rank can join. A dead
rank is handled by driver supervision or the sample stall budget; a rank that
cannot allocate the readiness flag preserves its original error while peers
may wait for the group timeout. See docs/TROUBLESHOOTING.md #86.
"""
from __future__ import annotations

import threading
from typing import Any, NoReturn

from .. import rank_failure
from ..log import get_logger
from ..refusal import RefusalClass, mark_rank, refusal
from . import effective_sampling, partial_load_guard

log = get_logger(__name__)

# This rank's count of Linears under the shared NVFP4 activation scale, noted
# by the sample path just before the exchange and consumed by it: render
# lifetime, per thread.
_NOTED = threading.local()


class SharedScaleDisagreementError(RuntimeError):
    """Typed cross-rank refusal: the ranks' plans of wrapped NVFP4 Linears differ."""


def note_shared_scale(wrapped: Any) -> None:
    """Note this rank's shared-scale reduction plan (or legacy count) for the next exchange.

    Each wrapped Linear issues one max all-reduce per call
    (adapters/quant_activation_scale.py), so ranks with different counts,
    projections, order, slots, or reducer groups would issue mismatched
    collectives and stall or corrupt scales.
    """
    _NOTED.wrapped = wrapped


def _agree_on_shared_scale(plan: Any) -> None:
    """Refuse, class P, on every rank alike when shared-scale plans differ."""
    from ..adapters.quant_scale_plan import disagreement_reason, encode_plan_words

    reduced = partial_load_guard.all_ranks_min(encode_plan_words(plan))
    cause = disagreement_reason(reduced)
    if cause is None:
        return
    raise SharedScaleDisagreementError(refusal(
        RefusalClass.PHYSICS,
        f"{cause}, so they would issue different max all-reduces and the render would "
        "stall at the first mismatch. This is a dgx-monarch fault, not a workflow "
        "setting: the driver sends every Worker the same shared_act_scale. Reset the "
        "attached mesh so the model loads again and report both Workers' journals. "
        "Use topology 'single' (mode=local with gpus_per_host=1) until it is fixed.",
    ))


def exchange_ready(local_ready: bool) -> bool:
    """Cross this rank's post-load readiness, and answer whether every rank is.

    One primitive for every topology's exchange, so the two shapes cannot drift
    into two different collectives. When every rank is ready, every rank then
    crosses its shared-scale plan identity (``note_shared_scale``) in one more
    small exchange and refuses on disagreement, and on cfg2 with two models the
    sampling settings of its own (``effective_sampling``). A rank that was not
    ready issues none of these, and neither does any peer, since all read the same flag.
    Off-group (world 1, no process group) it answers the local flag and issues
    nothing.
    """
    plan = getattr(_NOTED, "wrapped", 0)
    _NOTED.wrapped = 0
    sampling = effective_sampling.take()
    ready = partial_load_guard.all_ranks_true(local_ready)
    if ready:
        _agree_on_shared_scale(plan)
        effective_sampling.agree(sampling)
    return ready


def whole_model_topology(worker: Any) -> bool:
    """Whether every rank of this fleet must hold the whole model.

    Multi-rank and not FSDP is the whole rule. uly2, ring2, dp2 and cfg2 all put
    the entire checkpoint on every rank, the same premise ``partial_load_guard``
    refuses on when one rank holds it only partially. The module docstring says
    why this gate must be raise-free and rank-identical, and why FSDP is out.
    """
    topo = getattr(worker, "topology", {}) or {}
    if int(getattr(worker, "world", 0) or 0) < 2:
        return False
    return not bool(topo.get("fsdp"))


class PeerLoadFailureError(RuntimeError):
    """Typed cross-rank refusal: a peer rank did not become ready after its load.

    Raised on the healthy rank. The rank that failed raises its own error,
    whose class and text name the real cause on that box. As with
    ``partial_load_guard.PartialLoadDivergenceError``, the driver imports this
    module to unpickle a worker's exception, so the message is built at the
    raise, never at import.
    """


# Same wording rule as partial_load_guard.REFUSAL_TEXT: no host and no rank
# inside, because MIN carries agreement and not identity, and each worker
# journal names its own box's cause. Class P on this rank: no consent it could
# be offered would change the answer here; the failing box keeps its own class
# and its own card. Where the ranks crossed their own words after the MIN
# (``peer_failed``), the failing rank's cause and ``PEER_CAUSE_TAIL`` stand in
# place of this text.
PEER_LOAD_TEXT = (
    "a peer rank could not load or verify the model for this render. Every rank "
    "of this topology holds the whole model, so a per-box memory shortfall, a "
    "filesystem error, or a capacity wall that fired on one box after the fleet "
    "had already agreed can stop one rank while this one loaded cleanly. That "
    "box's worker journal names the cause and prints its own refusal. Nothing "
    "was sampled and no rank went on. Fix the cause on that box and run again, "
    "or run the same graph on a single box instead."
)


def ready_or_raise() -> None:
    """Release the fleet when every rank loaded, else refuse on every rank.

    Called by a rank whose own load and identity check passed, after the load
    and before the render's first collective.
    """
    # Logged before the exchange on every rank, as partial_load_guard.check
    # does: MIN erases which box was short, and without this line a fleet that
    # crossed the exchange looks the same in the journal as one where it never ran.
    log.info("rank readiness: this rank loaded; crossing the readiness flag")
    if exchange_ready(True):
        return
    raise PeerLoadFailureError(refusal(RefusalClass.PHYSICS, PEER_LOAD_TEXT))


def not_ready(local_error: Exception) -> NoReturn:
    """Tell every peer this rank failed, then re-raise the cause.

    The failed rank still joins the readiness exchange with a not-ready flag, so
    a healthy peer refuses at once instead of waiting out the group timeout; the
    re-raised error names the real fault in this box's journal.
    """
    log.warning(
        "load failed on this rank; refusing on every rank: %r", local_error)
    rank_failure.note_journaled(local_error)
    # The flag is best effort; the raise after it is not. The fault this seam
    # was built for is a memory wall on this box, the state most likely to
    # break the exchange's own one-element tensor or its NCCL buffer. Letting
    # that error through would hand the operator a CUDA or NCCL error in place
    # of the typed cause, and the peer, which gets no flag either way, would
    # wait out the group timeout regardless. So the local cause always wins.
    cross_not_ready()
    raise local_error


def cross_not_ready(journal: Any = None) -> None:
    """Cross this rank's not-ready flag, best effort, and journal (``journal``, else this module's log) what it did."""
    from .sampling import RenderCancelledError

    journal = journal or log
    try:
        exchange_ready(False)
    except RenderCancelledError:
        # The flag was crossed and met a peer's cancel: every rank stops here, none waits.
        journal.info("readiness flag crossed; a peer was cancelled, so every rank stops at this exchange")
    except Exception as exc:
        journal.warning(
            "readiness flag not crossed (%r); the peer will wait on the group "
            "timeout", exc)


# The close of the peer refusal where the failing rank's own cause leads it
# (``peer_failed``): the remedy that rank's own refusal gives. PEER_LOAD_TEXT
# speaks of a box it cannot name, which reads wrong after a cause that names it.
PEER_CAUSE_TAIL = (
    "Nothing was sampled and no rank went on. Reset the attached mesh so the "
    "model loads again, and turn lora_low_rss on (the default on a DGX Spark), "
    "which bakes at load time, or run the same graph on a single box instead."
)


def peer_failed(cause: str = "", rank: int | None = None, own: int | None = None) -> NoReturn:
    """Raise the healthy rank's refusal about a peer, for an exchange made outside this module.

    The pair's backup agreement crosses each rank's model after a free on the
    partial-load guard's exchange (``backup_agreement.settle``); a rank whose
    own model is right raises this where a peer's is not. Where the ranks also
    crossed their own words, ``cause`` is the failing rank's, in its words, and
    leads the text, then this rank's sentence and the failing rank's remedy
    (``PEER_CAUSE_TAIL``); ``rank`` marks the error with the failing rank, so
    the driver names that box, whichever rank's error it receives
    (``worker_box``).
    """
    who = "this rank" if own is None else f"rank {own}"
    lead = f"{cause.rstrip('.')}. The model on {who} was right. " if cause else ""
    mark = "" if not cause or rank is None else mark_rank("", int(rank))
    raise PeerLoadFailureError(refusal(
        RefusalClass.PHYSICS, lead + (PEER_CAUSE_TAIL if cause else PEER_LOAD_TEXT)) + mark)
