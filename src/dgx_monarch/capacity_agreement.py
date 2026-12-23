"""Collect per-rank capacity quotes before any rank allocates.

The driver sends read-only, GPU-free endpoint calls under one shared deadline,
then applies a pure decision function. Per-rank futures identify a missing
reply without waiting for an NCCL collective watchdog.

Every refusal type uses class C and the same guard. A measured shortfall stays
in the ``StockLoadCapacityError`` family for cross-residency classification.
A missing reply is a liveness fault: its type and message must not contain
that family name, which the remote-error classifier matches as text, and
neither may a delivery failure's (``WorkerDeliveryError``).

Agreement checks reported arithmetic. Physical memory still needs post-load checks.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, NoReturn

from . import box_names, capacity_measurements, capacity_question, capacity_reply, clear_replay, old_model
from .actor import stack_read, store_slab_admit
from .actor.capacity_quote import (
    RUNG_COMFY_MANAGED,
    VERDICT_REFUSE,
    VERDICT_RESCUE,
    WOULD_LOAD_REUSE,
    RankPrice,
)
from .capacity_fit import PROBE_PREFLIGHT_WALL, SlabFit, stock_second_term
from .capacity_quote_errors import FleetQuoteStalledError, FleetQuoteUnavailableError, fleet_faults, stuck_reads
from .capacity_reply import quote_request as quote_request
from .consent_descriptor import SlabResidencyRescueOffer
from .delivery_faults import WorkerDeliveryError as WorkerDeliveryError
from .gate_audit_evidence import measured_tag
from .log import get_logger
from .mesh_safety import StockLoadCapacityError
from .refusal import PanelAction, RefusalClass, refusal
from .sigma_price import agree_sigma_load as agree_sigma_load
from .stock_words import bake_sentences, slab_second_term
from .transfer_utils import failure_summary, safe_call, safe_note

log = get_logger(__name__)

GUARD = "cross_rank_capacity"
# The rescue arm raises under the worker stock guard, whose consent is wired.
# GUARD has no consent card: no consent makes a refusing rank fit. Its one card is a reset (old_model.py).
RESCUE_GUARD = "stock_load_preflight"
TROUBLESHOOTING = 93

# One fleet-wide wait budget. Native calls may outlive their caller.
CAPACITY_QUOTE_DEADLINE_S = 30.0

_MAX_REASON_CHARS = 320
_NEEDS_EVERY_RANK = (
    "this render needs every rank to price the load before any rank allocates"
)
_NOTHING_LOADED = (
    "Nothing was loaded on any rank. If the driver found a Worker lost, it stops the fleet and the "
    "next render attaches a fresh one. Otherwise, if a rank did not answer, click Reset attached mesh "
    "in the DGX Monarch panel. Then queue again. This refusal is capacity-protective (class C)."
)


class FleetCapacityError(StockLoadCapacityError):
    """At least one rank priced this load and cannot hold it."""


@dataclass(frozen=True, slots=True)
class RankAnswer:
    """One rank's reply, or the fact that it did not give one."""

    rank: int
    host: str = ""
    quotes: tuple[RankPrice, ...] = ()
    silent: str = ""
    stalled: bool = False  # silent because its I/O thread is stalled, by its own report
    failure: BaseException | None = None  # silent because its wait raised this, kept to be read by type
    elapsed_s: float = 0.0
    # The rank's box in plain words and, on a box of several ranks, its GPU (box_names.py).
    box: str = ""
    gpu: int | None = None
    sigma: object = None
    stuck_read: str = ""  # the identity of the read that stalls it, when its report names one

    def verdicts(self, verdict: str) -> list[RankPrice]:
        return [quote for quote in self.quotes if quote.verdict == verdict]

    @property
    def where(self) -> str:
        """The rank in plain words, 'the sibling': the driver names every box."""
        return box_names.label(self.box or box_names.UNLISTED, self.gpu)


def _block(quote: RankPrice) -> dict[str, Any]:
    """Return the measurements used for this row's verdict.

    Slab results carry ``slab_measured`` rather than ``measured``. Reading only
    the stock field would omit slab capacity values and sort refusals incorrectly.
    """
    block = quote.slab_measured if quote.use_slab else quote.measured
    return block if isinstance(block, dict) else {}


def _stated_headroom(quote: RankPrice) -> float | None:
    """This row's own headroom, or None when the row states none."""
    value = _block(quote).get("headroom_gib")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _headroom(quote: RankPrice) -> float:
    """The sort key. Only refuse and rescue rows reach it, and both priced."""
    value = _stated_headroom(quote)
    return value if value is not None else 0.0


def _headroom_text(quote: RankPrice) -> str:
    """Format reported headroom without inventing a measurement.

    Distinguish an unmeasured reuse from a probe that could not read
    MemAvailable; neither is zero headroom.
    """
    value = _stated_headroom(quote)
    if value is not None:
        return f"{value}GiB"
    if not quote.priced and quote.would_load == WOULD_LOAD_REUSE:
        return "resident"
    return "headroom unstated"


def _slab_fit(quote: RankPrice) -> SlabFit | None:
    """Rebuild the refusing rank's slab verdict from its reported measurements.

    Use ``slab_measured`` with the slab formatter so the driver does not recompute
    values already measured by the worker.
    """
    block = quote.slab_measured
    if not quote.use_slab or not isinstance(block, dict):
        return None
    try:
        avail = block["mem_available_bytes"]
        return SlabFit(
            fits=bool(block["fits"]), applies=bool(block["applies"]),
            size_bytes=int(block["checkpoint_bytes"]),
            avail_bytes=None if avail is None else int(avail),
            floor_bytes=int(block.get("floor_bytes") or 0), lora_bytes=int(block.get("lora_bytes") or 0))
    except (KeyError, TypeError, ValueError):
        return None


def _pairs(answers: list[RankAnswer], verdict: str) -> list[tuple[RankAnswer, RankPrice]]:
    """Every rank carrying ``verdict``, worst headroom first."""
    return sorted(((answer, quote) for answer in answers
                   for quote in answer.verdicts(verdict)),
                  key=lambda pair: _headroom(pair[1]))


def _priced_sentence(answer: RankAnswer, quote: RankPrice, unet_name: str) -> str:
    """The refusing rank's own numbers, formatted rather than re-derived."""
    measured = _block(quote)
    where = box_names.opening(answer.where)
    if quote.slot == "uncond":
        # A dual request supplies the conditional checkpoint as the agreement name.
        unet_name = "the unconditional slot"
    try:
        needed, weights, avail, headroom = (
            float(measured[key]) for key in
            ("required_gib", "weights_gib", "mem_available_gib", "headroom_gib"))
    except (KeyError, TypeError, ValueError):
        text = " ".join(str(quote.reason).split())
        if len(text) > _MAX_REASON_CHARS:
            text = text[:_MAX_REASON_CHARS] + "..."
        return f"{where} refused: {text}."
    if measured.get("stack_read_bytes"):
        slot = "unconditional" if quote.slot == "uncond" else "conditional"
        return f"{where} refused the {slot} swap. {box_names.opening(stack_read.words(measured))}."
    if measured.get("probe") == PROBE_PREFLIGHT_WALL:
        # Managed and FSDP estimates come from their own capacity checks; neither
        # charges the stock arena, so the sentence names no second term.
        kind = "comfy-managed" if quote.rung == RUNG_COMFY_MANAGED else "sharded"
        return (f"{where} priced a {kind} load of {unet_name}: the load "
                f"needs {needed} GiB against a {weights} GiB file, and {avail} "
                f"GiB of unified memory is available, {abs(headroom)} GiB short.")
    if quote.use_slab:
        kind, second_term = "slab", slab_second_term(measured)
    elif measured.get("credit_bytes"):  # the slot's own resident, credited (old_model.py)
        return (old_model.credited_sentence(where, unet_name, quote, needed, weights, avail, abs(headroom))
                + bake_sentences(measured, name_the_term=True))
    else:
        kind, second_term = "stock", stock_second_term(measured)
    return (
        f"{where} priced a {kind} load of {unet_name}: the load needs "
        f"{needed} GiB, a {weights} GiB file {second_term}, and {avail} GiB of "
        f"unified memory is available, {abs(headroom)} GiB short."
    ) + ("" if quote.use_slab else bake_sentences(measured))


def _log_fleet(answers: list[RankAnswer], outcome: str) -> None:
    # A price logged only on a refusal leaves a fitting fleet
    # indistinguishable from a host where the price made no claim at all.
    rows = [f"{answer.where}={quote.slot}:{quote.verdict}/{quote.rung}"
            f"@{_headroom_text(quote)}"
            for answer in answers for quote in answer.quotes]
    rows += [f"{answer.where}={answer.silent or 'no rows'}"
             for answer in answers if answer.silent or not answer.quotes]
    safe_call(log.info, "cross-rank capacity %s: %s", outcome, ", ".join(rows))


def _refuse_unavailable(text: str, *, faults: tuple[str, ...] = (), silent: Sequence[RankAnswer] = ()) -> NoReturn:
    """The fleet could not be asked, so the load's price is unknown."""
    if faults:  # the same refusal, typed for an identity check (capacity_quote_errors)
        raise FleetQuoteStalledError(refusal(
            RefusalClass.CAPACITY, text, guard=GUARD, waivable=False,
            troubleshooting=TROUBLESHOOTING), faults=faults, reads=stuck_reads(silent))
    raise FleetQuoteUnavailableError(refusal(
        RefusalClass.CAPACITY, text, guard=GUARD, waivable=False,
        troubleshooting=TROUBLESHOOTING))


def _require_coverage(answers: list[RankAnswer], world: int, deadline_s: float,
                      requested: Mapping[str, int] | None, owners: Mapping[str, int] | None) -> None:
    silent = [answer for answer in answers if answer.silent]
    ranks = [answer.rank for answer in answers]
    sizes: dict[str, set[int]] = {}
    for answer in answers:
        for quote in answer.quotes:
            # Zero means the probe supplied no size. Only compare stated sizes.
            if quote.checkpoint_bytes > 0:
                sizes.setdefault(quote.slot, set()).add(int(quote.checkpoint_bytes))
    disagree = {slot: sorted(seen) for slot, seen in sizes.items() if len(seen) > 1}
    if silent or len(answers) != world or len(set(ranks)) != len(ranks) or disagree:
        _log_fleet(answers, "unavailable")
        _refuse_unavailable(_unavailable_text(answers, silent, world, disagree, deadline_s),
                            faults=fleet_faults(answers, silent, world, disagree), silent=silent)
    if slot_gap := capacity_reply.fleet_slot_problem(answers, requested, owners):
        _log_fleet(answers, "unavailable")  # before any price: a rank's share is unpriced, so no verdict is whole
        _refuse_unavailable(f"{_NEEDS_EVERY_RANK}, and {slot_gap}. {capacity_reply.SLOT_GAP_CAUSE} {_NOTHING_LOADED}")


def decide(answers: list[RankAnswer], world: int, *,
           unet_name: str = "this checkpoint", allow_clear: bool = True,
           deadline_s: float = CAPACITY_QUOTE_DEADLINE_S, keep: frozenset[str] = frozenset(),
           requested: Mapping[str, int] | None = None, owners: Mapping[str, int] | None = None) -> None:
    """Evaluate fleet replies and raise on a definite refusal or invalid evidence."""
    if world < 2:
        return
    _require_coverage(answers, world, deadline_s, requested, owners)
    refusing = _pairs(answers, VERDICT_REFUSE)
    rescuing = _pairs(answers, VERDICT_RESCUE)
    # Priced with what a load does not replace still held: a clear may make room.
    short = refusing + rescuing
    offer = old_model.fleet_offer(short, answers, unet_name, keep) if allow_clear else None
    if offer is not None and offer.helps:
        _log_fleet(answers, "refused, old model in the way")
        from .nodes import old_model_clear

        priced = " ".join(_priced_sentence(a, q, unet_name) for a, q in short)
        old_model.raise_fleet_refusal(offer, len({a.rank for a, _q in short}), world, priced,
                                      card=old_model_clear.card_possible(unet_name))
    if refusing:
        _log_fleet(answers, "refused")
        _refuse_shortfall(refusing, answers, world, unet_name, offer)
    if rescuing:
        _log_fleet(answers, "rescue offered")
        _offer_rescue(*rescuing[0], offer)
    _log_fleet(answers, "admitted")


def _unavailable_text(answers: list[RankAnswer], silent: list[RankAnswer], world: int,
                      disagree: dict[str, list[int]], deadline_s: float) -> str:
    if silent:
        named = "; ".join(f"{answer.where} {answer.silent}" for answer in silent)
        heard = box_names.opening("; ".join(
            f"{answer.where} answered in {answer.elapsed_s:.2f} s"
            for answer in answers if not answer.silent))
        return (
            f"{_NEEDS_EVERY_RANK}, and {named} (deadline {deadline_s:.0f} s). "
            f"{heard or 'No other rank answered either'}. A rank that cannot "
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


def _refuse_shortfall(refusing: list[tuple[RankAnswer, RankPrice]],
                      answers: list[RankAnswer], world: int, unet_name: str,
                      offer: old_model.ClearOffer | None = None) -> NoReturn:
    """At least one rank priced the load and cannot hold it."""
    short = {answer.rank for answer, _quote in refusing}
    blocker = next((quote.blocker[1] for _answer, quote in refusing
                    if quote.blocker), "")
    if not blocker:
        # A slab rung refuses with no blocker pair, because slab is the last
        # option and its capacity check offers no consent card. Its remedy is built
        # from the same fit, so the fleet card is never left with none.
        blocker = next((store_slab_admit.rescue_blocker(fit)[1]
                        for fit in (_slab_fit(quote) for _answer, quote in refusing)
                        if fit is not None and fit.applies and not fit.fits), "")
    held = old_model.held_clause(refusing, offer)
    fitting = [f"{answer.where} took the {quote.rung} rung" if quote.rung
               else f"{answer.where} made no claim"
               for answer in answers for quote in answer.quotes
               if quote.verdict not in (VERDICT_REFUSE, VERDICT_RESCUE)]
    raise FleetCapacityError(refusal(
        RefusalClass.CAPACITY,
        f"this render needs every rank to hold the model and {len(short)} of "
        f"{world} cannot, so nothing was loaded on any rank. "
        + " ".join(_priced_sentence(answer, quote, unet_name)
                   for answer, quote in refusing)
        + (f" {box_names.opening('; '.join(fitting))}." if fitting else "")
        + " The fleet takes the leanest answer, because the load runs everywhere."
        + (f" {held}" if held else "")
        + (f" What would fit: {blocker}." if blocker else "")
        + " This refusal is capacity-protective (class C), and nothing was "
          "quarantined.",
        guard=GUARD, waivable=False, troubleshooting=TROUBLESHOOTING))


def _offer_rescue(answer: RankAnswer, quote: RankPrice,
                  offer: old_model.ClearOffer | None = None) -> NoReturn:
    """Raise the existing offer earlier, with the leanest rank's numbers.

    Ranks agree on the rank-invariant half of a descriptor and never on the
    measured half: the host name and every availability figure are per box, so
    an equality check across ranks would refuse every world-2 rescue, the
    remedy class C capacity refusals rely on. The offer carries one rank's
    descriptor whole.
    """
    from . import consent_descriptor
    from .consent_kinds import KIND_SPECS

    descriptor = _descriptor(quote)
    if descriptor is None:
        _refuse_unavailable(
            f"{answer.where} offered a capacity rescue this driver could not "
            f"read, so the offer cannot be registered. {_NOTHING_LOADED}")
    spec = KIND_SPECS[consent_descriptor.KIND_RESCUE_SLAB]
    # The rescue arm prices against the same residents the refusal arm does.
    held = old_model.held_clause([(answer, quote)], offer)
    tail = []
    for build, note in ((lambda: measured_tag(descriptor.measured), "measured numbers"),
                        (lambda: consent_descriptor.encode(descriptor), "descriptor")):
        try:
            tail.append(build())
        except (TypeError, ValueError) as exc:
            safe_call(log.warning, "cross-rank rescue offer dropped its %s (%s)",
                      note, failure_summary(exc))
    raise SlabResidencyRescueOffer(refusal(
        RefusalClass.CAPACITY,
        f"capacity rescue available for {descriptor.unet_name}: "
        f"{descriptor.human_reason} Every rank must hold this checkpoint and "
        f"{answer.where} is the leanest, so its price governs the fleet."
        + (f" {held}" if held else "") + " Nothing was loaded and nothing was quarantined.",
        guard=RESCUE_GUARD, waivable=True, troubleshooting=TROUBLESHOOTING,
        panel_action=PanelAction(label=spec.primary_label, env=spec.env_var),
    ) + (("\n" + "\n".join(tail)) if tail else ""))


_descriptor = capacity_reply.descriptor


def _answer_from(rank: int, reply: Any, elapsed: float, *,
                 slots: Any = None, world: int | None = None, independent: bool = False,
                 question: capacity_question.Question | None = None) -> RankAnswer:
    if not isinstance(reply, dict):
        return RankAnswer(rank, silent="returned a reply this driver cannot read", elapsed_s=elapsed)
    host = str(reply.get("host") or "")
    reported = reply.get("rank")
    if reported is not None and type(reported) is not int:
        return RankAnswer(rank, host, elapsed_s=elapsed, silent="answered with an invalid rank")
    # Fleet Workers report group rank zero. Keep the physical index on the answer.
    if type(reported) is int and reported != (0 if independent else rank):
        message = ("Fleet actor %d answered as rank %d instead of zero" if independent
                   else "cross-rank capacity: rank %d answered as rank %d")
        safe_call(log.warning, message, rank, reported)
        return RankAnswer(rank, host, elapsed_s=elapsed, silent="answered as another rank")
    if isinstance(reply.get("stalled"), dict):  # a stuck read holds the Worker's I/O thread: it could not price
        from .actor.worker_io import stalled_words, stuck_read
        return RankAnswer(rank, host, elapsed_s=elapsed, silent=stalled_words(reply["stalled"]),
                          stalled=True, stuck_read=stuck_read(reply["stalled"]))
    rows = reply.get("quotes")
    if not isinstance(rows, list) or not rows:
        # ``decide`` counts answers, not rows: an empty inventory priced nothing.
        return RankAnswer(rank, host, silent="returned no quote rows", elapsed_s=elapsed)
    try:
        quotes = capacity_measurements.read_prices(reply, rows, question)
    except (KeyError, ValueError, TypeError, OverflowError):
        return RankAnswer(rank, host, elapsed_s=elapsed,
                          silent="returned a quote row this driver cannot read")
    problem = capacity_reply.answer_problem(reply, quotes, slots=slots, world=world, reported=reported, host=host)
    if question and not question.accepts(reply, quotes):
        problem = "did not price both slots for the current dual bake"
    if problem:
        return RankAnswer(rank, host, elapsed_s=elapsed, silent=problem)
    return RankAnswer(rank, host, quotes, elapsed_s=elapsed, sigma=reply.get("sigma"))


def collect(handle: Any, request: dict, world: int, *,
            actor_indices: tuple[int, ...] | None = None,
            deadline: float | None = None,
            deadline_s: float = CAPACITY_QUOTE_DEADLINE_S) -> list[RankAnswer]:
    """Ask the selected actors under one cutoff, preserving physical target order.

    Send all requests before observing them. Read each future once, in parallel
    with the others, and keep recovery and eviction on this calling thread.
    """
    from math import isfinite

    from . import delivery_faults, driver_exit, mesh_helpers, mesh_setup, quote_wait, reconcile_running

    started = time.monotonic()
    cutoff = started + deadline_s if isfinite(deadline_s) else started
    if deadline is not None:
        cutoff = deadline if type(deadline) in (int, float) and isfinite(deadline) else started
    driver_exit.refuse_new_call()
    mesh_setup.require_endpoint(handle, "capacity_quote")
    stamp = capacity_reply.setup_stamp(handle)
    workers = handle.workers
    gpus = int(getattr(handle, "gpus_per_host", 1) or 1)
    labels = list(workers.extent.labels)
    independent = bool(handle.setup_key and handle.setup_key[-1] == "fleet")
    targets = range(world) if actor_indices is None else actor_indices
    questions = {i: capacity_question.Question.for_rank(handle, request, i) for i in targets}
    watched = capacity_reply.selected_addresses(delivery_faults.fleet_addresses(handle), gpus, actor_indices)
    named = box_names.fleet_boxes(handle, world)

    def current() -> bool:
        return capacity_reply.setup_stamp(handle) == stamp

    futures: dict[int, Any] = {}
    for index in questions:
        if not current() or time.monotonic() >= cutoff:
            break
        coords: dict[str, int] = {"gpus": index % gpus}
        if "hosts" in labels:
            coords["hosts"] = index // gpus
        actor = workers.slice(**coords)
        driver_exit.refuse_new_call()
        if not current() or time.monotonic() >= cutoff:
            break
        futures[index] = actor.capacity_quote.call_one(request)

    observed = quote_wait.observe(handle, futures, watched, started=started, cutoff=cutoff, current=current)
    driver_exit.refuse_new_call()
    answers: list[RankAnswer] = []
    for index in targets:
        result = observed.get(index)
        if not current():
            answers.append(RankAnswer(index, silent="changed setup during pricing"))
        elif result is None or isinstance(result.failure, TimeoutError):
            answers.append(RankAnswer(index, silent="did not answer in time"))
        elif result.failure is not None:
            # Preserve the exception for the classifier. Never echo a remote traceback.
            exc = result.failure
            answers.append(RankAnswer(
                index, silent=f"failed to answer ({type(exc).__name__})", failure=exc))
        else:
            issue = capacity_reply.group_identity(handle, index, result.reply)
            if issue:
                answers.append(RankAnswer(index, silent=issue))
                continue
            answers.append(_answer_from(index, result.reply, result.elapsed,
                                        independent=independent, question=questions[index],
                                        world=capacity_reply.world_set_up(handle),
                                        slots=capacity_reply.requested_slots(request)))
    if not current():
        answers = [RankAnswer(i, silent="changed setup during pricing") for i in targets]
    else:
        # Publish the observed failure without a second get; preserve peer
        # prices when only handle.defunct changed so decide() keeps fleet faults.
        published_defunct = False
        with reconcile_running.caller_does_not_wait():
            for answer in answers:
                if isinstance(answer.failure, Exception) and current():
                    driver_exit.refuse_new_call()
                    try:
                        raise answer.failure
                    except Exception as failure:
                        mesh_helpers.mark_defunct_preserving_primary(handle, failure)
                    published_defunct = bool(getattr(handle, "defunct", False))
        now = capacity_reply.setup_stamp(handle)
        if now != stamp and not (published_defunct and now[:5] == stamp[:5] and now[6:] == stamp[6:]):
            answers = [a if a.silent else RankAnswer(a.rank, silent="changed setup during pricing") for a in answers]
    return [replace(answer, box=named[answer.rank][0], gpu=named[answer.rank][1])
            if answer.rank < len(named) else answer for answer in answers]


def agree_sample(handle: Any, request: dict, *, deadline: float | None = None, setup_token: Any = None) -> None:
    """Agree the render's checkpoints before parity and dispatch."""
    from functools import partial

    from . import dual_bake_prequote, mesh_builds

    mesh_builds.refuse_two_builds(handle)
    mode = request.get("_dgxm_normal_residency_mode") if isinstance(request, Mapping) else None
    price = (partial(agree_or_refuse, residency_mode=mode) if isinstance(mode, str) else agree_or_refuse)
    dual_bake_prequote.agree(handle, request, deadline=deadline, setup_token=setup_token, price=price)


def agree_load(handle: Any, unet_name: str, options: dict | None,
               lora_stack: list | None, slot: str, keep: Any = ()) -> None:
    """Agree one eager loader-node load before any rank allocates."""
    from . import mesh_builds

    mesh_builds.refuse_two_builds(handle)
    agree_or_refuse(
        handle,
        quote_request([{"unet_name": unet_name, "options": options,
                        "loras": lora_stack, "slot": slot}]),
        unet_name=unet_name, keep=frozenset(str(name) for name in keep or ()))


def agree_or_refuse(handle: Any, request: dict, *,
                    unet_name: str = "this checkpoint",
                    deadline: float | None = None, recheck: Callable[[], None] | None = None,
                    deadline_s: float = CAPACITY_QUOTE_DEADLINE_S,
                    keep: frozenset[str] = frozenset(),
                    residency_mode: str | None = None) -> None:
    """Agree before allocation on multi-rank groups. Only a price that meets a lost Worker evicts (``collect``)."""
    world = int(getattr(handle, "world", 0) or 0)
    if world < 2 or getattr(handle, "workers", None) is None:
        return
    answers = (collect(handle, request, world, deadline_s=deadline_s)
               if deadline is None else collect(handle, request, world, deadline=deadline))
    if recheck is not None:
        recheck()
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("capacity agreement exceeded the shared deadline")
    with _observe_refusal(handle, residency_mode):
        decide(answers, world, unet_name=unet_name, deadline_s=deadline_s,
               allow_clear=clear_replay.supports_request(answers, request, handle),
               keep=keep | old_model.named_in(request.get("specs")) | old_model.graph_names(),
               **capacity_reply.slot_terms(handle, request))


@contextmanager
def _observe_refusal(handle: Any, residency_mode: str | None = None) -> Iterator[None]:
    """Observe once at the driver. An observation failure never replaces a refusal."""
    try:
        yield
    except BaseException as exc:
        if isinstance(exc, old_model.OldModelRefusal):
            exc.fleet = handle
        from .consent_observe import observe_for_dispatch

        try:
            args = getattr(handle, "active_worker_args", None)
            observe_for_dispatch(exc, args, residency_mode=residency_mode)
        except BaseException as observe_exc:
            safe_note(exc, "cross-rank capacity offer observation failed", observe_exc)
        raise
