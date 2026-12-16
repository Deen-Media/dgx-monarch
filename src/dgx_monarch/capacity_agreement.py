"""Collect per-rank capacity quotes before any rank allocates.

The driver sends read-only, GPU-free endpoint calls under one shared deadline,
then applies a pure decision function. Per-rank futures identify a missing
reply without waiting for an NCCL collective watchdog.

Every refusal type uses class C and the same guard. A measured shortfall stays
in the ``StockLoadCapacityError`` family for cross-residency classification.
A missing reply is a liveness fault: its type and message must not contain
that family name, which the remote-error classifier matches as text, and
neither may a delivery failure's (``WorkerDeliveryError``).

Agreement does not validate price accuracy or replace post-load checks.
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, NoReturn

from . import box_names, capacity_reply, old_model
from .actor import store_slab_admit
from .actor.capacity_quote import (
    RUNG_COMFY_MANAGED,
    VERDICT_REFUSE,
    VERDICT_RESCUE,
    WOULD_LOAD_REUSE,
    RankPrice,
)
from .capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from .capacity_fit import PROBE_PREFLIGHT_WALL, SlabFit, gib, stock_second_term
from .capacity_quote_errors import FleetQuoteStalledError, FleetQuoteUnavailableError, fleet_faults
from .consent_descriptor import SlabResidencyRescueOffer
from .delivery_faults import WorkerDeliveryError
from .gate_audit_evidence import measured_tag
from .log import get_logger
from .mesh_safety import StockLoadCapacityError
from .refusal import PanelAction, RefusalClass, refusal
from .stock_words import bake_sentences
from .transfer_utils import failure_summary, safe_call, safe_note

log = get_logger(__name__)

GUARD = "cross_rank_capacity"
# The rescue arm raises under the worker stock guard, whose consent is wired.
# GUARD has no consent card: no consent makes a refusing rank fit. Its one card is a reset (old_model.py).
RESCUE_GUARD = "stock_load_preflight"
TROUBLESHOOTING = 93

# One fleet-wide deadline. The off-loop join adds
# ``mesh_runtime.FUTURE_GET_JOIN_MARGIN_S``; a timed-out await can leave
# its scratch thread blocked until the future's own deadline.
CAPACITY_QUOTE_DEADLINE_S = 30.0

_MAX_REASON_CHARS = 320
_NEEDS_EVERY_RANK = (
    "this render needs every rank to price the load before any rank allocates"
)
_NOTHING_LOADED = (
    "Nothing was loaded on any rank and the fleet was not torn down. If a rank "
    "did not answer, click Reset attached mesh in the DGX Monarch panel. Then "
    "queue again. This refusal is capacity-protective (class C)."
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
    try:
        needed, weights, avail, headroom = (
            float(measured[key]) for key in
            ("required_gib", "weights_gib", "mem_available_gib", "headroom_gib"))
    except (KeyError, TypeError, ValueError):
        text = " ".join(str(quote.reason).split())
        if len(text) > _MAX_REASON_CHARS:
            text = text[:_MAX_REASON_CHARS] + "..."
        return f"{where} refused: {text}."
    if measured.get("probe") == PROBE_PREFLIGHT_WALL:
        # Managed and FSDP estimates come from their own capacity checks; neither
        # charges the stock arena, so the sentence names no second term.
        kind = "comfy-managed" if quote.rung == RUNG_COMFY_MANAGED else "sharded"
        return (f"{where} priced a {kind} load of {unet_name}: the load "
                f"needs {needed} GiB against a {weights} GiB file, and {avail} "
                f"GiB of unified memory is available, {abs(headroom)} GiB short.")
    if quote.use_slab:
        floor = gib(int(measured.get("floor_bytes") or 0))
        lora = gib(int(measured.get("lora_bytes") or 0))
        # The slab holds the checkpoint's own bytes, so naming the stock arena
        # here would quote a price this rung never charged.
        kind = "slab"
        second_term = f"plus a {floor} GiB floor for the rest of the box"
        if lora:
            second_term += f" and {lora} GiB for the LoRA stack's bake"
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


def _refuse_unavailable(text: str, *, faults: tuple[str, ...] = ()) -> NoReturn:
    """The fleet could not be asked, so the load's price is unknown."""
    if faults:  # the same refusal, typed for an identity check (capacity_quote_errors)
        raise FleetQuoteStalledError(refusal(
            RefusalClass.CAPACITY, text, guard=GUARD, waivable=False,
            troubleshooting=TROUBLESHOOTING), faults=faults)
    raise FleetQuoteUnavailableError(refusal(
        RefusalClass.CAPACITY, text, guard=GUARD, waivable=False,
        troubleshooting=TROUBLESHOOTING))


def decide(answers: list[RankAnswer], world: int, *,
           unet_name: str = "this checkpoint",
           deadline_s: float = CAPACITY_QUOTE_DEADLINE_S,
           keep: frozenset[str] = frozenset(),
           requested: Mapping[str, int] | None = None, owners: Mapping[str, int] | None = None) -> None:
    """Evaluate fleet replies and raise on a definite refusal or invalid evidence."""
    if world < 2:
        return
    silent = [answer for answer in answers if answer.silent]
    ranks = [answer.rank for answer in answers]
    sizes: dict[str, set[int]] = {}
    for answer in answers:
        for quote in answer.quotes:
            # Only rows that stated a size are compared. Zero is the absence of
            # a content-derived value, not a smaller artifact, and a rank that
            # made no claim or took a rung this release does not price would
            # otherwise read as a fleet that sees different bytes.
            if quote.checkpoint_bytes > 0:
                sizes.setdefault(quote.slot, set()).add(int(quote.checkpoint_bytes))
    disagree = {slot: sorted(seen) for slot, seen in sizes.items() if len(seen) > 1}
    if silent or len(answers) != world or len(set(ranks)) != len(ranks) or disagree:
        _log_fleet(answers, "unavailable")
        _refuse_unavailable(_unavailable_text(answers, silent, world, disagree, deadline_s),
                            faults=fleet_faults(answers, silent, world, disagree))
    if slot_gap := capacity_reply.fleet_slot_problem(answers, requested, owners):
        _log_fleet(answers, "unavailable")  # before any price: a rank's share is unpriced, so no verdict is whole
        _refuse_unavailable(f"{_NEEDS_EVERY_RANK}, and {slot_gap}. {capacity_reply.SLOT_GAP_CAUSE} {_NOTHING_LOADED}")
    refusing = _pairs(answers, VERDICT_REFUSE)
    rescuing = _pairs(answers, VERDICT_RESCUE)
    # Priced with what a load does not replace still held: a clear may make room.
    short = refusing + rescuing
    # ``keep``: the models this request and graph load are never in the way.
    offer = old_model.fleet_offer(short, answers, unet_name, keep)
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
                 slots: Any = None, world: int | None = None) -> RankAnswer:
    if not isinstance(reply, dict):
        return RankAnswer(rank, silent="returned a reply this driver cannot read",
                          elapsed_s=elapsed)
    host = str(reply.get("host") or "")
    reported = reply.get("rank")
    if isinstance(reported, int) and not isinstance(reported, bool) and reported != rank:
        # The driver knows which rank it sent to and keeps that name: a reply
        # that renames itself makes one rank's answer stand for another's. The
        # numbers are the evidence of a slicing fault, so the log keeps them.
        safe_call(log.warning, "cross-rank capacity: rank %d answered as rank %d", rank, reported)
        return RankAnswer(rank, host, elapsed_s=elapsed,
                          silent="answered as another rank")
    if isinstance(reply.get("stalled"), dict):  # a stuck read holds the Worker's I/O thread: it could not price
        from .actor.worker_io import stalled_words
        return RankAnswer(rank, host, elapsed_s=elapsed, silent=stalled_words(reply["stalled"]),
                          stalled=True)
    rows = reply.get("quotes")
    if not isinstance(rows, list) or not rows:
        # ``decide`` counts answers, not rows: an empty inventory priced nothing.
        return RankAnswer(rank, host, silent="returned no quote rows", elapsed_s=elapsed)
    try:
        quotes = tuple(RankPrice.from_row(row) for row in rows)
    except (ValueError, TypeError):
        return RankAnswer(rank, host, elapsed_s=elapsed,
                          silent="returned a quote row this driver cannot read")
    problem = capacity_reply.inventory_problem(
        reply, [quote.slot for quote in quotes], slots=slots, world=world)
    if problem:
        return RankAnswer(rank, host, elapsed_s=elapsed, silent=problem)
    return RankAnswer(rank, host, quotes, elapsed_s=elapsed)


def collect(handle: Any, request: dict, world: int, *,
            deadline_s: float = CAPACITY_QUOTE_DEADLINE_S) -> list[RankAnswer]:
    """Send every rank a quote request and collect replies under one deadline.

    Per-rank futures identify the rank that timed out; an all-rank ValueMesh
    would report only an aggregate failure. Send all requests before waiting so
    the total wait is not multiplied by world size. A delivery failure that names
    a fleet host and this fleet's mesh ends the wait at once (delivery_faults.py,
    restart_reattach.py). On a cluster fleet the wait reads each rank before
    any eviction, so a SupervisionError while every loop serves a new id ends
    it with the same error (``restart_reattach.PriceWait``).
    """
    from . import delivery_faults, driver_exit, mesh_setup, reconcile_running, restart_reattach

    driver_exit.refuse_new_call()  # no quote is sent once the driver is exiting
    mesh_setup.require_endpoint(handle, "capacity_quote")
    gpus = int(getattr(handle, "gpus_per_host", 1) or 1)
    labels = list(handle.workers.extent.labels)

    def send(index: int) -> Any:
        coords: dict[str, int] = {"gpus": index % gpus}
        if "hosts" in labels:
            coords["hosts"] = index // gpus
        return handle.workers.slice(**coords).capacity_quote.call_one(request)

    # Before the sends: a delivery failure may come back before the last one.
    started = time.monotonic()
    futures = [(index, send(index)) for index in range(world)]
    watched = delivery_faults.fleet_addresses(handle)
    mesh = restart_reattach.watched_mesh(handle) if watched else None
    await_step = (restart_reattach.PriceWait(handle, started, deadline_s) if watched
                  else handle._await_or_evict)
    answers = []
    for index, future in futures:
        asked = time.monotonic()
        left = deadline_s - (asked - started)
        if left <= 0.0:
            answers.append(RankAnswer(index, silent="did not answer in time"))
            continue
        try:
            # The deadline is the wait: a supervision failure evicts the fleet
            # and starts its cleanup, and the next render waits for that stop
            # at its entry (cleanup_wait), not this price (93.8 s on the pair).
            with reconcile_running.caller_does_not_wait():
                reply = delivery_faults.await_rank(
                    await_step, future, left, watched=watched, mesh=mesh,
                    since=started,
                    on_failure=lambda failed: restart_reattach.refuse_undelivered(
                        handle, failed, time.monotonic() - started, deadline_s))
        except WorkerDeliveryError:
            raise
        except TimeoutError:
            answers.append(RankAnswer(index, silent="did not answer in time"))
        except Exception as exc:
            # The remote text is not repeated (an actor error stringifies the whole remote traceback,
            # and no card names another rank's internals); the error is kept, unshown, for an identity
            # check to read by type. An interrupt (Ctrl+C, a cancelled task) ends the quote.
            answers.append(RankAnswer(
                index, silent=f"failed to answer ({type(exc).__name__})", failure=exc))
        else:
            # Measure this rank's wait, not cumulative collection time: all futures
            # start together but are read in order.
            answers.append(_answer_from(index, reply, time.monotonic() - asked,
                                        world=capacity_reply.world_set_up(handle),
                                        slots=capacity_reply.requested_slots(request)))
    # The driver names every box (box_names.py), on every row here rather
    # than at four raise sites, so a silent rank is named too.
    named = box_names.fleet_boxes(handle, world)
    return [replace(answer, box=named[answer.rank][0], gpu=named[answer.rank][1])
            if answer.rank < len(named) else answer for answer in answers]


def quote_request(specs: list[dict], rescue_consent: dict | None = None,
                  in_place_bake_proven: bool = False) -> dict:
    """The narrow request the endpoint prices, with no latent riding along.

    ``in_place_bake_proven`` is the render's own permission
    (``nodes/in_place_bake_permission``), so the quote and the store's
    ``ensure`` price one stack change by one rule. Anything but ``True`` is no.
    """
    return {
        "specs": [{"unet_name": spec.get("unet_name"), "options": spec.get("options"),
                   "loras": spec.get("loras"), "slot": spec.get("slot", "cond")}
                  for spec in specs],
        "rescue_consent": rescue_consent,
        "in_place_bake_proven": in_place_bake_proven is True,
    }


def agree_sample(handle: Any, request: dict) -> None:
    """Agree the render's checkpoints before parity and dispatch."""
    from . import mesh_builds
    from .actor.worker_authorization import sample_rescue_consent

    mesh_builds.refuse_two_builds(handle)  # before any rank loads or waits on a peer

    model = request.get("model")
    if not isinstance(model, dict):
        return
    specs = [dict(model, slot="cond")]
    uncond = request.get("uncond_model")
    if isinstance(uncond, dict):
        specs.append(dict(uncond, slot="uncond"))
    agree_or_refuse(
        handle, quote_request(specs, sample_rescue_consent(request),
                              request.get(IN_PLACE_BAKE_PROVEN) is True),
        unet_name=str(model.get("unet_name") or "this checkpoint"))


def agree_load(handle: Any, unet_name: str, options: dict | None,
               lora_stack: list | None, slot: str, keep: Any = ()) -> None:
    """Agree one eager loader-node load before any rank allocates.

    ``keep`` names the checkpoints the same graph loads, so a model the graph's
    other loader placed seconds earlier is never offered as an old model.
    """
    from . import mesh_builds

    mesh_builds.refuse_two_builds(handle)  # a fleet on two builds is refused before its first load
    agree_or_refuse(
        handle,
        quote_request([{"unet_name": unet_name, "options": options,
                        "loras": lora_stack, "slot": slot}]),
        unet_name=unet_name, keep=frozenset(str(name) for name in keep or ()))


def agree_or_refuse(handle: Any, request: dict, *,
                    unet_name: str = "this checkpoint",
                    deadline_s: float = CAPACITY_QUOTE_DEADLINE_S,
                    keep: frozenset[str] = frozenset()) -> None:
    """Agree the load across the fleet, or raise before any rank allocates.

    World 1 is a no op, the way the post-load weight-residency guard already is.
    A refusal or a timeout evicts nothing and latches nothing: the quote mutates
    no state, so an unanswered one leaves exactly what an artifact parity
    failure at the same line leaves.
    """
    world = int(getattr(handle, "world", 0) or 0)
    if world < 2 or getattr(handle, "workers", None) is None:
        return
    answers = collect(handle, request, world, deadline_s=deadline_s)
    try:
        decide(answers, world, unet_name=unet_name, deadline_s=deadline_s,
               keep=keep | old_model.named_in(request.get("specs")) | old_model.graph_names(),
               **capacity_reply.slot_terms(handle, request))
    except BaseException as exc:
        if isinstance(exc, old_model.OldModelRefusal):
            exc.fleet = handle  # its card may reset this fleet and no later one
        # The one driver frame that sees this raise, so the rescue arm becomes a
        # panel card here. Best effort, and it never replaces the refusal.
        from .consent_observe import observe_refusal

        try:
            observe_refusal(exc, getattr(handle, "active_worker_args", None))
        except BaseException as observe_exc:
            safe_note(exc, "cross-rank capacity offer observation failed", observe_exc)
        raise
