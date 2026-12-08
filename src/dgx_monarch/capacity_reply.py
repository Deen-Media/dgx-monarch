"""Read one rank's capacity reply: what the driver checks beside the rows themselves.

``capacity_agreement._answer_from`` turns a reply into a rank's answer; these
are its checks of the reply as a whole, kept here for that module's line limit.
A Worker answers one row for each spec it prices, under the world its setup
joined, so a reply that names a slot more often than the request asked it, a
slot the request did not ask for, or another world is a Worker fault or a
mixed-build pair, and it reads as a rank that did not answer: never as a
price. Under dm-cfg2 each rank prices
only its own slot (actor/dm_cfg2_residency.priced_specs), so a reply may name
fewer slots than the request; :func:`fleet_slot_problem` checks, across the
replies, that each rank priced every slot it will hold. A reply from a Worker
that is not set up carries rows that make no claim, which admit by a recorded
choice; that is left alone.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from .consent_descriptor import ConsentDescriptor


def inventory_problem(reply: dict, row_slots: list[str], *,
                      slots: Iterable[str] | Mapping[str, int] | None,
                      world: int | None) -> str | None:
    """Why this reply cannot stand as the rank's answer, in the silent-rank words, or None.

    ``slots`` counts each slot as often as the request asks it (requested_slots):
    a Worker prices one row per spec, so a slot asked twice may be answered
    twice, and never more often than it was asked.
    """
    reported = reply.get("world")
    if (world is not None and isinstance(reported, int) and not isinstance(reported, bool)
            and reported != world):
        return f"answered for a fleet of {reported} ranks"
    counts = Counter(row_slots)
    asked = Counter(slots) if slots is not None else None
    if any(count > (asked[slot] if asked else 1)
           for slot, count in counts.items() if not asked or slot in asked):
        return "returned a quote row twice for one slot"
    if asked and not set(counts) <= set(asked):
        return "returned a quote row for a slot this request did not ask for"
    return None


def world_set_up(handle: Any) -> int | None:
    """The world every Worker of this fleet reported at its last setup, or None when they differ or none did.

    A Fleet setup gives each Worker a world of 1 (mesh_setup), while the handle
    keeps the fleet's size, so a reply is checked against what its Worker was
    last set up with, never against the handle's size.
    """
    reports = getattr(handle, "worker_capabilities", None)
    worlds = {report.get("world") for report in reports if isinstance(report, dict)} \
        if isinstance(reports, (list, tuple)) else set()
    if len(worlds) != 1:
        return None
    (only,) = worlds
    return only if isinstance(only, int) and not isinstance(only, bool) else None


# A Worker, in every release, prices a spec whose slot is not one of these as
# "cond" (actor/worker_capacity._slot_of), so the request is read the same way.
WORKER_SLOTS = ("cond", "uncond")


def requested_slots(request: Any) -> Counter[str] | None:
    """How often a quote request asks each slot, as a Worker reads it, or None when it names none (a probe's empty request)."""
    specs = request.get("specs") if isinstance(request, dict) else None
    if not isinstance(specs, list) or not specs:
        return None
    return Counter(str(spec["slot"]) if spec.get("slot") in WORKER_SLOTS else "cond"
                   for spec in specs if isinstance(spec, dict))


def slot_owners(topology: Any, request: Any) -> dict[str, int] | None:
    """The one rank that prices each slot under the split two-machine CFG preset, or None.

    The Worker's own test (actor/dm_cfg2_residency.priced_specs over
    sample_protocol._dual_model_cfg2_topology): world 2, cfg 2, no sequence or
    data parallelism, no FSDP, and a request of both slots. There the CFG rank,
    which is the rank in a world of 2, prices cond on rank 0 and uncond on rank
    1. Anywhere else, a topology this driver has not published included, every
    rank holds and prices every slot.
    """
    asked = requested_slots(request)
    if asked is None or set(asked) != set(WORKER_SLOTS) or topology is None:
        return None
    try:
        split = (int(topology.cfg) == 2 and int(topology.ulysses) * int(topology.ring) == 1
                 and int(topology.dp) == 1 and int(topology.world) == 2 and not topology.fsdp)
    except (AttributeError, TypeError, ValueError):
        return None
    return {"cond": 0, "uncond": 1} if split else None


def slot_terms(handle: Any, request: Any) -> dict[str, Any]:
    """``capacity_agreement.decide``'s ``requested`` and ``owners`` for this request on this fleet."""
    return {"requested": requested_slots(request),
            "owners": slot_owners(getattr(handle, "topology", None), request)}


# What the refusal for an unpriced slot says of its cause: no Worker of this build leaves one.
SLOT_GAP_CAUSE = (
    "A Worker of another build, or a reply cut short, leaves a slot unpriced, and a load "
    "priced on part of what a rank will hold can need more memory than the rank has.")


def fleet_slot_problem(
    answers: Iterable[Any],
    slots: Iterable[str] | Mapping[str, int] | None,
    owners: Mapping[str, int] | None = None,
) -> str | None:
    """Which rank left a requested slot unpriced, as a clause naming it and the slot, or None.

    Every rank that holds a slot prices it (``owners`` from :func:`slot_owners`
    says which rank holds it under the split CFG preset; otherwise every rank
    holds every slot), as often as the request asks it. A fleet total is not
    enough: one rank's row never prices what another rank will load.
    """
    asked = Counter(slots) if slots is not None else Counter()
    answered = {answer.rank: answer for answer in answers if not getattr(answer, "silent", None)}
    for slot, need in sorted(asked.items()):
        for rank in [owners[slot]] if owners and slot in owners else sorted(answered):
            answer = answered.get(rank)
            if answer is None or sum(quote.slot == slot for quote in answer.quotes) < need:
                where = answer.where if answer is not None else "the rank that holds it"
                return f"{where} returned no price for the requested {slot} slot"
    return None


def descriptor(quote: Any) -> ConsentDescriptor | None:
    """Rebuild the worker's descriptor from the row that carried it."""
    public = quote.descriptor
    if isinstance(public, ConsentDescriptor):
        return public
    if not isinstance(public, dict):
        return None
    try:
        return ConsentDescriptor(**public)
    except (TypeError, ValueError):
        return None
