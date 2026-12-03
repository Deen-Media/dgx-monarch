"""Read one rank's capacity reply: what the driver checks beside the rows themselves.

``capacity_agreement._answer_from`` turns a reply into a rank's answer; these
are its checks of the reply as a whole, kept here for that module's line limit.
A Worker answers one row for each spec it prices, under the world its setup
joined, so a reply that names a slot more often than the request asked it, a
slot the request did not ask for, or another world is a Worker fault or a
mixed-build pair, and it reads as a rank that did not answer: never as a
price. Under dm-cfg2 each rank prices
only its own slot (actor/worker_capacity._my_slots), so a reply may name fewer
slots than the request. A reply from a Worker that is not set up carries rows
that make no claim, which admit by a recorded choice; that is left alone.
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


def fleet_slot_problem(
    answers: Iterable[Any],
    slots: Iterable[str] | Mapping[str, int] | None,
) -> str | None:
    """Why the combined fleet replies fail to cover every requested slot, or None."""
    if slots is None:
        return None
    asked = Counter(slots)
    if not asked:
        return None
    seen: Counter[str] = Counter()
    for answer in answers:
        if getattr(answer, "silent", None):
            continue
        for quote in getattr(answer, "quotes", ()):
            seen[quote.slot] += 1
    missing = [slot for slot, need in asked.items() if seen[slot] < need]
    if missing:
        joined = ", ".join(sorted(missing))
        return f"no rank priced the requested {joined} slot"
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
