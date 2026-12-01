"""A cancel every rank of a fleet acts on at the same point.

The driver sends ``cancel_sample`` to every rank, and each rank sets its own
event when the message lands, so the ranks see a cancel at different moments.
A rank that stops on its own event while its peer goes on leaves that peer in
the next collective until the driver recycles the fleet. So the ranks agree:

- At each step boundary, on a fleet whose ranks are step-locked by their own
  collectives (``step_locked``), every rank crosses its flag in one one-element
  MIN over the default group before it reads it (``at_step``), and every rank
  stops at the same step or none does. The latent is never touched.
- Before the sampler, a rank that sees the cancel crosses ``CANCELLED`` in the
  exchange its peers reach first (``cross_cancel``): the readiness exchange, or
  under FSDP the guard's one-flag exchange; each of those reads it as a peer's
  cancel and raises ``RenderCancelledError``, never a refusal.

The driver's half (retiring the lease when every rank answers cancelled) is
not here, and a driver without it still recycles, as before. Data parallelism
beside sequence parallelism is not step-locked across the world, so a cancel
there is not agreed and its sequence partners can still be left in a
collective, as before.
"""
from __future__ import annotations

from typing import Any

from ..log import get_logger
from . import partial_load_guard

log = get_logger(__name__)

_AGREE_ATTR = "agree_at_step"  # on the render's cancel event: this fleet crosses it at each step


def step_locked(topology: Any, world: Any) -> bool:
    """Whether every rank runs every step in lock with its peers, through its own collectives.

    FSDP gathers shards in every forward, and sequence or cfg parallelism
    exchanges activations in every step. Pure data parallelism runs none inside
    a step, and an adaptive sampler can take another number of steps on each
    slice, where a per-step exchange would itself deadlock; data parallelism
    beside sequence parallelism splits the world the same way. Read from the
    topology alone, the same on every rank.
    """
    topo = topology if isinstance(topology, dict) else {}
    if not world or int(world) < 2:
        return False
    if topo.get("fsdp"):
        return True
    sp = int(topo.get("ulysses", 1)) * int(topo.get("ring", 1))
    return int(topo.get("dp", 1)) == 1 and (sp > 1 or int(topo.get("cfg", 1)) > 1)


def bind(cancel_event: Any, worker: Any) -> None:
    """Make this render's step callback cross the cancel flag, where the fleet is step-locked."""
    if cancel_event is not None and step_locked(getattr(worker, "topology", {}),
                                                getattr(worker, "world", None)):
        setattr(cancel_event, _AGREE_ATTR, True)


def at_step(cancel_event: Any) -> bool:
    """Whether the render stops at this step boundary: this rank's flag, crossed on a step-locked fleet."""
    local = bool(cancel_event.is_set())
    if not getattr(cancel_event, _AGREE_ATTR, False):
        return local
    return partial_load_guard.all_ranks_verdict(not local) != 1


def cross_cancel(worker: Any) -> None:
    """Cross ``CANCELLED`` in the exchange the peers reach first; best effort, never raises.

    That is the readiness exchange where the topology takes one, else (FSDP)
    the guard's flag; both are one element, the shape of this vote.
    """
    world = int(getattr(worker, "world", 0) or 0)
    if world < 2 or partial_load_guard._distributed_world() <= 1:
        return
    log.info("render cancelled on this rank before sampling; crossing the cancel so every peer stops too")
    try:
        partial_load_guard._all_ranks_min([partial_load_guard.CANCELLED])
    except Exception as exc:
        log.warning("the cancel was not crossed (%r); a peer may wait until the fleet is recycled", exc)
