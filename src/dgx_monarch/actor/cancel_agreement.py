"""A cancel every rank of a fleet acts on at the same point.

The driver sends ``cancel_sample`` to every rank, and each rank sets its own
event when the message lands, so the ranks see a cancel at different moments.
A rank that stops on its own event while its peer goes on leaves that peer in
the next collective until the driver recycles the fleet. So the ranks agree:

- At each step boundary, on a fleet whose model calls run collectives
  (``step_locked``: FSDP, sequence or cfg parallelism), every rank crosses its
  flag in one one-element MIN before it reads it (``at_step``), over the ranks
  that share its model calls: the default group where they span the world,
  else this rank's own sequence, cfg or replica group, which the calls'
  collectives already use (``cond_batch_agreement.exchange_group_kind``). Every
  rank of that group stops at the same step or none does. Beside data
  parallelism each data-parallel group agrees within itself, so a group whose
  adaptive sampler takes other steps never waits on another. The latent is
  never touched.
- Before the sampler, a rank that sees the cancel crosses ``CANCELLED`` in the
  exchange its peers reach first (``cross_cancel``): the readiness exchange, or
  under FSDP the guard's one-flag exchange; each of those reads it as a peer's
  cancel and raises ``RenderCancelledError``, never a refusal. Those exchanges
  span the world, so every data-parallel group stops there.

The driver's half (retiring the lease when every rank answers cancelled) is
not here, and a driver without it still recycles, as before.
"""
from __future__ import annotations

from typing import Any

from ..log import get_logger
from . import cond_batch_agreement, partial_load_guard

log = get_logger(__name__)

_AGREE_ATTR = "agree_at_step"  # on the render's cancel event: the group this fleet crosses it over
_WORLD = "world"


def step_locked(topology: Any, world: Any) -> bool:
    """Whether every rank runs every step in lock with the ranks that share its model calls.

    FSDP gathers shards in every forward, and sequence or cfg parallelism
    exchanges activations in every step. Pure data parallelism runs none inside
    a step, and an adaptive sampler can take another number of steps on each
    slice, where a per-step exchange would itself deadlock. Read from the
    topology alone, the same on every rank.
    """
    if not world or int(world) < 2:
        return False
    return cond_batch_agreement.shards_model_calls(topology)


def bind(cancel_event: Any, worker: Any) -> None:
    """Make this render's step callback cross the cancel flag, where the fleet is step-locked."""
    topology = getattr(worker, "topology", {})
    if cancel_event is not None and step_locked(topology, getattr(worker, "world", None)):
        setattr(cancel_event, _AGREE_ATTR, cond_batch_agreement.exchange_group_kind(topology) or _WORLD)


def at_step(cancel_event: Any) -> bool:
    """Whether the render stops at this step boundary: this rank's flag, crossed where the fleet is step-locked."""
    local = bool(cancel_event.is_set())
    kind = getattr(cancel_event, _AGREE_ATTR, None)
    if not kind:
        return local
    if kind == _WORLD:
        if partial_load_guard._distributed_world() <= 1:
            try:
                cancel_event._dgxm_unsafe_cancel_cleanup = True
            except Exception:
                pass
            return local
        return partial_load_guard.all_ranks_verdict(not local) != 1
    if cond_batch_agreement._world() <= 1:
        try:
            cancel_event._dgxm_unsafe_cancel_cleanup = True
        except Exception:
            pass
        return local
    # One int64 MIN over the group: 1 while no rank of it is cancelled.
    group = cond_batch_agreement._call_group(kind)
    if group is None:
        try:
            cancel_event._dgxm_unsafe_cancel_cleanup = True
        except Exception:
            pass
        return local
    return cond_batch_agreement.leanest_free_memory(int(not local), group) != 1


def cross_cancel(worker: Any, exc: BaseException | None = None) -> bool:
    """Cross ``CANCELLED`` in the exchange the peers reach first; best effort, never raises.

    That is the readiness exchange where the topology takes one, else (FSDP)
    the guard's flag; both are one element, the shape of this vote. Marks
    ``exc._dgxm_unsafe_cancel_cleanup`` when a required multi-rank exchange
    could not complete so the rank never issues an affirmative cancel reply.
    """
    world = int(getattr(worker, "world", 0) or 0)
    if world < 2:
        return True
    if partial_load_guard._distributed_world() <= 1:
        log.warning(
            "the cancel was not crossed (process group unavailable); "
            "a peer may wait until the fleet is recycled",
        )
        if exc is not None:
            try:
                exc._dgxm_unsafe_cancel_cleanup = True  # type: ignore[attr-defined]
            except Exception:
                pass
        return False
    log.info("render cancelled on this rank before sampling; crossing the cancel so every peer stops too")
    try:
        partial_load_guard._all_ranks_min([partial_load_guard.CANCELLED])
        return True
    except Exception as collective_exc:
        log.warning(
            "the cancel was not crossed (%r); a peer may wait until the fleet is recycled",
            collective_exc,
        )
        if exc is not None:
            try:
                exc._dgxm_unsafe_cancel_cleanup = True  # type: ignore[attr-defined]
            except Exception:
                pass
        return False
