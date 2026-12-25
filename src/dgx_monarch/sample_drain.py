"""Bound optional result collection after pipeline cancellation."""
from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any


def _expected_world(handle: Any, topo: Any) -> int | None:
    hw = getattr(handle, "world", None)
    tw = getattr(topo, "world", None)
    if type(hw) is int and type(tw) is int:
        return hw if hw == tw and hw >= 1 else None
    val = hw if type(hw) is int else tw
    return val if type(val) is int and val >= 1 else None


def check_worker_cancel(
    results: Any,
    *,
    handle: Any,
    topo: Any,
    future: Any,
    render_id: str | None,
) -> tuple[bool, str | None]:
    """Verify unanimous per-rank affirmative cancellation replies for this render.

    Returns ``(False, None)`` when no reply reports cancellation. Returns
    ``(True, message)`` only when every expected rank affirmatively answered
    ``cancelled=True`` for this exact render ID, world, and setup generation.
    Raises ``RuntimeError`` on partial, mixed, duplicate, or stale replies so
    the caller abandons the lease safely.
    """
    if not isinstance(results, list):
        return False, None
    if not any(isinstance(row, Mapping) and row.get("cancelled") for row in results):
        return False, None
    from . import mesh_setup

    expected_world = _expected_world(handle, topo)
    if (not isinstance(future, mesh_setup.SetupBoundFuture)
            or future.handle is not handle
            or type(future.generation) is not int or future.generation < 0):
        raise RuntimeError("missing or invalid setup authority for worker cancellation replies")
    expected_gen = future.generation
    if (expected_world is None or len(results) != expected_world
            or not isinstance(render_id, str) or not render_id):
        raise RuntimeError("incomplete or inconsistent worker cancellation replies")
    seen_ranks: set[int] = set()
    message: str | None = None
    for row in results:
        if not isinstance(row, dict) or row.get("cancelled") is not True:
            raise RuntimeError("incomplete or inconsistent worker cancellation replies")
        if row.get("latent") is not None:
            raise RuntimeError("incomplete or inconsistent worker cancellation replies")
        if row.get("render_id") != render_id:
            raise RuntimeError("stale or mismatched render_id in worker cancellation reply")
        rank = row.get("rank")
        world = row.get("world")
        if (type(world) is not int or world != expected_world
                or type(rank) is not int or not 0 <= rank < expected_world
                or rank in seen_ranks):
            raise RuntimeError("invalid or duplicate rank in worker cancellation replies")
        gen = row.get("setup_generation")
        if type(gen) is not int or gen != expected_gen:
            raise RuntimeError("stale setup_generation in worker cancellation reply")
        seen_ranks.add(rank)
        if message is None and isinstance(row.get("message"), str) and row["message"]:
            message = row["message"]
    if seen_ranks != set(range(expected_world)):
        raise RuntimeError("incomplete rank coverage in worker cancellation replies")
    return True, message


def worker_cancel_error(
    results: Any, *, handle: Any, topo: Any, future: Any, render_id: str | None,
) -> BaseException | None:
    """Return a RenderCancelledError on unanimous cancellation, else None."""
    ok, message = check_worker_cancel(
        results, handle=handle, topo=topo, future=future, render_id=render_id)
    if not ok:
        return None
    from .actor.sampling import RenderCancelledError

    return RenderCancelledError(message or "distributed render cancelled by the ComfyUI driver")


def collect(
    handle: Any, future: Any, timeout_s: float, activity_fn: Any, deadline: float | None,
) -> list:
    """Pass the absolute deadline only to the native mesh collector."""
    if deadline is None:
        return handle.collect_sample(future, activity_fn=activity_fn, timeout_s=timeout_s)
    from .mesh import MeshHandle

    collect_sample = handle.collect_sample
    if getattr(collect_sample, "__func__", None) is MeshHandle.collect_sample:
        return collect_sample(
            future, timeout_s=timeout_s, activity_fn=activity_fn, drain_deadline=deadline)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("pipeline drain deadline reached")
    return collect_sample(future, timeout_s=min(timeout_s, remaining), activity_fn=activity_fn)


def wait(future: Any, timeout_s: float, activity_fn: Any, deadline: float,
         budget: float, slice_s: float) -> Any:
    """Silence after cancellation limits the wait but cannot establish a stall.

    Count idle time only from this wait or a later progress message. Preserve
    the original timeout when an allowance runs out, without another poll.
    """
    from . import mesh_runtime

    start = time.monotonic()
    end = min(deadline, start + timeout_s)
    guarded = activity_fn is not None and budget > 0
    idle_end = start + budget if guarded else end
    while True:
        remaining = min(end, idle_end) - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("cancelled sample wait expired")
        try:
            return mesh_runtime.get_off_loop(
                future, min(slice_s, remaining) if guarded else remaining, "dgxm-await-sample")
        except TimeoutError:
            if not guarded or time.monotonic() >= end:
                raise
            idle_end = max(start, float(activity_fn())) + budget
            if time.monotonic() >= idle_end:
                raise
