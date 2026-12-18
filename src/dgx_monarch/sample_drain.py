"""Bound optional result collection after pipeline cancellation."""
from __future__ import annotations

import time
from typing import Any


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
