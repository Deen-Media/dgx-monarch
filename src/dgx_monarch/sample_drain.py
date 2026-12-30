"""Bound the wait for a sample: the stall budget, and optional collection after pipeline cancellation."""
from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping
from typing import Any

from .log import get_logger

log = get_logger(__name__)

SAMPLE_STALL_ENV = "DGXM_SAMPLE_STALL_TIMEOUT_S"
SAMPLE_STALL_DEFAULT_S = 600.0


def stall_budget_s() -> float:
    """The configured stall budget; 0 or negative disables the guard, inf never stalls."""
    raw = os.environ.get(SAMPLE_STALL_ENV)
    if raw is None:
        return SAMPLE_STALL_DEFAULT_S
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if math.isnan(value):  # nan compares false both ways: it would stall on the first slice
        log.warning("ignoring non-numeric %s=%r; using the default stall budget", SAMPLE_STALL_ENV, raw)
        return SAMPLE_STALL_DEFAULT_S
    return value


def _expected_world(handle: Any, topo: Any) -> int | None:
    hw = getattr(handle, "world", None)
    tw = getattr(topo, "world", None)
    if type(hw) is int and type(tw) is int:
        return hw if hw == tw and hw >= 1 else None
    val = hw if type(hw) is int else tw
    return val if type(val) is int and val >= 1 else None


def _says_cancelled(row: Any) -> bool:
    return isinstance(row, Mapping) and bool(row.get("cancelled"))


def result_is_inline(result: Any) -> bool:
    """Return True only for an inline message descriptor with no worker RDMA backing."""
    if not isinstance(result, dict):
        return False
    latent = result.get("latent")
    if not isinstance(latent, dict):
        return False
    return (
        latent.get("kind") == "message"
        and "tensor" in latent
        and latent["tensor"] is not None
        and "owner_token" not in latent
        and "parts" not in latent
        and "setup_generation" not in latent
    )


def every_worker_ended(results: Any, *, handle: Any, topo: Any, future: Any, render_id: str | None) -> bool:
    """Whether every rank answered this render and none still holds a result the driver would fetch.

    A cancelled render then ends its lease, and the fleet keeps its models. Beside data parallelism the
    ranks stop on their own, so some may answer with a finished result and some with a cancel; each
    cancel must be this render's own (``fleet_job_cancel``'s rule, with the rank and world it had here).
    """
    from . import mesh_setup

    world = _expected_world(handle, topo)
    if (world is None or not isinstance(results, list) or not isinstance(future, mesh_setup.SetupBoundFuture)
            or future.handle is not handle):
        return False
    ranks = []
    for row in results:
        if _says_cancelled(row):
            fits = (row["cancelled"] is True and row.get("latent") is None and render_id
                    and row.get("render_id") == render_id and row.get("world") == world
                    and row.get("setup_generation") == future.generation)
        else:
            fits = result_is_inline(row) or (isinstance(row, dict) and row.get("latent", row) is None)
        if not fits or type(row.get("rank")) is not int:
            return False
        ranks.append(row["rank"])
    return sorted(ranks) == list(range(world))


def check_worker_cancel(
    results: Any,
    *,
    handle: Any,
    topo: Any,
    future: Any,
    render_id: str | None,
    alone: bool = False,
) -> tuple[bool, str | None]:
    """Verify unanimous per-rank affirmative cancellation replies for this render.

    Returns ``(False, None)`` when no reply reports cancellation. Returns
    ``(True, message)`` only when every expected rank affirmatively answered
    ``cancelled=True`` for this exact render ID, world, and setup generation.
    Raises ``RuntimeError`` on partial, mixed, duplicate, or stale replies so
    the caller abandons the lease safely. ``alone`` is for a Fleet job, whose
    Worker is set up as a world of its own: rank 0 of 1, whatever the mesh spans.
    """
    if not isinstance(results, list):
        return False, None
    if not any(_says_cancelled(row) for row in results):
        return False, None
    from . import mesh_setup

    expected_world = 1 if alone else _expected_world(handle, topo)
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
    results: Any, *, handle: Any, topo: Any, future: Any, render_id: str | None, alone: bool = False,
) -> BaseException | None:
    """Return a RenderCancelledError on unanimous cancellation, else None."""
    ok, message = check_worker_cancel(
        results, handle=handle, topo=topo, future=future, render_id=render_id, alone=alone)
    if not ok:
        return None
    from .actor.sampling import RenderCancelledError

    return RenderCancelledError(message or "distributed render cancelled by the ComfyUI driver")


def fleet_job_cancel(
    handle: Any, future: Any, render_id: str | None, result: Any,
) -> tuple[BaseException | None, bool]:
    """The cancel one Fleet job answered, and whether it was clean and so ends the job's lease.

    ``(None, False)`` for any other result. A reply that does not fit this job
    is an error, and the caller abandons its lease.
    """
    try:
        error = worker_cancel_error(
            [result], handle=handle, topo=None, future=future, render_id=render_id, alone=True)
    except RuntimeError as exc:
        return exc, False
    return error, error is not None


def collect(
    handle: Any, future: Any, timeout_s: float, activity_fn: Any, deadline: float | None,
    failures_fn: Any = None,
) -> list:
    """Pass the absolute deadline and the failure reports only to the native mesh collector."""
    if deadline is None and failures_fn is None:
        return handle.collect_sample(future, activity_fn=activity_fn, timeout_s=timeout_s)
    from .mesh import MeshHandle

    collect_sample = handle.collect_sample
    native = getattr(collect_sample, "__func__", None) is MeshHandle.collect_sample
    watched: dict[str, Any] = {"failures_fn": failures_fn} if native and failures_fn is not None else {}
    if deadline is None:
        return collect_sample(future, activity_fn=activity_fn, timeout_s=timeout_s, **watched)
    if native:
        return collect_sample(
            future, timeout_s=timeout_s, activity_fn=activity_fn, drain_deadline=deadline, **watched)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("pipeline drain deadline reached")
    return collect_sample(future, timeout_s=min(timeout_s, remaining), activity_fn=activity_fn)


def wait(future: Any, timeout_s: float, activity_fn: Any, deadline: float,
         budget: float, slice_s: float, *, handle: Any = None, failures_fn: Any = None) -> Any:
    """Silence after cancellation limits the wait but cannot establish a stall.

    Count idle time only from this wait or a later progress message. Preserve
    the original timeout when an allowance runs out, without another poll. A
    rank that reported its failure is no silence: past its grace the wait ends
    as an ordinary one does (rank_failure.raise_if_unanswered).
    """
    from . import mesh_runtime, rank_failure

    start = time.monotonic()
    end = min(deadline, start + timeout_s)
    guarded = activity_fn is not None and budget > 0
    sliced = guarded or failures_fn is not None
    idle_end = start + budget if guarded else end
    while True:
        remaining = min(end, idle_end) - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("cancelled sample wait expired")
        try:
            grace = rank_failure.grace_left(handle, failures_fn, start)
            return mesh_runtime.get_off_loop(
                future, min(slice_s, remaining, grace) if sliced else remaining, "dgxm-await-sample")
        except TimeoutError:
            rank_failure.raise_if_unanswered(handle, failures_fn, start)
            if not sliced or time.monotonic() >= end:
                raise
            if not guarded:
                continue
            idle_end = max(start, float(activity_fn())) + budget
            if time.monotonic() >= idle_end:
                raise
