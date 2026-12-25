"""Driver-side telemetry routes on ComfyUI's own web server.

`dgxm top` and other readers (Grafana agents, curl, scripts) read cluster
state over plain HTTP instead of attaching a second Monarch client, which
can wedge the driver.

  GET  /dgxm/telemetry  full JSON: worker status (cached ~1 s) + host planes
                        + event rings (driver + workers) + render progress
                        + gate ledger summary + ComfyUI commit + mesh health
                        + readiness
  GET  /dgxm/metrics    Prometheus text exposition of the numeric subset
  POST /dgxm/recycle    confirmed attached-mesh reset from the sidebar
  GET  /dgxm/consents   pending consent cards, active consents, the toggle
  POST /dgxm/consent    accept, dismiss, revoke, auto-rescue (consent_routes)
  GET  /dgxm/execution-events  prompt-bound runtime observations; each read
                        renews a 30 s observer lease (execution_event_routes)

GET /dgxm/execution-events is the one GET that changes driver state: its
lease turns on observation hooks for every render until it lapses. The other
GET routes are read-only. Worker status is served from a short cache so a
dashboard polling at a few Hz costs the cluster one status call per second
at most; when no mesh is up, the routes still answer with the driver-local
planes (progress, events, ledger) and workers: [].

The reset POST has CSRF checks (action header, same-origin Host and Origin,
Fetch Metadata) against drive-by browser requests, but they do not
authenticate a user: that stays with ComfyUI's authentication middleware.
docs/THREAT_MODEL.md lists every route above.
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib
import sys
import threading
import time
from collections.abc import Mapping

from .. import mesh_health, mesh_runtime, reconcile_running
from ..constants import RECYCLE_HTTP_DEADLINE_S
from ..log import get_logger
from . import recycle_guard
from .action_security import _action_request_allowed, _recycle_request_allowed
from .metrics_route import _metrics_text
from .strict_json import _json_payload

__all__ = ["_action_request_allowed", "_recycle_request_allowed", "register"]

log = get_logger(__name__)

# Both caches: process lifetime, unkeyed, one slot each, refreshed in place
# past _CACHE_TTL_S and holding last-observed facts meanwhile. A failed
# telemetry refresh marks readiness unknown. A failed worker poll serves this
# fleet's last good rows, or a status_error row (read as unknown) with none.
# Each slot's "t" is a time.monotonic() stamp, so a wall-clock step cannot
# stretch or cut the TTL. The 0.0 start and reset value reads as expired,
# because the Linux monotonic clock counts from boot. The "t" inside a
# telemetry payload stays wall clock.
_CACHE: dict = {
    "t": 0.0, "workers": [], "inflight": False, "busy_note": None,
    "generation": 0, "fresh": False,
}
_CACHE_LOCK = threading.Lock()
_CACHE_TTL_S = 1.0
_TELEMETRY_CACHE: dict = {
    "t": 0.0, "data": None, "inflight": False, "generation": 0,
}  # process lifetime, same rule
_TELEMETRY_CACHE_LOCK = threading.Lock()
# GET routes: the worker status call inside is bounded (timeout_s=10 in
# _workers()); 30 s leaves room for host_stats(), the ledger scan and
# nvidia-smi in _telemetry_uncached() without hanging a poller.
_TELEMETRY_TIMEOUT_S = 30.0
# POST /dgxm/recycle: recycle_detailed() bounds the sequential group teardown
# and ProcMesh stop at 180 s. The other 80 s keep this HTTP deadline from
# racing a slow but legitimate internal resolution. Studio reads the same value.
_RECYCLE_TIMEOUT_S = RECYCLE_HTTP_DEADLINE_S
_RECYCLE_MIN_INTERVAL_S = 1.0
_RECYCLE_RATE_LOCK = threading.Lock()
# Process lifetime, one global write gate: reset ownership is driver-wide.
_RECYCLE_RATE: dict[str, object] = {"active": False, "last_finished": float("-inf")}


def _begin_recycle_request(now: float | None = None) -> bool:
    return recycle_guard.begin(
        _RECYCLE_RATE, _RECYCLE_RATE_LOCK, _RECYCLE_MIN_INTERVAL_S, now)


def _finish_recycle_request(now: float | None = None) -> None:
    recycle_guard.finish(_RECYCLE_RATE, _RECYCLE_RATE_LOCK, now)


def invalidate_telemetry_caches() -> None:
    """Drop pre-reset observations and fence refreshes already in flight."""
    from ..service_observations import services

    services.invalidate()
    with _CACHE_LOCK:
        _CACHE.update(
            t=0.0, workers=[], busy_note=None, fresh=False,
            generation=int(_CACHE.get("generation", 0)) + 1,
        )
    with _TELEMETRY_CACHE_LOCK:
        _TELEMETRY_CACHE.update(
            t=0.0, data=None,
            generation=int(_TELEMETRY_CACHE.get("generation", 0)) + 1,
        )


def _busy_render_key() -> str | None:
    """A key for the render this driver has open right now, or None if idle.

    The driver's own progress tracker is the least invasive in-flight signal
    here: it lives in this process, opens before dispatch (render_submit.py
    starts it ahead of submit_sample) and closes in the render's cleanup, so it
    spans every moment a worker can be too busy to answer a status ping. Lease
    and pending-render state would need mesh internals and a lock this
    read-only route must never take.

    The key is the render's start stamp, which start() holds steady across
    overlapping pipeline submissions, so one busy window notes itself once.
    """
    from ..telemetry import render_progress

    try:
        snapshot = render_progress.snapshot()
    except Exception:
        return None
    if not snapshot.get("active"):
        return None
    return f"{snapshot.get('started')}"


def _has_last_good_data(rows: list) -> bool:
    """True when the worker cache holds a real snapshot to fall back on.

    A non-empty cache is not proof of a fallback: _workers() seeds an empty
    cache with a single {"status_error": ...} row and keeps that row until a
    poll succeeds; the panel reads it as unknown and `dgxm top` shows no worker.
    Only rows without that field are data an operator can still trust while a
    refresh is failing.
    """
    return any(isinstance(row, Mapping) and "status_error" not in row
               for row in rows)


def _log_refresh_failure(exc: BaseException) -> None:
    """Log a failed status poll at INFO when the cache absorbs it, else WARNING.

    A worker answers status on the same actor that runs the render, so the
    fixed 10 s ping can expire while the ranks are saturated. The cache
    tolerates that (last good wins, the next tick recovers), so a timeout
    during a render with a last-good snapshot to serve logs one INFO note per
    render, not one per 2.5 s panel poll. Anything else warns: an idle fleet, a
    failure that is not a timeout, or no last-good snapshot, which is a fresh
    fleet's state until its first successful poll, when the panel blanks and
    the operator must be told.

    Placement is part of the contract: this takes _CACHE_LOCK, which is not
    reentrant, so the call site must stay outside both locked blocks.
    """
    key = _busy_render_key()
    if key is not None and isinstance(exc, TimeoutError):
        with _CACHE_LOCK:
            absorbed = _has_last_good_data(_CACHE["workers"])
            noted = _CACHE.get("busy_note") == key
            if absorbed:
                _CACHE["busy_note"] = key
        if absorbed:
            if not noted:
                log.info("worker status poll timed out while a render is in "
                         "flight; this is expected under load and the panel "
                         "keeps its last good data")
            return
    log.warning("worker status refresh failed: %r", exc)


def _workers() -> list:
    """Worker status with a single-flight, last-good-wins cache.

    Polls overlap on the thread pool (panel, dgxm top, scrapers). At most one refresh
    is in flight; the others serve the cached snapshot. A failed refresh never overwrites
    a good snapshot: it only bumps the timestamp, so retries back off for one TTL."""
    mesh_mod = sys.modules.get("dgx_monarch.mesh") or importlib.import_module("dgx_monarch.mesh")
    with _CACHE_LOCK:
        if time.monotonic() - _CACHE["t"] < _CACHE_TTL_S or _CACHE["inflight"]:
            return _CACHE["workers"]
        generation = int(_CACHE.get("generation", 0))
        _CACHE["inflight"] = True
        _CACHE["fresh"] = False
    results: list = []
    ok = True
    try:
        with getattr(mesh_mod, "_MESH_LOCK", None) or contextlib.nullcontext():
            attached = list(mesh_mod._MESHES.values())
        handle = mesh_health.reported_handle(attached)  # the fleet the mesh row describes
        fleet = mesh_runtime.fleet_key(handle)
        with _CACHE_LOCK:  # one fleet's rows never stand for another's
            _CACHE.update(fleet=fleet, workers=_CACHE["workers"] if _CACHE.get("fleet", fleet) == fleet else [])
        if handle is not None and getattr(handle, "setup_key", None) is not None:
            # A poll that meets a dead fleet sets off its cleanup and returns at once.
            with reconcile_running.caller_does_not_wait():
                results = handle.call_all("status", timeout_s=10)
    except Exception as exc:
        ok = False
        _log_refresh_failure(exc)
        results = [{"status_error": type(exc).__name__}]
    with _CACHE_LOCK:
        _CACHE["inflight"] = False
        if generation != int(_CACHE.get("generation", 0)):
            return _CACHE["workers"]
        _CACHE["t"] = time.monotonic()
        _CACHE["fresh"] = ok
        if ok or not _CACHE["workers"]:
            _CACHE["workers"] = results
        return _CACHE["workers"]


def _worker_snapshot() -> tuple[list, dict]:
    rows = _workers()
    with _CACHE_LOCK:
        fresh = (rows is _CACHE["workers"] and _CACHE.get("fresh") is True
                 and not _CACHE["inflight"] and time.monotonic() - _CACHE["t"] < _CACHE_TTL_S)
    return rows, {"fresh": fresh}


def _ledger_summary() -> dict:
    try:
        import folder_paths

        from ..gate_contexts import ledger_summary
        from ..gate_ledger import GateLedger

        # Verdicts per combination and context; audit rows count apart (gate_contexts).
        return ledger_summary(GateLedger(folder_paths.get_output_directory()).entries())
    except Exception:
        return {}


def _with_readiness(snapshot: dict) -> dict:
    from ..operator_readiness import readiness_from_telemetry_payload

    snapshot["readiness"] = readiness_from_telemetry_payload(snapshot)
    return snapshot


def _stale_snapshot(cached: object, marker: str) -> dict:
    """The last payload, marked, with the mesh row read now: no handle lock, never a wait on a stop.

    A poll that arrives while a refresh is in flight, or after one failed,
    must still see the mesh as it is, or `dgxm status` and `doctor` read an old
    row, or none at all before the first refresh ends.
    """
    from ..mesh_health import mesh_health_snapshot

    snapshot = dict(cached) if isinstance(cached, dict) else {
        "t": time.time(), "workers": []}
    snapshot["telemetry_error"] = marker
    snapshot["mesh"] = mesh_health_snapshot()
    return _with_readiness(snapshot)


def _telemetry_uncached() -> dict:
    from .. import (
        monarch_diagnostics,
        monarch_policy,
        native_return_latch,
        return_diagnostics,
        runtime_diagnostics,
        telemetry,
        telemetry_fleet,
        vae_decode_telemetry,
    )
    from ..gate_ledger import comfy_commit
    from ..mesh_health import mesh_health_snapshot
    from ..monarch_capabilities import diagnostic_identity
    from ..service_observations import services

    raw_workers, status_poll = _worker_snapshot()
    workers = [
        ({**worker, "events": telemetry.public_event_tail(worker.get("events"), 32)}
         if isinstance(worker, dict) and "events" in worker
         else (dict(worker) if isinstance(worker, dict) else worker))
        for worker in (raw_workers if isinstance(raw_workers, list) else ())
    ]
    snapshot = {
        "t": time.time(),
        "comfy": comfy_commit(),
        "driver_host": telemetry.host_stats(),
        # The Fleet block and the last VAE decode sit inside the render block
        # they belong to, so every reader of `render` gets them without a second key.
        "render": vae_decode_telemetry.with_vae_decode(
            telemetry_fleet.with_fleet(telemetry.render_progress.snapshot())),
        "events": telemetry.events_tail(64),
        "diagnostics": runtime_diagnostics.snapshot(),
        "return_ownership": return_diagnostics.driver_snapshot(),
        "native_return_latch": native_return_latch.snapshot(),
        "monarch_policy": monarch_policy.snapshot(),
        # Driver metrics/OTLP export state: requested is monarch_policy, running is this.
        "monarch_diagnostics": monarch_diagnostics.status(),
        "diagnostic_identity": diagnostic_identity(),
        "ledger": _ledger_summary(),
        # Lease and teardown state, which _busy_render_key does not read: the
        # accessor reads it in the mesh layer, under that layer's lock order,
        # and hands this route a plain dict.
        "mesh": mesh_health_snapshot(),
        "workers": workers,
        "status_poll": status_poll,
        "worker_services": services.snapshot(),
    }
    return _with_readiness(snapshot)


def _telemetry() -> dict:
    """Whole-payload, single-flight cache shared by the JSON and metrics routes.

    Concurrent polls share one snapshot, so host_stats(), the ledger scan and
    nvidia-smi run once per refresh, not once per request. A failed refresh
    keeps the last payload, marked with telemetry_error.
    """
    now = time.monotonic()
    with _TELEMETRY_CACHE_LOCK:
        cached = _TELEMETRY_CACHE["data"]
        if now - _TELEMETRY_CACHE["t"] < _CACHE_TTL_S:
            if isinstance(cached, dict) and "worker_services" in cached:
                return _with_readiness(dict(cached))
            return cached if isinstance(cached, dict) else {}
        if _TELEMETRY_CACHE["inflight"]:
            return _stale_snapshot(cached, "RefreshInFlight")
        generation = int(_TELEMETRY_CACHE.get("generation", 0))
        _TELEMETRY_CACHE["inflight"] = True

    try:
        fresh = _telemetry_uncached()
    except Exception as exc:
        log.warning("telemetry refresh failed: %r", exc)
        with _TELEMETRY_CACHE_LOCK:
            _TELEMETRY_CACHE["inflight"] = False
            if generation != int(_TELEMETRY_CACHE.get("generation", 0)):
                return _stale_snapshot(
                    _TELEMETRY_CACHE["data"], "CacheInvalidated")
            _TELEMETRY_CACHE["t"] = time.monotonic()
            stale = _stale_snapshot(_TELEMETRY_CACHE["data"], type(exc).__name__)
            _TELEMETRY_CACHE["data"] = stale
            return stale
    with _TELEMETRY_CACHE_LOCK:
        if generation != int(_TELEMETRY_CACHE.get("generation", 0)):
            _TELEMETRY_CACHE["inflight"] = False
            return _stale_snapshot(_TELEMETRY_CACHE["data"], "CacheInvalidated")
        _TELEMETRY_CACHE.update(t=time.monotonic(), data=fresh, inflight=False)
        return fresh


def _with_driver_rules(payload: dict) -> dict:
    """``payload`` with what this process's driver-only rules are doing now, for doctor's row.

    Read on every request and never cached. The rest of a payload can be the
    last good answer of a refresh that failed or is still running (it then
    carries ``telemetry_error``), or up to a second old; a rule that has since
    stepped aside must not be reported as on.
    """
    from .. import vae_decode_relief, vae_encode_item

    return {**payload, "driver_rules": {"vae_encode_item": vae_encode_item.state(),
                                        "vae_decode_relief": vae_decode_relief.state()}}


def _telemetry_payload() -> dict:
    """What ``/dgxm/telemetry`` answers: the cached snapshot with the live driver rules."""
    return _with_driver_rules(_telemetry())


async def _await_bounded(fn, timeout_s: float):
    """Run a blocking function off-loop under an HTTP response deadline.

    A Monarch future wait on aiohttp's event-loop thread would stall the server.
    Use a worker thread and ``wait_for`` so an unresponsive call returns a 503
    through the route's timeout handler instead of holding the connection open.
    """
    return await asyncio.wait_for(
        asyncio.get_running_loop().run_in_executor(None, fn), timeout=timeout_s)


async def _await_recycle_bounded(fn, timeout_s: float):
    return await recycle_guard.await_settlement(
        fn, timeout_s, invalidate_telemetry_caches, _finish_recycle_request)


def register() -> None:
    """Attach the routes to PromptServer; a headless import is a no-op."""
    try:
        from aiohttp import web
        from server import PromptServer

        app = PromptServer.instance
    except Exception:
        return
    if getattr(app, "_dgxm_routes", False):
        return

    @app.routes.get("/dgxm/telemetry")
    async def dgxm_telemetry(_request):
        try:
            data = await _await_bounded(_telemetry_payload, _TELEMETRY_TIMEOUT_S)
        except TimeoutError:
            from ..mesh_health import mesh_health_snapshot  # lock-free: the mesh row stays readable

            return web.json_response(_with_driver_rules(
                {"t": time.time(), "workers": [], "telemetry_error": "TimeoutError",
                 "mesh": mesh_health_snapshot()}), status=503)
        return web.json_response(_json_payload(data))

    @app.routes.post("/dgxm/recycle")
    async def dgxm_recycle(request):
        """Reset the client-owned mesh (ClearVRAM level=recycle).

        Persistent worker services keep running; blocking work stays off-loop.
        The checks below are CSRF controls, not user authentication.
        """
        allowed, detail = _recycle_request_allowed(request.headers, request.scheme)
        if not allowed:
            log.warning("%s", detail)  # the reply's own words
            raise web.HTTPForbidden(text=detail)
        if not _begin_recycle_request():
            detail = "another attached-mesh reset is active or just settled; wait before retrying"
            log.warning("%s", detail)  # the reply's own words
            return web.json_response(
                {"ok": False, "status": "rate_limited", "retryable": True, "detail": detail},
                status=429,
                headers={"Retry-After": str(int(_RECYCLE_MIN_INTERVAL_S))},
            )

        def _do():
            # The teardown the card's Clear and retry shares (recycle_drain.py).
            from . import recycle_drain

            return recycle_drain.recycle_attached_mesh()

        try:
            result, status = await _await_recycle_bounded(_do, _RECYCLE_TIMEOUT_S)
        except TimeoutError:
            return web.json_response(
                {
                    "ok": False,
                    "status": "overall_timed_out",
                    "retryable": False,
                    "detail": (
                        "attached-mesh reset passed its server deadline; teardown may "
                        "still be running, so check mesh status before another reset"
                    ),
                },
                status=503)
        except Exception as exc:
            log.error(
                "attached-mesh reset raised an unexpected %s",
                type(exc).__name__,
            )
            return web.json_response(
                {
                    "ok": False,
                    "status": "unexpected_failure",
                    "retryable": False,
                    "detail": (
                        "attached-mesh reset failed unexpectedly and its outcome is "
                        "unknown; check mesh status and the driver log before retrying"
                    ),
                },
                status=503)
        return web.json_response(_json_payload(result), status=status)

    @app.routes.get("/dgxm/metrics")
    async def dgxm_metrics(_request):
        try:
            data = await _await_bounded(_telemetry, _TELEMETRY_TIMEOUT_S)
        except TimeoutError:
            return web.json_response(
                {"t": time.time(), "workers": [], "telemetry_error": "TimeoutError"},
                status=503)
        return web.Response(text=_metrics_text(data), content_type="text/plain")

    from . import consent_routes, execution_event_routes

    consent_routes.register(app, web)
    execution_event_routes.register(app, web)

    # Queue-time graph advice is not a route, so a server that cannot take its
    # handler (an older ComfyUI, or the canary's instance built without
    # __init__) still gets every route above.
    try:
        from ..graph_advisor import register_on_prompt

        register_on_prompt(app)
    except Exception as exc:
        log.warning("graph advisor not registered: %r", exc)

    app._dgxm_routes = True
    log.info("dgxm routes registered: /dgxm/telemetry /dgxm/metrics /dgxm/recycle "
             "/dgxm/consents /dgxm/consent /dgxm/execution-events")
