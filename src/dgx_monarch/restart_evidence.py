"""The death a Worker restart leaves, read from the loops' ids where no fault recorded it.

docs/TROUBLESHOOTING.md #2 and #87. When every Worker loop restarts under an
attached fleet, that fleet's actors die with their loops. A render that meets
them learns it from a delivery failure or a SupervisionError and heals
(restart_reattach). Reset attached mesh learns nothing that way: it holds the
deliberate-teardown token from its first step, so every supervision event is
absorbed as its own teardown and no death is recorded
(mesh_helpers.publish_supervision_failure_state). Its stop then asked no
liveness proof, and the timeout Monarch can end that stop with was read as one
with no death behind it, which nothing but a ComfyUI restart lifted.

The evidence here is the render's own: every loop's id against the id this
fleet dialed (restart_reattach.read_moves), read before any lock with
``PRECHECK_PROBE_S`` per host. Only "every loop serves a new id" counts. Some
loops moved, none moved, or an id that could not be read records nothing, so
an unknown is never read as a death. The death report it writes lets the stop
end on the fleet-wide liveness proof (mesh_stop._death_proof) and makes a stop
timeout the after-death one that proof releases (mesh_teardown.timeout_cause);
the latch still lifts only when every host shows the old processes gone.

A stop that timed out with no death behind it (a Reset pressed while `dgxm
restart` still ran, or after one host's restart) is read again at each door
that asks the liveness proof (``retag``): once every loop serves a new id, the
actors that stop could not reach died with their loops, so the timeout becomes
the after-death one and the same fleet-wide proof may release it.
"""
from __future__ import annotations

import time
from contextlib import nullcontext
from typing import Any

from . import driver_exit
from .log import get_logger

log = get_logger("dgx_monarch.mesh")

REPORT_PREFIX = "worker restart: "


def read(handle: Any) -> Any:
    """Every loop's id against the id this fleet dialed, or None without hosts or at exit."""
    config = getattr(handle, "config", None)
    if not getattr(config, "hosts", None) or driver_exit.exiting():
        return None
    from . import restart_reattach

    moves = restart_reattach.read_moves(config, timeout=restart_reattach.PRECHECK_PROBE_S, handle=handle)
    log.info("restart evidence verdict=%s moved=%s kept=%s unknown=%d", moves.verdict,
             ",".join(moves.moved) or "none", ",".join(moves.kept) or "none", len(moves.unknown))
    return moves


def every_loop_moved(moves: Any) -> bool:
    from . import restart_reattach

    return moves is not None and moves.verdict == restart_reattach.ALL


def report(moves: Any) -> str:
    return (f"{REPORT_PREFIX}every Worker loop serves a new proc id ({','.join(moves.moved)}), "
            "so the actors this fleet dialed are gone")[:200]


def record_death(handle: Any, moves: Any) -> bool:
    """Write the death report when every loop moved; the caller holds the handle lock.

    Never over a report already written: supervision's own is the better account.
    """
    if not every_loop_moved(moves) or getattr(handle, "_supervision_death_report", None):
        return False
    handle._supervision_death_report = report(moves)
    log.warning("every Worker loop serves a new proc id (%s); the old fleet's stop ends once "
                "every host shows its processes gone", ",".join(moves.moved))
    return True


def retag(handle: Any) -> bool:
    """Make a stop timeout with no death reported the after-death one, once every loop moved.

    Called by mesh_liveness.try_release before any lock. It reads only where this
    driver dialed every loop, and at most once per ``PROBE_MIN_INTERVAL_S``. The
    reading alone releases nothing: the caller still asks the fleet-wide proof.
    """
    from . import mesh_attach, mesh_liveness, mesh_teardown

    deliberate = mesh_teardown.TAG_STOP_TIMEOUT_DELIBERATE
    if mesh_teardown.block_cause(handle) != deliberate:
        return False
    hosts = tuple(getattr(getattr(handle, "config", None), "hosts", None) or ())
    if not hosts or any(mesh_attach.dialed_by(handle, host.address) is None for host in hosts):
        return False
    moves: Any
    taken, moves = getattr(handle, "_loop_ids_read", None) or (float("-inf"), None)
    if time.monotonic() - taken > mesh_liveness.PROBE_MIN_INTERVAL_S:
        moves = read(handle)
        if moves is None or driver_exit.exiting():  # an exit during the reading: no change
            return False
        handle._loop_ids_read = (time.monotonic(), moves)
    if not every_loop_moved(moves):
        return False
    lock = getattr(handle, "lock", None)
    with lock if lock is not None else nullcontext():
        if (mesh_teardown.block_cause(handle) != deliberate
                or not getattr(handle, "replacement_blocked", None)
                or getattr(handle, "teardown_complete", False)):
            return False
        handle._supervision_death_report = report(moves)
        handle._block_cause = mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH
    log.warning("a stop that timed out with no worker death reported now has one: every "
                "Worker loop serves a new proc id (%s)", ",".join(moves.moved))
    return True
