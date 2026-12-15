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
driver dialed (restart_reattach.read_moves), read before any lock with
``PRECHECK_PROBE_S`` per host. Only "every loop serves a new id" counts. Some
loops moved, none moved, or an id that could not be read records nothing, so
an unknown is never read as a death. The death report it writes lets the stop
end on the fleet-wide liveness proof (mesh_stop._death_proof) and makes a stop
timeout the after-death one that proof releases (mesh_teardown.timeout_cause);
the latch still lifts only when every host shows the old processes gone.
"""
from __future__ import annotations

from typing import Any

from . import driver_exit
from .log import get_logger

log = get_logger("dgx_monarch.mesh")

REPORT_PREFIX = "worker restart: "


def read(handle: Any) -> Any:
    """Every loop's id against the id this driver dialed, or None without hosts or at exit."""
    config = getattr(handle, "config", None)
    if not getattr(config, "hosts", None) or driver_exit.exiting():
        return None
    from . import restart_reattach

    moves = restart_reattach.read_moves(config, timeout=restart_reattach.PRECHECK_PROBE_S)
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
