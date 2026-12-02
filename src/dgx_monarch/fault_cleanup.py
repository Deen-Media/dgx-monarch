"""Start the cleanup of a lost fleet when the fault hook sees the loss, not when something asks.

A Worker lost while nothing ran was cleaned up only when something asked: a
status call or the next render. On the pair the fault event came 13 to 31 s
after the loss and the stop began only at the outside status call 76 s in, so
every render queued meanwhile was refused. Now the fault hook
(mesh_helpers.install_unhandled_fault_hook) hands this module every fault it
reports, after the ERROR line, and the cleanup starts when the fault is:

- a supervision event whose crashed ranks are not empty (the MeshFailure's
  own field, else its text's ``crashed_ranks=[...]``),
- naming a Worker mesh (``dgxm_worker-<uid>``) whose name is recorded and not
  retired (retired_meshes: a mesh the pack began to stop is retired, and its
  faults never reach here),
- of a fleet the driver has published and still holds, not already defunct.

The cleanup is the one a render's own supervision failure starts
(mesh_helpers._publish_defunct with ``holding_lock=True``): the fleet is marked
defunct and the reconcile stops it on a thread of its own, which nobody joins
here. It runs on a daemon thread, so the hook thread never takes the handle's
lock and never waits. A render that holds a lease on the fleet defers it to
that render's lease retirement, as always. Nothing starts once the driver is
exiting. A render that meets the stop waits for it (cleanup_wait). What a stop
after a death may end on is unchanged: the liveness proof of PR 208's rules.
"""
from __future__ import annotations

import re
import sys
import threading
from typing import Any

from . import driver_exit, retired_meshes
from .delivery_faults import WORKER_MESH
from .log import get_logger

log = get_logger("dgx_monarch.mesh")

THREAD = "dgxm-fault-cleanup"
_CRASHED = re.compile(r"crashed_ranks=\[([^\]]*)\]")


class FleetLostError(RuntimeError):
    """The supervision event that started a lost fleet's cleanup, as the error it records."""


def crashed_ranks(failure: Any, text: str) -> tuple[int, ...]:
    """The fault's crashed ranks: the MeshFailure's own field, else read from its text."""
    try:
        ranks = getattr(failure, "crashed_ranks", None)
    except Exception:
        ranks = None
    if ranks is None:
        match = _CRASHED.search(text)
        ranks = [part for part in match.group(1).split(",") if part.strip()] if match else []
    try:
        return tuple(int(rank) for rank in ranks)
    except (TypeError, ValueError):
        return ()


def held_fleet(name: str) -> Any:
    """The published, undefunct handle whose live Worker mesh carries ``name``, or None."""
    mesh = sys.modules.get(f"{__package__}.mesh")
    if mesh is None:
        return None
    with mesh._MESH_LOCK:
        handles = list(mesh._MESHES.values())
    for handle in handles:
        if (retired_meshes.live_name(getattr(handle, "workers", None)) == name
                and not getattr(handle, "defunct", False)
                and callable(getattr(handle, "shutdown", None))):
            return handle
    return None


def on_fault(failure: Any, text: str) -> bool:
    """Start the cleanup when ``failure`` reports a held fleet lost; whether it started one."""
    if driver_exit.exiting():
        return False
    try:  # the hook's thread is Monarch's: nothing here may raise into it
        name = retired_meshes.mesh_name(text, failure)
        if not name or not name.startswith(f"{WORKER_MESH}-") or not crashed_ranks(failure, text):
            return False
        handle = held_fleet(name)
        if handle is None:
            return False
        threading.Thread(target=_clean, args=(handle, text), name=THREAD, daemon=True).start()
    except Exception as exc:
        log.warning("the cleanup of a fleet the fault hook reported lost did not start: %r", exc)
        return False
    return True


@driver_exit.skipped_at_exit
def _clean(handle: Any, text: str) -> None:
    """The cleanup a render's supervision failure starts, started here; never raises."""
    from . import mesh_helpers

    first = text.split("\n", 1)[0][:300]
    try:
        if not getattr(handle, "defunct", False):
            log.info("the fault hook starts the stop of the fleet it reported lost")
            mesh_helpers._publish_defunct(
                handle, FleetLostError(first), f"{{'MeshFailure'}} {first}", holding_lock=True)
    except Exception as exc:
        log.warning("the cleanup of a fleet the fault hook reported lost did not start: %r", exc)
