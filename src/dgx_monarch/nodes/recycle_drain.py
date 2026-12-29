"""Drain the driver-side state a recycle invalidates: residency estimates,
the grant-audit set, and the telemetry caches; the one operator reset; and
what each announced door, through which every rank's models go, makes untrue
(``residency_doors``)."""
from __future__ import annotations

from typing import Any

from .. import residency_doors
from ..log import get_logger
from ..mesh_runtime import fleet_key

log = get_logger(__name__)


def _ranks_unloaded(fleet: Any = None) -> None:
    from . import pending_load_relief

    pending_load_relief.note_unloaded(fleet)


def _fleet_gone(fleet: Any = None) -> None:
    """Name the fleet whose processes went, then forget what they held."""
    _ranks_unloaded(fleet)
    drop_residency_memos(fleet)


residency_doors.register(residency_doors.UNLOADED, _ranks_unloaded)
residency_doors.register(residency_doors.REPLACED, _fleet_gone)


def drop_residency_memos(fleet: Any = None) -> None:
    """Forget every checkpoint the driver still credits to the fleet that stopped.

    Every door that stops the procs runs this, so it also answers every open
    Old model in the way card: the model it names went with the procs. The
    caller names that fleet, since a render on another thread may have named
    another one meanwhile, and another attached fleet keeps its credits.
    Without a name it is the one named last.
    """
    from . import loader_preflight, old_model_clear, pending_load_relief, routes

    old_model_clear.drop_cards()
    # What the record names went with the procs: the next render's load is
    # still to come, under any preset (nodes/residency_record), and so is the
    # loader's, whose memo empties for the same fleet.
    loader_preflight.reset_memos(pending_load_relief.note_unloaded(fleet))
    routes.invalidate_telemetry_caches()


def recycle_and_drain(handle: Any) -> Any:
    """Reset one attached mesh and drain what its exit invalidates.

    The one teardown every operator-chosen clear runs: the panel's Reset
    attached mesh, the "Old model in the way" card's accept and its Always
    flow (nodes/old_model_clear.py). It issues no clear_vram RPC first:
    ``recycle_detailed`` takes the lifecycle lock and refuses active render or
    result leases before any destructive step, and actor exit returns both
    loaded models and the retained allocator pool to the OS. Proc exit
    invalidates the residency credits, so they drain before a new fleet can
    inherit them. Returns the ``mesh_recycle.RecycleOutcome``.
    """
    outcome = handle.recycle_detailed()
    if outcome.ok:
        drop_residency_memos(handle)
    return outcome


def _retired(handle: Any) -> bool:
    return bool(getattr(handle, "defunct", False) or getattr(handle, "teardown_complete", False))


def attached_fleet(handle: Any) -> Any:
    """The live mesh attached now for this handle's config, or None; spawns nothing.

    A MeshSpec the Init node cached keeps the handle it was built with, so
    after a reset its handle is retired while a fresh fleet on the same config
    serves the loads. The old-model card must ask, and bind to, that fleet.
    """
    if handle is None or not _retired(handle):
        return handle
    from ..mesh import _MESH_LOCK, _MESHES

    config = getattr(handle, "config", None)
    with _MESH_LOCK:
        attached = list(_MESHES.values())
    for each in attached:
        other = getattr(each, "config", None)
        if (not _retired(each) and getattr(other, "source", None) == getattr(config, "source", None)
                and bool(getattr(other, "hosts", ())) == bool(getattr(config, "hosts", ()))):
            return each
    return None


def nothing_to_stop(handle: Any) -> bool:
    """Whether this fleet has a confirmed stop and none on its configuration came after it,
    so a recycle has none to retire.

    ``attached_fleet`` does not answer that: it skips a fleet whose stop timed
    out. This reads the key's own entries, as the attach does
    (``mesh_creation.admission_occupant``): a fleet there that is live, blocked
    or being created, or that a cleanup may still hold, is False, and the
    caller resolves the fleet, which refuses where it must. A fleet of another
    configuration is not this caller's to stop, whatever its state. A failed
    bring-up is always False, since the poison it leaves names no fleet.
    """
    from .. import mesh as mesh_mod
    from .. import reconcile_running

    key = fleet_key(handle)
    if key is None or not getattr(handle, "teardown_complete", False):
        return False
    with mesh_mod._MESH_LOCK:
        if mesh_mod._TRANSPORT_POISON is not None or key in mesh_mod._MESH_CREATING:
            return False
        fleets = [held[key] for held in (mesh_mod._MESHES, mesh_mod._MESH_PENDING) if key in held]
    return all(getattr(fleet, "teardown_complete", False) and not reconcile_running.unfinished_abort(fleet)
               for fleet in fleets)


def _refused(status: str, detail: str, code: int = 200) -> tuple[dict[str, Any], int]:
    """A Reset this module refuses, logged in the words its reply carries (as mesh_recycle's own are)."""
    log.error("%s", detail)
    return {"ok": False, "status": status, "retryable": False, "detail": detail}, code


def _out_of_time() -> tuple[dict[str, Any], int]:
    return _refused("timed_out", "clear request ran out of time before teardown started; nothing was stopped", 503)


def _poisoned_reset(mesh_mod: Any) -> tuple[dict[str, Any], int]:
    """A Reset with no attached mesh while a failed bring-up poisoned the session.

    The Reset runs the check the next render runs (failed_bring_up.release):
    when every host shows the bring-up's processes gone it lifts the poison,
    and otherwise it says what still refuses and the restart that clears it.
    """
    from .. import failed_bring_up

    if failed_bring_up.release(mesh_mod.__dict__):
        return ({
            "ok": True,
            "status": "poison_released",
            "retryable": False,
            "detail": "the processes the failed bring-up spawned are gone on every host; "
                      "the next render attaches a fresh fleet",
        }, 200)
    poison = mesh_mod._TRANSPORT_POISON
    return _refused("poisoned", failed_bring_up.refusal(poison) if poison is not None else
                    "no attached mesh to reset; worker services are unchanged")


def recycle_attached_mesh(only: Any = None) -> tuple[dict[str, Any], int]:
    """Reset the attached mesh, as POST /dgxm/recycle does; (payload, HTTP status).

    With two fleets attached that is the one the status describes
    (``mesh_health.reported_handle``), and the answer names what stays attached.
    ``only`` is the fleet a card was raised against, found among every attached
    mesh: when it is not attached any more, nothing is reset and the status
    says the fleet changed.
    """
    import time

    from .. import mesh as mesh_mod
    from .. import mesh_health, mesh_recycle
    from ..mesh import _MESH_LOCK, _MESHES

    deadline = mesh_recycle.current_recycle_deadline()
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0 or not _MESH_LOCK.acquire(timeout=remaining):
            return _out_of_time()
    else:
        _MESH_LOCK.acquire()
    try:
        attached = list(_MESHES.values())
    finally:
        _MESH_LOCK.release()
    if deadline is not None and time.monotonic() >= deadline:
        return _out_of_time()
    if not attached and only is None and mesh_mod._TRANSPORT_POISON is not None:
        return _poisoned_reset(mesh_mod)  # the panel's Reset; a card's clear names its own fleet
    if not attached:
        return ({
            "ok": False,
            "status": "no_live_mesh",
            "retryable": False,
            "detail": "no attached mesh to reset; worker services are unchanged",
        }, 200)
    handle = mesh_health.reported_handle(attached)
    if only is not None:
        if not any(each is only for each in attached) or _retired(only):
            return ({
                "ok": False,
                "status": "fleet_changed",
                "retryable": False,
                "detail": "the mesh the card was raised against is no longer attached; "
                          "nothing was reset",
            }, 200)
        handle = only
    outcome = recycle_and_drain(handle)
    status = 200 if outcome.ok else (409 if outcome.retryable else 503)
    answer = outcome.as_dict()
    if only is None and mesh_mod._TRANSPORT_POISON is not None:
        answer, status = _reset_beside_poison(mesh_mod, outcome, status)
    staying = [each for each in attached
               if each is not handle and not getattr(each, "teardown_complete", False)]
    if only is None and outcome.ok and staying:
        answer.update(detail=f"{answer['detail']}. {_staying_text(staying)}", others_attached=len(staying))
    return answer, status


def _staying_text(staying: list[Any]) -> str:
    """What one Reset left attached, by the file each fleet was built from, and how to reset it too."""
    files = " and ".join(str(getattr(getattr(each, "config", None), "source", "") or "the local settings")
                         for each in staying)
    fleets, keep, them = (("Another Worker fleet is", "keeps", "it") if len(staying) == 1 else
                          (f"{len(staying)} other Worker fleets are", "keep", "the next one"))
    return (f"{fleets} still attached (from {files}) and {keep} the models loaded there: "
            f"press Reset attached mesh again to reset {them} too")


def _reset_beside_poison(mesh_mod: Any, outcome: Any, status: int) -> tuple[dict[str, Any], int]:
    """The panel's Reset of an attached fleet while a failed bring-up poisoned the session.

    One Reset does both, in the safe order. The poison's proof counts every
    actor process on a host, so the attached fleet's own ranks read as alive
    until that fleet stops: it is reset first, then every host is asked afresh
    (failed_bring_up.release), and the answer says what each step did.
    """
    from .. import failed_bring_up

    if not outcome.ok:
        answer = outcome.as_dict()
        answer["detail"] = (f"{outcome.detail}. The failed bring-up's poison was not checked: the "
                            "attached fleet is not stopped, and its processes keep every host busy")
        log.error("%s", answer["detail"])  # longer than the line the Reset itself logged
        return answer, status
    reset = "the attached mesh was reset"
    if failed_bring_up.release(mesh_mod.__dict__, fresh=True) or mesh_mod._TRANSPORT_POISON is None:
        return ({
            "ok": True,
            "status": "poison_released",
            "retryable": False,
            "detail": f"{reset}, and then the processes the failed bring-up spawned were gone on "
                      "every host; the next render attaches a fresh fleet",
        }, 200)
    return _refused(
        "poisoned", f"{reset}, but {failed_bring_up.refusal(mesh_mod._TRANSPORT_POISON, mesh_mod.__dict__)}")


def evict_render_fleet(handle: Any, exc: Exception, *,
                       holding_lock: bool = False) -> None:
    """Evict a failed fleet and clear memory credits only if it was retired.

    A replacement fleet holds no previous weights, so loader and render residency
    memos must be cleared after proc retirement. A typed worker refusal leaves the
    fleet live; clearing credits then could double-charge resident weights and
    cause a false capacity refusal.

    Inspect the handle used for dispatch, not the graph's cached MeshSpec, which
    may still point to an older retired fleet.
    """
    from ..mesh_helpers import mark_defunct_preserving_primary

    mark_defunct_preserving_primary(handle, exc, holding_lock=holding_lock)
    if getattr(handle, "defunct", False) is not True:
        return
    # The mark compensates its own failures; a broken drain must not reshape
    # the render failure this runs inside. A second drain is harmless.
    # Named again: a fleet another node named since may be the last one.
    try:
        _fleet_gone(handle)
    except Exception as drain_exc:
        log.warning("residency memo drain after a fleet eviction failed: %r",
                    drain_exc)
