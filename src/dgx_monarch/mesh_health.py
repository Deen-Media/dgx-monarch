"""Read-only driver health for cached attached meshes.

Worker-service probes cannot see abandoned samples or unresolved teardown, so
only the driver can report those states. `_busy_phase` separates a lost outcome
from a healthy operation still in progress. This module never calls workers or
takes the handle lock; recycle holds that lock before the registry lock, and a
diagnostic reader must not reverse that order.
"""
from __future__ import annotations

import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from . import client_lease, failed_bring_up, mesh_liveness, mesh_safety, mesh_teardown, reconcile_running
from .log import get_logger
from .restart_words import RESTART

log = get_logger(__name__)

# These verdicts are unusable after `_busy_phase` excludes active work.
_UNUSABLE_VERDICTS = ("blocked", "unresolved")

# The busy phase while the supervision cleanup still stops a fleet it lost (a
# lost Worker, a stall eviction). That stop settles the render's abandoned
# samples as well, and the driver refuses a Reset as busy until it ends, so no
# row sends the operator to one meanwhile (mesh_evidence reads the same).
CLEANUP_STOP_PHASE = "the stop of the previous Worker fleet"


def _busy_phase(handle: Any) -> str:
    """The operation the driver is still waiting on, or empty.

    `unresolved` covers both active work and a lost outcome. Do not call
    `token_within_authority` here because it logs on every telemetry poll.
    Teardown publishes its outcome before it clears the token, so the outcome
    check keeps a decided stop from reading as busy while the token remains.
    """
    if getattr(handle, "defunct", False):
        # Supervision already failed this fleet: its cleanup's stop is the only
        # work left on it, and only while that cleanup runs.
        return CLEANUP_STOP_PHASE if mesh_teardown.cleanup_running(handle) else ""
    if client_lease.dispatch_in_flight(handle):
        state = getattr(handle, "setup_cleanup_state", None)
        return str(getattr(state, "phase", "") or "a worker RPC")
    if (mesh_safety.token_present(id(handle))
            and not mesh_safety.teardown_outcome_published(handle)):
        return "worker teardown"
    return ""


def _lease_total(handle: Any, attribute: str) -> int:
    """Sum a mutating lease map from a C-level private copy."""
    try:
        counts = list(dict(getattr(handle, attribute, None) or {}).values())
    except (AttributeError, TypeError, ValueError):
        return 0
    total = 0
    for count in counts:
        try:
            total += int(count)
        except (TypeError, ValueError):
            continue
    return total


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _lower_first(text: str) -> str:
    """A sentence read as a clause after a semicolon."""
    return text[:1].lower() + text[1:]


@dataclass(frozen=True)
class MeshHealth:
    """The driver's own view of its cached fleet, as facts plus one verdict."""

    cached: bool = False
    verdict: str = "none"
    active_leases: int = 0
    abandoned_samples: int = 0
    setup_generation: int = 0
    busy_phase: str = ""
    pending: bool = False
    # Which stop left the fleet blocked. Empty when nothing recorded one, which
    # is the only case whose remedy has to cover every cause at once.
    block_cause: str = ""
    # Why the driver's Monarch transport cannot be reused, or empty. This is
    # process state, not handle state: while it is set every get_mesh raises,
    # whatever the registries hold, so an empty registry must not read idle.
    poison: str = ""
    # What the last liveness check of a blocked fleet answered when not gone
    # (stop_causes.last_check_text): a host still held its processes, or could not be read.
    last_check: str = ""
    # How long ago that check ran, in seconds.
    last_check_age_s: float = 0.0
    # Why a KSampler Pipeline's cleanup that is not done holds this fleet, and the remedy: the
    # doors' and the Reset's own refusal (reconcile_running.unfinished_abort), read the same way.
    held: str = ""
    held_remedy: str = ""

    @property
    def poisoned(self) -> bool:
        return bool(self.poison)

    @property
    def cleanup_holds(self) -> bool:
        """Whether every door refuses this fleet for such a cleanup. The doors read a running stop
        first (mesh_teardown.blocked_refusal) and an unreadable verdict raises its own error, so
        both outrank the hold here too; a confirmed stop under it is not idle."""
        return bool(self.held) and self.verdict != "unknown" and self.busy_phase != CLEANUP_STOP_PHASE

    @property
    def last_check_current(self) -> bool:
        """Whether the next render acts on that check: it reuses an alive or unknown answer
        only within mesh_liveness.PROBE_MIN_INTERVAL_S and asks every host again after it."""
        return bool(self.last_check) and self.last_check_age_s <= mesh_liveness.PROBE_MIN_INTERVAL_S

    @property
    def heals_on_next_render(self) -> bool:
        """Whether the next render clears this by itself: a stop that timed out after a
        Worker's death, which that render's door releases on the liveness proof
        (mesh_liveness.try_release) and replaces; an abandoned sample does not hold it.
        A check that read alive or unknown blocks while the next render would reuse
        it, as the render was told; an older one is asked again."""
        return (not self.poison and not self.pending and self.verdict == "blocked"
                and self.block_cause == mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH
                and not self.last_check_current and not self.cleanup_holds)

    @property
    def attach_fails_until(self) -> str:
        """What ends a failing row's refusal of every attach. A stop that timed out with no
        death behind it ends once every Worker loop is new and a door then finds the old
        processes gone (restart_evidence); status reads no loop ids, so it cannot tell
        whether `dgxm restart` already ran. A cleanup that holds the fleet outlives a restart."""
        if (not self.poison and not self.cleanup_holds and self.verdict == "blocked"
                and self.block_cause == mesh_teardown.TAG_STOP_TIMEOUT_DELIBERATE):
            return ("every Worker loop has restarted and the next render or Reset finds "
                    "the old processes gone")
        return "this clears"

    @property
    def dirty(self) -> bool:
        if self.poison or self.cleanup_holds:
            return True
        if self.verdict in ("completed", "unknown", "none"):
            return False
        if self.busy_phase == CLEANUP_STOP_PHASE:
            return False
        if self.pending and not self.busy_phase:
            return True
        if self.abandoned_samples > 0:
            return True
        return self.verdict in _UNUSABLE_VERDICTS and not self.busy_phase

    @property
    def state(self) -> str:
        """`ok`, `busy`, `dirty`, `poisoned`, `idle` or `unknown`.

        Confirmed stop is idle because `get_mesh` replaces it, unless an
        unfinished pipeline cleanup still holds it (cleanup_holds): then every
        door refuses it, and it is dirty. Unreadable or actively mutating
        handles are not reported as dirty. A poisoned transport outranks every
        other reading, including an empty registry: there is nothing cached
        and no attach can make one either.
        """
        if self.poison:
            return "poisoned"
        if self.verdict == "unknown":
            return "unknown"
        if self.cleanup_holds:
            return "dirty"
        if not self.cached or self.verdict == "completed":
            return "idle"
        if self.dirty:
            return "dirty"
        return "busy" if self.busy_phase else "ok"

    @property
    def reason(self) -> str:
        """Explain an unusable fleet in operator terms, or return empty."""
        if not self.dirty:
            return ""
        parts = []
        holds = failed_bring_up.hold_parts() if self.poison and failed_bring_up.liftable(self.poison) else []
        if holds:
            parts.append(
                "a failed bring-up may still have a spawn queued in a Worker loop ("
                + "; ".join(what for what, _remedy in holds) + f") ({self.poison})")
        elif self.poison and failed_bring_up.liftable(self.poison):
            parts.append(
                "a failed bring-up left processes the driver cannot yet prove gone "
                f"({self.poison})")
        elif self.poison:
            parts.append(
                "the driver's Monarch transport cannot be reused "
                f"({self.poison})")
        if self.cleanup_holds:  # the doors' words alone, as they give them
            return "; ".join((*parts, self.held))
        if self.abandoned_samples:
            # A sample whose rank raised an error has stopped: a Monarch 0.7.0
            # collective call returns an actor error only after every rank has
            # replied. A rank that raised after packing its latent can still own
            # the backing, which is why the lease stays abandoned rather than
            # released. After a collection timeout, an interrupt or a worker
            # death the sample may still be running (docs/TROUBLESHOOTING.md #87).
            parts.append(
                f"{_plural(self.abandoned_samples, 'abandoned sample')} may still "
                "own worker-side latent backing")
        if self.pending:
            parts.append(
                "a worker fleet was created but was never published to the attached-mesh cache"
            )
        elif self.verdict == "blocked" and self.block_cause == mesh_teardown.TAG_NO_STOP_ISSUED:
            parts.append(
                "the driver's cleanup of a failed fleet could not send its stop, so "
                "replacement is blocked until one is sent (no stop was issued)")
        elif self.verdict == "blocked":
            label = mesh_teardown.label_for_cause(self.block_cause or None)
            parts.append(
                "an earlier attached-mesh process stop failed, so replacement "
                "is blocked" + (f" ({label})" if label else "")
                + (f"; {_lower_first(self.last_check.strip().rstrip('.'))}" if self.last_check else "")
                + ("" if not self.last_check or self.last_check_current
                   else f", {self.last_check_age_s:.0f} s ago")
            )
        elif self.verdict == "unresolved" and not self.busy_phase:
            parts.append("the previous teardown outcome is unresolved")
        return "; ".join(parts)

    @property
    def remedy(self) -> str:
        """Return the recovery action for a dirty fleet, or empty."""
        if not self.dirty:
            return ""
        holds = failed_bring_up.hold_parts() if self.poison and failed_bring_up.liftable(self.poison) else []
        if holds:
            return "; ".join(remedy for _what, remedy in holds) + (
                "; then start the next render or press Reset attached mesh")
        if self.poison and failed_bring_up.liftable(self.poison) and self.cached and self.verdict == "live":
            # A live attached fleet's own processes keep every host busy for the proof.
            return ("press Reset attached mesh: it resets the attached fleet first, whose processes "
                    "keep every host busy, then lifts the poison once every host shows the failed "
                    f"bring-up's processes gone; {failed_bring_up.keeps_them_remedy()}")
        if self.poison and failed_bring_up.liftable(self.poison):
            return ("start the next render or press Reset attached mesh: once every host shows "
                    "the failed bring-up's processes gone, a fresh fleet attaches; "
                    f"{failed_bring_up.keeps_them_remedy()}")
        if self.poison:
            # The poison lives in the driver process, so only a new one attaches.
            return "restart ComfyUI; no attached-mesh reset clears a poisoned transport"
        if self.cleanup_holds:  # the Reset refuses it too, so the remedy is the doors' own
            return self.held_remedy
        if self.pending and not self.abandoned_samples:
            # The reset route reads only the published cache, so it answers
            # "no attached mesh to reset" for a handle that never reached it.
            # The next render settles this row instead: through
            # mesh_creation.admission_occupant it creates over an interrupted
            # fleet whose stop is confirmed or proven gone, and refuses with a
            # typed error naming the restart while that fleet is live or its
            # stop is unconfirmed.
            return ("start the next render: if the interrupted fleet is gone, it drops "
                    "this creation and attaches a fresh fleet; if that fleet is still live, its stop "
                    "is unconfirmed or its state cannot be read, it refuses with a typed error that "
                    "says to restart ComfyUI. "
                    "The sidebar Reset attached mesh cannot reach a fleet the cache never held")
        if self.heals_on_next_render and self.last_check:
            # An older check that read alive or unknown: the next render asks again.
            return ("the next render checks every host again and replaces the fleet once "
                    "the old processes are gone; if a host still holds them, that render "
                    "names it")
        if self.heals_on_next_render:
            return (f"nothing to do. {mesh_teardown.sentence_for_cause(self.block_cause)} If a "
                    "host still holds them, that attach names it")
        if self.verdict in _UNUSABLE_VERDICTS and not self.busy_phase:
            base = ("reset the attached mesh; restart ComfyUI if that stop cannot "
                    "be confirmed")
            if not self.block_cause:
                return base
            return f"{base}. {mesh_teardown.sentence_for_cause(self.block_cause)}"
        # Reset accepts abandoned samples, so the panel can clear this state.
        return (
            "reset the attached mesh (sidebar Reset attached mesh); if setup still "
            f"fails, {RESTART}"
        )

    def as_dict(self) -> dict:
        """Return the canonical `/dgxm/telemetry` mesh block."""
        return {
            "state": self.state,
            "cached": self.cached,
            "verdict": self.verdict,
            "active_leases": self.active_leases,
            "abandoned_samples": self.abandoned_samples,
            "setup_generation": self.setup_generation,
            "busy_phase": self.busy_phase,
            "pending": self.pending,
            "poisoned": self.poisoned,
            "reason": self.reason,
            "remedy": self.remedy,
            # dgxm status and doctor read this: the next render clears the state itself.
            "heals_on_next_render": self.dirty and self.heals_on_next_render,
            "attach_fails_until": self.attach_fails_until,
            # The doors' whole refusal while such a cleanup holds the fleet, for readers that show one line.
            "cleanup_hold": f"{self.held}; {self.held_remedy}" if self.cleanup_holds else "",
        }


def _handle_health(handle: Any) -> MeshHealth:
    try:
        verdict = mesh_safety.coherent_lifecycle_verdict(handle, RuntimeError)
    except (AttributeError, RuntimeError):
        # Bounded coherent-read failure stays unknown.
        verdict = "unknown"
    try:
        generation = int(getattr(handle, "setup_generation", 0) or 0)
    except (TypeError, ValueError):
        generation = 0
    last_check = mesh_teardown.last_check_text(handle) if verdict == "blocked" else ""
    try:
        age = float(handle._liveness_evidence.age_s) if last_check else 0.0
    except (AttributeError, TypeError, ValueError):
        age = 0.0
    if not math.isfinite(age):
        age = 0.0  # an age that cannot be read keeps the check current, so it still blocks
    held = reconcile_running.unfinished_abort_reason(handle)  # what the doors refuse it for
    return MeshHealth(
        cached=True,
        verdict=verdict,
        active_leases=_lease_total(handle, "sample_leases"),
        abandoned_samples=_lease_total(handle, "abandoned_sample_leases"),
        setup_generation=generation,
        # Only `unresolved` can still represent active work.
        busy_phase=_busy_phase(handle) if verdict == "unresolved" else "",
        block_cause=str(mesh_teardown.block_cause(handle) or ""),
        last_check=last_check,
        last_check_age_s=age,
        held=held,
        held_remedy=reconcile_running.UNFINISHED_ABORT_REMEDY if held else "",
    )


def _severity(health: MeshHealth) -> tuple:
    """What orders two fleets of one session, the worst highest.

    Dirty outranks all other states because it blocks the next render. Unknown
    outranks busy and quiet states because another handle cannot establish its
    health. Busy outranks quiet states so diagnostics name the active operation.
    A stopped fleet is last: beside a live one it is not what the driver holds.
    """
    return (health.dirty, health.state == "unknown", bool(health.busy_phase), health.state != "idle",
            health.abandoned_samples, health.active_leases)


def reported_handle(handles: Iterable[Any]) -> Any:
    """The attached fleet the status describes, or None with none attached.

    The panel's Reset and its Worker rows act on this one, so a press of Reset
    reaches the fleet whose state the operator just read. ``handles`` come in
    the order they were attached; of two that read alike the newest is meant.
    """
    newest_first = list(handles)[::-1]
    if len(newest_first) < 2:
        return newest_first[0] if newest_first else None
    return max(newest_first, key=lambda handle: _severity(_handle_health(handle)))


def health_of(handles: Iterable[Any | MeshHealth], *, poison: str = "") -> MeshHealth:
    """The worst health across the driver's cached handles (``_severity``), the first of two alike.

    ``poison`` is the driver's process-wide transport state, which belongs to no handle
    and is carried onto whichever one is reported, or onto an empty report.
    """
    ranked = [
        handle if isinstance(handle, MeshHealth) else _handle_health(handle)
        for handle in handles
    ]
    if not ranked:
        return MeshHealth(poison=poison)
    worst = max(ranked, key=_severity)
    return replace(worst, poison=poison) if poison else worst


def _attempt_is_live(attempt: Any) -> bool:
    """Whether the get_mesh frame that owns this creation attempt is running.

    An attempt whose owner exited is abandoned, not busy: the next get_mesh
    reaps it before it attaches, so there is nothing for the operator to wait
    on. An attempt without the owner fields, or one whose owner cannot be read,
    reads as live, so the block reports it busy instead of turning unknown.
    """
    if (getattr(attempt, "owner_thread_id", None) is None
            or getattr(attempt, "owner_frame", None) is None):
        return True
    try:
        from . import mesh_creation

        return bool(mesh_creation.attempt_is_active(attempt))
    except Exception as exc:
        log.debug("mesh creation attempt liveness unreadable: %r", exc)
        return True


def _pending_health(handle: Any, creating: bool) -> MeshHealth:
    """Project a private creation handle without reading its lock-protected state."""
    if creating:
        return MeshHealth(
            cached=True, verdict="unresolved", busy_phase="mesh creation", pending=True)
    return MeshHealth(cached=True, verdict="unresolved", pending=True)


def mesh_health_snapshot() -> dict:
    """Return telemetry health without raising or importing Monarch eagerly."""
    try:
        mesh_module: Any = sys.modules.get(f"{__package__}.mesh")
        if mesh_module is None:
            from . import mesh as mesh_module
        _MESH_LOCK = mesh_module._MESH_LOCK
        _MESHES = mesh_module._MESHES

        with _MESH_LOCK:  # snapshot only; verdicts are computed unlocked
            # Process-wide transport state; see MeshHealth.poison.
            poison = str(getattr(mesh_module, "_TRANSPORT_POISON", None) or "")
            public = list(_MESHES.values())
            public_ids = {id(handle) for handle in public}
            pending = [
                handle for handle in getattr(mesh_module, "_MESH_PENDING", {}).values()
                if id(handle) not in public_ids
            ]
            # Only an attempt whose owner is still running is work in flight.
            # An abandoned one reported as busy prints "wait for it, nothing to
            # fix" about a creation nobody is driving, and it hides a stranded
            # pending handle behind that row instead of reporting it dirty.
            # The liveness read happens here, under the same lock reap uses.
            attempts = [
                attempt
                for attempt in getattr(mesh_module, "_MESH_CREATING", {}).values()
                if _attempt_is_live(attempt)
            ]
            pending_ids = {id(handle) for handle in pending}
            creating_pending_ids = {
                id(getattr(attempt, "handle", None)) for attempt in attempts
                if getattr(attempt, "handle", None) is not None
            }
            creation_without_handle = any(
                getattr(attempt, "handle", None) is None
                or id(getattr(attempt, "handle", None)) not in public_ids | pending_ids
                for attempt in attempts
            )
        # Never take a handle lock here; the module docstring gives the lock order.
        healths = [_handle_health(handle) for handle in reversed(public)]  # as reported_handle orders them
        healths.extend(
            _pending_health(handle, id(handle) in creating_pending_ids)
            for handle in pending
        )
        if creation_without_handle:
            healths.append(MeshHealth(
                cached=True, verdict="unresolved", busy_phase="mesh creation", pending=True))
        return health_of(healths, poison=poison).as_dict()
    except Exception as exc:
        # Polling failures stay at DEBUG to avoid log floods.
        log.debug("mesh health unreadable: %r", exc)
        return MeshHealth(verdict="unknown").as_dict()
