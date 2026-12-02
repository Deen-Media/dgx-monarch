"""In-process reaper for each worker actor.

A daemon thread ends the process on an expired client lease or sustained
parent loss. Lease expiry is armed only by a positive client renewal. Parent
loss is armed when the watcher binds, including before the first lease, but a
held lease outranks it. A non-positive renewal disables every trigger.

A third trigger covers a process no client ever spoke to: a bring-up that
failed while its spawn was still queued in a frozen Worker loop, whose spawn
then landed when the loop resumed (measured on the pair). Nothing holds such a
process, its parent loop lives on, and it never gets a lease, so neither
trigger above fires. The driver passes ``FIRST_LEASE_ENV`` in each actor's
start environment: the longest a healthy bring-up can take from the process's
start to its first renewal (client_lease.first_lease_s). A process that has
heard nothing from its client by then, not even a renewal that disables
reaping, exits itself. Without the variable (a driver that predates it) there
is no such deadline.

The tick that returns a verdict is the terminal point. A renewal or a cancel
that arrives after it, before the exit, changes nothing: by then the client
has been silent past the grace that token authority and peer cleanup count on,
so they may already treat this actor as gone.

Grace values keep self-exit after teardown token authority and Monarch's own
reapers. A wedged dispatch loop stops answering the plain renewal endpoint and
therefore exits even while the client remains live. This stdlib-only leaf loads
before actor, ComfyUI, or CUDA imports. `os._exit` does not reap an actor-created
forkserver subtree; those children remain outside this mechanism.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Shared with `client_lease` so the grace arithmetic cannot drift.
RENEW_INTERVAL_S = 30.0
# Ten missed renewals; 300 - 30 exceeds 240 s token authority and peer cleanup.
REAP_GRACE_S = 300.0
# Parent loss is conclusive, but this delay keeps Monarch's reapers first.
PARENT_LOSS_GRACE_S = 150.0
TICK_S = 5.0
# The last renewal may precede a teardown token by one interval. Preserve
# `lease - RENEW_INTERVAL_S > TOKEN_AUTHORITY_S` (240 s); configuration may
# lengthen this grace but must not shorten it below the proved ladder.
MIN_LEASE_S = REAP_GRACE_S
MAX_LEASE_S = 3600.0
REAP_EXIT_CODE = 66
REAP_MARKER = "dgxm-reap:"
# How long the exit waits for its marker line to be written before it leaves anyway.
MARKER_WAIT_S = 1.0
LEASE_EXPIRY = "lease-expiry"
PARENT_LOSS = "parent-loss"
NO_FIRST_LEASE = "no-first-lease"
FIRST_LEASE_ENV = "DGXM_FIRST_LEASE_S"
# Where the early watcher (EARLY_ENTRY) publishes its state, for install() to adopt.
EARLY_MODULE = "dgxm_first_lease"
ACTOR_MODULE = "monarch._src.actor.bootstrap_main"

# The program every actor's start command runs before Monarch's bootstrap_main,
# as ``python -P -s -B -c EARLY_ENTRY -m monarch._src.actor.bootstrap_main``, so
# the process's command line still names that module (the scans match "-m" and
# the module as two adjacent tokens). Monarch runs our bootstrap callable only
# through its SetupActor, once the whole proc mesh resolves, so a process whose
# mesh never resolved (a failed bring-up's spawn that a frozen loop ran on
# resuming) never reaches install(). This program arms the first-lease deadline
# at the process's start, from FIRST_LEASE_ENV in the start environment the
# driver gave the spawn (a spawn that lands late carries it too), imports
# nothing of the pack, and then runs the module named after "-m" as ``python
# -m`` would. install() adopts it: the deadline still counts from the
# process's start. The start command comes from the driver but install() from
# the host's package, and a Worker on an older package never adopts; so at its
# deadline the watcher stands down in any process that imported the pack: its
# bootstrap ran, in whatever version, and that version's own lease governs it.
# Only a process the pack never reached exits. Standard library only.
EARLY_ENTRY = f'''
import os, runpy, sys, threading, time, types
def _dgxm_arm():
    try:
        within = float(os.environ.get("{FIRST_LEASE_ENV}", ""))
    except ValueError:
        return
    if not 0.0 < within < float("inf"):
        return
    state = types.ModuleType("{EARLY_MODULE}")
    state.started, state.within, state.adopted = time.monotonic(), within, threading.Event()
    sys.modules["{EARLY_MODULE}"] = state
    def watch():
        if state.adopted.wait(within) or "dgx_monarch" in sys.modules:
            return
        line = ("{REAP_MARKER} actor pid=%d exiting, {NO_FIRST_LEASE}, no client spoke to "
                "this process within %.0fs of its start\\n" % (os.getpid(), within))
        writer = threading.Thread(target=lambda: (sys.stderr.write(line), sys.stderr.flush()), daemon=True)
        try:
            writer.start()
            writer.join({MARKER_WAIT_S})
        finally:
            os._exit({REAP_EXIT_CODE})
    threading.Thread(target=watch, name="dgxm-first-lease", daemon=True).start()
_dgxm_arm()
del _dgxm_arm
_dgxm_module = sys.argv[sys.argv.index("-m") + 1]
sys.argv = [sys.argv[0]]
runpy.run_module(_dgxm_module, run_name="__main__", alter_sys=True)
'''


def start_args() -> list[str]:
    """The interpreter arguments of every actor's start command (monarch_launch).

    The program after "-c" spans lines, so a report line shows it as
    ``<program>`` (proc_identity.ProcInfo.argv_tail).
    """
    return ["-P", "-s", "-B", "-c", EARLY_ENTRY, "-m", ACTOR_MODULE]


@dataclass(frozen=True)
class Verdict:
    """Why this process must exit now."""

    trigger: str
    detail: str


class ActorLifetime:
    """One process's reap state. Pure and injectable so tests never fork."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        getppid: Callable[[], int] = os.getppid,
        getpid: Callable[[], int] = os.getpid,
    ) -> None:
        self._clock = clock
        self._getppid = getppid
        self._getpid = getpid
        self._lock = threading.Lock()
        self._parent_pid: int | None = None
        self._parent_lost_at: float | None = None
        self._deadline: float | None = None
        self._last_renew: float | None = None
        self._armed = False
        self._disabled = False
        self._fired = False
        # When a process no client has spoken to exits itself (FIRST_LEASE_ENV), or None.
        self._first_lease_by: float | None = None
        self._first_lease_s = 0.0
        # The verdict a tick returned; set once, under the lock, never cleared.
        self._claimed: Verdict | None = None

    @property
    def armed(self) -> bool:
        return self._armed

    @property
    def disabled(self) -> bool:
        return self._disabled

    @property
    def deadline(self) -> float | None:
        return self._deadline

    @property
    def fired(self) -> bool:
        return self._fired

    def bind(self, ppid: int | None = None) -> int:
        """Record the spawning process now, not at the first tick.

        Delaying the baseline could mistake an early reparent for the parent.
        """
        with self._lock:
            if self._parent_pid is None:
                self._parent_pid = self._getppid() if ppid is None else int(ppid)
            return self._parent_pid

    def renew(self, lease_s: float, *, now: float | None = None) -> None:
        """Extend (or, at ``lease_s <= 0``, cancel) this process's lease.

        Invalid or non-positive values disable both triggers until a positive
        lease arrives. Positive values are clamped to the safe range. After a
        tick has returned a verdict, a renewal is ignored (module docstring).
        """
        moment = self._clock() if now is None else float(now)
        try:
            lease = float(lease_s)
        except (TypeError, ValueError):
            lease = 0.0
        with self._lock:
            if self._fired or self._claimed is not None:
                return
            self._first_lease_by = None  # the client has spoken, whatever it said
            if not math.isfinite(lease) or lease <= 0.0:
                self._disabled = True
                self._armed = False
                self._deadline = None
                return
            lease = min(max(lease, MIN_LEASE_S), MAX_LEASE_S)
            self._disabled = False
            self._armed = True
            self._last_renew = moment
            self._deadline = moment + lease

    def expect_first_lease(self, within_s: Any, *, now: float | None = None) -> None:
        """Exit unless a first renewal arrives within ``within_s`` seconds (module docstring).

        Anything but a finite positive number sets no deadline. Ignored once a
        renewal has arrived or a verdict was claimed.
        """
        moment = self._clock() if now is None else float(now)
        try:
            within = float(within_s)
        except (TypeError, ValueError):
            return
        with self._lock:
            if (self._fired or self._claimed is not None or self._last_renew is not None
                    or self._disabled or not math.isfinite(within) or within <= 0.0):
                return
            self._first_lease_s = within
            self._first_lease_by = moment + within

    def observe(
        self, *, now: float | None = None, ppid: int | None = None
    ) -> Verdict | None:
        """One tick. Returns the verdict to act on, or None to keep living.

        A verdict is claimed under the same lock that renewals take, so the
        claim is the terminal point, and later ticks repeat it until the exit.
        """
        moment = self._clock() if now is None else float(now)
        parent = self._getppid() if ppid is None else int(ppid)
        with self._lock:
            if self._fired:
                return None
            if self._claimed is None:
                self._claimed = self._verdict(moment, parent)
            return self._claimed

    def _verdict(self, moment: float, parent: int) -> Verdict | None:
        """The tick's decision; the caller holds the lock."""
        if self._parent_pid is None:
            self._parent_pid = parent
        if self._disabled:
            return None
        # Reparenting is monotonic, so latch its first observation.
        if parent != self._parent_pid and self._parent_lost_at is None:
            self._parent_lost_at = moment
        lease_held = (
            self._armed
            and self._deadline is not None
            and moment < self._deadline
        )
        lost_at = self._parent_lost_at
        if (lost_at is not None
                and moment - lost_at >= PARENT_LOSS_GRACE_S
                and not lease_held):
            return Verdict(
                PARENT_LOSS,
                f"spawning process {self._parent_pid} gone for "
                f"{moment - lost_at:.0f}s",
            )
        if self._armed and self._deadline is not None and moment >= self._deadline:
            silence = moment - (self._last_renew if self._last_renew is not None else moment)
            return Verdict(LEASE_EXPIRY, f"no client lease for {silence:.0f}s")
        if self._first_lease_by is not None and moment >= self._first_lease_by:
            return Verdict(NO_FIRST_LEASE,
                           f"no client spoke to this process within {self._first_lease_s:.0f}s of its start")
        return None

    def fire(
        self,
        verdict: Verdict,
        *,
        sink: Any | None = None,
        exit_hook: Callable[[int], None] | None = None,
    ) -> bool:
        """Announce and exit once without raising.

        The marker is written from a throwaway thread that the exit waits for at
        most ``MARKER_WAIT_S``: a stream nobody drains (a full pipe or a socket
        whose reader stopped) blocks the write, and the exit must still come,
        since it is what frees the process's GPU memory.
        """
        with self._lock:
            if self._fired:
                return False
            self._fired = True
        stream = sys.stderr if sink is None else sink
        leave = os._exit if exit_hook is None else exit_hook
        line = (f"{REAP_MARKER} actor pid={self._getpid()} exiting, "
                f"{verdict.trigger}, {verdict.detail}\n")

        def write() -> None:
            try:
                stream.write(line)
                stream.flush()
            except BaseException:
                # The inherited stream may belong to the dead parent.
                pass

        try:
            writer = threading.Thread(target=write, name="dgxm-reap-marker", daemon=True)
            writer.start()
            writer.join(MARKER_WAIT_S)
        except BaseException:
            pass
        finally:
            # Bypass a possibly wedged runtime and CUDA/atexit teardown.
            leave(REAP_EXIT_CODE)
        return True


_LIFETIME = ActorLifetime()
_WATCHER: Any | None = None
_WATCHER_STARTING = False
_WATCH_LOCK = threading.Lock()


def lifetime() -> ActorLifetime:
    """The per-process reap state."""
    return _LIFETIME


def renew(lease_s: float) -> None:
    """Endpoint entry point: hold this process off for ``lease_s`` seconds."""
    _LIFETIME.renew(lease_s)


def _watch(
    state: ActorLifetime, tick_s: float, sleeper: Callable[[float], None]
) -> None:
    while True:
        sleeper(tick_s)
        try:
            verdict = state.observe()
        except BaseException:
            continue  # a procfs or clock error must never end the watch
        if verdict is not None:
            state.fire(verdict)
            return


def adopt_first_lease(state: ActorLifetime, early: Any) -> None:
    """Take over the deadline the start command armed (EARLY_ENTRY), counted from the process's start.

    A deadline that passed while the bootstrap was held up (a starved box, a
    stopped process) fires at the next tick by the first-lease rule, in its
    words: dropping it would leave a process no client leases with no exit at
    all once the early watcher stands down. One with time left keeps that time.
    """
    within, started = float(getattr(early, "within", 0.0)), getattr(early, "started", None)
    state.expect_first_lease(within, now=started if isinstance(started, float) else None)
    early.adopted.set()


def install(
    *,
    tick_s: float = TICK_S,
    sleeper: Callable[[float], None] = time.sleep,
    thread_factory: Any = threading.Thread,
    state: ActorLifetime | None = None,
) -> bool:
    """Start the watcher thread once per process. Returns True when it started.

    It must be a daemon outside the actor dispatch loop so the monitored wedge
    cannot block the watcher or keep a dying process alive.
    """
    global _WATCHER, _WATCHER_STARTING
    watched = _LIFETIME if state is None else state
    with _WATCH_LOCK:
        if _WATCHER is not None:
            alive = _thread_liveness(_WATCHER)
            if _WATCHER_STARTING:
                if alive is True:
                    _WATCHER_STARTING = False
                    return False
                raise RuntimeError(
                    "a prior actor-lifetime watcher start has an unresolved "
                    "outcome; restart the actor process before starting another")
            if alive is None:
                raise RuntimeError(
                    "the existing actor-lifetime watcher's liveness could not be "
                    "confirmed; restart the actor process before starting another")
            if alive:
                return False
        watched.bind()
        early = sys.modules.get(EARLY_MODULE)
        adopted = getattr(early, "adopted", None)
        if adopted is not None and state is None:
            adopt_first_lease(watched, early)
        else:
            watched.expect_first_lease(os.environ.get(FIRST_LEASE_ENV))  # absent: no deadline
        thread = thread_factory(
            target=_watch,
            args=(watched, tick_s, sleeper),
            name="dgxm-actor-lifetime",
            daemon=True,
        )
        _WATCHER = thread
        _WATCHER_STARTING = True
        try:
            thread.start()
            _WATCHER_STARTING = False
        except BaseException as exc:
            alive = _thread_liveness(thread)
            if alive is True:
                _WATCHER_STARTING = False
            elif isinstance(exc, Exception) and alive is False:
                _WATCHER = None
                _WATCHER_STARTING = False
            raise
        return True


def _thread_liveness(thread: Any) -> bool | None:
    try:
        return bool(thread.is_alive())
    except Exception:
        return None
