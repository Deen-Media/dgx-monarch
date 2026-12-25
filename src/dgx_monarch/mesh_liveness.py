"""Prove that a dead fleet's processes are gone before releasing its stop latch.

A timed-out ProcMesh stop leaves ownership unresolved. This probe reads the
loop-side actor ledger and reaper procfs scan through the host lifecycle
channel; supervision text alone cannot prove process exit. Only fleet-wide
``gone`` can release the eligible after-death latch.

* ``gone``: no live actor, live ledger row, or unreadable process.
* ``alive``: a live actor or ledger row.
* ``unknown``: unreadable evidence, malformed output, or an unreachable host.

The latch release and a stop's proof ask about this driver's own fleet, so
they leave out the actors another ComfyUI on this box started, while it runs
(cli/driver_marker). Every other question, a restart's above all, counts them.

A zombie whose thread group is empty is gone, since it released its pages; a
zombie leader whose other threads still run holds them all and is not
(proc_identity.zombie_group). On the pair a dying actor with a 12 GiB model
read Z with two threads for 1 to 3 s, and never Z with one: an actor's zombie
is one still freeing its memory, longer with a larger model. Stopped
processes (state T) remain alive and retain memory.

Remote scans use ``cli.lifecycle.run_on_host``'s subprocess deadline. Local
scans use one process-lifetime worker and a separate wait deadline.
``run_blocking_off_loop`` is unsuitable: it runs inline without a deadline
off-loop and creates a new thread per on-loop call. One shared worker bounds
thread use even when procfs hangs; later probes then return unknown.
"""
from __future__ import annotations

import functools
import json
import queue
import re
import shlex
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from . import driver_exit, mesh_safety, mesh_teardown, restart_evidence
from .cli import driver_marker
from .log import get_logger
from .restart_words import START

log = get_logger(__name__)

GONE = "gone"
ALIVE = "alive"
UNKNOWN = "unknown"

# Both budgets stay under the mesh creation timeout, so a probe can never be the
# reason an attach misses its own deadline. tests/test_doctrine_hygiene.py pins
# the ordering.
PROBE_HOST_BUDGET_S = 10.0
PROBE_FLEET_BUDGET_S = 20.0

# The floor between two probes of the same handle (rules in _still_answers).
PROBE_MIN_INTERVAL_S = 2.0

# Equal to cli/actor_reaper.LIVENESS_SCHEMA (tests/test_mesh_liveness.py asserts
# it). A line under another schema comes from another package version and reads
# as unknown.
_SCHEMA = 1
_RECONCILE_THREAD = "dgxm-reconcile-stop"
_STALE_HOST_MARKERS = ("unrecognized arguments", "No module named")
_GENERATION = re.compile(r"[0-9a-f]{12}")  # a listener generation (cli/listener_generation)


@dataclass(frozen=True)
class LivenessEvidence:
    """One fleet-wide answer, with the per-host answers that produced it."""

    answer: str
    per_host: tuple[tuple[str, str], ...]
    at: float
    detail: str = ""
    # Each host's live Worker loops by listener generation, None where that host
    # could not name them all (failed_bring_up reads it for a spawn that may be queued).
    loops: tuple[tuple[str, tuple[str, ...] | None], ...] = ()

    @property
    def age_s(self) -> float:
        """Seconds since the probe ran, read fresh every time.

        A property and not a field: the retire re-checks the age under the
        handle lock, and a stored number would let a `gone` recorded while a
        live lease blocked the release authorize one long afterwards.
        """
        return max(time.monotonic() - self.at, 0.0)


def host_script(config: Any, host: Any, addresses: tuple[str, ...]) -> str:
    """The actor sweep's host script (cli/actor_sweep.sweep_script), with --liveness.

    Keep the PYTHONPATH branch. A package sync never writes the managed tree on
    the host that runs the driver, so that host must import the checkout the
    driver runs. With the managed path instead, it fails on a missing module or
    an unknown flag and answers unknown every time.
    """
    from .cli import lifecycle
    from .runtime_provenance import SOURCE_ONLY_PYCACHE_PREFIX

    pythonpath = (
        shlex.quote(str(lifecycle._pkg_src_dir())) if lifecycle._is_local(host)
        else f'"$HOME/{lifecycle._MANAGED_SRC_REL}"'
    )
    flags = " ".join(f"--loop-address {shlex.quote(address)}"
                     for address in addresses)
    return f"""
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX={shlex.quote(SOURCE_ONLY_PYCACHE_PREFIX)}
export PYTHONPATH={pythonpath}
{lifecycle._pybin_shell(config.python_bin)}
"$PYBIN" -m dgx_monarch.cli.actor_reaper --liveness {flags}
"""


def _counts(payload: Any, own: bool = False) -> dict[str, Any] | None:
    """The four counts and the loop flag, or None when the line is not ours.

    ``counted`` is what decides (_verdict): every actor and live ledger row, less, with ``own``,
    the ``others`` that another ComfyUI running on this box started.
    """
    if not isinstance(payload, dict) or payload.get("schema") != _SCHEMA:
        return None
    fields: dict[str, Any] = {}
    for name in ("actors", "zombies", "unreadable", "ledger_rows_alive"):
        value = payload.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        fields[name] = value
    loop = payload.get("loop_alive")
    fields["loop_alive"] = loop if isinstance(loop, bool) else None
    # Missing (an older package on the host) or malformed reads as None: cannot tell.
    gens = payload.get("loop_gens")
    fields["loop_gens"] = (tuple(gens) if isinstance(gens, list) and all(
        isinstance(gen, str) and _GENERATION.fullmatch(gen) for gen in gens) else None)
    # Who started what the host counted. An older package does not say, and then nothing is left out.
    counted = max(fields["actors"], fields["ledger_rows_alive"])
    drivers = driver_marker.whole_tally(payload.get("drivers"), counted)
    fields["others"] = others = driver_marker.started_by_others(drivers) if own and drivers else 0
    fields["counted"] = sum(drivers.values()) - others if drivers else counted
    # Another program's Monarch processes the host left out of its answer (cli/fleet_placement);
    # only named in the log, never part of the verdict. An older package sends none.
    foreign = payload.get("foreign")
    fields["foreign"] = tuple(
        int(entry["pid"]) for entry in foreign
        if isinstance(entry, dict) and isinstance(entry.get("pid"), int)) if isinstance(foreign, list) else ()
    return fields


def _verdict(fields: dict[str, Any]) -> str:
    """Alive first, so a definite alive is logged as one.

    An unreadable process and a live actor both keep the latch, but only a live
    actor names something the operator can inspect.
    """
    if fields["counted"]:
        return ALIVE
    if fields["unreadable"]:
        return UNKNOWN
    return GONE


def _loop_text(value: bool | None) -> str:
    return "none" if value is None else ("true" if value else "false")


def _log_probe(address: str, answer: str, fields: dict[str, Any] | None) -> None:
    # A host that did not answer prints -1 rather than 0: nobody counted zero.
    view = fields or {"actors": -1, "zombies": -1, "unreadable": -1,
                      "ledger_rows_alive": -1, "loop_alive": None}
    foreign, others = tuple(view.get("foreign") or ()), view.get("others") or 0
    log.warning(
        "liveness probe host=%s answer=%s actors=%d zombies=%d unreadable=%d "
        "ledger_alive=%d loop_alive=%s%s%s",
        address, answer, view["actors"], view["zombies"], view["unreadable"],
        view["ledger_rows_alive"], _loop_text(view["loop_alive"]),
        (f" foreign={len(foreign)} (another program's Monarch processes, left out: pids "
         f"{','.join(str(pid) for pid in foreign[:8])})") if foreign else "",
        f" others={others} (another running ComfyUI's actors, not this fleet's)" if others else "")


def probe_host(config: Any, host: Any, runner: Callable[..., Any],
               timeout_s: float = PROBE_HOST_BUDGET_S) -> str:
    """One host's answer. Every failure answers unknown."""
    return _ask_host(config, host, runner, timeout_s)[0]


def _ask_host(config: Any, host: Any, runner: Callable[..., Any],
              timeout_s: float, own: bool = False) -> tuple[str, dict[str, Any] | None]:
    """One host's answer and the fields it rests on (None when it did not answer)."""
    address = str(getattr(host, "address", "") or getattr(host, "name", ""))
    addresses = tuple(str(entry.address)
                      for entry in (getattr(config, "hosts", ()) or ()))
    try:
        # Keep the float: rounding the remaining budget up to a whole second
        # lets the last host overrun PROBE_FLEET_BUDGET_S.
        result = runner(config, host, host_script(config, host, addresses),
                        timeout=max(0.05, float(timeout_s)))
    except Exception as exc:
        log.warning("liveness probe host=%s did not run: %r", address, exc)
        _log_probe(address, UNKNOWN, None)
        return UNKNOWN, None
    # Do not write `returncode or 0`: it reads a missing code as exit 0 and
    # parses an unfinished result.
    raw = getattr(result, "returncode", None)
    code = raw if isinstance(raw, int) else 1
    stderr = str(getattr(result, "stderr", "") or "")[-200:]
    lines = [line for line in str(getattr(result, "stdout", "") or "").splitlines()
             if line.strip()]
    fields: dict[str, Any] | None = None
    # One line exactly, or unknown: a host that prints a warning ahead of its
    # JSON is in a state this driver does not understand.
    if code == 0 and len(lines) == 1:
        try:
            fields = _counts(json.loads(lines[0]), own)
        except ValueError:
            fields = None
    if code != 0:
        if any(marker in stderr for marker in _STALE_HOST_MARKERS):
            # Two remedies: a remote host gets the package from a sync, the
            # driver's host from its own checkout (see host_script).
            log.warning(
                "liveness probe host=%s cannot answer: its package is missing or "
                "predates the liveness flag; " + START + " to deploy it there, or "
                "restart ComfyUI if that host runs the driver",
                address)
        log.warning("liveness probe host=%s exit=%d stderr=%s",
                    address, code, stderr)
    answer = UNKNOWN if fields is None else _verdict(fields)
    _log_probe(address, answer, fields)
    return answer, fields


_SCAN_NAME = "dgxm-liveness"
_SCAN_WEDGED = "the local liveness scanner is still stuck on an earlier scan"
_scan_jobs: queue.Queue = queue.Queue()
_scan_lock = threading.Lock()
_scan_thread: threading.Thread | None = None
_scan_busy = False


def _scan_worker() -> None:
    """Run offered scans one at a time, for the life of the process."""
    global _scan_busy
    while True:
        scanner, holder, done = _scan_jobs.get()
        try:
            holder.append((scanner(), None))
        except BaseException as exc:
            holder.append((None, exc))
        finally:
            with _scan_lock:
                _scan_busy = False
            done.set()


def _offer_scan(scanner: Callable[[], Any], holder: list, done: Any) -> bool:
    """Hand one scan to the shared worker, or refuse because it is stuck.

    A thread per probe would leak one live thread per hung procfs read for the
    life of ComfyUI. One worker cannot leak: a stuck scan holds it and the next
    probe is told so.
    """
    global _scan_thread, _scan_busy
    with _scan_lock:
        running = _scan_thread is not None and _scan_thread.is_alive()
        if _scan_busy and running:
            return False
        if not running:
            # A worker that died while marked busy would refuse every later
            # scan for the life of the process. Start a fresh one instead.
            _scan_thread = threading.Thread(
                target=_scan_worker, name=_SCAN_NAME, daemon=True)
            _scan_thread.start()
        _scan_busy = True
        _scan_jobs.put((scanner, holder, done))
    return True


def _local_answer(scanner: Callable[[], Any] | None, budget_s: float = PROBE_HOST_BUDGET_S,
                  own: bool = False) -> tuple[str, str]:
    """Run the in-process scan on the shared worker, under the host deadline (or ``budget_s``, if shorter).

    Never raises, and never waits on anything but its own deadline.
    """
    if scanner is None:
        from .cli import actor_reaper

        scanner = actor_reaper.liveness
    holder: list[tuple[Any, BaseException | None]] = []
    done = threading.Event()
    if not _offer_scan(scanner, holder, done):
        log.warning("liveness probe host=local answer=%s: %s", UNKNOWN, _SCAN_WEDGED)
        return UNKNOWN, _SCAN_WEDGED
    done.wait(timeout=min(PROBE_HOST_BUDGET_S, budget_s))
    if not holder:
        return UNKNOWN, "the local liveness scan did not finish in time"
    payload, exc = holder[0]
    if exc is not None:
        return UNKNOWN, f"the local liveness scan failed ({type(exc).__name__})"
    fields = _counts(payload, own)
    if fields is None:
        return UNKNOWN, "the local liveness scan returned an unreadable answer"
    answer = _verdict(fields)
    _log_probe("local", answer, fields)
    return answer, ""


def probe_fleet(handle: Any, *, now: Callable[[], float] = time.monotonic,
                runner: Callable[..., Any] | None = None,
                scanner: Callable[[], Any] | None = None,
                budget_s: float | None = None, own: bool = False) -> LivenessEvidence:
    """Ask every configured host, then fold. Gone needs every host to say gone.

    ``budget_s`` cuts the fleet budget (a stop's proof asks with the time its wait has left).
    ``own`` asks about this driver's own fleet: another running ComfyUI's actors do not count.
    """
    fleet_budget = PROBE_FLEET_BUDGET_S if budget_s is None else max(0.05, min(PROBE_FLEET_BUDGET_S, budget_s))
    config = getattr(handle, "config", None)
    hosts = list(getattr(config, "hosts", ()) or ())
    # Two clocks: ``now`` is the budget clock a caller may inject, and the
    # stamp is always the real one, taken at the start. An injected stamp would
    # make the age the retire re-reads mean nothing, and a stamp taken at the
    # end would understate the first host's age by up to the fleet budget.
    started = now()
    stamp = time.monotonic()
    if not hosts:
        answer, detail = _local_answer(scanner, fleet_budget, own)
        return LivenessEvidence(answer, (("local", answer),), stamp, detail)
    if runner is None:
        from .cli import lifecycle

        runner = lifecycle.run_on_host
    per_host: list[tuple[str, str]] = [(str(host.address), UNKNOWN) for host in hosts]
    loops: list[tuple[str, tuple[str, ...] | None]] = [(str(host.address), None) for host in hosts]
    wall_deadline = stamp + fleet_budget
    if len(hosts) == 1:
        host = hosts[0]
        remaining = fleet_budget - (now() - started)
        if remaining > 0.0:
            host_answer, fields = _ask_host(config, host, runner, min(PROBE_HOST_BUDGET_S, remaining), own)
            if time.monotonic() < wall_deadline:
                per_host[0] = (str(host.address), host_answer)
                loops[0] = (str(host.address), None if fields is None else fields["loop_gens"])
        answers = [answer for _address, answer in per_host]
        answer = ALIVE if ALIVE in answers else (GONE if all(e == GONE for e in answers) else UNKNOWN)
        return LivenessEvidence(answer, tuple(per_host), stamp, loops=tuple(loops))

    lock = threading.Lock()
    changed = threading.Condition(lock)
    finished: set[int] = set()
    launched: list[int] = []

    def probe_one(idx: int, host: Any, host_budget: float) -> None:
        host_answer = UNKNOWN
        fields: dict[str, Any] | None = None
        try:
            host_answer, fields = _ask_host(config, host, runner, host_budget, own)
        except Exception:
            host_answer, fields = UNKNOWN, None
        with changed:
            if idx not in finished and time.monotonic() < wall_deadline:
                per_host[idx] = (str(host.address), host_answer)
                loops[idx] = (str(host.address), None if fields is None else fields["loop_gens"])
            finished.add(idx)
            changed.notify_all()

    for idx, host in enumerate(hosts):
        remaining = fleet_budget - (now() - started)
        if remaining <= 0.0:
            continue
        thread = threading.Thread(
            target=driver_exit.carrying_quiet(
                functools.partial(probe_one, idx, host, min(PROBE_HOST_BUDGET_S, remaining)),
            ),
            name=f"dgxm-liveness-{idx}",
            daemon=True,
        )
        try:
            thread.start()
        except Exception:
            continue
        launched.append(idx)

    with changed:
        while len(finished) < len(launched):
            wait_s = wall_deadline - time.monotonic()
            if wait_s <= 0.0:
                break
            changed.wait(timeout=wait_s)
        # Freeze results at the fleet deadline so a late silent probe cannot mutate output.
        for idx in launched:
            finished.add(idx)
    answers = [answer for _address, answer in per_host]
    if ALIVE in answers:
        answer = ALIVE
    elif all(entry == GONE for entry in answers):
        answer = GONE
    else:
        answer = UNKNOWN
    return LivenessEvidence(answer, tuple(per_host), stamp, loops=tuple(loops))


def _still_answers(evidence: Any) -> LivenessEvidence | None:
    """Reuse a recent probe when its evidence or retry interval permits.

    Only ``gone`` remains reusable for the full evidence window; retirement
    rechecks its age under the handle lock. ``alive`` and ``unknown`` are retried
    after ``PROBE_MIN_INTERVAL_S``. Calls within that interval share the previous
    result instead of issuing SSH once per blocked render.
    """
    if not isinstance(evidence, LivenessEvidence):
        return None
    if evidence.age_s <= PROBE_MIN_INTERVAL_S:
        return evidence
    if (evidence.answer == GONE
            and evidence.age_s <= mesh_teardown.EVIDENCE_MAX_AGE_S):
        return evidence
    return None


def _fold_text(evidence: LivenessEvidence) -> str:
    return ",".join(f"{address}={answer}" for address, answer in evidence.per_host)


def fleet_gone(handle: Any, *, runner: Callable[..., Any] | None = None,
               scanner: Callable[[], Any] | None = None, budget_s: float | None = None) -> bool:
    """Whether every configured host shows the fleet's processes gone, asked during its stop.

    The latch release's question (try_release), asked while a stop after a
    reported Worker death still waits on Monarch's report (mesh_stop.stop_procs).
    A fleet-wide gone ends that wait: no actor or live ledger row that can be
    this fleet's and no unreadable process on any host, so nothing of it
    remains to stop. The evidence is kept on the handle, where the release
    reads it within its window.
    """
    if driver_exit.exiting():
        return False
    evidence = probe_fleet(handle, runner=runner, scanner=scanner, budget_s=budget_s, own=True)
    if driver_exit.exiting():
        return False
    try:
        handle._liveness_evidence = evidence
    except Exception:
        pass
    log.warning("liveness fold during the stop answer=%s hosts=%s",
                evidence.answer, _fold_text(evidence))
    return evidence.answer == GONE


def release_after_cleanup(handle: Any) -> bool:
    """``try_release`` once a running cleanup of this fleet has ended (cleanup_wait); a render's door."""
    from . import cleanup_wait

    cleanup_wait.join_running(handle)
    return try_release(handle)


def try_release(handle: Any, *, runner: Callable[..., Any] | None = None,
                scanner: Callable[[], Any] | None = None) -> bool:
    """Clear an eligible stop-timeout latch after proving all workers are gone.

    Return immediately for other handle states. Callers must invoke this before
    taking mesh or lifecycle locks: the fleet probe can take 20 seconds and must
    not block other lifecycle operations under those locks.
    """
    if handle is None:
        return False
    if threading.current_thread().name == _RECONCILE_THREAD:
        return False
    try:
        verdict = mesh_safety.coherent_lifecycle_verdict(handle, RuntimeError)
    except (AttributeError, RuntimeError):
        return False
    if verdict != "blocked":
        return False
    restart_evidence.retag(handle)  # a timeout with no death: did every loop move since?
    if mesh_teardown.block_cause(handle) != mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH:
        return False
    evidence = _still_answers(getattr(handle, "_liveness_evidence", None))
    if evidence is None:
        evidence = probe_fleet(handle, runner=runner, scanner=scanner, own=True)
        if driver_exit.exiting():  # an exit during the probe: no latch change and no line
            return False
        handle._liveness_evidence = evidence
    log.warning("liveness fold answer=%s hosts=%s",
                evidence.answer, _fold_text(evidence))
    if evidence.answer != GONE:
        return False
    return mesh_teardown.retire_after_liveness_proof(handle, evidence)
