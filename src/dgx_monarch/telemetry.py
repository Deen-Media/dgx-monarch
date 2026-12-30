"""Telemetry spine for `dgxm top` and the /dgxm/telemetry route.

Three small pieces, importable on the driver and on every worker:

* an event ring for structured, timestamped events (loads, gates, verifies,
  quarantines) emitted where they happen. Workers ship their ring tail in
  status(); the telemetry route carries the driver's tail and each worker's
  side by side, and `dgxm top` merges them.
* a render-progress tracker fed per step by the driver's ProgressReceiver:
  live step, total and rate for the TUI without touching the mesh, plus the
  last finished render's summary for an idle reader.
* host_stats(), the readings of this host: the unified-pool breakdown from
  /proc/meminfo, GPU util/clock/power/temp (pynvml when present, nvidia-smi
  fallback, neither required), and the RDMA rail byte counters, their read
  time and link state from sysfs (read in rails.py).

The event ring and the progress tracker only take a lock and copy in memory. host_stats() costs
more: every call runs nvidia-smi (3 s timeout; twice when pynvml is missing or fails), and at most
every 10 s the pool reading runs it once more and walks /proc smaps for up to 0.5 s. Through the
telemetry route, which caches its payload for 1 s, host_stats() runs at most about once a second;
with the driver down, `dgxm top` calls it directly every 1 s by default.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from collections import deque
from typing import Any, cast

from . import telemetry_ceremony, telemetry_request, telemetry_steps
from .capacity_memory import read_meminfo, shmem_credited
from .rails import rail_counters, rail_readings, rail_state  # noqa: F401  # re-exported names
from .telemetry_events import public_event_tail
from .telemetry_pool import recent_figure, scan_retained_pool_kb

# Process lifetime, unkeyed, self-evicting: the ring drops its oldest event at 256 and the monotonic
# sequence beside it never resets, so a reader can tell a dropped event from a quiet one.
_EVENTS: deque = deque(maxlen=256)
_EVENTS_LOCK = threading.Lock()
_EVENT_SEQ = 0  # process lifetime, monotonic: the ring's drop watermark
_LEGACY_PROGRESS_TOKEN = object()
# The render a ceremony gates starts inside the same call, right after the window closes. A gate
# that refuses that render instead (the FSDP proof path) leaves a claim nothing will spend, so the
# claim expires rather than label an unrelated later render a first render.
_CEREMONY_CLAIM_S = 300.0
# Keys a finished render's summary copies from the tracker: render_submit's start() meta (a preset
# leaves the auto facts None; reattach and reattach_s name a re-attach inside the render, else None),
# the last step time and when its request was first heard from. The sampler wall and mean step join
# them from note_sample, keyed by render.
_RENDER_FACTS = ("topology", "auto_row", "megapixels", "quant", "attention", "sec_per_step", "family", "cfg",
                 "keeps_uncond", "evidence_row", "skipped_cfg_row", "batch", "pair_differs", "reattach",
                 "reattach_s", "request_since")


def emit(kind: str, **fields) -> None:
    """Append one structured event to the ring; this does not log."""
    global _EVENT_SEQ
    with _EVENTS_LOCK:
        _EVENT_SEQ += 1
        _EVENTS.append({**fields, "t": time.time(), "seq": _EVENT_SEQ, "kind": kind})


def events_tail(n: int = 64) -> list[dict]:
    with _EVENTS_LOCK:
        events = list(_EVENTS)[-n:]
    return public_event_tail(events, n)


def event_snapshot(n: int = 64) -> tuple[int, list[dict]]:
    """Return one coherent event watermark/tail snapshot.

    Consumers that publish both values must not read them under separate lock
    acquisitions: an intervening emit could produce a pair that never existed
    together. ``events_tail`` and ``event_sequence`` stay for callers that need
    one value.
    """
    with _EVENTS_LOCK:
        sequence, events = _EVENT_SEQ, list(_EVENTS)[-n:]
    return sequence, public_event_tail(events, n)


def event_sequence() -> int:
    """Process-local watermark for race-free event-window capture."""
    with _EVENTS_LOCK:
        return _EVENT_SEQ


class RenderProgress:
    """Last-known render state, updated by the driver's progress channel."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Tokens and presentation fields commit in this one attribute store, so async interruption
        # can expose the whole old or new snapshot, never a torn token/count/state combination.
        #
        # Two key spaces run through it. Render tokens, with render lifetime:
        # `_tokens` holds every active render and `_ceremony_tokens` the ceremony
        # members among them, a subset at every step; both are empty at the last
        # finish. Thread idents, with ceremony lifetime: `_ceremony_windows`
        # counts open gate windows per thread, opened and closed by
        # first_render's `gate_started` and `gate_finished`, and
        # `_ceremony_claim` holds the one-shot claim a closed window leaves,
        # which expires after _CEREMONY_CLAIM_S because the render meant to
        # spend it may be refused.
        self._state: dict = {
            "active": False,
            "active_renders": 0,
            "_tokens": frozenset(),
            "_legacy_count": 0,
        }

    def start(
        self, steps: int, meta: dict | None = None, *, token: object | None = None
    ) -> object:
        legacy = token is None or token is _LEGACY_PROGRESS_TOKEN
        token = _LEGACY_PROGRESS_TOKEN if legacy else token
        asked = telemetry_request.since()
        with self._lock:
            previous = self._state
            active_tokens = set(previous.get("_tokens", ()))
            legacy_count = int(previous.get("_legacy_count", 0))
            if legacy:
                legacy_count += 1
            else:
                active_tokens.add(token)
            # The wall clock stamps a start or an end; every duration comes from the
            # monotonic clock, which keeps its pace when the wall clock is set.
            now, mono = time.time(), time.monotonic()
            # Pipeline submissions can overlap: keep the oldest start for elapsed
            # time and stay active until every paired finish, or the first
            # completion marks a still-running pipeline inactive.
            started, since, asked = (
                (previous.get("started", now), previous.get("_since", mono), previous.get("request_since"))
                if previous.get("active") else (now, mono, asked))
            ident = threading.get_ident()
            windows = previous.get("_ceremony_windows", {})
            claims = dict(previous.get("_ceremony_claim", {}))
            if previous.get("active"):
                ceremony_tokens = set(previous.get("_ceremony_tokens", ()))
                ceremony_legacy = int(previous.get("_ceremony_legacy", 0))
                bundle_ceremony = bool(previous.get("_bundle_ceremony"))
            else:
                ceremony_tokens, ceremony_legacy, bundle_ceremony = set(), 0, False
            # Membership, never inheritance: only the render whose own thread
            # holds an open gate window (a proof leg) or consumes the one-shot
            # claim (the operator's render) is a ceremony render. A concurrent
            # or pipelined render sharing the tracker must not inherit the flag.
            mine = bool(windows.get(ident))
            if not mine:
                # Proof renders run inside the open window; the operator's
                # render starts on the same thread after it closes, so exactly
                # one later start may claim it.
                claimed_at = claims.pop(ident, None)
                if claimed_at is not None and mono - claimed_at < _CEREMONY_CLAIM_S:
                    mine = True
            if mine:
                bundle_ceremony = True
                if legacy:
                    ceremony_legacy += 1
                else:
                    ceremony_tokens.add(token)
            state = {
                "active": True,
                "active_renders": len(active_tokens) + legacy_count,
                "step": 0,
                "steps": int(steps),
                "started": started,
                "request_since": asked,  # that oldest start's request (telemetry_request)
                "_since": since,
                "last_step_t": now,
                "_last_step_m": mono,
                "_step_marks": telemetry_steps.seeded(previous, token, mono),
                # The facts below are this start's; the record publishes a sampler wall only
                # when note_sample keyed it to this same render.
                "_facts_key": token,
                "_render_steps": telemetry_steps.steps_kept(previous, token, steps),
                "_samples": dict(previous.get("_samples", {})) if previous.get("active") else {},
                "_pins": telemetry_steps.pins_kept(previous),
                **(meta or {}),
                "ceremony": bool(ceremony_tokens) or ceremony_legacy > 0,
                "_tokens": frozenset(active_tokens),
                "_legacy_count": legacy_count,
                "_ceremony_windows": windows,
                "_ceremony_claim": claims,
                "_ceremony_tokens": frozenset(ceremony_tokens),
                "_ceremony_legacy": ceremony_legacy,
                "_bundle_ceremony": bundle_ceremony,
            }
            state.update({key: previous[key] for key in ("last", "render_ended_at") if key in previous})
            self._state = state
        return token

    def step(
        self, step: int, total: int | None = None, *, token: object | None = None
    ) -> None:
        with self._lock:
            state = dict(self._state)
            tokens = set(state.get("_tokens", ()))
            # A drained receiver may deliver a late step. A retired token, or a
            # step with no render live, must neither revive nor update a render.
            if token is not None and token not in tokens:
                return
            legacy_count = int(state.get("_legacy_count", 0))
            if not tokens and not legacy_count:
                return
            now, mono = time.time(), time.monotonic()
            if not state.get("active"):
                state.update(
                    active=True,
                    active_renders=len(tokens) + legacy_count,
                    started=now,
                    _since=mono,
                )
            marks, rate = telemetry_steps.advance(
                state, _LEGACY_PROGRESS_TOKEN if token is None else token, int(step), mono)
            state.update({
                "_tokens": frozenset(tokens),
                "_legacy_count": legacy_count,
            })
            # A step the render has already passed comes from a data-parallel
            # leader that is behind the others: it moves neither count nor rate.
            if rate is not None:
                state.update(step=int(step), sec_per_step=rate, last_step_t=now, _last_step_m=mono, _step_marks=marks,
                             **telemetry_steps.counted(state, token, _LEGACY_PROGRESS_TOKEN, total))
            self._state = state

    def note_sample(self, sample_s: float, *, token: object | None = None) -> None:
        """One render's slowest-rank sampler wall; dropped unless one live render owns it."""
        with self._lock:
            key = telemetry_steps.sample_owner(self._state, token, _LEGACY_PROGRESS_TOKEN)
            if key is not None:
                self._state = telemetry_steps.sampled(self._state, key, sample_s)

    def note_pins(self, pins: dict, *, token: object | None = None) -> None:
        """One render's attention pin fields (attention_pins.merge), owned as note_sample's are."""
        with self._lock:
            key = telemetry_steps.sample_owner(self._state, token, _LEGACY_PROGRESS_TOKEN)
            if key is not None:
                self._state = telemetry_steps.pinned(self._state, key, pins)

    def stopped(self, token: object | None = None) -> None:
        """Say that a live render was cancelled, failed or refused; its ``finish`` still follows.

        Only the last start's facts reach the summary, so only that render's mark counts.
        """
        with self._lock:
            if self._state.get("_facts_key") is (_LEGACY_PROGRESS_TOKEN if token is None else token):
                self._state = {**self._state, "_facts_stopped": True}

    def finish(self, token: object | None = None) -> None:
        with self._lock:
            active_tokens = set(self._state.get("_tokens", ()))
            legacy_count = int(self._state.get("_legacy_count", 0))
            ceremony_tokens = set(self._state.get("_ceremony_tokens", ()))
            ceremony_legacy = int(self._state.get("_ceremony_legacy", 0))
            started = self._state.get("started")
            if token is None or token is _LEGACY_PROGRESS_TOKEN:
                if legacy_count <= 0:
                    return
                legacy_count -= 1
                # Legacy renders are indistinguishable; keep the flag while any
                # of them could still be the ceremony one.
                ceremony_legacy = min(ceremony_legacy, legacy_count)
            else:
                if token not in active_tokens:
                    return
                active_tokens.discard(token)
                ceremony_tokens.discard(token)
            active_renders = len(active_tokens) + legacy_count
            if active_renders:
                state = dict(self._state)
                state.update(
                    active=True, active_renders=active_renders,
                    ceremony=bool(ceremony_tokens) or ceremony_legacy > 0,
                    _tokens=frozenset(active_tokens),
                    _legacy_count=legacy_count,
                    _ceremony_tokens=frozenset(ceremony_tokens),
                    _ceremony_legacy=ceremony_legacy,
                    **telemetry_steps.ended(self._state, token, _LEGACY_PROGRESS_TOKEN, active_tokens, legacy_count),
                )
            else:
                now = time.time()
                last: dict | None = self._state.get("last")
                if started and not self._state.get("_facts_stopped"):
                    # The summary of the render that just finished, for an idle
                    # panel. A start with no stamp cannot describe one, and a
                    # stopped render has no result, so the previous summary stays.
                    # The sampler wall only when it was noted for the render
                    # whose facts follow; an overlapping render's wall stays out.
                    sample_s, mean_step_s = telemetry_steps.sample_for(
                        self._state, self._state.get("_facts_key"))
                    last = {
                        "model": self._state.get("model"),
                        "steps": telemetry_steps.steps_for(self._state, self._state.get("_facts_key")),
                        "wall_s": round(time.monotonic() - self._state["_since"], 1),
                        "started_at": started,
                        "ended_at": now,
                        # When the render before it ended, finished or not; None for this
                        # process's first. It tells a reader whether this is the render
                        # that a first-render notice announced, or a later one.
                        "previous_ended_at": self._state.get("render_ended_at"),
                        # Overlapping renders drain into one record, which
                        # says whether any of them was a ceremony render, not
                        # only the last to finish.
                        "ceremony": bool(self._state.get("_bundle_ceremony")),
                        # Where it ran and how fast it stepped, so a reader
                        # can see where the auto table's choice is slow: the
                        # last start's facts and the last step time (telemetry_steps).
                        **{key: self._state.get(key) for key in _RENDER_FACTS},
                        "sample_s": sample_s,
                        "mean_step_s": mean_step_s,
                        # Beside "attention", never in it: the kernels the model
                        # pins per block and whether they ran.
                        **telemetry_steps.pins_for(self._state, self._state.get("_facts_key")),
                    }
                state = {
                    "active": False,
                    "active_renders": 0,
                    "last_wall_s": last.get("wall_s") if last else None,
                    # When the newest render ended, finished or not. Later than the
                    # summary's own end, it says that this render did not finish.
                    "render_ended_at": now,
                    "_tokens": frozenset(),
                    "_legacy_count": 0,
                    "_ceremony_windows": self._state.get("_ceremony_windows", {}),
                    "_ceremony_claim": self._state.get("_ceremony_claim", {}),
                }
                if last is not None:
                    state["last"] = last
            self._state = state

    def note_ceremony(self) -> None:
        """Open an identity-gate ceremony window for the calling thread (telemetry_ceremony)."""
        with self._lock:
            self._state = telemetry_ceremony.window_opened(self._state, threading.get_ident())

    def close_ceremony(self) -> None:
        """Close one window; the outermost close leaves the claim behind."""
        ident, now = threading.get_ident(), time.monotonic()
        with self._lock:
            self._state = telemetry_ceremony.window_closed(
                self._state, ident, now, _CEREMONY_CLAIM_S)

    def forget_ceremony(self) -> None:
        """Drop every window and claim on every thread (tests and reset)."""
        with self._lock:
            self._state = telemetry_ceremony.forgotten(self._state)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                key: value for key, value in self._state.items()
                if not key.startswith("_")
            }


render_progress = RenderProgress()


def _meminfo() -> dict[str, float]:
    # Append-only fields, read by name. LRU counters distinguish slab-backed
    # Shmem from staging and support the MemAvailable accounting check.
    fields = ("MemTotal", "MemFree", "MemAvailable", "Cached", "AnonPages", "Shmem", "Buffers",
              "Dirty", "Writeback", "Active(anon)", "Inactive(anon)", "Active(file)", "Inactive(file)")
    out = {}
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                if key in fields:
                    out[key] = round(int(rest.split()[0]) / 2**20, 2)  # GiB
    except OSError:
        pass
    return out


_NVML = None  # process lifetime, one slot: the imported handle, bound once on first use
_NVML_LOCK = threading.Lock()


def _visible_gpu_selector() -> str:
    """Physical NVML/nvidia-smi selector for this CUDA-isolated actor."""
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",", 1)[0].strip()
    return first or "0"


def _gpu_stats() -> dict:
    """Read GPU metrics through pynvml, with an nvidia-smi fallback."""
    global _NVML
    if _NVML is None:
        with _NVML_LOCK:
            if _NVML is None:
                try:
                    import pynvml

                    pynvml.nvmlInit()
                    _NVML = pynvml
                except Exception:
                    _NVML = False
    if _NVML:
        try:
            nvml = cast(Any, _NVML)
            selector = _visible_gpu_selector()
            h = (nvml.nvmlDeviceGetHandleByUUID(selector.encode()) if selector.startswith("GPU-")
                 else nvml.nvmlDeviceGetHandleByIndex(int(selector)))
            return {
                "util_pct": nvml.nvmlDeviceGetUtilizationRates(h).gpu,
                "clock_mhz": nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_SM),
                "power_w": round(nvml.nvmlDeviceGetPowerUsage(h) / 1000, 1),
                "temp_c": nvml.nvmlDeviceGetTemperature(h, nvml.NVML_TEMPERATURE_GPU),
            }
        except Exception:
            pass
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-i", _visible_gpu_selector(),
             "--query-gpu=utilization.gpu,clocks.sm,power.draw,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3)
        if getattr(proc, "returncode", 0) != 0:
            return {}
        util, clock, power, temp = (v.strip() for v in proc.stdout.strip().splitlines()[0].split(","))
        return {"util_pct": int(float(util)), "clock_mhz": int(float(clock)),
                "power_w": float(power), "temp_c": int(float(temp))}
    except Exception:
        return {}


# Process lifetime: the pool figure, when it was read, and "t", when the last scan ended (10 s between scans).
_POOL_CACHE: dict = {"t": float("-inf"), "gib": None, "read": float("-inf")}
_POOL_LOCK = threading.Lock()
_POOL_INFLIGHT = False  # process lifetime: serializes active /proc smaps pool scans
_POOL_SCAN_BUDGET_S = 0.5


def _retained_pool_gib() -> float | None:
    """The retained pool in GiB (telemetry_pool), or None when the last scan failed or no figure is recent."""
    global _POOL_INFLIGHT
    now = time.monotonic()
    with _POOL_LOCK:
        if now - _POOL_CACHE["t"] < 10.0 or _POOL_INFLIGHT:
            return recent_figure(_POOL_CACHE, now)
        _POOL_INFLIGHT = True
    found: dict = {"gib": None}
    try:
        total_kb = scan_retained_pool_kb(now + _POOL_SCAN_BUDGET_S)
        if total_kb is not None:
            found = {"gib": round(total_kb / 2**20, 2), "read": time.monotonic()}
    except TimeoutError:
        found = {}  # much mapped memory takes longer than the budget, so the last figure stays while it is recent
    except Exception:
        pass
    finally:
        with _POOL_LOCK:
            _POOL_INFLIGHT = False
            _POOL_CACHE.update(found, t=time.monotonic())
            result = recent_figure(_POOL_CACHE, _POOL_CACHE["t"])
    return result


def _gpu_proc_gib() -> float | None:
    """Sum of per-process GPU memory (nvidia-smi), or None when it cannot be read.

    On GB10 these are driver-owned pages that appear in no /proc/meminfo
    category. Without this number, models render as anonymous 'other' memory
    in the bars, so a failed read must not pass for 0 GiB."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3)
        if getattr(proc, "returncode", 0) != 0:
            return None
        return round(sum(float(v) for v in proc.stdout.split()) / 1024, 2)
    except Exception:
        return None


def host_stats() -> dict:
    import socket

    stats = {
        "host": socket.gethostname(),
        "t": time.time(),
        "mem_gib": _meminfo(),
        "gpu": _gpu_stats(),
        "gpu_proc_gib": _gpu_proc_gib(),
        "pool_gib": _retained_pool_gib(),
        **rail_readings(),  # rails, rails_t, rails_m and rail_state, from one sysfs walk
    }
    # False is what every price assumes, None is a reading with no LRU counters,
    # and a missing key means no reading. A raise here would lose every other
    # reading in `stats`.
    try:
        stats["shmem_credited"] = shmem_credited(read_meminfo()).credited
    except Exception:
        pass
    return stats
