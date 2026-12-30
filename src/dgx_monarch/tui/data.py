"""Poll, retain and replay telemetry samples for ``dgxm top``.

``Poller.tick`` reads driver telemetry and its reported Worker-loop state. If
the driver does not answer, read local host statistics without attaching a
mesh. A live RingStore retains one hour of samples, with a minimum of 60;
replay retains the last 36,000 samples, the most a live one can hold, so a
history that ``s`` saved replays whole.

Each sample contains events added since the previous one. Recordings store one
JSON sample per line: ``--record`` appends, ``s`` saves the retained history,
and ``--replay`` reads either.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import time
from collections import OrderedDict, deque
from typing import TextIO, cast

from ..cli import loopback_http
from ..config import (
    ClusterConfigError,
    find_config_path,
    format_tcp_address,
    load_cluster_config,
    tcp_endpoint,
)
from ..service_observations import service_rows

RAIL_ALIASES = {"rocep1s0f0": "f0", "roceP2p1s0f0": "P2p"}
_SEEN_EVENT_LIMIT = 4096
MIN_POLL_INTERVAL_S = 0.1
MAX_POLL_INTERVAL_S = 3600.0


def _private_record_stream(path: str, *, append: bool, exclusive: bool = False) -> TextIO:
    """Open one owner-held 0600 recording without following a final symlink.

    An existing file is checked before truncation or append, and the opened
    descriptor's device and inode must match that check, so a file swapped in
    between them cannot receive the recording. ``exclusive`` creates a new
    file or raises FileExistsError, never opening one that is there.
    """
    write_flags = os.O_WRONLY | getattr(os, "O_CLOEXEC", 0) | getattr(
        os, "O_NOFOLLOW", 0
    ) | getattr(os, "O_NONBLOCK", 0)
    write_flags |= os.O_APPEND if append else 0
    descriptor = -1
    before: os.stat_result | None = None
    try:
        try:
            descriptor = os.open(
                path, write_flags | os.O_CREAT | os.O_EXCL, 0o600
            )
            os.fchmod(descriptor, 0o600)
        except FileExistsError:
            if exclusive:
                raise
            before = os.lstat(path)
            _require_private_record(before)
            descriptor = os.open(path, write_flags)

        opened = os.fstat(descriptor)
        _require_private_record(opened)
        if before is not None and (before.st_dev, before.st_ino) != (
            opened.st_dev,
            opened.st_ino,
        ):
            raise PermissionError("recording target changed while it was opened")
        if not append:
            os.ftruncate(descriptor, 0)
            os.lseek(descriptor, 0, os.SEEK_SET)
        mode = "a" if append else "w"
        stream = os.fdopen(descriptor, mode, encoding="utf-8", newline="\n")
        descriptor = -1
        return cast(TextIO, stream)
    except BaseException:
        if descriptor >= 0:
            os.close(descriptor)
        # A file this call created is already owner-only. Keep it: another file
        # may now sit at this path, and unlinking the path would remove that
        # other file.
        raise


def _require_private_record(metadata: os.stat_result) -> None:
    owner = os.geteuid() if hasattr(os, "geteuid") else os.getuid()
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != owner
        or stat.S_IMODE(metadata.st_mode) != 0o600
        or metadata.st_nlink != 1
    ):
        raise PermissionError(
            "recording target must be one owner-held regular file with mode 0600"
        )


def event_time(event: object) -> float:
    """An event's finite `t`, or 0.0 for any malformed event."""
    if not isinstance(event, dict):
        return 0.0
    value = event.get("t", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _event_fingerprint(event: dict) -> bytes:
    """A fixed-size dedupe key; an event that will not serialize hashes its type name."""
    try:
        encoded = json.dumps(
            event, sort_keys=True, separators=(",", ":"), default=str,
        ).encode("utf-8", "replace")
    except Exception:
        encoded = f"<{type(event).__name__}>".encode("ascii")
    return hashlib.sha256(encoded).digest()


def poll_interval_is_valid(interval: object) -> bool:
    """The 0.1 s floor caps the one-hour ring at 36,000 ticks.

    At 1e-320 s, `3600 / interval` is infinite, so the ring's maxlen raises.
    Textual's timer (`textual.timer.Timer._run`) fails too: its deadline
    `start + (count + 1) * interval` stays at `start`, and its catch-up count
    `int((now - start) / interval + 1)` overflows.
    """
    return (not isinstance(interval, bool) and isinstance(interval, (int, float))
            and math.isfinite(interval)
            and MIN_POLL_INTERVAL_S <= interval <= MAX_POLL_INTERVAL_S)


class RingStore:
    """Fixed-length tick history; each tick holds the events since the one before."""

    def __init__(self, seconds: int = 3600, interval: float = 1.0):
        if not poll_interval_is_valid(interval):
            raise ValueError(
                f"poll interval must be between {MIN_POLL_INTERVAL_S:g} and "
                f"{MAX_POLL_INTERVAL_S:g} seconds")
        self.interval = interval
        self.ticks: deque = deque(maxlen=max(60, int(seconds / interval)))
        self._seen_events: OrderedDict[tuple, None] = OrderedDict()
        self.left_out = 0  # rows of a loaded file before the ones kept

    @classmethod
    def for_replay(cls) -> RingStore:
        """Room for the longest live history: one hour at the shortest poll interval."""
        return cls(interval=MIN_POLL_INTERVAL_S)

    def push(self, tick: dict) -> None:
        self.ticks.append(tick)

    def dedupe_events(self, events: list[dict]) -> list[dict]:
        fresh = []
        for e in events or []:
            if not isinstance(e, dict):
                continue
            key = (round(event_time(e), 3), _event_fingerprint(e))
            if key in self._seen_events:
                # The telemetry route resends its tail. Refresh recency so an
                # unchanged current tail cannot be evicted behind newer events
                # and then appear fresh on the following poll.
                self._seen_events.move_to_end(key)
                continue
            self._seen_events[key] = None
            fresh.append(e)
            while len(self._seen_events) > _SEEN_EVENT_LIMIT:
                self._seen_events.popitem(last=False)
        return fresh

    def at(self, index: int) -> dict | None:
        if not self.ticks:
            return None
        index = max(-len(self.ticks), min(-1, index))
        return self.ticks[index]

    def save(self, path: str) -> int:
        return save_ticks(path, list(self.ticks))

    @classmethod
    def load(cls, path: str) -> RingStore:
        """Every row is an object whose ``t`` is a finite number: the header's clock
        and the run summary's stamps read it. Other fields of another shape are
        left to each panel, which draws its own error line."""
        ring = cls.for_replay()
        rows = 0
        with open(path) as f:
            for line_no, line in enumerate(f, 1):
                if line.strip():
                    try:
                        tick = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{line_no}: invalid recording JSON: {exc}") from exc
                    stamp = tick.get("t") if isinstance(tick, dict) else None
                    try:
                        finite = (
                            not isinstance(stamp, bool)
                            and isinstance(stamp, (int, float))
                            and math.isfinite(stamp)
                        )
                    except OverflowError:
                        finite = False
                    if not finite:
                        raise ValueError(
                            f"{path}:{line_no}: recording row must be an object with a numeric `t`")
                    ring.push(tick)
                    rows += 1
        ring.left_out = rows - len(ring.ticks)
        return ring


def save_ticks(path: str, ticks: list) -> int:
    """Write ``ticks`` (a copy, never the live ring) as one owner-only recording."""
    with _private_record_stream(path, append=False) as f:
        for tick in ticks:
            f.write(json.dumps(tick, default=str) + "\n")
    return len(ticks)


_NEW_NAME_TRIES = 1000


def save_new_recording(stem: str, ticks: list) -> tuple[str, int]:
    """Write ``ticks`` to a file this call creates: ``stem.jsonl``, else ``stem-2.jsonl`` and on.

    A name that exists is never opened, so two saves (two presses, or two
    dashboards in one folder) never write one file. Returns the name and count.
    """
    for number in range(1, _NEW_NAME_TRIES + 1):
        path = f"{stem}.jsonl" if number == 1 else f"{stem}-{number}.jsonl"
        try:
            stream = _private_record_stream(path, append=False, exclusive=True)
        except FileExistsError:
            continue
        with stream as f:
            for tick in ticks:
                f.write(json.dumps(tick, default=str) + "\n")
        return path, len(ticks)
    raise FileExistsError(f"no free recording name after {_NEW_NAME_TRIES} tries ({stem}.jsonl)")


def _configured_loops(config_path: str | None = None) -> tuple[tuple[str, ...], str | None]:
    """Worker endpoints from the same config search path used by the mesh, and why they could not be read.

    A config named on the command line that cannot be read raises instead.
    """
    try:
        path = find_config_path(config_path)
        if path is None:
            return (), None
        return tuple(host.address for host in load_cluster_config(path).hosts), None
    except (ClusterConfigError, OSError) as exc:
        if config_path:
            raise
        return (), " ".join(str(exc).split()) or type(exc).__name__


def _normalize_loop(value) -> str | None:
    try:
        if isinstance(value, str):
            if value.startswith("tcp://"):
                host, port = tcp_endpoint(value)
            else:
                host, raw_port = value.rsplit(":", 1)
                port = int(raw_port)
            return format_tcp_address(host.strip("[]"), port)
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return format_tcp_address(str(value[0]), int(value[1]))
        if isinstance(value, dict):
            return _normalize_loop(
                value.get("address") or value.get("addr") or value.get("worker_address"))
    except (TypeError, ValueError):
        pass
    return None


def _reported_loops(tele: dict) -> list[object]:
    """Every row of the driver's reply that can name a Worker address and its state.

    The driver's own passive checks are in ``worker_services``; ``service_rows``
    drops a block that expired or is still being read.
    """
    rows: list[object] = []
    for block in (tele.get("loops"), tele.get("workers"), service_rows(tele.get("worker_services"))):
        rows.extend(block if isinstance(block, list) else ())
    return rows


class Poller:
    """One normalized tick per `tick()` call, which never raises."""

    def __init__(self, driver: str = "127.0.0.1:8188", loops=None,
                 config_path: str | None = None, interval: float = 1.0):
        self.driver = driver
        self.interval = interval
        # Why cluster.toml named no Worker, for the header; None when it was read or there is none.
        self.config_error: str | None = None
        candidates = loops
        if candidates is None:
            candidates, self.config_error = _configured_loops(config_path)
        self.loops = tuple(
            endpoint for value in candidates if (endpoint := _normalize_loop(value)) is not None)
        self._prev_rails: dict = {}

    def _loop_addresses(self, tele: dict | None) -> tuple[str, ...]:
        """Merge configured endpoints with any addresses exposed by telemetry."""
        out: list[str] = []
        for value in (*self.loops, *_reported_loops(tele or {})):
            endpoint = _normalize_loop(value)
            if endpoint is not None and endpoint not in out:
                out.append(endpoint)
        return tuple(out)

    @staticmethod
    def _loop_state(address: str, tele: dict | None) -> bool | None:
        """Use Worker state reported by the driver; missing state remains unknown."""
        if not isinstance(tele, dict):
            return None
        for item in _reported_loops(tele):
            if not isinstance(item, dict) or _normalize_loop(item) != address or item.get("health_error"):
                continue
            for key in ("up", "healthy"):
                if isinstance(item.get(key), bool):
                    return item[key]
        return None

    def _driver_telemetry(self) -> dict | None:
        try:
            with loopback_http.urlopen(
                    loopback_http.api_url(self.driver, "/dgxm/telemetry"), timeout=2) as r:
                return json.load(r)
        except Exception:
            return None

    def _rail_rates(self, host: str, rails: object, mono: float, read_mono: object = None) -> dict:
        """GB/s from cumulative byte counters and the previous sample; None is unknown.

        ``mono`` is this poller's ``time.monotonic()`` stamp, so a wall-clock step
        between two polls cannot distort the interval. ``read_mono`` is the box's
        own monotonic stamp of when it read the counters (``rails_m``). When this
        sample and the previous one both carry a stamp, and it moved forward, the
        rate uses the interval between the two stamps, so a reading that waited in
        the driver's cache is timed by when it was read. Otherwise it uses this
        poller's clock. The box's wall-clock stamp (``rails_t``) never times a
        rate, because NTP can step it between two readings.

        A stamp equal to the previous one is the same reading, served again from
        the driver's cache: it keeps its rates and the baseline, so it reads
        neither 0 nor a burst afterwards. Once that reading is stale by the shared
        freshness rule, nobody has read the box since and the rate is unknown. A
        first sample and a counter that went back have no rate either."""
        rates: dict[str, dict[str, float | None]] = {}
        if not isinstance(rails, dict):
            return rates
        stamp = (float(read_mono) if isinstance(read_mono, (int, float)) and not isinstance(read_mono, bool)
                 and math.isfinite(read_mono) else None)
        for dev, c in rails.items():
            if not isinstance(dev, str) or not isinstance(c, dict):
                continue
            rx = c.get("rx_bytes")
            tx = c.get("tx_bytes")
            if (isinstance(rx, bool) or not isinstance(rx, (int, float)) or
                    not math.isfinite(rx) or isinstance(tx, bool) or
                    not isinstance(tx, (int, float)) or not math.isfinite(tx)):
                continue
            name = RAIL_ALIASES.get(dev, dev)
            prev = self._prev_rails.get((host, dev))
            before = prev.get("read_mono") if prev else None
            if prev and stamp is not None and stamp == before:
                from ..studio.presentation import freshness  # the command line imports this module at start

                fresh = freshness(prev["m"], mono, interval_s=self.interval) == "fresh"
                rates[name] = dict(prev["rates"]) if fresh else {"rx_gbs": None, "tx_gbs": None}
                continue
            rate: dict[str, float | None] = {"rx_gbs": None, "tx_gbs": None}
            if prev:
                span = stamp - before if stamp is not None and before is not None and stamp > before else None
                dt = max(1e-3, mono - prev["m"] if span is None else span)
                for key, moved in (("rx_gbs", rx - prev["rx"]), ("tx_gbs", tx - prev["tx"])):
                    gbs = moved / dt / 1e9
                    rate[key] = gbs if moved >= 0 and math.isfinite(gbs) else None
            rates[name] = rate
            self._prev_rails[(host, dev)] = {
                "m": mono, "read_mono": stamp, "rx": rx, "tx": tx, "rates": dict(rate)}
        return rates

    @staticmethod
    def unknown_tick(marker: str = "TelemetryMalformed") -> dict:
        """Return a complete UNKNOWN sample after an unusable refresh."""
        return {
            "t": time.time(),
            "driver_up": False,
            "loops": [],
            "comfy": None,
            "readiness": None,
            "render": {"active": False},
            "ledger": {},
            "hosts": {},
            "workers": {},
            "events": [],
            "telemetry_error": marker,
        }

    def tick(self) -> dict:
        try:
            return self._tick()
        except Exception as exc:
            # Telemetry is advisory. An unusable nested shape must publish a
            # fresh UNKNOWN tick instead of leaving an earlier READY tick live.
            return self.unknown_tick(type(exc).__name__)

    def _tick(self) -> dict:
        from .diagnostics_view import diagnostics_view

        # Wall clock for the tick stamp (shown and recorded), monotonic for
        # rail rate intervals.
        now = time.time()
        mono = time.monotonic()
        tele = self._driver_telemetry()
        hosts: dict = {}
        events: list = []
        render: dict = {"active": False}
        ledger: dict = {}
        comfy = None
        readiness = None
        workers_meta: dict = {}

        if tele:
            comfy = tele.get("comfy")
            readiness = tele.get("readiness")
            raw_render = tele.get("render")
            render = raw_render if isinstance(raw_render, dict) else render
            raw_ledger = tele.get("ledger")
            ledger = raw_ledger if isinstance(raw_ledger, dict) else {}
            raw_events = tele.get("events")
            events += [event for event in raw_events
                       if isinstance(event, dict)] if isinstance(raw_events, list) else []
            dh = tele.get("driver_host") or {}
            if not isinstance(dh, dict):
                dh = {}
            if dh.get("host"):
                hosts[dh["host"]] = {"stats": dh, "source": "driver"}
            raw_workers = tele.get("workers")
            for w in raw_workers if isinstance(raw_workers, list) else []:
                if not isinstance(w, dict):
                    continue
                hstats = w.get("host")
                if isinstance(hstats, dict) and hstats.get("host"):
                    hosts[hstats["host"]] = {"stats": hstats, "source": "worker"}
                    workers_meta[hstats["host"]] = {
                        "vram": w.get("vram"), "memory": w.get("memory"),
                        # A failed memory report keeps the bar unknown.
                        "memory_error": w.get("memory_error"),
                        "nccl": w.get("nccl"), "models": w.get("models"),
                    }
                w_events = w.get("events")
                events += [event for event in w_events
                           if isinstance(event, dict)] if isinstance(w_events, list) else []
        else:
            # No telemetry: read this host's stats directly.
            from ..telemetry import host_stats

            local = host_stats()
            hosts[local["host"]] = {"stats": local, "source": "local"}

        for name, entry in hosts.items():
            entry["rails"] = self._rail_rates(
                name, entry["stats"].get("rails"), mono, entry["stats"].get("rails_m"))

        return {
            "t": now,
            "driver_up": tele is not None,
            "diagnostics": diagnostics_view(tele),
            "loops": [
                {"addr": address, "up": self._loop_state(address, tele)}
                for address in self._loop_addresses(tele)
            ],
            "comfy": comfy,
            "readiness": readiness,
            "render": render,
            "ledger": ledger,
            "hosts": hosts,
            "workers": workers_meta,
            "events": sorted(events, key=event_time),
        }
