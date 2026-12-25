"""What one Worker-assisted VAE decode says about itself (stdlib leaf).

Every decode the route sees logs one INFO line on the driver: split over how
many ranks and how many units each took, or not split and why. A rank that
failed, declined or timed out adds one WARNING with the first cause; its units
were decoded here, so the image is the reference either way. The last record
is published in the telemetry route's render block (``vae_decode``), where
``dgxm doctor`` reads it, and as one ``vae_decode`` event in the event ring. A
decode that a cancel or an error ended says so in its line and its event, and
the last record stays the decode before it.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from . import driver_exit
from .log import get_logger

log = get_logger("dgx_monarch.vae_decode")


@dataclass
class DecodeRecord:
    """One decode call, as the log line and telemetry report it."""

    family: str
    entry: str
    split: bool = False
    reason: str = ""
    units: int = 0
    local: int = 0
    remote: dict[int, int] = field(default_factory=dict)
    fallback: int = 0
    failures: list[str] = field(default_factory=list)
    seconds: float = 0.0
    budget_waits: int = 0
    peak_reply_bytes: int = 0
    stopped: str = ""  # the exception that ended the decode, by class name
    # What the test piece took (vae_decode_piece.py), on the "driver" and for each rank with its transfer and
    # code check, without loading the VAE.
    piece_seconds: dict[str, float] = field(default_factory=dict)

    @property
    def ranks(self) -> int:
        """Ranks that decoded at least one unit, this driver included."""
        return (1 if self.local else 0) + sum(1 for count in self.remote.values() if count)

    def absorb(self, stats: Any) -> set[int]:
        """Add one unit board's counts (vae_decode_schedule.BoardStats); the ranks that failed on it."""
        self.units += stats.units
        self.local += stats.local
        self.fallback += stats.fallback
        self.budget_waits += stats.budget_waits
        self.peak_reply_bytes = max(self.peak_reply_bytes, stats.peak_bytes)
        for rank, count in stats.remote.items():
            self.remote[rank] = self.remote.get(rank, 0) + count
        self.failures.extend(f"rank {failure.rank}: {failure.cause}" for failure in stats.failures)
        return {failure.rank for failure in stats.failures}

    def disown(self, stats: Any, cause: str) -> None:
        """This driver decodes the units of an absorbed board itself after all, so no rank's is in the image."""
        for rank, count in stats.remote.items():
            self.remote[rank] -= count
            self.local, self.fallback = self.local + count, self.fallback + count
        self.failures.insert(0, cause)

    def as_dict(self) -> dict[str, Any]:
        return {"t": time.time(), "family": self.family, "entry": self.entry, "split": self.split,
                "reason": self.reason, "ranks": self.ranks, "units": self.units, "local": self.local,
                "remote": {str(rank): count for rank, count in sorted(self.remote.items())},
                "fallback": self.fallback, "failures": list(self.failures[:4]),
                "seconds": round(self.seconds, 2), "budget_waits": self.budget_waits,
                "peak_reply_gib": round(self.peak_reply_bytes / (1 << 30), 2),
                "piece_seconds": {who: round(took, 3) for who, took in sorted(self.piece_seconds.items())},
                **({"stopped": self.stopped} if self.stopped else {})}


_NODES = {"decode": "VAE Decode", "decode_tiled": "VAE Decode (Tiled)"}


def _took(what: str, seconds: dict[str, float]) -> str:
    """``; <what> 0.50 s here, 0.61 s on rank 1``, or nothing while no rank was asked."""
    ranks = sorted((rank, took) for rank, took in seconds.items() if rank != "driver")
    if not ranks:
        return ""
    return f"; {what} " + ", ".join([f"{seconds.get('driver', 0.0):.2f} s here",
                                     *(f"{took:.2f} s on rank {rank}" for rank, took in ranks)])


def _checks(record: DecodeRecord) -> str:
    return _took("test piece", record.piece_seconds)


def info_line(record: DecodeRecord) -> str:
    """The one INFO line a decode logs."""
    node = _NODES.get(record.entry, record.entry)
    if record.stopped:
        taken = record.local + sum(record.remote.values())
        return (f"VAE decode stopped before it finished ({record.family or 'unknown'}, {node}): {record.stopped}, "
                f"with {taken} of {record.units} units taken")
    if not record.split:
        return f"VAE decode not split ({record.family or 'unknown'}, {node}): {record.reason}{_checks(record)}"
    shares = ", ".join(f"{count} on rank {rank}" for rank, count in sorted(record.remote.items()) if count)
    waits = (f"; ranks paused {record.budget_waits} times on the reply budget, "
             f"{record.peak_reply_bytes / (1 << 30):.2f} GiB held at most" if record.budget_waits else "")
    alone = f"; not every part was split: {record.reason}" if record.reason else ""
    return (f"VAE decode split over {record.ranks} ranks ({record.family}, {node}): "
            f"{record.units} units, {record.local} here, {shares}, {record.seconds:.1f} s{waits}"
            f"{_checks(record)}{alone}")


def warning_line(record: DecodeRecord) -> str | None:
    """The WARNING a decode logs when any rank fell back, else None."""
    if not record.failures:
        return None
    image = "" if record.stopped else ", so the image is the one-host decode"
    return (f"Worker-assisted VAE decode fell back to this driver for {record.fallback} of "
            f"{record.units} units{image}: {record.failures[0]}")


_LOCK = threading.Lock()
_LAST: dict[str, Any] | None = None  # process lifetime, one slot: the last decode the route saw


def publish(record: DecodeRecord) -> None:
    """Log the decode, keep it as the last one if it finished, and append one event.

    Once the driver is exiting nothing is logged: a decode under way then sends
    no further unit (driver_exit) and decodes the rest on this driver, which is
    the driver's exit and no Worker fault.
    """
    global _LAST
    if not driver_exit.exiting():
        log.info("%s", info_line(record))
        warning = warning_line(record)
        if warning is not None:
            log.warning("%s", warning)
    row = record.as_dict()
    if not record.stopped:
        with _LOCK:
            _LAST = row
    try:
        from . import telemetry

        telemetry.emit("vae_decode", **{key: value for key, value in row.items() if key != "t"})
    except Exception:
        pass


def last() -> dict[str, Any] | None:
    with _LOCK:
        return None if _LAST is None else dict(_LAST)


def with_vae_decode(render: object) -> object:
    """Attach the last decode to a render snapshot in place, and return it."""
    row = last()
    if isinstance(render, dict) and row is not None:
        render["vae_decode"] = row
    return render
