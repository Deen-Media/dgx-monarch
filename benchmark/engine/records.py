"""One JSON file per result, with every sample and the state of the machine while it was taken.

A record names the host by its role only and holds no path, address or user name.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import machine

# Raise this when the same name and settings can give other bytes or a field changes its meaning.
# 2: turned INT8 uses the sign table "regular" and no longer "sylvester", and ``clock_cap`` was added.
# 3: the streams are mixed in the form "softmax-rounds" and no longer "rounds", and A3 and A13 name their stream recipe.
# 4: the rounds after a softmax begin with a largest share of 1, as in the network; the last digits of the tables differ.
RECORD_VERSION = 4
BUSY_LOAD = 90.0  # percent; from here on the GPU had work all the time
HELD_BACK_W = 60.0  # a busy GPU that takes less than this is held back: by heat, by its supply or by a fault


def write(out: Path, name: str, role: str, settings: dict[str, Any], samples: Any, summary: dict[str, Any],
          warm_up: dict[str, Any] | None, machine_samples: list[dict[str, Any]] | None, started: float) -> Path:
    """Write one record under a name that sorts by time. A half-written file never gets that name."""
    moment = time.time_ns()  # one reading: seconds and fraction from two would not sort across a full second
    ended = moment / 10**9
    data = {
        "record_version": RECORD_VERSION, "name": name, "role": role, "started": _utc(started), "ended": _utc(ended),
        "seconds": ended - started, "versions": machine.versions(), "git": machine.git_state(),
        "clock_cap": machine.clock_rule().as_dict(),
        "settings": {key: _plain(value) for key, value in settings.items()}, "summary": summary,
        "warm_up": warm_up, "samples": samples, "machine": machine_samples,
        "memory_at_the_end": machine.memory(),
    }
    path = out / f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime(moment // 10**9))}-{moment % 10**9:09d}-{name}-{role}.json"
    partial = path.with_suffix(".partial")
    try:
        with open(partial, "x", encoding="utf-8") as file:
            json.dump(data, file, indent=1, sort_keys=True)
            file.flush()
            os.fsync(file.fileno())
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return path


def _utc(moment: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(moment))


def _plain(value: Any) -> Any:
    """A path is private, so only its last part goes into a record."""
    return value.name if isinstance(value, Path) else value


def settings_of(args: Any) -> dict[str, Any]:
    """Return a script's arguments as settings, without those that are private or say nothing."""
    hidden = ("out", "under_watch", "check_only", "address", "port", "role", "lock")
    return {name: value for name, value in sorted(vars(args).items()) if name not in hidden}


def read_log(log: Path) -> list[dict[str, Any]]:
    """Return the watcher's samples; a line cut off in the middle is left out."""
    rows = []
    try:
        lines = log.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def machine_between(log: Path, started: float, ended: float) -> list[dict[str, Any]]:
    """Return the watcher's samples taken between two moments of ``time.time``."""
    return [row for row in read_log(log) if started <= row["t"] <= ended]


def power_while_busy(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Say from the watcher's samples whether the GPU was busy and still got little power.

    ``held_back`` is true or false, or None where nobody can tell: the driver gave no power, or the GPU was never busy.
    It goes by the median, as the time of a step does, so it stays false for a run that was held back for less than half of
    its time. ``samples_under_the_limit`` tells of that.
    """
    busy = [row for row in rows if (row.get("gpu_load") or 0.0) >= BUSY_LOAD]
    watts = [row["gpu_w"] for row in busy if row.get("gpu_w") is not None]
    median = statistics.median(watts) if watts else None
    return {"busy_samples": len(busy), "median_busy_w": median,
            "samples_under_the_limit": sum(value < HELD_BACK_W for value in watts),
            "held_back": None if median is None else median < HELD_BACK_W}


def spread(values: Sequence[float]) -> dict[str, float]:
    """Return count, median, worst and best of numbers for which smaller is better."""
    return {"count": len(values), "median": statistics.median(values), "worst": max(values), "best": min(values)}
