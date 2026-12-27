"""The /proc scan behind the retained allocator pool figure in host telemetry (telemetry.py).

Stdlib only and stateless: the 10 s cache and the scan budget stay with the caller.
"""
from __future__ import annotations

import os
import subprocess
import time

# How long the last figure stands in for scans that run out of time.
KEEP_S = 60.0

# A smaller mapping is not counted.
_LEAST_KB = 4 * 1024 * 1024


def recent_figure(cache: dict, now: float) -> float | None:
    """The cached figure in GiB, or None when there is none or it was read more than ``KEEP_S`` before ``now``."""
    return cache["gib"] if now - cache["read"] <= KEEP_S else None


def process_owner(pid: str) -> int:
    """The user id that owns ``/proc/<pid>``: the one the process runs under, also where its files are root's."""
    return os.stat(f"/proc/{pid}").st_uid


def scan_retained_pool_kb(deadline: float) -> int | None:
    """Sum the anonymous mappings of 4 GiB or more in this account's CUDA processes, in KiB.

    A mapping counts without its ``LazyFree`` pages: the process has given them
    back, and they stay in ``Rss`` until the kernel needs them.

    None when nvidia-smi fails. TimeoutError when the ``time.monotonic()``
    deadline passes: for this file the kernel walks every page the process maps,
    so the time grows with its memory. An unreadable process of this account
    raises. Another account's process is left out before its memory map is
    opened, also where the caller may read it, as root may: its pool is not one
    that this account can return. Where the kernel refuses the map, one such
    process, a server in a root container for example, would otherwise fail every
    scan for as long as it runs.
    """
    proc = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=3)
    if getattr(proc, "returncode", 0) != 0:
        return None
    total_kb = 0
    for pid in sorted({p.strip().rstrip(",") for p in proc.stdout.split()}):
        if time.monotonic() >= deadline:
            raise TimeoutError("the pool scan ran out of time")
        if not pid.isdigit():
            continue
        if process_owner(pid) != os.geteuid():
            continue
        anon, held = False, 0
        with open(f"/proc/{pid}/smaps") as fh:
            for line in fh:
                if time.monotonic() >= deadline:
                    raise TimeoutError("the pool scan ran out of time")
                if line[0].isdigit() or line[0] in "abcdef":
                    total_kb += held if held >= _LEAST_KB else 0
                    anon = line.rstrip("\n").endswith(" 0") or line.split()[-1] == "0"
                    held = 0
                elif line.startswith("Rss:") and anon:
                    held = int(line.split()[1])
                elif line.startswith("LazyFree:") and anon:
                    held -= int(line.split()[1])
        total_kb += held if held >= _LEAST_KB else 0
    return total_kb
