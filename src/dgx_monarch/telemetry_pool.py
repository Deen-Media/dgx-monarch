"""The /proc scan behind the retained allocator pool figure in host telemetry (telemetry.py).

Stdlib only and stateless: the 10 s cache and the scan budget stay with the caller.
"""
from __future__ import annotations

import os
import subprocess
import time


def process_owner(pid: str) -> int:
    """The user id that owns ``/proc/<pid>``."""
    return os.stat(f"/proc/{pid}").st_uid


def scan_retained_pool_kb(deadline: float) -> int | None:
    """Sum the anonymous mappings of 4 GiB or more in this account's CUDA processes, in KiB.

    None when nvidia-smi fails or the ``time.monotonic()`` deadline passes; an
    unreadable process of this account raises. Another account's process whose
    memory map the kernel refuses is left out: its pool is not one that this
    account can return, and one such process, a server in a root container for
    example, would otherwise fail every scan for as long as it runs.
    """
    proc = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=3)
    if getattr(proc, "returncode", 0) != 0:
        return None
    total_kb = 0
    for pid in sorted({p.strip().rstrip(",") for p in proc.stdout.split()}):
        if time.monotonic() >= deadline:
            return None
        if not pid.isdigit():
            continue
        anon = False
        try:
            with open(f"/proc/{pid}/smaps") as fh:
                for line in fh:
                    if time.monotonic() >= deadline:
                        return None
                    if line[0].isdigit() or line[0] in "abcdef":
                        anon = line.rstrip("\n").endswith(" 0") or line.split()[-1] == "0"
                    elif line.startswith("Rss:") and anon:
                        kb = int(line.split()[1])
                        if kb >= 4 * 1024 * 1024:
                            total_kb += kb
        except PermissionError:
            if process_owner(pid) == os.geteuid():
                raise
    return total_kb
