"""What the machine says about itself: memory, drive, swapping and versions. Each call reads it anew."""
from __future__ import annotations

import os
import platform
import resource
import shutil
from pathlib import Path
from typing import NamedTuple

import torch

GIB = 1024**3
_DRIVER = Path("/sys/module/nvidia/version")


class Swapped(NamedTuple):
    """Bytes that the whole machine has moved from and to its swap space since it was started."""

    into_memory: int
    out_of_memory: int


def memory() -> tuple[int, int]:
    """Return the memory that new work can have without swapping, and the whole memory."""
    rows = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available, whole = (int(rows[name].split()[0]) * 1024 for name in ("MemAvailable", "MemTotal"))
    return available, whole


def swapped() -> Swapped:
    """Read both counters. Swapping of any program counts, so a number above 0 says that memory was short."""
    rows = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    page = os.sysconf("SC_PAGE_SIZE")
    return Swapped(int(rows["pswpin"]) * page, int(rows["pswpout"]) * page)


def read_from_drive() -> int:
    """Return the bytes that this process had read from a drive. What was still in memory does not count."""
    rows = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    return int(rows["read_bytes"])


def most_resident() -> int:
    """Return the most main memory that this process ever had. Memory of the GPU may not be in it."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def free_on_drive(folder: Path) -> int:
    """Return the free bytes on the drive that holds ``folder``, which need not exist yet."""
    while not folder.exists():
        folder = folder.parent
    return shutil.disk_usage(folder).free


def gpu_held(device: torch.device) -> int:
    """Return what this process has reserved on the GPU and does not use: a later part of the job gets it first."""
    if device.type != "cuda":
        return 0
    return torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def gpu_used(device: torch.device) -> bool:
    """Whether this process has ever held something on the GPU. Asking for the GPU's name opens it and is no use of it."""
    return device.type == "cuda" and torch.cuda.memory_stats(device).get("allocation.all.allocated", 0) > 0


def versions(device: torch.device) -> dict[str, str]:
    """Return every version that can change a byte of the result."""
    found = {"python": platform.python_version(), "torch": str(torch.__version__), "machine": platform.machine()}
    if device.type == "cuda":
        found |= {"cuda": str(torch.version.cuda), "gpu": torch.cuda.get_device_name(device)}
        if _DRIVER.exists():
            found["driver"] = _DRIVER.read_text().strip()
    return found
