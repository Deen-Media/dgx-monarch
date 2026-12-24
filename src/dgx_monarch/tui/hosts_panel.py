"""The memory panel of ``dgxm top``: one stacked bar and its legend per box."""
from __future__ import annotations

from collections.abc import Iterable

from rich.text import Text

from ..studio.presentation import available_memory_status, format_metric
from .braille import segmented_bar
from .presentation import breakdown_slab, gpu_summary, known_number

_TAIL = 4  # a factory name carries its unique tag in its last four characters
_MIN_BAR_CELLS = 8


def host_labels(hosts: Iterable[str]) -> dict[str, str]:
    """Each box's row label: the last four characters of its name, or every name in
    full when two of them end alike. All labels are equally long."""
    names = list(hosts)
    unique = len({name[-_TAIL:] for name in names}) == len(names)
    labels = {name: name[-_TAIL:] if unique else name for name in names}
    room = 1 + max([_TAIL, *map(len, labels.values())])
    return {name: label.rjust(room) for name, label in labels.items()}


def hosts_text(tick: dict | None, pal: dict, width: int) -> Text:
    """Draw every box's memory bar with the palette ``pal``.

    ``width`` is the bar's cells beside a four-character label; a longer label
    takes its extra cells from the bar, so the row still fits the panel.
    """
    if not tick or not tick.get("hosts"):
        return Text("no host telemetry yet", style="dim")
    out = Text()
    labels = host_labels(tick["hosts"])
    longer = max(map(len, labels.values())) - (_TAIL + 1)
    if longer:
        width = max(_MIN_BAR_CELLS, width - longer)
    for i, (host, entry) in enumerate(sorted(tick["hosts"].items())):
        stats = entry["stats"]
        mem = stats.get("mem_gib", {})
        # Five used categories sum to MemTotal - MemAvailable.
        # Reclaimable cache and the uncolored free remainder split
        # MemAvailable, so colored segments + background = MemTotal.
        total = mem.get("MemTotal")
        if not known_number(total) or total <= 0 or not known_number(mem.get("MemAvailable")):
            if i:
                out.append("\n")
            out.append(f"{labels[host]} memory unknown", style=pal["bad"])
            continue
        avail = mem["MemAvailable"]
        anon = mem.get("AnonPages") or 0
        cache = (mem.get("Cached") or 0) + (mem.get("Buffers") or 0)
        # None when no Worker reports this host (driver-only or local).
        wmeta = tick.get("workers", {}).get(host)
        slab_gib = breakdown_slab(stats, wmeta)
        if slab_gib is None:
            if i:
                out.append("\n")
            out.append(f"{labels[host]} total {format_metric(total, 'GiB')} "
                       f"avail {format_metric(avail, 'GiB')} · memory breakdown unknown", style="dim")
            if stats.get("gpu"):
                out.append("\n      " + gpu_summary(stats), style="dim")
            continue
        # GB10: CUDA allocations are driver-owned pages outside
        # AnonPages; the nvidia-smi per-process sum is models+CUDA.
        # Capping each later segment by the used memory left absorbs
        # any CUDA mapping AnonPages also counts.
        used = max(0.0, total - avail)
        gpu_mem = min(stats.get("gpu_proc_gib") or 0, used)
        # The zero-copy weight slab keeps model bytes in Shmem
        # (memfd), which neither the nvidia-smi per-process sum nor
        # AnonPages counts; without this segment a slab-resident
        # model shows as "other". Worker telemetry gives its size,
        # capped by Shmem and by the used memory left.
        wmem = (wmeta or {}).get("memory") or {}
        slab = min(slab_gib,
                   mem.get("Shmem") or 0,
                   max(0.0, used - gpu_mem))
        # The retained allocator pool is part of AnonPages and
        # outlives a model unload. While it is unknown, the anonymous
        # segment holds it.
        pool_gib = stats.get("pool_gib")
        pool_known = known_number(pool_gib)
        pool = min(pool_gib if pool_known else 0, anon,
                   used - gpu_mem - slab)
        anon_seg = min(anon - pool, used - gpu_mem - slab - pool)
        other = used - gpu_mem - slab - pool - anon_seg
        memfree = mem.get("MemFree")
        reclaim = (max(0.0, avail - memfree) if memfree is not None
                   else min(avail, max(0.0, cache - (mem.get("Shmem") or 0))))
        if i:
            out.append("\n")
        out.append(f"{labels[host]} ", style=f"bold {pal['accent']}")
        out.append("[")
        for span, style_key in segmented_bar(
                [(gpu_mem, pal["model"]), (slab, pal["slab"]),
                 (pool, pal["pool"]), (anon_seg, pal["anon"]),
                 (other, pal["other"]), (reclaim, pal["cache"])], total, width):
            out.append(span, style=style_key)
        out.append("] ")
        out.append(f"used {used:5.1f}/{total:.1f} GiB  avail {format_metric(avail, 'GiB')}",
                   style=pal["good"] if available_memory_status(avail) == "ready" else pal["warn"])
        gpu = stats.get("gpu", {})
        if gpu:
            out.append("\n      " + gpu_summary(stats), style="dim")
        mm = wmem
        fails = mm.get("swap_verify_failures")
        # A Worker that holds no model sends neither field, and counted no failure.
        if fails is not None or mm.get("lora_mode") is not None:
            out.append("\n      ")
            out.append(f"{mm.get('lora_mode', '?')} ", style=pal["accent"])
            fb = mm.get("unbake_file_backed_gib")
            if fb is not None:
                out.append(f"unbake {fb} GiB file-backed  ", style="dim")
            out.append(f"verify✓ fails {'unknown' if fails is None else fails}",
                       style="dim" if fails is None else pal["good"] if not fails else f"bold {pal['bad']}")
        out.append("\n      ", style="dim")
        out.append("█", style=pal["model"])
        out.append(f" gpu {gpu_mem:.1f} GiB (models+CUDA)  ", style="dim")
        if slab:
            out.append("█", style=pal["slab"])
            out.append(f" slab {slab:.1f} GiB (model, zero-copy)  ", style="dim")
        out.append("█", style=pal["pool"])
        out.append(f" pool {pool:.1f} GiB (retained)  " if pool_known else " pool unknown  ", style="dim")
        out.append("█", style=pal["anon"])
        out.append(f" anon {anon_seg:.1f} GiB{'' if pool_known else ' (with any pool)'}  ", style="dim")
        out.append("█", style=pal["other"])
        out.append(f" other {other:.1f} GiB  ", style="dim")
        out.append("█", style=pal["cache"])
        out.append(f" cache {reclaim:.1f} GiB reclaimable  ", style="dim")
        out.append(f"free {max(0.0, avail - reclaim):.1f} GiB", style="dim")
    return out
