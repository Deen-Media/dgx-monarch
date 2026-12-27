"""What an actor exit would return beyond its residents, for the old-model card.

An in-process unload of a stock resident returns its GPU copy, about the file
size, but not the host-side arena the actor kept from earlier loads; an actor
exit returns both (measured 2026-11-04 on torch 2.12.0, docs/DESIGN.md section
5.9; with the purge delay at 0, cli/worker_process_env, a free on the thread
that allocated returns at once and the arena is mostly what other threads'
frees kept). The arena
is this process's anonymous memory now, less what it held at its first load,
before any weight was placed: this box's own floor for a fresh actor, which the
fresh actor a clear brings up pays again. Pages that the actor has given back
but the kernel has not taken yet (``LazyFree``) are left out: the process still
counts them, but MemAvailable has them already, so an exit would not add them.

The three advisory quote fields live here too. Older Workers may omit them.
When present, a resident name also identifies the copy a price reuses or
credits. A malformed name cannot stand in for a missing reading.

Reads ``/proc/self/status`` and ``/proc/self/smaps_rollup``: no torch, no CUDA,
no lock beyond its own.
"""
from __future__ import annotations

import threading
from typing import Any

STATUS_PATH = "/proc/self/status"
ROLLUP_PATH = "/proc/self/smaps_rollup"
_KIB = 1024
# What a fresh actor takes back on its first load (lazy imports, kernel
# caches); old_model.CLEAR_MARGIN_BYTES is the driver's copy of this figure.
RESET_MARGIN_BYTES = 2 << 30

ADVISORY_ROW_KEYS: frozenset[str] = frozenset({
    "resident_names", "resident_bytes", "arena_bytes",
})

# Process lifetime, written once: the first load's reading, or None when that
# reading failed. A later load never replaces it, because a later reading
# already holds weights and would hide the arena it should measure.
_FRESH: dict[str, int | None] = {}
_LOCK = threading.Lock()


def _row(path: str, name: str) -> int | None:
    """The row ``name`` of a /proc file in bytes, or None."""
    try:
        with open(path) as handle:
            for line in handle:
                if line.startswith(name + ":"):
                    return int(line.split()[1]) * _KIB
    except (OSError, ValueError, IndexError):
        return None
    return None


def anonymous_bytes(path: str = STATUS_PATH) -> int | None:
    """This process's anonymous resident memory (``RssAnon``), or None."""
    return _row(path, "RssAnon")


def lazily_freed_bytes(path: str = ROLLUP_PATH) -> int | None:
    """The part of ``RssAnon`` that this process gave back and the kernel has not taken yet, or None."""
    return _row(path, "LazyFree")


def note_first_load(path: str = STATUS_PATH) -> None:
    """Take the fresh floor once, before this process places its first weight."""
    with _LOCK:
        if "floor" not in _FRESH:
            _FRESH["floor"] = anonymous_bytes(path)


def _above_floor(path: str = STATUS_PATH) -> int:
    """Anonymous memory above the fresh floor, or 0 when a reading is missing."""
    with _LOCK:
        floor = _FRESH.get("floor")
    now = None if floor is None else anonymous_bytes(path)
    return 0 if floor is None or now is None else max(now - floor, 0)


def arena_bytes(path: str = STATUS_PATH, rollup: str = ROLLUP_PATH) -> int:
    """Anonymous memory above the fresh floor that a reset would give back, or 0 when a reading is missing."""
    held = _above_floor(path)
    freed = lazily_freed_bytes(rollup) if held else None
    return 0 if freed is None else max(held - freed, 0)


def arena_alone_bytes() -> int:
    """``arena_bytes`` for a price where a clear gives back nothing beside it, or 0 when it is within the margin.

    A clear must beat the margin, so with one rank on the box such an arena
    decides nothing. ``old_model`` adds the arenas of ranks that share a box, so
    two of them may miss an offer. The rollup is then not read: for it the kernel
    walks every page that the process maps, a slab's too, so the time grows with
    its memory.
    """
    return 0 if 0 < _above_floor() <= RESET_MARGIN_BYTES else arena_bytes()


def ladder_clause(required: int, available: int | None) -> str:
    """The Worker ladder's sentence about memory an earlier load left here.

    The ladder prices after its own in-process drop, so the old model is gone
    by then and only its arena stays (a Fleet job and a one-GPU fleet meet
    this; neither asks the cross-rank agreement). When a reset would give back
    more than the shortfall, say so and name the reset; otherwise say nothing.
    """
    if available is None:
        return ""
    short = max(int(required) - int(available), 0)
    arena = arena_bytes()
    if short <= 0 or short + RESET_MARGIN_BYTES >= arena:
        return ""
    return (f" This Worker still holds about {arena / (1 << 30):.1f} GiB that a model "
            "loaded earlier left behind, and a reset gives it back: click Reset attached "
            "mesh in the DGX Monarch panel, then queue the render again.")


def block_clause(block: Any) -> str:
    """``ladder_clause`` from a quote block's own figures, or nothing."""
    try:
        return ladder_clause(int(block["required_bytes"]), block.get("mem_available_bytes"))
    except (KeyError, TypeError, ValueError, AttributeError):
        return ""


def forget() -> None:
    """Drop the floor (tests)."""
    with _LOCK:
        _FRESH.clear()


def valid_identity(row: dict, slot: str) -> bool:
    """A legacy omission or a snapshot race (None) is a legitimate unknown."""
    names = row.get("resident_names", {})
    if not isinstance(names, dict):
        return False
    name = names.get(slot)
    return name is None or (isinstance(name, str) and bool(name))


def _names(value: Any) -> dict[str, str | None]:
    if not isinstance(value, dict):
        return {"cond": None, "uncond": None}
    return {str(slot): (name if isinstance(name, str) and name else None)
            for slot, name in value.items()}


def _sizes(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    return {str(slot): size for slot, size in value.items()
            if isinstance(size, int) and not isinstance(size, bool) and size >= 0}


def copy_measured(block: Any) -> Any:
    """Detach a measured block and any nested read-stock copy on wire edges."""
    if not isinstance(block, dict):
        return block
    copied = dict(block)
    child = copied.get("read_stock_v1")
    if isinstance(child, dict):
        copied["read_stock_v1"] = dict(child)
    return copied


def advisory_fields(row: dict[str, Any]) -> dict[str, Any]:
    """The advisory half of a wire row, with "unknown" for whatever is absent."""
    arena = row.get("arena_bytes", 0)
    return {
        "resident_names": _names(row.get("resident_names")),
        "resident_bytes": _sizes(row.get("resident_bytes")),
        "arena_bytes": (arena if isinstance(arena, int) and not isinstance(arena, bool)
                        and arena >= 0 else 0),
    }
