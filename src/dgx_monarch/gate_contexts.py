"""Name the capability context a gate verdict was read in, so two contexts never read as one row.

The gate ledger keeps a verdict per combination AND capability context: the
topology preset, the resolved topology, the residency settings, the Fleet
per-rank path. A view that keeps only the newest row per combination shows one
context's row as if it were the other's (on the pair a uly2 ceremony's
RETESTING row read as the auto render's state). ``latest_by_context`` keeps
the newest row per combination and context, and ``context_label`` names a
context in a few words. Standard library only, except ``ledger_summary``, which
reads the audit vocabulary when called.
"""
from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

_SLAB = {True: "on", False: "off", "auto": "auto"}


def contexts_of(entry: dict[str, Any]) -> list[str | None]:
    """The contexts one row speaks for: a RETESTING row's list, else its own (None if unscoped)."""
    if entry.get("verdict") == "RETESTING":
        blocked = entry.get("blocked_contexts")
        return [value for value in blocked if isinstance(value, str)] if isinstance(blocked, list) else []
    context = entry.get("capability_context")
    return [context if isinstance(context, str) else None]


def latest_by_context(entries: Iterable[dict[str, Any]]) -> dict[tuple[Any, str | None], dict]:
    """The newest row for each (combination, context), oldest first."""
    latest: dict[tuple[Any, str | None], dict] = {}
    for entry in entries:
        for context in contexts_of(entry):
            key = (entry.get("key"), context)
            latest.pop(key, None)
            latest[key] = entry
    return latest


def ledger_summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """The panel's gate summary: verdict counts and the newest rows, per combination and context.

    Audit rows (waivers, capacity certificates) are evidence, never verdicts:
    counting them would show WAIVER as a gate verdict in the panel, and `dgxm
    top` reads the same field, so they count apart.
    """
    from .gate_audit_vocab import audit_rows, trust_rows

    latest = [{**entry, "context": context_label(context)} for (_key, context), entry
              in latest_by_context(trust_rows(entries)).items()]
    counts: dict[str, int] = {}
    for entry in latest:
        counts[entry.get("verdict", "?")] = counts.get(entry.get("verdict", "?"), 0) + 1
    waivers = {entry.get("key"): entry for entry in audit_rows(entries)}
    return {"combinations": counts, "waivers": len(waivers),
            "latest": sorted(latest, key=lambda entry: entry.get("time", ""))[-8:]}


def _resolved_topology_text(raw: Any) -> str:
    """Format a capability context's ``resolved_topology`` for display, or ""."""
    if isinstance(raw, str):
        return raw.strip()
    if not isinstance(raw, dict):
        return ""
    keys = ("ulysses", "ring", "cfg", "dp", "fsdp")
    if any(key not in raw for key in keys):
        return ""
    parts: list[str] = []
    for key, prefix in (("ulysses", "uly"), ("ring", "ring"), ("cfg", "cfg"), ("dp", "dp")):
        val = raw[key]
        if type(val) is not int or val < 1:
            return ""
        if val > 1:
            parts.append(f"{prefix}{val}")
    fsdp = raw["fsdp"]
    if type(fsdp) is not bool:
        return ""
    if fsdp:
        parts.append("fsdp")
    return "+".join(parts) if parts else "single"


def context_label(context: str | dict[str, Any] | None) -> str:
    """A few words for one context, as a ledger row stores it or as built: its
    preset (or Fleet) and its residency settings."""
    if context is None:
        return "no context (an older row)"
    try:
        value = context if isinstance(context, dict) else json.loads(context)
    except (TypeError, ValueError):
        return "an unreadable context"
    if not isinstance(value, dict):
        return "an unreadable context"
    raw = value.get("worker_args")
    worker_args: dict[str, Any] = raw if isinstance(raw, dict) else {}
    if value.get("capability"):
        where = "Fleet"
    else:
        preset = value.get("topology_preset", "?")
        where = f"topology {preset}"
        if preset == "auto":
            resolved = _resolved_topology_text(value.get("resolved_topology"))
            if resolved:
                where = f"{where} ({resolved})"
    if value.get("proof_scope"):
        where += " (FSDP clean reload)"
    slab, rss = (_SLAB.get(value, "auto") if isinstance(value, (bool, str)) else "auto"
                 for value in (worker_args.get("slab_weights", "auto"),
                               worker_args.get("lora_low_rss", "auto")))
    managed = ", comfy-managed" if worker_args.get("comfy_managed") is True else ""
    return f"{where}, slab {slab}, low-RSS {rss}{managed}"
