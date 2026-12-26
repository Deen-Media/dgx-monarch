"""Room for the classic stack build while the old resident is still live.

The store decides whether it can keep the base only after building the stack.
Even a later drop that returns the entire base cannot pay for these reads.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from .. import capacity_fit, mesh_safety
from ..gate_audit_evidence import measured_tag
from ..lora_file_sizes import known_file_bytes
from ..memory_amounts import refused_gap_gib
from ..refusal import RefusalClass, refusal
from . import capacity_quote, wall_remedy


def _read_bytes(stack: object, resolve: Callable[[str], str]) -> int | None:
    if not stack or not mesh_safety.gpu_is_integrated():
        return None
    return known_file_bytes(stack, resolve)


def _measurement(size: int, files: int, available: int) -> dict[str, Any]:
    required = files + capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
    return dict(capacity_fit.preflight_wall_measured(size, available, required, required <= available),
                stack_read_bytes=files)


def words(block: dict) -> str:
    short = ""
    if block.get("fits") is False:
        short = f", {refused_gap_gib(block['headroom_gib'])} GiB short"
    return (f"to read the LoRA stack before the swap, the Worker needs at least {block['required_gib']} GiB "
            f"for the files it could size and the host floor, with {block['mem_available_gib']} GiB available{short}")


READ_STOCK_KEY = "read_stock_v1"
_TROUBLESHOOTING = 93


def price(row: capacity_quote.RankPrice, stored: Any, stack: object,
          resolve: Callable[[str], str]) -> capacity_quote.RankPrice:
    """Take the larger window. The usual quote has already deducted earlier slots."""
    # store_fsdp.ensure rejects managed LoRA before the store sees it.
    if (row.would_load != capacity_quote.WOULD_LOAD_SWAP or row.use_slab
            or row.rung == capacity_quote.RUNG_COMFY_MANAGED or not row.priced
            or getattr(stored, "base_baked", False)):
        return row
    files = _read_bytes(stack, resolve)
    if not files:
        return row
    block = row.measured or {}
    available = block.get("mem_available_bytes")
    if available is None:
        return row
    read = _measurement(row.checkpoint_bytes, files, available)
    if read["required_bytes"] <= block.get("required_bytes", 0):
        return row
    if "cast_bytes" in block:  # A clear must place the cast copy even when reads set the current price.
        read["cast_bytes"] = block["cast_bytes"]
    if block.get("probe") == capacity_fit.PROBE_STOCK_LOAD_FIT:
        read[READ_STOCK_KEY] = dict(block)
    verdict = row.verdict if read["fits"] else capacity_quote.VERDICT_REFUSE
    return replace(row, verdict=verdict, measured=read, reason=words(read))


def admit(unet_name: str, stack: object) -> None:
    """Check again immediately before the build, including on one rank."""
    from .model_store import resolve_model_path

    files = _read_bytes(stack, lambda name: resolve_model_path("loras", name))
    if not files:
        return
    available = mesh_safety.mem_available_bytes()
    if available is None or files + capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES <= available:
        return
    try:
        size = os.path.getsize(resolve_model_path("diffusion_models", unet_name))
    except (OSError, ValueError, TypeError):
        size = None
    read = _measurement(size or 0, files, available)
    evidence = "\n" + measured_tag(read) if size is not None else ""
    raise mesh_safety.StockLoadCapacityError(refusal(
        RefusalClass.CAPACITY,
        f"cannot change {unet_name}: {words(read)}. What would fit: {wall_remedy.stack_read(read)}.",
        guard="stock_load_preflight", waivable=False, troubleshooting=_TROUBLESHOOTING) + evidence)
