"""Price a LoRA change the Worker makes in the weights a slab or a shard already holds.

With ``lora_low_rss`` on, a stack change on the base a slot holds restores and
bakes one key at a time in that resident's own memory
(``actor/store_bake.lazy_swap_transition``, and ``actor/fsdp_lora.lazy_swap``
for a shard). Nothing is loaded again and at most the key in hand has a second
copy, so the change needs the new stack's own files, the working room of one
key and the floor. The fleet's quote used to ask for the whole load beside the
resident, which a model of about half the box can never pass.

A stock resident of the same base has its own credit
(``capacity_lora_bake.credit_hot_swap``). The Worker's own ladder passes no
store snapshot, so a change that falls back to a fresh load is priced whole
there, after the drop. Both figures ride the row's block: ``in_place_bytes``,
what the verdict was taken on beside the floor, and ``fresh_required_bytes``,
what a cleared box would need (``old_model``).
"""
from __future__ import annotations

from typing import Any

from . import capacity_fit, capacity_lora_bake
from .capacity_classic_bake import in_place_bake_bytes
from .memory_amounts import refused_gap_gib

IN_PLACE = "in_place_bytes"
FRESH = "fresh_required_bytes"
KEYS = frozenset({IN_PLACE, FRESH})

# The rungs that load slab (``actor/capacity_quote.RUNGS``), any of which a held slab can carry.
_SLAB_RUNGS = ("explicit", "vouched_auto", "consented_rescue")
# Every key of these kinds bakes back into the bytes its slab region has. Another
# kind pads its payload, and a stack that then misses its region is sent to a
# fresh load after the slab is dropped (``actor/store_slab_settle.slab_misfits``).
_KEEPS_ITS_REGION = frozenset({"bf16", "fp16", "fp32", "fp8", "int8"})


def least_bytes(size: int, sharded: bool) -> int:
    """What a change needs beside the floor before its stack's files are counted.

    The measured in-place bake (``capacity_classic_bake``), and on a shard no
    less than the share of the file the shard build streams one block through:
    each rank bakes the whole weight and keeps its slice of it.
    """
    fixed = in_place_bake_bytes(0)
    return max(fixed, int(size * capacity_fit.FSDP_STREAM_TRANSIENT_FRACTION)) if sharded else fixed


def change_bytes(size: int, held: Any, request_key: str, context: dict, stack: tuple[Any, Any], *,
                 lora_low_rss: bool, sharded: bool) -> int | None:
    """What this change needs beside the floor, or None when the store would load the file.

    ``held`` is the slot's snapshot entry. ``swaps_in_place`` is the store's own
    answer (``actor/store_hot_swap.swaps_in_place``), withdrawn by the quote for
    a slot whose checkpoint changed on disk. A shard reads as a ``stock``
    resident; a new setup releases every model, so an FSDP launch holds no other
    kind. A stack whose files cannot be sized keeps the whole price.
    """
    residency = "stock" if sharded else "slab"
    if (not lora_low_rss or context.get("would_load") != "swap" or not isinstance(held, dict)
            or held.get("swaps_in_place") is not True
            or not capacity_lora_bake.same_base_resident(held, request_key, residency)):
        return None
    files = capacity_lora_bake.stack_file_bytes(stack) if stack[0] else 0
    return None if files is None else files + least_bytes(size, sharded)


def in_place_block(whole: dict, change: int, floor: int) -> dict | None:
    """``whole``, a load's own measured block, priced as the change; None when that is no less."""
    fresh, available, required = whole["required_bytes"], whole["mem_available_bytes"], change + floor
    if required >= fresh:
        return None
    return {**whole, "required_bytes": required, "headroom_bytes": available - required,
            "required_gib": capacity_fit.gib(required), "headroom_gib": capacity_fit.gib(available - required),
            "fits": required <= available, IN_PLACE: change, FRESH: fresh}


def slab_row(slab_fit: Any, held: Any, request_key: str, context: dict, stack: tuple[Any, Any], *,
             lora_low_rss: bool, slab_weights: object) -> Any:
    """The quote row for a change on a slab resident, or None when a rung prices the load.

    Asked before any rung: the store keeps a slab resident under every policy
    but ``slab_weights=off`` (``actor/store_residency.policy_keeps_resident``)
    and swaps in it whatever rung loaded it, so the row repeats the held rung.
    """
    from .actor import capacity_quote as quote

    if not slab_fit.applies or slab_weights is False:
        return None
    change = change_bytes(slab_fit.size_bytes, held, request_key, context, stack,
                          lora_low_rss=lora_low_rss, sharded=False)
    if change is None:
        return None
    if held.get("quant") not in _KEEPS_ITS_REGION:
        change = max(change, slab_fit.lora_bytes)
    block = in_place_block(slab_fit.measured(), change, slab_fit.floor_bytes)
    if block is None:
        return None
    rung = held.get("residency_rung")
    return quote.RankPrice(
        quote.VERDICT_FITS if block["fits"] else quote.VERDICT_REFUSE,
        rung if rung in _SLAB_RUNGS else quote.RUNG_EXPLICIT, use_slab=True, priced=True,
        slab_measured=block, checkpoint_bytes=slab_fit.size_bytes,
        reason="the LoRA change is made in place on the slab this slot holds", **context)


def sentence(where: str, unet_name: str, block: dict) -> str:
    """The fleet card's sentence for a change that still falls short."""
    holder = "slab copy" if "floor_bytes" in block else "shard"
    floor = capacity_fit.gib(int(block["required_bytes"]) - int(block[IN_PLACE]))
    return (f"{where} priced a LoRA change on {unet_name}, made in place on the {holder} the Worker "
            f"already holds: the change needs {block['required_gib']} GiB, "
            f"{capacity_fit.gib(int(block[IN_PLACE]))} GiB to read and bake the new stack and a {floor} GiB "
            f"floor for the rest of the box, and {block['mem_available_gib']} GiB of unified memory is "
            f"available, {refused_gap_gib(block['headroom_gib'])} GiB short.")


def remedy(block: dict | None) -> str:
    """What would let a short change fit, or nothing for any other row."""
    if not block or not block.get(IN_PLACE):
        return ""
    return f"{refused_gap_gib(block['headroom_gib'])} GiB more free memory, or a smaller LoRA stack"


def more_word(quote: Any) -> str:
    """The word that keeps "nothing was loaded" true for a row whose rank still holds a credited model.

    A LoRA change is priced beside the copy that stays, or after a drop that a refusal never makes.
    A rescue row holds the credit in ``measured``, beside the slab figures."""
    blocks = [block for block in (quote.measured, quote.slab_measured) if isinstance(block, dict)]
    return "more " if any(block.get(IN_PLACE) or block.get("credit_bytes") for block in blocks) else ""


__all__ = ["FRESH", "IN_PLACE", "KEYS", "change_bytes", "in_place_block", "least_bytes", "more_word", "remedy",
           "sentence", "slab_row"]
