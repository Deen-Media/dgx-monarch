"""What would let a load fit, for the memory checks that have no slab rescue to offer.

A LoRA stack's read, an FSDP shard build and a comfy-managed load are each priced
as one figure against one reading of free memory
(``capacity_fit.preflight_wall_measured``). The Worker's own refusal and the
driver's fleet card take their remedy from that block, so the two say the same
and a quote row carries no words. A file size is named at the price that
refused: half the bytes are no remedy where the smaller file is priced higher.
"""
from __future__ import annotations

from typing import Any

from .. import capacity_fit, residency_mode
from ..memory_amounts import shortfall_gib
from ..refusal import untagged
from . import capacity_quote

_GIB = 1 << 30


def _more(block: dict) -> str:
    short = max(0, -int(block["headroom_bytes"]))
    return (f"{shortfall_gib(short)} GiB more" if 20 * short >= _GIB else "a little more") + (
        " free memory (stop co-resident LLM servers, dgxm reap)")


def _at_most(block: dict, factor: float = 1.0) -> float:
    """The largest file, in GiB rounded down, that this reading holds at ``factor`` above the floor.

    The sharding check can refuse on a second reading, below the one in the block,
    so the room counted is never the whole price it refused."""
    room = min(int(block["mem_available_bytes"]), int(block["required_bytes"]) - 1)
    left = room - capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
    return int(max(0, left) / factor / _GIB * 10) / 10


def _factor(block: dict) -> float:
    """What the refused price charged for each byte of the file, the floor aside."""
    size = int(block["checkpoint_bytes"])
    return (int(block["required_bytes"]) - capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES) / size if size else 1.0


def _either(*options: str) -> str:
    named = [option for option in options if option]
    return named[0] if len(named) == 1 else ", ".join(named[:-1]) + ", or " + named[-1]


def stock(block: dict) -> str:
    """A stock load priced again just before ComfyUI: a cast or a LoRA bake may ride the price, so no size."""
    return _either(_more(block), "a pruned or quantized file")


def stack_read(block: dict) -> str:
    """The LoRA files a classic change reads beside the resident model."""
    room = _at_most(block)
    return _either(_more(block), f"a LoRA stack whose files come to at most {room} GiB" if room else "")


def shard_build(block: dict) -> str:
    """An FSDP launch. A streamed BF16 or FP16 file is charged this rank's share of it, an
    fp8 or int8 one more than the whole file, so a quantized copy can need more, not less."""
    charged, direct = _factor(block), capacity_fit.FSDP_MATERIALIZE_FACTOR
    same, quantized = _at_most(block, charged), _at_most(block, direct)
    return _either(
        _more(block),
        f"a smaller file in the same precision, at most {same} GiB" if same and round(charged, 3) < direct else "",
        f"a supported fp8 or int8 file of at most {quantized} GiB" if quantized else "")


def managed(block: dict) -> str:
    """A comfy-managed load. Slab holds one copy over the same floor, so leaving this
    residency helps only where ComfyUI stages a second one and the first would fit.
    The block does not carry ``uma_reserve_gb``: slab's own check can refuse over a larger one."""
    room, one_copy = _at_most(block, _factor(block)), int(block["checkpoint_bytes"])
    fits_slab = one_copy + capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES <= int(block["mem_available_bytes"])
    return _either(
        _more(block), f"a pruned or quantized file of at most {room} GiB" if room else "",
        f"slab residency, which holds one copy: {residency_mode.TURN_OFF}" if fits_slab else "")


def for_row(row: Any) -> str:
    """The remedy for a refusing row, or nothing for one these checks did not price."""
    block = row.measured
    if row.use_slab or not block or block.get("probe") != capacity_fit.PROBE_PREFLIGHT_WALL:
        return ""
    if block.get("stack_read_bytes"):
        return stack_read(block)
    return managed(block) if row.rung == capacity_quote.RUNG_COMFY_MANAGED else shard_build(block)


def reason_for(row: Any) -> str:
    """The Worker's words for a refusing row: its own sentence, ended, then the remedy.

    A row's sentence may come without a full stop, because the fleet card adds one."""
    remedy = for_row(row)
    return untagged(row.reason).rstrip(".") + "." + (f" What would fit: {remedy}." if remedy else "")
