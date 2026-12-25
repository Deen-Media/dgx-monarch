"""Compare a fresh bake with the other costs on a cleared Worker."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .capacity_classic_bake import CLASSIC_BAKE_FIXED_BYTES, in_place_bake_bytes
from .capacity_fit import ABSOLUTE_HOST_FLOOR_BYTES, PROBE_PREFLIGHT_WALL, PROBE_STOCK_LOAD_FIT, stock_required_bytes
from .capacity_reply import slot_owners

if TYPE_CHECKING:
    from .actor.capacity_quote import RankPrice
    from .capacity_agreement import RankAnswer


def _bytes(value: object) -> int:
    if type(value) is not int or not 0 <= value < 1 << 63:
        raise ValueError("expected a nonnegative byte count")
    return value


def needs_bake(row: RankPrice) -> bool:
    """A partial fresh price still needs validation. Never revert to the held price."""
    terms = ("cleared_required_bytes", "cleared_classic_bytes", "cleared_stack_bytes")
    return not row.use_slab and any(term in (row.measured or {}) for term in terms)


def _bake_prices(row: RankPrice) -> tuple[int, int]:
    """Check the full classic charge independently of any cheaper alternative."""
    block = row.measured or {}
    size = _bytes(row.checkpoint_bytes)
    cast = _bytes(block.get("cast_bytes", 0))
    files = _bytes(block["cleared_stack_bytes"])
    if not size or _bytes(block["checkpoint_bytes"]) != size or _bytes(block.get("stack_read_bytes", files)) != files:
        raise ValueError("inconsistent checkpoint or read sizes")
    placement = stock_required_bytes(size, cast)
    least = _bytes(block["cleared_required_bytes"])
    classic = _bytes(block["cleared_classic_bytes"])
    # A classic bake adds the files to placement. With no patched weights
    # the term is zero. Even one patched weight incurs the fixed charge.
    term = _bytes(classic - placement - files)
    if 0 < term < CLASSIC_BAKE_FIXED_BYTES:
        raise ValueError("classic bake below the fixed charge")
    # In place the files are read beside the loaded copy, after the bare
    # load has already fit. Only that exact price can justify a discount.
    bare = max(placement, ABSOLUTE_HOST_FLOOR_BYTES + (cast or size) + in_place_bake_bytes(files))
    if least > classic or (least < classic and least != bare):
        raise ValueError("inconsistent cleared prices")
    return least, classic


def supports_request(answers: Sequence[RankAnswer], request: dict, handle: Any) -> bool:
    """Check the replay against the slots and permission actually sent to each Worker."""
    from .actor.capacity_quote import RUNG_COMFY_MANAGED, VERDICT_RESCUE

    specs = request.get("specs")
    if not specs:
        return True
    owners = slot_owners(getattr(handle, "topology", None), request)
    policy = getattr(handle, "active_worker_args", None)
    # An integrated Worker turns low-RSS on by default. Without a published
    # policy, a stock stack needs its own fresh price to justify the card.
    low_rss = isinstance(policy, dict) and bool(policy.get("lora_low_rss", True))
    managed = isinstance(policy, dict) and policy.get("comfy_managed") is True
    permitted = request.get("in_place_bake_proven") is True
    for answer in answers:
        rows = answer.quotes
        short = any(row.refuses() or row.verdict == VERDICT_RESCUE for row in rows)
        mine = [spec for spec in specs if not owners or owners.get(spec.get("slot")) == answer.rank]
        if len(rows) != len(mine):
            return False
        for row, spec in zip(rows, mine, strict=True):
            # A sharding adapter can decline after its first reading still showed room.
            block = row.measured or {}
            if row.refuses() and block.get("probe") == PROBE_PREFLIGHT_WALL and block.get("headroom_bytes", -1) >= 0:
                return False
            if row.slot != spec.get("slot", "cond"):
                return False
            if not spec.get("loras"):
                if needs_bake(row):
                    return False
                continue
            if managed or row.rung == RUNG_COMFY_MANAGED:
                return False
            if not short:
                continue
            if row.use_slab or low_rss or getattr(getattr(handle, "topology", None), "fsdp", False):
                if needs_bake(row):
                    return False
                continue
            # Even a final slot must prove the full price. The bare minimum
            # can coincide with that price without using an alternative.
            try:
                least, classic = _bake_prices(row)
            except (KeyError, TypeError, ValueError, OverflowError):
                return False
            if not permitted and least != classic:
                return False
    return True


def _fresh_cost(row: RankPrice, room: int, more: bool) -> int:
    """A fresh load has no drop credit. The Worker tries the classic bake first."""
    block = row.measured or {}
    if row.use_slab or not row.priced or row.would_load not in ("fresh", "swap"):
        raise ValueError("no fresh stock load price")
    if needs_bake(row):
        least, classic = _bake_prices(row)
        return classic if more and room >= classic else least
    if block.get("probe") != PROBE_STOCK_LOAD_FIT or block.get("bake") == "in_place":
        raise ValueError("unknown fresh load cost")
    if not block.get("credit_bytes"):
        return _bytes(block["required_bytes"])
    if not block.get("dropped") or not _bytes(row.checkpoint_bytes):
        raise ValueError("unknown price of the replacement")
    # A drop can exceed the charge, which then stops at zero. Adding the
    # entire credit back would overstate the price in that case.
    return (stock_required_bytes(row.checkpoint_bytes, _bytes(block.get("cast_bytes", 0)))
            + _bytes(block.get("bake_bytes", 0)))


def classic_replay(target: RankPrice, rows: Sequence[RankPrice], returned: int) -> tuple[int, int] | None:
    """Restore earlier debits and price each slot once, in the original order."""
    try:
        paid = 0
        for row in rows:
            if row.slot == target.slot:
                # A later slot can report a negative remainder after an earlier refusal.
                left = (target.measured or {})["mem_available_bytes"]
                if type(left) is not int:
                    return None
                available = _bytes(left + paid)
                break
            paid += _bytes((row.measured or {})["required_bytes"])
        else:
            return None
        restored = _bytes(available + returned)
        required = 0
        for index, row in enumerate(rows):
            room = restored - required
            required += _fresh_cost(row, room, index + 1 < len(rows))
        return _bytes(required), available
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
