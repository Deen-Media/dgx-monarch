"""Check each Worker's measurements against its price and the load it was asked to price."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from . import capacity_fit as fit
from . import capacity_reply, consent_descriptor, residency_mode
from .actor import actor_footprint
from .actor import capacity_quote as cq
from .actor.capacity_quote import RankPrice
from .capacity_classic_bake import IN_PLACE_BAKE_FIXED_BYTES
from .capacity_lora_change import FRESH, IN_PLACE, least_bytes
from .capacity_lora_change import KEYS as _CHANGE
from .capacity_question import Load, Question

_STOCK = (cq.RUNG_STOCK_FITS, cq.RUNG_EXPLICIT_STOCK)
_SLAB = (cq.RUNG_EXPLICIT, cq.RUNG_VOUCHED_AUTO)
_READ_STOCK = "read_stock_v1"
_BASE_KEYS = frozenset({
    "probe", "checkpoint_bytes", "mem_available_bytes", "required_bytes", "headroom_bytes",
    "weights_gib", "required_gib", "mem_available_gib", "headroom_gib", "fits", "applies",
})
_CREDIT = {"credit_bytes", "dropped", "backup_bytes", "stack_bytes"}
_BAKE = {"bake", "bake_bytes", "in_place_note"}
_STOCK_KEYS = _BASE_KEYS | _CREDIT | _BAKE | {"cast_bytes", "cast_gib"}
_EXTRAS = _CREDIT | _BAKE | {"cast_bytes", "cast_gib", "floor_bytes", "lora_bytes", "stack_read_bytes", _READ_STOCK, *_CHANGE}


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError("inconsistent Worker price")


def _bytes(value: Any, *, signed: bool = False) -> int:
    if type(value) is not int or not (-(1 << 63) if signed else 0) <= value < 1 << 63:
        raise ValueError("invalid byte count")
    return value


def _optional(block: dict, key: str) -> int:
    if key not in block:
        return 0
    value = _bytes(block[key])
    _require(value > 0)
    return value


def _shape(raw: dict, row: RankPrice) -> None:
    _bytes(raw["checkpoint_bytes"])
    _bytes(raw["retained_failed_load_slabs"])
    if row.shmem_bytes is not None:
        _bytes(row.shmem_bytes)
    _require(all(type(raw[key]) is bool for key in ("priced", "use_slab", "failed_load_cleanup_pending")))
    _require(row.slot in cq.SLOTS and isinstance(row.reason, str))
    _require(row.rung in cq.RUNGS or (row.rung == "" and row.verdict == cq.VERDICT_NO_CLAIM))
    for slot, word in row.holds_resident.items():
        _require(slot in cq.SLOTS and (word is None or word in residency_mode.RESIDENCY_MODES
                                      or word == cq.RESIDENCY_IN_FLIGHT))
    if row.blocker is not None:
        _require(isinstance(raw["blocker"], (list, tuple)) and all(isinstance(s, str) for s in row.blocker))
        _require(row.refuses() and row.rung == cq.RUNG_STOCK_FITS and not row.use_slab)
    for data in (row.measured, row.slab_measured):
        _require(data is None or (isinstance(data, dict) and all(isinstance(key, str) for key in data)))
    # In older replies these advisory readings may be absent. Never use
    # values outside the range a Worker can measure to fund a clear.
    for amount in (row.arena_bytes, *row.resident_bytes.values()):
        _bytes(amount)
    _require(set(row.resident_bytes) <= set(cq.SLOTS))


def _reading(block: dict, size: int, *, reuse: bool = False, adapter: bool = False) -> int:
    _require(_BASE_KEYS <= set(block))
    available = _bytes(block["mem_available_bytes"], signed=True)
    required = _bytes(block["required_bytes"])
    gap = _bytes(block["headroom_bytes"], signed=True)
    _require(_bytes(block["checkpoint_bytes"]) == size and gap == available - required)
    _require(block["applies"] is (not reuse))
    # The sharding adapter can refuse on its own second availability read.
    _require(block["fits"] is (gap >= 0 and not adapter))
    for key, amount in (("weights", size), ("required", required), ("mem_available", available), ("headroom", gap)):
        display = block[key + "_gib"]
        _require(type(display) in (float, int) and display == fit.gib(amount))
    return required


def _credit(row: RankPrice, block: dict, cast: int, load: Load | None) -> int:
    credit = _optional(block, "credit_bytes")
    if not credit:
        _require(_CREDIT.isdisjoint(block))
        return 0
    _require(row.would_load == cq.WOULD_LOAD_SWAP and row.holds_resident.get(row.slot) == residency_mode.MODE_STOCK)
    held = row.resident_bytes.get(row.slot)
    name = row.resident_names.get(row.slot)
    if "dropped" in block:
        _require(isinstance(block["dropped"], str) and bool(block["dropped"]))
        _require(held == credit and name == block["dropped"])
        _require("backup_bytes" not in block and "stack_bytes" not in block)
        return credit
    if name and load:
        _require(name == load.name)
    if cast:
        _require(held is not None and credit == min(held, cast))
        _require("backup_bytes" not in block and "stack_bytes" not in block)
    else:
        backup = _optional(block, "backup_bytes")
        files = _bytes(block["stack_bytes"]) if backup else 0
        _require((0 <= files < backup <= int(row.checkpoint_bytes * fit.STOCK_PLACEMENT_RATIO))
                 if backup else "stack_bytes" not in block)
        _require(credit == row.checkpoint_bytes + backup - files)
    return credit


def _stock(row: RankPrice, block: dict, load: Load | None, question: Question | None, *,
           strict_keys: bool = False) -> int:
    _require({"floor_bytes", "lora_bytes", "stack_read_bytes", _READ_STOCK, *_CHANGE}.isdisjoint(block))
    if strict_keys:
        _require(set(block) <= _STOCK_KEYS)
    required = _reading(block, row.checkpoint_bytes)
    cast = _optional(block, "cast_bytes")
    if cast:
        _require("cast_gib" in block and type(block["cast_gib"]) in (float, int)
                 and block["cast_gib"] == fit.gib(cast))
    else:
        _require("cast_gib" not in block)
    if load and row.checkpoint_bytes:
        _require(bool(cast) == load.cast)
    credit = _credit(row, block, cast, load)
    bake = _optional(block, "bake_bytes")
    in_place = 0
    if bake:
        _require(block.get("bake") in ("classic", "in_place"))
        _require(isinstance(block.get("in_place_note", ""), str))
        if question and load:
            _require(load.stack and not question.low_rss)
        if block["bake"] == "in_place":
            _require(not credit and "in_place_note" not in block and (question is None or question.in_place))
            _require(bake >= IN_PLACE_BAKE_FIXED_BYTES and block["fits"] is True)
            if row.would_load == cq.WOULD_LOAD_FRESH:
                _require(required >= max(fit.stock_required_bytes(row.checkpoint_bytes, cast),
                                         (cast or row.checkpoint_bytes) + IN_PLACE_BAKE_FIXED_BYTES
                                         + fit.ABSOLUTE_HOST_FLOOR_BYTES))
            in_place = bake
    else:
        _require(_BAKE.isdisjoint(block))
    charge = fit.StockFit(block["fits"], True, row.checkpoint_bytes, block["mem_available_bytes"],
                          credit_bytes=credit, cast_bytes=cast, bake_bytes=bake, in_place_bytes=in_place)
    _require(required == charge.required_bytes)
    return required


def _changed(row: RankPrice, block: dict, load: Load | None, whole: int, floor: int, sharded: bool) -> int:
    """The load's ``whole`` price, or the lower one of a LoRA change made in the resident this slot holds."""
    if _CHANGE.isdisjoint(block):
        return whole
    change = _bytes(block[IN_PLACE])
    least = least_bytes(row.checkpoint_bytes, sharded)
    _require(_bytes(block[FRESH]) == whole and least <= change < whole - floor)
    _require(row.would_load == cq.WOULD_LOAD_SWAP and row.holds_resident.get(row.slot) == (
        residency_mode.MODE_STOCK if sharded else residency_mode.MODE_SLAB))
    if load:
        _require(row.resident_names.get(row.slot) in (None, load.name))
        _require(load.stack or change == least)  # only a stack's files or its padded weights ask for more
    return change + floor


def _slab(row: RankPrice, block: dict, load: Load | None) -> None:
    _require(block["probe"] == fit.PROBE_SLAB_LOAD_FIT)
    _require((_EXTRAS - {"floor_bytes", "lora_bytes", *_CHANGE}).isdisjoint(block))
    size = row.checkpoint_bytes
    required = _reading(block, size)
    floor, lora = _bytes(block["floor_bytes"]), _bytes(block["lora_bytes"])
    _require(fit.slab_floor_bytes(size, None) <= floor <= fit.slab_floor_bytes(size, size))
    _require(required == _changed(row, block, load, size + floor + lora, floor, False))
    if load:
        _require(not load.cast and (not lora or load.stack))


def _wall(row: RankPrice, block: dict, load: Load | None, question: Question | None) -> None:
    size = row.checkpoint_bytes
    if "stack_read_bytes" in block:
        _require((_EXTRAS - {"stack_read_bytes", "cast_bytes", _READ_STOCK}).isdisjoint(block))
        _require(row.would_load == cq.WOULD_LOAD_SWAP and row.rung in _STOCK)
        _require(row.holds_resident.get(row.slot) == residency_mode.MODE_STOCK)
        files = _optional(block, "stack_read_bytes")
        cast = _optional(block, "cast_bytes")
        if load and question:
            _require(load.stack and not question.low_rss and not question.fsdp and bool(cast) == load.cast)
        wall_required = _reading(block, size)
        _require(files > 0 and wall_required == files + fit.ABSOLUTE_HOST_FLOOR_BYTES)
        if _READ_STOCK in block:
            child = block[_READ_STOCK]
            _require(isinstance(child, dict) and bool(child) and all(isinstance(k, str) for k in child))
            _require(child.get("probe") == fit.PROBE_STOCK_LOAD_FIT and "dropped" not in child
                     and _BAKE.isdisjoint(child))
            stock_required = _stock(row, child, load, question, strict_keys=True)
            _require(child["mem_available_bytes"] == block["mem_available_bytes"])
            _require(_optional(child, "cast_bytes") == cast and stock_required < wall_required)
            if "backup_bytes" in child:
                _require(child.get("stack_bytes") == files)
        return
    _require((_EXTRAS - _CHANGE).isdisjoint(block) and row.blocker is None and row.slab_measured is None)
    if row.rung == cq.RUNG_COMFY_MANAGED:
        _require(_CHANGE.isdisjoint(block))
        _require(load is None or not load.cast)  # The managed wall skips an explicit cast.
        _require(_reading(block, size) in (fit.managed_required_bytes(size, True), fit.managed_required_bytes(size, False)))
    else:
        _require(row.rung == cq.RUNG_STOCK_FITS and question is not None and question.fsdp)
        required = _reading(block, size, adapter=row.refuses() and _CHANGE.isdisjoint(block))
        if question:
            whole = block.get(FRESH, required)
            _require(whole in (fit.fsdp_required_bytes(size), fit.fsdp_required_bytes(size, question.world, "bf16")))
            _require(required == _changed(row, block, load, whole, fit.ABSOLUTE_HOST_FLOOR_BYTES, True))
            _require(_CHANGE.isdisjoint(block) or question.low_rss is not False)


def _unpriced(row: RankPrice, load: Load | None) -> None:
    _require(row.blocker is None and row.descriptor is None)
    active, other = (row.slab_measured, row.measured) if row.use_slab else (row.measured, row.slab_measured)
    _require(other is None)
    if active == {"clear_blocked": True} and row.rung == cq.RUNG_COMFY_MANAGED:
        active = None
    if row.would_load == cq.WOULD_LOAD_REUSE:
        _require(row.verdict == cq.VERDICT_FITS)
        if active is not None:
            _require(active["probe"] == cq.PROBE_REUSE and _EXTRAS.isdisjoint(active))
            _require(_reading(active, row.checkpoint_bytes, reuse=True) == 0)
        return
    _require(active is None)
    if row.refuses():
        _require(row.use_slab and row.rung == cq.RUNG_EXPLICIT and (load is None or load.cast))
    else:
        _require(row.verdict == cq.VERDICT_NO_CLAIM or (load is None and row.verdict == cq.VERDICT_UNPRICED))


def _rescue(row: RankPrice, load: Load | None, question: Question | None, host: str) -> None:
    descriptor = capacity_reply.descriptor(row)
    if descriptor is None or not isinstance(descriptor.measured, dict):
        raise ValueError("missing rescue descriptor")
    _require(descriptor.kind == consent_descriptor.KIND_RESCUE_SLAB)
    _require(type(descriptor.version) is int and isinstance(descriptor.memo_context, dict))
    _require(consent_descriptor.parse(consent_descriptor.encode(descriptor)) == descriptor)
    claimed = dict(descriptor.measured)
    source = claimed.pop("host")
    _require(isinstance(source, str) and (not host or host == source))
    # The descriptor was built from this rank's original stock reading.
    stock = {k: v for k, v in (row.measured or {}).items()
             if not k.startswith("cleared_") and k != "clear_blocked"}
    _require(claimed == stock and all(type(claimed[k]) is type(v) for k, v in stock.items()))
    if load and question:
        _require(descriptor.unet_name == load.name and question.consent == row.use_slab)
        _require(question.low_rss is not False and question.slab is not False)
    _require(row.slab_measured is None or row.slab_measured["fits"] is True)


def _price(row: RankPrice, load: Load | None, question: Question | None, host: str) -> None:
    if not row.priced:
        _unpriced(row, load)
        return
    if question and question.fsdp and load:
        _require(not load.cast)  # The adapter skips casts before either memory check can refuse.
    _require(row.would_load != cq.WOULD_LOAD_REUSE and row.verdict in ("fits", "refuse", "rescue"))
    stock, slab = row.measured, row.slab_measured
    # A LoRA change made in a slab repeats the rung that loaded it, and asks for no consent of its own.
    change = slab is not None and IN_PLACE in slab
    rescue = not change and (row.verdict == cq.VERDICT_RESCUE or row.rung == cq.RUNG_CONSENTED_RESCUE)
    if not rescue:
        _require(row.descriptor is None)
    if slab is not None:
        _slab(row, slab, load)
    if stock is None:
        if row.use_slab:
            _require(row.rung in _SLAB or (change and row.rung == cq.RUNG_CONSENTED_RESCUE))
            _require(row.verdict != cq.VERDICT_RESCUE)
            _require(slab is not None and slab["fits"] is (not row.refuses()))
        else:
            _require(bool(question and question.fsdp and row.refuses() and row.rung == cq.RUNG_STOCK_FITS
                          and row.blocker is None and slab is None))
        return
    _require(not change)
    if stock["probe"] == fit.PROBE_PREFLIGHT_WALL:
        _require(not row.use_slab and not rescue)
        _wall(row, stock, load, question)
    else:
        _require(stock["probe"] == fit.PROBE_STOCK_LOAD_FIT and row.rung in (*_STOCK, cq.RUNG_CONSENTED_RESCUE))
        _require(question is None or not question.fsdp)
        _stock(row, stock, load, question)
    if rescue:
        _require(stock["fits"] is False and row.blocker is None)
        _require((row.use_slab and row.rung == cq.RUNG_CONSENTED_RESCUE and row.verdict == cq.VERDICT_FITS)
                 or (not row.use_slab and row.rung == cq.RUNG_STOCK_FITS and row.verdict == cq.VERDICT_RESCUE))
        _rescue(row, load, question, host)
    else:
        _require(not row.use_slab and stock["fits"] is (not row.refuses()))
        _require(slab is None or row.refuses())


def _placement(row: RankPrice, load: Load, question: Question) -> None:
    _require(row.slot == load.slot)
    held = row.holds_resident.get(row.slot)
    reuse = row.would_load == cq.WOULD_LOAD_REUSE
    if reuse or row.would_load == cq.WOULD_LOAD_SWAP:
        _require(held in residency_mode.RESIDENCY_MODES)
    if row.would_load == cq.WOULD_LOAD_FRESH:
        _require(held is None)
    if reuse or "stack_read_bytes" in (row.measured or {}):
        name = row.resident_names.get(row.slot)
        _require(name is None or name == load.name)
    managed = row.rung == cq.RUNG_COMFY_MANAGED
    if reuse:
        _require(row.use_slab == (held == residency_mode.MODE_SLAB))
        _require(managed == (held == residency_mode.MODE_COMFY_MANAGED))
        # Only stock and slab can lack a stored rung. A managed rung identifies managed storage.
        if row.rung != cq.RUNG_STOCK_FITS:
            _require(row.use_slab == (row.rung in (*_SLAB, cq.RUNG_CONSENTED_RESCUE)))
    if question.managed is not None and row.rung:
        _require(question.managed == managed)
    if row.use_slab:
        _require(not question.fsdp and question.slab is not False and question.low_rss is not False)


def _uses_identity(row: RankPrice) -> bool:
    block = {**(row.measured or {}), **(row.slab_measured or {})}
    return row.would_load == cq.WOULD_LOAD_REUSE or not {"stack_read_bytes", "credit_bytes", IN_PLACE}.isdisjoint(block)


def _snapshot(prices: list[RankPrice], question: Question | None) -> tuple[RankPrice, ...]:
    """The Worker takes one reading before pricing the slots. Never combine different readings."""
    if len(prices) < 2:
        return tuple(prices)
    arena = prices[0].arena_bytes
    if any(row.arena_bytes != arena for row in prices):
        arena = 0  # Only a clear depends on the arena. Keep the actual load verdict.
    names = {slot: {row.resident_names.get(slot) for row in prices} for slot in cq.SLOTS}
    sizes = {slot: {row.resident_bytes.get(slot) for row in prices} for slot in cq.SLOTS}
    disputed = {slot for slot in cq.SLOTS if len(names[slot]) > 1 or len(sizes[slot]) > 1}
    if not disputed and all(row.arena_bytes == arena for row in prices):
        return tuple(prices)
    out = []
    for index, row in enumerate(prices):
        block = row.measured or {}
        # A missing field cannot fund a remedy, but is not itself a contradiction.
        if _uses_identity(row) and row.slot in disputed:
            known = names[row.slot] - {None}
            _require(len(known) <= 1)
            if question and known:
                _require((block.get("dropped") or question.loads[index].name) in known)
        child = block.get(_READ_STOCK)
        if ("credit_bytes" in block and ("dropped" in block or "cast_bytes" in block)) or (
                isinstance(child, dict) and "credit_bytes" in child and "cast_bytes" in child):
            _require(len(sizes[row.slot] - {None}) <= 1)
        out.append(replace(row, arena_bytes=arena,
                           resident_names={k: v for k, v in row.resident_names.items() if k not in disputed},
                           resident_bytes={k: v for k, v in row.resident_bytes.items() if k not in disputed}))
    return tuple(out)


def read_prices(reply: dict, rows: list, question: Question | None) -> tuple[RankPrice, ...]:
    """Check even the peer that fits before any rank's evidence reaches the fleet or loader."""
    if question:
        _require(len(rows) == len(question.loads))
        _require(type(reply.get("setup")) is bool)
        if reply["setup"]:
            _require(type(reply.get("rank")) is int and type(reply.get("world")) is int
                     and reply["world"] == question.world)
    prices = []
    for index, raw in enumerate(rows):
        row = RankPrice.from_row(raw)
        _shape(raw, row)
        if _uses_identity(row):
            _require(actor_footprint.valid_identity(raw, row.slot))
        load = question.loads[index] if question else None
        if question and load:
            _placement(row, load, question)
            _require(reply["setup"] or (row.verdict == cq.VERDICT_NO_CLAIM and not row.rung))
        _price(row, load, question, str(reply.get("host") or ""))
        # Older replies may omit names. An unidentified copy cannot fund a clear.
        if any(size and not row.resident_names.get(slot) for slot, size in row.resident_bytes.items()):
            row = replace(row, resident_bytes={k: v for k, v in row.resident_bytes.items() if row.resident_names.get(k)})
        if question and index == 0 and row.priced:
            for block in (row.measured, row.slab_measured):
                if block is not None:
                    _require(block["mem_available_bytes"] >= 0)
        prices.append(row)
    return _snapshot(prices, question)
