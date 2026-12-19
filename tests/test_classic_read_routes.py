"""Exercise the cast comparison and the routes that must bypass a classic read."""
import sys
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import capacity_fit, mesh_safety, residency_mode
from dgx_monarch.actor import (
    backup_agreement,
    capacity_quote,
    cond_batch_agreement,
    partial_load_guard,
    stack_read,
    worker_capacity,
)
from dgx_monarch.adapters import detect, fsdp
from store_ensure_helpers import rig as rig
from test_classic_read_bound import _BUILD
from test_classic_stack_read import FLOOR, GIB, READ, request_cast
from test_classic_stack_read import quote as quote
from test_classic_stack_read import swap as swap


def _worker(swap, slot, *, world=2, sharded=False):
    if slot == "uncond":
        swap.store.uncond, swap.store.current = swap.store.current, None
    swap.spec["slot"] = slot
    swap.worker.world = world
    swap.worker.topology = {"fsdp": sharded}
    return swap.worker


@pytest.mark.parametrize("slot", ["cond", "uncond"])
@pytest.mark.parametrize("dominant", ["read", "net"])
def test_cast_stock_and_read_compete_at_their_own_bound(swap, monkeypatch, slot, dominant):
    worker = _worker(swap, slot)
    held = worker.store._stored(slot)
    base, payload = request_cast(swap, monkeypatch)
    size = base.stat().st_size
    with swap.path.open("wb") as file:
        file.truncate(payload if dominant == "read" else GIB)
    reads = READ if dominant == "read" else 3 * GIB
    inputs, before = [], []
    actual_cast = capacity_fit.cast_resident_bytes

    def cast(path, dtype, *, lower=False):
        count = actual_cast(path, dtype, lower=lower)
        inputs.append((path, dtype, lower, count))
        return count

    def compare(row, resident, stack, resolve):
        before.append((row, resident, stack))
        return stack_read.price(row, resident, stack, resolve)

    monkeypatch.setattr(capacity_fit, "cast_resident_bytes", cast)
    monkeypatch.setattr(worker_capacity, "price_stack_read", compare)
    net = int(size * capacity_fit.STOCK_LOAD_TRANSIENT_FACTOR) + FLOOR + payload * 2 - size - payload
    assert (reads + FLOOR > net) == (dominant == "read")
    need = max(reads + FLOOR, net)
    for gap in (-1, 0, 1):
        inputs.clear()
        before.clear()
        row = swap.ask(need + gap)[0]
        assert (str(base), torch.bfloat16, True, payload) in inputs
        assert (str(base), torch.bfloat16, False, 2 * payload) in inputs
        (stock, resident, stack), = before
        assert resident is held and stack == swap.spec["loras"] and stock.slot == slot
        assert stock.would_load == "swap" and stock.checkpoint_bytes == size
        assert stock.measured["cast_bytes"] == 2 * payload
        assert stock.measured["credit_bytes"] == payload
        assert "backup_bytes" not in stock.measured
        assert stock.measured["required_bytes"] == net
        assert stock.refuses() == (net > need + gap)
        assert row.refuses() == (gap == -1) and row.measured["required_bytes"] == need
        assert row.measured["headroom_bytes"] == gap
        assert row.measured.get("stack_read_bytes") == (reads if dominant == "read" else None)
        if gap == -1 and dominant == "read":
            with pytest.raises(mesh_safety.StockLoadCapacityError, match="read the LoRA stack"):
                swap.ensure()
            assert not swap.calls and worker.store._stored(slot) is held
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: need)
    assert swap.ensure()[1] == "hot-swap"
    assert len(swap.calls) == 1


@pytest.mark.parametrize("slot", ["cond", "uncond"])
def test_single_worker_checks_without_any_quote(swap, monkeypatch, slot):
    worker = _worker(swap, slot, world=1)
    assert worker.world == 1
    monkeypatch.setattr(worker_capacity, "quote", lambda *a: pytest.fail("asked for a collective"))
    monkeypatch.setattr(backup_agreement, "vote", lambda *a: pytest.fail("unexpected pair vote"))
    held = worker.store._stored(slot)
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: READ + FLOOR - 1)
    with pytest.raises(mesh_safety.StockLoadCapacityError, match="read the LoRA stack"):
        swap.ensure()
    assert not swap.calls and worker.store._stored(slot) is held
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: READ + FLOOR)
    assert swap.ensure()[1] == "hot-swap"
    assert len(swap.calls) == 1


@pytest.mark.parametrize("managed", [False, True])
def test_sharded_stack_takes_no_classic_read_and_still_validates(swap, monkeypatch, managed):
    worker = _worker(swap, "cond", sharded=True)
    held = worker.store.current
    held.base_patcher._dgxm_fsdp = True
    held.base_patcher.clone = lambda: pytest.fail("clone before LoRA refusal")
    held.fsdp_checkpoint_pin = SimpleNamespace(
        _closed=False, _close_uncertain=False, _fd=10**9, file_identity=("synthetic",))
    proof = SimpleNamespace(quant_kind="bf16", file_identity=held.fsdp_checkpoint_pin.file_identity)
    monkeypatch.setattr(detect, "sniff_fsdp_launch_quant_proof", lambda path: proof)
    monkeypatch.setattr(fsdp, "mem_available_bytes", lambda: READ + FLOOR - 1)
    monkeypatch.setattr(fsdp, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(residency_mode, "active", lambda: managed)
    monkeypatch.setattr(swap.store, "_build_active", _BUILD.__get__(swap.store))
    utils = SimpleNamespace(load_torch_file=lambda *a, **kw: pytest.fail("load before refusal"))
    monkeypatch.setattr(sys.modules["comfy"], "utils", utils, raising=False)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    hits = []
    validate = fsdp.validate_fsdp_launch_loras

    def validation(stack, lora_low_rss=None):
        hits.append((stack, lora_low_rss))
        return validate(stack, lora_low_rss=lora_low_rss)

    monkeypatch.setattr(fsdp, "validate_fsdp_launch_loras", validation)
    monkeypatch.setattr(worker_capacity, "price_stack_read", lambda *a: pytest.fail("classic quote reached"))
    monkeypatch.setattr(stack_read, "admit", lambda *a: pytest.fail("classic build reached"))
    row = swap.ask(READ + FLOOR - 1)[0]
    assert row.priced and row.would_load == "swap" and "stack_read_bytes" not in row.measured
    assert row.rung == (capacity_quote.RUNG_COMFY_MANAGED if managed else capacity_quote.RUNG_STOCK_FITS)
    if managed:
        with pytest.raises(residency_mode.ComfyManagedResidencyError, match="LoRA"):
            swap.ensure()
        assert not hits
    else:
        with pytest.raises(fsdp.UnsupportedModelError, match="LoRA on FSDP-wrapped models needs"):
            swap.ensure()
        assert hits == [(swap.spec["loras"], None), (swap.spec["loras"], False)]
    assert worker.store.current is held and not swap.calls


@pytest.mark.parametrize("sharded", [False, True])
def test_installed_guard_votes_only_on_whole_model(swap, monkeypatch, sharded):
    worker = _worker(swap, "cond", sharded=sharded)
    wrappers, votes, single = [], [], []
    pe = SimpleNamespace(WrappersMP=SimpleNamespace(PREPARE_SAMPLING="prep"),
                         get_wrappers_with_key=lambda *a, **kw: [],
                         add_wrapper_with_key=lambda kind, key, wrapper, *a, **kw: wrappers.append(wrapper))
    monkeypatch.setattr(sys.modules["comfy"], "patcher_extension", pe, raising=False)
    monkeypatch.setitem(sys.modules, "comfy.patcher_extension", pe)
    monkeypatch.setattr(cond_batch_agreement, "install", lambda *a: None)
    monkeypatch.setattr(partial_load_guard, "_distributed_world", lambda: 2)
    monkeypatch.setattr(partial_load_guard, "_rank", lambda: 0)
    monkeypatch.setattr(partial_load_guard, "local_full_load", lambda _: True)
    monkeypatch.setattr(partial_load_guard, "_all_ranks_full", lambda full: single.append(full) or 1)
    monkeypatch.setattr(partial_load_guard, "_all_ranks_min", lambda values: values)
    monkeypatch.setattr(backup_agreement, "vote", lambda *a: votes.append(a) or backup_agreement.Vote(rank=0))
    monkeypatch.setattr(backup_agreement, "settle", lambda *a: None)
    patcher = worker.store.current.base_patcher
    patcher.model_options = {}
    partial_load_guard.install(patcher, worker.world, worker.topology)
    wrapper, = wrappers
    result = (patcher.model, None, [])
    assert wrapper(lambda *a: result, patcher, (1, 4, 8, 8), {}) is result
    assert len(votes) == int(not sharded)
    assert single == ([True] if sharded else [])
