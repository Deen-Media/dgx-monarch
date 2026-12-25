"""The old slot remains live while a classic LoRA change reads the new stack."""
from types import SimpleNamespace

import pytest

from dgx_monarch import accuracy_waiver, capacity_agreement, capacity_fit, mesh_safety, residency_mode
from dgx_monarch.actor import capacity_quote, in_place_fallback, model_store, store_detect, store_fsdp, worker_capacity
from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag
from store_ensure_helpers import rig as rig
from test_lora_backup_credit import BASE, LORA, _b3_store, _fleet
from test_lora_backup_credit import quote as quote

GIB = 1 << 30
FLOOR = capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
READ = 3 * 26 * GIB


@pytest.fixture
def swap(rig, quote, tmp_path, monkeypatch):
    # Sparse files stand in for byte counts. The builder records calls without opening them.
    path = tmp_path / "loras" / LORA
    with path.open("wb") as handle:
        handle.truncate(READ // 3)
    monkeypatch.setattr(model_store, "request_artifact_identity", lambda *_: {})
    monkeypatch.setattr(store_fsdp, "_assert_artifact_runnable", lambda *_: None)
    monkeypatch.setattr(accuracy_waiver, "bind_model", lambda *a, **kw: None)
    monkeypatch.setattr(residency_mode, "active", lambda: False)
    monkeypatch.setattr(capacity_quote.capacity_memory, "read_meminfo", lambda: {"Shmem": 0})
    monkeypatch.setattr(in_place_fallback, "worker_reserve", lambda: None)
    monkeypatch.setattr(model_store.store_identity, "swapped_stat_keys", lambda *_: ())
    monkeypatch.setattr(model_store, "resolve_model_path", lambda kind, name: str(
        path if kind == "loras" else tmp_path / name))
    store = _b3_store()
    worker = SimpleNamespace(rank=0, world=2, topology={}, _setup_key=("ready",), store=store,
                             uma_reserve_gb=0.0)
    calls = []

    def build(base, stack):
        calls.append(stack)
        return SimpleNamespace(model=base.model, patches={"w0": [("patch",)]})

    monkeypatch.setattr(store, "_build_active", build)
    spec = {"unet_name": BASE, "options": {}, "slot": "cond",
            "loras": [{"name": LORA, "strength": 0.5} for _ in range(3)]}

    def ask(room, *earlier, proven=False):
        monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: room)
        request = capacity_agreement.quote_request([*earlier, spec], in_place_bake_proven=proven)
        return [capacity_quote.RankPrice.from_row(row)
                for row in worker_capacity.quote(worker, request)["quotes"]]

    def ensure(proven=False):
        request = capacity_agreement.quote_request([spec], in_place_bake_proven=proven)
        return store_fsdp.ensure(worker, BASE, spec["options"], spec["loras"],
                                 slot=spec["slot"], sample_request=request)

    return SimpleNamespace(worker=worker, store=store, spec=spec, path=path, ask=ask, ensure=ensure, calls=calls)


def request_cast(swap, monkeypatch):
    """A sparse FP8 tensor gives the BF16 cast distinct lower and upper bounds."""
    import json

    base = swap.path.parent.parent / BASE
    size = 26 * GIB
    raw = json.dumps({"w0.weight": {"shape": [size], "dtype": "F8_E4M3", "data_offsets": [0, size]}}).encode()
    raw += b" " * (-len(raw) % 8)
    with base.open("wb") as file:
        file.write(len(raw).to_bytes(8, "little"))
        file.write(raw)
        file.truncate(file.tell() + size)
    held = swap.store._stored(swap.spec["slot"])
    swap.spec["options"] = {"weight_dtype": "bf16"}
    held.base_key = (BASE, model_store.normalize_options(swap.spec["options"]))
    held.request_key = (*held.base_key, held.lora_sig, held.quant_kind)
    held.base_patcher.model.model_loaded_weight_memory = size * 2
    held.resident_bytes = None
    monkeypatch.setattr(model_store, "_to_comfy_model_options", store_detect._to_comfy_model_options)
    return base, size


@pytest.mark.parametrize("slot", ["cond", "uncond"])
@pytest.mark.parametrize("mode", ["stock", "cast", "unplaced"])
def test_every_read_fits_before_adoption_or_refuses_before_build(swap, slot, mode, monkeypatch):
    held = swap.store.current
    if slot == "uncond":
        swap.store.uncond, swap.store.current = held, None
        swap.spec["slot"] = slot
    if mode == "cast":
        request_cast(swap, monkeypatch)
        assert worker_capacity.loaded_copy_bytes(BASE, swap.spec["options"]) == 26 * GIB
    if mode == "unplaced":
        held.base_patcher.model.model_loaded_weight_memory = 0
    original = held.active_patcher
    short, = swap.ask(FLOOR + READ - 1)
    assert short.verdict == "refuse" and short.measured["headroom_bytes"] == -1
    assert short.measured["required_bytes"] == FLOOR + READ
    assert short.measured["stack_read_bytes"] == READ
    if slot == "cond" and mode == "stock":
        with pytest.raises(mesh_safety.StockLoadCapacityError, match="read the LoRA stack") as fleet:
            capacity_agreement.decide(_fleet(short), 2, unet_name=BASE)
        assert "What would fit: a little more free memory" in str(fleet.value)
        assert "a LoRA stack whose files come to at most" in str(fleet.value)
        assert "same precision" not in str(fleet.value)  # the words of an FSDP shard build
    with pytest.raises(mesh_safety.StockLoadCapacityError, match="read the LoRA stack") as raised:
        swap.ensure()
    assert "less than 0.1 GiB short" in str(raised.value)
    assert "What would fit: a little more free memory" in str(raised.value)
    assert "docs/TROUBLESHOOTING.md #93" in str(raised.value)
    assert parse_leading_refusal_tag(str(raised.value)).refusal_class == RefusalClass.CAPACITY
    assert swap.calls == [] and held.active_patcher is original and swap.store._stored(slot) is held
    fits, = swap.ask(FLOOR + READ)
    assert fits.verdict == "fits" and fits.measured["headroom_bytes"] == 0
    active, transition = swap.ensure()
    assert transition == "hot-swap" and held.active_patcher is active
    reuse, = swap.ask(0)
    assert reuse.would_load == "reuse" and reuse.measured["required_bytes"] == 0
    assert swap.ensure() == (active, "reuse")
    assert swap.calls == [swap.spec["loras"]]


def test_read_debits_the_previous_slot_once(swap):
    swap.store.uncond, swap.store.current = swap.store.current, None
    swap.spec["slot"] = "uncond"
    earlier = {"unet_name": BASE, "options": {}, "loras": [], "slot": "cond"}
    first, second = swap.ask(FLOOR + READ, earlier)
    debit = first.measured["required_bytes"]
    assert debit > 0 and second.measured["headroom_bytes"] == -debit
    _, fits = swap.ask(FLOOR + READ + debit, earlier)
    assert fits.verdict == "fits" and fits.measured["headroom_bytes"] == 0


@pytest.mark.parametrize("slot", ["cond", "uncond"])
@pytest.mark.parametrize("pinned", [False, None])
def test_managed_refuses_before_any_swap_so_the_quote_charges_no_read(swap, monkeypatch, slot, pinned):
    monkeypatch.setattr(residency_mode, "active", lambda: True)
    monkeypatch.setattr(worker_capacity, "_pinned_staging", lambda: pinned)
    held = swap.store.current
    held.residency_rung = capacity_quote.RUNG_COMFY_MANAGED
    held.lora_sig = ()
    held.request_key = (*held.base_key, (), held.quant_kind)
    if slot == "uncond":
        swap.store.uncond, swap.store.current = held, None
        swap.spec["slot"] = slot
    row, = swap.ask(FLOOR + READ - 1)
    assert row.rung == capacity_quote.RUNG_COMFY_MANAGED
    assert row.verdict == (capacity_quote.VERDICT_NO_CLAIM if pinned is None else "fits")
    assert "stack_read_bytes" not in (row.measured or {})
    with pytest.raises(residency_mode.ComfyManagedResidencyError) as raised:
        swap.ensure()
    assert parse_leading_refusal_tag(str(raised.value)).refusal_class == RefusalClass.PHYSICS
    assert swap.calls == [] and swap.store._stored(slot) is held


def test_a_smaller_stack_keeps_the_larger_net_price_and_rechecks_room(swap, monkeypatch):
    with swap.path.open("wb") as handle:
        handle.truncate(GIB)
    row, = swap.ask(FLOOR + 8 * GIB)
    assert row.verdict == "fits" and row.measured["backup_bytes"] > 0
    assert row.measured["required_bytes"] > FLOOR + 3 * GIB
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: FLOOR + 3 * GIB - 1)
    with pytest.raises(mesh_safety.StockLoadCapacityError, match="read the LoRA stack"):
        swap.ensure()
    assert swap.calls == []


@pytest.mark.parametrize("proven", [False, True])
def test_a_later_drop_cannot_pay_for_the_build(swap, proven, monkeypatch):
    held = swap.store.current
    held.base_patcher.backup.clear()
    held.lora_sig = ()
    held.request_key = (*held.base_key, (), held.quant_kind)
    row, = swap.ask(FLOOR + READ - 1, proven=proven)
    assert row.verdict == "refuse" and row.measured["required_bytes"] >= FLOOR + READ
    with pytest.raises(mesh_safety.StockLoadCapacityError, match="read the LoRA stack"):
        swap.ensure(proven)
    assert swap.calls == [] and swap.store.current is held
    monkeypatch.setattr(model_store.store_load, "fresh_load", lambda *a, **kw: (None, "fresh"))
    swap.ask(FLOOR + READ + 200 * GIB)
    assert swap.ensure() == (None, "fresh")
    assert swap.calls == [swap.spec["loras"]]


@pytest.mark.parametrize("skip", ["missing", "dedicated", "no reading"])
def test_an_unmeasured_read_invents_no_price(swap, skip, monkeypatch):
    if skip == "missing":
        swap.path.unlink()
    if skip == "dedicated":
        monkeypatch.setattr(mesh_safety, "gpu_is_integrated", lambda: False)
    row, = swap.ask(None if skip == "no reading" else FLOOR)
    assert "stack_read_bytes" not in (row.measured or {})
    assert swap.ensure()[1] == "hot-swap" and swap.calls == [swap.spec["loras"]]
