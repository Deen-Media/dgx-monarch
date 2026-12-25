"""Fleet load and sampling windows for classic stack changes."""

import json
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

from dgx_monarch import (
    capacity_classic_bake,
    capacity_fit,
    capacity_measurements,
    lora_file_sizes,
    mesh_safety,
)
from dgx_monarch.actor import capacity_quote, in_place_fallback, model_store, resident_ledger, worker_capacity
from dgx_monarch.capacity_question import Load, Question
from dgx_monarch.nodes import fleet_price

GIB = 1 << 30
SIZE = 26 * GIB
FLOOR = capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
BASE = "base.safetensors"
STACK = "patch.safetensors"
SMALL = 3 * GIB
LARGE = 78 * GIB
BACKUP = 8 * GIB
ACTIVATION = 160 * GIB
BAKE = 2 * GIB + 15 * (1 << 19)  # One full precision weight.
ROLES = ("covered", "cast", "unproved", "uncovered", "changed", "fresh", "peer")


def _terms(role, files):
    cast = 3 * SIZE // 2 if role in ("cast", "unproved") else 0
    # The covered cast gets only the independently reported lower bound.
    credit = {"fresh": 0, "unproved": 0, "changed": SIZE // 2}.get(role, SIZE)
    backup = BACKUP if role == "covered" and files < BACKUP else 0
    additional = (cast or SIZE) - credit
    if backup:
        credit += backup - files
    bake = files + BAKE if role in ("uncovered", "changed", "fresh") else 0
    placement = capacity_fit.stock_required_bytes(SIZE, cast) + bake - credit
    return SimpleNamespace(cast=cast, credit=credit, backup=backup, bake=bake, sample=additional,
                           placement=placement, load=max(placement, files + FLOOR))


@pytest.fixture
def price(monkeypatch):
    # Substitute the facts normally collected from storage and the running Worker.
    monkeypatch.setattr(mesh_safety, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(mesh_safety, "env_enabled", lambda _name: False)
    monkeypatch.setattr(capacity_quote.slab_posture, "gpu_is_discrete", lambda: False)
    monkeypatch.setattr(capacity_quote.capacity_memory, "read_meminfo", lambda: {"Shmem": 0})
    monkeypatch.setattr(capacity_quote, "comfy_managed_active", lambda: False)
    monkeypatch.setattr(capacity_quote, "compile_dit_active", lambda: False)
    monkeypatch.setattr(capacity_fit, "slab_load_fit",
                        lambda *_a, **_kw: capacity_fit.SlabFit(True, False, 0, None))
    monkeypatch.setattr(model_store, "resolve_model_path", lambda _kind, name: name)
    monkeypatch.setattr(capacity_quote, "default_resolve_lora_path", lambda name: name)
    monkeypatch.setattr(in_place_fallback, "checkpoint_moved", lambda *_: False)
    monkeypatch.setattr(in_place_fallback, "stack_files_moved", lambda *_: False)
    monkeypatch.setattr(in_place_fallback, "worker_reserve", lambda: None)
    monkeypatch.setattr(in_place_fallback, "is_bare_stock", lambda stored: not stored.lora_sig)
    monkeypatch.setattr(in_place_fallback, "held_bytes", lambda current: current.lower if current else 0)
    monkeypatch.setattr(resident_ledger, "drop_copies_nothing", lambda *_: False)
    monkeypatch.setattr(capacity_classic_bake, "_patched",
                        lambda *_: [(capacity_classic_bake.FULL_PRECISION, 1024)])
    monkeypatch.setattr(fleet_price.h3_activation, "preflight_disabled", lambda: False)
    monkeypatch.setattr(fleet_price.render_memory_price, "_floors_bytes", lambda: FLOOR)
    monkeypatch.setattr(fleet_price.render_memory_price, "comfy_render_memory_bound",
                        lambda _path, shape: (shape[0],))

    def ask(role, files, room, slot="cond", charged=0):
        import torch

        terms = _terms(role, files)
        sizes = {BASE: SIZE, STACK: files // 3}
        assert sizes[STACK] * 3 == files
        virtual = SimpleNamespace(path=SimpleNamespace(exists=sizes.__contains__, getsize=sizes.__getitem__))
        for module in (capacity_quote, capacity_fit, lora_file_sizes):
            monkeypatch.setattr(module, "os", virtual)
        monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: room + charged)

        def cast(path, dtype):
            assert path == BASE and dtype is torch.bfloat16
            return 3 * SIZE // 2

        monkeypatch.setattr(capacity_fit, "cast_resident_bytes", cast)
        monkeypatch.setattr(in_place_fallback, "_held_files_unchanged", lambda *_: True)
        opts = {"weight_dtype": "bf16"} if terms.cast else {}
        spec = {"slot": slot, "unet_name": BASE, "options": opts,
                    "loras": [{"name": STACK, "strength": 0.5} for _ in range(3)]}
        previous = "other.safetensors" if role == "changed" else BASE
        old_stack = [] if role == "uncovered" else [{"name": STACK, "strength": 1.0}]
        quant = "fp8" if terms.cast else "bf16"
        key, request = model_store.ModelStore.make_keys(previous, opts, old_stack, quant)
        lower = {"changed": SIZE // 2, "unproved": 0}.get(role, SIZE)
        patches = {"layer.weight": object()} if old_stack else {}
        held = None
        if role != "fresh":
            held = SimpleNamespace(base_key=key, base_baked=False, lower=lower, lora_sig=request[-2],
                                   base_patcher=SimpleNamespace(backup=dict(patches)),
                                   active_patcher=SimpleNamespace(patches=patches))
        other = "uncond" if slot == "cond" else "cond"
        slots = {slot: held, other: object() if role == "peer" else None}
        store = SimpleNamespace(current=slots["cond"], uncond=slots["uncond"], slab_weights=False,
                                slab_blocked_reason="", lora_low_rss=False)
        snapshot = {}
        if held:
            snapshot[slot] = {"request_key": repr(request), "quant": quant, "residency": "stock", "resident_name": previous,
                                  "resident_bytes": lower, "swaps_in_place": True,
                                  "backup_bytes": BACKUP if role == "covered" else 0}
        if role == "peer":
            snapshot[other] = {"residency": "stock", "resident_name": "peer.safetensors", "resident_bytes": SIZE * 3}
        readers = SimpleNamespace(file_reader=lambda s, k: nullcontext(slots[k]),
                                  reacquire=lambda s, k: slots[k], requires_fresh=lambda *_: False)
        worker = SimpleNamespace(store=store, rank=0, world=1, topology={})
        row = worker_capacity._price(worker, store, spec, snapshot=snapshot, pinned_staging=False,
                                     rescue_consent=None, charged=charged, other_loads_first=bool(charged),
                                     readers=readers)
        row = replace(row, resident_names={k: v["resident_name"] for k, v in snapshot.items()},
                      resident_bytes={k: v["resident_bytes"] for k, v in snapshot.items()})
        wire = json.loads(json.dumps(row.to_row(), allow_nan=False))
        question = Question((Load.requested(spec),), 1, False, False, False, False, False, False)
        parsed, = capacity_measurements.read_prices({"setup": True, "rank": 0, "world": 1}, [wire], question)
        assert parsed.would_load == ("fresh" if role == "fresh" else "swap")
        block = parsed.measured
        assert block.get("cast_bytes", 0) == terms.cast
        assert block["mem_available_bytes"] == room
        assert block["required_bytes"] == terms.load
        assert block["headroom_bytes"] == room - terms.load
        assert parsed.verdict == ("fits" if room >= terms.load else "refuse")
        if terms.placement >= files + FLOOR:
            assert block.get("credit_bytes", 0) == terms.credit
            assert block.get("backup_bytes", 0) == terms.backup
            assert block.get("bake_bytes", 0) == terms.bake
        else:
            assert block["stack_read_bytes"] == files
        return parsed

    return ask


def _job(row, activation):
    load, resident = fleet_price._placement(row, SIZE, row.measured.get("cast_bytes", 0), {}, "test")
    sample = fleet_price._sample(None, "test", BASE, {}, {}, (activation,), resident)
    return [load, *sample]


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("files", [SMALL, LARGE])
@pytest.mark.parametrize("margin", [-1, 0])
def test_worker_load_boundary_survives_serialization(price, role, files, margin):
    terms = _terms(role, files)
    row = price(role, files, terms.load + margin)
    assert _job(row, 0)[0] == fleet_price.Phase(terms.load, FLOOR)
    assert worker_capacity._charged_bytes(row) == terms.load


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("files", [SMALL, LARGE])
def test_sample_uses_only_the_additional_resident(price, role, files):
    terms = _terms(role, files)
    room = ACTIVATION + FLOOR + terms.sample
    assert room > terms.load
    row = price(role, files, room)
    phases = _job(row, ACTIVATION)
    needed = fleet_price.wave_bytes([phases])
    assert (needed <= room - 1, needed <= room) == (False, True)
    assert phases[-1] == fleet_price.Phase(room, FLOOR)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("files", [SMALL, LARGE])
def test_one_local_job_reads_while_another_samples(price, reverse, files):
    # Separate world-one actors. The first samples while the second loads.
    room = ACTIVATION + _terms("fresh", LARGE).load
    jobs = [_job(price("covered", files, room), ACTIVATION), _job(price("fresh", LARGE, room), 0)]
    needed = fleet_price.wave_bytes(jobs[::-1] if reverse else jobs)
    assert (needed <= room - 1, needed <= room) == (False, True)
    assert needed == room


@pytest.mark.parametrize("slot", ["cond", "uncond"])
@pytest.mark.parametrize("margin", [-1, 0])
def test_read_cannot_spend_an_earlier_slot_charge(price, slot, margin):
    first = "uncond" if slot == "cond" else "cond"
    prior = price("fresh", SMALL, ACTIVATION + FLOOR, first)
    charge = worker_capacity._charged_bytes(prior)
    assert charge == _terms("fresh", SMALL).load
    row = price("covered", LARGE, LARGE + FLOOR + margin, slot, charged=charge)
    assert row.measured["headroom_bytes"] == margin
