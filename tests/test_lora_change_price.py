"""A LoRA change on a base held as slab or as a shard is priced as the change the store makes.

The store swaps a LoRA stack in place on such a resident: it restores and bakes
one key at a time and loads no file. The fleet's quote used to ask for the whole
load beside the resident, so on two or more machines a checkpoint of about half
the box refused every LoRA change until the mesh was reset. These tests run the
Worker's own quote over a real ``ModelStore`` and take the answers to the
driver's decision. The figures are sparse files and stated readings. CPU only.
"""
from __future__ import annotations

import copy
import json
import struct
import types
from dataclasses import replace

import pytest

from dgx_monarch import (
    box_names,
    capacity_agreement,
    capacity_classic_bake,
    capacity_fit,
    capacity_measurements,
    mesh_safety,
    old_model,
)
from dgx_monarch.actor import capacity_quote as cq
from dgx_monarch.actor import model_store, worker_capacity
from dgx_monarch.actor.store_detect import LivePrecisionEvidence
from dgx_monarch.actor.stored_model import StoredModel
from dgx_monarch.adapters import fsdp as fsdp_adapter
from dgx_monarch.capacity_agreement import FleetCapacityError, FleetQuoteUnavailableError, RankAnswer
from dgx_monarch.capacity_question import Load, Question

GIB = 1 << 30
BASE = "large_model_bf16.safetensors"
OTHER = "other_model_bf16.safetensors"
SLAB_FILE = 60 * GIB
SHARD_FILE = 60 * GIB
LORA_FILE = 1 * GIB
KEY = 2 * GIB  # the working room of the key in hand (capacity_classic_bake)
FLOOR = capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
STYLE = {"name": "style.safetensors", "strength": 1.0}


def _sparse(path, size):
    """A checkpoint of ``size`` bytes with a readable header and no data on disk."""
    header = json.dumps({"blocks.0.weight": {
        "dtype": "BF16", "shape": [1, (size - 128) // 2], "data_offsets": [0, (size - 128) // 2 * 2]}}).encode()
    header += b" " * (120 - len(header))
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header)) + header)
        handle.truncate(size)


@pytest.fixture
def box(monkeypatch, tmp_path):
    """One rank of a pair whose cond slot holds ``BASE`` with a LoRA baked in."""
    state = types.SimpleNamespace(available=47 * GIB)
    for name in (BASE, OTHER):
        _sparse(tmp_path / name, SLAB_FILE)
    with (tmp_path / STYLE["name"]).open("wb") as handle:
        handle.truncate(LORA_FILE)
    monkeypatch.setattr(model_store, "resolve_model_path", lambda _kind, name: str(tmp_path / name))
    monkeypatch.setattr(cq, "default_resolve_lora_path", lambda name: str(tmp_path / name))
    monkeypatch.setattr(model_store, "_slab_capable_path", lambda _path: True)
    monkeypatch.setattr(model_store, "_to_comfy_model_options", lambda options: (
        {"dtype": options["weight_dtype"]} if (options or {}).get("weight_dtype") else {}))
    monkeypatch.setattr(worker_capacity, "_pinned_staging", lambda: False)
    monkeypatch.setattr(cq, "compile_dit_active", lambda: False)
    monkeypatch.setattr(cq, "comfy_managed_active", lambda: False)
    monkeypatch.setattr(mesh_safety, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: state.available)
    monkeypatch.setattr(fsdp_adapter, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(fsdp_adapter, "mem_available_bytes", lambda: state.available)
    store = model_store.ModelStore()
    store.lora_low_rss, store.slab_weights = True, True
    store.current = StoredModel(
        base_key=(BASE, ()), request_key=(BASE, (), ((STYLE["name"], 0.5),), "bf16"),
        base_patcher=object(), active_patcher=object(), quant_kind="bf16",
        precision_evidence=LivePrecisionEvidence("bf16", "bf16"), family="flux2", artifact_identity={},
        lora_sig=((STYLE["name"], 0.5),), unbake=object(), slab=types.SimpleNamespace(certificate=None),
        residency_rung=cq.RUNG_EXPLICIT)
    state.store = store
    state.worker = types.SimpleNamespace(rank=0, world=2, topology={}, _setup_key=("ready",),
                                         store=store, uma_reserve_gb=0.0)

    def shard():
        """The same slot under an FSDP launch: this rank's share of the file, and no slab."""
        state.worker.topology = {"fsdp": True}
        store.slab_weights = False
        store.current.slab, store.current.residency_rung = None, cq.RUNG_STOCK_FITS

    def ask(loras=(STYLE,), **spec):
        spec = {"unet_name": BASE, "options": {}, "loras": list(loras), "slot": "cond", **spec}
        reply = worker_capacity.quote(state.worker, {"specs": [spec], "rescue_consent": None})
        state.reply, state.spec = json.loads(json.dumps(reply)), spec
        return cq.RankPrice.from_row(state.reply["quotes"][0])

    def decide(row):
        """The driver's decision when both boxes of the pair give this answer."""
        capacity_agreement.decide(
            [RankAnswer(0, "a", (row,), box=box_names.HEAD), RankAnswer(1, "b", (row,), box=box_names.SIBLING)],
            2, unet_name=state.spec["unet_name"], keep=old_model.named_in([state.spec]))

    def read(edit=None, **changes):
        """The driver's check of the reply, after ``edit`` has changed the row."""
        rows = copy.deepcopy(state.reply["quotes"])
        if edit:
            edit(rows[0])
        question = Question((Load.requested(state.spec),), 2, bool(state.worker.topology), False, True,
                            store.slab_weights, False, False)
        return capacity_measurements.read_prices(state.reply, rows, replace(question, **changes))

    state.shard, state.ask, state.decide, state.read = shard, ask, decide, read
    return state


# ---- what a change on a slab resident is asked for ----

@pytest.mark.parametrize("rung", [cq.RUNG_EXPLICIT, cq.RUNG_VOUCHED_AUTO, cq.RUNG_CONSENTED_RESCUE])
@pytest.mark.parametrize(("loras", "files"), [([STYLE], LORA_FILE), ([], 0)], ids=["changed", "removed"])
def test_a_lora_change_on_a_held_slab_fits_beside_it(box, rung, loras, files):
    """60 GiB held and 47 GiB available: a second copy cannot fit and none is made."""
    box.store.slab_weights = True if rung == cq.RUNG_EXPLICIT else "auto"
    box.store.current.residency_rung = rung
    assert box.store.snapshot()["cond"]["swaps_in_place"] is True
    row = box.ask(loras)
    assert (row.would_load, row.verdict, row.rung, row.use_slab) == ("swap", "fits", rung, True)
    block = row.slab_measured
    assert block["in_place_bytes"] == KEY + files
    assert block["required_bytes"] == KEY + files + block["floor_bytes"]
    assert block["fresh_required_bytes"] == SLAB_FILE + block["floor_bytes"] + block["lora_bytes"]
    box.decide(row)
    assert box.read()[0].verdict == "fits"


@pytest.mark.parametrize("sharded", [False, True], ids=["slab", "shard"])
@pytest.mark.parametrize("size", [GIB, GIB * 3 // 2], ids=["load_is_less", "load_is_equal"])
def test_a_small_model_keeps_the_price_of_its_load(box, tmp_path, size, sharded):
    """The working room of one key can pass a small file's whole load, and the driver believes no such change."""
    _sparse(tmp_path / BASE, size)
    if sharded:
        box.shard()
    row = box.ask()
    assert (row.would_load, row.verdict) == ("swap", "fits")
    if not sharded:
        block = row.slab_measured
        assert size + block["lora_bytes"] <= KEY + LORA_FILE
        assert "in_place_bytes" not in block
        assert block["required_bytes"] == size + block["floor_bytes"] + block["lora_bytes"]
    box.decide(row)
    assert box.read()[0].verdict == "fits"


@pytest.mark.parametrize("change", ["checkpoint", "dtype", "record", "files_gone"])
def test_a_request_the_store_would_load_for_still_asks_for_the_whole_file(box, change):
    spec = {}
    if change == "checkpoint":
        spec["unet_name"] = OTHER
    elif change == "dtype":
        box.store.current.request_key = (BASE, (("weight_dtype", "fp8_e4m3fn"),), ((STYLE["name"], 0.5),), "bf16")
    elif change == "record":
        box.store.current.unbake = None  # baked with no record: the store reloads the base
        assert box.store.snapshot()["cond"]["swaps_in_place"] is False
    else:
        spec["loras"] = [dict(STYLE, name="absent.safetensors")]  # a stack that cannot be sized
    row = box.ask(**spec)
    assert row.refuses() and "in_place_bytes" not in row.slab_measured
    assert row.slab_measured["required_bytes"] > SLAB_FILE
    with pytest.raises(FleetCapacityError):
        box.decide(row)


@pytest.mark.parametrize("setting", ["slab_weights", "lora_low_rss"])
def test_a_setting_that_does_not_keep_the_slab_gets_no_change_price(box, setting):
    setattr(box.store, setting, False)
    row = box.ask()
    blocks = {**(row.measured or {}), **(row.slab_measured or {})}
    assert row.verdict != "fits" and "in_place_bytes" not in blocks


def test_a_kind_that_pads_its_weights_is_asked_for_the_bake_as_well(box, monkeypatch):
    """A payload that may outgrow its slab region keeps the stray copies in its price."""
    monkeypatch.setattr(capacity_fit, "_lora_bake_bytes", lambda *_args: 9 * GIB)
    plain = box.ask().slab_measured
    assert plain["in_place_bytes"] == KEY + LORA_FILE and plain["lora_bytes"] == 9 * GIB
    current = box.store.current
    current.quant_kind = "nvfp4"
    current.request_key = (*current.request_key[:3], "nvfp4")
    row = cq.price(
        path=model_store.resolve_model_path("", BASE), unet_name=BASE, model_options={}, slab_weights=True,
        slab_capable_path=True, lora_low_rss=True, store_snapshot=dict(box.store.snapshot(), cond=dict(
            box.store.snapshot()["cond"], quant="nvfp4")),
        fsdp_launch=False, blocked_reason="", authoritative_slab_retry=False, memoized_family=lambda _path: None,
        vouched_families=frozenset(), rescue_consent=None, lora_stack=[STYLE],
        request_key=repr((BASE, (), ((STYLE["name"], 1.0),), "nvfp4")))
    assert row.slab_measured["in_place_bytes"] == 9 * GIB


def test_a_change_that_still_falls_short_says_what_it_needs(box):
    box.available = 6 * GIB
    row = box.ask()
    assert row.refuses()
    with pytest.raises(FleetCapacityError) as caught:
        box.decide(row)
    text = str(caught.value)
    assert (f"The head priced a LoRA change on {BASE}, made in place on the slab copy the Worker already holds: "
            "the change needs 8.0 GiB, 3.0 GiB to read and bake the new stack and a 5.0 GiB floor for the rest "
            "of the box, and 6.0 GiB of unified memory is available, 2.0 GiB short.") in text
    assert "What would fit: 2.0 GiB more free memory, or a smaller LoRA stack." in text
    assert "still held" not in text and "old model" not in text  # the change replaces nothing


# ---- the same change on a shard ----

def test_a_lora_change_on_a_held_shard_fits_beside_it(box, monkeypatch):
    """39.1 GiB available against the 39.8 GiB a second shard build would take."""
    box.shard()
    box.available = int(39.1 * GIB)
    monkeypatch.setattr(fsdp_adapter, "fsdp_load_capacity_check", lambda *_a, **_kw: pytest.fail("no shard is built"))
    fresh = capacity_fit.fsdp_required_bytes(SHARD_FILE, 2, "bf16")
    assert fresh > box.available
    row = box.ask()
    assert (row.would_load, row.verdict, row.use_slab) == ("swap", "fits", False)
    block = int(SHARD_FILE * capacity_fit.FSDP_STREAM_TRANSIENT_FRACTION)
    assert row.measured["in_place_bytes"] == block + LORA_FILE
    assert row.measured["required_bytes"] == block + LORA_FILE + FLOOR
    assert row.measured["fresh_required_bytes"] == fresh
    box.decide(row)
    assert box.read()[0].verdict == "fits"


@pytest.mark.parametrize("change", ["checkpoint", "record"])
def test_a_shard_the_store_would_build_again_still_asks_for_the_build(box, change):
    box.shard()
    box.available = 30 * GIB
    if change == "record":
        box.store.current.unbake = None
    row = box.ask(**({"unet_name": OTHER} if change == "checkpoint" else {}))
    assert row.refuses() and "in_place_bytes" not in row.measured
    assert row.measured["required_bytes"] == capacity_fit.fsdp_required_bytes(SHARD_FILE, 2, "bf16")


def test_an_earlier_slot_is_taken_off_what_a_shard_change_may_use(box):
    box.shard()
    path = model_store.resolve_model_path("", BASE)
    context = {"would_load": "swap", "holds_resident": {"cond": "stock"}, "slot": "cond"}
    row = cq._fsdp_rung(path, BASE, {}, 2, SHARD_FILE, 41 * GIB, context, KEY)
    assert row.refuses() and row.measured["mem_available_bytes"] == 6 * GIB
    assert row.measured["required_bytes"] == KEY + FLOOR


# ---- the driver checks the claim before it admits anything ----

@pytest.mark.parametrize("sharded", [False, True], ids=["slab", "shard"])
@pytest.mark.parametrize("claim", [
    "less_than_the_least", "wrong_fresh", "no_fresh", "fresh_load", "empty_slot", "other_name", "other_kind",
    "above_the_load", "files_without_a_stack"])
def test_a_forged_change_price_is_not_believed(box, sharded, claim):
    if sharded:
        box.shard()
    box.ask()
    assert box.read()[0].verdict == "fits"

    def edit(row):
        block = row["measured" if sharded else "slab_measured"]
        if claim == "less_than_the_least":
            _reprice(block, GIB)
        elif claim == "wrong_fresh":
            block["fresh_required_bytes"] -= 1
        elif claim == "no_fresh":
            del block["fresh_required_bytes"]
        elif claim == "fresh_load":
            row["would_load"] = "fresh"
            row["holds_resident"]["cond"] = None
        elif claim == "empty_slot":
            row["holds_resident"]["cond"] = None
        elif claim == "other_name":
            row["resident_names"] = {"cond": OTHER}
        elif claim == "other_kind":
            row["holds_resident"]["cond"] = "slab" if sharded else "stock"
        elif claim == "above_the_load":
            _reprice(block, block["fresh_required_bytes"])
        else:
            box.spec["loras"] = []

    with pytest.raises((ValueError, KeyError)):
        box.read(edit)


@pytest.mark.parametrize("sharded", [False, True], ids=["slab", "shard"])
def test_a_worker_with_lora_low_rss_off_has_no_change_price(box, sharded):
    """With the setting off no slab or shard is changed in place, so such a row is not this setup's answer."""
    if sharded:
        box.shard()
    box.ask()
    assert box.read(low_rss=None)[0].verdict == "fits"  # the driver could not read the setting
    with pytest.raises(ValueError, match="inconsistent Worker price"):
        box.read(low_rss=False)


def _reprice(block, change):
    """A block that agrees with itself on another change figure."""
    floor = block["required_bytes"] - block["in_place_bytes"]
    required = change + floor
    headroom = block["mem_available_bytes"] - required
    block.update(in_place_bytes=change, required_bytes=required, headroom_bytes=headroom, fits=headroom >= 0,
                 required_gib=capacity_fit.gib(required), headroom_gib=capacity_fit.gib(headroom))


def test_a_stock_or_managed_row_cannot_carry_a_change_price(box):
    box.store.slab_weights = False
    box.store.current.slab, box.store.current.residency_rung = None, cq.RUNG_EXPLICIT_STOCK
    box.available = 300 * GIB
    assert box.ask().measured["probe"] == capacity_fit.PROBE_STOCK_LOAD_FIT
    assert box.read()[0].verdict == "fits"
    with pytest.raises(ValueError):
        box.read(lambda row: row["measured"].update(in_place_bytes=KEY, fresh_required_bytes=SLAB_FILE))


def test_a_forged_change_price_ends_in_a_refusal_not_an_admission(box):
    box.ask()
    reply = copy.deepcopy(box.reply)
    reply["quotes"][0]["slab_measured"]["fresh_required_bytes"] -= 1
    answer = capacity_agreement._answer_from(0, reply, 0.0)
    assert answer.silent and not answer.quotes
    with pytest.raises(FleetQuoteUnavailableError):
        capacity_agreement.decide([answer, RankAnswer(1)], 2)


# ---- the readers of the row ----

def test_a_clear_is_weighed_against_the_load_a_cleared_box_would_need(box):
    """A clear drops the held copy too, so the change price says nothing about what follows it."""
    box.available = 6 * GIB
    row = box.ask()
    needed, available = old_model._numbers(row, frozenset())
    assert (needed, available) == (row.slab_measured["fresh_required_bytes"], 6 * GIB)


def test_the_change_needs_no_more_than_the_bake_that_was_measured():
    assert capacity_classic_bake.in_place_bake_bytes(0) == KEY
