"""Classic reads retain a lower bound when only part of the stack can be sized."""
import os
import sys
from types import SimpleNamespace

import pytest

from dgx_monarch import (
    capacity_agreement,
    capacity_classic_bake,
    capacity_fit,
    capacity_lora_bake,
    gate_ledger,
    mesh_safety,
    old_model,
)
from dgx_monarch.actor import capacity_quote, comfy_bridge, in_place_fallback, model_store, stack_read, store_residency
from dgx_monarch.nodes import old_model_clear
from store_ensure_helpers import rig as rig
from test_classic_stack_read import FLOOR, GIB, READ
from test_classic_stack_read import quote as quote
from test_classic_stack_read import swap as swap
from test_lora_backup_credit import BASE, LORA, NARROW, _b3_store, _fleet

# The store rig normally replaces the builder. Exercise the installed loop here,
# with a separate object for every simulated file load.
_BUILD = model_store.ModelStore._build_active


@pytest.fixture
def partial(swap, monkeypatch):
    folder = swap.path.parent
    held = swap.store.current
    opened, identities = [], []

    def resolve(kind, name):
        return str((folder if kind == "loras" else folder.parent) / name)

    def identify(name, stack):
        identity = model_store.store_identity.build_request_artifact_identity(name, stack, resolve)
        identities.append(identity)
        return identity

    monkeypatch.setattr(gate_ledger, "comfy_commit", lambda: "test")
    monkeypatch.setattr(model_store, "resolve_model_path", resolve)
    monkeypatch.setattr(model_store, "request_artifact_identity", identify)
    held.lora_sig = ((LORA, 1.0), (NARROW, 1.0))
    held.request_key = (*held.base_key, held.lora_sig, held.quant_kind)
    held.artifact_identity = identify(BASE, [{"name": name} for name, _ in held.lora_sig])
    identities.clear()
    size = os.path.getsize

    def measured(path):
        if str(path) == str(folder / NARROW):
            raise OSError("size unavailable")
        return size(path)

    def load(path, *, safe_load):
        assert identities and safe_load
        opened.append(path)
        return {"read": object()}

    def patch(active, clip, data, strength, clip_strength):
        active.reads.append(data["read"])
        return active, clip

    monkeypatch.setattr(os.path, "getsize", measured)
    comfy = sys.modules["comfy"]
    utils = SimpleNamespace(load_torch_file=load)
    monkeypatch.setattr(comfy, "utils", utils, raising=False)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    monkeypatch.setattr(comfy.sd, "load_lora_for_models", patch, raising=False)
    held.base_patcher.clone = lambda: SimpleNamespace(model=held.base_patcher.model, patches={}, reads=[])
    monkeypatch.setattr(swap.store, "_build_active", _BUILD.__get__(swap.store))
    swap.opened, swap.identities = opened, identities
    return swap


@pytest.mark.parametrize("where", [0, 1, 3])
@pytest.mark.parametrize("stage", ["quote", "build"])
def test_one_failed_size_does_not_cancel_known_reads(partial, where, stage, monkeypatch):
    stack = partial.spec["loras"]
    stack.insert(where, {"name": NARROW, "strength": 0.25})
    held = partial.store.current
    room = FLOOR + READ - 1
    if stage == "quote":
        row, = partial.ask(room)
        assert row.refuses() and row.measured["headroom_bytes"] == -1
        assert row.measured["stack_read_bytes"] == READ and "backup_bytes" not in row.measured
        assert "at least" in row.reason
    else:
        monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: room)
        with pytest.raises(mesh_safety.StockLoadCapacityError, match="at least"):
            partial.ensure()
        assert len(partial.identities) == 1
    assert partial.store.current is held and partial.opened == []


@pytest.mark.parametrize("extra", [0, 1])
def test_a_partial_bound_allows_equality_but_never_credits_the_backup(partial, extra):
    stack = partial.spec["loras"]
    stack.insert(1, {"name": NARROW, "strength": 0.25})
    row, = partial.ask(FLOOR + READ + extra)
    assert row.verdict == "fits" and row.measured["headroom_bytes"] == extra
    assert "backup_bytes" not in row.measured
    active, transition = partial.ensure()
    assert transition == "hot-swap" and len(partial.identities) == 2
    assert partial.opened == [str(partial.path.parent / entry["name"]) for entry in stack]
    assert len(set(active.reads)) == len(stack)
    reused, = partial.ask(0)
    assert reused.would_load == "reuse" and partial.ensure() == (active, "reuse")
    assert len(partial.opened) == len(stack)


def test_a_partial_stack_never_funds_credit_or_reduces_a_larger_price(partial):
    with partial.path.open("wb") as handle:
        handle.truncate(GIB)
    stack = partial.spec["loras"]
    stack.insert(2, {"name": NARROW, "strength": 0.25})
    assert capacity_lora_bake.stack_file_bytes((stack, capacity_quote.default_resolve_lora_path)) is None
    row, = partial.ask(FLOOR + 3 * GIB)
    assert row.refuses() and row.measured["required_bytes"] > FLOOR + 3 * GIB
    assert "backup_bytes" not in row.measured and "stack_read_bytes" not in row.measured


@pytest.mark.parametrize("bad", [None, {}, {"name": None}, {"name": ""}, {"name": 3}])
def test_a_malformed_entry_neither_resolves_a_new_name_nor_hides_known_reads(partial, bad):
    seen = []

    def resolve(name):
        seen.append(name)
        return str(partial.path)

    good = partial.spec["loras"][0]
    assert stack_read._read_bytes([bad, good, bad, good, bad], resolve) == 2 * READ // 3
    assert seen == [LORA, LORA]
    assert capacity_lora_bake.stack_file_bytes(([bad, good], resolve)) is None
    assert seen == [LORA, LORA]


def test_an_empty_stack_has_no_reads_and_no_unknown_size(partial):
    for empty in (None, [], ()):
        assert capacity_lora_bake.stack_file_bytes((empty, capacity_quote.default_resolve_lora_path)) == 0
        assert stack_read._read_bytes(empty, capacity_quote.default_resolve_lora_path) is None


@pytest.mark.parametrize("zero", [False, True])
def test_no_known_positive_size_invents_no_read_charge(partial, zero):
    partial.spec["loras"] = [{"name": NARROW, "strength": 0.5}]
    if zero:
        partial.path.write_bytes(b"")
        partial.spec["loras"].append({"name": LORA, "strength": 0.5})
    row, = partial.ask(0)
    assert row.refuses() and "stack_read_bytes" not in row.measured
    assert "backup_bytes" not in row.measured
    assert partial.ensure()[1] == "hot-swap"


@pytest.mark.parametrize("short,stale", [(1, False), (1, True), (60 * GIB, True)])
def test_the_fleet_names_the_unconditional_read_without_blaming_the_conditional_model(swap, short, stale, monkeypatch):
    checked = []
    monkeypatch.setattr(old_model_clear, "card_possible", lambda name: checked.append(name) or True)
    swap.store.uncond, swap.store.current = swap.store.current, None
    swap.spec["slot"] = "uncond"
    other = "first-stage.safetensors"
    if stale:
        old = _b3_store().current
        old.base_key = ("previous.safetensors", ())
        old.request_key = (*old.base_key, old.lora_sig, old.quant_kind)
        # A clear has to pay for a fresh bake. Record the previous slot's actual held copy.
        old.resident_bytes = old.base_patcher.model.model_loaded_weight_memory
        swap.store.current = old
    row, = swap.ask(FLOOR + READ - short)
    assert row.refuses() and row.slot == "uncond"
    with pytest.raises(mesh_safety.StockLoadCapacityError) as raised:
        capacity_agreement.decide(_fleet(row), 2, unet_name=other, keep=frozenset({BASE, other}))
    message = str(raised.value)
    assert "first-stage" not in message and "unconditional" in message
    assert "read the LoRA stack" in message and "at least" in message
    if short == 1:
        assert "less than 0.1 GiB short" in message
    offer = old_model.offer_of(raised.value)
    if stale and short == 1:
        assert checked == [other] and offer.unet_name == other and offer.new_model == "first-stage"
        assert "first-stage" not in old_model.card_body(offer)
        assert "first-stage" not in old_model.log_line(offer)
    else:
        assert not checked and offer is None
        if stale:
            assert "A clear would not make room" in message


def test_a_slab_price_keeps_its_own_bake_and_ignores_the_classic_read(partial, monkeypatch):
    partial.store.lora_low_rss = True
    partial.store.slab_weights = True
    monkeypatch.setattr(model_store, "_slab_capable_path", lambda path: True)
    partial.spec["loras"].insert(1, {"name": NARROW, "strength": 0.25})
    row, = partial.ask(200 * GIB)
    assert row.use_slab and row.priced and row.slab_measured
    assert "stack_read_bytes" not in row.slab_measured and row.measured is None


@pytest.fixture
def fresh(partial, monkeypatch):
    partial.store.current = None
    partial.spec["loras"].insert(1, {"name": NARROW, "strength": 0.25})
    monkeypatch.setattr(comfy_bridge, "resolve_model_path", model_store.resolve_model_path)
    monkeypatch.setattr(model_store.store_load.actor_footprint, "note_first_load", lambda: None)
    monkeypatch.setattr(model_store.store_load.fp8_compute, "install", lambda *_: None)
    partial.base = model_store.resolve_model_path("diffusion_models", BASE)
    partial.size = os.path.getsize(partial.base)
    partial.term = capacity_classic_bake.classic_bake_bytes(
        partial.base, partial.spec["loras"], capacity_quote.default_resolve_lora_path)
    partial.full = capacity_fit.stock_required_bytes(partial.size) + partial.term + READ
    partial.in_place = partial.size + capacity_classic_bake.IN_PLACE_BAKE_FIXED_BYTES + FLOOR + READ
    return partial


@pytest.mark.parametrize("proven", [False, True])
def test_fresh_and_cleared_prices_include_the_known_files_once(fresh, proven):
    stack = fresh.spec["loras"]
    resolve = capacity_quote.default_resolve_lora_path
    need = fresh.in_place if proven else fresh.full
    row, = fresh.ask(need - 1, proven=proven)
    assert row.refuses() and row.measured["cleared_required_bytes"] == need
    fit = capacity_fit.stock_load_fit(fresh.base, {})
    assert capacity_classic_bake.cleared_required_bytes(fit, fresh.base, stack, resolve, in_place=proven) == need
    equal, = fresh.ask(need, proven=proven)
    assert equal.verdict == "fits" and equal.measured["required_bytes"] == need
    assert equal.measured["bake"] == ("in_place" if proven else "classic")


@pytest.mark.parametrize("stage", ["first", "second", "permitted"])
def test_a_fresh_worker_checks_the_known_reads_before_loading(fresh, stage, monkeypatch):
    def unexpected_load(*args, **kwargs):
        pytest.fail("the load began without room for the known reads")

    monkeypatch.setattr(sys.modules["comfy.sd"], "load_diffusion_model", unexpected_load)
    room = fresh.in_place if stage == "permitted" else fresh.full
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: room if stage == "second" else room - 1)
    reached = []
    check = store_residency.preload_capacity_check

    def second(*args, **kwargs):
        reached.append(True)
        monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: room - 1)
        return check(*args, **kwargs)

    monkeypatch.setattr(store_residency, "preload_capacity_check", second)
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        fresh.ensure(proven=stage == "permitted")
    assert bool(reached) == (stage == "second")
    assert fresh.store.current is None and fresh.opened == []


def test_an_incomplete_size_never_proves_the_stack_is_already_held(fresh, monkeypatch):
    stack = fresh.spec["loras"]
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: fresh.full)
    in_place_fallback.note_stack_read(fresh.store, "cond", stack, {"w": [SimpleNamespace(nbytes=READ)]})
    assert not in_place_fallback.stack_on_host(fresh.store, "cond", stack)
    probe = in_place_fallback.fresh_load_probe(fresh.store, "cond", stack)
    assert probe(fresh.base, {}).required_bytes == fresh.full
    stack.pop(1)
    in_place_fallback.note_stack_read(fresh.store, "cond", stack, {"w": [SimpleNamespace(nbytes=READ)]})
    assert in_place_fallback.stack_on_host(fresh.store, "cond", stack)
    assert probe(fresh.base, {}).required_bytes == fresh.full - READ
    assert capacity_classic_bake.stack_bytes([], capacity_quote.default_resolve_lora_path) == 0
    assert capacity_classic_bake.stack_bytes([{"name": NARROW}], capacity_quote.default_resolve_lora_path) == 0


@pytest.mark.parametrize("cleared", [False, True])
def test_both_bake_choices_use_the_same_known_read_cost(fresh, monkeypatch, cleared):
    priced = capacity_classic_bake
    original = priced.stack_bytes
    attempts = []

    def once(stack, resolve):
        attempts.append(stack)
        return original(stack, resolve) if len(attempts) == 1 else 0

    monkeypatch.setattr(priced, "stack_bytes", once)
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: fresh.in_place)
    fit = capacity_fit.stock_load_fit(fresh.base, {})
    args = (fit, fresh.base, fresh.spec["loras"], capacity_quote.default_resolve_lora_path)
    if cleared:
        assert priced.cleared_required_bytes(*args, in_place=True) == fresh.in_place
    else:
        assert priced.priced(*args, in_place=True, bare_load=True).required_bytes == fresh.in_place
    assert len(attempts) == 1


@pytest.mark.parametrize("mode", ["net", "read", "fresh"])
def test_the_second_refusal_never_uses_the_first_checkpoint_name(partial, mode):
    partial.store.uncond, partial.store.current = partial.store.current, None
    partial.spec["slot"] = "uncond"
    first = "conditional-only.safetensors"
    with (partial.path.parent.parent / first).open("wb") as handle:
        handle.truncate(GIB)
    if mode == "net":
        with partial.path.open("wb") as handle:
            handle.truncate(GIB)
    if mode == "fresh":
        partial.store.uncond = None
    partial.spec["loras"].append({"name": NARROW, "strength": 0.3})
    earlier = {"slot": "cond", "unet_name": first, "options": {}, "loras": []}
    room = capacity_fit.stock_required_bytes(GIB) + FLOOR + (3 * GIB if mode == "net" else READ) - 1
    good, bad = partial.ask(room, earlier)
    assert good.verdict == "fits" and bad.refuses()
    assert bool(bad.measured.get("stack_read_bytes")) == (mode == "read")
    assert bool(bad.measured.get("credit_bytes")) == (mode == "net")
    answers = [capacity_agreement.RankAnswer(0, "a", (good, bad), box="head"),
               capacity_agreement.RankAnswer(1, "b", tuple(partial.ask(300 * GIB, earlier)), box="sibling")]
    with pytest.raises(mesh_safety.StockLoadCapacityError) as exc:
        capacity_agreement.decide(answers, 2, unet_name=first, keep=frozenset({first, BASE}))
    assert "conditional-only" not in str(exc.value) and "unconditional" in str(exc.value)


def test_single_conditional_placement_still_names_its_checkpoint(partial):
    with partial.path.open("wb") as handle:
        handle.truncate(GIB)
    partial.spec["loras"].append({"name": NARROW, "strength": 0.3})
    row, = partial.ask(FLOOR)
    assert row.refuses() and row.measured["credit_bytes"] > 0
    with pytest.raises(mesh_safety.StockLoadCapacityError) as exc:
        capacity_agreement.decide(_fleet(row), 2, unet_name=BASE, keep=frozenset({BASE}))
    assert BASE in str(exc.value) and "unconditional" not in str(exc.value)
