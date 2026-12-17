"""Use the actual agreement request when checking a clear or a malformed reply."""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from classic_replay_helpers import decision as decision
from classic_replay_helpers import files as files
from classic_replay_helpers import ordered
from classic_replay_helpers import paired as paired
from classic_replay_helpers import replay as replay
from classic_replay_helpers import stock as stock
from dgx_monarch import (
    capacity_agreement,
    capacity_classic_bake,
    capacity_fit,
    consent_observe,
    mesh_safety,
    old_model,
    residency_mode,
)
from dgx_monarch.actor import capacity_quote, model_store, worker_capacity
from store_ensure_helpers import rig as rig
from test_classic_clear_evidence import stale as stale
from test_classic_read_bound import partial as partial
from test_classic_stack_read import FLOOR, GIB, READ, request_cast
from test_classic_stack_read import quote as quote
from test_classic_stack_read import swap as swap
from test_lora_backup_credit import BF16_BYTES


def _agree(case, monkeypatch, room, *, specs=None, eager=False, permission=False, edit=None, expected=None):
    specs = specs or [case.spec]
    handle = SimpleNamespace(world=2, workers=object(),
                             active_worker_args={"lora_low_rss": case.store.lora_low_rss,
                                                 "slab_weights": case.store.slab_weights})
    replies = []
    observed = []

    def collect(fleet, request, world, *, deadline_s):
        assert handle is fleet and world == 2 and request["specs"] == specs
        assert request["in_place_bake_proven"] is (permission is True and not eager)
        for rank, budget in enumerate((room, 300 * GIB)):
            with monkeypatch.context() as patch:
                patch.setattr(case.worker, "rank", rank)
                patch.setattr(mesh_safety, "mem_available_bytes", lambda n=budget: n)
                reply = json.loads(json.dumps(worker_capacity.quote(case.worker, request)))
            if edit:
                edit(rank, reply["quotes"])
            replies.append(capacity_agreement._answer_from(
                rank, reply, 0, slots=[item["slot"] for item in specs], world=world))
        return replies

    def run():
        if eager:
            spec, = specs
            capacity_agreement.agree_load(handle, spec["unet_name"], spec["options"], spec["loras"], spec["slot"])
        else:
            request = {"model": specs[0], capacity_classic_bake.IN_PLACE_BAKE_PROVEN: permission}
            if len(specs) > 1:
                request["uncond_model"] = specs[1]
            capacity_agreement.agree_sample(handle, request)

    monkeypatch.setattr(capacity_agreement, "collect", collect)
    monkeypatch.setattr(consent_observe, "observe_refusal", lambda exc, args: observed.append(exc))
    if expected is None:
        run()
        assert not observed
        return None
    with pytest.raises(expected) as exc:
        run()
    assert observed == [exc.value]
    return old_model.offer_of(exc.value)


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("mode", ["honest", "lost", "bare", "permission", "truthy", "unaffordable"])
def test_stack_proof_belongs_to_this_request(stale, monkeypatch, eager, mode):
    with stale.path.open("wb") as handle:
        handle.truncate(GIB)
    room = FLOOR + 3 * GIB - 1
    permission = 1 if mode == "truthy" else mode == "permission"
    permitted = permission is True and not eager
    before, = stale.ask(room, proven=permitted)
    assert before.refuses() and before.measured["credit_bytes"] == BF16_BYTES
    classic, = stale.ask(room)
    full = classic.measured["cleared_required_bytes"]
    bare = capacity_fit.stock_required_bytes(BF16_BYTES)
    assert bare < full and before.measured["cleared_required_bytes"] == (bare if permitted else full)
    after = full + 1 if mode == "honest" else bare + 1
    stale.arena = after - room - old_model.rank_gain(before) + old_model.CLEAR_MARGIN_BYTES

    def edit(rank, rows):
        if rank:
            return
        block = rows[0]["measured"]
        if mode == "lost":
            for key in list(block):
                if key.startswith("cleared_"):
                    del block[key]
        if mode in ("bare", "truthy"):
            block["cleared_required_bytes"] = bare

    offer = _agree(stale, monkeypatch, room, permission=permission, eager=eager, edit=edit,
                   expected=mesh_safety.StockLoadCapacityError)
    stale.store.current = stale.store.uncond = None
    retry, = stale.ask(after, proven=permitted)
    assert retry.refuses() == (not permitted and mode != "honest")
    assert bool(offer) == (not retry.refuses())
    if offer:
        assert offer.boxes[0].required_bytes == retry.measured["required_bytes"]


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("gap", [-1, 0, 1])
@pytest.mark.parametrize("permitted", [False, True])
def test_replay_uses_the_requested_order_and_only_the_granted_alternative(
        replay, first, gap, permitted):
    specs = ordered(first)
    replay.held(first, 10 * GIB)
    debit = capacity_fit.stock_required_bytes(GIB)
    room = FLOOR + (0 if first else debit)
    unsealed = replay.raw(specs, room, True)[int(not first)]["measured"]
    assert unsealed["cleared_required_bytes"] == unsealed["cleared_classic_bytes"]
    head = replay.run(specs, room, allowed=permitted)
    priced = head[int(not first)]
    assert priced.refuses() and priced.measured["cleared_stack_bytes"] == 3 * GIB
    assert (priced.measured["cleared_required_bytes"] < unsealed["cleared_classic_bytes"]) is permitted
    need = priced.measured["cleared_required_bytes"] + debit
    after = need + gap
    replay.arena = after - room - old_model.rank_gain(priced) + old_model.CLEAR_MARGIN_BYTES
    replay.run(specs, room, allowed=permitted)
    assert isinstance(replay.error, mesh_safety.StockLoadCapacityError)
    offer = old_model.offer_of(replay.error)
    replay.clear()
    retry = replay.run(specs, after, allowed=permitted)
    assert retry[int(first)].measured["required_bytes"] == debit
    if gap >= 0:
        assert sum(row.measured["required_bytes"] for row in retry) == need
    assert any(row.refuses() for row in retry) == (gap < 0)
    assert bool(offer) == (gap > 0)
    if offer:
        assert offer.boxes[0].required_bytes == need


@pytest.mark.parametrize("eager", [True, False])
@pytest.mark.parametrize("mode", ["stock", "slab"])
@pytest.mark.parametrize("malformed", [True, False, [], "truthy", {}, None, "bytes", "missing", "shape", "flag", "probe",
                                      "overflow", "slot", "checkpoint", "priced"])
@pytest.mark.parametrize("available", [FLOOR, 300 * GIB])
def test_unreadable_price_is_unavailable_even_beside_another_short_rank(
        stale, monkeypatch, mode, malformed, available, eager):
    stale.store.current = None
    stale.spec["loras"] = []
    slab = mode == "slab"
    if slab:
        stale.store.lora_low_rss = stale.store.slab_weights = True
        monkeypatch.setattr(model_store, "_slab_capable_path", lambda path: True)

    def edit(rank, rows):
        if rank == 1:
            row, = rows
            assert row["use_slab"] is slab and row["priced"] and row["verdict"] == "fits"
            key = "slab_measured" if slab else "measured"
            if malformed == "bytes":
                row[key]["required_bytes"] = True
            elif malformed == "shape":
                row[key]["mem_available_bytes"] = []
            elif malformed == "flag":
                row[key]["applies"] = 1
            elif malformed == "probe":
                row[key]["probe"] = "wrong"
            elif malformed == "overflow":
                row[key]["required_bytes"] = 1 << 63
            elif malformed == "slot":
                row["slot"] = []
            elif malformed == "checkpoint":
                row["checkpoint_bytes"] = True
            elif malformed == "priced":
                row["priced"] = "true"
            elif malformed == "missing":
                del row[key]["required_bytes"]
            else:
                row[key] = malformed

    assert _agree(stale, monkeypatch, available, edit=edit, eager=eager,
                  expected=capacity_agreement.FleetQuoteUnavailableError) is None


@pytest.mark.parametrize("cast", [True, False])
@pytest.mark.parametrize("dominant", ["placement", "reads"])
@pytest.mark.parametrize("drift", [-2, 0, 2])
def test_a_second_fit_must_price_the_original_copy(stale, monkeypatch, cast, dominant, drift):
    if cast:
        request_cast(stale, monkeypatch)
    if dominant == "placement":
        with stale.path.open("wb") as handle:
            handle.truncate(GIB)
    room = FLOOR + (READ if dominant == "reads" else 3 * GIB) - 1
    before, = stale.ask(room)
    assert before.refuses() and bool(before.measured.get("stack_read_bytes")) == (dominant == "reads")
    need = before.measured["cleared_required_bytes"]
    stale.arena = need - room - old_model.rank_gain(before) + old_model.CLEAR_MARGIN_BYTES + 3
    probe = capacity_fit.stock_load_fit
    calls = []

    def second(path, options):
        fit = probe(path, options)
        calls.append(fit)
        return replace(fit, cast_bytes=fit.cast_bytes + drift) if len(calls) == 2 else fit

    with monkeypatch.context() as patch:
        patch.setattr(capacity_fit, "stock_load_fit", second)
        offer = _agree(stale, patch, room, expected=mesh_safety.StockLoadCapacityError)
    assert len(calls) >= 2
    assert bool(offer) == (drift == 0)
    if offer:
        assert offer.boxes[0].required_bytes == need


@pytest.mark.parametrize("kind", ["no_claim", "reuse", "unpriced", "slab_refusal"])
def test_legitimate_absent_measurements_preserve_their_verdict(kind):
    refusing = kind == "slab_refusal"
    decision = "refuse" if refusing else ("fits" if kind == "reuse" else kind)
    row = capacity_quote.RankPrice(
        decision, "explicit" if refusing else "stock_fits", use_slab=refusing,
        priced=False, would_load="reuse" if kind == "reuse" else "fresh",
        reason="test").to_row()
    answers = [capacity_agreement._answer_from(
        i, {"rank": i, "world": 2, "host": f"host{i}", "setup": True, "quotes": [row]}, 0) for i in range(2)]
    assert all(not answer.silent for answer in answers)
    if refusing:
        with pytest.raises(capacity_agreement.FleetCapacityError):
            capacity_agreement.decide(answers, 2)
    else:
        capacity_agreement.decide(answers, 2)


@pytest.mark.parametrize("route", ["plain", "low_rss", "equal", "moved"])
@pytest.mark.parametrize("gap", [0, 1])
def test_real_affordable_reloads_without_an_unsupported_discount(stale, monkeypatch, route, gap):
    if route == "plain":
        stale.spec["loras"] = []
    if route == "low_rss":
        stale.store.lora_low_rss = True
    if route == "equal":
        stale.path.write_bytes(b"")
        monkeypatch.setattr(capacity_classic_bake, "_patched", lambda *args: [])
    if route == "moved":
        stale.store.current.artifact_identity = {"artifacts": [{"signature": "old"}]}
        with stale.path.open("wb") as handle:
            handle.truncate(GIB)
    else:
        stale.store.current = None
    room = FLOOR
    permission = route == "moved"
    row, = stale.ask(room, proven=permission)
    assert row.refuses()
    full = capacity_fit.stock_required_bytes(BF16_BYTES)
    if route == "moved":
        assert row.measured["bake"] == "classic"
        assert row.measured["cleared_required_bytes"] == full
    if route == "equal":
        assert row.measured["cleared_required_bytes"] == full
        assert row.measured["cleared_stack_bytes"] == 0
    if route in ("plain", "low_rss"):
        assert "cleared_required_bytes" not in row.measured
    stale.arena = full + gap - room - old_model.rank_gain(row) + old_model.CLEAR_MARGIN_BYTES
    offer = _agree(stale, monkeypatch, room, permission=permission, expected=mesh_safety.StockLoadCapacityError)
    stale.store.current = stale.store.uncond = None
    fresh, = stale.ask(full + gap, proven=permission)
    assert not fresh.refuses() and fresh.measured["required_bytes"] == full
    if route == "moved":
        assert fresh.measured["bake"] == "in_place"
    assert bool(offer) == (gap > 0)
    if offer:
        assert offer.boxes[0].required_bytes == full


@pytest.mark.parametrize("slot", ["cond", "uncond"])
def test_a_managed_stack_cannot_become_replayable_by_deleting_an_optional_field(stale, monkeypatch, slot):
    stale.store.current = None
    stale.store.uncond.residency_rung = capacity_quote.RUNG_COMFY_MANAGED
    if slot == "uncond":
        stale.store.current, stale.store.uncond = stale.store.uncond, None
    stale.spec["slot"] = slot
    stale.arena = 200 * GIB
    monkeypatch.setattr(residency_mode, "active", lambda: True)

    def edit(rank, rows):
        row, = rows
        assert row["rung"] == capacity_quote.RUNG_COMFY_MANAGED
        del row["measured"]["clear_blocked"]

    offer = _agree(stale, monkeypatch, FLOOR, eager=True, edit=edit, expected=mesh_safety.StockLoadCapacityError)
    assert offer is None
    stale.store.current = stale.store.uncond = None
    with pytest.raises(residency_mode.ComfyManagedResidencyError, match="LoRA"):
        stale.ensure()


@pytest.mark.parametrize("first", [True, False])
def test_the_wrong_slot_cannot_supply_a_missing_proof(stale, monkeypatch, first):
    with stale.path.open("wb") as handle:
        handle.truncate(GIB)
    name = "next.safetensors"
    with (stale.path.parent.parent / name).open("wb") as handle:
        handle.truncate(GIB)
    plain = {"unet_name": name, "slot": "uncond" if first else "cond", "options": {}, "loras": []}
    if first:
        prior = stale.spec.copy()
        stale.spec.update(plain)
    else:
        prior = plain
        stale.spec["slot"] = "uncond"
        stale.store.current, stale.store.uncond = stale.store.uncond, stale.store.current
    stale.arena = 200 * GIB

    def edit(rank, rows):
        if not rank:
            left, right = rows if first else rows[::-1]
            for key in list(left["measured"]):
                if key.startswith("cleared_"):
                    right["measured"][key] = left["measured"].pop(key)

    offer = _agree(stale, monkeypatch, FLOOR, specs=[prior, stale.spec], edit=edit,
                   expected=mesh_safety.StockLoadCapacityError)
    assert offer is None
