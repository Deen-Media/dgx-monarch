"""Compare the clear offer with an actual empty-store quote at the margin."""
import json

import pytest

from classic_replay_helpers import decision as decision
from classic_replay_helpers import files as files
from classic_replay_helpers import ordered
from classic_replay_helpers import paired as paired
from classic_replay_helpers import replay as replay
from classic_replay_helpers import stock as stock
from dgx_monarch import capacity_agreement, capacity_fit, mesh_safety, old_model, residency_mode
from dgx_monarch.actor import actor_footprint, capacity_quote
from dgx_monarch.nodes import old_model_clear
from store_ensure_helpers import rig as rig
from test_classic_read_bound import partial as partial
from test_classic_stack_read import FLOOR, GIB, READ
from test_classic_stack_read import quote as quote
from test_classic_stack_read import swap as swap
from test_dual_open import A, B, X
from test_lora_backup_credit import BASE, NARROW, _b3_store, _fleet


def _slot(case, slot):
    if slot == "uncond":
        case.store.uncond, case.store.current = case.store.current, None
        case.spec["slot"] = slot


@pytest.mark.parametrize("slot", ["cond", "uncond"])
@pytest.mark.parametrize("unknown", [False, True])
@pytest.mark.parametrize("gap", [-1, 0, 1])
def test_clear_offer_respects_fresh_replay_and_strict_margin(partial, monkeypatch, slot, unknown, gap):
    _slot(partial, slot)
    if unknown:
        partial.spec["loras"].insert(1, {"name": NARROW, "strength": 0.3})
    other = _b3_store(stack=()).current
    other.base_key = ("previous.safetensors", ())
    other.request_key = (*other.base_key, (), other.quant_kind)
    other.resident_bytes = 2 * GIB
    other.base_patcher.model.model_loaded_weight_memory = other.resident_bytes
    other.base_patcher.backup.clear()
    other.active_patcher.patches.clear()
    setattr(partial.store, "uncond" if slot == "cond" else "current", other)
    room = FLOOR + READ - 1
    monkeypatch.setattr(actor_footprint, "arena_bytes", lambda: 0)
    first, = partial.ask(room)
    assert first.refuses() and first.measured["stack_read_bytes"] == READ
    cost = first.measured["cleared_required_bytes"]
    arena = cost - room - old_model.rank_gain(first) + old_model.CLEAR_MARGIN_BYTES + gap
    assert arena > 0
    monkeypatch.setattr(actor_footprint, "arena_bytes", lambda: arena)
    monkeypatch.setattr(old_model_clear, "card_possible", lambda _: True)
    row, = partial.ask(room)
    answers = _fleet(row)
    answers[1] = capacity_agreement.RankAnswer(1, "host1", tuple(partial.ask(250 * GIB)), box=answers[1].box)
    keep = old_model.named_in([partial.spec])
    with pytest.raises(mesh_safety.StockLoadCapacityError) as exc:
        capacity_agreement.decide(answers, 2, unet_name=BASE, keep=keep)
    offer = old_model.offer_of(exc.value)
    after = room + old_model.rank_gain(row) - old_model.CLEAR_MARGIN_BYTES
    partial.store.current = partial.store.uncond = None
    retry, = partial.ask(after)
    assert retry.measured["required_bytes"] == cost and retry.measured["headroom_bytes"] == gap
    assert retry.refuses() == (gap < 0)
    # The clear promise needs a strict surplus after the margin, even though an exact fit can load.
    assert bool(offer) == (gap > 0)
    if offer:
        box, = offer.boxes
        assert box.old_models == ("previous",)
        assert box.required_bytes == cost and box.cleared_bytes == after


def test_a_retained_second_slot_cannot_fund_a_clear(partial, monkeypatch):
    _slot(partial, "uncond")
    partial.store.current = _b3_store().current
    other = {"slot": "cond", "unet_name": BASE, "options": {},
             "loras": [{"name": n, "strength": s} for n, s in partial.store.current.lora_sig]}
    monkeypatch.setattr(actor_footprint, "arena_bytes", lambda: 200 * GIB)
    kept, short = partial.ask(READ + FLOOR - 1, other)
    assert kept.would_load == "reuse" and short.refuses()
    answer = capacity_agreement.RankAnswer(0, "a", (kept, short), box="head")
    assert old_model.fleet_offer([(answer, short)], [answer], BASE, frozenset({BASE})) is None


@pytest.mark.parametrize("slot", ["cond", "uncond"])
def test_managed_refusal_uses_no_classic_bake_for_a_clear(partial, monkeypatch, slot):
    _slot(partial, slot)
    held = partial.store._stored(slot)
    held.residency_rung = capacity_quote.RUNG_COMFY_MANAGED
    held.lora_sig = ()
    held.request_key = (*held.base_key, (), held.quant_kind)
    monkeypatch.setattr(residency_mode, "active", lambda: True)
    row, = partial.ask(FLOOR)
    assert row.refuses() and row.rung == capacity_quote.RUNG_COMFY_MANAGED
    with pytest.raises(residency_mode.ComfyManagedResidencyError, match="LoRA"):
        partial.ensure()
    assert not partial.opened and "stack_read_bytes" not in row.measured
    assert "cleared_required_bytes" not in row.measured
    assert old_model._numbers(row, frozenset()) == (row.measured["required_bytes"], FLOOR)
    assert old_model.fleet_offer([(_fleet(row)[0], row)], _fleet(row), BASE, frozenset({BASE})) is None


@pytest.mark.parametrize("old_gib,copy_free", [(2, False), (2, True), (12, True)])
@pytest.mark.parametrize("gap", [-1, 0, 1])
def test_prior_slot_cost_and_released_copy_enter_the_replay_once(partial, monkeypatch, old_gib, copy_free, gap):
    from dgx_monarch.actor import resident_ledger

    _slot(partial, "uncond")
    previous = _b3_store(stack=()).current
    previous.base_key = ("previous.safetensors", ())
    previous.request_key = (*previous.base_key, (), previous.quant_kind)
    previous.resident_bytes = old_gib * GIB
    previous.base_patcher.model.model_loaded_weight_memory = previous.resident_bytes
    previous.base_patcher.backup.clear()
    previous.active_patcher.patches.clear()
    partial.store.current = previous
    monkeypatch.setattr(resident_ledger, "drop_copies_nothing", lambda *args: copy_free)
    monkeypatch.setattr(old_model_clear, "card_possible", lambda name: True)
    first = "earlier.safetensors"
    with (partial.path.parent.parent / first).open("wb") as handle:
        handle.truncate(GIB)
    earlier = {"slot": "cond", "unet_name": first, "options": {}, "loras": []}
    prior = capacity_fit.stock_required_bytes(GIB)
    prior_net = max(prior - (previous.resident_bytes if copy_free else 0), 0)
    room = prior_net + FLOOR + READ - 1
    monkeypatch.setattr(actor_footprint, "arena_bytes", lambda: 0)
    before, target = partial.ask(room, earlier)
    assert not before.refuses() and before.measured["required_bytes"] == prior_net
    assert before.measured.get("credit_bytes", 0) == (previous.resident_bytes if copy_free else 0)
    assert target.refuses() and target.measured["headroom_bytes"] == -1
    cost = target.measured["cleared_required_bytes"]
    arena = cost + prior - room - old_model.rank_gain(target) + old_model.CLEAR_MARGIN_BYTES + gap
    assert arena > 0
    monkeypatch.setattr(actor_footprint, "arena_bytes", lambda: arena)
    head = tuple(partial.ask(room, earlier))
    peer = tuple(partial.ask(300 * GIB, earlier))
    answers = [capacity_agreement.RankAnswer(0, "a", head, box="head"),
               capacity_agreement.RankAnswer(1, "b", peer, box="sibling")]
    with pytest.raises(mesh_safety.StockLoadCapacityError) as exc:
        capacity_agreement.decide(answers, 2, unet_name=first, keep=frozenset({first, BASE}))
    offer = old_model.offer_of(exc.value)
    after = room + old_model.rank_gain(head[1]) - old_model.CLEAR_MARGIN_BYTES
    partial.store.current = partial.store.uncond = None
    replay_first, replay_second = partial.ask(after, earlier)
    assert replay_first.measured["required_bytes"] == prior
    assert replay_second.measured["required_bytes"] == cost
    assert replay_second.measured["headroom_bytes"] == gap
    assert replay_second.refuses() == (gap < 0)
    assert bool(offer) == (gap > 0)
    if offer:
        box, = offer.boxes
        assert box.required_bytes - box.cleared_bytes == -gap
        assert box.old_models == ("previous",)


@pytest.mark.parametrize("later_gib", [1, 30])
@pytest.mark.parametrize("permitted", [True, False])
def test_replay_reprices_the_second_slot_after_the_actual_bake(replay, later_gib, permitted):
    specs = ordered()
    replay.sizes.update({B: later_gib * GIB, X: READ // 3})
    replay.held(True, 2 * GIB)
    room = FLOOR + READ - 1
    unsealed = replay.raw(specs, room, True)[0]["measured"]
    assert unsealed["cleared_required_bytes"] == unsealed["cleared_classic_bytes"]
    first, second = replay.run(specs, room, allowed=permitted)
    assert second.slot == "uncond" and second.measured["mem_available_bytes"] == -1
    assert first.refuses() and first.measured["stack_read_bytes"] == READ
    cost = first.measured["cleared_required_bytes"]
    second_need = capacity_fit.stock_required_bytes(later_gib * GIB)
    arena = cost + second_need - room - old_model.rank_gain(first) + old_model.CLEAR_MARGIN_BYTES + 1
    assert arena > 0
    replay.arena = arena
    head = tuple(capacity_quote.RankPrice.from_row(json.loads(json.dumps(row.to_row())))
                 for row in replay.run(specs, room, allowed=permitted))
    assert head[0].measured["cleared_classic_bytes"] >= cost
    assert "cleared_classic_bytes" not in head[1].measured
    peer = replay.peer
    answers = [capacity_agreement.RankAnswer(0, "a", head, box="head"),
               capacity_agreement.RankAnswer(1, "b", peer, box="sibling")]
    with pytest.raises(mesh_safety.StockLoadCapacityError) as exc:
        capacity_agreement.decide(answers, 2, unet_name=A, keep=frozenset({A, B}))
    offer = old_model.offer_of(exc.value)
    assert bool(offer) == bool(old_model.offer_of(replay.error))
    after = room + old_model.rank_gain(head[0]) - old_model.CLEAR_MARGIN_BYTES
    replay.clear()
    replay_first, replay_second = replay.run(specs, after, allowed=permitted)
    assert replay_second.measured["required_bytes"] == second_need
    assert replay_first.measured["bake"] == ("in_place" if permitted and later_gib == 1 else "classic")
    assert bool(offer) == (not replay_first.refuses() and not replay_second.refuses())
    if offer:
        assert offer.boxes[0].required_bytes == replay_first.measured["required_bytes"] + second_need
    # Missing or contradictory first-slot evidence cannot support a card.
    for value in (None, True, -1, cost - 1, 1 << 63, "unknown"):
        raw = head[0].to_row()
        if value is None:
            del raw["measured"]["cleared_classic_bytes"]
        else:
            raw["measured"]["cleared_classic_bytes"] = value
        altered = capacity_quote.RankPrice.from_row(raw)
        answer = capacity_agreement.RankAnswer(0, "a", (altered, head[1]), box="head")
        assert old_model.fleet_offer([(answer, altered)], [answer, answers[1]], A, frozenset({A, B})) is None
