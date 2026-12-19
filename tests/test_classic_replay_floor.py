"""A classic reload charges the files and either zero or at least one fixed bake."""
import json
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_agreement as agreement
from dgx_monarch import capacity_classic_bake as bake
from dgx_monarch import capacity_fit, capacity_question, consent_observe, mesh_safety, old_model
from dgx_monarch.actor import capacity_quote
from dgx_monarch.nodes import old_model_clear

GIB = 1 << 30
FILES = GIB
FLOOR = capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
ROOM = FLOOR + FILES + 1
MINIMUM = 2 * GIB
FULL = MINIMUM + 7_864_320
NAME = "base.safetensors"
# At this width the in-place price exceeds placement plus files by one byte.
# Increasing the width by one makes the two prices coincide.
SIZE = 1_952_257_861


def _prices(monkeypatch, size, weights, allowed):
    monkeypatch.setattr(bake, "stack_bytes", lambda stack, resolve: FILES)
    monkeypatch.setattr(bake, "_patched", lambda path, stack, resolve: weights)
    fresh = capacity_fit.StockFit(False, True, size, ROOM)
    return bake.cleared_prices(fresh, NAME, [("patch", 1.0)], pytest.fail, in_place=allowed)


def _answer(rank, handle, request, size, least, classic, gain):
    room = 30 * GIB + FLOOR if rank else ROOM
    held = capacity_fit.StockFit(bool(rank), True, size, room, credit_bytes=size)
    assert held.fits is (room >= held.required_bytes)
    measured = held.measured()
    if not rank:
        measured.update(cleared_required_bytes=least, cleared_classic_bytes=classic,
                        cleared_stack_bytes=FILES)
    row = capacity_quote.RankPrice(
        "fits" if rank else "refuse", capacity_quote.RUNG_STOCK_FITS, priced=True,
        measured=measured, would_load="swap", checkpoint_bytes=size, slot="cond",
        holds_resident={"cond": "stock", "uncond": "stock"},
        resident_names={"cond": NAME, "uncond": "other.safetensors"},
        resident_bytes={"cond": size, "uncond": GIB}, arena_bytes=gain - size - GIB,
    )
    assert row.arena_bytes > 0 and old_model.rank_gain(row) == gain
    reply = {"rank": rank, "world": 2, "setup": True, "host": "virtual", "quotes": [row.to_row()]}
    question = capacity_question.Question.for_rank(handle, request, rank)
    assert question.in_place is request["in_place_bake_proven"]
    answer = agreement._answer_from(rank, json.loads(json.dumps(reply)), 0,
                                    slots=["cond"], world=2, question=question)
    assert not answer.silent
    price, = answer.quotes
    assert price.measured == measured and price.refuses() is (rank == 0)
    return answer


def _check(monkeypatch, caller, size, least, classic, gap, supported):
    allowed = caller == "authorized"
    handle = SimpleNamespace(world=2, workers=object(),
                             active_worker_args={"slab_weights": False, "lora_low_rss": False})
    stack = [("patch", 1.0)]
    spec = {"unet_name": NAME, "options": {}, "loras": stack, "slot": "cond"}
    gain = least + gap + old_model.CLEAR_MARGIN_BYTES - ROOM
    observed = []
    cards = []

    def collect(fleet, request, world, *, deadline_s):
        assert fleet is handle and world == 2 and request["specs"] == [spec]
        assert request["in_place_bake_proven"] is allowed
        return [_answer(rank, fleet, request, size, least, classic, gain) for rank in range(world)]

    def card_possible(name):
        cards.append(name)
        return True

    monkeypatch.setattr(agreement, "collect", collect)
    monkeypatch.setattr(agreement, "_log_fleet", lambda answers, outcome: None)
    monkeypatch.setattr(consent_observe, "observe_refusal", lambda exc, args: observed.append(exc))
    monkeypatch.setattr(old_model_clear, "card_possible", card_possible)
    with pytest.raises(mesh_safety.StockLoadCapacityError) as caught:
        if caller == "eager":
            agreement.agree_load(handle, NAME, {}, stack, "cond")
        else:
            agreement.agree_sample(handle, {"model": spec, bake.IN_PLACE_BAKE_PROVEN: allowed})
    assert observed == [caught.value]
    offer = old_model.offer_of(caught.value)
    if supported and gap > 0:
        assert offer is not None and cards == [NAME]
        box, = offer.boxes
        assert (box.available_bytes, box.required_bytes, box.gain_bytes) == (ROOM, least, gain)
        assert box.cleared_bytes == least + gap
    else:
        assert offer is None
        assert isinstance(caught.value, agreement.FleetCapacityError)
        assert cards == []


@pytest.mark.parametrize("caller", ["eager", "sample", "authorized"])
@pytest.mark.parametrize("gap", [-1, 0, 1])
@pytest.mark.parametrize("term", [0, 1, MINIMUM - 1, MINIMUM, FULL])
def test_equal_prices_need_a_possible_classic_charge(monkeypatch, caller, gap, term):
    base = capacity_fit.stock_required_bytes(SIZE) + FILES
    assert base + 1 == FLOOR + SIZE + FILES + bake.IN_PLACE_BAKE_FIXED_BYTES
    assert bake.CLASSIC_BAKE_FIXED_BYTES == MINIMUM
    possible = {0: [], MINIMUM: [(bake.PLAIN_FP8, 1024)], FULL: [(bake.OTHER, 1024)]}
    # Keep both fields equal even when the request permits a cheaper alternative.
    # Permission alone does not establish that the Worker used the discount.
    price = base + term
    if term in possible:
        assert _prices(monkeypatch, SIZE, possible[term], False) == (price, price)
    _check(monkeypatch, caller, SIZE, price, price, gap, term in possible)


@pytest.mark.parametrize("caller", ["eager", "sample", "authorized"])
@pytest.mark.parametrize("gap", [-1, 0, 1])
@pytest.mark.parametrize("coincident", [False, True])
def test_real_bare_price_needs_permission_only_for_a_discount(monkeypatch, caller, gap, coincident):
    size = SIZE + int(coincident)
    base = capacity_fit.stock_required_bytes(size) + FILES
    weights = [] if coincident else [(bake.OTHER, 1024)]
    least, classic = _prices(monkeypatch, size, weights, True)
    assert least == FLOOR + size + FILES + bake.IN_PLACE_BAKE_FIXED_BYTES
    assert classic == base + (0 if coincident else FULL)
    assert (least == classic) is coincident
    _check(monkeypatch, caller, size, least, classic, gap, coincident or caller == "authorized")
