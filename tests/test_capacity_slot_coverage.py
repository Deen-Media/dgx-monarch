"""Every rank prices every slot it will hold, through the production door.

A cond and uncond request on a fleet where every rank holds every slot must see
both slots in each rank's reply; under the split two-machine CFG preset
(dm-cfg2) each slot must come from the rank that holds it. A reply that leaves
a slot unpriced refuses as a rank that could not answer, before any price is
weighed, and the refusal says why and that nothing was loaded.
"""
from __future__ import annotations

import dataclasses
import types

import pytest

from dgx_monarch import box_names, capacity_agreement, capacity_reply
from dgx_monarch.actor import capacity_quote, sample_protocol
from dgx_monarch.capacity_agreement import (
    FleetCapacityError,
    FleetQuoteUnavailableError,
    RankAnswer,
)
from dgx_monarch.topology import Topology

_SPLIT = Topology(cfg=2, world=2)
_PAIR_REQUEST = capacity_agreement.quote_request([
    {"unet_name": "cond.safetensors", "slot": "cond"},
    {"unet_name": "uncond.safetensors", "slot": "uncond"}])


def _row(slot: str, verdict: str = capacity_quote.VERDICT_FITS) -> capacity_quote.RankPrice:
    return capacity_quote.RankPrice(slot=slot, verdict=verdict, rung="stock_fits",
                                    checkpoint_bytes=100, use_slab=False, priced=True)


def _answer(rank: int, *slots: str, verdict: str = capacity_quote.VERDICT_FITS) -> RankAnswer:
    return RankAnswer(rank, f"host{rank}", tuple(_row(slot, verdict) for slot in slots),
                      elapsed_s=0.01, box=box_names.HEAD if rank == 0 else box_names.SIBLING)


def _agree(monkeypatch, answers, *, topology=None, request=_PAIR_REQUEST):
    handle = types.SimpleNamespace(world=2, workers=object(), active_worker_args={},
                                   topology=topology)
    monkeypatch.setattr(capacity_agreement, "collect", lambda *_a, **_k: answers)
    capacity_agreement.agree_or_refuse(handle, request, unet_name="cond.safetensors")


def test_a_pair_request_priced_cond_only_on_every_rank_refuses_at_the_production_door(monkeypatch):
    with pytest.raises(FleetQuoteUnavailableError) as raised:
        _agree(monkeypatch, [_answer(0, "cond"), _answer(1, "cond")])
    text = str(raised.value)
    assert "returned no price for the requested uncond slot. " in text
    assert capacity_agreement._NOTHING_LOADED in text
    assert "A Worker of another build" in text  # the cause, so the operator has a way forward


def test_outside_the_split_preset_every_rank_prices_every_slot(monkeypatch):
    # One rank answering both slots does not cover the other rank's uncond load.
    with pytest.raises(FleetQuoteUnavailableError, match="the head returned no price for the requested uncond"):
        _agree(monkeypatch, [_answer(0, "cond"), _answer(1, "cond", "uncond")])
    _agree(monkeypatch, [_answer(0, "cond", "uncond"), _answer(1, "cond", "uncond")])
    # The split shape is a gap anywhere but under the split preset, including FSDP on cfg2.
    with pytest.raises(FleetQuoteUnavailableError):
        _agree(monkeypatch, [_answer(0, "cond"), _answer(1, "uncond")])
    with pytest.raises(FleetQuoteUnavailableError):
        _agree(monkeypatch, [_answer(0, "cond"), _answer(1, "uncond")],
               topology=Topology(cfg=2, world=2, fsdp=True))


def test_under_the_split_preset_each_slot_comes_from_the_rank_that_holds_it(monkeypatch):
    _agree(monkeypatch, [_answer(0, "cond"), _answer(1, "uncond")], topology=_SPLIT)
    with pytest.raises(FleetQuoteUnavailableError, match="the sibling returned no price for the requested uncond"):
        _agree(monkeypatch, [_answer(0, "cond", "uncond"), _answer(1, "cond")], topology=_SPLIT)
    with pytest.raises(FleetQuoteUnavailableError, match="the head returned no price for the requested cond"):
        _agree(monkeypatch, [_answer(0, "uncond"), _answer(1, "uncond")], topology=_SPLIT)
    # A one-model load under the preset runs on every rank, so every rank prices it.
    one = capacity_agreement.quote_request([{"unet_name": "cond.safetensors", "slot": "cond"}])
    with pytest.raises(FleetQuoteUnavailableError, match="the sibling returned no price for the requested cond"):
        _agree(monkeypatch, [_answer(0, "cond"), _answer(1, "uncond")], topology=_SPLIT, request=one)


def test_a_slot_gap_refuses_before_a_rank_that_cannot_fit(monkeypatch):
    """A rank's verdict covers only the rows it sent, so a gap is reported first."""
    refusing = [_answer(0, "cond", verdict=capacity_quote.VERDICT_REFUSE), _answer(1, "cond")]
    with pytest.raises(FleetQuoteUnavailableError) as raised:
        _agree(monkeypatch, refusing)
    assert not isinstance(raised.value, FleetCapacityError)


@pytest.mark.parametrize(("topology", "owners"), [
    (Topology(cfg=2, world=2), {"cond": 0, "uncond": 1}),
    (None, None),
    (Topology(dp=2, world=2), None),
    (Topology(ulysses=2, world=2), None),
    (Topology(cfg=2, world=2, fsdp=True), None),
    (Topology(cfg=2, dp=2, world=4), None),
    (types.SimpleNamespace(cfg="two"), None),
])
def test_slot_owners_mirrors_the_workers_split_preset_test(topology, owners):
    assert capacity_reply.slot_owners(topology, _PAIR_REQUEST) == owners
    if isinstance(topology, Topology):  # the Worker holds the axes the driver pushed, never an unread one
        worker = types.SimpleNamespace(topology=dataclasses.asdict(topology), world=topology.world)
        assert sample_protocol._dual_model_cfg2_topology(worker) is (owners is not None)
    one = capacity_agreement.quote_request([{"unet_name": "a.safetensors", "slot": "uncond"}])
    assert capacity_reply.slot_owners(topology, one) is None


def test_swapped_owners_surplus_and_repeated_requests_refuse_before_shortfall(monkeypatch):
    """Swapped dm-cfg2 owners, surplus slots, and repeated-slot shortfalls refuse unavailable."""
    # Swapped owners under split cfg2 (rank 0 priced uncond, rank 1 priced cond) refuses unavailable.
    with pytest.raises(FleetQuoteUnavailableError, match="the head returned no price for the requested cond"):
        _agree(monkeypatch, [_answer(0, "uncond", verdict=capacity_quote.VERDICT_REFUSE),
                             _answer(1, "cond")], topology=_SPLIT)

    # Repeated cond request (2 cond specs) answered only once refuses before capacity shortfall.
    repeated = capacity_agreement.quote_request([
        {"unet_name": "a.safetensors", "slot": "cond"},
        {"unet_name": "b.safetensors", "slot": "cond"},
    ])
    with pytest.raises(FleetQuoteUnavailableError) as exc:
        _agree(monkeypatch, [_answer(0, "cond", verdict=capacity_quote.VERDICT_REFUSE),
                             _answer(1, "cond", "cond")], request=repeated)
    assert not isinstance(exc.value, FleetCapacityError)

    # Surplus unasked slot in reply triggers inventory_problem.
    assert capacity_reply.inventory_problem(
        {"world": 2}, ["cond", "uncond"], slots={"cond": 1}, world=2
    ) == "returned a quote row for a slot this request did not ask for"
    assert capacity_reply.inventory_problem(
        {"world": "2"}, ["cond"], slots={"cond": 1}, world=2
    ) == "did not report a valid fleet world size"
