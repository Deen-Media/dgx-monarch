"""A clear needs a price for the load the Worker can actually make."""
import json
import os
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_agreement, capacity_fit, mesh_safety, old_model, residency_mode
from dgx_monarch.actor import actor_footprint, capacity_quote, worker_capacity
from dgx_monarch.nodes import old_model_clear
from store_ensure_helpers import rig as rig
from test_classic_read_bound import partial as partial
from test_classic_stack_read import FLOOR, GIB, READ, request_cast
from test_classic_stack_read import quote as quote
from test_classic_stack_read import swap as swap
from test_lora_backup_credit import BASE, BF16_BYTES, _b3_store


@pytest.fixture
def stale(partial, monkeypatch):
    previous = _b3_store(stack=()).current
    previous.base_key = ("previous.safetensors", ())
    previous.request_key = (*previous.base_key, (), previous.quant_kind)
    previous.resident_bytes = 10 * GIB
    previous.base_patcher.model.model_loaded_weight_memory = previous.resident_bytes
    previous.base_patcher.backup.clear()
    previous.active_patcher.patches.clear()
    partial.store.uncond = previous
    partial.arena = 0
    monkeypatch.setattr(actor_footprint, "arena_bytes", lambda: partial.arena)
    monkeypatch.setattr(old_model_clear, "card_possible", lambda _: True)
    return partial


def _answer(rank, row):
    reply = {"rank": rank, "world": 2, "setup": True, "host": f"host{rank}", "quotes": [row]}
    answer = capacity_agreement._answer_from(rank, json.loads(json.dumps(reply)), 0, slots=["cond"], world=2)
    assert not answer.silent
    return answer


def _offer(row, peer):
    with pytest.raises(mesh_safety.StockLoadCapacityError) as exc:
        capacity_agreement.decide([_answer(0, row), _answer(1, peer.to_row())], 2, unet_name=BASE,
                                  keep=frozenset({BASE}), requested={"cond": 1})
    return old_model.offer_of(exc.value)


@pytest.mark.parametrize("mode", ["plain", "placement", "read", "cast"])
@pytest.mark.parametrize("gap", [-1, 0, 1])
def test_real_replay_at_the_margin_and_after_a_failed_second_probe(stale, monkeypatch, mode, gap):
    if mode == "plain":
        stale.store.current = None
        stale.spec["loras"] = []
    if mode == "placement":
        with stale.path.open("wb") as handle:
            handle.truncate(GIB)
    if mode == "cast":
        _, payload = request_cast(stale, monkeypatch)
    reading = mode in ("read", "cast")
    room = FLOOR + (READ if reading else 3 * GIB) - 1
    first, = stale.ask(room)
    assert first.refuses()
    if mode == "plain":
        assert "cleared_required_bytes" not in first.measured
        cost = capacity_fit.stock_required_bytes(BF16_BYTES)
    else:
        assert bool(first.measured.get("stack_read_bytes")) == reading
        if mode == "cast":
            assert first.measured["cast_bytes"] == 2 * payload
        cost = first.measured["cleared_required_bytes"]
    stale.arena = cost - room - old_model.rank_gain(first) + old_model.CLEAR_MARGIN_BYTES + gap
    assert stale.arena > 0
    peer, = stale.ask(300 * GIB)
    row, = stale.ask(room)
    assert bool(_offer(row.to_row(), peer)) == (gap > 0)
    after = room + old_model.rank_gain(row) - old_model.CLEAR_MARGIN_BYTES
    if mode != "plain":
        size = os.path.getsize
        fit = capacity_fit.stock_load_fit
        calls = []

        def unavailable(path, options):
            calls.append(path)
            if len(calls) != 2:
                return fit(path, options)

            def missing(name):
                if name == path:
                    raise OSError("cannot size the checkpoint for a clear")
                return size(name)

            with monkeypatch.context() as patch:
                patch.setattr(os.path, "getsize", missing)
                return fit(path, options)

        with monkeypatch.context() as patch:
            patch.setattr(capacity_fit, "stock_load_fit", unavailable)
            failed, = stale.ask(room)
        assert len(calls) == 2 and failed.refuses()
        assert "cleared_required_bytes" not in failed.measured
        assert _offer(failed.to_row(), peer) is None
    stale.store.current = stale.store.uncond = None
    replay, = stale.ask(after)
    assert replay.measured["required_bytes"] == cost
    assert replay.measured["headroom_bytes"] == gap
    assert replay.refuses() == (gap < 0)


@pytest.mark.parametrize("read", [False, True])
@pytest.mark.parametrize("loss", ["missing", "floor", "reads", "short", "overflow", "boolean", "negative",
                                  "no_stack", "invalid_stack", "mismatch", "blocked", "contradiction"])
def test_a_malformed_fresh_price_cannot_fall_back_to_the_held_price(stale, read, loss):
    if not read:
        with stale.path.open("wb") as handle:
            handle.truncate(GIB)
    stale.arena = 200 * GIB
    row, = stale.ask(FLOOR)
    peer, = stale.ask(300 * GIB)
    assert row.refuses() and bool(row.measured.get("stack_read_bytes")) == read
    assert _offer(row.to_row(), peer)
    raw = row.to_row()
    block = raw["measured"]
    key = "cleared_required_bytes"
    assert block["cleared_stack_bytes"] == (READ if read else 3 * GIB)
    if loss == "missing":
        del block[key]
    elif loss == "no_stack":
        del block["cleared_stack_bytes"]
    elif loss == "invalid_stack":
        block["cleared_stack_bytes"] = True
    elif loss == "mismatch":
        block["checkpoint_bytes"] -= 1
        # The checkpoint belongs to the deciding price, even without a clear.
        reply = {"rank": 0, "world": 2, "quotes": [raw]}
        answer = capacity_agreement._answer_from(0, reply, 0, slots=["cond"], world=2)
        assert answer.silent
        with pytest.raises(capacity_agreement.FleetQuoteUnavailableError) as exc:
            capacity_agreement.decide([answer, _answer(1, peer.to_row())], 2, unet_name=BASE)
        assert old_model.offer_of(exc.value) is None
        return
    elif loss == "blocked":
        block["clear_blocked"] = False
    elif loss == "contradiction":
        block["cleared_classic_bytes"] = block[key] - 1
    else:
        floor = max(capacity_fit.stock_required_bytes(BF16_BYTES), FLOOR + BF16_BYTES + (READ if read else 0))
        block[key] = {"floor": FLOOR, "reads": FLOOR + (READ if read else 3 * GIB), "short": floor - 1,
                      "overflow": 1 << 63, "boolean": True, "negative": -1}[loss]
    assert _offer(raw, peer) is None


@pytest.mark.parametrize("route", ["eager", "sample", "stack"])
@pytest.mark.parametrize("gap", [0, 1])
def test_a_clear_cannot_remove_the_managed_stack_guard(stale, monkeypatch, route, gap):
    stale.store.current = None
    stale.store.uncond.residency_rung = capacity_quote.RUNG_COMFY_MANAGED
    monkeypatch.setattr(residency_mode, "active", lambda: True)
    if route != "stack":
        stale.spec["loras"] = []
    room = FLOOR
    cost = capacity_fit.managed_required_bytes(BF16_BYTES, False)
    stale.arena = cost + old_model.CLEAR_MARGIN_BYTES + gap - room
    handle = SimpleNamespace(workers=object(), world=2)
    replies = []

    def collect(fleet, request, world, *, deadline_s):
        assert fleet is handle and world == 2
        assert request["specs"] == [stale.spec]
        for rank, available in enumerate((room, 300 * GIB)):
            with monkeypatch.context() as patch:
                patch.setattr(stale.worker, "rank", rank)
                patch.setattr(mesh_safety, "mem_available_bytes", lambda n=available: n)
                raw, = worker_capacity.quote(stale.worker, request)["quotes"]
            replies.append(_answer(rank, raw))
        return replies

    monkeypatch.setattr(capacity_agreement, "collect", collect)
    with pytest.raises(mesh_safety.StockLoadCapacityError) as exc:
        if route == "eager":
            capacity_agreement.agree_load(handle, BASE, {}, [], "cond")
        else:
            capacity_agreement.agree_sample(handle, {"model": stale.spec})
    short, = replies[0].quotes
    assert short.rung == capacity_quote.RUNG_COMFY_MANAGED and short.refuses()
    assert "cleared_required_bytes" not in short.measured
    assert old_model.rank_gain(short) == stale.arena
    stale.store.uncond = None
    retry, = stale.ask(cost + gap)
    assert retry.measured["required_bytes"] == cost and not retry.refuses()
    if route == "stack":
        with pytest.raises(residency_mode.ComfyManagedResidencyError, match="LoRA"):
            stale.ensure()
        assert stale.opened == []
    assert bool(old_model.offer_of(exc.value)) == (gap > 0 and route != "stack")
