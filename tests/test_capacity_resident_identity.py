"""A held load must refer to the requested slot and that slot's actual residency."""
import json
from types import SimpleNamespace

import pytest

from dgx_monarch import (
    capacity_agreement,
    capacity_fit,
    consent_observe,
    delivery_faults,
    driver_footprint,
    mesh_safety,
    mesh_setup,
    old_model,
    residency_mode,
)
from dgx_monarch.actor import capacity_quote, worker_capacity
from dgx_monarch.nodes import old_model_clear
from dgx_monarch.topology import Topology
from store_ensure_helpers import rig as rig
from test_capacity_agreement import _FakeHandle
from test_classic_stack_read import FLOOR, GIB, READ, request_cast
from test_classic_stack_read import quote as quote
from test_classic_stack_read import swap as swap
from test_lora_backup_credit import BASE


def _fleet(case, patch, edit, *, world=2, managed=False, room=300 * GIB):
    handle = _FakeHandle(2, {})
    handle.setup_key = (
        (*mesh_setup.nccl_setup_key(Topology(world=1), "auto", True), "fleet")
        if world == 1 else mesh_setup.nccl_setup_key(Topology(world=2), "auto", True))
    handle.worker_capabilities = [{"rank": rank % world, "world": world, "host": f"test{rank}"} for rank in range(2)]
    handle.active_worker_args = {"slab_weights": case.store.slab_weights,
                                 "lora_low_rss": case.store.lora_low_rss, "comfy_managed": managed}
    original = handle._send

    def send(rank, request):
        with patch.context() as p:
            p.setattr(case.worker, "rank", rank % world)
            p.setattr(case.worker, "world", world)
            p.setattr(worker_capacity.socket, "gethostname", lambda: f"test{rank}")
            p.setattr(mesh_safety, "mem_available_bytes", lambda: room)
            p.setattr(residency_mode, "active", lambda: managed)
            p.setattr(capacity_quote, "compile_dit_active", lambda: False)
            p.setattr(capacity_quote.slab_posture, "gpu_is_discrete", lambda: False)
            reply = json.loads(json.dumps(worker_capacity.quote(case.worker, request)))
        edit(rank, reply["quotes"][0])
        handle.replies[rank] = reply
        return original(rank, request)

    patch.setattr(handle, "_send", send)
    return handle


def _reuse(case, slot, mode):
    case.spec["loras"] = [{"name": n, "strength": s} for n, s in case.store.current.lora_sig]
    if slot == "uncond":
        case.store.uncond, case.store.current = case.store.current, None
    case.spec["slot"] = slot

    def edit(rank, row):
        assert row["would_load"] == "reuse" and row["resident_names"][slot] == BASE
        if mode == "other":
            row["resident_names"][slot] = "prior.safetensors"
        elif mode == "older":
            for key in ("resident_names", "resident_bytes", "arena_bytes"):
                del row[key]

    return edit


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("mode", ["same", "other", "older"])
def test_only_reuse_of_the_requested_checkpoint_can_answer(swap, monkeypatch, world, mode):
    handle = _fleet(swap, monkeypatch, _reuse(swap, "cond", mode), world=world)
    answers = capacity_agreement.collect(handle, capacity_agreement.quote_request([swap.spec]), 2)
    assert [a.rank for a in answers] == [0, 1]
    for answer in answers:
        if mode == "other":
            assert answer.silent and not answer.quotes
        else:
            row, = answer.quotes
            assert not answer.silent and row.would_load == "reuse"
            if mode == "older":
                assert old_model.rank_gain(row) == 0


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("wrong_rung", [False, True])
def test_managed_reuse_requires_the_managed_rung(swap, monkeypatch, empty, wrong_rung):
    held = swap.store.current
    if empty:
        held.lora_sig = ()
        held.request_key = (*held.base_key, held.lora_sig, held.quant_kind)
    held.residency_rung = "comfy_managed"
    check = _reuse(swap, "cond", "same")

    def edit(rank, row):
        check(rank, row)
        assert row["holds_resident"]["cond"] == row["rung"] == "comfy_managed"
        if wrong_rung:
            row["rung"] = "stock_fits"

    handle = _fleet(swap, monkeypatch, edit, managed=True)
    answers = capacity_agreement.collect(handle, capacity_agreement.quote_request([swap.spec]), 2)
    assert len(handle.replies) == len(answers) == 2
    for answer in answers:
        if wrong_rung:
            assert answer.silent and not answer.quotes
        else:
            row, = answer.quotes
            assert row.would_load == "reuse"


@pytest.mark.parametrize("slot", ["cond", "uncond"])
@pytest.mark.parametrize("mode", ["same", "other", "older"])
def test_loader_uses_the_name_in_the_answered_slot(swap, monkeypatch, slot, mode):
    handle = _fleet(swap, monkeypatch, _reuse(swap, slot, mode))
    handle.config = SimpleNamespace(hosts=(SimpleNamespace(name="test0"), SimpleNamespace(name="test1")))
    handle.gpus_per_host = 1
    monkeypatch.setattr(delivery_faults, "fleet_addresses", lambda _: [])
    monkeypatch.setattr(old_model_clear.recycle_drain, "attached_fleet", lambda _: handle)
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda name: name == "test0")
    beside = dict(swap.spec, slot="uncond" if slot == "cond" else "cond", loras=[])
    result = old_model_clear.driver_host_answers(SimpleNamespace(handle=handle), BASE, {}, slot,
                                                 swap.spec["loras"], [beside])
    assert len(handle.replies) == 2
    if mode == "other":
        assert result is None
    else:
        answer, = result.mine
        assert answer.rank == 0 and [q.slot for q in answer.quotes] == [slot, beside["slot"]]


@pytest.mark.parametrize("eager", [True, False])
@pytest.mark.parametrize("mode", ["fits", "short", "read_name", "read_slab", "fake_read", "fake_reuse",
                                  "managed_cast", "managed_skip", "read_older"])
def test_the_reported_load_must_be_possible_for_this_request(swap, monkeypatch, eager, mode):
    managed = mode.startswith("managed")
    if managed:
        request_cast(swap, monkeypatch)
        swap.store.current = None
        swap.spec["loras"] = []
    room = 300 * GIB if managed or mode == "fits" else FLOOR + GIB

    def edit(rank, row):
        size = row["checkpoint_bytes"]
        if managed:
            assert not row["priced"] and row["verdict"] == "no_claim"
            if mode == "managed_cast":
                need = capacity_fit.managed_required_bytes(size, False)
                row.update(priced=True, verdict="fits",
                           measured=capacity_fit.preflight_wall_measured(size, room, need, True))
            return
        assert row["measured"]["stack_read_bytes"] == READ and row["holds_resident"]["cond"] == "stock"
        assert row["verdict"] == ("fits" if mode == "fits" else "refuse")
        if mode in ("read_name", "fake_read", "fake_reuse"):
            row["resident_names"]["cond"] = "prior.safetensors"
        if mode == "read_slab":
            row["holds_resident"]["cond"] = "slab"
        elif mode == "fake_read":
            block = capacity_fit.preflight_wall_measured(size, room, FLOOR + 1, True)
            row.update(verdict="fits", measured={**block, "stack_read_bytes": 1}, blocker=None, slab_measured=None)
        elif mode == "fake_reuse":
            row.update(verdict="fits", would_load="reuse", measured=None, priced=False, blocker=None, slab_measured=None)
        elif mode == "read_older":
            for key in ("resident_names", "resident_bytes", "arena_bytes"):
                del row[key]

    handle = _fleet(swap, monkeypatch, edit, managed=managed, room=room)
    seen = []
    monkeypatch.setattr(consent_observe, "observe_refusal", lambda exc, *_: seen.append(exc))
    monkeypatch.setattr(old_model_clear, "card_possible", lambda *_: False)

    def run():
        if eager:
            capacity_agreement.agree_load(handle, BASE, swap.spec["options"], swap.spec["loras"], "cond")
        else:
            capacity_agreement.agree_sample(handle, {"model": swap.spec})

    if mode in ("fits", "managed_skip"):
        run()
        assert not seen
    else:
        expected = (mesh_safety.StockLoadCapacityError if mode in ("short", "read_older")
                    else capacity_agreement.FleetQuoteUnavailableError)
        with pytest.raises(expected) as exc:
            run()
        assert seen == [exc.value] and old_model.offer_of(exc.value) is None
    assert len(handle.replies) == 2
