"""One Worker reports the same residents and arena for every slot in its answer."""
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_agreement, capacity_fit, consent_observe, mesh_safety, old_model
from dgx_monarch.actor import actor_footprint
from dgx_monarch.adapters import detect, fsdp
from dgx_monarch.nodes import old_model_clear
from dgx_monarch.topology import Topology
from store_ensure_helpers import rig as rig
from test_capacity_resident_identity import _fleet, _reuse
from test_classic_stack_read import GIB, request_cast
from test_classic_stack_read import quote as quote
from test_classic_stack_read import swap as swap
from test_lora_backup_credit import BASE, BF16_BYTES


def _previous(swap):
    held = swap.store.current
    held.base_key = ("previous.safetensors", ())
    held.lora_sig = ()
    held.request_key = (*held.base_key, (), held.quant_kind)
    held.resident_bytes = GIB
    held.base_patcher.model.model_loaded_weight_memory = GIB
    held.base_patcher.model.model_lowvram = True
    held.base_patcher.backup.clear()
    held.active_patcher.patches.clear()
    swap.store.current, swap.store.uncond = None, held


@pytest.mark.parametrize("mode", ["short", "room", "first_arena", "second_arena", "second_bytes", "second_name"])
def test_only_a_consistent_snapshot_can_pay_for_a_clear(swap, monkeypatch, mode):
    _previous(swap)
    room = 2 * capacity_fit.stock_required_bytes(BF16_BYTES) - 15 * GIB
    monkeypatch.setattr(actor_footprint, "arena_bytes", lambda: 25 * GIB if mode in ("room", "second_name") else 0)
    monkeypatch.setattr(consent_observe, "observe_refusal", lambda *_: None)
    monkeypatch.setattr(old_model_clear, "card_possible", lambda *_: False)
    handle = _fleet(swap, monkeypatch, lambda *_: None, room=room)
    receive = handle._await_or_evict
    returned = []

    def answer(future, timeout_s):
        reply = receive(future, timeout_s)
        first, last = reply["quotes"]
        assert first["verdict"] == "fits" and last["verdict"] == "refuse"
        assert first["resident_names"] == last["resident_names"]
        assert first["resident_bytes"] == last["resident_bytes"]
        assert first["arena_bytes"] == last["arena_bytes"]
        block = last["measured"]
        assert block["credit_bytes"] == last["resident_bytes"]["uncond"] == GIB
        assert block["dropped"] == last["resident_names"]["uncond"] == "previous.safetensors"
        if mode == "first_arena":
            first["arena_bytes"] = 25 * GIB
        elif mode == "second_arena":
            last["arena_bytes"] = 25 * GIB
        elif mode == "second_bytes":
            last["resident_bytes"]["uncond"] = 25 * GIB
        elif mode == "second_name":
            last["resident_names"]["uncond"] = "other.safetensors"
        returned.append(future)
        return reply

    monkeypatch.setattr(handle, "_await_or_evict", answer)
    spec = dict(swap.spec, loras=[])
    # A contradiction of the drop itself invalidates the price. Only the optional remedy needs the arena.
    expected = (capacity_agreement.FleetQuoteUnavailableError if mode in ("second_bytes", "second_name")
                else mesh_safety.StockLoadCapacityError)
    with pytest.raises(expected) as exc:
        capacity_agreement.agree_sample(handle, {"model": spec, "uncond_model": dict(spec, slot="uncond")})
    assert sorted(returned) == [0, 1]
    assert bool(old_model.offer_of(exc.value)) == (mode == "room")


@pytest.mark.parametrize("mode", ["real", "legacy", "unknown", "mapping_list", "bad_slot", "empty"])
def test_corrupt_identity_is_not_an_older_reply(swap, monkeypatch, mode):
    check = _reuse(swap, "cond", "same")

    def edit(rank, row):
        check(rank, row)
        if mode == "legacy":
            del row["resident_names"]
        elif mode == "unknown":
            row["resident_names"]["cond"] = None
            row["resident_bytes"]["cond"] = 0
        elif mode == "mapping_list":
            row["resident_names"] = [BASE]
        elif mode == "bad_slot":
            row["resident_names"]["cond"] = [BASE]
        elif mode == "empty":
            row["resident_names"]["cond"] = ""

    handle = _fleet(swap, monkeypatch, edit)
    answers = capacity_agreement.collect(handle, capacity_agreement.quote_request([swap.spec]), 2)
    assert len(handle.replies) == len(answers) == 2
    for answer in answers:
        if mode in ("real", "legacy", "unknown"):
            row, = answer.quotes
            assert row.would_load == "reuse"
            if mode != "real":
                assert not row.resident_bytes.get("cond")
        else:
            assert answer.silent and not answer.quotes


@pytest.mark.parametrize("mode", ["real", "fake_fit", "fake_short", "fake_unmeasured"])
def test_sharding_adapter_skips_a_requested_cast(swap, monkeypatch, mode):
    request_cast(swap, monkeypatch)
    swap.store.current = None
    swap.spec["loras"] = []
    swap.worker.topology.update(fsdp=True, ulysses=2)
    monkeypatch.setattr(detect, "sniff_fsdp_launch_quant_proof", lambda *_: SimpleNamespace(quant_kind="bf16"))
    monkeypatch.setattr(fsdp, "mem_available_bytes", lambda: 300 * GIB)
    monkeypatch.setattr(fsdp, "gpu_is_integrated", lambda: True)

    def edit(rank, row):
        assert row["rung"] == "stock_fits" and row["verdict"] == "no_claim" and "casts" in row["reason"]
        if mode == "real":
            return
        size = row["checkpoint_bytes"]
        need = capacity_fit.fsdp_required_bytes(size, 2, "bf16")
        fits = mode == "fake_fit"
        block = capacity_fit.preflight_wall_measured(size, need - int(not fits), need, fits)
        row.update(priced=True, verdict="fits" if fits else "refuse",
                   measured=None if mode == "fake_unmeasured" else block)

    handle = _fleet(swap, monkeypatch, edit)
    handle.topology = Topology(world=2, ulysses=2, fsdp=True)
    handle.setup_key = (2, 1, 1, 1, True, 2, "auto", False)
    answers = capacity_agreement.collect(handle, capacity_agreement.quote_request([swap.spec]), 2)
    assert len(handle.replies) == len(answers) == 2
    for answer in answers:
        if mode == "real":
            row, = answer.quotes
            assert row.verdict == "no_claim" and not row.priced
        else:
            assert answer.silent and not answer.quotes
