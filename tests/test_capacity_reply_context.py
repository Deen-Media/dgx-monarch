"""Paired fake endpoints, actual Worker and agreement. No network."""
import json
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_agreement, capacity_fit, consent_observe, mesh_safety, old_model
from dgx_monarch.actor import capacity_quote, model_store, worker_capacity
from dgx_monarch.consent_descriptor import SlabResidencyRescueOffer
from dgx_monarch.mesh_residency import CAPACITY_RESCUE_CONSENT_CAPABILITY
from store_ensure_helpers import rig as rig
from test_capacity_agreement import _FakeHandle
from test_classic_clear_evidence import stale as stale
from test_classic_read_bound import partial as partial
from test_classic_stack_read import GIB
from test_classic_stack_read import quote as quote
from test_classic_stack_read import swap as swap
from test_lora_backup_credit import BASE, BF16_BYTES

UNAVAILABLE = capacity_agreement.FleetQuoteUnavailableError


def _through_wire(case, patch, room, edit, expected, *, eager=False, grant=False):
    handle = _FakeHandle(2, {})
    handle.worker_capabilities = [{"world": 2}, {"world": 2}]
    handle.active_worker_args = {"lora_low_rss": case.store.lora_low_rss, "slab_weights": case.store.slab_weights}
    handle.topology = SimpleNamespace(fsdp=case.worker.topology.get("fsdp", False))
    original = handle._send
    seen = []

    def send(rank, request):
        assert bool(request["rescue_consent"]) == grant
        with patch.context() as p:
            p.setattr(case.worker, "rank", rank)
            p.setattr(mesh_safety, "mem_available_bytes", lambda: room if rank == 0 else 300 * GIB)
            p.setattr(worker_capacity.socket, "gethostname", lambda: f"test{rank}")
            reply = json.loads(json.dumps(worker_capacity.quote(case.worker, request)))
        if rank == 0:
            edit(reply, reply["quotes"][0])
        handle.replies[rank] = reply
        return original(rank, request)

    patch.setattr(handle, "_send", send)
    patch.setattr(consent_observe, "observe_refusal", lambda exc, args: seen.append(exc))

    def run():
        if eager:
            capacity_agreement.agree_load(handle, BASE, {}, [], "cond")
        else:
            req = {"model": case.spec}
            if grant:
                req["_dgxm_normal_residency_grant"] = {
                    "capability": CAPACITY_RESCUE_CONSENT_CAPABILITY, "consent": {"id": "abc"}}
            capacity_agreement.agree_sample(handle, req)

    if expected is None:
        run()
        assert not seen
    else:
        with pytest.raises(expected) as exc:
            run()
        assert seen == [exc.value]
        if expected is UNAVAILABLE:
            assert type(exc.value) is expected and old_model.offer_of(exc.value) is None
    assert len(handle.requests) == 2


def _empty(case):
    case.store.current = case.store.uncond = None
    case.spec["loras"] = []


@pytest.mark.parametrize("field,value", [
    ("rank", False), ("rank", []), ("rank", "0"), ("world", True), ("world", "2"),
    ("world", []), ("setup", False), ("setup", 1),
])
@pytest.mark.parametrize("eager", [True, False])
def test_measured_reply_identifies_a_ready_rank(stale, monkeypatch, field, value, eager):
    _empty(stale)

    def edit(reply, row):
        assert row["priced"] and row["verdict"] == "fits"
        reply[field] = value

    _through_wire(stale, monkeypatch, 300 * GIB, edit, UNAVAILABLE, eager=eager)


@pytest.mark.parametrize("change", ["honest", "unmeasurable", "flip", "stock", "misnamed", "descriptor", "slab", "stale"])
@pytest.mark.parametrize("grant", [True, False])
def test_slab_rescue(stale, monkeypatch, grant, change):
    _empty(stale)
    stale.store.lora_low_rss = True
    stale.store.slab_weights = "auto"
    monkeypatch.setattr(model_store, "_slab_capable_path", lambda _: True)
    monkeypatch.setattr(model_store, "memoized_family", lambda _: None)
    monkeypatch.setattr(capacity_quote, "compile_dit_active", lambda: False)
    if change == "unmeasurable":
        monkeypatch.setattr(capacity_fit, "slab_load_fit", lambda *a, **k: capacity_fit.SlabFit(True, False, 0, None))
    room = BF16_BYTES + capacity_fit.slab_floor_bytes(BF16_BYTES, 0)

    def edit(reply, row):
        assert row["verdict"] == ("fits" if grant else "rescue")
        assert row["measured"]["fits"] is False
        if change == "flip":
            row["verdict"] = "refuse" if grant else "fits"
        elif change == "stock":
            row["measured"]["fits"] = True
        elif change == "misnamed":
            row["descriptor"]["unet_name"] = "other.safetensors"
        elif change == "descriptor":
            row["descriptor"]["measured"]["required_bytes"] += 1
        elif change == "slab":
            row["slab_measured"]["floor_bytes"] += 1
        elif change == "stale":
            row.update(verdict="rescue" if grant else "fits", use_slab=not grant,
                       rung="stock_fits" if grant else "consented_rescue")

    expected = (None if grant else SlabResidencyRescueOffer) if change in ("honest", "unmeasurable") else UNAVAILABLE
    _through_wire(stale, monkeypatch, room, edit, expected, grant=grant)


@pytest.mark.parametrize("mode", ["missing", "second", "short", "exact", "wrong_rung", "fake_stock"])
def test_sharded_price(stale, monkeypatch, mode):
    from dgx_monarch.adapters import detect, fsdp

    _empty(stale)
    stale.worker.topology["fsdp"] = True
    need = capacity_fit.fsdp_required_bytes(BF16_BYTES, 2, "bf16")
    room = None if mode == "missing" else need - int(mode == "short")
    monkeypatch.setattr(detect, "sniff_fsdp_launch_quant_proof", lambda path: SimpleNamespace(quant_kind="bf16"))
    monkeypatch.setattr(fsdp, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(fsdp, "mem_available_bytes", lambda: room if not stale.worker.rank else 300 * GIB)

    def wall(*args, **kwargs):
        if not stale.worker.rank and mode in ("missing", "second"):
            raise mesh_safety.StockLoadCapacityError("the adapter refused")

    monkeypatch.setattr(fsdp, "fsdp_load_capacity_check", wall)

    def edit(reply, row):
        assert row["priced"] and row["rung"] == "stock_fits"
        if mode == "wrong_rung":
            row["rung"] = "comfy_managed"
        if mode == "fake_stock":
            row["measured"] = capacity_fit.StockFit(True, True, BF16_BYTES, 300 * GIB).measured()

    expected = (None if mode == "exact" else UNAVAILABLE if mode in ("wrong_rung", "fake_stock")
                else mesh_safety.StockLoadCapacityError)
    _through_wire(stale, monkeypatch, room, edit, expected)


@pytest.mark.parametrize("mode", ["local", "split", "both", "truncated", "reversed", "wrong_owner", "wrong_rank"])
def test_each_peer_answers_its_ordered_request(stale, monkeypatch, mode):
    from dgx_monarch import mesh_setup
    from dgx_monarch.topology import Topology

    _empty(stale)
    world = 1 if mode in ("local", "wrong_rank") else 2
    split = mode in ("split", "wrong_owner")
    slots = ("uncond", "cond")
    specs = [dict(stale.spec, slot=slot) for slot in slots]
    request = capacity_agreement.quote_request(specs)
    handle = _FakeHandle(2, {})
    if world == 1:
        handle.setup_key = (*mesh_setup.nccl_setup_key(Topology(world=1), "auto", True), "fleet")
    handle.topology = Topology(cfg=2, world=2) if split else None
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: 300 * GIB)
    monkeypatch.setattr(stale.worker, "world", world)
    capabilities = []
    for i in range(2):
        rank = 0 if world == 1 else i
        monkeypatch.setattr(stale.worker, "rank", rank)
        owned = [specs[1 - i]] if split else specs
        reply = worker_capacity.quote(stale.worker, capacity_agreement.quote_request(owned))
        handle.replies[i] = reply
        capabilities.append({"rank": rank, "world": world, "host": reply["host"]})
    handle.worker_capabilities = capabilities
    second = handle.replies[1]
    rows = second["quotes"]
    if mode == "truncated":
        rows.pop()
    elif mode == "reversed":
        rows.reverse()
    elif mode == "wrong_owner":
        rows[0]["slot"] = "cond"
    elif mode == "wrong_rank":
        second["rank"] = 1
    left, right = capacity_agreement.collect(handle, request, 2)
    assert (left.rank, right.rank) == (0, 1)
    assert not left.silent and [r.slot for r in left.quotes] == (["cond"] if split else list(slots))
    if mode in ("local", "split", "both"):
        assert not right.silent and [r.slot for r in right.quotes] == (["uncond"] if split else list(slots))
    else:
        assert right.silent and not right.quotes


@pytest.mark.parametrize("change", ["in_place", "classic", "managed", "unearned_drop", "invented_reuse", "cast"])
@pytest.mark.parametrize("eager", [True, False])
def test_consistent_arithmetic_alone_does_not_authorize_another_load(stale, monkeypatch, change, eager):
    _empty(stale)
    room = 300 * GIB

    def edit(reply, row):
        assert row["would_load"] == "fresh" and row["priced"] and row["verdict"] == "fits"
        if change == "managed":
            row["rung"] = "comfy_managed"
            row["measured"] = capacity_fit.preflight_wall_measured(
                BF16_BYTES, room, capacity_fit.managed_required_bytes(BF16_BYTES, False), True)
        elif change == "invented_reuse":
            row.update(priced=False, measured=None, would_load="reuse")
        else:
            terms = {"in_place": {"in_place_bytes": GIB},
                     "classic": {"bake_bytes": GIB},
                     "cast": {"cast_bytes": 2 * BF16_BYTES},
                     "unearned_drop": {"credit_bytes": GIB, "dropped": "prior.safetensors"}}
            if change == "unearned_drop":
                row["would_load"] = "swap"
                row["holds_resident"]["cond"] = "stock"
            row["measured"] = capacity_fit.StockFit(True, True, BF16_BYTES, room, **terms[change]).measured()

    _through_wire(stale, monkeypatch, room, edit, UNAVAILABLE, eager=eager)


@pytest.mark.parametrize("cut", [0, 1])
def test_an_authorized_fresh_bake_must_still_load_the_base(stale, monkeypatch, cut):
    from dgx_monarch import capacity_classic_bake
    from test_classic_request_replay import _agree

    stale.store.current = None
    with stale.path.open("wb") as out:
        out.truncate(GIB)
    need = capacity_fit.stock_required_bytes(BF16_BYTES)
    room = need

    def edit(rank, rows):
        if rank:
            return
        block = rows[0]["measured"]
        assert block["bake"] == "in_place" and block["required_bytes"] == room
        assert block["bake_bytes"] > capacity_classic_bake.IN_PLACE_BAKE_FIXED_BYTES
        rows[0]["measured"] = capacity_fit.StockFit(
            True, True, BF16_BYTES, room, in_place_bytes=block["bake_bytes"] - cut).measured()

    assert _agree(stale, monkeypatch, room, permission=True, edit=edit, expected=UNAVAILABLE if cut else None) is None
