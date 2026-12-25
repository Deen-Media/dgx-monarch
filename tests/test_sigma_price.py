"""CPU scheduler prices through setup reports, ordinary rank replies and actual slot validation."""
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_agreement as agreement
from dgx_monarch import capacity_fit, consent_observe, delivery_faults, driver_footprint, mesh_setup
from dgx_monarch.actor import actor_footprint, sample_protocol, worker_capacity, worker_env
from dgx_monarch.actor.model_store import ModelStore
from dgx_monarch.adapters import base
from dgx_monarch.config import ClusterConfig, HostConfig
from dgx_monarch.topology import Topology
from quote_slot_helpers import quote_slots
from test_capacity_agreement import _FakeHandle, _price


def _json(value):
    return json.loads(json.dumps(value, allow_nan=False))


@pytest.fixture
def fleet(monkeypatch):
    """No real headers, lookup, allocation, delivery, consent, GPU or service."""
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda name: name == "box1")
    monkeypatch.setattr(delivery_faults, "fleet_addresses", lambda _: [])
    monkeypatch.setattr(actor_footprint, "arena_bytes", lambda: 0)
    monkeypatch.setattr(worker_capacity, "_pinned_staging", lambda: False)
    monkeypatch.setattr(sample_protocol, "_sniff_request_family", lambda worker, spec: worker.family)

    def make(*, cfg=2, dp=1, sp=1, fsdp=False, short=1):
        world = cfg * dp * sp
        quote_slots(monkeypatch, width=max(world, 2))
        topo = Topology(cfg=cfg, dp=dp, ulysses=sp, fsdp=fsdp, world=world)
        topo.validate()
        hosts = tuple(HostConfig(f"box{i}", f"tcp://192.0.2.{i + 1}:26600") for i in range(world))
        handle = _FakeHandle(world, {}, config=ClusterConfig(hosts=hosts))
        handle.n_hosts, handle.owns_hosts = world, True
        handle.topology = topo
        handle.setup_key = mesh_setup.nccl_setup_key(topo, "TORCH_FLASH", True)
        handle.setup_generation = 7
        handle.active_worker_args = {"compile_dit": False}
        handle.worker_args_key = tuple(handle.active_worker_args.items())
        token = mesh_setup.SetupToken(7, handle.setup_key, handle.worker_args_key)
        model = {"unet_name": "base.safetensors", "options": {"weight_dtype": "default"},
                 "loras": [{"name": "a.safetensors", "strength": 0.25},
                           {"name": "b.safetensors", "strength": -0.5}], "model_sampling": None}
        reports, actors = [], []
        topology = asdict(topo)
        del topology["world"]
        for rank, host in enumerate(hosts):
            reports.append({"host": host.name, "rank": rank, "cfg_rank": rank % cfg, "world": world,
                                "topology": dict(topology), "source": "a" * 16})
            env = {"setup_generation": 7, "rank": rank, "world": world, "topology": dict(topology),
                       "attention": "TORCH_FLASH", "sync_ulysses": True, "master_addr": "192.0.2.1",
                       "master_port": 29500, "comfy_dir": "synthetic"}
            actors.append(SimpleNamespace(
                rank=rank, world=world, family="ideogram4", topology=dict(topology), store=ModelStore(),
                _setup_generation=7, _setup_key=worker_env._setup_key(env, {}),
                _active_worker_args=dict(handle.active_worker_args)))
        mesh_setup.publish_worker_capabilities(handle, reports)
        state = SimpleNamespace(handle=handle, actors=actors, token=token, model=model, observed=[],
                                priced=[], mutate=lambda rank, reply: None, cfg_rank=0)
        monkeypatch.setattr(base, "cfg_rank", lambda: state.cfg_rank)
        monkeypatch.setattr(consent_observe, "observe_refusal", lambda exc, *_: state.observed.append(exc))

        def price(worker, store, spec, **kwargs):
            state.priced.append((worker.rank, _json(spec)))
            denied = worker.rank == short
            row = _price("refuse" if denied else "fits", avail_gib=1 if denied else 500)
            if not fsdp:
                return row
            size = row.checkpoint_bytes
            need = capacity_fit.fsdp_required_bytes(size)
            return replace(row, measured=capacity_fit.preflight_wall_measured(
                size, need - int(denied), need, not denied))

        monkeypatch.setattr(worker_capacity, "_price", price)
        send = handle._send

        def answer(rank, request):
            state.cfg_rank = rank % cfg
            monkeypatch.setattr(worker_capacity, "_host", lambda: hosts[rank].name)
            reply = _json(worker_capacity.quote(actors[rank], _json(request)))
            state.mutate(rank, reply)
            handle.replies[rank] = reply
            return send(rank, request)

        monkeypatch.setattr(handle, "_send", answer)
        return state

    return make


def _agree(state):
    return agreement.agree_sigma_load(state.handle, state.model, setup_token=state.token)


def _all_quoted(state, *, awaited=True):
    expected = {key: state.model[key] for key in ("unet_name", "options", "loras")}
    expected["slot"] = "cond"
    assert state.priced == [(rank, expected) for rank in range(state.handle.world)]
    kinds = ("send", "await") if awaited else ("send",)
    assert state.handle.events == [
        (kind, rank) for kind in kinds for rank in range(state.handle.world)]
    assert all(request["in_place_bake_proven"] is False and request["rescue_consent"] is None
               for request in state.handle.requests)


@pytest.mark.parametrize("operation", ["load", "sample"])
def test_ordinary_single_slot_keeps_the_second_rank(fleet, operation):
    state = fleet()
    spec = state.model
    with pytest.raises(agreement.FleetCapacityError) as caught:
        if operation == "load":
            agreement.agree_load(state.handle, spec["unet_name"], spec["options"], spec["loras"], "cond")
        else:
            agreement.agree_sample(state.handle, {"model": spec})
    _all_quoted(state)
    assert state.observed == [caught.value]


def test_only_the_proved_nonleader_can_avoid_a_charge(fleet):
    state = fleet()
    price = _agree(state)
    _all_quoted(state)
    assert state.handle.replies[1]["quotes"][0]["verdict"] == "refuse"
    assert price.world == 2 and price.skipped == (1,) and price.family == "ideogram4"
    assert not state.observed
    price.require_current(state.handle, state.model, setup_token=state.token)
    from dgx_monarch import sigma_price

    wire = _json(price.wire())
    assert wire["skipped"] == [1] and wire["setup"] == list(state.handle.setup_key)
    for rank, actor in enumerate(state.actors):
        state.cfg_rank = rank
        assert sigma_price.require_worker_price(actor, state.model, wire) is (rank == 1)
    wire["skipped"].clear()
    assert price.wire()["skipped"] == [1]


@pytest.mark.parametrize("case", [
    "leader", "unknown", "unsupported", "family_split", "missing_cfg", "bool_cfg", "opposite_cfg",
    "missing_evidence", "wrong_cfg_at_quote", "fsdp", "dp", "sequence", "ordinary",
])
def test_unproved_discount_never_admits_a_short_rank(fleet, monkeypatch, case):
    state = fleet(cfg=1 if case == "ordinary" else 2, dp=2 if case in ("dp", "ordinary") else 1,
                  sp=2 if case == "sequence" else 1, fsdp=case == "fsdp", short=0 if case == "leader" else 1)
    report = state.handle.worker_capabilities[1]
    if case == "missing_cfg":
        del report["cfg_rank"]
    if case in ("bool_cfg", "opposite_cfg"):
        report["cfg_rank"] = True if case == "bool_cfg" else 0
    if case in ("unknown", "unsupported"):
        for actor in state.actors:
            actor.family = "flux" if case == "unsupported" else None
    if case == "family_split":
        state.actors[0].family = "flux"
    if case == "wrong_cfg_at_quote":
        monkeypatch.setattr(base, "cfg_rank", lambda: 0)
    if case == "missing_evidence":
        def omit(rank, reply):
            if rank == 1:
                del reply["sigma"]
        state.mutate = omit
    with pytest.raises(agreement.FleetCapacityError) as caught:
        _agree(state)
    _all_quoted(state)
    assert state.observed == [caught.value]


@pytest.mark.parametrize("fault", ["host", "rank", "world", "setup", "empty", "slot", "price", "generation"])
def test_a_skipping_actor_still_owes_a_complete_answer(fleet, fault):
    state = fleet()

    def corrupt(rank, reply):
        if rank != 1:
            return
        if fault in ("rank", "world", "setup"):
            reply[fault] = False
        elif fault == "host":
            reply["host"] = "box0"
        elif fault == "empty":
            reply["quotes"].clear()
        elif fault == "slot":
            reply["quotes"][0]["slot"] = "uncond"
        elif fault == "price":
            reply["quotes"][0]["measured"]["headroom_bytes"] += 1
        elif fault == "generation":
            state.handle.setup_generation += 1

    state.mutate = corrupt
    with pytest.raises(agreement.FleetQuoteUnavailableError):
        _agree(state)
    _all_quoted(state, awaited=fault != "generation")


def test_unknown_family_with_room_prices_both_actors(fleet):
    state = fleet(short=None)
    for actor in state.actors:
        actor.family = None
    price = _agree(state)
    _all_quoted(state)
    assert price.skipped == () and price.world == 2
    assert not state.observed


def test_stale_setup_is_rejected_before_quoting(fleet):
    state = fleet()
    state.handle.setup_generation += 1
    with pytest.raises(mesh_setup.StaleSetupGenerationError):
        _agree(state)
    assert not state.handle.events and not state.priced and not state.observed


def test_one_worker_keeps_the_no_quote_contract(fleet):
    state = fleet(cfg=1, short=0)
    price = _agree(state)
    assert price.world == 1 and price.skipped == ()
    assert not state.handle.events and not state.priced and not state.observed


@pytest.mark.parametrize("change", ["generation", "policy", "role", "workers", "stack", "strength", "options"])
def test_price_cannot_cross_driver_changes(fleet, change):
    state = fleet()
    price = _agree(state)
    handle = state.handle
    if change == "generation":
        handle.setup_generation += 1
    elif change == "policy":
        handle.active_worker_args["compile_dit"] = 0
    elif change == "role":
        handle.worker_capabilities[1]["cfg_rank"] = 0
    elif change == "workers":
        handle.workers = object()
    elif change == "stack":
        state.model["loras"].reverse()
    elif change == "strength":
        state.model["loras"][0]["strength"] = 0.75
    else:
        state.model["options"]["weight_dtype"] = "bf16"
    with pytest.raises(RuntimeError):
        price.require_current(handle, state.model, setup_token=state.token)


@pytest.mark.parametrize("change", ["generation", "policy", "family", "cfg", "fsdp", "strength", "bool_rank", "wire"])
def test_discount_is_bound_on_worker_before_use(fleet, change):
    state = fleet()
    wire = _json(_agree(state).wire())
    from dgx_monarch import sigma_price

    actor = state.actors[1]
    state.cfg_rank = 1
    if change == "generation":
        actor._setup_generation += 1
    elif change == "policy":
        actor._active_worker_args["compile_dit"] = True
    elif change == "family":
        actor.family = "flux"
    elif change == "cfg":
        state.cfg_rank = 0
    elif change == "fsdp":
        actor.topology["fsdp"] = True
    elif change == "strength":
        state.model["loras"][0]["strength"] = 0.5
    elif change == "bool_rank":
        wire["skipped"] = [True]
    else:
        wire["world"] = 1
    with pytest.raises(RuntimeError):
        sigma_price.require_worker_price(actor, state.model, wire)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("short", [None, 1])
@pytest.mark.parametrize("part", ["reply", "operation", "question"])
def test_another_scheduler_operation_cannot_supply_one_reply(fleet, rank, short, part):
    state = fleet(short=short)
    if short is None:
        for actor in state.actors:
            actor.family = None  # The full-price path still needs the same operation.
    first = _agree(state)
    saved = _json(state.handle.replies[rank])
    assert saved["sigma"]["operation"] == first.operation
    assert first.skipped == (() if short is None else (1,))

    def substitute(index, reply):
        if index != rank:
            return
        assert reply["quotes"] == saved["quotes"]
        assert reply["sigma"]["operation"] != first.operation
        if part == "reply":
            reply.clear()
            reply.update(saved)
        else:
            reply["sigma"][part] = saved["sigma"][part]

    state.mutate = substitute
    error = agreement.FleetQuoteUnavailableError if short is None else agreement.FleetCapacityError
    with pytest.raises(error) as refused:
        _agree(state)
    assert state.observed == [refused.value]
    state.mutate = lambda *_: None
    renewed = _agree(state)
    operations = [request["sigma"]["operation"] for request in state.handle.requests]
    assert len(operations) == 6 and len(set(operations)) == 3
    assert operations[::2] == operations[1::2]
    assert operations[0] == first.operation and operations[-1] == renewed.operation
    assert renewed.skipped == first.skipped
    assert all(reply["sigma"]["operation"] == renewed.operation for reply in state.handle.replies.values())


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("change", ["stock", "slab", "compile", "override", "reserve", "store_reserve"])
def test_effective_policy_is_bound_even_without_a_new_setup(fleet, rank, change, monkeypatch):
    from dgx_monarch import sigma_price
    from dgx_monarch.actor import capacity_quote

    state = fleet()
    actor = state.actors[rank]
    actor.uma_reserve_gb = actor.store.uma_reserve_gb = 1.5
    actor.store.slab_weights = change == "stock"
    monkeypatch.setattr(capacity_quote, "compile_dit_active", lambda: False)
    old = _agree(state)
    state.cfg_rank = rank
    assert sigma_price.require_worker_price(actor, state.model, old.wire()) is (rank == 1)
    if change in ("stock", "slab"):
        actor.store.slab_weights = change == "slab"
    elif change == "compile":
        monkeypatch.setattr(capacity_quote, "compile_dit_active", lambda: True)
    elif change == "override":
        actor.store.family_override = "ideogram4"  # The header probe still reports the same family.
    elif change == "reserve":
        actor.uma_reserve_gb = 3.5
    else:
        actor.store.uma_reserve_gb = 3.5
    assert actor._active_worker_args == state.handle.active_worker_args
    old.require_current(state.handle, state.model, setup_token=state.token)
    with pytest.raises(agreement.FleetQuoteUnavailableError):
        sigma_price.require_worker_price(actor, state.model, old.wire())
    renewed = _agree(state)
    assert renewed.generation == old.generation == actor._setup_generation
    assert renewed.operation != old.operation and renewed.policy_digest == old.policy_digest
    assert renewed.actors[rank].effective_digest != old.actors[rank].effective_digest
    state.cfg_rank = rank
    assert sigma_price.require_worker_price(actor, state.model, renewed.wire()) is (rank == 1)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("field", ["operation", "generation", "setup", "actors", "model_digest", "policy_digest",
                                    "binding", "skipped"])
def test_incomplete_dispatch_never_authorizes_a_load(fleet, rank, field):
    from dgx_monarch import sigma_price

    state = fleet()
    price = _agree(state)
    state.cfg_rank = rank
    wire = _json(price.wire())
    del wire[field]
    with pytest.raises(agreement.FleetQuoteUnavailableError):
        sigma_price.require_worker_price(state.actors[rank], state.model, wire)
    assert sigma_price.require_worker_price(state.actors[rank], state.model, price.wire()) is (rank == 1)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("change", ["options", "stack", "owner", "rank", "role", "generation", "operation"])
def test_a_price_cannot_be_reassigned_after_the_quote(fleet, rank, change):
    from dgx_monarch import sigma_price

    state = fleet()
    price = _agree(state)
    model = _json(state.model)
    wire = _json(price.wire())
    peer = wire["actors"][1 - rank]
    state.cfg_rank = rank
    if change == "options":
        del model["options"]
    elif change == "stack":
        model["loras"][0]["strength"] = False
    elif change == "owner":
        peer["host"] = wire["actors"][rank]["host"]
    elif change == "rank":
        peer["rank"] = bool(1 - rank)
    elif change == "role":
        state.cfg_rank = None
    elif change == "generation":
        wire["generation"] = True
    else:
        wire["operation"] = "unused"
    with pytest.raises(agreement.FleetQuoteUnavailableError):
        sigma_price.require_worker_price(state.actors[rank], model, wire)


@pytest.mark.parametrize("rank", [0, 1])
def test_a_provisional_dispatch_never_substitutes_for_a_quote(fleet, rank, monkeypatch):
    from dgx_monarch.nodes import residency_record

    state = fleet()
    monkeypatch.setattr(residency_record, "_SLOTS", {})
    pending = residency_record.dispatched({"cond": state.model}, independent=True)
    before = [vars(actor).copy() for actor in state.actors]

    def provisional(index, reply):
        if index == rank:
            reply["sigma"] = {"operation": reply["sigma"]["operation"], "rank": index, "skipped": True}

    state.mutate = provisional
    with pytest.raises(agreement.FleetCapacityError):
        _agree(state)
    _all_quoted(state)
    assert [vars(actor) for actor in state.actors] == before
    slot = residency_record._SLOTS["cond"]
    assert slot.state == residency_record.MAY_HOLD and slot.token is pending


@pytest.mark.parametrize("field", ["operation", "generation", "spec_digest", "policy_digest", "model_digest"])
def test_malformed_price_question_still_prices_the_worker_without_earning_a_skip(fleet, field):
    state = fleet()
    _agree(state)
    request = _json(state.handle.requests[-1])
    del request["sigma"][field]
    actor = state.actors[1]
    before = vars(actor).copy()
    reply = worker_capacity.quote(actor, request)
    assert reply["quotes"] == state.handle.replies[1]["quotes"]
    assert reply["quotes"][0]["verdict"] == "refuse" and "sigma" not in reply
    assert vars(actor) == before


@pytest.mark.parametrize("rank", [0, 1])
def test_a_fully_priced_worker_still_needs_its_real_role(fleet, rank):
    from dgx_monarch import sigma_price

    state = fleet(short=None)
    for actor in state.actors:
        actor.family = None
    price = _agree(state)
    assert price.skipped == ()
    state.cfg_rank = rank
    assert sigma_price.require_worker_price(state.actors[rank], state.model, price.wire()) is False
    state.cfg_rank = 1 - rank
    with pytest.raises(agreement.FleetQuoteUnavailableError):
        sigma_price.require_worker_price(state.actors[rank], state.model, price.wire())
