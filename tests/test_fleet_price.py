"""Synthetic world-one quotes and jobs. No device, host service or model files."""
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import pytest
import torch

import test_driver_unload as rig
from dgx_monarch import (
    box_names,
    capacity_agreement,
    capacity_fit,
    delivery_faults,
    driver_footprint,
    driver_unload,
    h3_activation,
    h3_rows,
    mesh_safety,
    mesh_setup,
    render_memory_price,
    telemetry_fleet,
)
from dgx_monarch.actor import capacity_quote
from dgx_monarch.nodes import (
    fleet,
    fleet_price,
    loader_preflight,
    pending_load_relief,
    render_preflight,
    residency_record,
)
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.nodes.fleet_price import Phase
from dgx_monarch.topology import Topology, topology_from_preset
from test_capacity_agreement import _FakeHandle, _price, _reply
from test_fleet_quotes import _ready
from test_residency_status import status_row

_isolated, box = rig._isolated, rig.box
FLOOR = capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
SIZE = 8 * 2**30


def test_different_jobs_can_peak_in_different_phases():
    jobs = [[Phase(100, 5), Phase(25, 10)], [Phase(20, 5), Phase(95, 10)]]
    assert fleet_price.wave_bytes(jobs) == 190
    jobs.append([Phase(120, 30), Phase(115, 5)])
    expected = max(sum(p.private for p in active) + max(p.floor for p in active)
                   for active in product(*jobs))
    assert fleet_price.wave_bytes(jobs) == expected


def test_measured_load_preserves_cast_and_classic_bake():
    cast = SIZE * 2
    fit = capacity_fit.StockFit(True, True, SIZE, SIZE * 8, cast_bytes=cast, bake_bytes=SIZE)
    row = replace(_price("fits", size_bytes=SIZE), measured=fit.measured())
    load, resident = fleet_price._placement(row, SIZE, None, {}, "wan")
    assert load == Phase(capacity_fit.stock_required_bytes(SIZE, cast) + SIZE, FLOOR)
    assert resident == cast


def test_other_slot_is_never_counted_as_a_drop():
    measured = capacity_fit.StockFit(True, True, SIZE, SIZE * 8, credit_bytes=100, dropped="old").measured()
    row = replace(_price("fits", size_bytes=SIZE), measured=measured, would_load="swap",
                  resident_bytes={"uncond": SIZE})
    load, resident = fleet_price._placement(row, SIZE, 0, {}, "wan")
    assert load == Phase(capacity_fit.stock_required_bytes(SIZE) - 100, FLOOR)
    assert resident == SIZE - 100


def test_each_slab_gets_its_own_stack_and_the_pair_shares_the_floor():
    slab = capacity_fit.SlabFit(True, True, SIZE, 8 * SIZE, FLOOR, lora_bytes=1000)
    row = replace(_price("fits", size_bytes=SIZE), measured=None, slab_measured=slab.measured(),
                  use_slab=True)
    load, resident = fleet_price._placement(row, SIZE, 0, {}, "wan")
    assert fleet_price.wave_bytes([[load], [load]]) == (SIZE + 1000) * 2 + FLOOR
    assert resident == SIZE


def test_a_lora_change_in_a_held_slab_adds_no_second_copy_to_the_wave():
    """The Worker swaps in the slab it holds, so the wave is charged the change and not the file again."""
    fresh = capacity_fit.SlabFit(True, True, SIZE, 8 * SIZE, FLOOR).measured()
    changed = dict(fresh, required_bytes=1000 + FLOOR, in_place_bytes=1000, fresh_required_bytes=SIZE + FLOOR)
    row = replace(_price("fits", size_bytes=SIZE), measured=None, slab_measured=changed, use_slab=True,
                  would_load="swap")
    load, resident = fleet_price._placement(row, SIZE, 0, {}, "wan")
    assert load == Phase(1000 + FLOOR, FLOOR) and resident == 0


def test_unmeasured_cast_leaves_known_peer_load_in_place():
    unknown, weights = fleet_price._placement(None, SIZE, None, {}, "wan")
    assert weights == 0
    known, _ = fleet_price._placement(None, SIZE, 0, {"slab_weights": False}, "wan")
    assert fleet_price.wave_bytes([[known], [unknown]]) == capacity_fit.stock_required_bytes(SIZE)


@pytest.fixture
def wave(monkeypatch, tmp_path, box):
    monkeypatch.setattr(rig, "DIT_BYTES", SIZE)
    rig._h3_rig(monkeypatch, tmp_path, preset="auto")
    rig._comfy(monkeypatch, box, models=())
    handle = _ready()
    handle.owns_hosts = False
    handle.gpus_per_host = 4
    handle.active_worker_args = {"slab_weights": False, "lora_low_rss": False}
    for i in range(handle.world):
        handle.replies[i]["quotes"] = [_price("fits", size_bytes=SIZE).to_row()]
    mesh = MeshSpec(handle, "uly2+fsdp", "auto", True, {"slab_weights": True})
    spec = ModelSpec(mesh, rig.UNET, slot="uncond")
    latent = rig._h3_latent()
    job = rig._h3_request()
    activation = h3_activation.activation_bytes_for(h3_rows.rows_from_request(job, latent), 1)
    reserve = driver_footprint.reserve_bytes(handle.active_worker_args)

    def run(width, *, loras=()):
        target = spec
        for name, strength in loras:
            target = target.with_lora(name, strength)
        target_auth = SimpleNamespace(model_request=target.request_dict())
        return fleet_price.preflight(target, handle, target_auth, [job] * width, tuple(range(4)), latent, 1.0, "euler")

    residency_record.placed({"cond": "previous"})
    yield SimpleNamespace(run=run, box=box, handle=handle, activation=activation, reserve=reserve)
    residency_record.reset()


@pytest.mark.parametrize("evicted", [True, False])
def test_partial_wave_with_one_reuse_and_one_cold_actor(monkeypatch, wave, evicted):
    handle = wave.handle
    row = replace(_price("fits", size_bytes=SIZE), would_load="reuse", priced=False,
                  holds_resident={"cond": "stock"},
                  measured=capacity_quote._reuse_measured(SIZE, 0))
    handle.replies[1]["quotes"] = [row.to_row()]
    handle.replies[2] = TimeoutError()
    status = [status_row(0, 1) for _ in range(4)]
    status[1]["models"]["cond"] = {"request_key": repr((rig.UNET, (), (), "int8"))}
    status[1]["models"]["gpu_evicted"] = ["cond"] if evicted else []
    monkeypatch.setattr(pending_load_relief, "status_rows_here", lambda mesh: status)
    weight = SIZE if evicted else 0
    load = capacity_fit.stock_required_bytes(SIZE) - FLOOR
    assert wave.activation > load and wave.reserve == FLOOR
    wave.box.mem = SIZE + weight + wave.activation * 2 + wave.reserve - 1
    with pytest.raises(mesh_safety.StockLoadCapacityError, match="1 more byte,"):
        wave.run(2)
    assert residency_record.held("previous")
    wave.box.mem += 1
    wave.run(2)
    assert all(i < 2 for _, i in handle.events)
    assert all(q["specs"][0]["slot"] == "cond" for q in handle.requests)


@pytest.mark.parametrize("broken", ["silent", "missing", "changed"])
def test_no_partial_or_stale_price(wave, broken):
    wave.box.mem = SIZE * 100
    if broken == "silent":
        wave.handle.replies[1] = TimeoutError()
    elif broken == "missing":
        wave.handle.replies[1]["quotes"] = []
    else:
        wait = wave.handle._await_or_evict

        def change(index, timeout):
            wave.handle.setup_generation += 1
            return wait(index, timeout)
        wave.handle._await_or_evict = change
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError):
        wave.run(2)
    assert residency_record.held("previous")


def test_recovered_room_reprices_the_local_jobs_before_admission(monkeypatch, wave):
    calls = rig._comfy(monkeypatch, wave.box, models=((rig.H3TextEncoder, 1000),))
    wave.box.mem = SIZE + wave.activation + wave.reserve - 1000
    wave.run(1)
    assert calls.unload == 1
    assert wave.handle.events == [("send", 0), ("await", 0)] * 2


def test_one_job_bakes_while_the_other_samples(wave):
    bake = wave.activation * 2
    fit = capacity_fit.StockFit(True, True, SIZE, bake * 3, bake_bytes=bake)
    row = replace(_price("fits", size_bytes=SIZE), measured=fit.measured())
    wave.handle.replies[0]["quotes"] = [row.to_row()]
    wave.box.mem = fit.required_bytes + SIZE + wave.activation - 1
    assert wave.box.mem > 2 * (SIZE + wave.activation) + FLOOR
    assert wave.box.mem > fit.required_bytes + capacity_fit.stock_required_bytes(SIZE) - FLOOR
    loras = (("style.safetensors", 0.5),)
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        wave.run(2, loras=loras)
    wave.box.mem += 1
    wave.run(2, loras=loras)


def test_disabling_one_estimate_keeps_the_other(monkeypatch, wave):
    monkeypatch.setenv(mesh_safety.ACTIVATION_PREFLIGHT_DISABLE_ENV, "1")
    wave.box.mem = capacity_fit.stock_required_bytes(SIZE)
    wave.run(1)
    wave.box.mem -= 1
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        wave.run(1)
    monkeypatch.delenv(mesh_safety.ACTIVATION_PREFLIGHT_DISABLE_ENV)
    monkeypatch.setenv(driver_footprint.DRIVER_PREFLIGHT_DISABLE_ENV, "1")
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        wave.run(1)


def test_a_changed_generation_during_status_cannot_confirm_reuse(monkeypatch, wave):
    handle = wave.handle
    row = replace(_price("fits", size_bytes=SIZE), would_load="reuse", priced=False,
                  holds_resident={"cond": "stock"},
                  measured=capacity_quote._reuse_measured(SIZE, 0))
    handle.replies[0]["quotes"] = [row.to_row()]

    def stale(mesh):
        handle.setup_generation += 1
        return None

    monkeypatch.setattr(pending_load_relief, "status_rows_here", stale)
    wave.box.mem = 100 * SIZE
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError):
        wave.run(1)


@pytest.mark.parametrize("change", ["base", "generation", "policy"])
def test_a_partial_wave_rechecks_every_price_after_a_trim(monkeypatch, wave, change):
    from dgx_monarch import driver_unload

    handle = wave.handle
    wave.box.mem = wave.activation + wave.reserve - 1
    row = replace(_price("fits", size_bytes=SIZE), would_load="reuse", priced=False,
                  holds_resident={"cond": "stock"},
                  measured=capacity_quote._reuse_measured(SIZE, 0))
    handle.replies[0]["quotes"] = [row.to_row()]
    status = status_row(0, 1, cond={"request_key": repr((rig.UNET, (), (), "int8"))})
    monkeypatch.setattr(pending_load_relief, "status_rows_here", lambda mesh: [status] * 4)
    handle.call_all = lambda *a, **kw: pytest.fail("no real trim")
    trims = []

    def trim(target):
        assert target is handle
        before = wave.box.mem
        trims.append(target)
        wave.box.mem += 1
        if change == "generation":
            target.setup_generation += 1
        elif change == "policy":
            target.active_worker_args["slab_weights"] = True
        else:
            target.replies[0]["quotes"] = [_price("fits", size_bytes=SIZE).to_row()]
        return driver_unload.Trimmed(4, before, wave.box.mem)

    monkeypatch.setattr(driver_unload, "trim_actors", trim)
    error = mesh_safety.StockLoadCapacityError if change == "base" else capacity_agreement.FleetQuoteUnavailableError
    with pytest.raises(error):
        wave.run(1)
    assert trims == [handle]
    assert handle.events == [("send", 0), ("await", 0)] * (2 if change == "base" else 1)
    assert residency_record.held("previous")


@pytest.mark.parametrize("live,requested", [(8, 5), (5, 8)])
@pytest.mark.parametrize("first", [True, False])
def test_the_reserve_comes_from_the_serving_setup(monkeypatch, wave, live, requested, first):
    handle = wave.handle
    names = ("a", "b") if first else ("b", "a")
    handle.owns_hosts, handle.gpus_per_host = True, 2
    handle.config = SimpleNamespace(hosts=[SimpleNamespace(name=name) for name in names])
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda name: name == "a")
    local = (0, 1) if first else (2, 3)
    handle.active_worker_args["uma_reserve_gb"] = live
    cached = SimpleNamespace(active_worker_args={"uma_reserve_gb": requested})
    spec = ModelSpec(MeshSpec(cached, "uly2+fsdp", "auto", True, cached.active_worker_args), rig.UNET)
    auth = SimpleNamespace(model_request=spec.request_dict(), worker_args=cached.active_worker_args)
    wave.box.mem = 2 * (SIZE + wave.activation) + live * 2**30 - 1

    def run():
        fleet_price.preflight(spec, handle, auth, [rig._h3_request()] * 4, local,
                              rig._h3_latent(), 1.0, "euler")

    with pytest.raises(mesh_safety.StockLoadCapacityError):
        run()
    wave.box.mem += 1
    run()
    assert {index for _, index in handle.events} == set(local)


def test_a_drop_after_the_quote_expires_a_swap(monkeypatch, wave):
    fit = capacity_fit.StockFit(True, True, SIZE, 8 * SIZE, credit_bytes=SIZE, dropped="old")
    row = replace(_price("fits", size_bytes=SIZE), would_load="swap", measured=fit.measured(),
                  holds_resident={"cond": "stock"}, resident_bytes={"cond": SIZE},
                  resident_names={"cond": "old"})
    wave.handle.replies[0]["quotes"] = [row.to_row()]
    wave.box.mem = wave.activation + wave.reserve
    wave.run(1)
    price = fleet_price.wave_bytes

    def drop(jobs):
        residency_record.note_unloaded()
        return price(jobs)

    monkeypatch.setattr(fleet_price, "wave_bytes", drop)
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError, match="residency changed"):
        wave.run(1)
    assert not residency_record.held("previous")


@pytest.mark.parametrize("case", ["generation", "witness", "rank", "unload", "workers", "unchanged"])
def test_the_wave_price_must_still_hold_at_lease_time(wave, case):
    wave.box.mem = 100 * SIZE
    check = wave.run(1)
    handle = wave.handle
    if case == "generation":
        handle.setup_generation += 1
    elif case == "witness":
        handle.worker_capabilities[0]["host"] = "elsewhere"
    elif case == "rank":
        handle.worker_capabilities[0]["rank"] = False
    elif case == "unload":
        residency_record.note_unloaded()
    elif case == "workers":
        handle.workers = object()
    else:
        check()
        return
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError):
        check()


ARGS = {"slab_weights": False, "lora_low_rss": False}
NAMES = ("here", "away")


def _pair(independent):
    config = SimpleNamespace(hosts=[SimpleNamespace(name=n, address="") for n in NAMES], worker_args={})
    h = _FakeHandle(2, {}, gpus_per_host=1, config=config)
    h.owns_hosts, h.n_hosts = True, 2
    h.effective_worker_args = lambda requested=None: dict(requested or {})
    h.active_worker_args = ARGS.copy()
    h.setup_generation = 2 if independent else 1
    topo = Topology(world=1) if independent else topology_from_preset("uly2+fsdp", 2)
    h.setup_key = mesh_setup.nccl_setup_key(topo, "auto", True)
    if independent:
        h.setup_key = (*h.setup_key, "fleet")
    mesh_setup.publish_worker_capabilities(h, [
        {"rank": 0 if independent else i, "world": topo.world, "host": host}
        for i, host in enumerate(NAMES)])
    return h


@pytest.fixture
def pair(monkeypatch, box):
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda name: name == "here")
    monkeypatch.setattr(delivery_faults, "fleet_addresses", lambda _: [])
    monkeypatch.setenv(driver_unload.DRIVER_UNLOAD_DISABLE_ENV, "1")
    residency_record.reset()
    yield _pair(False), _pair(True)
    residency_record.reset()


@pytest.mark.parametrize("window", ["load", "sample"])
def test_ordinary_shard_and_independent_full_copy(pair, box, tmp_path, monkeypatch, window):
    original, live = pair
    monkeypatch.setattr(rig, "UNET", "synthetic_h3_bf16.safetensors")
    monkeypatch.setattr(rig, "DIT_BYTES", SIZE)
    rig._h3_rig(monkeypatch, tmp_path, preset="auto")
    rig._comfy(monkeypatch, box, models=())
    monkeypatch.setattr(render_preflight, "sniff_checkpoint", lambda _: ("minimax_h3", "bf16"))
    monkeypatch.setattr(render_memory_price, "comfy_render_memory_bound", lambda *_: None)
    spec = ModelSpec(MeshSpec(original, "uly2+fsdp", "auto", True, ARGS.copy()), rig.UNET)
    assert box_names.local_actor_indices(original) == box_names.local_actor_indices(live) == (0,)
    quant = render_preflight.sniff_checkpoint(str(tmp_path / rig.UNET))[1]
    ordinary = loader_preflight.fsdp_shard_world(spec.mesh, spec.mesh.worker_args, quant)
    assert ordinary == 2
    estimate = loader_preflight.placement_estimate(
        driver_footprint.DRIVER_STACK_FAMILIES["minimax_h3"],
        mem_available=100 * SIZE, weight_bytes=SIZE, weights_resident=False,
        co_resident=driver_footprint.rank0_co_resident(spec.mesh), slab_weights=False,
        reserve=FLOOR, fsdp_world=ordinary)
    assert estimate.weight_bytes == driver_footprint.fsdp_shard_build_bytes(SIZE, 2) < SIZE
    assert estimate.arena_bytes == 0
    original.defunct = True
    live.replies[0] = dict(_reply(0, _price("fits", size_bytes=SIZE), host="here"), world=1)
    latent = rig._h3_latent()
    job = dict(rig._h3_request(), negative=[], seed=1)
    activation = h3_activation.activation_bytes_for(h3_rows.rows_from_request(job, latent), 1)
    load = capacity_fit.stock_required_bytes(SIZE)
    sample = FLOOR + SIZE + activation
    assert sample > load and driver_footprint.reserve_bytes(ARGS) == FLOOR
    if window == "load":
        monkeypatch.setenv(mesh_safety.ACTIVATION_PREFLIGHT_DISABLE_ENV, "1")
    needed = load if window == "load" else sample

    actions, waves = [], []
    price = fleet_price.wave_bytes

    def capture(jobs):
        waves.append(jobs)
        return price(jobs)

    def setup(handle, topology, attention, sync, args, **kwargs):
        assert handle is live and topology == Topology(world=1) and kwargs["fleet"]
        assert (*mesh_setup.nccl_setup_key(topology, attention, sync), "fleet") == live.setup_key
        assert args == live.active_worker_args
        return object()

    class Progress:
        port = 1

        def __init__(self, *args, **kwargs):
            actions.append("open")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            actions.append("close")

    def submit(index, request, **kwargs):
        assert request["model"] == spec.request_dict()
        actions.append(("submit", index))
        return request["render_seq"]

    monkeypatch.setattr(fleet_price, "wave_bytes", capture)
    monkeypatch.setattr(telemetry_fleet, "fleet_jobs", telemetry_fleet.FleetJobs())
    monkeypatch.setattr(fleet, "ProgressReceiver", Progress)
    monkeypatch.setattr(fleet, "pack_latent", lambda x: x)
    monkeypatch.setattr(fleet, "conditioning_for_wire", lambda x: x)
    monkeypatch.setattr(fleet, "read_latent_result", lambda i, *args: torch.tensor([[i]]))
    monkeypatch.setattr(fleet.consent_waiver, "stamp_request", lambda *args: None)
    monkeypatch.setattr(mesh_setup, "ensure_request_setup", setup)
    monkeypatch.setattr(mesh_setup, "token_kwargs", lambda token: {})
    monkeypatch.setattr(mesh_setup, "prepare_sample", lambda *args: actions.append("lease"))
    live.submit_sample_to = submit
    live.collect_one = lambda i, timeout_s: {"latent": i, "host": NAMES[i % 2], "rank": 0, "sample_s": 0.1}
    live.cancel_sample = lambda *args, **kwargs: None

    def run():
        return fleet.DGXMonarchFleetKSampler()._fleet_bound(
            spec, latent, [job, job], 1, 1.0, "euler", "simple", live, SimpleNamespace(track=lambda _: None))

    box.mem = needed - 1
    with pytest.raises(mesh_safety.StockLoadCapacityError, match="1 more byte,"):
        run()
    assert actions == []
    box.mem += 1
    result, = run()
    assert result["samples"].flatten().tolist() == [0, 1]
    assert actions.count("lease") == 2 and actions.count("close") == 2
    assert ("submit", 0) in actions and ("submit", 1) in actions
    assert original.events == [] and live.events == [("send", 0), ("await", 0)] * 2
    assert len(waves) == 2
    for wave in waves:
        phases, = wave
        assert phases[0] == fleet_price.Phase(load, FLOOR)
        assert price(wave) == needed
        if window == "sample":
            assert fleet_price.Phase(sample, FLOOR) in phases
