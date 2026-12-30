"""The one residency record the render-site checks read (nodes/residency_record).

Each case below failed on the session memos the record replaces (the old
writers, as the old code called them, recorded the red runs): a plain render
of another file left a pipelined submission's credit standing; a price that
cleared before any dispatch credited the retry; a second loader into the slot
left the first one credited; a recycle and a deferral left an explicit
preset's DiT credited; a render of another file that failed left the first
file credited. Then the writers at the real sites (the dispatch, the
PendingRender, the loader's eager load, the BasicScheduler's sigmas, the Fleet
node's jobs), the doubt the record asks the Workers about, and the record's
own rules.

CPU only, on the driver-unload rig of ``test_driver_unload``.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import test_driver_unload as rig
import test_residency_rule as rule
from dgx_monarch import driver_footprint, h3_activation, h3_rows, mesh_safety
from dgx_monarch.nodes import pending_load_relief, recycle_drain, residency_record
from dgx_monarch.nodes.common import ModelSpec
from residency_status_helpers import ready_group, status_row
from test_driver_unload import UNET, _comfy, _h3_need, _h3_rig

_isolated, box, _fresh, h3, ltx = rig._isolated, rig.box, rule._fresh, rule.h3, rule.ltx
_render, _ltx_render = rule._render, rule._ltx_render

OTHER = "minimax_h3_other_int8.safetensors"
_GIB = 2 ** 30


def _rendered(name: str) -> None:
    residency_record.settled(residency_record.dispatched({"cond": name}))


def _loaded(name: str, slot: str = "cond") -> None:
    """A load into the slot completed, as the loader records it."""
    with residency_record.loading({slot: name}):
        pass


# --- the red runs: each credit the old memos gave ------------------------------------------


def test_a_plain_render_of_another_file_ends_a_pipelined_submissions_credit(h3):
    residency_record.dispatched({"cond": UNET})   # a pipelined push of the file
    _rendered(OTHER)                              # a plain render of another file
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        _render(h3)


def test_a_price_that_cleared_before_any_dispatch_earns_no_credit(ltx, box):
    box.mem = rule.PENDING_FITS
    _ltx_render(ltx)              # the check clears and the render stops before dispatch
    box.mem = 8 * _GIB
    with pytest.raises(Exception, match="driver-side footprint preflight"):
        _ltx_render(ltx)


@pytest.fixture
def h3_preset(monkeypatch, tmp_path, box):
    """H3 under an explicit uly2 whose loader node loaded the DiT; the box reads
    room for the activations alone."""
    rig_ = _h3_rig(monkeypatch, tmp_path, preset="uly2")
    box.mem = _h3_need(weights=0) + 4 * _GIB
    _comfy(monkeypatch, box, models=())
    return ModelSpec(mesh=rig_.model.mesh, unet_name=UNET)


def test_a_second_loader_into_the_slot_ends_the_first_ones_credit(h3_preset):
    _loaded(OTHER)
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        _render(h3_preset)


def test_a_recycle_ends_an_explicit_presets_credit(h3_preset):
    recycle_drain.drop_residency_memos()
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        _render(h3_preset)


def test_a_failed_dispatch_of_another_file_is_not_a_credit(h3):
    _rendered(UNET)
    # A render of OTHER reached the Workers, which drop the slot before they load
    # another file into it, and failed; no Worker answers the status read here.
    residency_record.failed(residency_record.dispatched({"cond": OTHER}))
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        _render(h3)


def test_a_file_held_only_in_the_other_slot_is_charged(h3):
    """A Worker reuses only what the slot it loads into holds: the file in the
    unconditional slot loads again, whole, into the conditional one."""
    _loaded(OTHER)
    _loaded(UNET, "uncond")
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        _render(h3)


@pytest.mark.parametrize("short", [False, True])
def test_each_h3_check_charges_a_pending_model_without_replacing_the_previous_one(
        monkeypatch, h3, box, short):
    from dgx_monarch.nodes import gate_capacity_stop, render_preflight

    _loaded(OTHER)
    before = dict(residency_record._SLOTS)
    box.mem = _h3_need(weights=rig.DIT_BYTES) - int(short)
    activations = rig._estimates(monkeypatch)
    footprints = []
    estimate = driver_footprint.estimate_driver_footprint

    def capture(**kwargs):
        footprints.append(estimate(**kwargs))
        return footprints[-1]

    monkeypatch.setattr(driver_footprint, "estimate_driver_footprint", capture)
    for check in (render_preflight.activation_footprint_preflight_for_request,
                  render_preflight.activation_footprint_preflight_for_request,
                  gate_capacity_stop.ceremony_activation_preflight):
        args = h3, rig._h3_request(), rig._h3_latent()
        if short:
            with pytest.raises(mesh_safety.StockLoadCapacityError):
                check(*args)
        else:
            check(*args)
        for estimates in (footprints, activations):
            entry, = estimates
            assert entry.weight_bytes == rig.DIT_BYTES
            assert entry.reserve == 5 * _GIB and entry.mem_available == box.mem
            estimates.clear()
        assert residency_record.held(OTHER) and not residency_record.held(UNET)
        assert residency_record._SLOTS == before


def test_synthetic_deferred_int8_under_uly2_pays_both_driver_charges(monkeypatch, tmp_path, box):
    """Use a synthetic INT8 file and fixed rows to isolate the two driver estimates.

    The fixture suppresses pending load relief. The sampler stops before
    adoption, so neither a Worker load nor a render is attempted. The BF16
    stock decision at the same budget is tested in test_first_use_prices.
    """
    rig_ = _h3_rig(monkeypatch, tmp_path, preset="uly2")
    residency_record.reset()                      # the deferral: no load reached the Workers
    monkeypatch.setattr(driver_footprint, "file_size_bytes", lambda _path: 40_468_411_160)
    monkeypatch.setattr(h3_rows, "rows_from_request", lambda *_a, **_k: h3_rows.H3Rows(
        video=8281, audio=4, frame_rows=8281, latent_t=1, resolved=True))
    box.mem = int(74.0 * _GIB)
    calls = _comfy(monkeypatch, box, models=())
    seen: list = []
    real = h3_activation.estimate_h3_activation
    monkeypatch.setattr(h3_activation, "estimate_h3_activation",
                        lambda **kw: seen.append(real(**kw)) or seen[-1])
    footprints: list = []
    real_footprint = driver_footprint.estimate_driver_footprint
    monkeypatch.setattr(driver_footprint, "estimate_driver_footprint",
                        lambda **kw: footprints.append(real_footprint(**kw)) or footprints[-1])
    _render(ModelSpec(mesh=rig_.model.mesh, unet_name=UNET))
    assert [e.weight_bytes for e in footprints] == [40_468_411_160]
    footprint = footprints[0]
    assert footprint.arena_bytes == 0 and footprint.projected == 40_468_411_160
    assert footprint.usable == 69 * _GIB and footprint.fits

    assert [e.weight_bytes for e in seen] == [40_468_411_160]
    activation = seen[0]
    assert (activation.sp_degree, activation.rows.total, activation.rows_per_rank) == (2, 8285, 4143)
    assert activation.projected == 40_468_411_160 + 11 * _GIB + 4143 * 12 * 5376 * 2 + 8285 * 73_728
    assert activation.usable == 69 * _GIB and activation.fits
    assert calls.unload == 0
    assert residency_record.credit(UNET, lambda: None)[0] is False


# --- the doubt a failed dispatch leaves ------------------------------------------------------


def _row(cond: str | None, *, evicted: tuple[str, ...] = (), rank: int = 0) -> dict:
    held = None if cond is None else {"request_key": repr((cond, (), (), "int8"))}
    return status_row(rank, 2, cond=held, gpu_evicted=list(evicted))


@pytest.mark.parametrize(("rows", "credited", "after"), [
    ([_row(UNET)], True, {UNET}),
    ([_row(OTHER)], False, {OTHER}),
    ([_row(None)], False, None),
    ([_row(UNET, evicted=("cond",))], False, None),
    ([_row(UNET), _row(OTHER, rank=1)], False, None),        # the ranks disagree
    ([{"rank": 0, "models": {"cond": {"request_key": "not a tuple"}}}], False, None),
])
def test_a_slot_in_doubt_credits_only_a_name_every_rank_confirms(rows, credited, after):
    residency_record.reset()
    residency_record.failed(residency_record.dispatched({"cond": UNET}))
    assert residency_record.credit(UNET, lambda: rows) == (credited, "")
    slot = residency_record._SLOTS.get("cond")
    assert (None if slot is None else set(slot.names)) == after
    assert slot is None or slot.state == residency_record.HOLDS   # settled either way


@pytest.mark.parametrize("ask", [lambda: None, lambda: [], lambda: 1 / 0])
def test_a_slot_in_doubt_with_no_answer_credits_nothing_and_says_why(ask):
    residency_record.reset()
    residency_record.failed(residency_record.dispatched({"cond": UNET}))
    assert residency_record.credit(UNET, ask) == (False, residency_record.DOUBT_NOTE)
    assert residency_record._SLOTS["cond"].state == residency_record.MAY_HOLD


def test_an_answer_never_overwrites_a_newer_word():
    """The question runs outside the lock: a dispatch written meanwhile stands."""
    residency_record.reset()
    residency_record.failed(residency_record.dispatched({"cond": UNET}))

    def ask():
        residency_record.dispatched({"cond": OTHER})
        return [_row(UNET)]

    assert residency_record.credit(UNET, ask) == (False, "")
    assert residency_record.held(OTHER)


def test_the_render_site_asks_this_boxs_ranks_only(monkeypatch):
    rows = [_row(UNET, rank=0), _row(None, rank=1)]
    monkeypatch.setattr("dgx_monarch.driver_footprint.host_is_local", lambda name: name == "head")
    hosts = (SimpleNamespace(name="head"), SimpleNamespace(name="sibling"))
    handle = SimpleNamespace(call_all=lambda *_a, **_k: rows, owns_hosts=True, gpus_per_host=1,
                             world=2, config=SimpleNamespace(hosts=hosts))
    ready_group(handle)
    assert pending_load_relief.status_rows_here(SimpleNamespace(handle=handle)) == rows[:1]
    assert pending_load_relief.status_rows_here(SimpleNamespace(handle=None)) is None


# --- the record's own rules -------------------------------------------------------------------


def test_a_reuse_of_what_the_slot_holds_changes_nothing():
    residency_record.reset()
    _rendered(UNET)
    token = residency_record.dispatched({"cond": UNET})
    assert token is not None and residency_record.held(UNET)
    residency_record.settled(token)
    assert residency_record.held(UNET)
    assert residency_record.dispatched({"cond": {"unet_name": UNET, "loras": [["l", 1.0]]}})


def test_under_cfg_parallel_the_uncond_slot_here_is_no_longer_known():
    """Dual-model cfg2 loads the unconditional model on the second rank only."""
    residency_record.reset()
    _loaded(OTHER, "uncond")
    request = {"model": {"unet_name": UNET}, "uncond_model": {"unet_name": OTHER}}
    residency_record.dispatched(residency_record.render_slots(request, SimpleNamespace(cfg=2)))
    assert residency_record.held(UNET) and "uncond" not in residency_record._SLOTS
    residency_record.dispatched(residency_record.render_slots(request, {"cfg": 1}))
    assert residency_record.held(OTHER, "uncond")


def test_a_load_that_completes_after_its_own_retrys_door_holds_the_model():
    """The loader's heal empties the record and the retried load returns."""
    residency_record.reset()
    with pytest.raises(RuntimeError, match="delivery failed"), residency_record.loading({"cond": UNET}):
        raise RuntimeError("delivery failed")
    pending_load_relief.note_unloaded()
    assert not residency_record.held(UNET)
    # The loader enters eager_load again only after the heal has returned.
    with residency_record.loading({"cond": UNET}):
        pass
    assert residency_record.held(UNET) and not residency_record.unloaded()


def test_a_load_that_raises_leaves_the_slot_in_doubt():
    residency_record.reset()
    _loaded(OTHER)
    with pytest.raises(RuntimeError), residency_record.loading({"cond": UNET}):
        raise RuntimeError("the load failed")
    slot = residency_record._SLOTS["cond"]
    assert (slot.state, slot.names) == (residency_record.MAY_HOLD, frozenset({OTHER, UNET}))


# --- the writers at the real sites ------------------------------------------------------------


@pytest.fixture
def direct(monkeypatch):
    """The real submit path down to the sample dispatch (render_sessions_helpers)."""
    from dgx_monarch import mesh_setup
    from render_sessions_helpers import _real_handle, _stub_direct_submit

    residency_record.reset()
    handle = _real_handle()
    calls: list = []
    spec = _stub_direct_submit(monkeypatch, handle,
                               lambda *_a, **_k: calls.append("submit") or object())
    monkeypatch.setattr(mesh_setup, "release_sample", lambda _future: None)
    monkeypatch.setattr(mesh_setup, "abandon_sample", lambda _future: None)
    yield SimpleNamespace(handle=handle, spec=spec, calls=calls)
    residency_record.reset()


def _submit(spec):
    from dgx_monarch.nodes import common
    from dgx_monarch.nodes.pending import PendingRenderHandoff

    return common.submit_render(spec, {}, {"samples": object()}, cfg_value=1.0, steps_hint=2,
                                handoff=PendingRenderHandoff())


def test_the_dispatch_writes_the_record_and_the_result_settles_it(direct):
    direct.handle.collect_sample = lambda *_a, **_k: []
    pending = _submit(direct.spec)
    assert direct.calls == ["submit"]
    assert residency_record._SLOTS["cond"].token is pending.residency is not None
    pending.result()
    slot = residency_record._SLOTS["cond"]
    assert (slot.state, slot.names, slot.token) == (
        residency_record.HOLDS, frozenset({"model.safetensors"}), None)


def test_a_dual_model_dispatch_under_cfg2_forgets_the_uncond_slot_here(monkeypatch, direct):
    """The real dispatch writes the slots the topology loads on this box: under
    cfg2 the first rank keeps the conditional model alone."""
    from dgx_monarch.nodes import common
    from dgx_monarch.nodes.pending import PendingRenderHandoff
    from dgx_monarch.topology import Topology

    monkeypatch.setattr(common, "resolve_topology",
                        lambda *_a: (Topology(world=2, cfg=2), False, "test"))
    direct.handle.world = 2
    _loaded(OTHER, "uncond")
    common.submit_render(direct.spec, {"uncond_model": {"unet_name": OTHER}},
                         {"samples": object()}, cfg_value=4.0, steps_hint=2,
                         handoff=PendingRenderHandoff()).abandon()
    assert direct.calls == ["submit"]
    assert "uncond" not in residency_record._SLOTS


def test_a_failed_or_abandoned_render_leaves_its_slot_in_doubt(direct):
    def collect(*_a, **_k):
        raise RuntimeError("the render failed")

    direct.handle.collect_sample = collect
    with pytest.raises(RuntimeError):
        _submit(direct.spec).result()
    assert residency_record._SLOTS["cond"].state == residency_record.MAY_HOLD
    residency_record.reset()
    _submit(direct.spec).abandon()
    assert residency_record._SLOTS["cond"].state == residency_record.MAY_HOLD


def test_a_dispatch_that_raises_leaves_its_slot_in_doubt(monkeypatch, direct):
    from dgx_monarch import mesh_setup

    def refuse(*_a, **_k):
        raise RuntimeError("the dispatch failed")

    monkeypatch.setattr(mesh_setup, "submit_sample", refuse)
    with pytest.raises(RuntimeError, match="the dispatch failed"):
        _submit(direct.spec)
    assert residency_record._SLOTS["cond"].state == residency_record.MAY_HOLD


def test_a_render_refused_before_its_dispatch_writes_nothing(monkeypatch, direct):
    from dgx_monarch import mesh_setup

    def refuse(*_a, **_k):
        raise RuntimeError("setup refused")

    monkeypatch.setattr(mesh_setup, "ensure_request_setup", refuse)
    _loaded(OTHER)
    with pytest.raises(RuntimeError, match="setup refused"):
        _submit(direct.spec)
    assert residency_record.held(OTHER) and not residency_record.held("model.safetensors")


def test_the_loader_and_the_basic_scheduler_write_their_loads(monkeypatch):
    import torch

    from dgx_monarch import capacity_agreement
    from dgx_monarch.nodes import consent_projection, loader_preflight, loaders, samplers
    from dgx_monarch.nodes.common import MeshSpec
    from test_abandoned_wedge_heal import _eager_handle, eager_seams  # noqa: F401

    residency_record.reset()
    events: list = []
    handle = _eager_handle("live", events)
    monkeypatch.setattr(loaders, "ensure_live", lambda value, **_k: value)
    monkeypatch.setattr(samplers, "ensure_live", lambda value, **_k: value)
    import contextlib

    from dgx_monarch import mesh_setup
    from dgx_monarch.nodes import render_preflight, render_session

    monkeypatch.setattr(mesh_setup, "ensure_request_setup", lambda *_a, **_k: object())
    monkeypatch.setattr(render_session, "mutation_render_session",
                        lambda _handle: contextlib.nullcontext())
    monkeypatch.setattr(render_preflight, "preflight_sol_sequence_parallel", lambda *_a: None)
    records = []

    def record(load, replies, world, *, slot, handle):
        assert load is None
        records.append((slot, world, handle))

    monkeypatch.setattr(loader_preflight, "preflight_loader_footprint", lambda *_a, **_k: None)
    monkeypatch.setattr(consent_projection, "project_for_loader", lambda *_a, **_k: None)
    monkeypatch.setattr(loader_preflight, "record_rescue_row", record)
    monkeypatch.setattr(capacity_agreement, "agree_load", lambda *_a, **_k: None)
    mesh = MeshSpec(handle=handle, topology_preset="uly2", attention="TORCH_FLASH",
                    sync_ulysses=True)
    loaders.DGXMonarchUNETLoader().load(mesh, "x.safetensors")
    assert records == [("cond", 2, handle)]
    assert residency_record.held("x.safetensors")
    from test_abandoned_wedge_heal import _scheduler_peers

    model = ModelSpec(mesh, "y.safetensors")
    handle.call_all, checked = _scheduler_peers(monkeypatch, handle, model, prior="x.safetensors")
    result, = samplers.DGXMonarchBasicScheduler().get_sigmas(model, "normal", 2, 1.0)
    checked()
    assert torch.equal(result, torch.tensor([1.0, 0.0]))
    assert residency_record.held("y.safetensors") and not residency_record.held("x.safetensors")
    residency_record.reset()


def test_the_fleet_writes_its_rank_zero_jobs(monkeypatch):
    """All local jobs identify their world-one group across a full and a short wave."""
    import test_pending_render_close as sessions
    from dgx_monarch import mesh_setup
    from dgx_monarch.nodes import fleet as fleet_mod
    from dgx_monarch.topology import Topology

    residency_record.reset()
    handle = sessions._real_handle()
    monkeypatch.setattr(sessions, "_real_handle", lambda: handle)
    token = mesh_setup.current_setup_token

    def ready(current):
        # Give the session rig the same independent group identity on both GPUs.
        if current.setup_key == ("fleet",):
            current.setup_key = (*mesh_setup.nccl_setup_key(Topology(world=1), "TORCH_FLASH", False), "fleet")
            current.owns_hosts, current.n_hosts, current.gpus_per_host = False, 1, 2
            mesh_setup.publish_worker_capabilities(current, [
                {"rank": 0, "world": 1, "host": "test"} for _ in range(2)])
        return token(current)

    real = fleet_mod._FleetAuthorization

    def authorize(args, _model, grant):
        collect = handle.collect_one
        handle.collect_one = lambda *a, **kw: dict(collect(*a, **kw), rank=0)
        return real(args, {"unet_name": "model.safetensors"}, grant)

    monkeypatch.setattr(mesh_setup, "current_setup_token", ready)
    monkeypatch.setattr(fleet_mod, "_FleetAuthorization", authorize)
    sessions.test_fleet_invocation_holds_one_session_across_bound_waves(monkeypatch)
    slot = residency_record._SLOTS["cond"]
    assert (slot.state, slot.names, slot.token) == (
        residency_record.HOLDS, frozenset({"model.safetensors"}), None)
    residency_record.reset()
