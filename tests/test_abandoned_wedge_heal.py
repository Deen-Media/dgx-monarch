"""One crashed render must not fail every queued job behind it (docs/TROUBLESHOOTING.md #87).

The heal authorizes a single observed recycle-and-retry when the only
dispatch obstruction is abandoned leases; every other busy state re-raises.
The retry also has to leave nothing behind: it is the one production path
that stamps a single render twice, each time into a fresh waiver-audit slot.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from dgx_monarch import mesh_runtime, mesh_session, mesh_setup
from dgx_monarch.mesh import MeshHandle
from dgx_monarch.nodes import (
    abandoned_heal,
    adaptive_steps,
    attention_waiver_preflight,
    common,
    consent_waiver,
    h3_ring_pad,
    pipeline,
    recycle_drain,
    render_preflight,
    render_submit,
)
from dgx_monarch.nodes.pending import PendingRenderHandoff
from dgx_monarch.nodes.submit_guard import SubmitRenderGuard
from render_sessions_helpers import _real_handle, _stub_direct_submit


class _Outcome:
    def __init__(self, ok):
        self.ok = ok
        self.status = type("S", (), {"value": "recycled" if ok else "blocked"})()
        self.detail = "probe"


def _handle(abandoned=0, active=0, recycle_ok=True, recycles=None):
    handle = MeshHandle.__new__(MeshHandle)
    handle.abandoned_sample_leases = {1: abandoned} if abandoned else {}
    handle.sample_leases = {1: active} if active else {}
    if recycles is None:
        recycles = []
    handle.recycle_detailed = lambda: recycles.append(1) or _Outcome(recycle_ok)
    handle._recycles = recycles
    return handle


class _Spec:
    def __init__(self, handle):
        self.handle = handle


class _Model:
    def __init__(self, handle):
        self.mesh = _Spec(handle)


@pytest.fixture(autouse=True)
def _no_pending_reads(monkeypatch):
    import dgx_monarch.rdma_read_job as rdma_read_job

    monkeypatch.setattr(
        rdma_read_job, "pending_job_count_for_handle", lambda handle: 0)


@pytest.fixture(autouse=True)
def _empty_audit_window():
    """The dispatch join window is process-wide, so every test starts it empty."""
    consent_waiver.reset_pending_audit()
    yield
    consent_waiver.reset_pending_audit()


def test_abandoned_only_wedge_heals_with_one_recycle():
    handle = _handle(abandoned=2)
    exc = mesh_setup.LifecycleBusyError("cannot dispatch")
    assert render_submit._heal_abandoned_wedge_once(_Model(handle), exc) is True
    assert handle._recycles == [1]


def test_live_lease_is_never_destroyed():
    handle = _handle(abandoned=1, active=1)
    exc = mesh_setup.LifecycleBusyError("cannot dispatch")
    assert render_submit._heal_abandoned_wedge_once(_Model(handle), exc) is False
    assert handle._recycles == []


def test_pending_rdma_read_blocks_the_heal(monkeypatch):
    import dgx_monarch.rdma_read_job as rdma_read_job

    monkeypatch.setattr(
        rdma_read_job, "pending_job_count_for_handle", lambda handle: 1)
    handle = _handle(abandoned=1)
    exc = mesh_setup.LifecycleBusyError("cannot dispatch")
    assert render_submit._heal_abandoned_wedge_once(_Model(handle), exc) is False
    assert handle._recycles == []


def test_no_abandonment_means_no_heal():
    handle = _handle(abandoned=0)
    exc = mesh_setup.LifecycleBusyError("cannot dispatch")
    assert render_submit._heal_abandoned_wedge_once(_Model(handle), exc) is False


def test_failed_recycle_keeps_the_original_refusal():
    handle = _handle(abandoned=1, recycle_ok=False)
    exc = mesh_setup.LifecycleBusyError("cannot dispatch")
    assert render_submit._heal_abandoned_wedge_once(_Model(handle), exc) is False
    assert handle._recycles == [1]


def test_healed_retry_reuses_the_adoption_evidence(monkeypatch):
    """The claim is one-shot: a healed retry must reuse the consumed context,
    never re-claim or re-consume."""
    consumed, attempts = [], []
    monkeypatch.setattr(
        render_submit, "_claim_adoption_context", lambda: "claim-token")
    monkeypatch.setattr(
        render_submit, "_consume_adoption_context_claim",
        lambda claim: consumed.append(claim) or {"evidence": "wire"})

    def fake_guarded(*args, **kwargs):
        attempts.append(kwargs["adoption_context"])
        if len(attempts) == 1:
            raise mesh_setup.LifecycleBusyError("cannot dispatch")
        return "pending"

    monkeypatch.setattr(render_submit, "_submit_render_guarded", fake_guarded)
    monkeypatch.setattr(
        render_submit, "run_guarded_submit",
        lambda guard, body, on_failure: body())
    monkeypatch.setattr(
        render_submit, "_heal_abandoned_wedge_once", lambda model, exc: True)
    out = render_submit.submit_render(
        object(), {}, {}, 1.0, 8, handoff=None)
    assert out == "pending"
    assert consumed == ["claim-token"]  # exactly one consume across the heal
    assert attempts == [{"evidence": "wire"}, {"evidence": "wire"}]


def test_non_mesh_handle_is_ignored():
    class _Foreign:
        mesh = _Spec(object())

    exc = mesh_setup.LifecycleBusyError("cannot dispatch")
    assert render_submit._heal_abandoned_wedge_once(_Foreign(), exc) is False


def test_a_healed_retry_frees_the_first_attempt_s_waiver_audit_slot(monkeypatch):
    """The abandoned attempt must free the audit slot its stamp took.

    A dispatch takes its slot when the request is stamped and PendingRender,
    which owns every later retirement, is built at the bottom of the same
    call. The heal crosses that window twice for one queued job: the first
    attempt stamps, fails inside submit_sample, and the retry mints a fresh
    render id that can never join the first slot. Held slots are never
    evicted, so a leaked one is held for the life of the ComfyUI process and
    512 of them refuse every later waived dispatch.
    """
    handle = _real_handle()
    handle.abandoned_sample_leases = {1: 1}
    handle.sample_leases = {}
    handle.recycle_detailed = lambda: _Outcome(True)
    stamped: list[str] = []

    def stamp_request(request, model, topo, world, render_id):
        stamped.append(render_id)
        consent_waiver._PENDING_AUDIT[render_id] = {"combo_key": "c"}
        return 1

    def submit_sample(*_args, **_kwargs):
        if len(stamped) == 1:
            raise mesh_setup.LifecycleBusyError("cannot dispatch")
        return object()

    spec = _stub_direct_submit(monkeypatch, handle, submit_sample)
    monkeypatch.setattr(consent_waiver, "stamp_request", stamp_request)
    monkeypatch.setattr(recycle_drain, "drop_residency_memos", lambda *_fleet: None)

    pending = render_submit.submit_render(
        spec, {}, {"samples": object()}, 1.0, 2, handoff=PendingRenderHandoff())

    assert len(stamped) == 2 and stamped[0] != stamped[1]
    assert list(consent_waiver._PENDING_AUDIT) == [stamped[1]]
    pending.abandon()
    assert consent_waiver._PENDING_AUDIT == {}


def test_the_guard_retires_a_stamped_slot_only_while_it_still_owns_it():
    """Ownership passes to PendingRender at publication, not before or after.

    An untransferred submit with no PendingRender is the only owner left, so
    it retires. A published one leaves the slot to PendingRender._close, which
    is also the path that writes the mandatory use row first.
    """
    abandoned = SubmitRenderGuard()
    abandoned.render_id = "r-abandoned"
    consent_waiver._PENDING_AUDIT["r-abandoned"] = {"combo_key": "c"}
    abandoned.cleanup(None)
    assert "r-abandoned" not in consent_waiver._PENDING_AUDIT

    transferred = SubmitRenderGuard()
    transferred.render_id = "r-published"
    transferred.transferred = True
    consent_waiver._PENDING_AUDIT["r-published"] = {"combo_key": "c"}
    transferred.cleanup(None)
    assert "r-published" in consent_waiver._PENDING_AUDIT


def test_a_guard_holding_a_pending_render_leaves_the_slot_to_its_abandon():
    """One retirement per slot: the pending branch already owns this one."""
    calls: list[str] = []
    guard = SubmitRenderGuard()
    guard.render_id = "r-pending"
    guard.pending = type(
        "Pending", (), {"abandon": lambda _self: calls.append("abandon")})()
    consent_waiver._PENDING_AUDIT["r-pending"] = {"combo_key": "c"}

    guard.cleanup(None)

    assert calls == ["abandon"]
    assert "r-pending" in consent_waiver._PENDING_AUDIT


class _Log:
    def __init__(self):
        self.lines: list[tuple[str, str]] = []

    def info(self, message, *args):
        self.lines.append(("info", message % args))

    def warning(self, message, *args):
        self.lines.append(("warning", message % args))


def _fleet_handle(name, events, *, abandoned=0):
    """A direct-submit handle whose recycle retires it, as the real one does.

    The retired handle keeps its abandoned count, and a second recycle answers
    ok from the already-stopped branch.
    """
    handle = _real_handle()
    handle.name = name
    handle.world = 1
    handle.cancel_sample = lambda *_args, **_kwargs: None
    handle.sample_leases = {}
    handle.abandoned_sample_leases = {1: abandoned} if abandoned else {}

    def recycle_detailed():
        events.append(("recycle", name))
        handle.defunct = True
        handle.teardown_complete = True
        return _Outcome(True)

    handle.recycle_detailed = recycle_detailed
    return handle


def _wire_session(monkeypatch, events, init, spares):
    """Direct-submit seams plus a mesh cache: ensure_live answers the cached
    fleet and builds the next spare once the cached one is recycled."""

    def submit_sample(handle, *_args, **_kwargs):
        # The check _dispatch_sample_bound makes before it leases a sample.
        mesh_setup.require_no_abandoned_samples(handle, "dispatch another sample")
        events.append(("submit", handle.name))
        return object()

    spec = _stub_direct_submit(monkeypatch, init, submit_sample)
    cache = {"live": init}

    def ensure_live(handle):
        if cache["live"].defunct:
            cache["live"] = spares.pop(0)
        events.append(("ensure_live", handle.name, cache["live"].name))
        return cache["live"]

    log = _Log()
    monkeypatch.setattr(common, "ensure_live", ensure_live)
    monkeypatch.setattr(abandoned_heal, "log", log)
    monkeypatch.setattr(
        recycle_drain, "drop_residency_memos",
        lambda *_fleet: events.append(("drop_memos",)))
    return spec, log


def _heal_line(count):
    return (
        "info",
        "healing the abandoned-lease wedge: an earlier render that was interrupted or "
        f"failed left {count} abandoned sample lease(s), so dispatch raises LifecycleBusyError; "
        "recycling the attached mesh once, then retrying this submit on the new "
        "fleet (docs/TROUBLESHOOTING.md #87)",
    )


def test_a_second_wedge_in_the_same_session_heals_the_live_handle(monkeypatch):
    """The second heal recycles the fleet that refused, not the Init handle.

    After the first heal the Init node's cached handle is retired and keeps
    its abandoned count, while ensure_live dispatches on the fresh fleet.
    Healing the cached handle answers ok from its already-stopped branch and
    retries on the still-wedged fleet, so the retry refuses again.
    """
    events: list[tuple] = []
    init = _fleet_handle("init", events, abandoned=1)
    second = _fleet_handle("second", events)
    third = _fleet_handle("third", events)
    spec, log = _wire_session(monkeypatch, events, init, [second, third])

    first = render_submit.submit_render(
        spec, {}, {"samples": object()}, 1.0, 2, handoff=PendingRenderHandoff())
    first.abandon()
    assert spec.mesh.handle is init and init.defunct
    assert init.abandoned_sample_leases == {1: 1}  # the stale count stays

    second.abandoned_sample_leases = {1: 3}  # a crashed render on the new fleet
    events.clear()
    retried = render_submit.submit_render(
        spec, {}, {"samples": object()}, 1.0, 2, handoff=PendingRenderHandoff())
    retried.abandon()

    assert events == [
        ("ensure_live", "init", "second"),
        ("recycle", "second"),
        ("drop_memos",),
        ("ensure_live", "init", "third"),
        ("submit", "third"),
    ]
    assert log.lines == [_heal_line(1), _heal_line(3)]


def test_a_retired_init_handle_s_stale_count_never_triggers_a_recycle(monkeypatch):
    """A busy refusal on a clean live fleet is not an abandoned-lease wedge.

    The live fleet refuses setup because another render holds a sample lease.
    The Init handle's stale abandoned count must not authorize a recycle, a
    memo drop or a retry: the original refusal is raised at once.
    """
    events: list[tuple] = []
    init = _fleet_handle("init", events, abandoned=1)
    init.defunct = True
    init.teardown_complete = True
    live = _fleet_handle("live", events)
    live.sample_leases = {1: 1}
    spec, log = _wire_session(monkeypatch, events, init, [live])

    def setup(handle, *_args, **_kwargs):
        events.append(("setup", handle.name))
        mesh_setup.require_no_sample_leases(handle, "change distributed setup")
        return object()

    monkeypatch.setattr(mesh_setup, "ensure_request_setup", setup)

    with pytest.raises(mesh_setup.SampleResultBusyError):
        render_submit.submit_render(
            spec, {}, {"samples": object()}, 1.0, 2,
            handoff=PendingRenderHandoff())

    assert events == [("ensure_live", "init", "live"), ("setup", "live")]
    assert log.lines == []


def _asks_the_session(handle, events) -> None:
    """The recycle as ComfyUI's loop runs it: on a thread of its own, behind the real authority check."""
    stop = handle.recycle_detailed

    def recycle():
        try:
            mesh_runtime.run_blocking_off_loop(
                lambda: mesh_session.require_mutation_authority(handle, "reset the Attached mesh"), 10, "recycle")
        except mesh_session.ConcurrentRenderSessionError:
            events.append(("blocked", handle.name))
            return _Outcome(False)
        return stop()

    handle.recycle_detailed = recycle


def _pipeline(monkeypatch) -> pipeline.RenderPipeline:
    """A pipeline whose checks before the submit have nothing to say."""
    monkeypatch.setattr(render_preflight, "activation_footprint_preflight_for_request", lambda *_a: None)
    for module, name in ((attention_waiver_preflight, "preflight_before_gate"), (h3_ring_pad, "preflight_for_render"),
                         (adaptive_steps, "preflight_for_render"), (common, "_restore_requested_levers")):
        monkeypatch.setattr(module, name, lambda *_a, **_k: None)
    monkeypatch.setattr(common, "auto_gate_required", lambda *_a, **_k: False)
    return pipeline.RenderPipeline(depth=2)


@pytest.mark.parametrize("sampler", ["KSampler", "KSampler Pipeline"])
def test_both_sampler_paths_reset_a_fleet_with_an_abandoned_lease(monkeypatch, sampler):
    """The pipeline's own session held the fleet, so its reset waited for itself and every
    queue of the graph refused until a manual Reset."""
    events: list[tuple] = []
    init = _fleet_handle("init", events, abandoned=1)
    spec, log = _wire_session(monkeypatch, events, init, [_fleet_handle("second", events)])
    _asks_the_session(init, events)

    async def on_comfyuis_loop() -> None:
        if sampler == "KSampler":
            render_submit.submit_render(
                spec, {}, {"samples": object()}, 1.0, 2, handoff=PendingRenderHandoff()).abandon()
            return
        pipe = _pipeline(monkeypatch)
        pipe.push(spec, {}, {"samples": object()}, 1.0, 2)
        [pending] = pipe._inflight
        assert pipe._session._handle_id == id(pending._handle) != id(init)
        pipe._abort()

    asyncio.run(on_comfyuis_loop())
    assert [event for event in events if event[0] in ("recycle", "blocked", "submit")] == [
        ("recycle", "init"), ("submit", "second")]
    assert log.lines == [_heal_line(1)]


@pytest.mark.parametrize("holds", ["another session", "an earlier result", "an identity check"])
def test_the_reset_leaves_a_session_that_still_needs_the_fleet(monkeypatch, holds):
    events: list[tuple] = []
    handle = _fleet_handle("init", events, abandoned=1)
    _asks_the_session(handle, events)
    monkeypatch.setattr(abandoned_heal, "log", _Log())
    session = mesh_session.RenderSession()
    session.bind(handle)
    if holds == "an earlier result":
        session._holds.add(object())
    if holds == "an identity check":
        monkeypatch.setattr(abandoned_heal, "_AUTO_GATE_ACTIVE", SimpleNamespace(on=True))
    inside = mesh_session.RenderSession() if holds == "another session" else session
    with inside.activate():
        outcome = abandoned_heal.heal_abandoned_wedge_once(handle, blocker="b", then="t")
    assert outcome is not abandoned_heal.HealOutcome.HEALED
    assert ("recycle", "init") not in events and not handle.defunct
    assert mesh_session._handle_state(handle).owner is session._owner  # still bound


# Eager-setup sites. Init with an explicit preset, the UNET Loader and the
# BasicScheduler set the fleet up before any render. On hardware (2026-10-13)
# an untagged worker crash left one abandoned lease, and every later Init that
# changed topology or levers refused with SampleResultBusyError until a manual
# Reset, although docs/TROUBLESHOOTING.md #87 promised a later wedge heals.


def _eager_line(count, site):
    return (
        "info",
        "healing the abandoned-lease wedge: an earlier render that was interrupted or "
        f"failed left {count} abandoned sample lease(s), so {site} would refuse its setup change; "
        f"recycling the attached mesh once, then setting up {site} on the new "
        "fleet (docs/TROUBLESHOOTING.md #87)",
    )


def _eager_handle(name, events, *, abandoned=0, active=0):
    handle = _fleet_handle(name, events, abandoned=abandoned)
    handle.world = 2
    handle.sample_leases = {1: active} if active else {}
    handle.call_all = lambda endpoint, *_a, **_k: (
        events.append((endpoint, name)) or [{"host": name, "transition": "load"}])
    return handle


@pytest.fixture
def eager_seams(monkeypatch):
    """Setup refuses as the real one does; the session and preflights are inert."""
    import contextlib

    from dgx_monarch.nodes import render_preflight, render_session

    events: list[tuple] = []

    def ensure_request_setup(handle, *_args, **_kwargs):
        mesh_setup.require_no_sample_leases(handle, "change distributed setup")
        events.append(("setup", handle.name))

    def setup_on_handle(handle):
        handle.ensure_setup = lambda *_a, **_k: ensure_request_setup(handle)
        return handle

    log = _Log()
    monkeypatch.setattr(mesh_setup, "ensure_request_setup", ensure_request_setup)
    monkeypatch.setattr(render_preflight, "preflight_sol_sequence_parallel",
                        lambda *_args: None)
    monkeypatch.setattr(render_session, "mutation_render_session",
                        lambda _handle: contextlib.nullcontext())
    monkeypatch.setattr(abandoned_heal, "log", log)
    monkeypatch.setattr(recycle_drain, "drop_residency_memos",
                        lambda *_fleet: events.append(("drop_memos",)))
    return events, log, setup_on_handle


def _cache(wedged, fresh):
    """ensure_live: the cached fleet until it is recycled, then the fresh one."""
    return lambda handle, **_kwargs: fresh if wedged.defunct else wedged


def test_an_explicit_init_heals_the_wedge_before_its_setup(eager_seams, monkeypatch):
    from dgx_monarch.nodes import init as init_mod

    events, log, setup_on_handle = eager_seams
    wedged = setup_on_handle(_eager_handle("wedged", events, abandoned=1))
    fresh = setup_on_handle(_eager_handle("fresh", events))
    monkeypatch.setattr(init_mod, "get_mesh", lambda **_kw: _cache(wedged, fresh)(None))

    (spec,) = init_mod.DGXMonarchInit().init(topology="cfg2", mode="local")

    assert spec.handle is fresh
    assert events == [("recycle", "wedged"), ("drop_memos",), ("setup", "fresh")]
    assert log.lines == [_eager_line(1, "the Init node")]


def test_an_explicit_init_leaves_a_live_lease_alone(eager_seams, monkeypatch):
    from dgx_monarch.nodes import init as init_mod

    events, log, setup_on_handle = eager_seams
    busy = setup_on_handle(_eager_handle("busy", events, abandoned=1, active=1))
    monkeypatch.setattr(init_mod, "get_mesh", lambda **_kw: busy)

    with pytest.raises(mesh_setup.SampleResultBusyError, match="sample result lease"):
        init_mod.DGXMonarchInit().init(topology="cfg2", mode="local")
    assert events == [] and log.lines == []


def test_an_auto_init_sets_nothing_up_and_leaves_the_heal_to_the_render(
        eager_seams, monkeypatch):
    from dgx_monarch.nodes import init as init_mod

    events, log, setup_on_handle = eager_seams
    wedged = setup_on_handle(_eager_handle("wedged", events, abandoned=1))
    monkeypatch.setattr(init_mod, "get_mesh", lambda **_kw: wedged)

    (spec,) = init_mod.DGXMonarchInit().init(topology="auto", mode="local")
    assert spec.handle is wedged
    assert events == [] and log.lines == []


def test_an_explicit_loader_heals_the_wedge_before_its_eager_load(
        eager_seams, monkeypatch):
    from dgx_monarch import capacity_agreement
    from dgx_monarch.nodes import loader_preflight, loaders
    from dgx_monarch.nodes.common import MeshSpec

    events, log, _setup_on_handle = eager_seams
    wedged = _eager_handle("wedged", events, abandoned=1)
    fresh = _eager_handle("fresh", events)
    monkeypatch.setattr(loaders, "ensure_live", _cache(wedged, fresh))
    monkeypatch.setattr(loader_preflight, "preflight_loader_footprint",
                        lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader_preflight, "record_rescue_row", lambda *_a, **_k: None)
    monkeypatch.setattr(capacity_agreement, "agree_load", lambda *_a, **_k: None)
    mesh = MeshSpec(handle=wedged, topology_preset="uly2", attention="TORCH_FLASH",
                    sync_ulysses=True)

    loaders.DGXMonarchUNETLoader().load(mesh, "x.safetensors")

    assert events == [("recycle", "wedged"), ("drop_memos",), ("setup", "fresh"),
                      ("load_model", "fresh")]
    assert log.lines == [_eager_line(1, "the UNET Loader")]


def _scheduler_peers(monkeypatch, handle, model, *, prior=None):
    """Keep the caller's setup and dispatch observations on a synthetic two-owner mesh."""
    from types import SimpleNamespace

    import torch

    from dgx_monarch import box_names, capacity_agreement, capacity_reply
    from dgx_monarch.nodes import gate_identity, model_patch_preflight, render_quarantine, residency_record

    if prior is None:
        monkeypatch.setattr(residency_record, "_SLOTS", {})
        monkeypatch.setattr(residency_record, "_UNLOADED", False)
    phases = []
    original_setup = mesh_setup.ensure_request_setup
    actor_matches = capacity_reply.actor_matches
    actors = tuple(SimpleNamespace(host=f"worker-{i}", rank=i, cfg_rank=None, family=None)
                   for i in range(2))
    operation = "d" * 32

    def authorize(candidate, target, *, gate_active, resolved_topology, resolved_attention, **kwargs):
        assert target is handle and candidate.mesh.handle is handle and not gate_active
        assert resolved_topology.describe() == model.mesh.topology_preset
        assert resolved_attention == "TORCH_FLASH" and candidate.request_dict() == model.request_dict()
        phases.append("authorize")
        return gate_identity.NormalRenderAuthorization(
            dict(model.mesh.worker_args), candidate.request_dict(), None, "stock")

    def setup(target, topo, attention, sync, policy):
        assert target is handle and target.world == 2 and policy == model.mesh.worker_args
        assert attention == "TORCH_FLASH" and sync is True
        original_setup(target, topo, attention, sync, policy)
        target.setup_key = mesh_setup.nccl_setup_key(topo, attention, sync)
        target.setup_generation = 7
        target.worker_args_key = tuple(sorted(policy.items()))
        target.owns_hosts = False
        target.worker_capabilities = [{"host": a.host, "rank": a.rank, "world": 2} for a in actors]
        phases.append("setup")
        return mesh_setup.current_setup_token(target)

    def agree(target, spec, *, setup_token):
        assert target is handle and spec == model.request_dict()
        assert setup_token == mesh_setup.current_setup_token(handle)
        if prior is not None:
            assert residency_record.held(prior)
        phases.append("price")

        def current(owner, request, *, setup_token):
            assert owner is handle and setup_token == mesh_setup.current_setup_token(handle)
            assert request == model.request_dict()
            assert not residency_record.held(model.unet_name)
            phases.append("current")

        return SimpleNamespace(world=2, actors=actors, skipped=(), require_current=current,
                               wire=lambda: {"operation": operation})

    def verify(request):
        assert request["model"] == model.request_dict()
        assert request["sage_kernel"] == "TORCH_FLASH" and request["sync_ulysses"] is True
        assert request["_dgxm_normal_residency_mode"] == "stock"
        phases.append("parity")

    def replies(endpoint, spec, scheduler, steps, denoise, *, timeout_s, setup_token, sigma_request):
        assert endpoint == "compute_sigmas" and spec == sigma_request["model"] == model.request_dict()
        assert (scheduler, steps, denoise, timeout_s) == ("normal", 2, 1.0, 1800)
        assert setup_token == mesh_setup.current_setup_token(handle)
        assert sigma_request["_dgxm_sigma_price"]["operation"] == operation
        phases.append("dispatch")
        return [dict(row, generation=7, operation=operation, skipped=False,
                     sigmas=torch.tensor([1.0, 0.0], device="cpu"))
                for row in handle.worker_capabilities]

    def observed(target, index, host, rank, world):
        assert target is handle and not residency_record.held(model.unet_name)
        matched = actor_matches(target, index, host, rank, world)
        if matched:
            phases.append(rank)
        return matched

    def checked():
        assert phases == ["authorize", "setup", "price", "parity", "current", "dispatch", 0, 1, "current"]

    monkeypatch.setattr(model_patch_preflight, "_sniffed_checkpoint", lambda *_a: None)
    monkeypatch.setattr(render_quarantine, "_enforce_persisted_quarantine", lambda *_a, **_kw: None)
    monkeypatch.setattr(gate_identity, "authorize_normal_render", authorize)
    monkeypatch.setattr(consent_waiver, "assert_ceremony_not_blocked", lambda *_a: None)
    monkeypatch.setattr(mesh_setup, "ensure_request_setup", setup)
    monkeypatch.setattr(capacity_agreement, "agree_sigma_load", agree)
    monkeypatch.setattr(handle, "_verify_request_artifacts", verify, raising=False)
    monkeypatch.setattr(box_names, "local_actor_indices", lambda _handle: (0,))
    monkeypatch.setattr(capacity_reply, "actor_matches", observed)
    return replies, checked


def test_the_basic_scheduler_heals_the_wedge_before_its_setup(eager_seams, monkeypatch):
    import torch

    from dgx_monarch.nodes import samplers

    events, log, _setup_on_handle = eager_seams
    wedged = _eager_handle("wedged", events, abandoned=2)
    fresh = _eager_handle("fresh", events)
    monkeypatch.setattr(samplers, "ensure_live", _cache(wedged, fresh))
    mesh = common.MeshSpec(wedged, "uly2", "TORCH_FLASH", True)
    model = common.ModelSpec(mesh, "synthetic.safetensors")
    replies, checked = _scheduler_peers(monkeypatch, fresh, model)
    fresh.call_all = lambda endpoint, *args, **kwargs: (
        events.append((endpoint, "fresh")) or replies(endpoint, *args, **kwargs))

    (sigmas,) = samplers.DGXMonarchBasicScheduler().get_sigmas(model, "normal", 2, 1.0)

    assert torch.equal(sigmas, torch.tensor([1.0, 0.0]))
    assert events == [("recycle", "wedged"), ("drop_memos",), ("setup", "fresh"),
                      ("compute_sigmas", "fresh")]
    assert log.lines == [_eager_line(2, "the BasicScheduler")]
    checked()


def test_a_failed_recycle_before_eager_setup_raises_the_abandoned_refusal(
        eager_seams):
    events, _log, _setup_on_handle = eager_seams
    handle = _eager_handle("wedged", events, abandoned=1)
    handle.recycle_detailed = lambda: events.append(("recycle", "wedged")) or _Outcome(False)
    respawned = []

    with pytest.raises(mesh_setup.LifecycleBusyError, match="abandoned sample"):
        abandoned_heal.heal_before_eager_setup(
            handle, site="the Init node", respawn=respawned.append)
    assert events == [("recycle", "wedged")] and respawned == []


def test_a_healed_loader_keeps_the_credit_a_second_loader_of_its_checkpoint_reads(
        eager_seams, monkeypatch, tmp_path):
    """The heal drops the residency memos after the first footprint price wrote
    them, so the loader prices again before the spawn. The eager load on the
    fresh fleet then leaves its credit behind, and a second loader of the same
    checkpoint on the same Init is not charged those weights again (the real
    preflight, against MemAvailable that the first load lowered)."""
    import sys
    import types

    from dgx_monarch import (
        capacity_agreement,
        consent_store,
        driver_footprint,
        mesh_safety,
    )
    from dgx_monarch.adapters import detect
    from dgx_monarch.nodes import consent_projection, loader_preflight, loaders
    from dgx_monarch.nodes.common import MeshSpec

    events, log, _setup_on_handle = eager_seams
    gib = 2 ** 30
    name = "dit.safetensors"
    checkpoint = tmp_path / name
    checkpoint.write_bytes(b"dit")
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_full_path = lambda folder, unet: (  # type: ignore[attr-defined]
        str(checkpoint) if (folder, unet) == ("diffusion_models", name) else None)
    folder_paths.get_output_directory = lambda: str(tmp_path)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    monkeypatch.setattr(detect, "sniff_checkpoint", lambda _path: ("minimax_h3", "bf16"))
    monkeypatch.delenv(driver_footprint.DRIVER_PREFLIGHT_DISABLE_ENV, raising=False)
    monkeypatch.setattr(driver_footprint, "file_size_bytes", lambda _path: 40 * gib)
    monkeypatch.setattr(mesh_safety, "gpu_is_integrated", lambda: True)
    memory = {"available": 114 * gib}
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: memory["available"])
    monkeypatch.setattr(loader_preflight, "_CLEARED_UNETS", {})
    monkeypatch.setattr(loader_preflight, "_UNPRICED_STACK_WARNED", {"minimax_h3"})
    monkeypatch.setattr(consent_store, "MEMO_PATH", str(tmp_path / "consent_memo.json"))
    monkeypatch.setattr(consent_projection, "project_for_loader", lambda *_a, **_k: None)
    monkeypatch.setattr(loader_preflight, "record_rescue_row", lambda *_a, **_k: None)
    monkeypatch.setattr(capacity_agreement, "agree_load", lambda *_a, **_k: None)
    # The real drop: the memos the first price wrote go with the old fleet.
    monkeypatch.setattr(recycle_drain, "drop_residency_memos", lambda *_fleet: (
        events.append(("drop_memos",)), loader_preflight.reset_memos()))
    price = loader_preflight.preflight_loader_footprint
    key = loader_preflight._memo_key(name, 0)
    monkeypatch.setattr(loader_preflight, "preflight_loader_footprint", lambda *a, **k: (
        events.append(("price", "credited" if key in loader_preflight._CLEARED_UNETS
                       else "charged")), price(*a, **k))[1])

    wedged = _eager_handle("wedged", events, abandoned=1)
    fresh = _eager_handle("fresh", events)
    for handle in (wedged, fresh):
        handle.owns_hosts = False  # rank 0 shares the driver host: weights are charged
    loaded = set()

    def load_on_fresh(endpoint, unet_name, *_args, **_kwargs):
        events.append((endpoint, "fresh"))
        if unet_name not in loaded:  # the second load reuses the resident weights
            loaded.add(unet_name)
            memory["available"] -= 40 * gib
        return [{"host": "fresh", "transition": "load"}]

    fresh.call_all = load_on_fresh
    monkeypatch.setattr(loaders, "ensure_live", _cache(wedged, fresh))
    mesh = MeshSpec(handle=wedged, topology_preset="uly2", attention="TORCH_FLASH",
                    sync_ulysses=True)

    loaders.DGXMonarchUNETLoader().load(mesh, name)
    assert events == [("price", "charged"), ("recycle", "wedged"), ("drop_memos",),
                      ("price", "charged"), ("setup", "fresh"), ("load_model", "fresh")]
    assert log.lines == [_eager_line(1, "the UNET Loader")]
    assert memory["available"] == 74 * gib  # where charging 40 GiB again refuses

    events.clear()
    loaders.DGXMonarchUNETLoader().load(mesh, name)  # no capacity refusal
    assert events == [("price", "credited"), ("setup", "fresh"), ("load_model", "fresh")]
