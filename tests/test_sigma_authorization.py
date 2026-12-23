"""The Basic Scheduler loads under the sampler's own authority, a capacity rescue included.

The driver half and both Workers run the pack's own code: the consent store, the
projection, the authorization, the price each Worker quotes, the artifact check
and the Worker's grant check. Only the setup call, the delivery and the model
load are stand-ins, and the checkpoint reports a size no test box could hold.
"""
from __future__ import annotations

import copy
import os
import socket
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from dgx_monarch import (
    box_names,
    capacity_agreement,
    capacity_fit,
    capacity_memory,
    consent_descriptor,
    consent_pending,
    consent_store,
    delivery_faults,
    driver_footprint,
    gate_ledger,
    gate_runtime,
    mesh_residency,
    mesh_rpc,
    mesh_safety,
    mesh_setup,
    telemetry,
)
from dgx_monarch.actor import (
    actor_footprint,
    model_store,
    sample_protocol,
    store_identity,
    worker_capacity,
    worker_env,
)
from dgx_monarch.actor import sigma_load as worker_sigma
from dgx_monarch.config import ClusterConfig, HostConfig
from dgx_monarch.gate_ledger import comfy_commit
from dgx_monarch.nodes import (
    abandoned_heal,
    common,
    consent_projection,
    consent_rescue,
    consent_routes,
    consent_waiver,
    gate,
    gate_identity,
    gate_quarantine_scope,
    render_session,
    render_submit,
    residency_record,
    samplers,
    submit_guard,
)
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.nodes.gate_fsdp import FsdpGateProofError
from dgx_monarch.topology import topology_from_preset
from quote_slot_helpers import quote_slots
from test_capacity_agreement import _FakeHandle
from test_consent_stack_and_kernel_scope import (  # noqa: F401  (the fixture is used by name)
    _dummy_weight,
    _equal_size_rewrite,
    _replace_inode_same_size,
    _write_safetensors,
    env_rig,
)

GIB = 1 << 30
SIZE = 40 * GIB       # stock residency holds the file more than once, slab residency once
RESCUE_ONLY = 60 * GIB
NOTHING_FITS = 30 * GIB
STOCK_FITS = 500 * GIB
SIGMAS = (1.0, 0.5, 0.0)
GATES = pytest.mark.parametrize("auto_gate", ["first_use", "off"])


@pytest.fixture
def rig(env_rig, monkeypatch):  # noqa: F811
    """Two boxes with one Worker each, set up by the driver's own keys and tokens."""
    ckpt = str(env_rig.ckpt)
    getsize = os.path.getsize
    monkeypatch.setattr(os.path, "getsize", lambda path: SIZE if str(path).startswith(
        str(env_rig.diff_dir)) else getsize(path))
    monkeypatch.setattr(mesh_safety, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda name: name == "box0")
    monkeypatch.setattr(delivery_faults, "fleet_addresses", lambda _: [])
    monkeypatch.setattr(actor_footprint, "arena_bytes", lambda: 0)
    # A quote carries the box's live shared memory, which other processes move between two quotes.
    monkeypatch.setattr(capacity_memory, "read_meminfo", lambda: {"Shmem": GIB})
    monkeypatch.setattr(capacity_fit, "_lora_bake_bytes", lambda *a: GIB)
    monkeypatch.setattr(worker_capacity, "_pinned_staging", lambda: False)
    monkeypatch.setattr(sample_protocol, "_sniff_request_family", lambda worker, spec: "krea2")
    monkeypatch.setattr(model_store, "memoized_family", lambda path: None)
    monkeypatch.setattr(residency_record, "_SLOTS", {})
    monkeypatch.setattr(gate_quarantine_scope, "_RECORDS", [])
    monkeypatch.setattr(gate, "_ledger_dir", lambda: str(env_rig.output))
    monkeypatch.setattr(consent_waiver, "assert_ceremony_not_blocked", lambda *a: None)
    monkeypatch.setattr(abandoned_heal, "heal_before_eager_setup", lambda handle, **kw: handle)
    monkeypatch.setattr(render_session, "mutation_render_session", lambda _: nullcontext())

    hosts = tuple(HostConfig(f"box{i}", f"tcp://192.0.2.{i + 1}:26600") for i in range(2))
    handle = _FakeHandle(2, {}, config=ClusterConfig(hosts=hosts))
    handle.n_hosts, handle.owns_hosts, handle.setup_generation = 2, True, 0
    handle.topology, handle.active_worker_args, handle.worker_args_key = None, {}, None
    handle.effective_worker_args = dict
    monkeypatch.setattr(samplers, "ensure_live", lambda h, **kw: handle)
    monkeypatch.setattr(common, "ensure_live", lambda h, **kw: handle)
    monkeypatch.setattr(box_names, "local_actor_indices", lambda h: (0,))
    state = NS(env=env_rig, ckpt=ckpt, handle=handle, actors=[], available=[RESCUE_ONLY] * 2, policies=[],
               dispatched=[], loaded=[], quotes=[], box=None)
    # Code that runs on a Worker reads that Worker's box, and the driver's own reads have room.
    monkeypatch.setattr(socket, "gethostname", lambda: f"box{state.box or 0}")
    monkeypatch.setattr(mesh_safety, "mem_available_bytes",
                        lambda: STOCK_FITS if state.box is None else state.available[state.box])

    def setup(target, topo, attention, sync, policy):
        assert target is handle
        policy = dict(policy)
        slots.undo()  # each setup is quoted on slots of its own
        quote_slots(slots)
        handle.topology, handle.active_worker_args = topo, policy
        handle.worker_args_key = tuple(sorted(policy.items()))
        handle.setup_key = mesh_setup.nccl_setup_key(topo, attention, sync)
        handle.setup_generation += 1
        topology = {name: getattr(topo, name) for name in ("ulysses", "ring", "cfg", "dp", "fsdp")}
        state.actors = [_actor(rank, topology, handle, policy, attention, sync) for rank in range(2)]
        mesh_setup.publish_worker_capabilities(handle, [
            {"host": f"box{rank}", "rank": rank, "cfg_rank": 0, "world": 2, "topology": dict(topology),
             "source": "a" * 16, gate_runtime.RUNTIME_FIELD: gate_runtime.runtime_build_identity()}
            for rank in range(2)])
        state.policies.append(policy)
        return mesh_setup.SetupToken(handle.setup_generation, handle.setup_key, handle.worker_args_key)

    def answer(rank, request):
        with _on_box(state, rank):
            reply = worker_capacity.quote(state.actors[rank], copy.deepcopy(request))
        handle.replies[rank] = reply
        state.quotes.append((rank, reply["quotes"]))
        return send(rank, request)

    def call_all(endpoint, *args, timeout_s, setup_token=None, sigma_request=None):
        if endpoint == "artifact_identity":
            return [store_identity.identity_reply(actor, args[0], model_store.request_artifact_identity)
                    for actor in state.actors]
        assert endpoint == "compute_sigmas" and setup_token == mesh_setup.current_setup_token(handle)
        state.dispatched.append((args, sigma_request))
        return [_on_worker(state, rank) for rank in range(2)]

    slots = pytest.MonkeyPatch()
    send = handle._send
    monkeypatch.setattr(handle, "_send", answer)
    handle.call_all = call_all
    handle._verify_request_artifacts = lambda request: mesh_rpc.verify_request_artifacts(handle, request)
    monkeypatch.setattr(mesh_setup, "ensure_request_setup", setup)
    yield state
    slots.undo()


def _actor(rank, topology, handle, policy, attention, sync):
    env = {"setup_generation": handle.setup_generation, "rank": rank, "world": 2, "topology": dict(topology),
           "attention": attention, "sync_ulysses": sync, "master_addr": "192.0.2.1", "master_port": 29500,
           "comfy_dir": "synthetic"}
    store = model_store.ModelStore()
    store.lora_low_rss = policy.get("lora_low_rss") is not False
    slab = worker_env.slab_mode_effective({"slab_weights": "auto", "lora_low_rss": True, **policy}, topology)
    store.set_slab_mode(slab, "" if slab else worker_env.slab_mode_reason(policy, topology))
    return NS(rank=rank, world=2, topology=dict(topology), store=store, _setup_cleanup_failed=False,
              _setup_generation=handle.setup_generation, _setup_key=worker_env._setup_key(env, {}),
              _active_worker_args=dict(policy), _dual_model_cfg2_nonleader=lambda spec: False)


@contextmanager
def _on_box(state, rank):
    state.box = rank
    try:
        yield
    finally:
        state.box = None


def _on_worker(state, rank, request=None):
    """Run the Worker's scheduler endpoint on the request the driver sent, or on a changed one."""
    (_spec, scheduler, steps, denoise), sent = state.dispatched[-1]
    request = copy.deepcopy(sent if request is None else request)
    actor = state.actors[rank]

    def load(model, *args, checked):
        state.loaded.append((rank, actor.store.slab_weights))
        return torch.tensor(SIGMAS, device="cpu")

    actor._compute_sigmas_impl = load
    with _on_box(state, rank):
        return worker_sigma.compute(actor, request["model"], request, scheduler, steps, denoise,
                                    model_store.request_artifact_identity)


def _model(state, auto_gate="first_use", loras=(), policy=None, **mesh):
    spec = MeshSpec(**{"handle": state.handle, "topology_preset": "uly2", "attention": "TORCH_FLASH",
                       "sync_ulysses": True, "auto_gate": auto_gate, **mesh},
                    worker_args={"slab_weights": "auto", "lora_low_rss": True} if policy is None else policy)
    return ModelSpec(mesh=spec, unet_name=state.env.ckpt.name, loras=tuple(loras))


def _accept(state, loras=()):
    """Raise the rescue card for this stack and click it, as the panel does."""
    name, path = state.env.ckpt.name, state.ckpt
    combo, artifacts = consent_rescue.combo_identity(name, {}, path, loras)
    card = consent_pending.register_pending(consent_pending.ConsentDescriptor(
        kind="rescue-slab", path=path, memo_context=consent_rescue.memo_context(name, {}, loras),
        combo_key=combo, artifacts=artifacts.current, artifacts_legacy=artifacts.legacy,
        artifacts_legacy_complete=artifacts.legacy_complete, unet_name=name,
        target_guard="stock_load_preflight", loras=len(loras),
        lora_paths=tuple(str(state.env.lora_dir / entry["name"]) for entry in loras)))
    assert card is not None
    status, payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 200, payload
    return card["key"]


def _record_pass(state, model):
    """Write the row a passing identity gate leaves for this model on its preset."""
    context = gate_identity.gate_capability_context(
        model, state.handle, resolved_topology=topology_from_preset(model.mesh.topology_preset, 2),
        resolved_attention=common.resolve_sample_attention(model.mesh.attention, False))
    _request, combo, identity, artifacts, _binding = gate_identity.capture(model)
    assert state.env.ledger.record(combo, artifacts, identity["comfy"], "PASS", {"loras": 0}, context) is True


def _sigmas(model):
    return samplers.DGXMonarchBasicScheduler().get_sigmas(model, "normal", 2, 1.0)[0]


def _stock_or_nothing(state, model):
    """The load goes out on stock terms, and the price refuses it before any Worker loads."""
    with pytest.raises((capacity_agreement.FleetCapacityError, consent_descriptor.SlabResidencyRescueOffer)):
        _sigmas(model)
    assert state.policies[-1].get("slab_weights") is not True
    assert not state.dispatched and not state.loaded and not residency_record._SLOTS


def _sampled(state, monkeypatch, model):
    """The request KSampler's own submit path sends for the same model and mesh."""
    sent: list[dict] = []

    class Guard(submit_guard.SubmitRenderGuard):
        def _retire_waiver_audit(self):
            pass

    def noop(*_a, **_kw):
        return None

    with monkeypatch.context() as scope:
        patch = scope.setattr
        patch(submit_guard, "RenderSession", lambda: NS(activate=nullcontext, close=noop, track=noop))
        patch(submit_guard, "reconcile_running", NS(hand_to_stop=noop))
        patch(submit_guard, "mesh_setup", NS(abandon_sample=noop))
        patch(telemetry, "render_progress", NS(start=noop, finish=noop))
        patch(render_submit, "_SubmitRenderGuard", Guard)
        patch(render_submit, "mesh_setup", NS(
            LifecycleBusyError=render_submit.mesh_setup.LifecycleBusyError, SetupToken=mesh_setup.SetupToken,
            ensure_request_setup=mesh_setup.ensure_request_setup, prepare_sample=noop,
            submit_sample=lambda h, request, *a: sent.append(request) or object()))
        patch(render_submit, "PendingRender", lambda *a, **kw: NS())
        patch(render_submit, "ProgressReceiver", lambda *a, **kw: NS(port=None, __enter__=noop, __exit__=noop))
        patch(render_submit, "cancel_landing", NS(Monitor=noop))
        patch(render_submit, "runtime_observer", NS(
            prepare=noop, dispatch=noop, finish=noop, submission_failed=noop))
        patch(render_submit, "claim_render_session", lambda h, candidate: (candidate, True))
        patch(render_submit, "render_rows", NS(sample_deadline_s=lambda *a: 60.0))
        for name in ("_claim_adoption_context", "_consume_adoption_context_claim", "active_render_session",
                     "_collect_earlier_results_before_setup_change", "stamp_in_place_bake_permission"):
            patch(render_submit, name, noop)
        render_submit.submit_render(model, {}, {"samples": torch.zeros(1, 16, 8, 8)}, 1.0, 2)
    request, = sent
    return request


@pytest.mark.parametrize("projected", [False, True], ids=["cached-loader", "projected-by-the-loader"])
@GATES
def test_a_consented_checkpoint_gets_its_sigmas_on_slab_residency(rig, auto_gate, projected):
    """The card can be clicked after the loader's output was cached, so nothing has projected it yet."""
    model = _model(rig, auto_gate)
    _accept(rig)
    if projected:
        assert consent_projection.project_for_loader(model.mesh, model.unet_name, {}) is not None
    assert _sigmas(model).tolist() == list(SIGMAS)

    (spec, *_rest), request = rig.dispatched[-1]
    assert rig.policies == [{"slab_weights": True, "lora_low_rss": True}]
    assert rig.loaded == [(0, True), (1, True)]
    assert [(row["verdict"], row["rung"]) for _rank, rows in rig.quotes for row in rows] == [("fits", "explicit")] * 2
    if auto_gate == "off":
        assert request["_dgxm_normal_residency_mode"] == "operator_off"
        assert "_dgxm_normal_residency_grant" not in request
        return
    grant = request["_dgxm_normal_residency_grant"]
    assert request["_dgxm_normal_residency_mode"] == mesh_residency.RESIDENCY_MODE_CAPACITY_CONSENT
    assert grant["capability"] == mesh_residency.CAPACITY_RESCUE_CONSENT_CAPABILITY
    assert "gate_token" not in grant and grant["model_request"] == spec


@pytest.mark.parametrize("cover", ["pass", "rescue"])
def test_the_load_is_stock_until_a_pass_or_a_rescue_covers_the_combination(rig, cover):
    """docs/DESIGN.md counts the loads of a graph with this node by this rule."""
    rig.available[:] = [STOCK_FITS] * 2
    model = _model(rig)
    _sigmas(model)
    assert rig.policies == [{"slab_weights": False, "lora_low_rss": False}]
    assert rig.dispatched[-1][1]["_dgxm_normal_residency_mode"] == "stock"
    if cover == "rescue":
        _accept(rig)
        slab, mode = True, mesh_residency.RESIDENCY_MODE_CAPACITY_CONSENT
    else:
        _record_pass(rig, model)
        slab, mode = "auto", "required"
    _sigmas(model)
    assert rig.policies[-1] == {"slab_weights": slab, "lora_low_rss": True}
    assert rig.dispatched[-1][1]["_dgxm_normal_residency_mode"] == mode
    assert rig.loaded == [(0, False), (1, False), (0, slab), (1, slab)]


def test_the_card_this_node_raises_is_worth_its_click(rig):
    """The refusal offers the rescue, so the next queue after the click has to load the model."""
    model = _model(rig, "off")
    _stock_or_nothing(rig, model)
    card, = consent_pending.pending_cards()
    assert card["kind"] == "rescue-slab"
    status, payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 200, payload
    assert _sigmas(model).tolist() == list(SIGMAS)
    assert rig.loaded == [(0, True), (1, True)]


@GATES
def test_the_sampler_sends_the_same_grant_policy_and_setup(rig, monkeypatch, auto_gate):
    """The render that follows keeps the scheduler's load: one policy, one setup, one grant."""
    model = _model(rig, auto_gate)
    _accept(rig)
    _sigmas(model)
    (_spec, *_rest), ours = rig.dispatched[-1]
    sampled = _sampled(rig, monkeypatch, model)
    assert rig.policies[0] == rig.policies[1]
    for key in ("model", "sage_kernel", "sync_ulysses", "_dgxm_normal_residency_mode", "_dgxm_normal_policy"):
        assert sampled.get(key) == ours.get(key), key
    grants = [copy.deepcopy(request.get("_dgxm_normal_residency_grant")) for request in (sampled, ours)]
    if auto_gate == "off":
        assert grants == [None, None]
        return
    generations = [grant.pop("setup_generation") for grant in grants]
    assert generations == [2, 1]  # the stand-in setup counts every call; each grant names its own
    assert grants[0] == grants[1]


@pytest.mark.parametrize("short", [0, 1])
@GATES
def test_a_box_too_small_for_the_slab_stops_the_load_as_it_stops_the_render(rig, monkeypatch, auto_gate, short):
    """A consent chooses the residency. It does not switch the memory check off."""
    model = _model(rig, auto_gate)
    _accept(rig)
    rig.available[short] = NOTHING_FITS
    with pytest.raises(capacity_agreement.FleetCapacityError) as scheduler:
        _sigmas(model)
    assert rig.policies == [{"slab_weights": True, "lora_low_rss": True}]
    assert not rig.dispatched and not rig.loaded and not residency_record._SLOTS
    ours, rig.quotes[:] = list(rig.quotes), []
    sampled = _sampled(rig, monkeypatch, model)
    with pytest.raises(capacity_agreement.FleetCapacityError) as render:
        capacity_agreement.agree_sample(rig.handle, sampled)
    assert rig.quotes == ours and str(render.value) == str(scheduler.value)


@pytest.mark.parametrize("change", ["rewritten", "replaced", "lora", "other_checkpoint"])
@GATES
def test_a_grant_already_projected_does_not_cover_other_bytes(rig, monkeypatch, auto_gate, change):
    """With the gate off nothing but the projection's own record can take the slab policy back."""
    model = _model(rig, auto_gate)
    _accept(rig)
    assert consent_projection.project_for_loader(model.mesh, model.unet_name, {}) is not None
    assert model.mesh.worker_args["slab_weights"] is True
    if change == "rewritten":
        _equal_size_rewrite(rig.env.ckpt, 7)
    elif change == "replaced":
        _write_safetensors(rig.env.ckpt, {"blocks.0.w": _dummy_weight(9)})
        _replace_inode_same_size(rig.env.ckpt)
    elif change == "lora":
        model = model.with_lora(rig.env.lora_a.name, 0.5)
    else:
        other = rig.env.diff_dir / "other_model.safetensors"
        _write_safetensors(other, {"blocks.0.w": _dummy_weight(4)})
        model = ModelSpec(mesh=model.mesh, unet_name=other.name)
    _stock_or_nothing(rig, model)
    assert model.mesh.worker_args == {"slab_weights": "auto", "lora_low_rss": True}
    assert _sampled(rig, monkeypatch, model).get("_dgxm_normal_residency_grant") is None
    assert rig.policies[0] == rig.policies[1]


@pytest.mark.parametrize("change", ["order", "file"])
def test_a_stack_grant_covers_that_stack_in_that_order_only(rig, change):
    stack = ({"name": rig.env.lora_a.name, "strength": 1.0}, {"name": rig.env.lora_b.name, "strength": 0.5})
    model = _model(rig, "off", stack)
    _accept(rig, stack)
    _sigmas(model)
    assert rig.loaded == [(0, True), (1, True)]
    rig.dispatched.clear()
    rig.loaded.clear()
    rig.handle.setup_key = None
    residency_record._SLOTS.clear()
    if change == "order":
        model = ModelSpec(mesh=model.mesh, unet_name=model.unet_name, loras=tuple(reversed(stack)))
    else:
        _equal_size_rewrite(rig.env.lora_b, 7)
    _stock_or_nothing(rig, model)


def test_first_use_gives_a_lora_stack_no_rescue_as_at_the_sampler(rig, monkeypatch):
    stack = ({"name": rig.env.lora_a.name, "strength": 1.0},)
    model = _model(rig, "first_use", stack)
    _accept(rig, stack)
    _stock_or_nothing(rig, model)
    sampled = _sampled(rig, monkeypatch, model)
    assert sampled["_dgxm_normal_residency_mode"] == "stock"
    assert "_dgxm_normal_residency_grant" not in sampled


@pytest.mark.parametrize("block", ["revoked", "widget_off", "low_rss_off", "session_quarantine", "gate_fail"])
@GATES
def test_what_outranks_a_consent_at_the_sampler_outranks_it_here(rig, auto_gate, block):
    policy = {"widget_off": {"slab_weights": False}, "low_rss_off": {"lora_low_rss": False}}.get(block)
    model = _model(rig, auto_gate, policy=policy)
    key = _accept(rig)
    if block == "revoked":
        assert consent_store.revoke(key)
    elif block == "session_quarantine":
        assert gate_quarantine_scope.write_scoped_quarantine(model, {"slab_weights": False}) == ["slab_weights"]
    elif block == "gate_fail":
        combo, artifacts = consent_rescue.combo_identity(model.unet_name, {}, rig.ckpt)
        rig.env.ledger.record(combo, artifacts, comfy_commit(), "FAIL", {"loras": 0})
    _stock_or_nothing(rig, model)


BOUND_ELSEWHERE = {
    "topology": "does not match the executing topology",
    "generation": "READY setup generation",
    "policy": "executing worker policy",
    "world": "executing worker world",
    "file": "identity changed after the capacity consent",
    "attention": "sample attention kernel",
    "sync": "sample sync policy",
    "gate_authority": "must not carry identity-gate authority",
    "contract": "under consent contract",
    "other_model": "combination changed after the capacity consent",
    "stack": "covers the checkpoint only",
    "no_grant": "lacks a single-model residency authorization",
    "not_a_rescue": "no readable rescue grant",
    "called_a_pass": "not attached to capacity-consent mode",
}


@pytest.mark.parametrize("change", BOUND_ELSEWHERE)
def test_a_worker_refuses_a_grant_bound_to_anything_else(rig, change):
    """The driver's grant reaches the Worker, and the Worker checks each binding before it loads."""
    _accept(rig)
    _sigmas(_model(rig))
    _args, sent = rig.dispatched[-1]
    request, actor = copy.deepcopy(sent), rig.actors[1]
    grant = request["_dgxm_normal_residency_grant"]
    rig.loaded.clear()
    assert _on_worker(rig, 1)["sigmas"].tolist() == list(SIGMAS)  # the unchanged request loads
    assert rig.loaded == [(1, True)]
    if change == "topology":
        actor.topology = dict(actor.topology, ulysses=1, ring=2)
    elif change == "generation":
        grant["setup_generation"] -= 1
    elif change == "policy":
        actor._active_worker_args["lora_swap_verify"] = 0
    elif change == "world":
        grant["capability_context"]["world"] = 1
    elif change == "file":
        _write_safetensors(rig.env.ckpt, {"blocks.0.w": _dummy_weight(9)})
    elif change == "attention":
        grant["capability_context"]["resolved_attention"] = "OTHER"
    elif change == "sync":
        grant["capability_context"]["sync_ulysses"] = False
    elif change == "gate_authority":
        grant.update(gate_token=["a"], gate_protocol=1)
    elif change == "contract":
        grant["consent_contract"] = 0
    elif change == "other_model":
        grant["combo_key"] = "0" * 24
    elif change == "stack":
        request["model"]["loras"] = [{"name": rig.env.lora_a.name, "strength": 1.0}]
    elif change == "no_grant":
        del request["_dgxm_normal_residency_grant"]
    elif change == "not_a_rescue":
        grant["consent"] = {"id": "c" * 32, "kind": "waive-known-wrong:sol-attn"}
    else:
        request["_dgxm_normal_residency_mode"] = "required"
    with pytest.raises(RuntimeError, match=BOUND_ELSEWHERE[change]):
        _on_worker(rig, 1, request)
    assert rig.loaded == [(1, True)]


def test_a_setup_that_moves_after_the_price_keeps_the_grant_from_the_workers(rig, monkeypatch):
    _accept(rig)
    verify = rig.handle._verify_request_artifacts

    def moved(request):
        rig.handle.setup_generation += 1
        verify(request)

    monkeypatch.setattr(rig.handle, "_verify_request_artifacts", moved)
    with pytest.raises(RuntimeError, match="READY setup generation"):
        _sigmas(_model(rig))
    assert not rig.dispatched and not rig.loaded


@pytest.mark.parametrize("mode,grant,allowed", [
    ("stock", None, True), ("operator_off", None, True), ("required", {}, True), ("capacity_consent", {}, True),
    ("stock", {}, False), ("operator_off", {}, False), ("required", None, False),
    ("capacity_consent", None, False), ("capacity_consent", "grant", False),
    ("gate_internal", None, False), ("gate_internal", {}, False), (None, None, False),
])
def test_only_a_mode_that_needs_a_grant_may_carry_one(mode, grant, allowed):
    spec = {"unet_name": "base.safetensors"}
    request = {"model": spec, "_dgxm_sigma_price": {}, "_dgxm_artifact_sets": [{}],
               "_dgxm_normal_residency_mode": mode, "_dgxm_normal_residency_grant": grant}
    with nullcontext() if allowed else pytest.raises(RuntimeError, match="residency authorization"):
        worker_sigma.validate(spec, request, "normal", 2, 1.0)


def test_a_failed_authorization_names_the_slab_setting_the_graph_really_has(rig, monkeypatch):
    """The Init node says slab_weights=on, so a Worker's refusal must not reach the user saying it is off."""
    from dgx_monarch.actor import store_residency

    def unreadable(_model):
        raise OSError("ledger")

    def ladder(endpoint, spec, *_args, **_kwargs):
        if endpoint == "artifact_identity":
            return parity(endpoint, spec, **_kwargs)
        with _on_box(rig, 0):
            store = rig.actors[0].store
            return store_residency.resolve(
                path=rig.ckpt, unet_name=spec["unet_name"], model_options={}, slab_weights=store.slab_weights,
                slab_capable_path=True, lora_low_rss=store.lora_low_rss, fsdp_launch=False,
                blocked_reason=store.slab_blocked_reason, authoritative_slab_retry=False,
                memoized_family=lambda path: None, vouched_families=frozenset())

    parity = rig.handle.call_all
    monkeypatch.setattr(gate_identity, "capture", unreadable)
    monkeypatch.setattr(rig.handle, "call_all", ladder)
    model = _model(rig, "first_use", policy={"slab_weights": True, "lora_low_rss": True})
    # Enough room when the fleet was priced, and less by the time the Worker loads.
    monkeypatch.setattr(rig.handle, "_verify_request_artifacts", _then(
        rig.handle._verify_request_artifacts, lambda: rig.available.__setitem__(0, RESCUE_ONLY)))
    rig.available[:] = [STOCK_FITS] * 2
    with pytest.raises(mesh_safety.StockLoadCapacityError) as refused:
        _sigmas(model)
    assert "although the Init node sets slab_weights=on" in str(refused.value)
    assert "slab_weights is off in the effective worker args" not in str(refused.value)


def _then(first, after):
    def both(*args):
        first(*args)
        after()

    return both


def test_an_fsdp_preset_needs_a_pass_that_only_a_render_or_the_gate_node_earns(rig):
    """This node runs no ceremony, so a first render of the graph stops here before any setup."""
    rig.available[:] = [STOCK_FITS] * 2
    with pytest.raises(FsdpGateProofError, match="Gate PASS"):
        _sigmas(_model(rig, "first_use", topology_preset="uly2+fsdp"))
    assert not rig.policies and not rig.quotes and not rig.dispatched
    assert _sigmas(_model(rig, "off", topology_preset="uly2+fsdp")).tolist() == list(SIGMAS)
    assert rig.handle.topology.fsdp is True and len(rig.policies) == 1


@pytest.mark.parametrize("update", ["comfyui", "dgx_monarch"])
def test_an_update_ends_the_pass_an_fsdp_preset_loads_under(rig, monkeypatch, update):
    """The queue advice names both updates, because this node cannot earn the next PASS itself."""
    rig.available[:] = [STOCK_FITS] * 2
    model = _model(rig, "first_use", topology_preset="uly2+fsdp")
    _record_pass(rig, model)
    assert _sigmas(model).tolist() == list(SIGMAS)
    assert rig.dispatched[-1][1]["_dgxm_normal_residency_mode"] == "required"
    if update == "comfyui":
        monkeypatch.setattr("dgx_monarch.gate_ledger_io.comfy_commit_at", lambda _root: "c0ffee00" * 5)
    else:
        monkeypatch.setattr(gate_ledger, "__version__", "999.0.0")
    with pytest.raises(FsdpGateProofError, match="none stands"):
        _sigmas(model)
    assert len(rig.policies) == len(rig.dispatched) == 1
