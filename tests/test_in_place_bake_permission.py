"""The driver's permission for the in-place LoRA bake, from the gate ledger to the Worker's store.

A Worker may bake a classic stack in place only for a combination the
identity gate has passed (``actor/in_place_fallback.py``). These tests hold
the trust boundary: ``proven`` against a real ledger, ``stamp`` and the strip
in the real submit path, the one place a Worker binds the field, and the
field's way to the quote. CPU only.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import types

import pytest

from dgx_monarch import capacity_agreement
from dgx_monarch.actor import in_place_fallback, store_fsdp
from dgx_monarch.capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from dgx_monarch.gate_dual_identity import dual_combo_key
from dgx_monarch.gate_ledger import GateLedger, GateLedgerView, artifact_set_signature, combo_key
from dgx_monarch.nodes import in_place_bake_permission as permission

COMMIT = "abcd1234abcd"
MODEL = types.SimpleNamespace(unet_name="base", options={},
                              loras=[{"name": "stack.safetensors", "strength": 0.8}])
OFF = {"lora_low_rss": False, "slab_weights": "auto"}
UNCOND = {"unet_name": "uncond.safetensors", "loras": None}
SINGLE = (combo_key("base", {}, ["stack.safetensors"]),
          artifact_set_signature(["base", "stack.safetensors"]))
PAIR = (dual_combo_key(vars(MODEL), UNCOND),
        artifact_set_signature(["base", "stack.safetensors", "uncond.safetensors"]))


def _context(worker_args):
    return {"worker_args": dict(worker_args)}


def _memory_ledger(patch):
    from dgx_monarch import gate_ledger, gate_runtime, runtime_provenance
    from test_dual_bake_binding import _BUILD

    rows = []
    patch.setattr(gate_ledger, "time", types.SimpleNamespace(strftime=lambda fmt: "2026-01-01 00:00:00"))
    patch.setattr(gate_ledger.gate_ledger_io, "read_lines", lambda path: rows.copy())
    patch.setattr(gate_ledger.gate_ledger_io, "append_row",
                  lambda path, entry, **kw: rows.append(json.dumps(entry).encode()))
    patch.setattr(gate_runtime, "runtime_build_identity", lambda: dict(_BUILD))
    patch.setattr(runtime_provenance, "cached_dgx_source_manifest_sha256", lambda: "a" * 64)
    return GateLedger("synthetic")


@pytest.fixture
def gate(monkeypatch):
    """Keep the real ledger parser and all its rows in memory."""
    import dgx_monarch.gate_ledger as ledger_mod
    import dgx_monarch.nodes.common as common
    import dgx_monarch.nodes.gate as gate_mod
    from dgx_monarch.actor import model_store

    state = types.SimpleNamespace(effective=dict(OFF), session={}, ledger=_memory_ledger(monkeypatch))
    monkeypatch.setattr(gate_mod, "_combo_of", lambda _model: SINGLE)
    monkeypatch.setattr(model_store, "resolve_model_path", lambda kind, name: name)
    monkeypatch.setattr(ledger_mod, "artifact_signature", lambda path: path)
    monkeypatch.setattr(gate_mod, "_effective_worker_args", lambda _model, _handle: dict(state.effective))
    monkeypatch.setattr(gate_mod, "_ledger_dir", lambda: "synthetic")
    monkeypatch.setattr(gate_mod, "gate_capability_context",
                        lambda _model, _handle, *, effective_worker_args, **_kw: _context(effective_worker_args))
    monkeypatch.setattr(ledger_mod, "comfy_commit", lambda: COMMIT)
    monkeypatch.setattr(common, "_process_gate_verdict", state.session.get)
    return state


def _record(gate, key, verdict, worker_args, commit=COMMIT):
    assert gate.ledger.record(key[0], key[1], commit, verdict, context=_context(worker_args))


HANDLE = object()
ON = {**OFF, "lora_low_rss": True}
AUTO = {**OFF, "lora_low_rss": "auto"}
UNSET = {"slab_weights": "auto"}


def test_no_pass_on_record_is_no_permission(gate):
    assert permission.proven(MODEL, HANDLE) is False


@pytest.mark.parametrize("recorded_under", [ON, AUTO, UNSET])
def test_a_pass_with_the_in_place_bake_on_auto_or_unset_grants_it(gate, recorded_under):
    _record(gate, SINGLE, "PASS", recorded_under)
    assert permission.proven(MODEL, HANDLE) is True


def test_a_pass_recorded_with_the_switch_off_proves_nothing_about_the_in_place_bake(gate):
    _record(gate, SINGLE, "PASS", OFF)
    assert permission.proven(MODEL, HANDLE) is False


def test_a_pass_under_other_worker_arguments_does_not_count(gate):
    _record(gate, SINGLE, "PASS", {"lora_low_rss": True, "slab_weights": True})
    assert permission.proven(MODEL, HANDLE) is False


def test_a_fail_under_any_of_the_three_contexts_withholds_it(gate):
    _record(gate, SINGLE, "PASS", ON)
    _record(gate, SINGLE, "FAIL", UNSET)
    assert permission.proven(MODEL, HANDLE) is False


def test_a_fail_under_the_renders_own_settings_withholds_it(gate):
    """The Identity Gate node can measure one there, with lora_low_rss off; a PASS there grants nothing (above)."""
    _record(gate, SINGLE, "PASS", ON)
    assert permission.proven(MODEL, HANDLE) is True
    _record(gate, SINGLE, "FAIL", OFF)
    assert permission.proven(MODEL, HANDLE) is False


def test_a_pass_from_another_comfyui_commit_is_stale_and_grants_nothing(gate):
    _record(gate, SINGLE, "PASS", ON, commit="commit-before")
    assert permission.proven(MODEL, HANDLE) is False


def _fail_this_session(gate, worker_args):
    from dgx_monarch.gate_ledger import gate_verdict_token

    key, artifacts = SINGLE
    gate.session[gate_verdict_token(key, artifacts.current, COMMIT, _context(worker_args))] = "FAIL"


@pytest.mark.parametrize("measured_under", [ON, AUTO, UNSET, OFF])
def test_a_fail_measured_this_session_withholds_it_whatever_the_ledger_says(gate, measured_under):
    _record(gate, SINGLE, "PASS", ON)
    _fail_this_session(gate, measured_under)
    assert permission.proven(MODEL, HANDLE) is False


def test_a_gate_ceremony_in_progress_gets_none(gate):
    import dgx_monarch.nodes.common as common

    _record(gate, SINGLE, "PASS", ON)
    common._AUTO_GATE_ACTIVE.on = True
    try:
        assert permission.proven(MODEL, HANDLE) is False
    finally:
        common._AUTO_GATE_ACTIVE.on = False
    assert permission.proven(MODEL, HANDLE) is True


def test_a_render_with_no_stack_no_handle_or_the_switch_not_off_gets_none(gate):
    _record(gate, SINGLE, "PASS", ON)
    assert permission.proven(types.SimpleNamespace(loras=[]), HANDLE) is False
    assert permission.proven(MODEL, None) is False
    for effective in (ON, AUTO, UNSET):
        gate.effective = dict(effective)
        assert permission.proven(MODEL, HANDLE) is False  # the default already bakes in place


def test_a_ledger_that_cannot_be_read_is_no_permission(gate, monkeypatch):
    _record(gate, SINGLE, "PASS", ON)

    def broken(*_args, **_kwargs):
        raise OSError("the ledger is unreadable")

    monkeypatch.setattr(GateLedger, "lookup", broken)
    assert permission.proven(MODEL, HANDLE) is False


def test_a_dual_model_render_reads_the_pairs_pass_and_either_keys_fail(gate):
    # The gate's own grant for a pair reads the pair's key alone (nodes/gate_dual.py).
    _record(gate, SINGLE, "PASS", ON)
    assert permission.proven(MODEL, HANDLE, uncond=UNCOND) is False  # the single key's PASS is not the pair's
    _record(gate, PAIR, "PASS", ON)
    assert permission.proven(MODEL, HANDLE, uncond=UNCOND) is True
    _record(gate, SINGLE, "FAIL", ON)
    assert permission.proven(MODEL, HANDLE, uncond=UNCOND) is False  # a FAIL on the model alone withholds


def test_a_stack_on_the_second_model_alone_still_asks(gate):
    bare = types.SimpleNamespace(unet_name="base", options={}, loras=[])
    key = dual_combo_key(vars(bare), {**UNCOND, "loras": MODEL.loras})
    artifacts = artifact_set_signature(["base", "uncond.safetensors", "stack.safetensors"])
    _record(gate, (key, artifacts), "PASS", ON)
    assert permission.proven(bare, HANDLE, uncond={**UNCOND, "loras": MODEL.loras}) is True


def test_stamp_sets_true_only_when_proven_and_removes_anything_a_request_arrived_with(gate, monkeypatch):
    request = {IN_PLACE_BAKE_PROVEN: True, "uncond_model": None}
    permission.stamp(request, MODEL, HANDLE)
    assert IN_PLACE_BAKE_PROVEN not in request  # nothing on record: an injected field does not survive
    _record(gate, SINGLE, "PASS", ON)
    permission.stamp(request, MODEL, HANDLE)
    assert request[IN_PLACE_BAKE_PROVEN] is True
    _fail_this_session(gate, ON)
    permission.stamp(request, MODEL, HANDLE)
    assert IN_PLACE_BAKE_PROVEN not in request  # and a stale True from an earlier stamp goes too


def test_stamp_reads_a_dual_model_renders_own_keys(gate):
    """``stamp`` hands the request's second model to the lookup: the pair's PASS grants, the model's alone does not."""
    dual = {"uncond_model": UNCOND}
    _record(gate, SINGLE, "PASS", ON)
    permission.stamp(dual, MODEL, HANDLE)
    assert IN_PLACE_BAKE_PROVEN not in dual
    _record(gate, PAIR, "PASS", ON)
    permission.stamp(dual, MODEL, HANDLE)
    assert dual[IN_PLACE_BAKE_PROVEN] is True
    single = {"uncond_model": None}
    permission.stamp(single, MODEL, HANDLE)
    assert single[IN_PLACE_BAKE_PROVEN] is True


def _synthetic_submit(patch, capture):
    import sys
    from contextvars import ContextVar

    from dgx_monarch import mesh_session
    from dgx_monarch.nodes import (
        consent_projection,
        consent_waiver,
        model_patch_preflight,
        render_submit,
        residency_record,
    )
    from render_sessions_helpers import _real_handle, _stub_direct_submit
    from test_dual_bake_dispatch import _Lock

    # Projection runs before setup, even for a submit stopped at the setup seam.
    patch.setattr(consent_projection, "live_grant", lambda **kwargs: None)
    patch.setattr(consent_waiver, "live_grants", lambda **kwargs: {})
    ids = iter(range(1, 100))
    # Supply the header result before folder resolution, stat or detector caching.
    # The real preflight still decides which slots to check and which kinds to refuse.
    headers = []

    def header(name, override):
        assert override is None
        # The check that asks, past the two helpers that turn a header into a family.
        frame = sys._getframe(1)
        while frame.f_code.co_name.startswith("_sniffed_family"):
            frame = frame.f_back
        headers.append((frame.f_code.co_name, name))
        return "ideogram4", "bf16"

    patch.setattr(model_patch_preflight, "_sniffed_checkpoint", header)
    patch.setattr("dgx_monarch.attention_pin_scope.read_safetensors_pin_configs", lambda _path, **_kw: {})
    patch.setitem(sys.modules, "folder_paths", types.SimpleNamespace(
        get_full_path=lambda kind, name: name + ".sft"))
    patch.setattr(residency_record, "_SLOTS", {})
    patch.setattr(residency_record, "_UNLOADED", False)
    patch.setattr(residency_record, "_DROPS", 0)
    patch.setattr(residency_record, "_CREDITED_AT", ContextVar("synthetic_credit", default=None))
    patch.setattr(render_submit.refusal_lead, "_NOTE", types.SimpleNamespace())
    patch.setattr(render_submit.consent_waiver, "_PENDING_AUDIT", {})
    patch.setattr(mesh_session, "env_seconds", types.SimpleNamespace(seconds=lambda key, default: default))
    patch.setattr(render_submit, "uuid", types.SimpleNamespace(
        uuid4=lambda: types.SimpleNamespace(hex=f"{next(ids):032x}")))
    patch.setattr(render_submit.runtime_observer, "prepare", lambda *a: None)
    patch.setattr(render_submit.runtime_observer, "submission_failed", lambda *a: None)
    patch.setattr(render_submit.vae_decode_relief, "_SERVING", {})
    patch.setattr(render_submit, "_reattach_facts", dict)
    clock = types.SimpleNamespace(now=1.0, monotonic=lambda: 1.0)
    patch.setattr(residency_record, "_LOCK", _Lock(clock))
    patch.setattr(mesh_session, "time", clock)
    handle = _real_handle()
    handle.header_reads = headers
    handle.config = types.SimpleNamespace(worker_args={}, hosts=(), source="")
    handle.config_fingerprint = "local"
    handle.n_hosts = handle.gpus_per_host = 1
    handle.effective_worker_args = lambda args: dict(args)
    handle.lock = _Lock(clock)
    handle.lock.wait_for = lambda predicate, timeout: predicate()
    handle.lock.notify_all = lambda: None
    handle._dgxm_render_session_state = types.SimpleNamespace(condition=handle.lock, owner=None)
    return handle, _stub_direct_submit(patch, handle, capture)


def _assert_header_questions(handle, *specs):
    """The LoRA check reads the header of each model that carries a LoRA and of no other.

    The CogVideoX check asks for the family of every model, once each, and is counted apart.
    Nothing else asks. The reader runs on the driver and keeps a file's answer
    (adapters/detect.py), so a question calls no Worker."""
    asked = {caller: [name for who, name in handle.header_reads if who == caller]
             for caller in {who for who, _name in handle.header_reads}}
    assert asked.pop("preflight_lora_quant", []) == [spec.unet_name for spec in specs if spec.loras]
    assert asked == {"preflight_unit_input": [spec.unet_name for spec in specs]}


def _single_submit(patch, auto_gate):
    from dgx_monarch import gate_ledger
    from dgx_monarch.actor import model_store
    from dgx_monarch.nodes import gate, gate_identity
    from test_dual_bake_binding import _BUILD

    handle, template = _synthetic_submit(patch, lambda *a, **kw: object())
    _memory_ledger(patch)
    patch.setattr(gate, "_ledger_dir", lambda: "synthetic")
    patch.setattr(model_store, "resolve_model_path", lambda kind, name: name + ".sft")

    def sign(name):
        return hashlib.sha256(name.encode()).hexdigest()[:24]

    patch.setattr(gate_ledger, "artifact_signature", sign)
    patch.setattr(gate, "artifact_signature", sign)
    patch.setattr(gate_ledger, "comfy_commit", lambda: COMMIT)
    patch.setattr(gate_identity, "physical_capability_context", lambda owner: {
        "mesh_mode": "local", "config_source": "local", "config_fingerprint": owner.config_fingerprint,
        "physical_world": 1, "hosts": 1, "gpus_per_host": 1, "runtime": dict(_BUILD)})
    mesh = dataclasses.replace(template.mesh, topology_preset="single", auto_gate=auto_gate,
                               worker_args={"slab_weights": "auto", "lora_low_rss": True})
    return dataclasses.replace(template, mesh=mesh).with_lora("style.safetensors", 1.0), handle


class _ReachedSetup(Exception):
    """Raised by the setup stub once the submit has stamped the request."""


@pytest.mark.parametrize("is_proven", [False, True, "stamp removed"])
def test_the_real_submit_strips_an_incoming_field_and_stamps_its_own(monkeypatch, is_proven):
    """A request that arrives carrying the field cannot grant itself the permission.

    The third case takes the stamp away: the submit's own strip of internal
    keys must have removed the field before the stamp is reached.
    """
    import dgx_monarch.nodes.common as common
    import dgx_monarch.nodes.render_submit as submit_mod
    from dgx_monarch import mesh_setup
    from dgx_monarch.nodes.pending import PendingRenderHandoff

    graph, handle = _single_submit(monkeypatch, "off")
    asked = []
    monkeypatch.setattr(permission, "proven", lambda *_args, **_kwargs: asked.append(1) or is_proven is True)
    if is_proven == "stamp removed":
        monkeypatch.setattr(submit_mod, "stamp_in_place_bake_permission",
                            lambda *_args, **_kwargs: asked.append(1))

    def setup(*_args, **_kwargs):
        raise _ReachedSetup()

    monkeypatch.setattr(mesh_setup, "ensure_request_setup", setup)
    spec = dataclasses.replace(graph, mesh=dataclasses.replace(graph.mesh, handle=handle))
    request = {IN_PLACE_BAKE_PROVEN: True}
    with pytest.raises(_ReachedSetup):
        common.submit_render(spec, request, {"samples": object()}, cfg_value=1.0, steps_hint=2,
                             handoff=PendingRenderHandoff())
    assert asked == [1]
    _assert_header_questions(handle, spec)
    assert request.get(IN_PLACE_BAKE_PROVEN, False) is (is_proven is True)


def test_the_permission_reads_the_graphs_own_policy_not_the_stock_fallback(monkeypatch):
    """The permission reads the policy the graph asked for (after any FAIL quarantine), as
    DESIGN says, and not the one authorization returns: this default Init has no PASS,
    so its render falls back to stock, with both switches off."""
    import dgx_monarch.nodes.common as common
    from dgx_monarch import mesh_setup
    from dgx_monarch.nodes.pending import PendingRenderHandoff

    graph, handle = _single_submit(monkeypatch, "first_use")
    graph = dataclasses.replace(graph, mesh=dataclasses.replace(graph.mesh, worker_args={}))
    seen, sent = [], []
    monkeypatch.setattr(permission, "proven",
                        lambda model, *_args, **_kwargs: seen.append(dict(model.mesh.worker_args)))

    def setup(*args, **_kwargs):
        sent.append(args[-1])
        raise _ReachedSetup()

    monkeypatch.setattr(mesh_setup, "ensure_request_setup", setup)
    spec = dataclasses.replace(graph, mesh=dataclasses.replace(graph.mesh, handle=handle))
    with pytest.raises(_ReachedSetup):
        common.submit_render(spec, {}, {"samples": object()}, cfg_value=1.0, steps_hint=2,
                             handoff=PendingRenderHandoff())
    assert seen == [{}]
    assert sent == [{"slab_weights": False, "lora_low_rss": False}]
    _assert_header_questions(handle, spec)


def _worker(seen):
    def ensure(*args, **kwargs):
        seen.append((in_place_fallback.permitted(), kwargs))
        return "patcher", "load"

    return types.SimpleNamespace(store=types.SimpleNamespace(ensure=ensure), topology={}, world=1)


@pytest.fixture
def bare_ensure(monkeypatch):
    from dgx_monarch import accuracy_waiver

    monkeypatch.setattr(store_fsdp, "_assert_artifact_runnable", lambda _args, _kwargs: None)
    monkeypatch.setattr(store_fsdp, "_assert_comfy_managed_supported", lambda _worker, _args, _kwargs: None)
    monkeypatch.setattr(store_fsdp, "active", lambda _worker: False)
    monkeypatch.setattr(accuracy_waiver, "bind_model", lambda *_args, **_kwargs: None)


def test_the_worker_binds_the_permission_for_the_stores_load_and_nowhere_else(bare_ensure):
    seen: list = []
    worker = _worker(seen)
    store_fsdp.ensure(worker, "m.safetensors", None, None, slot="cond",
                      sample_request={IN_PLACE_BAKE_PROVEN: True})
    assert seen[-1][0] is True and "sample_request" not in seen[-1][1]  # not a store argument
    assert not in_place_fallback.permitted()  # gone when the load returns
    store_fsdp.ensure(worker, "m.safetensors", None, None, slot="cond", sample_request={})
    store_fsdp.ensure(worker, "m.safetensors", None, None, slot="cond")  # a loader node, a gate cycle
    store_fsdp.ensure(worker, "m.safetensors", None, None, slot="cond",
                      sample_request={IN_PLACE_BAKE_PROVEN: "True"})
    assert [granted for granted, _kwargs in seen[1:]] == [False, False, False]


def test_every_ensure_a_sample_dispatch_makes_hands_over_its_request():
    """The three loads of a sample pass the request; no other caller of the store does."""
    import inspect

    from dgx_monarch.actor import gate_cycle, gate_fsdp_cycle, sample_protocol, worker

    source = inspect.getsource(sample_protocol)
    assert source.count("store_fsdp.ensure(") == 3 == source.count("sample_request=request")
    for module in (gate_cycle, gate_fsdp_cycle, worker):
        assert "sample_request" not in inspect.getsource(module)


def test_the_sample_agreement_hands_the_field_to_the_quote(monkeypatch):
    sent = []
    monkeypatch.setattr(capacity_agreement, "agree_or_refuse",
                        lambda _handle, request, **_kwargs: sent.append(request))
    model = {"unet_name": "m.safetensors", "options": None, "loras": MODEL.loras}
    capacity_agreement.agree_sample(object(), {"model": model, IN_PLACE_BAKE_PROVEN: True})
    capacity_agreement.agree_sample(object(), {"model": model})
    capacity_agreement.agree_sample(object(), {"model": model, IN_PLACE_BAKE_PROVEN: "yes"})
    assert [request["in_place_bake_proven"] for request in sent] == [True, False, False]
    assert all("in_place_bake_proven" not in spec for request in sent for spec in request["specs"])


def _observe_dual_loads(monkeypatch, request, allowed, worker):
    from unittest.mock import Mock

    from dgx_monarch.actor import model_store
    from dgx_monarch.actor import sample_protocol as protocol
    from test_dual_bake_binding import _store_call

    class Loaded(Exception):
        pass

    def noop(*args, **kwargs):
        return None

    def checked(worker, slot, identity):
        assert identity == request["_dgxm_artifact_sets"][int(slot == "uncond")]
        if slot == "uncond":
            raise Loaded

    env = protocol.worker_env
    monkeypatch.setattr(env, "activate_accuracy_waivers", noop)
    monkeypatch.setattr(env, "assert_resident_artifact_identity", checked)
    seen = []

    def observe(*args, **kw):
        seen.append((_store_call(worker, args, kw["slot"]), kw))
        return "patcher", "load"

    worker.store.ensure = Mock(wraps=observe)
    worker._attn = types.SimpleNamespace(configure=noop)
    worker._inject_for_topology = worker._check_uma_reserve = noop
    with pytest.raises(Loaded):
        protocol.run_sample(
            worker, request, None, types.SimpleNamespace(is_set=lambda: False), equalize_cond_lengths=noop,
            model_sampling_render_clone=noop, request_artifact_identity=model_store.request_artifact_identity,
            run_ksampler=noop, run_custom=noop, latent_signature=noop,
        )
    assert not in_place_fallback.permitted()
    assert worker._dual_bake.current is None and worker._dual_bake.active is None
    assert [(kw["slot"], flag) for flag, kw in seen] == [("cond", allowed), ("uncond", allowed)]
    assert [call.args for call in worker.store.ensure.call_args_list] == [
        (spec["unet_name"], spec["options"], spec["loras"])
        for spec in (request["model"], request["uncond_model"])
    ]


@pytest.fixture
def dual_dispatch(monkeypatch, bare_ensure):
    """Capture the final send with a synthetic fleet and a real ledger."""
    from dgx_monarch import gate_ledger, mesh_setup, runtime_provenance, telemetry
    from dgx_monarch.actor import model_store
    from dgx_monarch.nodes import common, gate_identity, render_submit
    from dgx_monarch.nodes import gate as identity
    from dgx_monarch.nodes.pending import PendingRenderHandoff
    from dgx_monarch.topology import Topology
    from test_dual_bake_binding import _BUILD, _dispatch

    class Sent(BaseException):
        pass

    sent = []
    render_ids = set()

    def capture(handle, request, port, setup_token, future):
        assert handle is live
        sent.append(dict(request))
        raise Sent

    validate = render_submit.validate_render_topology
    quarantine = render_submit._enforce_persisted_quarantine
    live, template = _synthetic_submit(monkeypatch, capture)
    monkeypatch.setattr(render_submit, "_enforce_persisted_quarantine", quarantine)
    monkeypatch.setattr(render_submit, "validate_render_topology", validate)
    monkeypatch.setattr(mesh_setup, "prepare_sample", lambda handle, token: None)
    monkeypatch.setattr(render_submit.render_rows, "sample_deadline_s", lambda *args: 10)
    monkeypatch.setattr(runtime_provenance, "cached_dgx_source_manifest_sha256", lambda: "a" * 64)
    monkeypatch.setattr(telemetry, "emit", lambda *args, **kwargs: None)
    live.effective_worker_args = lambda args: dict(args)
    live.config = types.SimpleNamespace(worker_args={}, hosts=(), source="")
    live.n_hosts = live.gpus_per_host = 1
    live.config_fingerprint = "local"
    monkeypatch.setattr(common, "ensure_live", lambda old: live)
    monkeypatch.setattr(gate_identity, "physical_capability_context", lambda handle: {
        "mesh_mode": "local", "config_source": "local",
        "config_fingerprint": getattr(handle, "config_fingerprint", "old"),
        "physical_world": 1, "hosts": 1, "gpus_per_host": 1, "runtime": dict(_BUILD)})
    monkeypatch.setattr(identity, "_ledger_dir", lambda: "synthetic")
    monkeypatch.setattr(gate_ledger, "comfy_commit", lambda: COMMIT)
    monkeypatch.setattr(model_store, "resolve_model_path", lambda kind, name: name + ".sft")

    def sign(path):
        return hashlib.sha256(path.encode()).hexdigest()[:24]

    monkeypatch.setattr(gate_ledger, "artifact_signature", sign)
    monkeypatch.setattr(identity, "artifact_signature", sign)
    ledger = _memory_ledger(monkeypatch)
    session = {}
    monkeypatch.setattr(common, "_process_gate_verdict", session.get)

    graph = {}

    def setup(handle, topology, attention, sync, args):
        assert handle is live
        assert args == graph  # lora_low_rss is off, so no Worker takes slab and nothing is turned off
        return object()

    monkeypatch.setattr(mesh_setup, "ensure_request_setup", setup)

    def build(stacks, slab=False, auto_gate="first_use"):
        asked = {"lora_low_rss": False}
        if slab is not None:
            asked["slab_weights"] = slab
        graph.update(asked)
        mesh = dataclasses.replace(template.mesh, handle=object(), worker_args=dict(asked),
                                   auto_gate=auto_gate)
        cond = dataclasses.replace(template, mesh=mesh, options={"dtype": "fp16"})
        other = dataclasses.replace(cond, unet_name="u", options={"dtype": "bf16"})
        if stacks in ("cond", "both"):
            cond = cond.with_lora("c", 0.25)
        if stacks in ("uncond", "both"):
            other = other.with_lora("b", 0.75).with_lora("a", 0.5)
        request = {"model": cond.request_dict(), "uncond_model": other.request_dict(),
                   IN_PLACE_BAKE_PROVEN: True}
        keys = {"pair": identity._dual_combo_of(cond, request["uncond_model"]),
                "cond": identity._combo_of(cond), "uncond": identity._combo_of(other),
                "different": identity._combo_of(dataclasses.replace(other, options={}))}
        assert len({key for key, _ in keys.values()}) == len(keys)
        if len(other.loras) == 2:
            reverse = dataclasses.replace(other, loras=tuple(reversed(other.loras)))
            key, signature = identity._combo_of(reverse)
            assert key == keys["uncond"][0] and signature.current != keys["uncond"][1].current
            keys["reverse"] = key, signature

        def record(slot, verdict, low, store="ledger", attention="TORCH_FLASH", commit=COMMIT,
                   topology=None):
            args = dict(asked)
            if low is None:
                del args["lora_low_rss"]
            else:
                args["lora_low_rss"] = low
            context = identity.gate_capability_context(
                cond, live, effective_worker_args=args, resolved_topology=topology or Topology(world=1),
                resolved_attention=attention)
            key, artifacts = keys[slot]
            if store == "session":
                session[gate_ledger.gate_verdict_token(key, artifacts.current, commit, context)] = verdict
            else:
                assert ledger.record(key, artifacts, commit, verdict, context=context)
                assert ledger.lookup(key, artifacts, commit, context) == verdict.lower()

        def dispatch(allowed):
            live.header_reads.clear()
            if getattr(common._AUTO_GATE_ACTIVE, "on", False):
                request["_dgxm_artifact_binding"] = gate_identity.capture(cond, request["uncond_model"])[-1]
            with pytest.raises(Sent):
                common.submit_render(cond, request, {"samples": object()}, cfg_value=1.0,
                                     steps_hint=2, handoff=PendingRenderHandoff())
            assert mesh.worker_args == asked
            _assert_header_questions(live, cond, other)
            record_state = render_submit.residency_record
            assert set(record_state._SLOTS) == {"cond", "uncond"}
            for slot, spec in (("cond", cond), ("uncond", other)):
                row = record_state._SLOTS[slot]
                assert row.state == record_state.MAY_HOLD and row.token is None
                assert spec.unet_name in row.names
            (wire,) = sent
            sent.clear()
            assert wire["model"] == cond.request_dict()
            assert wire["uncond_model"] == other.request_dict()
            assert wire["sage_kernel"] == "TORCH_FLASH"
            expected_mode = "gate_internal" if getattr(common._AUTO_GATE_ACTIVE, "on", False) else "stock"
            assert wire["_dgxm_normal_residency_mode"] == expected_mode
            assert "_dgxm_normal_residency_grant" not in wire
            assert wire["_dgxm_render_id"] not in render_ids
            render_ids.add(wire["_dgxm_render_id"])
            wire, quote, worker = _dispatch(monkeypatch, wire)
            assert quote["specs"] == [
                {"slot": slot, "unet_name": spec.unet_name, "options": spec.options,
                 "loras": list(spec.loras)}
                for slot, spec in (("cond", cond), ("uncond", other))
            ]
            _observe_dual_loads(monkeypatch, wire, allowed, worker)
            assert quote["rescue_consent"] is None
            assert quote["in_place_bake_proven"] is allowed
            if allowed:
                assert request[IN_PLACE_BAKE_PROVEN] is True
                assert wire[IN_PLACE_BAKE_PROVEN] is True
            else:
                assert IN_PLACE_BAKE_PROVEN not in request
                assert IN_PLACE_BAKE_PROVEN not in wire

        return record, dispatch

    return build


@pytest.mark.parametrize("stacks", ["cond", "uncond", "both"])
@pytest.mark.parametrize("slot", ["pair", "cond", "uncond"])
@pytest.mark.parametrize("store", ["session", "ledger"])
@pytest.mark.parametrize("low", [True, "auto", None])
def test_a_dual_retry_rechecks_all_failures(dual_dispatch, stacks, slot, store, low):
    record, dispatch = dual_dispatch(stacks)
    record("pair", "PASS", True if low is not True else "auto")
    record("different", "FAIL", low, store)
    if stacks != "cond":
        record("reverse", "FAIL", low, store)
    dispatch(True)
    record(slot, "FAIL", low, store)
    dispatch(False)
    record(slot, "PASS", low, store)
    dispatch(True)


@pytest.mark.parametrize("store", ["ledger", "session"])
def test_disabled_auto_gate_cannot_override_a_dual_bake_failure(dual_dispatch, store):
    record, dispatch = dual_dispatch("uncond", auto_gate="off")
    dispatch(False)
    record("pair", "PASS", True)
    dispatch(True)
    record("uncond", "FAIL", True, store)
    dispatch(False)
    dispatch(False)


@pytest.mark.parametrize("slab", [None, "auto", True])
def test_a_dual_pass_counts_under_the_graphs_own_slab_setting(dual_dispatch, slab):
    record, dispatch = dual_dispatch("both", slab)
    record("cond", "PASS", True)
    record("uncond", "PASS", None)
    record("pair", "PASS", True, attention="other")
    record("pair", "PASS", None, commit="old")
    dispatch(False)
    record("pair", "PASS", "auto")
    dispatch(True)
    record("uncond", "FAIL", None)
    dispatch(False)


def test_a_late_unreadable_slot_withholds_a_prior_dual_stamp(dual_dispatch, monkeypatch):
    record, dispatch = dual_dispatch("both")
    record("pair", "PASS", True)
    dispatch(True)
    lookup = GateLedgerView.lookup_with_integrity
    observed = []

    def read(self, key, artifacts, commit, context):
        state = lookup(self, key, artifacts, commit, context)
        if state.state == "pass":
            observed.append(key)
        elif observed and context["worker_args"].get("lora_low_rss") == "auto":
            observed.append("read error")
            raise OSError("lost access after a PASS")
        return state

    monkeypatch.setattr(GateLedgerView, "lookup_with_integrity", read)
    dispatch(False)
    assert observed[-1] == "read error"


@pytest.mark.parametrize("stacks", ["both", "none"])
def test_a_dual_ceremony_or_missing_stack_cannot_use_a_stamp(dual_dispatch, monkeypatch, stacks):
    from dgx_monarch.nodes import common

    record, dispatch = dual_dispatch(stacks)
    record("pair", "PASS", None)
    if stacks == "both":
        dispatch(True)
    monkeypatch.setattr(common._AUTO_GATE_ACTIVE, "on", stacks == "both", raising=False)
    dispatch(False)


@pytest.mark.parametrize("store", ["ledger", "session"])
@pytest.mark.parametrize("slot", ["pair", "cond", "uncond"])
@pytest.mark.parametrize("slab", [None, "auto", True, False])
def test_a_dual_fail_under_the_graphs_own_settings_withholds_it_and_a_pass_there_grants_nothing(
        dual_dispatch, slab, slot, store):
    """No quarantine takes this FAIL up: with lora_low_rss off there is no slab to turn off."""
    record, dispatch = dual_dispatch("both", slab)
    record("pair", "PASS", False)
    dispatch(False)
    record("pair", "PASS", True)
    dispatch(True)
    record(slot, "FAIL", False, store)
    dispatch(False)


def test_a_stamp_does_not_follow_a_pair_between_placements(dual_dispatch):
    from dgx_monarch.topology import Topology

    record, dispatch = dual_dispatch("both")
    record("pair", "PASS", None, topology=Topology(ulysses=2, world=2))
    dispatch(False)
    record("pair", "PASS", None)
    dispatch(True)
