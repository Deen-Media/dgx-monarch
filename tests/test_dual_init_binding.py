"""Bind both roles before a dual request loses its mesh and slot metadata."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dgx_monarch.actor import sample_protocol
from dgx_monarch.nodes import (
    common,
    consent_projection,
    gate_quarantine_scope,
    guiders,
    loader_preflight,
    residency_record,
    samplers,
)
from dgx_monarch.nodes.common import MeshSpec, ModelSpec


def _mesh(handle):
    return MeshSpec(handle, "single", "TORCH_FLASH", True, worker_args={"swap_verify": 1})


@pytest.fixture
def wire(monkeypatch):
    seen = []
    original = ModelSpec.request_dict

    def request(spec):
        seen.append(spec.slot)
        return original(spec)

    def conditioning(value):
        seen.append("conditioning")
        return value

    monkeypatch.setattr(ModelSpec, "request_dict", request)
    monkeypatch.setattr(guiders, "conditioning_for_wire", conditioning)
    monkeypatch.setattr(guiders, "krea2_ref_preflight_summary", lambda *_: None)
    return seen


@pytest.mark.parametrize("change", [
    "main_role", "peer_role", "handle", "topology_preset", "attention",
    "sync_ulysses", "worker_args", "pipeline_depth", "auto_gate",
])
def test_dual_refuses_before_serializing_either_input(monkeypatch, wire, change):
    handle = SimpleNamespace(world=1, defunct=False)
    primary = ModelSpec(_mesh(handle), "a")
    peer = ModelSpec(_mesh(handle), "b", slot="uncond")
    if change == "main_role":
        primary = replace(primary, slot="uncond")
    elif change == "peer_role":
        peer = replace(peer, slot="cond")
    elif change == "handle":
        other = SimpleNamespace(world=1, defunct=False)
        peer = replace(peer, mesh=_mesh(other))
        assert peer.mesh == primary.mesh and other is not handle
    else:
        different = {
            "topology_preset": "auto",
            "attention": "TORCH_CUDNN",
            "sync_ulysses": False,
            "worker_args": {"swap_verify": 1, "slab_weights": False},
            "pipeline_depth": 2,
            "auto_gate": "off",
        }
        peer = replace(peer, mesh=replace(peer.mesh, **{change: different[change]}))

    effects = Mock()
    monkeypatch.setattr(residency_record, "_SLOTS", {})
    monkeypatch.setattr(common, "ensure_live", effects.bind)
    monkeypatch.setattr(samplers.requeue_price, "price_cached_loader", effects.price)
    monkeypatch.setattr(sample_protocol.store_fsdp, "ensure", effects.ensure)
    monkeypatch.setattr(residency_record, "dispatched", effects.dispatch)
    monkeypatch.setattr(loader_preflight, "record_rescue_row", effects.certificate)
    handle.call_all = effects.load
    peer.mesh.handle.call_all = effects.load
    if change == "handle":
        assert peer.mesh == primary.mesh
    expected = "(?i)cond|slot|loader" if change.endswith("role") else "(?i)mesh|init|policy"
    with pytest.raises(ValueError, match=expected):
        guiders.DGXMonarchDualModelGuider().get_guider(primary, [], 4.0, peer)
    assert wire == []
    assert effects.mock_calls == []
    assert not residency_record.held("a", "cond")
    assert not residency_record.held("b", "uncond")


def test_unwired_second_model_keeps_plain_cfg(monkeypatch, wire):
    primary = ModelSpec(_mesh(SimpleNamespace(world=1)), "a")
    monkeypatch.setattr(guiders, "sequence_split_refused", lambda *_: False)
    result, = guiders.DGXMonarchDualModelGuider().get_guider(primary, [], 4.0)
    assert result["model"] is primary and result["uncond_model"] is None
    assert result["spec"]["kind"] == "cfg"
    assert wire == ["conditioning"]


@pytest.mark.parametrize("peer_handle", ["same", "new", "retired"])
def test_cached_pair_requires_one_handle_even_on_the_same_config(wire, peer_handle):
    config = object()
    old = SimpleNamespace(world=1, defunct=True, config=config)
    other = old if peer_handle == "same" else SimpleNamespace(
        world=1, defunct=peer_handle == "retired", config=config)
    main = ModelSpec(_mesh(old), "a")
    peer = ModelSpec(_mesh(other), "b", slot="uncond")
    build = guiders.DGXMonarchDualModelGuider().get_guider
    if other is old:
        guider, = build(main, [], 4.0, peer)
        assert guider["model"].mesh.handle is old
        assert guider["uncond_model"]["unet_name"] == "b"
    else:
        with pytest.raises(ValueError, match=r"(?i)mesh|init"):
            build(main, [], 4.0, peer)
        assert wire == []


@pytest.mark.parametrize("original", [{}, {"slab_weights": None}])
@pytest.mark.parametrize("project_peer", [True, False])
def test_compare_the_request_without_spending_the_projection(wire, original, project_peer):
    handle = SimpleNamespace(world=1)
    main = ModelSpec(_mesh(handle), "a")
    peer = ModelSpec(_mesh(handle), "b", slot="uncond")
    main.mesh.worker_args.update(original)
    peer.mesh.worker_args.update(original)
    projected, plain = (peer, main) if project_peer else (main, peer)
    mesh = projected.mesh
    assert consent_projection.project_scoped(mesh, mesh.worker_args, object(), projected.unet_name)
    build = guiders.DGXMonarchDualModelGuider().get_guider
    guider, = build(main, [], 4.0, peer)
    assert guider["spec"]["kind"] == "dual_model"
    wire.clear()
    if original:
        del plain.mesh.worker_args["slab_weights"]
    else:
        plain.mesh.worker_args["slab_weights"] = None
    with pytest.raises(ValueError, match=r"(?i)mesh|init|policy"):
        build(main, [], 4.0, peer)
    plain.mesh.worker_args["slab_weights"] = True
    assert main.mesh == peer.mesh
    with pytest.raises(ValueError, match=r"(?i)mesh|init|policy"):
        build(main, [], 4.0, peer)
    assert wire == []
    assert mesh.worker_args["slab_weights"] is True
    consent_projection.restore_before_price(mesh, "c", frozenset())
    assert mesh.worker_args == {"swap_verify": 1, **original}


def test_quarantine_cannot_hide_different_requested_levers(monkeypatch, wire):
    monkeypatch.setattr(gate_quarantine_scope, "_RECORDS", [])
    handle = SimpleNamespace(world=1)
    main = ModelSpec(_mesh(handle), "a")
    peer = ModelSpec(_mesh(handle), "b", slot="uncond")
    main.mesh.worker_args["slab_weights"] = False
    gate_quarantine_scope.write_scoped_quarantine(peer, {"slab_weights": False})
    assert main.mesh == peer.mesh
    with pytest.raises(ValueError, match=r"(?i)mesh|init|policy"):
        guiders.DGXMonarchDualModelGuider().get_guider(main, [], 4.0, peer)
    assert wire == []
    assert gate_quarantine_scope.session_blocker(peer.mesh.worker_args)
    assert peer.mesh.worker_args["slab_weights"] is False


class _BothSlotsSeen(Exception):
    """Stop at the second synthetic ensure, before any forward or readiness work."""


@pytest.mark.parametrize("separate", [False, True])
def test_equivalent_init_keeps_both_roles_through_custom_sampling(monkeypatch, wire, separate):
    handle = SimpleNamespace(world=1, defunct=False)
    mesh = _mesh(handle)
    other = _mesh(handle) if separate else mesh
    assert other == mesh
    if separate:
        assert other is not mesh and other.worker_args is not mesh.worker_args
    main = ModelSpec(mesh, "a")
    peer = ModelSpec(other, "b", slot="uncond")
    guider, = guiders.DGXMonarchDualModelGuider().get_guider(main, [], 4.0, peer)
    assert guider["model"] is main and guider["spec"]["kind"] == "dual_model"
    assert "slot" not in guider["uncond_model"] and "mesh" not in guider["uncond_model"]

    loads = []
    worker = SimpleNamespace(world=1, topology={"cfg": 1}, _setup_key=object(),
                             _inject_for_topology=None, _check_uma_reserve=lambda: None)

    def ensure(target, name, options, loras, *, slot, **kwargs):
        assert target is worker
        loads.append((slot, name))
        if len(loads) == 2:
            raise _BothSlotsSeen
        return object(), "load"

    def unexpected(*args, **kwargs):
        pytest.fail("sampling continued beyond the load boundary")

    def transfer(model, request, latent, **kwargs):
        # Supply the primary wire field normally added by render authorization.
        assert model is main and request["uncond_model"] == peer.request_dict()
        sample_protocol.run_sample(
            worker, dict(request, model=model.request_dict()), None, None,
            equalize_cond_lengths=unexpected, model_sampling_render_clone=unexpected,
            request_artifact_identity=unexpected, run_ksampler=unexpected,
            run_custom=unexpected, latent_signature=unexpected,
        )

    env = sample_protocol.worker_env
    monkeypatch.setattr(env, "verify_sample_artifact_authorization", lambda *_: [{}, {}])
    monkeypatch.setattr(env, "activate_accuracy_waivers", lambda *_: None)
    monkeypatch.setattr(env, "assert_resident_artifact_identity", lambda *_: None)
    monkeypatch.setattr(env, "sample_rescue_consent", lambda *_: {})
    monkeypatch.setattr(sample_protocol.store_fsdp, "ensure", ensure)
    monkeypatch.setattr(samplers.requeue_price, "price_cached_loader", lambda *_: None)
    monkeypatch.setattr(samplers, "sampler_latent", lambda *_a, **_k: {})
    monkeypatch.setattr(samplers, "_canonical_noise_for_wire", lambda *_: None)
    monkeypatch.setattr(samplers, "custom_schedule_steps", lambda *_: 1)
    monkeypatch.setattr(samplers, "run_render", transfer)
    schedule = SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: (1.0, 0.0)))
    with pytest.raises(_BothSlotsSeen):
        samplers.DGXMonarchSamplerCustom().sample(object(), guider, object(), schedule, {})
    assert loads == [("cond", "a"), ("uncond", "b")]
