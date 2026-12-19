"""Recheck the replacement fleet before an explicit loader places a slot."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dgx_monarch import capacity_agreement, consent_pending, first_render, mesh_setup, restart_reattach
from dgx_monarch.actor import store_fsdp
from dgx_monarch.delivery_faults import WorkerDeliveryError
from dgx_monarch.nodes import (
    abandoned_heal,
    common,
    consent_projection,
    consent_rescue,
    gate_process_state,
    graph_live,
    loader_gate_defer,
    loader_preflight,
    loaders,
    recycle_drain,
    render_session,
    residency_record,
)


class _PriceRefused(Exception):
    """The replacement price stops before attach."""


@pytest.mark.parametrize(("slot", "endpoint"), [
    ("cond", "load_model"), ("uncond", "load_uncond_model"),
])
@pytest.mark.parametrize("replacement", [
    "stale", "pass", "refused", "rescue", "withdrawn", "ordinary", "renewed", "failed", "exit",
])
def test_repriced_loader_rechecks_placement(monkeypatch, slot, endpoint, replacement):
    prompt = {
        "cond": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": "a"}},
        "uncond": {"class_type": "DGXMonarchUncondUNETLoader", "inputs": {"unet_name": "b"}},
        "pair": {"class_type": "DGXMonarchDualModelGuider",
                 "inputs": {"model": ["cond", 0], "model_negative": ["uncond", 0]}},
    }
    name = prompt[slot]["inputs"]["unet_name"]
    loader = getattr(loaders, prompt[slot]["class_type"])()
    ensure = Mock(side_effect=AssertionError("no direct store access"))
    monkeypatch.setattr(store_fsdp, "ensure", ensure)
    old = SimpleNamespace(world=2, call_all=Mock(side_effect=AssertionError("old load")))
    replies = [{"rank": i, "transition": "load"} for i in range(4)]
    fresh = SimpleNamespace(world=4, call_all=Mock(return_value=replies))
    mesh = common.MeshSpec(old, "uly2", "TORCH_FLASH", True)

    def projected(revision):
        grant = consent_pending.ConsentGrant(
            id="c" * 32, kind="rescue-slab", consent_source="panel", key="memo",
            reason="synthetic approval", grant_revision=revision, file_identity="1:2:8:4:5")
        return consent_rescue.RescueLoad("combo", "artifact", name, name, grant.id, {},
                                         {"slab_weights": True}, grant=grant)

    rescue = projected("new")
    prior = projected("old")
    authorize = Mock()
    events = []
    decisions = []
    setups = []
    agreements = []
    deferred = Mock()
    record = Mock()

    def price(spec, checkpoint, options, graph, *, slot):
        assert spec is mesh and checkpoint == name and graph is prompt
        events.append("price")
        if events.count("price") == 2:
            if replacement == "refused":
                raise _PriceRefused
            if replacement in ("rescue", "renewed"):
                return rescue
        elif replacement in ("withdrawn", "ordinary", "renewed"):
            return prior
        return None

    def attach(handle, *, mesh_preflight):
        assert handle is old
        current = fresh if "heal" in events else old
        events.append("attach")
        mesh_preflight(None, current.world)
        return current

    def heal(handle, error, *, respawn):
        assert handle is old and isinstance(error, WorkerDeliveryError)
        events.append("heal")
        return SimpleNamespace(handle=respawn(handle))

    def gate(model, kind, latent, cfg, peer):
        handle = model.mesh.handle
        decisions.append((handle, model.unet_name, peer["unet_name"]))
        stale = handle is fresh and replacement in ("stale", "withdrawn")
        state = "stale" if stale else "pass"
        return state, (str(handle.world),)

    def setup(handle, topology, *_):
        setups.append((handle, topology.world, topology.dp))

    def agree(handle, checkpoint, options, stack, role):
        agreements.append((handle, checkpoint, role))
        if handle is old:
            raise WorkerDeliveryError("delivery failed during the first agreement")
        if replacement == "failed":
            raise WorkerDeliveryError("replacement agreement failed")

    monkeypatch.setattr(graph_live, "output_node", lambda kind: kind == "DGXMonarchDualModelGuider")
    monkeypatch.setattr(loader_preflight, "preflight_upstream_gated_artifact", lambda *_: None)
    monkeypatch.setattr(loader_preflight, "preflight_loader_footprint", price)
    monkeypatch.setattr(loader_preflight, "record_rescue_row", record)
    monkeypatch.setattr(consent_projection, "require_current_rescue", authorize, raising=False)
    monkeypatch.setattr(consent_projection, "project_for_loader", lambda *_a, **_k: None)
    monkeypatch.setattr(loaders, "ensure_live", attach)
    monkeypatch.setattr(abandoned_heal, "heal_before_eager_setup", lambda handle, **kw: handle)
    monkeypatch.setattr(restart_reattach, "heal", heal)
    monkeypatch.setattr(restart_reattach, "driver_exit", SimpleNamespace(
        exiting=lambda: replacement == "exit" and events.count("attach") == 2,
        REFUSAL_OPENING="the driver is exiting, so",
    ))
    monkeypatch.setattr(recycle_drain, "drop_residency_memos", residency_record.note_unloaded)
    monkeypatch.setattr(residency_record, "_SLOTS", {})
    monkeypatch.setattr(residency_record, "_UNLOADED", False)
    monkeypatch.setattr(residency_record, "_DROPS", 0)
    monkeypatch.setattr(common, "_auto_gate_context", gate)
    monkeypatch.setattr(common, "_process_gate_verdict", lambda token: None)
    monkeypatch.setattr(gate_process_state, "_AUTO_GATE_SESSION", {})
    monkeypatch.setattr(render_session, "mutation_render_session", lambda _: nullcontext())
    monkeypatch.setattr(mesh_setup, "ensure_request_setup", setup)
    monkeypatch.setattr(capacity_agreement, "agree_load", agree)
    monkeypatch.setattr(first_render, "load_deferred", deferred)

    if replacement == "refused":
        with pytest.raises(_PriceRefused):
            loader.load(mesh, name, unique_id=slot, prompt=prompt)
    elif replacement in ("failed", "exit"):
        reason = "replacement agreement failed" if replacement == "failed" else "driver is exiting"
        with pytest.raises(WorkerDeliveryError, match=reason):
            loader.load(mesh, name, unique_id=slot, prompt=prompt)
    else:
        result, = loader.load(mesh, name, unique_id=slot, prompt=prompt)
        assert result.slot == slot and result.unet_name == name

    attached = replacement != "refused"
    eager = replacement in ("pass", "rescue", "ordinary", "renewed")
    assert events == ["price", "attach", "heal", "price"] + (["attach"] if attached else [])
    setup_due = attached and replacement != "exit"
    assert setups == [(old, 2, 1)] + ([(fresh, 4, 2)] if setup_due else [])
    old.call_all.assert_not_called()
    ensure.assert_not_called()
    if replacement in ("rescue", "renewed"):
        authorize.assert_called_once_with(rescue, mesh, fresh, name, {})
    else:
        authorize.assert_not_called()
    assert (fresh.call_all.call_count, record.call_count, residency_record.held(name, slot)) == (
        int(eager), int(eager), eager,
    )
    if eager:
        fresh.call_all.assert_called_once_with(endpoint, name, {}, [], timeout_s=1800)
        grant = rescue if replacement in ("rescue", "renewed") else None
        record.assert_called_once_with(grant, replies, 4, slot=slot, handle=fresh)
    else:
        fresh.call_all.assert_not_called()
        record.assert_not_called()
    priced = eager or replacement == "failed"
    assert agreements == [(old, name, slot)] + ([(fresh, name, slot)] if priced else [])
    assert residency_record.credit(name, lambda: pytest.fail("unexpected quote"), slot) == (eager, "")
    other = "uncond" if slot == "cond" else "cond"
    assert not residency_record.held(name, other)
    if replacement == "withdrawn":
        deferred.assert_called_once_with(endpoint, reason=loader_gate_defer.REASON)
        assert decisions == [(fresh, "a", "b")]
    elif replacement == "stale":
        deferred.assert_called_once_with(endpoint, reason=loader_gate_defer.REASON)
        assert decisions == [(old, "a", "b"), (fresh, "a", "b")]
    elif replacement == "ordinary":
        deferred.assert_not_called()
        assert decisions == [(fresh, "a", "b")]
    elif replacement == "renewed":
        deferred.assert_not_called()
        assert decisions == []
    else:
        deferred.assert_not_called()
        assert decisions[0] == (old, "a", "b")
        if replacement == "exit":
            assert len(decisions) == 1
