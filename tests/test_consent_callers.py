"""Consent policy at loader pricing and at the end of a simulated reset."""

import sys
from dataclasses import replace
from types import SimpleNamespace as Obj

import pytest

from dgx_monarch import consent_pending as pending
from dgx_monarch import consent_store as store
from dgx_monarch import driver_exit, driver_footprint, mesh, old_model
from dgx_monarch.adapters import detect
from dgx_monarch.nodes import (
    consent_projection,
    consent_routes,
    loader_preflight,
    loaders,
    old_model_clear,
    pending_load_relief,
    recycle_drain,
    render_session,
    routes,
)
from dgx_monarch.nodes.common import MeshSpec

FIRST = "first.safetensors"
OTHER = "other.safetensors"


class _Stop(BaseException):
    """Leave the loader before it can ask for a mesh or dispatch."""


@pytest.fixture
def load(monkeypatch):
    def idle(*args, **kwargs):
        return None

    def stop(*args, **kwargs):
        raise _Stop("before mesh")

    monkeypatch.setattr(loaders, "ensure_live", stop)
    monkeypatch.setattr(driver_exit, "hold_at_entry", idle)
    monkeypatch.setattr(loader_preflight, "preflight_upstream_gated_artifact", idle)
    monkeypatch.setattr(loaders.expander_prompt, "refuse_dead_expander", idle)
    monkeypatch.setattr(loaders.render_validation, "preflight_graph_batch_divides_dp", idle)
    monkeypatch.setattr(loaders.adaptive_steps, "preflight_loader_graph", idle)
    monkeypatch.setattr(loader_preflight, "preflight_comfy_managed_topology", idle)
    monkeypatch.setattr(render_session, "active_render_session", idle)
    monkeypatch.setitem(sys.modules, "nodes", Obj(NODE_CLASS_MAPPINGS={}))
    monkeypatch.setattr(consent_projection, "_projection_grant", lambda *a: (None, "", None, ""))
    return loaders.DGXMonarchUNETLoader().load


def _graph(*names):
    return {str(i): {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": name}}
            for i, name in enumerate(names)}


def _projected(original):
    spec = MeshSpec(object(), "auto", "TORCH_FLASH", True, dict(original))
    consent_projection.project_scoped(spec, spec.worker_args, Obj(id="first"), FIRST)
    return spec


def _quote(policy):
    family = "minimax_h3"
    shape = loader_preflight._Shape(
        profile=driver_footprint.DRIVER_STACK_FAMILIES[family],
        mem_available=16 << 30, weight_bytes=10 << 30, weights_resident=False,
        co_resident=True, floor_reserve=1 << 30, stack_bytes=1 << 30)
    slab = loader_preflight._effective_slab(policy, family)
    return tuple(loader_preflight.fits_box(w) for w in loader_preflight._windows(shape, slab=slab))


@pytest.mark.parametrize("original", [{}, {"slab_weights": "auto"}, {"slab_weights": False},
                                      {"slab_weights": True}])
@pytest.mark.parametrize("scope", ["direct", "graph", "sibling", "same", "covered"])
def test_h3_price_uses_the_load_policy(load, monkeypatch, original, scope):
    spec = _projected(original)
    target = FIRST if scope == "same" else OTHER
    if scope == "sibling":
        spec = replace(spec, handle=object())
    prompt = None if scope == "direct" else _graph(target)
    if scope == "covered":
        prompt = _graph(FIRST, OTHER)
    expected = dict(spec.worker_args) if scope in ("same", "covered") else original
    priced = []

    def price(mesh_spec, name, options, graph, *, slot):
        priced.append((name, dict(mesh_spec.worker_args), _quote(mesh_spec.worker_args)))

    monkeypatch.setattr(loader_preflight, "preflight_loader_footprint", price)
    with pytest.raises(_Stop, match="before mesh"):
        load(spec, target, prompt=prompt)
    assert _quote({}) == (False, True) and _quote({"slab_weights": True}) == (True, True)
    assert priced == [(target, expected, _quote(expected))]
    assert spec.worker_args == expected


@pytest.mark.parametrize("target,covered,expected", [
    (OTHER, False, (False, True)),
    (OTHER, True, (True, True)),
    (FIRST, False, (True, True)),
])
def test_the_footprint_caller_prices_the_h3_stock_arena(load, monkeypatch, target, covered, expected):
    preflight = loader_preflight
    graph = preflight.graph_load_price
    monkeypatch.setitem(sys.modules, "folder_paths", Obj(get_full_path=lambda family, name: name))
    monkeypatch.setattr(detect, "sniff_checkpoint", lambda path: ("minimax_h3", "bf16"))
    monkeypatch.setattr(preflight.family_select, "warn_auto_admits_checkpoint", lambda *a: None)
    monkeypatch.setattr(driver_footprint, "preflight_disabled", lambda: False)
    monkeypatch.setattr(preflight.mesh_safety, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(preflight.mesh_safety, "mem_available_bytes", lambda: 16 << 30)
    monkeypatch.setattr(driver_footprint, "reserve_bytes", lambda policy: 1 << 30)
    monkeypatch.setattr(driver_footprint, "file_size_bytes", lambda path: 10 << 30)
    if hasattr(preflight, "box_names"):
        monkeypatch.setattr(preflight.box_names, "driver_has_worker", lambda spec: True)
    else:
        monkeypatch.setattr(driver_footprint, "rank0_co_resident", lambda spec: True)
    monkeypatch.setattr(preflight, "_CLEARED_UNETS", {})
    monkeypatch.setattr(preflight, "activation_sp_degree", lambda *a: 1)
    terms = Obj(resolved=True, total=1 << 30, guide_bytes=0, activation_bytes=0)
    monkeypatch.setattr(preflight, "driver_stack_terms", lambda *a, **kw: terms)
    spec = _projected({})
    events = []
    monkeypatch.setattr(graph, "note_priced", lambda name: events.append(("price", dict(spec.worker_args))))
    monkeypatch.setattr(graph, "note_admitted", lambda *a: events.append(("admit", dict(spec.worker_args))))
    monkeypatch.setattr(graph, "site_terms", lambda terms, site: terms)
    monkeypatch.setattr(graph, "cast_copy_bytes", lambda *a, **kw: 0)
    monkeypatch.setattr(graph, "load_window_models", lambda *a: (0, 0))
    windows = preflight._windows
    observed = []

    def quote(shape, *, slab):
        pair = windows(shape, slab=slab)
        observed.append(tuple(preflight.fits_box(w) for w in pair))
        return pair

    def need_relief(*args, **kwargs):
        events.append(("relief", dict(spec.worker_args)))
        raise _Stop("before relief")

    monkeypatch.setattr(preflight, "_windows", quote)
    monkeypatch.setattr(preflight.loader_relief, "relieve", need_relief)
    monkeypatch.setattr(preflight.loader_relief, "admitted", lambda *a: None)
    prompt = _graph(FIRST, OTHER) if covered else _graph(target)
    with pytest.raises(_Stop) as exit_point:
        load(spec, target, prompt=prompt)
    policy = {"slab_weights": True} if all(expected) else {}
    expected_events = [("price", policy), ("admit" if all(expected) else "relief", policy)]
    assert (observed, events, bool(preflight._CLEARED_UNETS)) == ([expected], expected_events, all(expected))
    assert str(exit_point.value) == ("before mesh" if all(expected) else "before relief")
    assert spec.worker_args == policy


@pytest.mark.parametrize("case", ["resolution", "error", "refusal", "retry", "new grant"])
def test_loader_releases_before_any_decision(load, monkeypatch, case):
    spec = _projected({})
    seen = []

    def price(mesh_spec, *args, **kwargs):
        seen.append(("price", dict(mesh_spec.worker_args)))
        if case == "refusal":
            raise _Stop("refused")
        if case == "retry" and len(seen) == 1:
            raise old_model.OldModelRefusal("synthetic")

    def retry(*args, **kwargs):
        seen.append(("retry", dict(spec.worker_args)))
        consent_projection.project_scoped(spec, spec.worker_args, Obj(id="renewed"), FIRST)
        return True

    def lookup(*args):
        seen.append(("lookup", dict(spec.worker_args)))
        if case == "resolution":
            return None
        if case == "error":
            raise OSError("synthetic")
        grant = Obj(id="next") if case == "new grant" else None
        return grant, "combo", None, "synthetic"

    monkeypatch.setattr(loader_preflight, "preflight_loader_footprint", price)
    monkeypatch.setattr(old_model_clear, "clear_for_retry", retry)
    monkeypatch.setattr(consent_projection, "_projection_grant", lookup)
    monkeypatch.setattr(consent_projection, "memo_context", lambda *a: {})
    monkeypatch.setattr(consent_projection, "audit_non_memo_grant", lambda *a, **kw: None)
    monkeypatch.setattr(consent_projection, "standing_rescue_load", lambda *a, **kw: None)
    with pytest.raises(_Stop, match="refused" if case == "refusal" else "before mesh"):
        load(spec, OTHER)
    expected = [("price", {})]
    if case == "retry":
        expected += [("retry", {}), ("price", {})]
    if case != "refusal":
        expected.append(("lookup", {}))
    assert seen == expected
    assert spec.worker_args == ({"slab_weights": True} if case == "new grant" else {})


@pytest.fixture
def cards(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "MEMO_PATH", str(tmp_path / "memo.json"))
    for name in (FIRST, OTHER):
        (tmp_path / name).write_bytes(b"synthetic")
    monkeypatch.setattr(old_model_clear, "_local_path", lambda name: str(tmp_path / name))
    monkeypatch.setattr(loader_preflight, "reset_memos", lambda _fleet=None: None)
    monkeypatch.setattr(pending_load_relief, "note_unloaded", lambda: None)
    monkeypatch.setattr(routes, "invalidate_telemetry_caches", lambda: None)
    monkeypatch.setattr(routes, "_begin_recycle_request", lambda: True)
    monkeypatch.setattr(routes, "_finish_recycle_request", lambda: None)
    monkeypatch.setattr(mesh, "_MESHES", {})
    box = old_model.ShortBox("rank", ("old",), 8 << 30, 5 << 30, 4 << 30)

    def publish(owner, fleet, name=FIRST):
        monkeypatch.setattr(pending, "raising_prompt_id", lambda: owner)
        offer = old_model.ClearOffer(name, (box,), 1, True)
        card = old_model_clear.register_card(offer, old_model.FLEET_GUARD, fleet)
        assert card is not None
        return card

    pending.clear_all()
    yield publish
    pending.clear_all()


@pytest.mark.parametrize("case", ["other key", "other fleet", "successor", "same fleet", "busy"])
def test_a_named_reset_stops_one_fleet_but_answers_every_open_clear_card(cards, case):
    """DESIGN: every successful reset, from any door, answers all open clear questions."""
    stopped = []
    survivors = []
    later = Obj(recycle_detailed=lambda: pytest.fail("reset reached a different fleet"))

    def reset():
        stopped.append(first)
        ok = case != "busy"
        if case == "same fleet":
            cards("B", first)
        if ok:
            first.defunct = True
            del mesh._MESHES[("first",)]
        if case == "successor":
            mesh._MESHES[("first",)] = later
        if case in ("successor", "other fleet"):
            replacement = cards("B", later)
            assert replacement["id"] == original["id"]
            assert old_model_clear.bound_fleet(original["key"]) is later
        return Obj(ok=ok, retryable=not ok, as_dict=lambda: {
            "ok": ok, "detail": "inert", "status": "recycled" if ok else "active_work"})

    first = Obj(recycle_detailed=reset)
    mesh._MESHES[("first",)] = first
    original = cards("A", first)
    if case in ("other key", "other fleet"):
        mesh._MESHES[("other",)] = later
    if case == "other key":
        cards("B", later, OTHER)
        assert len(pending.pending_cards()) == 2
    if case == "busy":
        survivors.append(original)
    status, result = consent_routes.handle_action({
        "action": "accept", "key": original["key"], "id": original["id"], "prompt_id": "A"})
    assert stopped == [first]
    assert (status, result["ok"]) == ((409, False) if case == "busy" else (200, True))
    assert pending.pending_cards() == survivors
    for card in survivors:
        assert old_model_clear.bound_fleet(card["key"]) is (first if case == "busy" else later)


def test_a_global_drain_cannot_spare_a_new_question_but_erase_a_later_one(cards, monkeypatch):
    retired = Obj(ok=True)

    def reset():
        first.defunct = True
        del mesh._MESHES[("first",)]
        return retired

    first, later = Obj(recycle_detailed=reset), object()
    mesh._MESHES[("first",)] = first
    mesh._MESHES[("other",)] = later
    original = cards("A", first)
    listed = pending.pending_cards
    replacement = []

    def publish(_fleet=None):
        if replacement:
            return
        monkeypatch.setattr(pending, "pending_cards", listed)
        replacement.append(cards("C", later, OTHER))
        replacement.append(cards("B", later))

    def after_snapshot():
        snapshot = listed()
        publish()
        assert replacement[1]["id"] == original["id"]
        return snapshot

    monkeypatch.setattr(pending, "pending_cards", after_snapshot)
    # A drain without a separate list has no gap. Publish at the next boundary.
    monkeypatch.setattr(loader_preflight, "reset_memos", publish)
    assert recycle_drain.recycle_and_drain(first) is retired
    assert len(replacement) == 2
    assert {card["key"] for card in listed()} == {card["key"] for card in replacement}
    assert old_model_clear.bound_fleet(original["key"]) is later


def test_an_explicit_global_drain_still_answers_all_clear_questions(cards, tmp_path):
    cards("A", object())
    waiver = pending.register_pending(pending.ConsentDescriptor(
        kind="waive-known-wrong:sol-attn", path=str(tmp_path / FIRST), artifact=FIRST,
        combo_key="a" * 24, artifacts="b" * 64,
        memo_context={"combo_key": "a" * 24, "topology": "fsdp", "world": 2,
                      "kernel": "pin:comfy_kitchen_sol:tau=0.7"}))
    cards("B", object(), OTHER)
    assert waiver and len(pending.pending_cards()) == 3
    recycle_drain.drop_residency_memos()
    assert pending.pending_cards() == [waiver]
