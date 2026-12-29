"""The UNET loader leaves a placement an identity gate would drop to the gate (#157).

On 2026-11-06 the Kandinsky 5 Pro template on an explicit uly2 topology placed
its 40.4 GiB file on both boxes at the loader, then the stale combination's
ceremony unloaded every rank and loaded the file again for proof render 1. The
loader now defers that placement when a ceremony will run before the first
render, so the file loads once, inside proof render 1, and the ceremony, its
verdict and the render are what they were (nodes/loader_gate_defer.py).
"""
from __future__ import annotations

import contextlib
import copy
import json
from pathlib import Path

import pytest
import torch
from benchmark.sweep import convert

import dgx_monarch.gate_ledger as ledger_mod
from dgx_monarch import capacity_agreement, first_render, mesh_setup
from dgx_monarch.nodes import (
    common,
    consent_projection,
    gate_inconclusive,
    loader_gate_defer,
    loader_preflight,
    loaders,
    render_preflight,
    render_session,
    samplers,
)
from dgx_monarch.nodes import gate as gate_mod
from dgx_monarch.nodes.consent_projection import project_for_loader
from first_use_gate_helpers import (  # noqa: F401  # autouse fixture import.
    REPORTS,
    TEMPLATES,
    _forget_classifications,
    doc,
    fresh_process,
    graph_model,
    mesh_rig,
    no_material_rows,
    proof_renders,
    rows,
)
from gate_orchestration_helpers import (  # noqa: F401  # autouse fixture import.
    _clear_process_gate_verdicts,
)

ROOT = Path(__file__).resolve().parents[1]
PRO = TEMPLATES / "dgx-monarch-kandinsky5-video-pro.json"
IDEOGRAM = TEMPLATES / "dgx-monarch-ideogram4-t2i.json"
UNET = "kandinsky5pro_t2v_sft_5s.safetensors"


def _api(path: Path) -> dict:
    return convert.convert(json.loads(path.read_text(encoding="utf-8")),
                           convert.repo_widget_names(ROOT))


def _loader_rig(monkeypatch, handle) -> dict:
    """Every answer around the eager load stubbed; records placements and deferrals."""
    # A residency model of the Workers: a placement or a render onto an empty
    # store loads the file; an unload empties the store.
    seen: dict = {"deferred": [], "placed": [], "loads": 0, "resident": False}
    monkeypatch.setattr(loader_preflight, "preflight_upstream_gated_artifact", lambda *_a: None)
    monkeypatch.setattr(loader_preflight, "preflight_comfy_managed_topology", lambda *_a: None)
    monkeypatch.setattr(loader_preflight, "preflight_loader_footprint", lambda *_a, **_k: None)
    monkeypatch.setattr(loader_preflight, "record_rescue_row", lambda *_a, **_k: None)
    monkeypatch.setattr(consent_projection, "project_for_loader", lambda *_a, **_k: None)
    monkeypatch.setattr(render_preflight, "preflight_sol_sequence_parallel", lambda *_a: None)
    monkeypatch.setattr(mesh_setup, "ensure_request_setup", lambda *_a, **_k: None)
    monkeypatch.setattr(render_session, "mutation_render_session",
                        lambda _handle: contextlib.nullcontext())
    monkeypatch.setattr(capacity_agreement, "agree_load", lambda *_a, **_k: None)
    monkeypatch.setattr(loaders, "ensure_live", lambda *_a, **_k: handle)
    monkeypatch.setattr(first_render, "load_deferred",
                        lambda endpoint, reason="": seen["deferred"].append((endpoint, reason)))
    handle.defunct = False
    inner = handle.call_all

    def call_all(method, *args, **kwargs):
        if method in ("load_model", "load_uncond_model"):
            seen["placed"].append((method, args[0]))
            seen["loads"] += 1
            seen["resident"] = True
            return [{"host": f"rank{rank}", "transition": "load"} for rank in range(2)]
        if method == "unload":
            seen["resident"] = False
        return inner(method, *args, **kwargs)

    handle.call_all = call_all
    return seen


def _persist(tmp_path, model, verdict: str, commit: str, uncond=None) -> None:
    """One ledger row for this combination's exact context, under ``commit``."""
    state_token = common._auto_gate_context(
        model, "ksampler", None, None, *(() if uncond is None else (uncond,)))
    assert state_token is not None
    key, artifacts = (gate_mod._combo_of(model) if uncond is None
                      else gate_mod._dual_combo_of(model, uncond))
    ledger_mod.GateLedger(str(tmp_path)).record(
        key, artifacts, commit, verdict,
        {gate_inconclusive.RESULT_KEY: gate_inconclusive.KIND_NO_MATERIAL}
        if verdict == "INCONCLUSIVE" else {"quarantine_levers": []},
        state_token[1][3])


def _render(model) -> None:
    cond = [[torch.ones(1, 4, 8), {}]]
    samplers.DGXMonarchKSampler().sample(
        model, 0, 4, 5.0, "euler_ancestral", "beta", cond, cond,
        {"samples": torch.zeros(1, 16, 2, 8, 8)})


def _pro_queue(monkeypatch, tmp_path, *, defer: bool = True):
    """The Pro template on uly2 with a stale PASS row: loader, then KSampler."""
    graph = doc(PRO)
    latent = torch.zeros(1, 16, 2, 8, 8)
    handle, _topology, dispatched = mesh_rig(
        monkeypatch, tmp_path, no_material_rows(), [latent.clone(), latent.clone()])
    seen = _loader_rig(monkeypatch, handle)
    proof_render = gate_mod.run_render

    def render(*args, **kwargs):
        if not seen["resident"]:  # a proof render onto an empty store loads the file
            seen["loads"] += 1
            seen["resident"] = True
        return proof_render(*args, **kwargs)

    monkeypatch.setattr(gate_mod, "run_render", render)
    if not defer:
        monkeypatch.setattr(loader_gate_defer, "ceremony_drops_load", lambda *_a: False)
    probe = graph_model(graph, widgets={"topology": "uly2"})
    _persist(tmp_path, probe, "PASS", "an-older-comfy-commit")
    assert common._auto_gate_context(probe, "ksampler")[0] == "stale"
    (model,) = loaders.DGXMonarchUNETLoader().load(
        probe.mesh, UNET, prompt=_api(PRO), unique_id="3")
    _render(model)
    return handle, seen, dispatched


def _stable(report: dict) -> dict:
    return {key: value for key, value in report.items() if key not in ("time", "wall_s")}


def test_a_stale_combination_loads_once_in_the_ceremony_with_the_same_verdict(
    monkeypatch, tmp_path,
):
    with monkeypatch.context() as first_run:
        handle, seen, dispatched = _pro_queue(first_run, tmp_path / "deferred")
        assert seen["placed"] == []
        assert seen["deferred"] == [("load_model", loader_gate_defer.REASON)]
        assert seen["loads"] == 1  # proof render 1's, and no other
        assert len(proof_renders(handle)) == 2 and handle.unload_calls >= 1
        deferred_report = rows(tmp_path / "deferred", REPORTS)

    fresh_process()  # the second run is a fresh driver with its own ledger
    eager_handle, eager_seen, eager_dispatched = _pro_queue(
        monkeypatch, tmp_path / "eager", defer=False)
    assert eager_seen["placed"] == [("load_model", UNET)]
    assert eager_seen["loads"] == 2  # the loader's, dropped, then proof render 1's
    eager_report = rows(tmp_path / "eager", REPORTS)
    # One placement fewer, and the ceremony, its verdict and the render as before.
    assert [_stable(row) for row in deferred_report] == [_stable(row) for row in eager_report]
    assert deferred_report[0]["verdict"] == "INCONCLUSIVE"
    assert len(proof_renders(eager_handle)) == len(proof_renders(handle))
    assert [entry["request"]["kind"] for entry in dispatched] == [
        entry["request"]["kind"] for entry in eager_dispatched]


@pytest.fixture
def pro_loader(monkeypatch, tmp_path):
    handle, _topology, _dispatched = mesh_rig(monkeypatch, tmp_path, no_material_rows(), [])
    seen = _loader_rig(monkeypatch, handle)
    model = graph_model(doc(PRO), widgets={"topology": "uly2"})
    return model, seen


def _load(model, prompt, unique_id="3"):
    loaders.DGXMonarchUNETLoader().load(model.mesh, model.unet_name, prompt=prompt,
                                        unique_id=unique_id)


def test_a_vouched_combination_still_loads_at_the_loader(pro_loader, tmp_path):
    model, seen = pro_loader
    _persist(tmp_path, model, "PASS", "known")
    _load(model, _api(PRO))
    assert seen["placed"] == [("load_model", UNET)] and seen["deferred"] == []


def _with_lora(prompt: dict, *, linked: bool = False) -> dict:
    graph = copy.deepcopy(prompt)
    graph["40"] = {"class_type": "DGXMonarchLoraLoader", "inputs": {
        "model": ["3", 0], "lora_name": ["41", 0] if linked else "style.safetensors",
        "strength_model": 0.8}}
    graph["4"]["inputs"]["model"] = ["40", 0]
    return graph


def test_a_lora_chain_defers_when_the_lora_combination_needs_its_gate(pro_loader, tmp_path):
    model, seen = pro_loader
    _persist(tmp_path, model, "PASS", "known")  # the bare model is vouched
    _load(model, _with_lora(_api(PRO)))
    assert seen["placed"] == [] and seen["deferred"] == [("load_model", loader_gate_defer.REASON)]


def test_a_vouched_lora_combination_keeps_the_eager_load(pro_loader, tmp_path):
    model, seen = pro_loader
    _persist(tmp_path, model.with_lora("style.safetensors", 0.8), "PASS", "known")
    _load(model, _with_lora(_api(PRO)))
    assert seen["placed"] == [("load_model", UNET)]


@pytest.mark.parametrize("change", ["fleet", "unknown_consumer", "linked_lora", "no_prompt"])
def test_any_doubt_keeps_the_eager_load(pro_loader, change):
    model, seen = pro_loader
    prompt = _api(PRO)
    if change == "fleet":
        prompt["50"] = {"class_type": "DGXMonarchFleetKSampler", "inputs": {"model": ["3", 0]}}
    elif change == "unknown_consumer":
        prompt["50"] = {"class_type": "SomeoneElsesModelNode", "inputs": {"model": ["4", 0]}}
    elif change == "linked_lora":
        prompt = _with_lora(prompt, linked=True)
    _load(model, None if change == "no_prompt" else prompt)
    assert seen["placed"] == [("load_model", UNET)] and seen["deferred"] == []


def test_an_identity_gate_node_always_defers_its_loader(pro_loader, tmp_path):
    model, seen = pro_loader
    _persist(tmp_path, model, "PASS", "known")
    prompt = _api(PRO)
    prompt["9"]["class_type"] = "DGXMonarchIdentityGate"
    _load(model, prompt)
    assert seen["placed"] == []


@pytest.mark.parametrize("case", ["current", "missing", "forged", "superseded", "withdrawn"])
def test_a_projected_consent_keeps_its_eager_load(pro_loader, monkeypatch, case):
    from dataclasses import replace

    from dgx_monarch import consent_pending, consent_store, mesh_safety
    from dgx_monarch.nodes import consent_rescue

    model, seen = pro_loader
    mesh = model.mesh
    live = mesh.handle
    grant = consent_pending.ConsentGrant(
        id="c" * 32, kind="rescue-slab", consent_source="panel", key="memo",
        reason="synthetic approval", grant_revision="new", file_identity="1:2:8:4:5")
    # A new revision ends the old approval even if the audit ID was reused.
    presented = {"missing": None, "forged": replace(grant, id="d" * 32),
                 "superseded": replace(grant, grant_revision="old")}.get(case, grant)
    combo = ledger_mod.combo_key(UNET, {}, [])
    artifacts = ledger_mod.artifact_set_signature(["a" * 24])
    rescue = consent_rescue.RescueLoad(
        combo, artifacts.current, UNET, UNET, presented.id if presented else grant.id,
        {}, {**mesh.worker_args, "slab_weights": True}, grant=presented)
    events = []
    revalidate = consent_projection.require_current_rescue

    def project(spec, name, options, *, covered):
        assert spec is mesh and name == UNET and options == {}
        consent_projection.project_scoped(mesh, mesh.worker_args, grant, name, covered=covered)
        events.append("project")
        return rescue

    def current(bound, name, options):
        assert bound.handle is live and name == UNET and options == {}
        events.append("resolve")
        active = None if case == "withdrawn" else grant
        return active, combo, artifacts, UNET

    def authorize(load, spec, handle, name, options):
        assert load is rescue and load.grant is presented and spec is mesh and handle is live
        assert name == UNET and options == {} and seen["placed"] == []
        events.append("authorize")
        revalidate(load, spec, handle, name, options)
        assert seen["placed"] == []

    def record(load, replies, world, *, slot, handle):
        assert load is rescue and load.grant is grant and handle is live
        assert slot == "cond" and world == len(replies) == 2
        assert seen["placed"] == [("load_model", UNET)]
        events.append("record")

    monkeypatch.setattr(consent_store, "file_identity", lambda path: grant.file_identity)
    monkeypatch.setattr(consent_projection, "project_for_loader", project)
    monkeypatch.setattr(consent_projection, "_projection_grant", current)
    monkeypatch.setattr(consent_projection, "require_current_rescue", authorize)
    monkeypatch.setattr(loader_preflight, "record_rescue_row", record)
    if case != "current":
        with pytest.raises(mesh_safety.ArtifactBindingError):
            _load(model, _api(PRO))
        assert events == ["project", "authorize", "resolve"]
        assert seen["placed"] == seen["deferred"] == []
        assert seen["loads"] == 0 and not seen["resident"]
        return
    _load(model, _api(PRO))
    assert seen["placed"] == [("load_model", UNET)]
    assert events == ["project", "authorize", "resolve", "record"]
    assert seen["deferred"] == [] and seen["loads"] == 1


def test_an_accepted_rescue_loads_on_the_first_queue_after_the_fleet_was_retired(pro_loader, monkeypatch, tmp_path):
    """The Init node's cached mesh still names the retired fleet; the loader starts the next one itself, on the
    cluster.toml of now."""
    from dataclasses import replace
    from types import SimpleNamespace

    from dgx_monarch import consent_pending, consent_store

    model, seen = pro_loader
    live, cluster = model.mesh.handle, {"disable_pinned_memory": True}
    table = tmp_path / "cluster.toml"
    table.write_text('[[hosts]]\nname = "worker"\naddress = "tcp://192.0.2.12:26600"\n'
                     '[worker_args]\ndisable_pinned_memory = true\n')
    monkeypatch.setattr(live, "effective_worker_args", lambda args: {**cluster, **args}, raising=False)
    mesh = replace(model.mesh, handle=SimpleNamespace(
        defunct=True, teardown_complete=True, world=live.world,
        config=SimpleNamespace(worker_args={}, source=str(table), hosts=("worker",))))
    grant = consent_pending.ConsentGrant(
        id="c" * 32, kind="rescue-slab", consent_source="panel", key="memo",
        reason="synthetic approval", grant_revision="new", file_identity="1:2:8:4:5")
    combo = ledger_mod.combo_key(UNET, {}, [])
    artifacts = ledger_mod.artifact_set_signature(["a" * 24])
    monkeypatch.setattr(consent_store, "file_identity", lambda path: grant.file_identity)
    monkeypatch.setattr(consent_projection, "_projection_grant", lambda *_args: (grant, combo, artifacts, UNET))
    monkeypatch.setattr(consent_projection, "project_for_loader", project_for_loader)
    _load(SimpleNamespace(mesh=mesh, unet_name=UNET), _api(PRO))
    assert seen["placed"] == [("load_model", UNET)] and mesh.worker_args["slab_weights"] is True


def test_both_ideogram_loaders_defer_on_first_use_and_load_once_vouched(
    monkeypatch, tmp_path,
):
    from first_use_gate_helpers import uncond_model

    graph = doc(IDEOGRAM)
    handle, _topology, _dispatched = mesh_rig(monkeypatch, tmp_path, no_material_rows(), [])
    seen = _loader_rig(monkeypatch, handle)
    model = graph_model(graph)
    uncond = uncond_model(graph, model)
    prompt = _api(IDEOGRAM)
    loaders.DGXMonarchUNETLoader().load(model.mesh, model.unet_name, prompt=prompt, unique_id="3")
    loaders.DGXMonarchUncondUNETLoader().load(
        model.mesh, uncond.unet_name, prompt=prompt, unique_id="4")
    assert seen["placed"] == []
    assert [endpoint for endpoint, _reason in seen["deferred"]] == [
        "load_model", "load_uncond_model"]

    _persist(tmp_path, model, "PASS", "known", uncond=uncond.request_dict())
    loaders.DGXMonarchUNETLoader().load(model.mesh, model.unet_name, prompt=prompt, unique_id="3")
    loaders.DGXMonarchUncondUNETLoader().load(
        model.mesh, uncond.unet_name, prompt=prompt, unique_id="4")
    assert seen["placed"] == [
        ("load_model", model.unet_name), ("load_uncond_model", uncond.unet_name)]
    assert len(seen["deferred"]) == 2, "no loader of the vouched pair waits for the first render"


def test_a_lookup_error_keeps_the_eager_load(pro_loader, monkeypatch):
    model, seen = pro_loader

    def broken(*_args, **_kwargs):
        raise RuntimeError("the ledger cannot be read")

    monkeypatch.setattr(common, "_auto_gate_context", broken)
    _load(model, _api(PRO))
    assert seen["placed"] == [("load_model", UNET)] and seen["deferred"] == []


@pytest.mark.parametrize("other", ["missing", "unknown"])
def test_a_dual_guider_whose_other_chain_reaches_no_loader_keeps_the_eager_load(
    monkeypatch, tmp_path, other,
):
    graph = doc(IDEOGRAM)
    handle, _topology, _dispatched = mesh_rig(monkeypatch, tmp_path, no_material_rows(), [])
    seen = _loader_rig(monkeypatch, handle)
    model = graph_model(graph)
    prompt = _api(IDEOGRAM)
    guider = next(key for key, entry in prompt.items()
                  if entry["class_type"] == "DGXMonarchDualModelGuider")
    if other == "missing":
        prompt[guider]["inputs"]["model_negative"] = ["999", 0]
    else:
        prompt["60"] = {"class_type": "SomeoneElsesModelNode",
                        "inputs": {"model": prompt[guider]["inputs"]["model_negative"]}}
        prompt[guider]["inputs"]["model_negative"] = ["60", 0]
    loaders.DGXMonarchUNETLoader().load(model.mesh, model.unet_name, prompt=prompt, unique_id="3")
    assert seen["placed"] == [("load_model", model.unet_name)] and seen["deferred"] == []


def test_a_basic_scheduler_keeps_the_eager_load(pro_loader):
    """compute_sigmas loads the model itself before the ceremony; deferring saves nothing."""
    model, seen = pro_loader
    prompt = _api(PRO)
    prompt["70"] = {"class_type": "DGXMonarchBasicScheduler",
                    "inputs": {"model": ["4", 0], "scheduler": "beta", "steps": 8, "denoise": 1.0}}
    _load(model, prompt)
    assert seen["placed"] == [("load_model", UNET)] and seen["deferred"] == []


def test_zero_strength_lora_is_skipped_in_both_defer_stack_walks(monkeypatch):
    from dgx_monarch.nodes import loader_gate_defer

    nodes = {
        "1": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": UNET}},
        "2": {"class_type": "DGXMonarchLoraLoader",
              "inputs": {"model": ["1", 0], "lora_name": "zero.safetensors", "strength_model": 0}},
        "3": {"class_type": "DGXMonarchLoraLoader",
              "inputs": {"model": ["2", 0], "lora_name": "active.safetensors", "strength_model": 0.75}},
        "4": {"class_type": "DGXMonarchLoraLoader",
              "inputs": {"model": ["3", 0], "lora_name": "zero_f.safetensors", "strength_model": 0.0}},
        "5": {"class_type": "DGXMonarchKSampler", "inputs": {"model": ["4", 0]}},
    }
    found = loader_gate_defer._endpoints(nodes, frozenset(nodes), "1")
    assert found == [("5", "model", [("active.safetensors", 0.75)])]
    loader, stack = loader_gate_defer._chain_to_loader(nodes, ["4", 0])
    assert loader is nodes["1"]
    assert stack == [("active.safetensors", 0.75)]

    # Positive control: with finite strengths, ceremony_drops_load defers the eager load.
    class _StubModel:
        def with_lora(self, _name, _strength):
            return self

    monkeypatch.setattr(loader_gate_defer, "_bound", lambda _spec, _handle: _StubModel())
    monkeypatch.setattr(loader_gate_defer, "_ceremony_will_run", lambda _model, _uncond: True)
    assert loader_gate_defer.ceremony_drops_load(object(), object(), nodes, "1") is True

    # Linked or nonfinite/non-numeric strengths stay conservative (raise LookupError and fall back to eager load).
    for bad_strength in (["9", 0], float("nan"), float("inf"), float("-inf")):
        bad = {
            **nodes,
            "2": {
                "class_type": "DGXMonarchLoraLoader",
                "inputs": {"model": ["1", 0], "lora_name": "dyn.safetensors", "strength_model": bad_strength},
            },
        }
        with pytest.raises(LookupError):
            loader_gate_defer._endpoints(bad, frozenset(bad), "1")
        with pytest.raises(LookupError):
            loader_gate_defer._chain_to_loader(bad, ["4", 0])
        assert loader_gate_defer.ceremony_drops_load(object(), object(), bad, "1") is False


CACHED = {"device": "gpu", "dtype": "int8"}


def _with_cache(prompt: dict, *, linked: bool = False) -> dict:
    graph = copy.deepcopy(prompt)
    graph["40"] = {"class_type": "DGXMonarchQwenImage21Cache", "inputs": {
        "model": ["3", 0], "device": ["41", 0] if linked else CACHED["device"],
        "dtype": CACHED["dtype"]}}
    graph["4"]["inputs"]["model"] = ["40", 0]
    return graph


def test_the_cache_nodes_own_combination_is_looked_up(pro_loader, tmp_path):
    """Its policy is an option of the model, and the combination key covers every option."""
    model, _seen = pro_loader
    prompt = _with_cache(_api(PRO))

    def drops(graph):
        return loader_gate_defer.ceremony_drops_load(model, model.mesh.handle, graph, "3")

    _persist(tmp_path, model, "PASS", "known")  # the plain model is vouched
    assert drops(_api(PRO)) is False and drops(prompt) is True
    assert drops(_with_cache(_api(PRO), linked=True)) is False
    _persist(tmp_path, model.with_qwen_image21_cache(CACHED), "PASS", "known")
    assert drops(prompt) is False


@pytest.mark.parametrize("lora", [False, True])
def test_a_cache_node_leaves_the_load_to_the_first_render(pro_loader, tmp_path, lora):
    """The Workers key a model by its options, so a placement without the cache's is dropped."""
    from dgx_monarch.actor.model_store import ModelStore

    model, seen = pro_loader
    cached = model.with_qwen_image21_cache(CACHED)
    plain, with_policy = (ModelStore.make_keys(spec.unet_name, spec.options, [], "bf16")[0]
                          for spec in (model, cached))
    assert plain != with_policy
    prompt = _with_cache(_api(PRO))
    if lora:
        prompt["40"]["inputs"]["model"] = ["42", 0]
        prompt["42"] = {"class_type": "DGXMonarchLoraLoader", "inputs": {
            "model": ["3", 0], "lora_name": "style.safetensors", "strength_model": 0.8}}
        cached = model.with_lora("style.safetensors", 0.8).with_qwen_image21_cache(CACHED)
    _persist(tmp_path, cached, "PASS", "known")  # no ceremony is to come
    _load(model, prompt)
    assert seen["placed"] == []
    assert seen["deferred"] == [("load_model", loader_gate_defer.CACHE_REASON)]


def test_a_cache_node_that_does_not_run_keeps_the_eager_load(pro_loader, monkeypatch, tmp_path):
    model, seen = pro_loader
    _persist(tmp_path, model, "PASS", "known")
    prompt = _with_cache(_api(PRO))
    prompt["4"]["inputs"]["model"] = ["3", 0]
    monkeypatch.setattr(loader_gate_defer, "live_nodes", lambda nodes: frozenset(nodes) - {"40"})
    _load(model, prompt)
    assert seen["placed"] == [("load_model", UNET)] and seen["deferred"] == []
