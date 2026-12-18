"""Pin both ordered slots and the entire rank vector before pricing or use."""
from __future__ import annotations

import json
from copy import deepcopy

import pytest

from dgx_monarch import gate_ledger, runtime_provenance
from dgx_monarch.gate_dual_identity import dual_artifact_signature, dual_combo_key
from dgx_monarch.mesh_safety import ArtifactBindingError
from dual_bake_examples import canonical, example


@pytest.fixture
def wire(monkeypatch):
    from dgx_monarch import dual_bake_binding

    def no_scan():
        pytest.fail("the pure decoder queried the running build")

    monkeypatch.setattr(runtime_provenance, "cached_dgx_source_manifest_sha256", no_scan)
    return dual_bake_binding


@pytest.mark.parametrize("world", [1, 2, 4])
def test_core_and_seal_match_independent_encoding_and_isolate_all_copies(wire, world):
    case = example(world)
    assert wire.BINDING == "_dgxm_dual_bake_binding"
    core = wire.core(case.candidate, **case.facts)
    assert core == case.core
    assert wire.validate_core(core, **case.facts) is None
    for rank, receipt in enumerate(case.receipts):
        assert wire.validate_receipt(core, receipt, rank=rank) is None
    sealed = wire.seal(core, rank_receipts=case.receipts)
    assert sealed == case.binding
    assert wire.validate(sealed, **case.facts) is None
    for rank, receipt in enumerate(case.receipts):
        assert wire.validate(sealed, **case.facts, rank=rank, local_identity=receipt["local_identity"]) is None
    decoded, receipts = wire.parts(sealed)
    assert (decoded, receipts) == (core, case.receipts)
    receipts[0]["slots"].reverse()
    assert wire.parts(sealed) == (core, case.receipts)
    case.receipts.clear()
    case.facts["specs"].reverse()
    assert sealed == example(world).binding


@pytest.mark.parametrize("mutation", [
    lambda text: text.encode(),
    lambda text: json.loads(text),
    lambda text: text + " ",
    lambda text: text + "{}",
    lambda text: text[:-1],
    lambda text: text.replace('"dtype":', '"dtype":"fp16","dtype":', 1),
    lambda text: text.replace('"strength":0.5', '"strength":NaN', 1),
    lambda text: text.replace('"strength":0.5', '"strength":1e999', 1),
    lambda text: text.replace("base.sft", r"base\u002esft", 1),
])
def test_neither_candidates_nor_seals_accept_ambiguous_json(wire, mutation):
    case = example()
    for value, read in (
        (case.candidate, lambda text: wire.core(text, **case.facts)),
        (case.core, lambda text: wire.validate_core(text, **case.facts)),
        (case.binding, lambda text: wire.validate(text, **case.facts)),
        (case.binding, wire.parts),
    ):
        changed = mutation(value)
        assert changed != value
        with pytest.raises(ArtifactBindingError):
            read(changed)


@pytest.mark.parametrize(("path", "value"), [
    (("version",), True), (("version",), 2), (("extra",), 0),
    (("setup_generation",), 3.0), (("render_id",), "a" * 31),
    (("specs", 0, "options", "dtype"), "bf16"),
    (("specs", 1, "loras", 0, "strength"), True),
    (("artifact_sets", 1, "artifacts", 1, "kind"), "diffusion_models"),
    (("artifact_sets", 1, "artifacts", 2, "name"), "two.sft"),
    (("artifact_sets", 0, "artifacts", 0, "signature"), "unstable"),
    (("artifact_sets", 0, "digest"), "0" * 64),
    (("artifact_sets", 1, "comfy"), "unknown"),
    (("gate_token", 0), "c" * 24), (("gate_token", 1), "d" * 64),
    (("gate_token", 2), "other"), (("gate_token", 3), "{}"),
    (("gate_token", 4), ""), (("gate_token", 5), "0"), (("gate_token", 6), "old"),
    (("requested_context", "config_source"), "other"),
    (("requested_context", "runtime", "torch"), "changed"),
    (("active_context", "mode"), "fleet"),
    (("active_context", "sync_ulysses"), 1),
    (("active_context", "worker_args", "lora_low_rss"), 0),
    (("active_context", "worker_args", "slab_weights"), True),
    (("active_context", "resolved_topology", "fsdp"), True),
    (("active_context", "resolved_topology", "cfg"), 2),
    (("active_context", "resolved_attention"), "other"),
    (("setup_key", 3), True), (("worker_args_key", 1, 1), "True"),
])
def test_broken_core_fails_even_when_the_receipts_are_complete(wire, path, value):
    case = example()
    core = target = json.loads(case.core)
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ArtifactBindingError):
        wire.seal(canonical(core), rank_receipts=case.receipts)
    with pytest.raises(ArtifactBindingError):
        wire.parts(canonical({**core, "rank_receipts": case.receipts}))


@pytest.mark.parametrize("change", [
    lambda f: f["specs"].reverse(),
    lambda f: f["artifact_sets"].reverse(),
    lambda f: f["specs"][1]["loras"].reverse(),
    lambda f: f["specs"][0]["loras"][0].update(strength=0.5000001),
    lambda f: f["specs"][1]["loras"][0].update(strength=1),
    lambda f: f["specs"][1]["options"].update(dtype="fp16"),
    lambda f: f["context"]["active_context"]["worker_args"].update(reserve_vram_gb=1.0),
    lambda f: f["context"]["setup_key"].__setitem__(4, 0),
    lambda f: f["context"]["worker_args_key"].reverse(),
    lambda f: f.update(render_id="b" * 32),
    lambda f: f.update(setup_generation=4),
])
def test_current_facts_are_independent_of_the_wire(wire, change):
    case = example()
    facts = deepcopy(case.facts)
    change(facts)
    with pytest.raises(ArtifactBindingError):
        wire.validate_core(case.core, **facts)
    with pytest.raises(ArtifactBindingError):
        wire.validate(case.binding, **facts)


@pytest.mark.parametrize(("key", "value"), [
    ("rank", True), ("rank", 0), ("world", 2.0), ("render_id", "b" * 32),
    ("setup_generation", 4), ("slots", ["uncond", "cond"]), ("slots", ["cond"]),
    ("placement", "split"), ("backend", "mmap"), ("nonce", None),
    ("local_identity", "g" * 64), ("fd", 3),
])
def test_each_receipt_is_checked_before_accepting_even_a_partial_group(wire, key, value):
    case = example()
    receipt = case.receipts[1]
    receipt[key] = value
    with pytest.raises(ArtifactBindingError):
        wire.validate_receipt(case.core, receipt, rank=1)
    with pytest.raises(ArtifactBindingError):
        wire.seal(case.core, rank_receipts=case.receipts)
    changed = canonical({**json.loads(case.core), "rank_receipts": case.receipts})
    with pytest.raises(ArtifactBindingError):
        wire.validate(changed, **case.facts, rank=0, local_identity=case.receipts[0]["local_identity"])


@pytest.mark.parametrize("change", [
    lambda rows: rows.pop(), lambda rows: rows.reverse(),
    lambda rows: rows.append(rows[1]), lambda rows: rows[0].pop("slots"),
    lambda rows: rows[1].update(nonce=rows[0]["nonce"]),
])
def test_incomplete_or_repeated_cohort_cannot_be_sealed_or_decoded(wire, change):
    case = example()
    change(case.receipts)
    with pytest.raises(ArtifactBindingError):
        wire.seal(case.core, rank_receipts=case.receipts)
    with pytest.raises(ArtifactBindingError):
        wire.parts(canonical({**json.loads(case.core), "rank_receipts": case.receipts}))


@pytest.mark.parametrize("rank,owner", [(None, 0), (0, None), (True, 1), (-1, 1), (2, 0), (0, 1)])
def test_rank_and_current_local_evidence_are_indivisible(wire, rank, owner):
    case = example()
    identity = case.receipts[owner]["local_identity"] if owner is not None else None
    with pytest.raises(ArtifactBindingError):
        wire.validate(case.binding, **case.facts, rank=rank, local_identity=identity)


def test_repeated_stack_names_keep_each_occurrence_and_exact_strength(wire):
    case = example()
    facts = case.facts
    stack = facts["specs"][1]["loras"]
    stack[1]["name"] = stack[0]["name"]
    identity = facts["artifact_sets"][1]
    items = identity["artifacts"]
    items[2] = items[1].copy()
    identity["digest"] = gate_ledger.artifact_set_signature(item["signature"] for item in items).current
    candidate = json.loads(case.candidate)
    candidate.update(specs=facts["specs"], artifact_sets=facts["artifact_sets"])
    candidate["gate_token"][0] = dual_combo_key(*facts["specs"])
    candidate["gate_token"][1] = dual_artifact_signature(facts["artifact_sets"]).current
    core = wire.core(canonical(candidate), **facts)
    assert wire.validate_core(core, **facts) is None
    stack.reverse()
    with pytest.raises(ArtifactBindingError):
        wire.validate_core(core, **facts)


@pytest.mark.parametrize("unsupported", ["managed", "fsdp", "split", "slab"])
def test_unsupported_even_with_self_consistent_context_and_token(wire, unsupported):
    case = example()
    candidate = json.loads(case.candidate)
    requested = candidate["context"]
    setup = case.facts["context"]
    if unsupported in ("managed", "slab"):
        field = "comfy_managed" if unsupported == "managed" else "slab_weights"
        requested["worker_args"][field] = True
        setup["worker_args_key"] = [[key, str(value)] for key, value in sorted(requested["worker_args"].items())]
    elif unsupported == "fsdp":
        requested["resolved_topology"]["fsdp"] = True
        setup["setup_key"][4] = True
    else:
        requested["resolved_topology"].update(ulysses=1, cfg=2)
        setup["setup_key"][0] = 1
        setup["setup_key"][2] = 2
    for key in ("worker_args", "resolved_topology"):
        setup["active_context"][key] = deepcopy(requested[key])
    winning = deepcopy(requested)
    winning["worker_args"]["lora_low_rss"] = True
    candidate["gate_token"][3] = canonical(winning)
    with pytest.raises(ArtifactBindingError):
        wire.core(canonical(candidate), **case.facts)
