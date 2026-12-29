"""Regression tests for ordered LoRA stack consent identity and exact kernel-scoped waivers.

Covers three invariants end to end:
1. Synthetic worker capacity offers for checkpoint plus ordered LoRA stacks flow
   through quote, offer, observation, listing, acceptance, requeue, projection,
   and render authorization with exact ordered stack artifacts and suppression
   of only demonstrated useless offers across every identity-gate state.
2. Actual file identity is bound for every ordered LoRA stack entry at
   registration, click, and use, detecting equal-size rewrites and inode
   replacement while allowing unchanged stacks.
3. Accuracy waivers for approximate attention kernels are keyed by the exact
   effective kernel set and unrounded parameters across driver preflight,
   loader deferral, twin admission, consent storage, wire stamps, and Worker
   guards, rejecting old unscoped grants and preserving Spark refusal.
"""
from __future__ import annotations

import ast
import functools
import json
import os
import struct
import sys
import types
from pathlib import Path

import pytest
import torch

from attention_pin_helpers import Attention, Block, attention_comfy_kitchen_sol, int8, make_patcher, sol
from dgx_monarch import (
    accuracy_waiver,
    attention_pin_scope,
    attention_pins,
    capacity_agreement,
    consent_descriptor,
    consent_observe,
    consent_pending,
    consent_record,
    consent_store,
    render_models,
)
from dgx_monarch.actor import capacity_quote, store_residency
from dgx_monarch.adapters import sol_attention
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.capacity_fit import StockFit
from dgx_monarch.gate_ledger import GateLedger, comfy_commit
from dgx_monarch.nodes import (
    attention_waiver_preflight,
    consent_projection,
    consent_rescue,
    consent_routes,
    consent_waiver,
    gate_identity,
    graph_twins,
    h3_ring_pad,
    loader_preflight,
    loaders,
    pending,
    render_submit,
    sigma_load,
)
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.nodes.skip_layer_guidance import DGXMonarchSkipLayerGuidance
from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag
from dgx_monarch.topology import Topology, topology_from_preset

SOL_KIND = "waive-known-wrong:sol-attn"
RING_KIND = "waive-known-wrong:ring-pad"
RESCUE_KIND = "rescue-slab"
DOES_NOT_FIT = StockFit(False, True, 62 * 2**30, 47 * 2**30)
CFG2 = {"ulysses": 1, "ring": 1, "cfg": 2, "dp": 1, "fsdp": False}
ULY2 = {"ulysses": 2, "ring": 1, "cfg": 1, "dp": 1, "fsdp": False}


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, dict[str, object]] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    encoded = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))


def _pin_entry(cfg: object) -> tuple[str, list[int], bytes]:
    raw = json.dumps(cfg).encode("utf-8")
    return ("U8", [len(raw)], raw)


def _dummy_weight(seed: int = 1, count: int = 64) -> tuple[str, list[int], bytes]:
    data = bytes([(seed + i) % 256 for i in range(count * 2)])
    return ("BF16", [count], data)


def _equal_size_rewrite(path: Path, byte_value: int) -> None:
    """Rewrite a file in place with identical byte length and a strictly later mtime."""
    original = path.read_bytes()
    before = os.stat(path)
    replacement = bytes([byte_value]) * len(original)
    if replacement == original:
        replacement = bytes([(byte_value + 1) % 256]) * len(original)
    with open(path, "r+b") as handle:
        handle.seek(0)
        handle.write(replacement)
        handle.flush()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000))
    after = os.stat(path)
    assert after.st_ino == before.st_ino
    assert after.st_size == before.st_size
    assert (after.st_mtime_ns, after.st_ctime_ns) != (before.st_mtime_ns, before.st_ctime_ns)


def _replace_inode_same_size(path: Path) -> None:
    """Atomically replace a file with a fresh inode of the exact same size."""
    raw = path.read_bytes()
    before = os.stat(path)
    staged = path.with_name(path.name + ".replacement")
    staged.write_bytes(raw)
    os.replace(staged, path)
    after = os.stat(path)
    assert after.st_size == before.st_size
    assert after.st_ino != before.st_ino


@pytest.fixture
def env_rig(tmp_path, monkeypatch):
    """Isolated models tree, consent store, output ledger, and clean module state."""
    diff_dir = tmp_path / "diffusion_models"
    lora_dir = tmp_path / "loras"
    output = tmp_path / "output"
    diff_dir.mkdir(parents=True)
    lora_dir.mkdir(parents=True)
    output.mkdir(parents=True)

    ckpt = diff_dir / "base_model.safetensors"
    lora_a = lora_dir / "lora_a.safetensors"
    lora_b = lora_dir / "lora_b.safetensors"
    _write_safetensors(ckpt, {"blocks.0.w": _dummy_weight(1)})
    _write_safetensors(lora_a, {"blocks.0.lora_A.weight": _dummy_weight(2)})
    _write_safetensors(lora_b, {"blocks.0.lora_B.weight": _dummy_weight(3)})

    fp = types.ModuleType("folder_paths")
    fp.__file__ = str(tmp_path / "folder_paths.py")
    fp.get_full_path = lambda folder, name: (  # type: ignore[attr-defined]
        str(tmp_path / folder / name) if (tmp_path / folder / name).is_file() else None
    )
    fp.get_output_directory = lambda: str(output)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "folder_paths", fp)
    monkeypatch.delitem(sys.modules, "comfy.ldm.modules.attention", raising=False)
    monkeypatch.delitem(sys.modules, "comfy", raising=False)

    monkeypatch.setattr(consent_store, "MEMO_PATH", str(tmp_path / "consent_memo.json"))
    monkeypatch.setattr(consent_routes, "_RATE", {"tokens": float(consent_routes.RATE_LIMIT_N), "t": 0.0})
    monkeypatch.setattr(consent_waiver, "_gate_ceremony_active", lambda: False)
    monkeypatch.setattr("dgx_monarch.gate_ledger_io.comfy_commit_at", lambda _root: "deadbeef" * 5)
    for spec in consent_pending.KIND_SPECS.values():
        monkeypatch.delenv(spec.env_var, raising=False)
    monkeypatch.delenv(consent_pending.AUTO_RESCUE_ENV, raising=False)

    consent_pending.clear_all()
    consent_store.forget_headless()
    consent_projection.reset_grant_audit()
    accuracy_waiver.clear()
    consent_waiver.reset_pending_audit()
    consent_waiver.reset_ceremony_blockers()

    yield types.SimpleNamespace(
        root=tmp_path,
        diff_dir=diff_dir,
        lora_dir=lora_dir,
        output=output,
        ckpt=ckpt,
        lora_a=lora_a,
        lora_b=lora_b,
        ledger=GateLedger(str(output)),
    )

    consent_pending.clear_all()
    consent_store.forget_headless()
    consent_projection.reset_grant_audit()
    accuracy_waiver.clear()
    consent_waiver.reset_pending_audit()
    consent_waiver.reset_ceremony_blockers()


def _synthetic_capacity_offer(ckpt: Path, loras: list[dict[str, object]]) -> tuple[object, Exception]:
    """Run real capacity_quote.price and store_residency.resolve to emit a worker rescue offer."""
    lora_dir = ckpt.parent.parent / "loras"
    kwargs = {
        "path": str(ckpt),
        "unet_name": ckpt.name,
        "model_options": {},
        "slab_weights": "auto",
        "slab_capable_path": True,
        "lora_low_rss": True,
        "fsdp_launch": False,
        "blocked_reason": "",
        "authoritative_slab_retry": False,
        "memoized_family": lambda _p: None,
        "vouched_families": frozenset(),
        "fit_probe": lambda _p, _o: DOES_NOT_FIT,
        "resolve_lora_path": lambda name: str(lora_dir / name),
        "node_options": {},
        "lora_stack": list(loras),
    }
    row = capacity_quote.price(**kwargs)
    assert row.verdict == capacity_quote.VERDICT_RESCUE
    assert row.descriptor is not None
    with pytest.raises(consent_descriptor.SlabResidencyRescueOffer) as raised:
        store_residency.resolve(**kwargs)
    return row, raised.value


def _fake_handle(world: int = 2, worker_args: dict[str, object] | None = None) -> types.SimpleNamespace:
    args = dict(worker_args or {"slab_weights": "auto", "lora_low_rss": True})
    return types.SimpleNamespace(
        world=world,
        gpus_per_host=world,
        hosts=("192.0.2.10",),
        active_worker_args=dict(args),
        config=types.SimpleNamespace(
            mode="local",
            hosts=(),
            gpus_per_host=world,
            worker_args={},
        ),
        config_source="default",
        config_fingerprint="cfg-fp-test",
        effective_worker_args=lambda req: dict(req),
    )


def _model_spec(
    ckpt: Path,
    loras: tuple[dict[str, object], ...] = (),
    *,
    auto_gate: str = "off",
    topology_preset: str = "uly2",
    attention: str = "TORCH_FLASH",
    worker_args: dict[str, object] | None = None,
    world: int = 2,
) -> ModelSpec:
    args = dict(worker_args if worker_args is not None else {"slab_weights": "auto", "lora_low_rss": True})
    handle = _fake_handle(world=world, worker_args=args)
    mesh = MeshSpec(
        handle=handle,
        topology_preset=topology_preset,
        attention=attention,
        sync_ulysses=True,
        worker_args=args,
        auto_gate=auto_gate,
    )
    return ModelSpec(mesh=mesh, unet_name=ckpt.name, options={}, loras=loras)


# ---------------------------------------------------------------------------
# 1. Synthetic capacity rescue offers with ordered LoRA stacks across Gate states
# ---------------------------------------------------------------------------


def test_capacity_offer_carries_ordered_lora_names_and_distinct_fingerprints(env_rig):
    stack_ab = [{"name": env_rig.lora_a.name, "strength": 1.0}, {"name": env_rig.lora_b.name, "strength": 0.5}]
    stack_ba = [{"name": env_rig.lora_b.name, "strength": 0.5}, {"name": env_rig.lora_a.name, "strength": 1.0}]

    row_ab, exc_ab = _synthetic_capacity_offer(env_rig.ckpt, stack_ab)
    row_ba, exc_ba = _synthetic_capacity_offer(env_rig.ckpt, stack_ba)

    parsed_ab = consent_descriptor.parse(str(exc_ab))
    parsed_ba = consent_descriptor.parse(str(exc_ba))
    assert parsed_ab is not None and parsed_ba is not None
    assert parsed_ab.lora_names == [env_rig.lora_a.name, env_rig.lora_b.name]
    assert parsed_ba.lora_names == [env_rig.lora_b.name, env_rig.lora_a.name]
    assert row_ab.descriptor.lora_names == parsed_ab.lora_names
    assert row_ba.descriptor.lora_names == parsed_ba.lora_names
    assert parsed_ab.context_fingerprint != parsed_ba.context_fingerprint
    assert parsed_ab.consent_id != parsed_ba.consent_id
    # Empty stack keeps the original two-field fingerprint untouched.
    fp_empty = consent_descriptor.memo_context_fingerprint(unet_name="m.safetensors", weight_dtype=None)
    assert fp_empty == consent_descriptor.memo_context_fingerprint(
        unet_name="m.safetensors", weight_dtype=None, lora_names=(),
    )
    assert fp_empty != consent_descriptor.memo_context_fingerprint(
        unet_name="m.safetensors", weight_dtype=None, lora_names=(env_rig.lora_a.name,),
    )


def test_lora_stack_capacity_offer_gate_off_roundtrip_to_authorization(env_rig):
    loras = (
        {"name": env_rig.lora_a.name, "strength": 1.0},
        {"name": env_rig.lora_b.name, "strength": 0.5},
    )
    _row, exc = _synthetic_capacity_offer(env_rig.ckpt, list(loras))
    combo, expected_artifacts = consent_rescue.combo_identity(env_rig.ckpt.name, {}, str(env_rig.ckpt), loras)
    _combo_rev, rev_artifacts = consent_rescue.combo_identity(
        env_rig.ckpt.name, {}, str(env_rig.ckpt), tuple(reversed(loras)),
    )
    assert expected_artifacts.current != rev_artifacts.current

    worker_args = {"slab_weights": "auto", "lora_low_rss": True}
    card = consent_observe.observe_refusal(exc, worker_args, auto_gate="off")
    assert card is not None and card["kind"] == RESCUE_KIND

    listed = consent_routes.consent_state()["pending"]
    assert [row["key"] for row in listed] == [card["key"]]

    status, payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 200 and payload["ok"] is True

    waiver_rows = [row for row in env_rig.ledger.entries() if row.get("verdict") == "WAIVER"]
    assert len(waiver_rows) == 1
    assert waiver_rows[0]["artifacts"] == expected_artifacts.current
    assert waiver_rows[0]["loras"] == 2
    assert waiver_rows[0]["key"] == f"audit:waiver:{RESCUE_KIND}:{combo}"

    model = _model_spec(env_rig.ckpt, loras, auto_gate="off")
    assert consent_projection.project_for_render(model) is True
    assert model.mesh.worker_args["slab_weights"] is True

    topo = topology_from_preset("uly2", 2)
    auth = gate_identity.authorize_normal_render(
        model, model.mesh.handle, gate_active=False, session_verdict=lambda _t: None,
        resolved_topology=topo, resolved_attention="TORCH_FLASH",
    )
    assert auth.residency_mode == "operator_off"
    assert auth.worker_args["slab_weights"] is True


def test_lora_stack_capacity_offer_first_use_without_pass_is_suppressed_and_not_exempt(env_rig):
    loras = ({"name": env_rig.lora_a.name, "strength": 1.0},)
    _row, exc = _synthetic_capacity_offer(env_rig.ckpt, list(loras))
    worker_args = {"slab_weights": "auto", "lora_low_rss": True}

    assert consent_observe.observe_refusal(exc, worker_args, auto_gate="first_use") is None
    assert consent_observe.observe_refusal(exc, worker_args, residency_mode="stock") is None
    assert consent_observe.observe_refusal(exc, worker_args, residency_mode="required") is None
    assert consent_pending.pending_cards() == []

    # Base checkpoint with no LoRAs retains the LoRA-free rescue offer under first_use.
    _base_row, base_exc = _synthetic_capacity_offer(env_rig.ckpt, [])
    base_card = consent_observe.observe_refusal(base_exc, worker_args, auto_gate="first_use")
    assert base_card is not None

    # Even with a stored grant, first_use without PASS never extends the no-PASS exemption to a LoRA stack.
    consent_pending.clear_all()
    off_card = consent_observe.observe_refusal(exc, worker_args, auto_gate="off")
    assert off_card is not None
    status, _payload = consent_routes.handle_action({"action": "accept", "key": off_card["key"], "id": off_card["id"]})
    assert status == 200
    model = _model_spec(env_rig.ckpt, loras, auto_gate="first_use")
    assert consent_projection.project_for_render(model) is True
    topo = topology_from_preset("uly2", 2)
    auth = gate_identity.authorize_normal_render(
        model, model.mesh.handle, gate_active=False, session_verdict=lambda _t: None,
        resolved_topology=topo, resolved_attention="TORCH_FLASH",
    )
    assert auth.residency_mode == "stock"
    assert auth.worker_args["slab_weights"] is False


def test_lora_stack_capacity_offer_first_use_exact_pass_succeeds_and_order_is_enforced(env_rig):
    loras = (
        {"name": env_rig.lora_a.name, "strength": 1.0},
        {"name": env_rig.lora_b.name, "strength": 0.5},
    )
    _row, exc = _synthetic_capacity_offer(env_rig.ckpt, list(loras))
    model = _model_spec(env_rig.ckpt, loras, auto_gate="first_use")
    topo = topology_from_preset("uly2", 2)
    slab_ctx = gate_identity.gate_capability_context(
        model, model.mesh.handle,
        effective_worker_args={"slab_weights": True, "lora_low_rss": True},
        resolved_topology=topo, resolved_attention="TORCH_FLASH",
    )
    combo, artifacts = consent_rescue.combo_identity(env_rig.ckpt.name, {}, str(env_rig.ckpt), loras)
    _combo_rev, rev_artifacts = consent_rescue.combo_identity(
        env_rig.ckpt.name, {}, str(env_rig.ckpt), tuple(reversed(loras)),
    )
    # A PASS for the reversed LoRA order does not authorize [lora_a, lora_b].
    assert env_rig.ledger.record(combo, rev_artifacts, comfy_commit(), "PASS", context=slab_ctx) is True
    assert consent_observe.observe_refusal(
        exc, model.mesh.worker_args, auto_gate="first_use", capability_context=slab_ctx,
    ) is None

    # A stock-only PASS (slab_weights=False) does not authorize slab rescue either.
    stock_ctx = {**slab_ctx, "worker_args": {"slab_weights": False, "lora_low_rss": True}}
    assert env_rig.ledger.record(combo, artifacts, comfy_commit(), "PASS", context=stock_ctx) is True
    assert consent_observe.observe_refusal(
        exc, model.mesh.worker_args, auto_gate="first_use", capability_context=slab_ctx,
    ) is None

    # An exact slab PASS for ordered [lora_a, lora_b] allows the offer, accept, projection, and authorization.
    assert env_rig.ledger.record(combo, artifacts, comfy_commit(), "PASS", context=slab_ctx) is True
    card = consent_observe.observe_refusal(
        exc, model.mesh.worker_args, auto_gate="first_use", capability_context=slab_ctx,
    )
    assert card is not None
    status, payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 200 and payload["ok"] is True

    assert consent_projection.project_for_render(model) is True
    assert model.mesh.worker_args["slab_weights"] is True
    auth = gate_identity.authorize_normal_render(
        model, model.mesh.handle, gate_active=False, session_verdict=lambda _t: None,
        resolved_topology=topo, resolved_attention="TORCH_FLASH",
    )
    assert auth.residency_mode == "required"
    assert auth.residency_grant is not None
    assert auth.worker_args["slab_weights"] is True


@pytest.mark.parametrize("verdict", ["FAIL", "RETESTING", "INCONCLUSIVE"])
def test_lora_stack_capacity_offer_suppressed_on_fail_retesting_inconclusive(env_rig, verdict):
    loras = (
        {"name": env_rig.lora_a.name, "strength": 1.0},
        {"name": env_rig.lora_b.name, "strength": 0.5},
    )
    _row, exc = _synthetic_capacity_offer(env_rig.ckpt, list(loras))
    worker_args = {"slab_weights": "auto", "lora_low_rss": True}
    scope = consent_pending.load_scope(worker_args)
    combo, artifacts = consent_rescue.combo_identity(env_rig.ckpt.name, {}, str(env_rig.ckpt), loras)
    _combo_rev, rev_artifacts = consent_rescue.combo_identity(
        env_rig.ckpt.name, {}, str(env_rig.ckpt), tuple(reversed(loras)),
    )

    # Recording the blocking verdict against the reversed LoRA order does NOT suppress [lora_a, lora_b].
    if verdict == "RETESTING":
        env_rig.ledger.begin_retest_required(combo, rev_artifacts, comfy_commit(), [scope])
    else:
        env_rig.ledger.record(combo, rev_artifacts, comfy_commit(), verdict, {"loras": 2}, context=scope)
    other_card = consent_observe.observe_refusal(exc, worker_args, auto_gate="off")
    assert other_card is not None
    consent_pending.clear_all()

    # Recording it against the exact ordered [lora_a, lora_b] artifacts suppresses the offer even with Gate off.
    if verdict == "RETESTING":
        env_rig.ledger.begin_retest_required(combo, artifacts, comfy_commit(), [scope])
    else:
        env_rig.ledger.record(combo, artifacts, comfy_commit(), verdict, {"loras": 2}, context=scope)
    assert consent_observe.observe_refusal(exc, worker_args, auto_gate="off") is None
    assert consent_pending.pending_cards() == []


def test_damaged_ledger_does_not_suppress_rescue_offer_as_no_pass(env_rig):
    loras = ({"name": env_rig.lora_a.name, "strength": 1.0},)
    _row, exc = _synthetic_capacity_offer(env_rig.ckpt, list(loras))
    Path(env_rig.ledger.path).write_text("{corrupt torn line\n", encoding="utf-8")
    # Damaged ledger is unknown, not demonstrated no-PASS, so observation does not falsely classify it as useless.
    card = consent_observe.observe_refusal(exc, {"slab_weights": "auto", "lora_low_rss": True}, auto_gate="first_use")
    assert card is not None


def test_capacity_agreement_and_pending_render_forward_residency_mode_to_observer(env_rig, monkeypatch):
    loras = ({"name": env_rig.lora_a.name, "strength": 1.0},)
    _row, exc = _synthetic_capacity_offer(env_rig.ckpt, list(loras))
    handle = _fake_handle(world=2)

    with pytest.raises(consent_descriptor.SlabResidencyRescueOffer):
        with capacity_agreement._observe_refusal(handle, residency_mode="stock"):
            raise exc
    assert consent_pending.pending_cards() == []

    with pytest.raises(consent_descriptor.SlabResidencyRescueOffer):
        with capacity_agreement._observe_refusal(handle, residency_mode="operator_off"):
            raise exc
    assert len(consent_pending.pending_cards()) == 1
    consent_pending.clear_all()

    # PendingRender.result forwards residency_mode="stock" and suppresses the useless offer.
    from dgx_monarch import mesh_setup, telemetry

    monkeypatch.setattr(mesh_setup, "release_sample", lambda _f: None)
    monkeypatch.setattr(mesh_setup, "abandon_sample", lambda _f: None)
    monkeypatch.setattr(pending, "_throw_if_comfy_interrupted", lambda: None)
    monkeypatch.setattr(telemetry.render_progress, "finish", lambda *_a: None)
    handle.collect_sample = lambda *_a, **_kw: (_ for _ in ()).throw(exc)
    pr = pending.PendingRender(
        handle, object(), types.SimpleNamespace(__exit__=lambda *_a: None),
        None, {}, 1.0, "run-residency-mode", lambda *_a: {},
        residency_mode="stock",
    )
    with pytest.raises(consent_descriptor.SlabResidencyRescueOffer):
        pr.result()
    assert consent_pending.pending_cards() == []


# ---------------------------------------------------------------------------
# 2. Per-LoRA stack file identity at registration, click, and use
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fault", ["gone", "its folder is a file now"])
@pytest.mark.parametrize("which", ["ckpt", "lora_b"])
def test_a_card_whose_file_is_gone_ends_with_the_reason_and_no_path(env_rig, tmp_path, which, fault):
    """A checkpoint and a LoRA alike: a conflict that says what to do, and no dead card to click again."""
    loras = [{"name": env_rig.lora_a.name, "strength": 1.0}, {"name": env_rig.lora_b.name, "strength": 0.5}]
    _row, exc = _synthetic_capacity_offer(env_rig.ckpt, loras)
    card = consent_observe.observe_refusal(exc, {"slab_weights": "auto", "lora_low_rss": True}, auto_gate="off")
    path = getattr(env_rig, which)
    if fault == "gone":
        path.unlink()
    else:
        path.parent.rename(tmp_path / "moved")
        path.parent.write_text("")
    status, payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 409 and "queue the render again" in payload["detail"]
    assert str(path.parent) not in payload["detail"]
    assert consent_pending.pending_cards() == [] and consent_store.read()["consents"] == {}


@pytest.mark.parametrize("mutation", ["unchanged", "equal_size_rewrite", "replace_inode"])
def test_lora_file_identity_at_registration_click_and_use(env_rig, mutation):
    loras = (
        {"name": env_rig.lora_a.name, "strength": 1.0},
        {"name": env_rig.lora_b.name, "strength": 0.5},
    )
    lora_paths = (str(env_rig.lora_a), str(env_rig.lora_b))
    _row, exc = _synthetic_capacity_offer(env_rig.ckpt, list(loras))
    card = consent_observe.observe_refusal(exc, {"slab_weights": "auto", "lora_low_rss": True}, auto_gate="off")
    assert card is not None

    # Click stage: mutate lora_b before accepting.
    if mutation == "equal_size_rewrite":
        _equal_size_rewrite(env_rig.lora_b, 0x5A)
        status, payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
        assert status == 409 and payload["ok"] is False
        assert "missing, changed or on a disk mounted again" in payload["detail"]
        assert consent_store.read()["consents"] == {}
        return
    if mutation == "replace_inode":
        _replace_inode_same_size(env_rig.lora_b)
        status, payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
        assert status == 409 and payload["ok"] is False
        assert consent_store.read()["consents"] == {}
        return

    # Unchanged control succeeds at click, persists lora_paths & lora_identities, and resolves at use.
    status, payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 200 and payload["ok"] is True
    active = consent_store.list_active()
    assert len(active) == 1 and active[0]["stale"] is False

    ctx = consent_rescue.memo_context(env_rig.ckpt.name, {}, loras)
    assert consent_store.lookup(RESCUE_KIND, str(env_rig.ckpt), ctx, lora_paths=lora_paths) is not None
    # Reordered stack does NOT match the stored grant.
    assert consent_store.lookup(RESCUE_KIND, str(env_rig.ckpt), ctx, lora_paths=tuple(reversed(lora_paths))) is None
    assert consent_rescue.live_grant(
        path=str(env_rig.ckpt), unet_name=env_rig.ckpt.name, options={}, loras=loras,
    ) is not None

    # Now mutate lora_b AFTER accept (use stage) with equal-size rewrite.
    _equal_size_rewrite(env_rig.lora_b, 0xA5)
    assert consent_store.lookup(RESCUE_KIND, str(env_rig.ckpt), ctx, lora_paths=lora_paths) is None
    assert consent_store.list_active()[0]["stale"] is True
    assert consent_rescue.live_grant(
        path=str(env_rig.ckpt), unet_name=env_rig.ckpt.name, options={}, loras=loras,
    ) is None


def test_lora_identity_change_during_registration_or_locked_grant_fails_closed(env_rig, monkeypatch):
    loras = ({"name": env_rig.lora_a.name, "strength": 1.0},)
    lora_paths = (str(env_rig.lora_a),)
    combo, artifacts = consent_rescue.combo_identity(env_rig.ckpt.name, {}, str(env_rig.ckpt), loras)
    ctx = consent_rescue.memo_context(env_rig.ckpt.name, {}, loras)
    stale_id = consent_store.file_identity(str(env_rig.lora_a))
    _equal_size_rewrite(env_rig.lora_a, 0x33)

    # Registration rejects stale pre-captured lora_identities.
    desc = consent_pending.ConsentDescriptor(
        kind=RESCUE_KIND, path=str(env_rig.ckpt), memo_context=ctx, combo_key=combo,
        artifacts=artifacts.current, artifacts_legacy=artifacts.legacy,
        artifacts_legacy_complete=artifacts.legacy_complete,
        loras=1, lora_paths=lora_paths, lora_identities=(stale_id,),
    )
    assert consent_pending.register_pending(desc) is None

    # Re-register on current identity, then mutate during audit before locked consent_store.grant commits.
    fresh_id = consent_store.file_identity(str(env_rig.lora_a))
    card = consent_pending.register_pending(consent_pending.ConsentDescriptor(
        kind=RESCUE_KIND, path=str(env_rig.ckpt), memo_context=ctx, combo_key=combo,
        artifacts=artifacts.current, artifacts_legacy=artifacts.legacy,
        artifacts_legacy_complete=artifacts.legacy_complete,
        loras=1, lora_paths=lora_paths, lora_identities=(fresh_id,),
    ))
    assert card is not None
    orig_record_waiver = consent_routes.record_waiver

    def mutate_during_audit(**kwargs):
        res = orig_record_waiver(**kwargs)
        _replace_inode_same_size(env_rig.lora_a)
        return res

    monkeypatch.setattr(consent_routes, "record_waiver", mutate_during_audit)
    status, payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 409 and payload["ok"] is False
    assert consent_store.read()["consents"] == {}


def test_lora_identity_invalidates_class_k_waivers_and_headless_memos(env_rig):
    loras = ({"name": env_rig.lora_a.name, "strength": 1.0},)
    lora_paths = (str(env_rig.lora_a),)
    combo, artifacts = consent_rescue.combo_identity(env_rig.ckpt.name, {}, str(env_rig.ckpt), loras)
    topo = topology_from_preset("ring2", 2)
    ctx = accuracy_waiver.waiver_context(combo_key=combo, topology=consent_waiver.topology_wire(topo), world=2)
    card = consent_pending.register_pending(consent_pending.ConsentDescriptor(
        kind=RING_KIND, path=str(env_rig.ckpt), memo_context=ctx, combo_key=combo,
        artifacts=artifacts.current, unet_name=env_rig.ckpt.name,
        target_guard="ring_pad:minimax_h3", loras=1, lora_paths=lora_paths,
    ))
    assert card is not None
    status, _ = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 200

    model = _model_spec(env_rig.ckpt, loras, topology_preset="ring2", world=2)
    req: dict[str, object] = {}
    assert h3_ring_pad.guard_waived_for(model, topo, 2) is True
    assert consent_waiver.stamp_request(req, model, topo, 2, "run-lora-ok") == 1
    consent_waiver.retire_audit("run-lora-ok")

    # Headless memo binds per-LoRA identity too.
    rescue_ctx = consent_rescue.memo_context(env_rig.ckpt.name, {}, loras)
    hm1 = consent_store.headless_memo(
        RESCUE_KIND, str(env_rig.ckpt), rescue_ctx, source="env",
        target_guard="stock_load_preflight", waiver_class="C", reason="r", lora_paths=lora_paths,
    )
    hm1_again = consent_store.headless_memo(
        RESCUE_KIND, str(env_rig.ckpt), rescue_ctx, source="env",
        target_guard="stock_load_preflight", waiver_class="C", reason="r", lora_paths=lora_paths,
    )
    assert hm1.id == hm1_again.id

    _equal_size_rewrite(env_rig.lora_a, 0x77)
    assert h3_ring_pad.guard_waived_for(model, topo, 2) is False
    req2: dict[str, object] = {}
    assert consent_waiver.stamp_request(req2, model, topo, 2, "run-lora-stale") == 0
    assert accuracy_waiver.REQUEST_KEY not in req2

    hm2 = consent_store.headless_memo(
        RESCUE_KIND, str(env_rig.ckpt), rescue_ctx, source="env",
        target_guard="stock_load_preflight", waiver_class="C", reason="r", lora_paths=lora_paths,
    )
    assert hm2.id != hm1.id


def test_consent_record_rejects_mismatched_lora_identity_counts(env_rig):
    combo, artifacts = consent_rescue.combo_identity(env_rig.ckpt.name, {}, str(env_rig.ckpt), ())
    ctx = consent_rescue.memo_context(env_rig.ckpt.name, {}, ())
    ident = consent_store.file_identity(str(env_rig.ckpt))
    key = consent_store.identity_key(RESCUE_KIND, ident, ctx)
    base = consent_record.ConsentRecord(
        id="a" * 32, kind=RESCUE_KIND, target_guard="stock_load_preflight",
        waiver_class="C", artifact=env_rig.ckpt.name, path=str(env_rig.ckpt),
        file_identity=ident, memo_context=ctx, granted_at="2026-12-18 00:00:00",
        granted_epoch=1.0, consent_source="panel", reason="r", ledger_key="audit:waiver:rescue-slab:x",
        combo_key=combo, artifacts=artifacts.current, artifacts_legacy=artifacts.legacy,
        artifacts_legacy_complete=artifacts.legacy_complete, unet_name=env_rig.ckpt.name,
        loras=1,
    )
    # loras=1 with empty lora_paths/lora_identities is rejected by _bound.
    assert consent_store._bound(key, base.as_json()) is None
    # loras=0 with stray lora_paths/lora_identities is also rejected by _bound.
    stray = base.as_json()
    stray["loras"] = 0
    stray["lora_paths"] = [str(env_rig.lora_a)]
    stray["lora_identities"] = [consent_store.file_identity(str(env_rig.lora_a))]
    assert consent_store._bound(key, stray) is None


# ---------------------------------------------------------------------------
# 3. Exact unrounded kernel-scoped waivers, preflight, Worker checks, and twins
# ---------------------------------------------------------------------------


def test_exact_unrounded_kernel_scopes_never_collapse_on_display_rounding():
    # Display :g formatting rounds both 0.7 and 0.7000001 to "0.7", but scope tokens stay distinct.
    p1 = attention_pins.block_pin(sol(0.7))
    p2 = attention_pins.block_pin(sol(0.7000001))
    assert p1 is not None and p2 is not None
    assert p1.label == p2.label == "comfy_kitchen_sol tau=0.7"
    assert (p1.scope_token, p2.scope_token) == (
        "pin:comfy_kitchen_sol:tau=0.7",
        "pin:comfy_kitchen_sol:tau=0.7000001",
    )
    assert p1.scope_token != p2.scope_token

    # Spark ratios that round identically under round(ratio*100, 6) stay distinct in scope_token.
    m1 = Attention(
        {"attention": attention_pins.SPARK, "keep_percent": 30},
        functools.partial(attention_comfy_kitchen_sol, spark_topk_ratio=0.3),
    )
    m2 = Attention(
        {"attention": attention_pins.SPARK, "keep_percent": 30},
        functools.partial(attention_comfy_kitchen_sol, spark_topk_ratio=0.300000001),
    )
    sp1 = attention_pins.block_pin(m1)
    sp2 = attention_pins.block_pin(m2)
    assert sp1 is not None and sp2 is not None
    assert sp1.label == sp2.label == "comfy_kitchen_spark keep=30%"
    assert (sp1.scope_token, sp2.scope_token) == (
        "pin:comfy_kitchen_spark:keep_ratio=0.3",
        "pin:comfy_kitchen_spark:keep_ratio=0.300000001",
    )
    assert sp1.scope_token != sp2.scope_token

    # Widget Sol, pinned Sol, pinned INT8, and mixed pins are all distinct scopes.
    w_sol = attention_pin_scope.widget_sol_scope("SOL_ATTN_TAU0.7")
    s_sol = attention_pins.summarize([make_patcher([Block(sol(0.7))])], sequence_parallel=False)
    s_int8 = attention_pins.summarize([make_patcher([Block(int8())])], sequence_parallel=False)
    s_mixed = attention_pins.summarize([make_patcher([Block(sol(0.7), int8())])], sequence_parallel=False)
    assert s_sol is not None and s_int8 is not None and s_mixed is not None
    tokens = {w_sol, s_sol.approximate_scope(), s_int8.approximate_scope(), s_mixed.approximate_scope()}
    assert tokens == {
        "widget:sol_attn:tau=0.7",
        "pin:comfy_kitchen_sol:tau=0.7",
        "pin:comfy_kitchen_int8",
        "pin:comfy_kitchen_int8+pin:comfy_kitchen_sol:tau=0.7",
    }


def test_old_unscoped_sol_grants_are_rejected_in_store_wire_and_worker(env_rig):
    combo, artifacts = consent_rescue.combo_identity(env_rig.ckpt.name, {}, str(env_rig.ckpt), ())
    ident = consent_store.file_identity(str(env_rig.ckpt))
    old_ctx = {"combo_key": combo, "topology": "uly2", "world": "2"}
    old_key = consent_store.identity_key(SOL_KIND, ident, old_ctx)

    # Persist an old-format 3-field memo directly on disk.
    raw_memo = {
        "schema": consent_store.SCHEMA,
        "auto_rescue": False,
        "auto_clear": False,
        "consents": {
            old_key: {
                "id": "e" * 32,
                "grant_revision": "legacy-v0",
                "kind": SOL_KIND,
                "target_guard": "sol_attn:minimax_h3",
                "waiver_class": "K",
                "artifact": env_rig.ckpt.name,
                "path": str(env_rig.ckpt),
                "file_identity": ident,
                "memo_context": old_ctx,
                "granted_at": "2026-08-15 00:00:00",
                "granted_epoch": 1.0,
                "consent_source": "panel",
                "reason": "old unscoped grant",
                "ledger_key": f"audit:waiver:{SOL_KIND}:{combo}",
                "combo_key": combo,
                "artifacts": artifacts.current,
                "unet_name": env_rig.ckpt.name,
                "loras": 0,
            },
        },
    }
    Path(consent_store.MEMO_PATH).write_text(json.dumps(raw_memo), encoding="utf-8")

    # Store rejects old unscoped sol-attn memos in _bound, list_active, and lookup.
    assert consent_store._bound(old_key, raw_memo["consents"][old_key]) is None
    assert consent_store.list_active() == []
    assert consent_store.lookup(
        SOL_KIND, str(env_rig.ckpt), {**old_ctx, "kernel": "widget:sol_attn:tau=0.7"},
    ) is None

    # Wire parser and Worker activate reject unscoped sol-attn wire stamps.
    unscoped_wire = {"id": "e" * 32, "kind": SOL_KIND, "consent_source": "panel"}
    assert consent_pending.grant_from_wire(unscoped_wire) is None
    assert accuracy_waiver.activate({"_dgxm_render_id": "r-old", accuracy_waiver.REQUEST_KEY: {SOL_KIND: unscoped_wire}}) == 0
    assert accuracy_waiver.granted("sol_attn:minimax_h3", kernel="widget:sol_attn:tau=0.7") is None
    assert accuracy_waiver.granted("sol_attn:checkpoint_pin", kernel="pin:comfy_kitchen_sol:tau=0.7") is None

    # Scoped grant for tau=0.6 does not cover tau=0.7, pinned Sol, INT8, or mixed pins.
    scoped_wire = {
        "id": "e" * 32, "kind": SOL_KIND, "consent_source": "panel",
        "kernel": "widget:sol_attn:tau=0.6",
    }
    assert accuracy_waiver.activate({"_dgxm_render_id": "r-6", accuracy_waiver.REQUEST_KEY: {SOL_KIND: scoped_wire}}) == 1
    accuracy_waiver.bind_model(env_rig.ckpt.name, {}, [], ULY2, 2, dispatch=True)
    sol_attention._assert_waived("minimax_h3", 0.6)
    with pytest.raises(UnsupportedModelError):
        sol_attention._assert_waived("minimax_h3", 0.7)
    s_sol = attention_pins.summarize([make_patcher([Block(sol(0.6))])], sequence_parallel=False)
    with pytest.raises(UnsupportedModelError):
        attention_pins.assert_waived(s_sol, CFG2)

    # Scoped grant for pin:comfy_kitchen_sol:tau=0.7 does not cover tau=0.7000001, int8, or mixed sol+int8.
    pin_wire = {
        "id": "f" * 32, "kind": SOL_KIND, "consent_source": "panel",
        "kernel": "pin:comfy_kitchen_sol:tau=0.7",
    }
    assert accuracy_waiver.activate({"_dgxm_render_id": "r-p", accuracy_waiver.REQUEST_KEY: {SOL_KIND: pin_wire}}) == 1
    accuracy_waiver.bind_model(env_rig.ckpt.name, {}, [], CFG2, 2, dispatch=True)
    attention_pins.assert_waived(
        attention_pins.summarize([make_patcher([Block(sol(0.7))])], sequence_parallel=False), CFG2,
    )
    for other_blocks in ([Block(sol(0.7000001))], [Block(int8())], [Block(sol(0.7), int8())]):
        with pytest.raises(UnsupportedModelError):
            attention_pins.assert_waived(
                attention_pins.summarize([make_patcher(other_blocks)], sequence_parallel=False), CFG2,
            )


def test_driver_preflight_refuses_uncovered_widget_sol_and_pins_before_setup_or_load(env_rig, monkeypatch):
    # 1. Widget Sol on H3 (uly2): refuses before setup/load, raises card with exact kernel, passes once accepted.
    monkeypatch.setattr(attention_waiver_preflight, "_sniff_family", lambda _m: "minimax_h3")
    model_sol = _model_spec(env_rig.ckpt, (), topology_preset="uly2", attention="SOL_ATTN_TAU0.7", world=2)
    topo_uly2 = topology_from_preset("uly2", 2)

    with pytest.raises(UnsupportedModelError) as raised:
        attention_waiver_preflight.preflight_attention_waivers(model_sol, {}, topo_uly2, "SOL_ATTN_TAU0.7", 2)
    tag = parse_leading_refusal_tag(str(raised.value))
    assert tag is not None and tag.refusal_class is RefusalClass.KNOWN_WRONG and tag.guard == "sol_attn:minimax_h3"
    desc = consent_descriptor.parse(str(raised.value))
    assert desc is not None and desc.memo_context["kernel"] == "widget:sol_attn:tau=0.7"
    cards = consent_pending.pending_cards()
    assert len(cards) == 1
    status, _ = consent_routes.handle_action({"action": "accept", "key": cards[0]["key"], "id": cards[0]["id"]})
    assert status == 200

    # Accepted tau=0.7 passes tau=0.7 preflight, but tau=1.0 still refuses.
    attention_waiver_preflight.preflight_attention_waivers(model_sol, {}, topo_uly2, "SOL_ATTN_TAU0.7", 2)
    with pytest.raises(UnsupportedModelError):
        attention_waiver_preflight.preflight_attention_waivers(model_sol, {}, topo_uly2, "SOL_ATTN_TAU1.0", 2)
    consent_pending.clear_all()

    # 2. Pinned checkpoint (mixed Sol + INT8 on cfg2): refuses before load, passes after exact mixed accept.
    pinned_ckpt = env_rig.diff_dir / "pinned_mixed.safetensors"
    _write_safetensors(pinned_ckpt, {
        "blocks.0.w": _dummy_weight(5),
        "blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_sol", "tau": 0.7}),
        "blocks.1.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_int8"}),
    })
    model_pin = _model_spec(pinned_ckpt, (), topology_preset="cfg2", world=2)
    topo_cfg2 = topology_from_preset("cfg2", 2)
    with pytest.raises(UnsupportedModelError) as pin_raised:
        attention_waiver_preflight.preflight_attention_waivers(model_pin, {}, topo_cfg2, "TORCH_FLASH", 2)
    pin_desc = consent_descriptor.parse(str(pin_raised.value))
    assert pin_desc is not None
    assert pin_desc.memo_context["kernel"] == "pin:comfy_kitchen_int8+pin:comfy_kitchen_sol:tau=0.7"
    pin_cards = consent_pending.pending_cards()
    assert len(pin_cards) == 1
    status, _ = consent_routes.handle_action({"action": "accept", "key": pin_cards[0]["key"], "id": pin_cards[0]["id"]})
    assert status == 200
    attention_waiver_preflight.preflight_attention_waivers(model_pin, {}, topo_cfg2, "TORCH_FLASH", 2)

    # Sequence parallelism drops pins and passes without refusing.
    attention_waiver_preflight.preflight_attention_waivers(model_pin, {}, topo_uly2, "TORCH_FLASH", 2)
    # World 1 checkpoint-only pins run as stock without refusing.
    model_alone = _model_spec(pinned_ckpt, (), topology_preset="single", world=1)
    attention_waiver_preflight.preflight_attention_waivers(
        model_alone, {}, topology_from_preset("single", 1), "TORCH_FLASH", 1,
    )

    # 3. Spark pin refuses before load with NO card (even on world=1 when introduced by a LoRA).
    consent_pending.clear_all()
    spark_lora = env_rig.lora_dir / "spark_lora.safetensors"
    _write_safetensors(spark_lora, {
        "diffusion_model.blocks.0.self_attn.comfy_attention.config": _pin_entry(
            {"attention": attention_pins.SPARK, "keep_percent": 30},
        ),
    })
    model_spark = _model_spec(
        env_rig.ckpt, ({"name": spark_lora.name, "strength": 1.0},), topology_preset="single", world=1,
    )
    with pytest.raises(UnsupportedModelError) as spark_raised:
        attention_waiver_preflight.preflight_attention_waivers(
            model_spark, {}, topology_from_preset("single", 1), "TORCH_FLASH", 1,
        )
    assert consent_descriptor.parse(str(spark_raised.value)) is None
    assert "cannot be waived yet" in str(spark_raised.value)
    assert consent_pending.pending_cards() == []


INT8 = {"attention": "comfy_kitchen_int8"}
PIN_KEY = "blocks.0.self_attn.comfy_attention.config"
# One tensor of each key set on which ComfyUI's convert_lora prefixes every key of a file.
CONTROL_FORMATS = {
    "bfl": ("img_in.lora_A.weight", "single_blocks.0.norm.key_norm.scale"),
    "moss": ("video_embedder.weight", "layers.0.proj.q.lora_A.weight"),
    "uso": ("single_blocks.37.processor.qkv_lora.up.weight", "double_blocks.18.processor.qkv_lora2.up.weight"),
}


def _stacked_lora(env_rig, tensors, *, preset="cfg2", world=2):
    lora = env_rig.lora_dir / "stacked_pin.safetensors"
    _write_safetensors(lora, tensors)
    model = _model_spec(env_rig.ckpt, ({"name": lora.name, "strength": 1.0},), topology_preset=preset, world=world)
    return lora, model, topology_from_preset(preset, world)


@pytest.mark.parametrize("config", [INT8, {"attention": attention_pins.SPARK, "keep_percent": 30}])
@pytest.mark.parametrize("preset,world", [("cfg2", 2), ("dp2", 2), ("single", 1)])
@pytest.mark.parametrize("prefix", ["", "model.diffusion_model.", "transformer.", "diffusion_model.diffusion_model."])
def test_a_lora_pin_key_comfyui_skips_asks_for_nothing(env_rig, prefix, preset, world, config):
    """ComfyUI takes a LoRA's config key as written and skips one that names no module."""
    lora, model, topo = _stacked_lora(env_rig, {prefix + PIN_KEY: _pin_entry(config)}, preset=preset, world=world)
    attention_waiver_preflight.preflight_attention_waivers(model, {}, topo, "TORCH_FLASH", world)
    assert consent_pending.pending_cards() == []
    assert attention_pin_scope.predict_request_pin_scopes(model, {}, topo, world) == []
    bare = _model_spec(env_rig.ckpt, (), topology_preset=preset, world=world)
    assert not attention_pin_scope.loader_defers_for_waiver_preflight(bare, topo, world, lora_names=(lora.name,))
    assert not graph_twins._loras_pin((lora.name,))


def test_a_lora_pin_key_comfyui_stages_still_asks(env_rig):
    lora, model, topo = _stacked_lora(env_rig, {"diffusion_model." + PIN_KEY: _pin_entry(INT8)})
    with pytest.raises(UnsupportedModelError) as raised:
        attention_waiver_preflight.preflight_attention_waivers(model, {}, topo, "TORCH_FLASH", 2)
    card = consent_descriptor.parse(str(raised.value))
    assert card is not None and card.memo_context["kernel"] == "pin:comfy_kitchen_int8"
    bare = _model_spec(env_rig.ckpt, (), topology_preset="cfg2", world=2)
    assert attention_pin_scope.loader_defers_for_waiver_preflight(bare, topo, 2, lora_names=(lora.name,))
    assert graph_twins._loras_pin((lora.name,))


@pytest.mark.parametrize("suffix", [".pt", ".ckpt", ".bin"])
def test_a_lora_without_a_safetensors_header_is_judged_alike_by_the_loader_and_the_prediction(env_rig, suffix):
    """ComfyUI lists such LoRAs too. Neither can read a pin there, so the load is not put off for one."""
    lora = env_rig.lora_dir / f"older{suffix}"
    lora.write_bytes(b"a pickle, not a header")
    model = _model_spec(env_rig.ckpt, ({"name": lora.name, "strength": 1.0},), topology_preset="cfg2", world=2)
    topo = topology_from_preset("cfg2", 2)
    assert attention_pin_scope.predict_request_pin_scopes(model, {}, topo, 2) == []
    bare = _model_spec(env_rig.ckpt, (), topology_preset="cfg2", world=2)
    assert not attention_pin_scope.loader_defers_for_waiver_preflight(bare, topo, 2, lora_names=(lora.name,))
    assert not graph_twins._loras_pin((lora.name,))
    damaged = env_rig.lora_dir / "damaged.safetensors"
    damaged.write_bytes(b"no header either")
    assert attention_pin_scope.loader_defers_for_waiver_preflight(bare, topo, 2, lora_names=(damaged.name,))


@pytest.mark.parametrize("keys", CONTROL_FORMATS.values(), ids=CONTROL_FORMATS)
def test_in_a_control_lora_the_bare_pin_key_is_the_one_that_asks(env_rig, keys):
    """convert_lora puts ``diffusion_model.`` before every key there, one that has it already included."""
    weights = {key: _dummy_weight(i) for i, key in enumerate(keys, start=1)}
    _lora, model, topo = _stacked_lora(env_rig, {**weights, PIN_KEY: _pin_entry(INT8)})
    with pytest.raises(UnsupportedModelError, match="comfy_kitchen_int8"):
        attention_waiver_preflight.preflight_attention_waivers(model, {}, topo, "TORCH_FLASH", 2)
    _stacked_lora(env_rig, {**weights, "diffusion_model." + PIN_KEY: _pin_entry(INT8)})
    attention_waiver_preflight.preflight_attention_waivers(model, {}, topo, "TORCH_FLASH", 2)


def test_a_skipped_lora_key_leaves_the_checkpoints_own_pin_alone(env_rig):
    """One GPU runs the checkpoint's pins as stock does; a pair asks for those pins and no other."""
    pinned = env_rig.diff_dir / "pinned_beside_skipped_key.safetensors"
    _write_safetensors(pinned, {"blocks.0.w": _dummy_weight(3), PIN_KEY: _pin_entry(INT8)})
    lora = env_rig.lora_dir / "skipped_keys.safetensors"
    _write_safetensors(lora, {
        PIN_KEY: _pin_entry({"attention": "comfy_kitchen_sol", "tau": 0.6}),
        "blocks.1.self_attn.comfy_attention.config": ("U8", [4], b"{bad"),
    })
    stack = ({"name": lora.name, "strength": 1.0},)
    alone = _model_spec(pinned, stack, topology_preset="single", world=1)
    attention_waiver_preflight.preflight_attention_waivers(
        alone, {}, topology_from_preset("single", 1), "TORCH_FLASH", 1)
    pair = _model_spec(pinned, stack, topology_preset="cfg2", world=2)
    entries = attention_pin_scope.predict_request_pin_scopes(pair, {}, topology_from_preset("cfg2", 2), 2)
    assert [(e.summary.approximate_scope(), e.summary.checkpoint_only) for e in entries] == [
        ("pin:comfy_kitchen_int8", True)]


def test_both_pin_refusals_say_the_grant_covers_the_exact_kernels(env_rig):
    pinned = env_rig.diff_dir / "pinned_for_text.safetensors"
    _write_safetensors(pinned, {"blocks.0.w": _dummy_weight(4), PIN_KEY: _pin_entry(INT8)})
    model = _model_spec(pinned, (), topology_preset="cfg2", world=2)
    with pytest.raises(UnsupportedModelError) as driver:
        attention_waiver_preflight.preflight_attention_waivers(
            model, {}, topology_from_preset("cfg2", 2), "TORCH_FLASH", 2)
    with pytest.raises(UnsupportedModelError) as worker:
        attention_pins.assert_waived(
            attention_pins.summarize([make_patcher([Block(int8())])], sequence_parallel=False), CFG2)
    for raised in (driver, worker):
        assert ("covers this checkpoint with its LoRA stack, this topology and world, and exactly "
                "these kernels with their parameters") in str(raised.value)


def test_render_submit_sigma_load_and_eager_loader_avoid_loading_uncovered_requests(env_rig, monkeypatch):
    pinned_ckpt = env_rig.diff_dir / "pinned_sol.safetensors"
    _write_safetensors(pinned_ckpt, {
        "blocks.0.w": _dummy_weight(9),
        "blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_sol", "tau": 0.6}),
    })
    # 1. Explicit loader defers eager load for pinned checkpoint and for unpinned checkpoint with pinning LoRA.
    calls: list[object] = []
    setups: list[object] = []
    handle = _fake_handle(world=2)
    handle.call_all = lambda *a, **kw: calls.append(a)
    monkeypatch.setattr(loader_preflight, "preflight_loader_footprint", lambda *_a, **_kw: None)
    monkeypatch.setattr(loaders, "ensure_live", lambda *_a, **_kw: handle)
    monkeypatch.setattr("dgx_monarch.nodes.abandoned_heal.heal_before_eager_setup", lambda h, **_kw: h)
    monkeypatch.setattr("dgx_monarch.mesh_setup.ensure_request_setup", lambda *a, **kw: setups.append(a) or object())
    monkeypatch.setattr("dgx_monarch.nodes.loader_gate_defer.ceremony_drops_load", lambda *_a, **_kw: False)

    mesh_cfg2 = MeshSpec(handle=handle, topology_preset="cfg2", attention="TORCH_FLASH", sync_ulysses=True)
    loaders.DGXMonarchUNETLoader().load(mesh_cfg2, pinned_ckpt.name)
    assert calls == [] and setups == []

    # Unpinned checkpoint paired with a pinning LoRA in the prompt also defers without setup.
    pin_lora = env_rig.lora_dir / "pin_int8_lora.safetensors"
    _write_safetensors(pin_lora, {
        "diffusion_model.blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_int8"}),
    })
    prompt_with_lora = {
        "1": {"class_type": "DGXMonarchLoraLoader", "inputs": {"lora_name": pin_lora.name, "strength_model": 1.0}},
        "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    }
    loaders.DGXMonarchUNETLoader().load(mesh_cfg2, env_rig.ckpt.name, prompt=prompt_with_lora)
    assert calls == [] and setups == []

    # Even with an accepted capacity rescue grant, the explicit loader still defers without setup or load.
    combo_pin, art_pin = consent_rescue.combo_identity(pinned_ckpt.name, {}, str(pinned_ckpt), ())
    ctx_pin = consent_rescue.memo_context(pinned_ckpt.name, {}, ())
    rescue_card = consent_pending.register_pending(consent_pending.ConsentDescriptor(
        kind=RESCUE_KIND, path=str(pinned_ckpt), memo_context=ctx_pin, combo_key=combo_pin,
        artifacts=art_pin.current, artifacts_legacy=art_pin.legacy,
        artifacts_legacy_complete=art_pin.legacy_complete,
        unet_name=pinned_ckpt.name, target_guard="stock_load_preflight", loras=0,
    ))
    assert rescue_card is not None
    r_status, r_payload = consent_routes.handle_action(
        {"action": "accept", "key": rescue_card["key"], "id": rescue_card["id"]},
    )
    assert r_status == 200, r_payload
    mesh_rescue = MeshSpec(handle=handle, topology_preset="cfg2", attention="TORCH_FLASH", sync_ulysses=True)
    loaders.DGXMonarchUNETLoader().load(mesh_rescue, pinned_ckpt.name)
    assert calls == [] and setups == []

    # 2. sigma_load._authorize refuses uncovered pinned checkpoint before Worker setup or compute_sigmas.
    model_pin = _model_spec(pinned_ckpt, (), topology_preset="cfg2", world=2)
    topo_cfg2 = topology_from_preset("cfg2", 2)
    with pytest.raises(UnsupportedModelError, match=r"comfy_kitchen_sol tau=0\.6"):
        sigma_load._authorize(model_pin, model_pin.mesh.handle, topo_cfg2)

    # 3. render_submit refuses uncovered pinned checkpoint before setup or dispatch.
    setup_called: list[int] = []
    monkeypatch.setattr(render_submit.mesh_setup, "ensure_request_setup", lambda *a, **kw: setup_called.append(1))
    monkeypatch.setattr("dgx_monarch.nodes.common.ensure_live", lambda h, **_kw: h)
    monkeypatch.setattr(
        "dgx_monarch.nodes.common._resolve_topology_for_latent",
        lambda *_a, **_kw: (topo_cfg2, False, "explicit"),
    )
    with pytest.raises(UnsupportedModelError, match=r"comfy_kitchen_sol tau=0\.6"):
        render_submit.submit_render(
            model_pin,
            {"kind": "ksampler"},
            {"samples": torch.zeros(1, 4, 8, 8)},
            cfg_value=2.0,
            steps_hint=4,
        )
    assert setup_called == []


def test_dual_model_distinct_and_identical_slot_pins_bind_identity_and_audit_both(env_rig):
    cond_ckpt = env_rig.diff_dir / "ig4_cond.safetensors"
    uncond_ckpt = env_rig.diff_dir / "ig4_uncond.safetensors"
    uncond_lora = env_rig.lora_dir / "uncond_pin_lora.safetensors"
    _write_safetensors(cond_ckpt, {
        "blocks.0.w": _dummy_weight(11),
        "blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_int8"}),
    })
    _write_safetensors(uncond_ckpt, {
        "blocks.0.w": _dummy_weight(12),
    })
    _write_safetensors(uncond_lora, {
        "diffusion_model.blocks.0.self_attn.comfy_attention.config": _pin_entry(
            {"attention": "comfy_kitchen_sol", "tau": 0.7},
        ),
    })
    topo = Topology(ulysses=1, ring=1, cfg=2, dp=1, fsdp=False, world=2)
    model = _model_spec(cond_ckpt, (), topology_preset="cfg2", world=2)
    uncond_spec = {
        "unet_name": uncond_ckpt.name,
        "options": {},
        "loras": [{"name": uncond_lora.name, "strength": 1.0}],
    }
    request: dict[str, object] = {"_dgxm_render_id": "run-dm-both", "uncond_model": uncond_spec}

    # 1. First refusal asks for cond's int8 pin (bound to cond_ckpt).
    with pytest.raises(UnsupportedModelError):
        attention_waiver_preflight.preflight_attention_waivers(model, request, topo, "TORCH_FLASH", 2)
    c1 = consent_pending.pending_cards()[0]
    assert c1["artifact"] == cond_ckpt.name
    assert consent_routes.handle_action({"action": "accept", "key": c1["key"], "id": c1["id"]})[0] == 200

    # 2. With only cond waived, uncond's sol(0.7) pin refuses with a card bound to uncond_ckpt + uncond_lora.
    with pytest.raises(UnsupportedModelError, match="unconditional checkpoint"):
        attention_waiver_preflight.preflight_attention_waivers(model, request, topo, "TORCH_FLASH", 2)
    c2 = consent_pending.pending_cards()[0]
    assert c2["artifact"] == uncond_ckpt.name
    assert consent_routes.handle_action({"action": "accept", "key": c2["key"], "id": c2["id"]})[0] == 200

    # 3. With both waived, preflight passes, stamp_request carries both per-slot grants, and both ranks stamp.
    attention_waiver_preflight.preflight_attention_waivers(model, request, topo, "TORCH_FLASH", 2)
    assert consent_waiver.stamp_request(request, model, topo, 2, "run-dm-both") == 2
    assert accuracy_waiver.REQUEST_KEY in request and accuracy_waiver.EXTRA_REQUEST_KEY in request

    # Simulate rank 0 (cond slot) and rank 1 (uncond slot) activating separately and collecting stamps.
    assert accuracy_waiver.activate(request) == 2
    accuracy_waiver.bind_model(cond_ckpt.name, {}, [], CFG2, 2, dispatch=True)
    attention_pins.assert_waived(
        attention_pins.summarize([make_patcher([Block(int8())])], sequence_parallel=False),
        CFG2, slot="cond", world=2,
    )
    rank0_stamps = accuracy_waiver.stamps()

    assert accuracy_waiver.activate(request) == 2
    accuracy_waiver.bind_model(cond_ckpt.name, {}, [], CFG2, 2, dispatch=True)
    attention_pins.assert_waived(
        attention_pins.summarize([make_patcher([Block(sol(0.7))])], sequence_parallel=False),
        CFG2, pinned_by=uncond_ckpt.name, slot="uncond", card_model=uncond_spec, world=2,
    )
    rank1_stamps = accuracy_waiver.stamps()
    assert len(rank0_stamps) == 1 and len(rank1_stamps) == 1
    assert rank0_stamps[0]["consent_id"] != rank1_stamps[0]["consent_id"]

    # Folding and stamping preserve BOTH slots' output stamps and write TWO distinct WAIVER use rows.
    out: dict[str, object] = {}
    consent_waiver.stamp_result(
        out,
        [{accuracy_waiver.RESULT_KEY: rank0_stamps}, {accuracy_waiver.RESULT_KEY: rank1_stamps}],
        expected_run_id="run-dm-both",
    )
    stamped = out[consent_waiver.STAMPED_RESULT_KEY]
    assert isinstance(stamped, list) and len(stamped) == 2
    assert {e["kernel"] for e in stamped} == {"pin:comfy_kitchen_int8", "pin:comfy_kitchen_sol:tau=0.7"}
    assert {e["consent_id"] for e in stamped} == {rank0_stamps[0]["consent_id"], rank1_stamps[0]["consent_id"]}

    # Inherited provenance also retains both distinct (run_id, guard, kernel, consent_id) stamps.
    carried = consent_waiver.validate_inherited_stamps(out)
    assert len(carried) == 2 and all(e["inherited"] is True for e in carried)

    # Ledger contains one WAIVER use row for cond and one for uncond with each slot's own artifact metadata.
    ledger_path = Path(env_rig.ledger.path)
    use_rows = [
        row
        for line in ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in (json.loads(line),)
        if row.get("verdict") == "WAIVER" and row.get("action") == "use"
    ]
    assert len(use_rows) == 2
    by_unet = {row["unet_name"]: row for row in use_rows}
    assert set(by_unet) == {cond_ckpt.name, uncond_ckpt.name}
    assert by_unet[cond_ckpt.name]["loras"] == 0
    assert by_unet[uncond_ckpt.name]["loras"] == 1
    assert by_unet[uncond_ckpt.name]["file_identity"] == consent_store.file_identity(str(uncond_ckpt))

    # 4. Replacing uncond's LoRA with a new inode carrying the exact same pin invalidates ONLY uncond's waiver.
    _replace_inode_same_size(uncond_lora)
    with pytest.raises(UnsupportedModelError, match="unconditional checkpoint"):
        attention_waiver_preflight.preflight_attention_waivers(model, request, topo, "TORCH_FLASH", 2)

    # 5. Identical kernel on cond and uncond does NOT collapse into one permission on driver or Worker.
    same_uncond = env_rig.diff_dir / "ig4_uncond_same_kernel.safetensors"
    _write_safetensors(same_uncond, {
        "blocks.0.w": _dummy_weight(13),
        "blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_int8"}),
    })
    same_req: dict[str, object] = {"uncond_model": {"unet_name": same_uncond.name, "options": {}, "loras": []}}
    with pytest.raises(UnsupportedModelError, match="unconditional checkpoint"):
        attention_waiver_preflight.preflight_attention_waivers(model, same_req, topo, "TORCH_FLASH", 2)
    # Worker slot isolation: cond-only int8 grant never authorizes uncond slot.
    assert consent_waiver.stamp_request(same_req, model, topo, 2, "run-dm-same-only-cond") == 1
    assert accuracy_waiver.activate(same_req) == 1
    accuracy_waiver.bind_model(cond_ckpt.name, {}, [], CFG2, 2, dispatch=True)
    attention_pins.assert_waived(
        attention_pins.summarize([make_patcher([Block(int8())])], sequence_parallel=False),
        CFG2, slot="cond", world=2,
    )
    with pytest.raises(UnsupportedModelError):
        attention_pins.assert_waived(
            attention_pins.summarize([make_patcher([Block(int8())])], sequence_parallel=False),
            CFG2, pinned_by=same_uncond.name, slot="uncond", card_model=same_req["uncond_model"], world=2,
        )
    consent_waiver.retire_audit("run-dm-same-only-cond")


WIDGET_07 = "widget:sol_attn:tau=0.7"


def _two_h3_models(env_rig, monkeypatch):
    """A render of two H3 checkpoints on uly2 whose Init widget picks Sol-Attn; the second has a LoRA."""
    second = env_rig.diff_dir / "h3_uncond.safetensors"
    lora = env_rig.lora_dir / "h3_uncond_lora.safetensors"
    _write_safetensors(second, {"blocks.0.w": _dummy_weight(51)})
    _write_safetensors(lora, {"blocks.0.lora_A.weight": _dummy_weight(52)})
    monkeypatch.setattr(attention_waiver_preflight, "_sniff_family", lambda _m, _name=None: "minimax_h3")
    spec = {"unet_name": second.name, "options": {"weight_dtype": "default"},
            "loras": [{"name": lora.name, "strength": 1.0}]}
    request: dict[str, object] = {"_dgxm_render_id": "run-widget", "uncond_model": spec,
                                  "guider": {"kind": "dual_model", "cfg": 4.0}}
    model = _model_spec(env_rig.ckpt, (), topology_preset="uly2", attention="SOL_ATTN_TAU0.7", world=2)
    return types.SimpleNamespace(model=model, request=request, spec=spec, second=second, lora=lora,
                                 topo=topology_from_preset("uly2", 2))


def _widget_preflight(two):
    attention_waiver_preflight.preflight_attention_waivers(
        two.model, two.request, two.topo, "SOL_ATTN_TAU0.7", 2)


def _accept_the_card(artifact: str) -> str:
    """Accept the one open card; returns the id of the consent it saved."""
    before = set(consent_store.read()["consents"])
    cards = consent_pending.pending_cards()
    assert [card["artifact"] for card in cards] == [artifact]
    assert consent_routes.handle_action(
        {"action": "accept", "key": cards[0]["key"], "id": cards[0]["id"]})[0] == 200
    (saved,) = (record for key, record in consent_store.read()["consents"].items() if key not in before)
    return saved["id"]


def _runs_as(slot, spec=None):
    """A loaded diffusion model, marked as the Worker marks each model of a render."""
    patcher = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=torch.nn.Module()))
    render_models.mark(patcher, render_models.RunsAs(slot, spec, ULY2, 2))
    return patcher.model.diffusion_model


def _run_widget_sol(env_rig, request, diffusion_model) -> list[dict[str, object]]:
    accuracy_waiver.activate(request)
    accuracy_waiver.bind_model(env_rig.ckpt.name, {}, [], ULY2, 2, dispatch=True)
    with sol_attention.sol_sink_scope(1, diffusion_model):
        sol_attention._assert_waived("minimax_h3", 0.7)
    return accuracy_waiver.stamps()


def test_a_widget_kernel_asks_for_each_model_of_the_render(env_rig, monkeypatch):
    two = _two_h3_models(env_rig, monkeypatch)
    with pytest.raises(UnsupportedModelError) as first:
        _widget_preflight(two)
    assert "unconditional model" not in str(first.value)
    cond_id = _accept_the_card(env_rig.ckpt.name)

    with pytest.raises(UnsupportedModelError, match=f"asks for the unconditional model {two.second.name}") as asked:
        _widget_preflight(two)
    card = consent_descriptor.parse(str(asked.value))
    assert card.unet_name == two.second.name and card.memo_context["kernel"] == WIDGET_07
    uncond_id = _accept_the_card(two.second.name)
    assert uncond_id != cond_id

    _widget_preflight(two)
    assert consent_waiver.stamp_request(two.request, two.model, two.topo, 2, "run-widget") == 2
    results = [{accuracy_waiver.RESULT_KEY: _run_widget_sol(env_rig, two.request, loaded)}
               for loaded in (_runs_as("cond"), _runs_as("uncond", two.spec))]
    out: dict[str, object] = {}
    consent_waiver.stamp_result(out, results, expected_run_id="run-widget")
    assert {(e["slot"], e["consent_id"]) for e in out[consent_waiver.STAMPED_RESULT_KEY]} == {
        ("cond", cond_id), ("uncond", uncond_id)}
    used = [row for row in env_rig.ledger.entries() if row.get("verdict") == "WAIVER" and row.get("action") == "use"]
    assert {row["unet_name"]: row["loras"] for row in used} == {env_rig.ckpt.name: 0, two.second.name: 1}

    # Another file under the second model's LoRA name: only that model asks again.
    _replace_inode_same_size(two.lora)
    with pytest.raises(UnsupportedModelError, match="asks for the unconditional model"):
        _widget_preflight(two)


def test_a_widget_waiver_of_one_model_never_answers_for_the_other(env_rig, monkeypatch):
    two = _two_h3_models(env_rig, monkeypatch)
    with pytest.raises(UnsupportedModelError):
        _widget_preflight(two)
    _accept_the_card(env_rig.ckpt.name)
    assert consent_waiver.stamp_request(two.request, two.model, two.topo, 2, "run-widget") == 1
    assert [e["slot"] for e in _run_widget_sol(env_rig, two.request, _runs_as("cond"))] == ["cond"]

    with pytest.raises(UnsupportedModelError, match="asks for the unconditional model") as refused:
        _run_widget_sol(env_rig, two.request, _runs_as("uncond", two.spec))
    card = consent_descriptor.parse(str(refused.value))
    assert card.unet_name == two.second.name and card.lora_names == [two.lora.name]
    with pytest.raises(UnsupportedModelError):  # a model that cannot say which of the two it is
        _run_widget_sol(env_rig, two.request, torch.nn.Module())
    consent_waiver.retire_audit("run-widget")


@pytest.mark.parametrize("cfg, asks", [(1.0, False), (1.5, True), (None, True)])
def test_a_second_model_that_does_not_run_asks_for_nothing(env_rig, monkeypatch, cfg, asks):
    """ComfyUI's two-model guider leaves the second model out at CFG 1.0."""
    two = _two_h3_models(env_rig, monkeypatch)
    two.request["guider"]["cfg"] = cfg
    with pytest.raises(UnsupportedModelError):
        _widget_preflight(two)
    _accept_the_card(env_rig.ckpt.name)
    if asks:
        with pytest.raises(UnsupportedModelError, match="asks for the unconditional model"):
            _widget_preflight(two)
    else:
        _widget_preflight(two)


@pytest.mark.parametrize("cfg, asks", [(1.0, False), (1.5, True), (None, True)])
def test_a_second_model_that_does_not_run_asks_for_nothing_by_its_pins(env_rig, cfg, asks):
    pinned = env_rig.diff_dir / "pinned_second.safetensors"
    _write_safetensors(pinned, {"blocks.0.w": _dummy_weight(61), PIN_KEY: _pin_entry(INT8)})
    model = _model_spec(env_rig.ckpt, (), topology_preset="dp2", world=2)
    topo = topology_from_preset("dp2", 2)
    request = {"uncond_model": {"unet_name": pinned.name, "options": {}, "loras": []},
               "guider": {"kind": "dual_model", "cfg": cfg}}
    targets = attention_pin_scope.predicted_request_sol_targets(model, request, topo, 2)
    assert [target[:2] for target in targets] == ([("uncond", pinned.name)] if asks else [])
    if asks:
        with pytest.raises(UnsupportedModelError, match="unconditional checkpoint"):
            attention_waiver_preflight.preflight_attention_waivers(model, request, topo, "TORCH_FLASH", 2)
    else:
        attention_waiver_preflight.preflight_attention_waivers(model, request, topo, "TORCH_FLASH", 2)


def test_an_environment_grant_covers_both_models_of_a_widget_kernel(env_rig, monkeypatch):
    two = _two_h3_models(env_rig, monkeypatch)
    monkeypatch.setenv("DGXM_WAIVE_KNOWN_WRONG", "sol_attn")
    _widget_preflight(two)
    assert consent_waiver.stamp_request(two.request, two.model, two.topo, 2, "run-widget") == 2
    for slot, loaded in (("cond", _runs_as("cond")), ("uncond", _runs_as("uncond", two.spec))):
        assert [e["slot"] for e in _run_widget_sol(env_rig, two.request, loaded)] == [slot]
    consent_waiver.retire_audit("run-widget")


def test_graph_twins_distinguishes_approximate_exact_and_unreadable_pins(env_rig, monkeypatch):
    approx_file = env_rig.diff_dir / "twin_approx.safetensors"
    unknown_only = env_rig.diff_dir / "twin_unknown.safetensors"
    corrupt_pin = env_rig.diff_dir / "twin_corrupt.safetensors"
    _write_safetensors(approx_file, {
        "blocks.0.w": _dummy_weight(1),
        "blocks.0.attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_int8"}),
    })
    _write_safetensors(unknown_only, {
        "blocks.0.w": _dummy_weight(1),
        "blocks.0.attn.comfy_attention.config": _pin_entry({"attention": "not_a_known_kernel"}),
    })
    _write_safetensors(corrupt_pin, {
        "blocks.0.w": _dummy_weight(1),
        "blocks.0.attn.comfy_attention.config": ("U8", [4], b"{bad"),
    })

    assert graph_twins._pins_attention(str(approx_file)) is True
    assert graph_twins._pins_attention(str(unknown_only)) is False
    assert graph_twins._pins_attention(str(corrupt_pin)) is True

    # If a kernel is explicitly classified exact, graph_twins no longer treats it as approximate.
    monkeypatch.setattr(attention_pins, "EXACT_KERNELS", frozenset({"comfy_kitchen_int8"}))
    assert graph_twins._pins_attention(str(approx_file)) is False


def test_stale_lora_projection_is_withdrawn_before_authorization_in_off_and_first_use(env_rig):
    """Rewriting, reordering, or swapping LoRAs withdraws projected slab_weights before authorization."""
    loras_ab = (
        {"name": env_rig.lora_a.name, "strength": 1.0},
        {"name": env_rig.lora_b.name, "strength": 0.5},
    )
    loras_ba = (
        {"name": env_rig.lora_b.name, "strength": 0.5},
        {"name": env_rig.lora_a.name, "strength": 1.0},
    )
    lora_paths = (str(env_rig.lora_a), str(env_rig.lora_b))
    combo, artifacts = consent_rescue.combo_identity(env_rig.ckpt.name, {}, str(env_rig.ckpt), loras_ab)
    ctx = consent_rescue.memo_context(env_rig.ckpt.name, {}, loras_ab)
    card = consent_pending.register_pending(consent_pending.ConsentDescriptor(
        kind=RESCUE_KIND, path=str(env_rig.ckpt), memo_context=ctx, combo_key=combo,
        artifacts=artifacts.current, artifacts_legacy=artifacts.legacy,
        artifacts_legacy_complete=artifacts.legacy_complete,
        unet_name=env_rig.ckpt.name, target_guard="stock_load_preflight",
        loras=2, lora_paths=lora_paths,
    ))
    assert card is not None
    c_status, c_payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
    assert c_status == 200, c_payload

    topo = topology_from_preset("uly2", 2)
    for auto_gate in ("off", "first_use"):
        mesh = MeshSpec(
            handle=_fake_handle(world=2), topology_preset="uly2", attention="TORCH_FLASH",
            sync_ulysses=True, worker_args={}, auto_gate=auto_gate,
        )
        model_ab = ModelSpec(mesh=mesh, unet_name=env_rig.ckpt.name, loras=loras_ab)
        assert consent_projection.project_for_render(model_ab) is True
        assert mesh.worker_args.get("slab_weights") is True

        # Reordering LoRAs on the reused mesh withdraws slab_weights before authorization.
        model_ba = ModelSpec(mesh=mesh, unet_name=env_rig.ckpt.name, loras=loras_ba)
        auth_ba = gate_identity.authorize_normal_render(
            model_ba, mesh.handle, gate_active=False, session_verdict=lambda _t: None,
            resolved_topology=topo, resolved_attention="TORCH_FLASH",
        )
        assert "slab_weights" not in mesh.worker_args
        assert auth_ba.worker_args.get("slab_weights") is not True

        # Re-project on valid stack, then rewrite lora_b in place: both project_for_render and
        # direct authorize_normal_render withdraw the stale projection.
        if auto_gate == "first_use":
            assert consent_projection.project_for_render(model_ab) is True
            assert mesh.worker_args.get("slab_weights") is True
            _equal_size_rewrite(env_rig.lora_b, 0x4E)
            auth_rewritten = gate_identity.authorize_normal_render(
                model_ab, mesh.handle, gate_active=False, session_verdict=lambda _t: None,
                resolved_topology=topo, resolved_attention="TORCH_FLASH",
            )
            assert "slab_weights" not in mesh.worker_args
            assert auth_rewritten.worker_args.get("slab_weights") is not True


def test_auto_gate_pipeline_and_fleet_refuse_uncovered_pins_before_setup_or_load(env_rig, monkeypatch):
    """Automatic Gate, RenderPipeline, and Fleet refuse uncovered pins before setup or loading."""
    from dgx_monarch.nodes import common as common_mod
    from dgx_monarch.nodes import fleet as fleet_mod

    pinned_ckpt = env_rig.diff_dir / "pinned_pre_gate.safetensors"
    _write_safetensors(pinned_ckpt, {
        "blocks.0.w": _dummy_weight(21),
        "blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_sol", "tau": 0.7}),
    })
    topo_cfg2 = topology_from_preset("cfg2", 2)
    model_pin = _model_spec(pinned_ckpt, (), topology_preset="cfg2", world=2, auto_gate="first_use")
    latent = {"samples": torch.zeros(1, 4, 8, 8)}

    gate_calls: list[int] = []
    submit_calls: list[int] = []
    monkeypatch.setattr(common_mod, "_bind_packed_render_model", lambda m, _l, _c: (m, m.mesh.handle))
    monkeypatch.setattr(common_mod, "_resolve_topology_for_latent", lambda *_a, **_kw: (topo_cfg2, False, "explicit"))
    monkeypatch.setattr(common_mod, "_maybe_auto_gate", lambda *_a, **_kw: gate_calls.append(1))
    monkeypatch.setattr(common_mod, "submit_render", lambda *_a, **_kw: submit_calls.append(1))
    monkeypatch.setattr(
        "dgx_monarch.nodes.render_preflight.activation_footprint_preflight_for_request",
        lambda *_a, **_kw: None,
    )

    with pytest.raises(UnsupportedModelError, match=r"comfy_kitchen_sol tau=0\.7"):
        common_mod.run_render(model_pin, {"kind": "ksampler"}, latent, cfg_value=2.0, steps_hint=4)
    assert gate_calls == [] and submit_calls == []

    # Pipelined render refuses before auto_gate_required / _maybe_auto_gate / submit_render.
    pipe = common_mod.RenderPipeline(depth=2)
    with pytest.raises(UnsupportedModelError, match=r"comfy_kitchen_sol tau=0\.7"):
        pipe.push(model_pin, {"kind": "ksampler"}, latent, cfg_value=2.0, steps_hint=4)
    assert gate_calls == [] and submit_calls == []

    # Fleet refuses LoRA-introduced approximate pin (and Spark) BEFORE _fleet_worker_policy or setup.
    lora_pin = env_rig.lora_dir / "fleet_pin_lora.safetensors"
    _write_safetensors(lora_pin, {
        "diffusion_model.blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_int8"}),
    })
    fleet_model = _model_spec(env_rig.ckpt, ({"name": lora_pin.name, "strength": 1.0},), topology_preset="auto", world=2)
    policy_calls: list[int] = []
    fleet_setups: list[int] = []
    monkeypatch.setattr(fleet_mod, "_fleet_worker_policy", lambda *_a, **_kw: policy_calls.append(1))
    monkeypatch.setattr(fleet_mod.mesh_setup, "ensure_request_setup", lambda *_a, **_kw: fleet_setups.append(1))
    with pytest.raises(UnsupportedModelError, match="comfy_kitchen_int8"):
        fleet_mod.DGXMonarchFleetKSampler()._fleet_bound(
            fleet_model, latent, [{"positive": [], "negative": [], "seed": 1, "text": "p"}],
            4, 2.0, "euler", "normal", fleet_model.mesh.handle, types.SimpleNamespace(),
        )
    assert policy_calls == [] and fleet_setups == []


@pytest.mark.parametrize("bad_case", ["malformed_json", "duplicate_key", "float_overflow", "duplicate_canonical"])
def test_pin_parsing_errors_refuse_driver_preflight_fail_closed(env_rig, bad_case):
    """Malformed, duplicate-key, overflowing, or duplicate-path pin headers refuse with PHYSICS and defer loads."""
    bad_ckpt = env_rig.diff_dir / f"bad_pin_{bad_case}.safetensors"
    if bad_case == "malformed_json":
        tensors = {
            "blocks.0.w": _dummy_weight(1),
            "blocks.0.attn.comfy_attention.config": ("U8", [4], b"{bad"),
        }
    elif bad_case == "duplicate_key":
        raw = b'{"attention":"comfy_kitchen_int8","attention":"torch_flash"}'
        tensors = {
            "blocks.0.w": _dummy_weight(1),
            "blocks.0.attn.comfy_attention.config": ("U8", [len(raw)], raw),
        }
    elif bad_case == "float_overflow":
        raw = b'{"attention":"comfy_kitchen_sol","tau":1e999}'
        tensors = {
            "blocks.0.w": _dummy_weight(1),
            "blocks.0.attn.comfy_attention.config": ("U8", [len(raw)], raw),
        }
    else:
        entry = _pin_entry({"attention": "comfy_kitchen_int8"})
        tensors = {
            "blocks.0.w": _dummy_weight(1),
            "blocks.0.attn.comfy_attention.config": entry,
            "model.diffusion_model.blocks.0.attn.comfy_attention.config": entry,
        }
    _write_safetensors(bad_ckpt, tensors)
    model = _model_spec(bad_ckpt, (), topology_preset="cfg2", world=2)
    topo = topology_from_preset("cfg2", 2)

    with pytest.raises(attention_pin_scope.SafetensorsPinReadError):
        attention_pin_scope.predict_request_pin_scopes(model, {}, topo, 2)
    with pytest.raises(UnsupportedModelError) as raised:
        attention_waiver_preflight.preflight_attention_waivers(model, {}, topo, "TORCH_FLASH", 2)
    tag = parse_leading_refusal_tag(str(raised.value))
    assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS
    assert consent_descriptor.parse(str(raised.value)) is None
    assert consent_pending.pending_cards() == []
    assert attention_pin_scope.loader_defers_for_waiver_preflight(model, topo, 2) is True


def test_rescue_pass_observation_forwards_exact_context_and_respects_latest_verdict(env_rig, monkeypatch):
    """Observation honors exact capability_context forwarding and rejects superseded slab PASS in fallback."""
    loras = ({"name": env_rig.lora_a.name, "strength": 1.0},)
    combo, artifacts = consent_rescue.combo_identity(env_rig.ckpt.name, {}, str(env_rig.ckpt), loras)
    comfy = comfy_commit()

    ctx_uly2 = {
        "worker_args": {"slab_weights": True},
        "resolved_topology": {"ulysses": 2, "ring": 1, "cfg": 1, "dp": 1, "fsdp": False},
        "resolved_attention": "TORCH_FLASH",
        "world": 2,
    }
    ctx_cfg2 = {
        "worker_args": {"slab_weights": True},
        "resolved_topology": {"ulysses": 1, "ring": 1, "cfg": 2, "dp": 1, "fsdp": False},
        "resolved_attention": "TORCH_FLASH",
        "world": 2,
    }
    # Record exact slab PASS only for uly2 (NOT cfg2), including complete legacy artifact signatures.
    env_rig.ledger.record(combo, artifacts, comfy, "PASS", {"loras": 1}, context=ctx_uly2)

    _row, exc = _synthetic_capacity_offer(env_rig.ckpt, list(loras))
    handle = _fake_handle(world=2)
    # 1. capacity_agreement forwards exact context: matching retains offer, mismatched suppresses it.
    consent_pending.clear_all()
    with consent_observe.dispatch_capability_context(ctx_cfg2):
        with pytest.raises(consent_descriptor.SlabResidencyRescueOffer):
            with capacity_agreement._observe_refusal(handle, residency_mode="stock"):
                raise exc
    assert consent_pending.pending_cards() == []

    with consent_observe.dispatch_capability_context(ctx_uly2):
        with pytest.raises(consent_descriptor.SlabResidencyRescueOffer):
            with capacity_agreement._observe_refusal(handle, residency_mode="stock"):
                raise exc
    assert len(consent_pending.pending_cards()) == 1
    consent_pending.clear_all()

    # 2. PendingRender.result forwards exact capability_context via nodes.consent_observe.observe_for_dispatch.
    from dgx_monarch import mesh_setup, telemetry

    monkeypatch.setattr(mesh_setup, "release_sample", lambda _f: None)
    monkeypatch.setattr(mesh_setup, "abandon_sample", lambda _f: None)
    monkeypatch.setattr(pending, "_throw_if_comfy_interrupted", lambda: None)
    monkeypatch.setattr(telemetry.render_progress, "finish", lambda *_a: None)
    handle.collect_sample = lambda *_a, **_kw: (_ for _ in ()).throw(exc)
    for cap_ctx, expected_cards in ((ctx_cfg2, 0), (ctx_uly2, 1)):
        consent_pending.clear_all()
        pr = pending.PendingRender(
            handle, object(), types.SimpleNamespace(__exit__=lambda *_a: None),
            None, {}, 1.0, "run-cap-ctx", lambda *_a: {},
            residency_mode="stock", capability_context=cap_ctx,
        )
        with pytest.raises(consent_descriptor.SlabResidencyRescueOffer):
            pr.result()
        assert len(consent_pending.pending_cards()) == expected_cards
    consent_pending.clear_all()

    # 3. Fallback (capability_context=None) finds a true legacy-only slab PASS (no current
    #    artifacts hash on the ledger row), then rejects it once superseded by FAIL.
    assert artifacts.legacy_complete and artifacts.legacy != artifacts.current
    Path(env_rig.ledger.path).unlink()
    env_rig.ledger.record(combo, artifacts.legacy, comfy, "PASS", {"loras": 1}, context=ctx_uly2)
    assert env_rig.ledger.lookup_with_integrity(combo, artifacts, comfy, ctx_uly2).state == "pass"
    assert consent_observe._has_exact_slab_pass(combo, artifacts, None) is True
    assert consent_observe.observe_refusal(exc, {}, residency_mode="stock") is not None
    consent_pending.clear_all()
    env_rig.ledger.record(combo, artifacts, comfy, "FAIL", {"loras": 1}, context=ctx_uly2)
    assert consent_observe._has_exact_slab_pass(combo, artifacts, None) is False
    assert consent_observe.observe_refusal(exc, {}, residency_mode="stock") is None
    assert consent_pending.pending_cards() == []


def test_footprint_loader_projection_binds_identity_and_withdraws_when_lora_added_gate_off(env_rig, monkeypatch):
    """Footprint loader rescue binds combo/artifacts/file identities so adding LoRAs under Gate OFF withdraws it."""
    from dgx_monarch import driver_footprint

    _row, exc = _synthetic_capacity_offer(env_rig.ckpt, [])
    card = consent_observe.observe_refusal(exc, {"slab_weights": "auto", "lora_low_rss": True}, auto_gate="off")
    assert card is not None
    status, payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 200 and payload["ok"] is True

    mesh = MeshSpec(
        handle=_fake_handle(world=2), topology_preset="uly2", attention="TORCH_FLASH",
        sync_ulysses=True, worker_args={}, auto_gate="off",
    )
    tight = driver_footprint.DriverFootprintEstimate(weight_bytes=120, arena_bytes=30, mem_available=100, reserve=10)
    fits = driver_footprint.DriverFootprintEstimate(weight_bytes=30, arena_bytes=20, mem_available=100, reserve=10)
    monkeypatch.setattr(loader_preflight, "_windows", lambda _shape, *, slab: (fits, fits) if slab else (tight, tight))
    monkeypatch.setattr(loader_preflight.mesh_safety, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(loader_preflight.mesh_safety, "mem_available_bytes", lambda: 100)
    monkeypatch.setattr(loader_preflight.driver_footprint, "file_size_bytes", lambda _p: 80)
    family = next(iter(driver_footprint.DRIVER_STACK_FAMILIES))
    monkeypatch.setattr("dgx_monarch.adapters.detect.sniff_checkpoint", lambda _p: (family, ""))
    monkeypatch.setattr(loader_preflight.loader_relief, "relieve", lambda *_a, **_kw: loader_preflight.loader_relief.NONE)
    loader_preflight._CLEARED_UNETS.clear()

    rescued = loader_preflight.preflight_loader_footprint(mesh, env_rig.ckpt.name, {})
    assert rescued is not None
    assert mesh.worker_args.get("slab_weights") is True
    state = getattr(mesh, "_projection_state", None)
    assert state is not None and state.combo_key and state.artifacts and state.file_identities

    # Adding a LoRA on the reused mesh with Gate OFF withdraws the checkpoint-only rescue projection.
    model_with_lora = ModelSpec(
        mesh=mesh, unet_name=env_rig.ckpt.name,
        loras=({"name": env_rig.lora_a.name, "strength": 1.0},),
    )
    topo = topology_from_preset("uly2", 2)
    auth = gate_identity.authorize_normal_render(
        model_with_lora, mesh.handle, gate_active=False, session_verdict=lambda _t: None,
        resolved_topology=topo, resolved_attention="TORCH_FLASH",
    )
    assert "slab_weights" not in mesh.worker_args
    assert auth.worker_args.get("slab_weights") is not True


def test_inode_replacement_between_grant_resolution_and_projection_refuses_and_withdraws(env_rig, monkeypatch):
    """Same-byte inode replacement between grant lookup and projection refuses projection and clears stale state."""
    loras = ({"name": env_rig.lora_a.name, "strength": 1.0},)
    _row, exc = _synthetic_capacity_offer(env_rig.ckpt, list(loras))
    card = consent_observe.observe_refusal(exc, {"slab_weights": "auto", "lora_low_rss": True}, auto_gate="off")
    assert card is not None
    status, payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 200 and payload["ok"] is True

    # Project once on the original stack, then simulate an intervening same-byte inode replacement
    # immediately after _projection_grant resolves the old grant.
    model = _model_spec(env_rig.ckpt, loras, auto_gate="off", worker_args={})
    assert consent_projection.project_for_render(model) is True
    assert model.mesh.worker_args.get("slab_weights") is True

    real_pg = consent_projection._projection_grant

    def racing_pg(*args, **kwargs):
        resolved = real_pg(*args, **kwargs)
        _replace_inode_same_size(env_rig.lora_a)
        return resolved

    monkeypatch.setattr(consent_projection, "_projection_grant", racing_pg)
    assert consent_projection.project_for_render(model) is False
    assert "slab_weights" not in model.mesh.worker_args

    # Same protection on project_for_loader when the checkpoint inode changes after lookup.
    _base_row, base_exc = _synthetic_capacity_offer(env_rig.ckpt, [])
    base_card = consent_observe.observe_refusal(base_exc, {"slab_weights": "auto", "lora_low_rss": True}, auto_gate="off")
    assert base_card is not None
    assert consent_routes.handle_action({"action": "accept", "key": base_card["key"], "id": base_card["id"]})[0] == 200
    mesh2 = MeshSpec(
        handle=_fake_handle(world=2), topology_preset="uly2", attention="TORCH_FLASH",
        sync_ulysses=True, worker_args={}, auto_gate="off",
    )

    def racing_ckpt_pg(*args, **kwargs):
        resolved = real_pg(*args, **kwargs)
        _replace_inode_same_size(env_rig.ckpt)
        return resolved

    monkeypatch.setattr(consent_projection, "_projection_grant", racing_ckpt_pg)
    assert consent_projection.project_for_loader(mesh2, env_rig.ckpt.name, {}) is None
    assert "slab_weights" not in mesh2.worker_args


def test_opposite_ordered_lora_stacks_produce_distinct_accuracy_consent_ids_and_both_audit_rows(env_rig):
    """Opposite ordered LoRA stacks across cond/uncond get distinct consent IDs, stamps, and audit rows."""
    pin_ckpt = env_rig.diff_dir / "ordered_pin.safetensors"
    _write_safetensors(pin_ckpt, {
        "blocks.0.w": _dummy_weight(31),
        "blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_sol", "tau": 0.7}),
    })
    loras_ab = (
        {"name": env_rig.lora_a.name, "strength": 1.0},
        {"name": env_rig.lora_b.name, "strength": 0.5},
    )
    loras_ba = (
        {"name": env_rig.lora_b.name, "strength": 0.5},
        {"name": env_rig.lora_a.name, "strength": 1.0},
    )
    kernel = "pin:comfy_kitchen_sol:tau=0.7"
    topo = topology_from_preset("cfg2", 2)

    tail_ab = accuracy_waiver.card_tail_for(
        attention_pins.SOL_ATTN_PIN_GUARD, unet_name=pin_ckpt.name, options={},
        lora_stack=loras_ab, topology=CFG2, world=2, kernel=kernel,
    )
    tail_ba = accuracy_waiver.card_tail_for(
        attention_pins.SOL_ATTN_PIN_GUARD, unet_name=pin_ckpt.name, options={},
        lora_stack=loras_ba, topology=CFG2, world=2, kernel=kernel,
    )
    desc_ab = consent_descriptor.parse(tail_ab)
    desc_ba = consent_descriptor.parse(tail_ba)
    assert desc_ab is not None and desc_ba is not None
    assert desc_ab.context_fingerprint != desc_ba.context_fingerprint
    assert desc_ab.consent_id != desc_ba.consent_id

    for tail in (tail_ab, tail_ba):
        card = consent_observe.observe_refusal(UnsupportedModelError(tail), {})
        assert card is not None
        assert consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})[0] == 200

    model = _model_spec(pin_ckpt, loras_ab, topology_preset="cfg2", world=2)
    request: dict[str, object] = {
        "model": {"unet_name": pin_ckpt.name, "options": {}, "loras": list(loras_ab)},
        "uncond_model": {"unet_name": pin_ckpt.name, "options": {}, "loras": list(loras_ba)},
    }
    assert consent_waiver.stamp_request(request, model, topo, 2, "run-ordered-dual") == 2

    # Simulate both slots firing on their ranks and verify neither stamp nor audit row collapses.
    results = []
    for slot_name, _desc in (("cond", desc_ab), ("uncond", desc_ba)):
        accuracy_waiver.activate({**request, "_dgxm_render_id": "run-ordered-dual"})
        assert accuracy_waiver.waived(attention_pins.SOL_ATTN_PIN_GUARD, kernel=kernel, slot=slot_name) is True
        results.append({accuracy_waiver.RESULT_KEY: accuracy_waiver.stamps()})

    out: dict[str, object] = {}
    consent_waiver.stamp_result(out, results, expected_run_id="run-ordered-dual")
    stamps = out[consent_waiver.STAMPED_RESULT_KEY]
    assert isinstance(stamps, list) and len(stamps) == 2
    assert {s["slot"] for s in stamps} == {"cond", "uncond"}
    assert {s["consent_id"] for s in stamps} == {desc_ab.consent_id, desc_ba.consent_id}

    _, art_ab = consent_rescue.combo_identity(pin_ckpt.name, {}, str(pin_ckpt), loras_ab)
    _, art_ba = consent_rescue.combo_identity(pin_ckpt.name, {}, str(pin_ckpt), loras_ba)
    use_rows = [r for r in env_rig.ledger.entries() if r.get("verdict") == "WAIVER" and r.get("action") == "use"]
    assert len(use_rows) == 2
    assert {r["artifacts"] for r in use_rows} == {art_ab.current, art_ba.current}
    assert {r["consent_id"] for r in use_rows} == {desc_ab.consent_id, desc_ba.consent_id}


def test_worker_both_resident_dual_model_sample_protocol_enforces_slots_and_reports_pins(env_rig, monkeypatch):
    """Real sample_protocol both-resident dual-model execution enforces per-slot waivers and reports pins."""
    import dgx_monarch.adapters as adapters_pkg
    from dgx_monarch import adoption_evidence
    from dgx_monarch.actor import partial_load_guard, sample_protocol, sampling, store_fsdp, worker_env

    cond_patcher = make_patcher([Block(sol(0.7))])
    uncond_patcher = make_patcher([Block(int8())])
    attention_pins.scan_loaded(cond_patcher)
    attention_pins.scan_loaded(uncond_patcher)
    cond_ckpt = env_rig.diff_dir / "cond_both.safetensors"
    uncond_ckpt = env_rig.diff_dir / "uncond_both.safetensors"
    _write_safetensors(cond_ckpt, {
        "blocks.0.w": _dummy_weight(41),
        "blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_sol", "tau": 0.7}),
    })
    _write_safetensors(uncond_ckpt, {
        "blocks.0.w": _dummy_weight(42),
        "blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_int8"}),
    })

    worker = types.SimpleNamespace(
        _setup_key=object(), _setup_generation=1,
        topology={"ulysses": 1, "ring": 1, "cfg": 1, "dp": 2, "fsdp": False},
        world=2, rank=0,
        store=types.SimpleNamespace(
            family_override=None,
            current=types.SimpleNamespace(family="wan"),
            uncond=types.SimpleNamespace(family="wan"),
        ),
        _attn=None, _inject_for_topology=object(), _check_uma_reserve=lambda: None,
    )
    monkeypatch.setattr(sample_protocol, "dual_model_cfg2_slot", lambda _w, _r: None)
    monkeypatch.setattr(worker_env, "verify_sample_artifact_authorization", lambda *_a: [{"id": "c"}, {"id": "u"}])
    monkeypatch.setattr(worker_env, "assert_resident_artifact_identity", lambda *_a: None)
    monkeypatch.setattr(worker_env, "sample_rescue_consent", lambda _r: {})
    monkeypatch.setattr(adapters_pkg, "adapter_for", lambda *_a, **_kw: types.SimpleNamespace(
        cfg_cond_padding="none", dp_cond_exempt_keys=frozenset()))
    monkeypatch.setattr(sampling, "_dp_info", lambda: (0, 1))
    monkeypatch.setattr(adoption_evidence, "build_worker_evidence", lambda *_a, **_kw: None)
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: flag)
    monkeypatch.setattr(store_fsdp, "ensure", lambda _w, name, *_a, slot="cond", **_kw: (
        (uncond_patcher, "hit") if slot == "uncond" else (cond_patcher, "hit")
    ))

    def _run_both(req: dict[str, object]) -> dict[str, object]:
        return sample_protocol.run_sample(
            worker, req, None, None,
            equalize_cond_lengths=lambda *a: (None, None),
            model_sampling_render_clone=lambda pat, _s: pat,
            request_artifact_identity=lambda name, _loras: {"id": name},
            run_ksampler=lambda *a, **k: (torch.zeros(1, 2), None),
            run_custom=lambda *a, **k: (torch.zeros(1, 2), None),
            latent_signature=lambda _s: {"sig": 1},
        )

    base_request: dict[str, object] = {
        "kind": "ksampler", "_dgxm_render_id": "run-both-res",
        "positive": None, "negative": None, "latent": {"samples": torch.zeros(2, 4, 8, 8)},
        "model": {"unet_name": cond_ckpt.name, "options": {}, "loras": []},
        "uncond_model": {"unet_name": uncond_ckpt.name, "options": {}, "loras": []},
    }
    cond_wire = {
        "id": "1" * 32, "kind": SOL_KIND, "consent_source": "panel",
        "kernel": "pin:comfy_kitchen_sol:tau=0.7", "slot": "cond", "unet_name": cond_ckpt.name,
    }
    uncond_wire = {
        "id": "2" * 32, "kind": SOL_KIND, "consent_source": "panel",
        "kernel": "pin:comfy_kitchen_int8", "slot": "uncond", "unet_name": uncond_ckpt.name,
    }

    # With only the cond slot waived, uncond refuses and names uncond_both.safetensors.
    with pytest.raises(UnsupportedModelError) as raised:
        _run_both({**base_request, accuracy_waiver.REQUEST_KEY: {SOL_KIND: cond_wire}})
    desc = consent_descriptor.parse(str(raised.value))
    assert desc is not None and desc.unet_name == uncond_ckpt.name
    assert desc.memo_context.get("kernel") == "pin:comfy_kitchen_int8"

    # At CFG 1.0 the second model does not run: nothing asks for it, stamps it or counts its pins.
    result = _run_both({**base_request, "guider": {"kind": "dual_model", "cfg": 1.0},
                        accuracy_waiver.REQUEST_KEY: {SOL_KIND: cond_wire}})
    assert result[attention_pins.RESULT_KEY]["attention_pins"] == {"comfy_kitchen_sol tau=0.7": 1}
    assert [stamp["slot"] for stamp in result[accuracy_waiver.RESULT_KEY]] == ["cond"]

    # With both slot waivers installed, execution succeeds and reports aggregate attention pins + both stamps.
    full_req = {
        **base_request,
        accuracy_waiver.REQUEST_KEY: {SOL_KIND: cond_wire},
        accuracy_waiver.EXTRA_REQUEST_KEY: [uncond_wire],
    }
    result = _run_both(full_req)
    assert result[attention_pins.RESULT_KEY] == {
        "attention_pins": {"comfy_kitchen_sol tau=0.7": 1, "comfy_kitchen_int8": 1},
        "attention_pins_ran": True,
        "attention_pins_dropped": None,
    }
    assert {s["slot"] for s in result[accuracy_waiver.RESULT_KEY]} == {"cond", "uncond"}
    # Each loaded model carries its slot, for a kernel that asks inside the forward.
    marks = [render_models.runs_as(p.model.diffusion_model) for p in (cond_patcher, uncond_patcher)]
    assert [(mark.slot, mark.spec) for mark in marks] == [("cond", None), ("uncond", base_request["uncond_model"])]


@pytest.mark.parametrize("same_bytes", [True, False])
def test_observe_refusal_rejects_checkpoint_replacement_after_artifact_hash(env_rig, monkeypatch, same_bytes):
    """Replacing the checkpoint immediately after artifact hashing rejects card registration."""
    _row, exc = _synthetic_capacity_offer(env_rig.ckpt, [])
    real_artifacts = consent_observe._artifacts

    def _hash_then_replace(path: str, unet_name: str, lora_names: tuple[str, ...], lora_paths: tuple[str, ...]):
        result = real_artifacts(path, unet_name, lora_names, lora_paths)
        if same_bytes:
            _replace_inode_same_size(env_rig.ckpt)
        else:
            _write_safetensors(env_rig.ckpt, {"blocks.0.w": _dummy_weight(77)})
        return result

    monkeypatch.setattr(consent_observe, "_artifacts", _hash_then_replace)
    assert consent_observe.observe_refusal(exc, {"slab_weights": "auto"}, auto_gate="off") is None
    assert consent_pending.pending_cards() == []


@pytest.mark.parametrize("slot_target", ["cond_ckpt", "cond_lora", "uncond_ckpt", "uncond_lora"])
@pytest.mark.parametrize("same_bytes", [True, False])
def test_accuracy_waiver_rejects_replacement_during_stamp_and_dispatch_both_slots(
    env_rig, monkeypatch, slot_target, same_bytes,
):
    """Accuracy waivers reject checkpoint/LoRA replacement (including same-byte new inode) on both slots."""
    from dgx_monarch import mesh_rpc, mesh_safety
    from dgx_monarch.actor import model_store

    cond_ckpt = env_rig.diff_dir / f"disp_cond_{slot_target}_{int(same_bytes)}.safetensors"
    cond_lora = env_rig.lora_dir / f"disp_cond_lora_{slot_target}_{int(same_bytes)}.safetensors"
    uncond_ckpt = env_rig.diff_dir / f"disp_uncond_{slot_target}_{int(same_bytes)}.safetensors"
    uncond_lora = env_rig.lora_dir / f"disp_uncond_lora_{slot_target}_{int(same_bytes)}.safetensors"
    _write_safetensors(cond_ckpt, {
        "blocks.0.w": _dummy_weight(61),
        "blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_int8"}),
    })
    _write_safetensors(cond_lora, {"diffusion_model.blocks.0.w": _dummy_weight(62)})
    _write_safetensors(uncond_ckpt, {"blocks.0.w": _dummy_weight(63)})
    _write_safetensors(uncond_lora, {
        "diffusion_model.blocks.0.self_attn.comfy_attention.config": _pin_entry(
            {"attention": "comfy_kitchen_sol", "tau": 0.7},
        ),
    })

    topo = Topology(ulysses=1, ring=1, cfg=2, dp=1, fsdp=False, world=2)
    cond_loras = ({"name": cond_lora.name, "strength": 1.0},)
    uncond_loras = [{"name": uncond_lora.name, "strength": 1.0}]
    model = _model_spec(cond_ckpt, cond_loras, topology_preset="cfg2", world=2)
    cond_spec = {"unet_name": cond_ckpt.name, "options": {}, "loras": list(cond_loras)}
    uncond_spec = {"unet_name": uncond_ckpt.name, "options": {}, "loras": uncond_loras}

    def _mutate(target: Path, seed: int) -> None:
        if same_bytes:
            _replace_inode_same_size(target)
        else:
            if target is cond_ckpt:
                _write_safetensors(target, {
                    "blocks.0.w": _dummy_weight(seed),
                    "blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_int8"}),
                })
            elif target is uncond_lora:
                _write_safetensors(target, {
                    "diffusion_model.blocks.0.w": _dummy_weight(seed),
                    "diffusion_model.blocks.0.self_attn.comfy_attention.config": _pin_entry(
                        {"attention": "comfy_kitchen_sol", "tau": 0.7},
                    ),
                })
            else:
                _write_safetensors(target, {"blocks.0.w": _dummy_weight(seed)})

    target_map = {
        "cond_ckpt": (cond_ckpt, str(cond_ckpt)),
        "cond_lora": (cond_lora, str(cond_ckpt)),
        "uncond_ckpt": (uncond_ckpt, str(uncond_ckpt)),
        "uncond_lora": (uncond_lora, str(uncond_ckpt)),
    }
    target_path, trigger_slot_path = target_map[slot_target]

    def _grant_both() -> None:
        req = {"_dgxm_render_id": "grant-setup", "model": cond_spec, "uncond_model": uncond_spec}
        for _ in range(3):
            try:
                attention_waiver_preflight.preflight_attention_waivers(model, req, topo, "TORCH_FLASH", 2)
                return
            except UnsupportedModelError:
                card = consent_pending.pending_cards()[0]
                assert consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})[0] == 200
        pytest.fail("both slots should be granted within two cards")

    # Window A: file replaced immediately after consent_pending.resolve returns the grant,
    # before stamp_request publishes the waiver onto the dispatch request.
    _grant_both()
    real_resolve = consent_pending.resolve
    fired = {"done": False}

    def _resolve_then_replace(*, kind: str, path: str, context: dict, lora_paths=()):
        grant = (real_resolve(kind=kind, path=path, context=context, lora_paths=lora_paths)
                 if lora_paths else real_resolve(kind=kind, path=path, context=context))
        if grant is not None and path == trigger_slot_path and not fired["done"]:
            assert grant.file_identity is not None
            fired["done"] = True
            _mutate(target_path, 91)
        return grant

    with monkeypatch.context() as mp:
        mp.setattr(consent_pending, "resolve", _resolve_then_replace)
        req_a: dict[str, object] = {
            "_dgxm_render_id": f"run-a-{slot_target}",
            "model": cond_spec, "uncond_model": uncond_spec,
        }
        assert consent_waiver.stamp_request(req_a, model, topo, 2, str(req_a["_dgxm_render_id"])) == 0
        assert fired["done"] is True
        assert accuracy_waiver.REQUEST_KEY not in req_a
        assert accuracy_waiver.EXTRA_REQUEST_KEY not in req_a
        assert str(req_a["_dgxm_render_id"]) not in consent_waiver._PENDING_AUDIT

    # Window B: grant fresh files, stamp_request succeeds, positive control passes mesh_rpc,
    # then file replacement before dispatch raises ArtifactBindingError even when worker parity
    # would match the replacement bytes.
    _grant_both()
    req_b: dict[str, object] = {
        "_dgxm_render_id": f"run-b-{slot_target}",
        "_dgxm_normal_residency_mode": "stock",
        "model": cond_spec, "uncond_model": uncond_spec,
    }
    assert consent_waiver.stamp_request(req_b, model, topo, 2, str(req_b["_dgxm_render_id"])) == 2
    assert accuracy_waiver.REQUEST_KEY in req_b and accuracy_waiver.EXTRA_REQUEST_KEY in req_b

    def _resolve_model(folder: str, name: str) -> str:
        return str((env_rig.diff_dir if folder == "diffusion_models" else env_rig.lora_dir) / name)

    monkeypatch.setattr(model_store, "resolve_model_path", _resolve_model)

    def _call_all(endpoint: str, specs: list[dict], timeout_s: int = 120):
        assert endpoint == "artifact_identity"
        sets = [model_store.request_artifact_identity(s["unet_name"], s.get("loras")) for s in specs]
        return [{"rank": 0, "host": "h0", "artifact_sets": sets}, {"rank": 1, "host": "h0", "artifact_sets": sets}]

    handle = types.SimpleNamespace(
        setup_generation=1, active_worker_args={"lora_low_rss": False, "slab_weights": False},
        world=2, call_all=_call_all,
    )
    mesh_rpc.verify_request_artifacts(handle, req_b)
    assert "_dgxm_artifact_sets" in req_b

    _mutate(target_path, 92)
    with pytest.raises(mesh_safety.ArtifactBindingError, match="accuracy waiver"):
        mesh_rpc.verify_request_artifacts(handle, req_b)


def test_accuracy_waiver_dispatch_rejects_resolver_drift_and_primary_slot_tampering(env_rig, monkeypatch):
    """Resolver redirection to an identical-byte copy or tampering with a primary waiver's slot/kernel refuses dispatch."""
    import shutil

    from dgx_monarch import consent_stack_identity, mesh_rpc, mesh_safety
    from dgx_monarch.actor import model_store

    cond_ckpt = env_rig.diff_dir / "drift_cond.safetensors"
    uncond_ckpt = env_rig.diff_dir / "drift_uncond.safetensors"
    alt_dir = env_rig.diff_dir.parent / "alt_diffusion_models"
    alt_dir.mkdir(exist_ok=True)
    alt_cond = alt_dir / cond_ckpt.name
    _write_safetensors(cond_ckpt, {
        "blocks.0.w": _dummy_weight(81),
        "blocks.0.self_attn.comfy_attention.config": _pin_entry({"attention": "comfy_kitchen_int8"}),
    })
    _write_safetensors(uncond_ckpt, {"blocks.0.w": _dummy_weight(82)})
    shutil.copyfile(cond_ckpt, alt_cond)
    assert cond_ckpt.read_bytes() == alt_cond.read_bytes()
    assert consent_store.file_identity(str(cond_ckpt)) != consent_store.file_identity(str(alt_cond))

    topo = Topology(ulysses=1, ring=1, cfg=2, dp=1, fsdp=False, world=2)
    model = _model_spec(cond_ckpt, (), topology_preset="cfg2", world=2)
    cond_spec = {"unet_name": cond_ckpt.name, "options": {}, "loras": []}
    uncond_spec = {"unet_name": uncond_ckpt.name, "options": {}, "loras": []}

    req: dict[str, object] = {
        "_dgxm_render_id": "run-drift-tamper",
        "_dgxm_normal_residency_mode": "stock",
        "model": cond_spec, "uncond_model": uncond_spec,
    }
    with pytest.raises(UnsupportedModelError):
        attention_waiver_preflight.preflight_attention_waivers(model, req, topo, "TORCH_FLASH", 2)
    card = consent_pending.pending_cards()[0]
    assert consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})[0] == 200
    assert consent_waiver.stamp_request(req, model, topo, 2, "run-drift-tamper") == 1

    use_alt = {"on": False}

    def _resolve_model(folder: str, name: str) -> str:
        if folder == "diffusion_models" and name == cond_ckpt.name and use_alt["on"]:
            return str(alt_cond)
        return str((env_rig.diff_dir if folder == "diffusion_models" else env_rig.lora_dir) / name)

    monkeypatch.setattr(model_store, "resolve_model_path", _resolve_model)

    def _call_all(endpoint: str, specs: list[dict], timeout_s: int = 120):
        assert endpoint == "artifact_identity"
        sets = [model_store.request_artifact_identity(s["unet_name"], s.get("loras")) for s in specs]
        return [{"rank": 0, "host": "h0", "artifact_sets": sets}, {"rank": 1, "host": "h0", "artifact_sets": sets}]

    handle = types.SimpleNamespace(
        setup_generation=1, active_worker_args={"lora_low_rss": False, "slab_weights": False},
        world=2, call_all=_call_all,
    )
    # 1. Positive control: untouched resolution and untampered primary grant pass.
    mesh_rpc.verify_request_artifacts(handle, req)

    # 2. Resolver drift: original cond_ckpt stays intact, resolver now returns identical-byte alt_cond.
    use_alt["on"] = True
    with pytest.raises(mesh_safety.ArtifactBindingError, match="accuracy waiver"):
        mesh_rpc.verify_request_artifacts(handle, req)
    use_alt["on"] = False

    # 3. Primary grant slot tampering (rewriting cond's primary grant to claim uncond) refuses dispatch.
    tampered_slot = {
        **req,
        accuracy_waiver.REQUEST_KEY: {
            SOL_KIND: {**req[accuracy_waiver.REQUEST_KEY][SOL_KIND], "slot": "uncond"},
        },
    }
    with pytest.raises(mesh_safety.ArtifactBindingError, match="changed after dispatch stamping"):
        mesh_rpc.verify_request_artifacts(handle, tampered_slot)

    # 4. Primary grant kernel tampering refuses dispatch.
    tampered_kernel = {
        **req,
        accuracy_waiver.REQUEST_KEY: {
            SOL_KIND: {**req[accuracy_waiver.REQUEST_KEY][SOL_KIND], "kernel": "pin:comfy_kitchen_sol:tau=0.7"},
        },
    }
    with pytest.raises(mesh_safety.ArtifactBindingError, match="changed after dispatch stamping"):
        mesh_rpc.verify_request_artifacts(handle, tampered_kernel)

    # 5. Model option drift (e.g. changing options.weight_dtype) alters combo_key and refuses dispatch.
    drifted_opts = {
        **req,
        "model": {**cond_spec, "options": {"weight_dtype": "bf16"}},
    }
    with pytest.raises(mesh_safety.ArtifactBindingError, match="accuracy waiver"):
        mesh_rpc.verify_request_artifacts(handle, drifted_opts)

    # 6. Stripping or replacing stamped waiver payloads with falsey values refuses dispatch (no cached skip).
    for mutated_payload in (
        {k: v for k, v in req.items() if k != accuracy_waiver.REQUEST_KEY},
        {**req, accuracy_waiver.REQUEST_KEY: {}},
        {**req, accuracy_waiver.REQUEST_KEY: None},
    ):
        with pytest.raises(mesh_safety.ArtifactBindingError, match="changed after dispatch stamping"):
            mesh_rpc.verify_request_artifacts(handle, mutated_payload)

    # 7. The binding table is as large as the audit window, and a full one refuses a new
    #    render and keeps every live entry.
    limit = consent_stack_identity._DISPATCH_BINDING_LIMIT
    assert limit == consent_waiver._PENDING_AUDIT_LIMIT == 512
    consent_stack_identity.clear_dispatch_waivers()
    try:
        assert all(consent_stack_identity.bind_dispatch_waivers(f"r-{n}", {}) for n in range(limit))
        assert consent_stack_identity.bind_dispatch_waivers("one-more", {}) is False
        assert not consent_stack_identity.has_dispatch_waivers("one-more")
        assert all(consent_stack_identity.has_dispatch_waivers(f"r-{n}") for n in range(limit))
        assert consent_stack_identity.bind_dispatch_waivers("r-0", {}) is True  # its own entry, again
        consent_stack_identity.retire_dispatch_waivers("r-0")
        assert consent_stack_identity.bind_dispatch_waivers("one-more", {}) is True
    finally:
        consent_stack_identity.clear_dispatch_waivers()


def test_preflight_before_gate_skips_topology_resolution_without_candidates_and_fails_closed(
    monkeypatch,
):
    from dgx_monarch.nodes import common as common_mod

    model = ModelSpec(
        mesh=MeshSpec(
            handle=types.SimpleNamespace(world=2),
            topology_preset="uly2",
            attention="TORCH_FLASH",
            sync_ulysses=False,
            worker_args={},
            auto_gate="first_use",
        ),
        unet_name="missing_model.safetensors",
    )
    latent = {"samples": torch.zeros(1, 4, 8, 8)}
    resolved_calls: list[int] = []

    def _fail_if_called(*_args, **_kwargs):
        resolved_calls.append(1)
        return Topology(world=2, cfg=2, dp=1), False, "cfg"

    monkeypatch.setattr(common_mod, "_resolve_topology_for_latent", _fail_if_called)

    # 1. Without widget sol-attn or resolvable files, preflight skips topology resolution.
    monkeypatch.setitem(
        sys.modules,
        "folder_paths",
        types.SimpleNamespace(get_full_path=lambda _folder, _name: None),
    )
    attention_waiver_preflight.preflight_before_gate(model, {"kind": "ksampler"}, latent, 7.5)
    assert resolved_calls == []

    # 2. A broken folder_paths lookup still reaches preflight and refuses fail-closed.
    def _boom(_folder: str, _name: str):
        raise RuntimeError("disk lookup fault")

    monkeypatch.setitem(
        sys.modules,
        "folder_paths",
        types.SimpleNamespace(get_full_path=_boom),
    )
    with pytest.raises(UnsupportedModelError, match="comfy_attention pin metadata"):
        attention_waiver_preflight.preflight_before_gate(model, {"kind": "ksampler"}, latent, 7.5)
    assert resolved_calls == [1]


def _checks_called(path: str, function: str) -> list[str]:
    tree = ast.parse((Path(__file__).resolve().parents[1] / "src/dgx_monarch/nodes" / path).read_text())
    body = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
    calls = [ast.unparse(n.func) for n in ast.walk(body) if isinstance(n, ast.Call)]
    return [c for c in calls if c.rpartition(".")[2].startswith(("preflight_", "validate_render_topology"))]


def test_a_refusal_no_consent_clears_comes_before_the_card_for_a_pinned_kernel(env_rig):
    """The guide's pinned INT8 MOSS-Image file with its layer skip, on the one layout that cannot carry a skip."""
    pinned = env_rig.diff_dir / "moss_image_sft_int8_convrot.safetensors"
    keys = ("shared_block_modulation.weight", "layers.0.proj.ffn_up_gate.weight")
    _write_safetensors(pinned, {
        **{key: ("I8", [2, 2], bytes(4)) for key in keys},
        "double_blocks.0.attn.comfy_attention.config": _pin_entry(INT8),
    })
    latent = {"samples": torch.zeros(1, 16, 128, 128)}
    plain = _model_spec(pinned, (), topology_preset="cfg2", world=2)
    skipping, = DGXMonarchSkipLayerGuidance().patch(
        plain, double_layers="", single_layers="22", start_percent=0.0, end_percent=1.0)

    with pytest.raises(UnsupportedModelError, match="Skip Layer Guidance") as refused:
        attention_waiver_preflight.preflight_before_gate(skipping, {"kind": "ksampler"}, latent, 3.0)
    assert parse_leading_refusal_tag(str(refused.value)).refusal_class is RefusalClass.PHYSICS
    assert consent_pending.pending_cards() == []

    with pytest.raises(UnsupportedModelError, match="comfy_kitchen_int8") as asked:
        attention_waiver_preflight.preflight_before_gate(plain, {"kind": "ksampler"}, latent, 3.0)
    assert parse_leading_refusal_tag(str(asked.value)).refusal_class is RefusalClass.KNOWN_WRONG
    assert len(consent_pending.pending_cards()) == 1


def test_a_batch_that_dp2_cannot_divide_refuses_before_the_card_for_a_pinned_kernel(env_rig):
    pinned = env_rig.diff_dir / "pinned_dp2.safetensors"
    _write_safetensors(pinned, {"blocks.0.w": _dummy_weight(62), PIN_KEY: _pin_entry(INT8)})
    model = _model_spec(pinned, (), topology_preset="dp2", world=2)
    with pytest.raises(ValueError, match="batch 1 is not divisible by 2") as refused:
        attention_waiver_preflight.preflight_before_gate(
            model, {"kind": "ksampler"}, {"samples": torch.zeros(1, 4, 8, 8)}, 1.0)
    assert parse_leading_refusal_tag(str(refused.value)).refusal_class is RefusalClass.PHYSICS
    assert consent_pending.pending_cards() == []
    with pytest.raises(UnsupportedModelError, match="comfy_kitchen_int8"):
        attention_waiver_preflight.preflight_before_gate(
            model, {"kind": "ksampler"}, {"samples": torch.zeros(2, 4, 8, 8)}, 1.0)
    assert len(consent_pending.pending_cards()) == 1


def test_every_topology_check_of_the_submit_is_asked_before_a_card():
    """A check that joins the submit joins the list before the cards, in the same order."""
    submit = _checks_called("render_submit.py", "_submit_render_guarded")
    before_cards = _checks_called("attention_waiver_preflight.py", "_refuse_what_no_waiver_clears")
    takes_no_topology = {"model_patch_preflight.preflight_h3_sigma_shift"}  # asked first of all, for every model
    cards = {"attention_waiver_preflight.preflight_attention_waivers"}
    asked = [c for c in submit[:submit.index(*cards)] if c not in takes_no_topology]
    assert [c.rpartition(".")[2] for c in before_cards] == [c.rpartition(".")[2] for c in asked]
    assert not [c for c in submit[submit.index(*cards) + 1:] if c not in takes_no_topology]

    entered = _checks_called("pipeline.py", "_push_bound")
    assert entered.index("attention_waiver_preflight.preflight_before_gate") < entered.index(
        "h3_ring_pad.preflight_for_render")


def test_observe_for_dispatch_forwards_accepted_context_and_supports_legacy_stubs():
    legacy_seen: list[tuple[object, object]] = []
    full_seen: list[tuple[object, object, str | None, object]] = []
    exc = RuntimeError("capacity refusal")
    cap = {"worker_topology": {"cfg": 2}}

    consent_observe.observe_for_dispatch(
        exc, {"slab_weights": "auto"}, residency_mode="stock", capability_context=cap,
        observer=lambda e, args: legacy_seen.append((e, args)),
    )
    assert legacy_seen == [(exc, {"slab_weights": "auto"})]

    def _full(e, args, *, residency_mode=None, capability_context=None):
        full_seen.append((e, args, residency_mode, capability_context))

    consent_observe.observe_for_dispatch(
        exc, {"slab_weights": "auto"}, residency_mode="stock", capability_context=cap,
        observer=_full,
    )
    assert full_seen == [(exc, {"slab_weights": "auto"}, "stock", cap)]


def test_header_preflight_respects_installed_comfy_spark_support(env_rig, monkeypatch):
    fallback_cfg = [
        {"attention": attention_pins.SPARK, "keep_percent": 30},
        {"attention": "comfy_kitchen_sol", "tau": 0.6},
    ]
    fallback_ckpt = env_rig.diff_dir / "spark_then_sol.safetensors"
    _write_safetensors(fallback_ckpt, {
        "blocks.0.w": _dummy_weight(21),
        "blocks.0.self_attn.comfy_attention.config": _pin_entry(fallback_cfg),
    })
    spark_only_lora = env_rig.lora_dir / "spark_only_lora.safetensors"
    _write_safetensors(spark_only_lora, {
        "diffusion_model.blocks.0.self_attn.comfy_attention.config": _pin_entry(
            {"attention": attention_pins.SPARK, "keep_percent": 25},
        ),
    })
    fallback_lora = env_rig.lora_dir / "spark_then_sol_lora.safetensors"
    _write_safetensors(fallback_lora, {
        "diffusion_model.blocks.0.self_attn.comfy_attention.config": _pin_entry([
            {"attention": attention_pins.SPARK, "keep_percent": 25},
            {"attention": "comfy_kitchen_sol", "tau": 0.7},
        ]),
    })
    model_cfg2 = _model_spec(fallback_ckpt, (), topology_preset="cfg2", world=2)
    topo_cfg2 = topology_from_preset("cfg2", 2)

    # 1. Loaded ComfyUI 0.45-style module (no spark_topk_ratio): Spark is skipped, Sol is waivable.
    old_mod = types.ModuleType("comfy.ldm.modules.attention")

    def _old_sol(q, k, v, heads, *, tau=1.0, **kwargs):
        raise AssertionError("not called")

    old_mod.attention_comfy_kitchen_sol = _old_sol  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "comfy.ldm.modules.attention", old_mod)

    assert attention_pin_scope.file_has_approximate_pin(str(fallback_ckpt)) is True
    assert attention_pin_scope.file_has_approximate_pin(str(spark_only_lora)) is False
    # Direct block_pin(SimpleNamespace(...)) retains newest-ComfyUI semantics for standalone callers.
    assert attention_pins.block_pin(
        types.SimpleNamespace(config={"attention": attention_pins.SPARK, "keep_percent": 40})
    ).label == "comfy_kitchen_spark keep=40%"

    with pytest.raises(UnsupportedModelError) as old_exc:
        attention_waiver_preflight.preflight_attention_waivers(
            model_cfg2, {}, topo_cfg2, "TORCH_FLASH", 2,
        )
    old_msg = str(old_exc.value)
    assert "cannot be waived yet" not in old_msg
    old_desc = consent_descriptor.parse(old_msg)
    assert old_desc is not None and old_desc.kind == SOL_KIND
    assert old_desc.memo_context.get("kernel") == "pin:comfy_kitchen_sol:tau=0.6"

    # Granting the exact Sol waiver through the card lets preflight pass on 0.45-style ComfyUI.
    old_cards = consent_pending.pending_cards()
    assert len(old_cards) == 1
    status, _ = consent_routes.handle_action(
        {"action": "accept", "key": old_cards[0]["key"], "id": old_cards[0]["id"]}
    )
    assert status == 200
    attention_waiver_preflight.preflight_attention_waivers(
        model_cfg2, {}, topo_cfg2, "TORCH_FLASH", 2,
    )

    # A Spark-only LoRA on 0.45-style ComfyUI pins nothing and clears the checkpoint's pin of
    # the same block: the pinned checkpoint of above needs no waiver under it, though the
    # grant above does not cover this stack.
    cleared_pins, checkpoint_only = attention_pin_scope._slot_header_pins(
        str(fallback_ckpt), [str(spark_only_lora)], fsdp=False, quant_kind="")
    assert cleared_pins == {} and checkpoint_only is False
    model_spark_lora_only = _model_spec(
        fallback_ckpt, ({"name": spark_only_lora.name, "strength": 1.0},),
        topology_preset="cfg2", world=2,
    )
    attention_waiver_preflight.preflight_attention_waivers(
        model_spark_lora_only, {}, topo_cfg2, "TORCH_FLASH", 2,
    )
    model_override_lora = _model_spec(
        fallback_ckpt, ({"name": fallback_lora.name, "strength": 1.0},),
        topology_preset="cfg2", world=2,
    )
    with pytest.raises(UnsupportedModelError) as lora_exc:
        attention_waiver_preflight.preflight_attention_waivers(
            model_override_lora, {}, topo_cfg2, "TORCH_FLASH", 2,
        )
    lora_desc = consent_descriptor.parse(str(lora_exc.value))
    assert lora_desc is not None
    assert lora_desc.memo_context.get("kernel") == "pin:comfy_kitchen_sol:tau=0.7"

    # 2. On-disk ComfyUI 0.45-style checkout with comfy.ldm.modules.attention NOT imported.
    monkeypatch.delitem(sys.modules, "comfy.ldm.modules.attention", raising=False)
    monkeypatch.delitem(sys.modules, "comfy", raising=False)
    attn_file = env_rig.root / "comfy" / "ldm" / "modules" / "attention.py"
    attn_file.parent.mkdir(parents=True, exist_ok=True)
    attn_file.write_text(
        "def attention_comfy_kitchen_sol(q, k, v, heads, *, tau=1.0, **kwargs):\n"
        "    return None\n",
        encoding="utf-8",
    )
    assert "comfy.ldm.modules.attention" not in sys.modules
    Path(consent_store.MEMO_PATH).unlink(missing_ok=True)
    consent_store.forget_headless()
    consent_pending.clear_all()
    with pytest.raises(UnsupportedModelError) as disk_old_exc:
        attention_waiver_preflight.preflight_attention_waivers(
            model_cfg2, {}, topo_cfg2, "TORCH_FLASH", 2,
        )
    assert "comfy.ldm.modules.attention" not in sys.modules
    disk_old_desc = consent_descriptor.parse(str(disk_old_exc.value))
    assert disk_old_desc is not None
    assert disk_old_desc.memo_context.get("kernel") == "pin:comfy_kitchen_sol:tau=0.6"

    # 3. On-disk ComfyUI 0.48+-style checkout (with spark_topk_ratio): refuses Spark with no card.
    attn_file.write_text(
        "def attention_comfy_kitchen_sol(q, k, v, heads, *, tau=1.0, spark_topk_ratio=0.0, **kwargs):\n"
        "    return None\n",
        encoding="utf-8",
    )
    with pytest.raises(UnsupportedModelError) as disk_new_exc:
        attention_waiver_preflight.preflight_attention_waivers(
            model_cfg2, {}, topo_cfg2, "TORCH_FLASH", 2,
        )
    assert consent_descriptor.parse(str(disk_new_exc.value)) is None
    assert "cannot be waived yet" in str(disk_new_exc.value)
    assert "comfy.ldm.modules.attention" not in sys.modules

    # 4. Loaded ComfyUI 0.48+-style module also refuses Spark with no card.
    new_mod = types.ModuleType("comfy.ldm.modules.attention")

    def _new_sol(q, k, v, heads, *, tau=1.0, spark_topk_ratio=0.0, **kwargs):
        raise AssertionError("not called")

    new_mod.attention_comfy_kitchen_sol = _new_sol  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "comfy.ldm.modules.attention", new_mod)
    with pytest.raises(UnsupportedModelError) as mod_new_exc:
        attention_waiver_preflight.preflight_attention_waivers(
            model_cfg2, {}, topo_cfg2, "TORCH_FLASH", 2,
        )
    assert consent_descriptor.parse(str(mod_new_exc.value)) is None
    assert "cannot be waived yet" in str(mod_new_exc.value)

    # 5. Absent ComfyUI fails closed to Spark refusal with no card.
    monkeypatch.delitem(sys.modules, "comfy.ldm.modules.attention", raising=False)
    attn_file.unlink()
    monkeypatch.setattr(sys, "path", [str(env_rig.root)])
    with pytest.raises(UnsupportedModelError) as absent_exc:
        attention_waiver_preflight.preflight_attention_waivers(
            model_cfg2, {}, topo_cfg2, "TORCH_FLASH", 2,
        )
    assert consent_descriptor.parse(str(absent_exc.value)) is None
    assert "cannot be waived yet" in str(absent_exc.value)
