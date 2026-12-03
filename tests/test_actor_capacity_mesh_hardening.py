"""Regression tests for capacity slot coverage, config pinning, dual-model compile undo, and layout version parsing."""
from __future__ import annotations

import hashlib
from collections import Counter
from types import SimpleNamespace

import pytest

from dgx_monarch import (
    capacity_agreement,
    capacity_reply,
    config,
    mesh_runtime,
    topology_table,
)
from dgx_monarch.actor import capacity_quote, cgroup_room, partial_load_guard, worker_compile
from dgx_monarch.adapters import int8_linear_layout
from dgx_monarch.nodes import cfg_pair_notice


def _quote(slot: str) -> capacity_quote.RankPrice:
    return capacity_quote.RankPrice(
        slot=slot, verdict=capacity_quote.VERDICT_FITS, rung="stock", checkpoint_bytes=100, use_slab=False,
    )


def test_fleet_agreement_refuses_missing_uncond_slot_when_both_ranks_price_only_cond():
    answers = [
        capacity_agreement.RankAnswer(rank=0, box="a", gpu=0, quotes=(_quote("cond"),)),
        capacity_agreement.RankAnswer(rank=1, box="b", gpu=0, quotes=(_quote("cond"),)),
    ]
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError, match="uncond"):
        capacity_agreement.decide(answers, 2, requested=Counter({"cond": 1, "uncond": 1}))

    split_answers = [
        capacity_agreement.RankAnswer(rank=0, box="a", gpu=0, quotes=(_quote("cond"),)),
        capacity_agreement.RankAnswer(rank=1, box="b", gpu=0, quotes=(_quote("uncond"),)),
    ]
    capacity_agreement.decide(split_answers, 2, requested=Counter({"cond": 1, "uncond": 1}))
    assert capacity_reply.fleet_slot_problem(split_answers, Counter({"cond": 1, "uncond": 1})) is None


def test_pinned_cluster_config_reads_bytes_once_preventing_aba_key_mismatch(tmp_path):
    cfg_file = tmp_path / "cluster.toml"
    body = b'[cluster]\n\n[[hosts]]\nname = "a"\naddress = "tcp://10.0.0.1:26600"\ngpus = 1\n'
    cfg_file.write_bytes(body)
    loaded, digest = mesh_runtime.pinned_cluster_config(
        cfg_file, config.load_cluster_config, mesh_runtime.config_fingerprint, RuntimeError)
    assert loaded.hosts[0].address == "tcp://10.0.0.1:26600"
    assert digest == hashlib.sha256(body).hexdigest()


def test_agree_on_compile_unwraps_successful_second_model_when_first_failed(monkeypatch):
    monkeypatch.setenv("DGXM_COMPILE_DIT", "1")
    monkeypatch.setattr(partial_load_guard, "all_ranks_verdict", lambda _held: 0)

    class _Block:
        forward = "orig"

    block = _Block()
    block.forward = "compiled"
    cond_dm = SimpleNamespace(**{worker_compile._FAILED_ATTR: True, worker_compile._DONE_ATTR: []})
    uncond_dm = SimpleNamespace(**{
        worker_compile._FAILED_ATTR: False,
        worker_compile._DONE_ATTR: [(block, "forward", "orig")],
    })
    cond_p = SimpleNamespace(model=SimpleNamespace(diffusion_model=cond_dm))
    uncond_p = SimpleNamespace(model=SimpleNamespace(diffusion_model=uncond_dm))

    worker_compile.agree_on_compile(cond_p, uncond_p, world=2)
    assert block.forward == "orig"
    assert getattr(uncond_dm, worker_compile._FAILED_ATTR) is True


def test_cfg_pair_notice_scopes_equal_pair_claim_to_tested_checkpoint():
    msg = cfg_pair_notice.text("krea2", "fp8")
    assert "renders this file bytes equal" not in msg
    assert "rendered the tested krea2 fp8 checkpoint bytes equal" in msg


def test_topology_table_notes_match_1_2_mp_threshold():
    for rule in topology_table.AUTO_TABLE:
        if rule.row in (11, 12, 21, 22):
            assert rule.mp_min == 1.2
            assert ">= 1.5 MP" not in rule.note
            assert ">= 1.2 MP" in rule.note


def test_comfy_checkout_version_handles_annotated_assignments(tmp_path):
    ver = tmp_path / "comfyui_version.py"
    ver.write_text('__version__ = "0.46.0"\n__version__: str = "0.47.0"\n', encoding="utf-8")
    assert int8_linear_layout.comfy_checkout_version(tmp_path) == "0.47.0"

    ver.write_text('__version__ = "0.46.0"\n__version__: str = compute()\n', encoding="utf-8")
    assert int8_linear_layout.comfy_checkout_version(tmp_path) is None


def test_cgroup_headroom_supports_legacy_v1_memory_hierarchy(tmp_path):
    proc = tmp_path / "cgroup"
    proc.write_text("4:memory:/worker.slice\n", encoding="utf-8")
    cdir = tmp_path / "sys" / "memory" / "worker.slice"
    cdir.mkdir(parents=True)
    (cdir / "memory.limit_in_bytes").write_text(str(10 << 30))
    (cdir / "memory.usage_in_bytes").write_text(str(6 << 30))
    assert cgroup_room.cgroup_headroom(str(proc), str(tmp_path / "sys")) == 4 << 30


def test_cgroup_headroom_enforces_v1_limit_on_hybrid_host(tmp_path):
    root = tmp_path / "sys"
    proc = tmp_path / "cgroup"
    proc.write_text("0::/user.slice\n4:cpuacct,memory:/worker.slice\n", encoding="utf-8")
    v1_dir = root / "cpuacct,memory" / "worker.slice"
    v1_dir.mkdir(parents=True)
    (v1_dir / "memory.limit_in_bytes").write_text(str(10 << 30))
    (v1_dir / "memory.usage_in_bytes").write_text(str(7 << 30))
    assert cgroup_room.cgroup_headroom(str(proc), str(root)) == 3 << 30

    v2_dir = root / "user.slice"
    v2_dir.mkdir(parents=True)
    (v2_dir / "memory.max").write_text(str(12 << 30))
    (v2_dir / "memory.current").write_text(str(4 << 30))
    assert cgroup_room.cgroup_headroom(str(proc), str(root)) == 3 << 30
