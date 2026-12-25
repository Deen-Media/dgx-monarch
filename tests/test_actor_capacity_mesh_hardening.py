"""Regression tests for capacity slot coverage, dual-model compile undo, and layout version parsing.

The cluster.toml single read is pinned in tests/test_cluster_config_single_read.py.
"""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import pytest

from dgx_monarch import (
    capacity_agreement,
    capacity_reply,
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
    # The split shape stands only under the split CFG preset, where each rank holds one slot.
    owners = {"cond": 0, "uncond": 1}
    capacity_agreement.decide(split_answers, 2, requested=Counter({"cond": 1, "uncond": 1}), owners=owners)
    assert capacity_reply.fleet_slot_problem(split_answers, Counter({"cond": 1, "uncond": 1}), owners) is None
    assert capacity_reply.fleet_slot_problem(split_answers, Counter({"cond": 1, "uncond": 1})) is not None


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

    warnings: list[str] = []
    monkeypatch.setattr(worker_compile, "log", SimpleNamespace(
        warning=lambda text, *args: warnings.append(text % args if args else text)))
    worker_compile.agree_on_compile(cond_p, uncond_p, world=2)
    assert block.forward == "orig"
    assert getattr(uncond_dm, worker_compile._FAILED_ATTR) is True
    # This rank's own compile failed: the line it logs as it unwraps its other model must hold here too.
    assert len(warnings) == 1 and "a rank could not compile" in warnings[0] and "peer" not in warnings[0]


def test_cfg_pair_notice_scopes_equal_pair_claim_to_tested_checkpoint():
    msg = cfg_pair_notice.text("krea2", "fp8")
    assert "renders this file bytes equal" not in msg
    # The checkpoint and the size the reading took, so a user can tell whether it covers their file.
    assert "rendered the tested Krea2 Turbo FP8 checkpoint at 1536 square bytes equal" in msg
    assert "Turbo FP8" in msg and "1536" in msg
    for family, kind in cfg_pair_notice._BYTES_EQUAL_ULYSSES:
        tested = cfg_pair_notice._BYTES_EQUAL_ULYSSES[family, kind][2]
        assert "checkpoint at " in tested and any(ch.isdigit() for ch in tested.split(" at ")[1])
        assert " to " not in tested.split(" at ", 1)[1]
        assert tested in cfg_pair_notice.text(family, kind)
    for kind in ("fp8", "int8"):
        chroma = cfg_pair_notice.text("chroma", kind)
        assert "1152, 1216 and 1280 square" in chroma
        assert "1152 to 1280" not in chroma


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


def test_cgroup_headroom_enforces_tighter_v1_ancestor_and_missing_usage_fails_closed(
        tmp_path, monkeypatch):
    monkeypatch.setattr(cgroup_room, "_WARNED", set(), raising=False)
    root = tmp_path / "sys"
    proc = tmp_path / "cgroup"
    proc.write_text("0::/user.slice\n4:memory:/parent/worker.slice\n", encoding="utf-8")

    # Tighter v1 ancestor (6 GiB - 4 GiB = 2 GiB) wins over child v1 (4 GiB) and v2 (8 GiB).
    parent_dir = root / "memory" / "parent"
    child_dir = parent_dir / "worker.slice"
    child_dir.mkdir(parents=True)
    (parent_dir / "memory.limit_in_bytes").write_text(str(6 << 30))
    (parent_dir / "memory.usage_in_bytes").write_text(str(4 << 30))
    (child_dir / "memory.limit_in_bytes").write_text(str(10 << 30))
    (child_dir / "memory.usage_in_bytes").write_text(str(6 << 30))
    v2_dir = root / "user.slice"
    v2_dir.mkdir(parents=True)
    (v2_dir / "memory.max").write_text(str(12 << 30))
    (v2_dir / "memory.current").write_text(str(4 << 30))
    assert cgroup_room.cgroup_headroom(str(proc), str(root)) == 2 << 30

    # Absent usage beside the finite ancestor limit fails closed to 0.
    (parent_dir / "memory.usage_in_bytes").unlink()
    assert cgroup_room.cgroup_headroom(str(proc), str(root)) == 0

    # Absent v1 memory controller mount with no v2 limit returns None.
    proc_no_mount = tmp_path / "cgroup_nomount"
    proc_no_mount.write_text("4:memory:/unmounted\n", encoding="utf-8")
    assert cgroup_room.cgroup_headroom(str(proc_no_mount), str(tmp_path / "empty_sys")) is None
