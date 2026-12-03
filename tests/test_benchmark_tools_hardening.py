"""Regression tests for sweep, run_matrix, rdma_return_bench, setup_env, and check_artifacts hardening."""
from __future__ import annotations

import hashlib
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark import rdma_return_bench, run_matrix  # noqa: E402
from benchmark.sweep import compare, driver, media, records, report, run  # noqa: E402

from dgx_monarch import consent_pending  # noqa: E402


def test_pending_card_binds_prompt_id_and_sweep_ignores_other_prompts(tmp_path, monkeypatch):
    consent_pending.clear_all()
    ckpt = tmp_path / "m.safetensors"
    ckpt.write_bytes(b"stub")
    fake_server = types.ModuleType("server")
    fake_server.PromptServer = SimpleNamespace(instance=SimpleNamespace(last_prompt_id="prompt-a"))
    monkeypatch.setitem(sys.modules, "server", fake_server)
    card = consent_pending.register_pending(consent_pending.ConsentDescriptor(
        kind="rescue-slab", path=str(ckpt),
        memo_context={"combo_key": "k", "weight_dtype": "default"},
        combo_key="k", artifacts="a", artifact="m.safetensors",
    ))
    assert card is not None and card["prompt_id"] == "prompt-a"
    consent_pending.clear_all()

    cell = {"waiver_guards": ["padded_ring"], "unets": {"u": "m.safetensors"}}
    pending_rows = [
        {"kind": "padded-ring", "class": "K", "artifact": "m.safetensors", "key": "k1", "id": "p-1", "prompt_id": "other"},
    ]
    monkeypatch.setattr(driver, "get", lambda _url, **_kw: {"pending": pending_rows})
    granted = driver.grant_pending_consent("http://fake", cell, prompt_id="mine")
    assert granted["granted"] is False
    dismissed = driver.dismiss_pending_consent("http://fake", cell, prompt_id="mine")
    assert dismissed["dismissed"] == []


def test_run_matrix_rejects_case_mode_and_config_and_replaces_symlink_on_npy_save(tmp_path):
    problems = run_matrix._matrix_problems(
        [{"name": "c1", "mode": "local", "config": "/etc/passwd"}],
        {"mode": "cluster", "config": ""},
    )
    assert any("CLI --mode / --config" in p for p in problems)

    target_outside = tmp_path / "outside.bin"
    target_outside.write_bytes(b"original")
    keep = tmp_path / "latents"
    keep.mkdir()
    (keep / "case1_latent.npy").symlink_to(target_outside)
    run_matrix._save_latent_npy({"case1": {"name": "case1", "latent": torch.zeros(1, 2, 2)}}, str(keep))
    assert target_outside.read_bytes() == b"original"
    assert not (keep / "case1_latent.npy").is_symlink()


def test_sweep_media_and_records_use_unique_temp_siblings_and_validate_cell_dict(tmp_path):
    target = tmp_path / "out.txt"
    seen_partials = []

    def writer(p: str) -> None:
        seen_partials.append(p)
        Path(p).write_text("ok", encoding="utf-8")

    media.write_whole(str(target), writer)
    media.write_whole(str(target), writer)
    assert len(seen_partials) == 2 and seen_partials[0] != seen_partials[1]

    bad_rec = tmp_path / "bad.json"
    bad_rec.write_text('{"cell": "not-a-dict"}', encoding="utf-8")
    assert records.read_record(bad_rec) is None

    good_rec = tmp_path / "good.json"
    records.write_json(good_rec, {"cell": {"id": "a", "session": "local"}})
    assert records.read_record(good_rec) == {"cell": {"id": "a", "session": "local"}}


def test_compare_expands_png_trns_alpha_and_verifies_reference_digest_single_read(tmp_path):
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    img = Image.fromarray(np.full((4, 4, 3), 100, dtype=np.uint8), mode="RGB")
    img.save(p1, transparency=(100, 100, 100))
    img.save(p2, transparency=(200, 200, 200))
    result = compare.compare_frames([p1], [p2])
    assert result["identical"] is False and result["max_abs"] == 255

    raw = p2.read_bytes()
    wrong_digest = [{"file": p2.name, "bytes": len(raw), "sha256": "0" * 64}]
    checked = compare.compare_frames([p1], [p2], expected_reference_digests=wrong_digest)
    assert "changed between check and decode" in checked["error"]

    right_digest = [{"file": p2.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}]
    ok = compare.compare_frames([p1], [p2], expected_reference_digests=right_digest)
    assert "error" not in ok


def test_still_queued_clamps_timeout_and_sleep_to_remaining(monkeypatch):
    timeouts = []
    sleeps = []
    now = [0.0]

    def fake_monotonic():
        return now[0]

    def fake_get(_url, timeout=60.0):
        timeouts.append(timeout)
        now[0] += 0.5
        return {"queue_running": [[1, "p1"]], "queue_pending": []}

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(driver.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(driver.time, "sleep", fake_sleep)
    monkeypatch.setattr(driver, "get", fake_get)

    assert driver._still_queued("http://fake", 2.0) == ["p1"]
    assert all(t <= 2.0 for t in timeouts)
    assert all(s <= 2.0 for s in sleeps)


def test_report_build_tracks_mixed_pins_and_per_row_pins():
    r1 = {"cell": {"id": "c1", "label": "render", "template": "t", "preset": "p", "attention": "a", "session": "local"},
          "pin": {"source_digest": "aaa"}, "legs": {}, "verdict": "PASS"}
    r2 = {"cell": {"id": "c2", "label": "render", "template": "t", "preset": "p", "attention": "a", "session": "local"},
          "pin": {"source_digest": "bbb"}, "legs": {}, "verdict": "PASS"}
    payload = report.build([r1, r2], "local")
    assert payload["pin"]["mixed"] is True
    assert payload["pin"]["count"] == 2
    assert [row["pin"]["source_digest"] for row in payload["rows"]] == ["aaa", "bbb"]
    assert "## mixed build pins" in report.render(payload)


def test_archive_naming_does_not_overwrite_existing_file_when_gaps_exist(tmp_path):
    cells = tmp_path / "cells"
    cells.mkdir()
    (cells / "c1.attempt2.json").write_text("keep-me", encoding="utf-8")
    (cells / "c1.json").write_text("new-attempt", encoding="utf-8")
    kept = run.keep_attempt(tmp_path, "c1")
    assert kept.name == "c1.attempt3.json"
    assert (cells / "c1.attempt2.json").read_text(encoding="utf-8") == "keep-me"


def test_run_leg_uses_prompt_history_outputs_when_present(tmp_path, monkeypatch):
    class Sampler:
        def __init__(self, *_a, **_kw):
            self.summary = {}

        def start(self):
            pass

        def close(self):
            pass

    output = tmp_path / "output"
    output.mkdir()
    Image.new("RGB", (4, 4), (10, 20, 30)).save(output / "sweep_c1_cold_00001_.png")
    Image.new("RGB", (4, 4), (40, 50, 60)).save(output / "sweep_c1_cold_00002_.png")
    rendered = {
        "status": {"status_str": "success", "completed": True, "messages": []},
        "outputs": {"9": {"images": [{"filename": "sweep_c1_cold_00002_.png", "subfolder": "", "type": "output"}]}},
    }
    monkeypatch.setattr(run, "Sampler", Sampler)
    monkeypatch.setattr(run, "queue_and_wait", lambda *_a, **_kw: (1.0, rendered, "", "pid-1"))
    leg = run.run_leg({"id": "c1"}, {"driver": "http://fake", "comfy_dir": tmp_path}, "client",
                      "cold", {}, "sweep_c1_cold", 10.0, [""], tmp_path)
    assert leg["prompt_id"] == "pid-1"
    assert leg["frames"] == 1
    assert [d["file"] for d in leg["frame_digests"]] == ["sweep_c1_cold_00002_.png"]


def test_rdma_return_bench_rejects_bool_repeats_and_inconsistent_min_median_max():
    base_strata = [
        {"cycle": c, "owner_rank": r, "first_use_total_s": 0.2,
         "warm": {"8": {"n": 1, "min_total_s": 0.1, "median_total_s": 0.2, "max_total_s": 0.3}}}
        for c in (0, 1) for r in (0, 1)
    ]
    good = {"timing": {"sizes_mib": [8], "warm_repeats": 1}, "timing_summary": base_strata}
    rdma_return_bench.require_plan_complete(good)

    bad_bool = {"timing": {"sizes_mib": [8], "warm_repeats": True}, "timing_summary": base_strata}
    with pytest.raises(rdma_return_bench.QualificationRefused):
        rdma_return_bench.require_plan_complete(bad_bool)

    bad_order_strata = [
        {"cycle": c, "owner_rank": r, "first_use_total_s": 0.2,
         "warm": {"8": {"n": 1, "min_total_s": 0.5, "median_total_s": 0.2, "max_total_s": 0.3}}}
        for c in (0, 1) for r in (0, 1)
    ]
    with pytest.raises(rdma_return_bench.QualificationRefused):
        rdma_return_bench.require_plan_complete({"timing": {"sizes_mib": [8], "warm_repeats": 1},
                                                 "timing_summary": bad_order_strata})


def test_setup_env_validates_dgxm_sibling_before_setup_base(tmp_path):
    res = subprocess.run(
        ["bash", str(REPO / "scripts/setup_env.sh"), "--worker"],
        capture_output=True, text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "DGXM_SIBLING": "not-an-ip"},
    )
    assert res.returncode == 1
    assert "DGXM_SIBLING must be the other box's fabric IP" in res.stderr
    assert not (tmp_path / "monarch-env").exists()


def test_check_artifacts_sync_respects_strict_flag(tmp_path):
    manifest = tmp_path / "manifest.json"
    res = subprocess.run(
        [sys.executable, str(REPO / "tools/check_artifacts.py"),
         "--manifest", str(manifest), "--sync", "--strict"],
        capture_output=True, text=True,
    )
    assert manifest.is_file()
    # If any template artifact is pending, --sync --strict must fail non-zero instead of returning 0.
    if "pending:" in res.stdout:
        assert res.returncode == 1
    else:
        assert res.returncode == 0
