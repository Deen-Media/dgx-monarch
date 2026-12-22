"""An FSDP cell keeps its verdict only when its resident twin hit a capacity wall.

The resident leg is the cell's reference, the same preset without the shards,
and a capacity wall there is the reason the FSDP row exists, so a cell whose
twin refuses for capacity keeps its verdict with no fidelity number. Any other
answer of the twin is a finding, and a twin that crashed, timed out or lost
its poll leaves the bar unanswered, so a resume runs the cell again, until
the attempt rule settles it (test_sweep_leg_attempts.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.sweep import run  # noqa: E402


class _Sampler:
    def __init__(self, hosts, path, label=""):
        self.summary, self.read_errors, self.error = {}, {}, ""

    def start(self):
        pass

    def close(self):
        pass


def _answer(outcome: str, message: str = ""):
    if outcome == "render":
        return 2.0, {"status": {"status_str": "success", "completed": True, "messages": []},
                     "outputs": {}}, "", "p"
    if outcome == "timeout":
        return 9.0, None, "timeout", "p"
    return 3.0, {"status": {"status_str": "error", "messages": [
        ["execution_error", {"exception_message": message}]]}}, "", "p"


def _run(monkeypatch, tmp_path, resident: tuple[str, str]) -> dict:
    out = tmp_path / "out"
    (out / "graphs").mkdir(parents=True)
    (out / "graphs" / "t.json").write_text(json.dumps({}))
    cell = {"id": "abc123", "template": "t", "session": "cluster", "preset": "uly2+fsdp",
            "mode": "cluster", "attention": "TORCH_FLASH", "label": "render",
            "waiver": False, "waiver_guards": [], "levers": {}, "loras": [],
            "unets": {}, "auto_gate": "first_use", "gpus_per_host": 0, "batch": 1,
            "batch_toggled": False, "batch_node": "", "capacity_risk": False,
            "probe": False, "audio": False, "timeout_s": 10,
            "reference": {"kind": "resident-leg", "preset": "uly2", "bar": "bit-identical"}}
    answers = iter([_answer("render"), _answer("render"), _answer(*resident)])
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"a frame the record hashes")
    monkeypatch.setattr(run, "Sampler", _Sampler)
    monkeypatch.setattr(run, "queue_and_wait", lambda *args, **kwargs: next(answers))
    monkeypatch.setattr(run, "drain", lambda driver, prompt_id: "drained")
    monkeypatch.setattr(run, "frames_for", lambda output_dir, prefix: [frame])
    monkeypatch.setattr(run, "wait_for_memory", lambda *args, **kwargs: {"cleared": True})
    monkeypatch.setattr(run, "journal_lines", lambda host, since: [])
    monkeypatch.setattr(run, "free_cache", lambda driver: "idle")
    config = {"driver": "http://fake.invalid", "out_dir": out, "comfy_dir": tmp_path,
              "sibling": "", "mem_floor_gib": 0.0, "reference": {"nrms_floor": 0.10}}
    args = type("Args", (), {"timeout_s": 0.0})()
    return run.run_cell(cell, config, {}, "client", args)


@pytest.mark.parametrize("resident", [
    ("refuse", "[dgxm:C] the stock load needs more memory than this box holds"),
    ("refuse", "activation footprint preflight refuses the render at this size"),
])
def test_a_twin_that_hits_a_capacity_wall_keeps_the_verdict(monkeypatch, tmp_path, resident):
    record = _run(monkeypatch, tmp_path, resident)
    assert record["legs"]["resident"]["outcome"] != "render"
    assert record["verdict"] == "PASS" and record["findings"] == []
    assert record["fidelity"] == {"skipped": f"resident reference "
                                             f"{record['legs']['resident']['outcome']}"}
    assert run.settled(record)


@pytest.mark.parametrize("resident, outcome", [
    (("crash", "CUDA error: an illegal memory access was encountered"), "crash"),
    (("timeout", ""), "timeout"),
])
def test_a_twin_that_crashed_or_timed_out_is_a_finding_that_runs_again(
        monkeypatch, tmp_path, resident, outcome):
    record = _run(monkeypatch, tmp_path, resident)
    assert record["legs"]["resident"]["outcome"] == outcome
    assert record["verdict"] == "FINDING"
    assert f"resident leg: {outcome}" in record["findings"]
    assert record["fidelity"] == {"skipped": f"resident reference {outcome}"}
    assert not run.settled(record)


def test_a_twin_that_refuses_k_after_the_cells_waiver_reads_check(monkeypatch, tmp_path):
    # A waiver cell on an FSDP preset: the cold leg refuses class K, the card is
    # granted and the waived and warm legs render, but the grant does not carry
    # to the twin's preset, which refuses class K again. Nothing was compared.
    from dgx_monarch.refusal import GUARDS

    guard = "sol_attn:checkpoint_pin"
    out = tmp_path / "out"
    (out / "graphs").mkdir(parents=True)
    (out / "graphs" / "t.json").write_text(json.dumps({}))
    cell = {"id": "abc123", "template": "t", "session": "cluster", "preset": "uly2+fsdp",
            "mode": "cluster", "attention": "TORCH_FLASH", "label": "refuse:K",
            "waiver": True, "waiver_guards": [guard], "levers": {}, "loras": [],
            "unets": {}, "auto_gate": "first_use", "gpus_per_host": 0, "batch": 1,
            "batch_toggled": False, "batch_node": "", "capacity_risk": False,
            "probe": False, "audio": False, "timeout_s": 10,
            "reference": {"kind": "resident-leg", "preset": "uly2", "bar": "bit-identical"}}
    refused = _answer("refuse", "[dgxm:K] pinned kernel")
    answers = iter([refused, _answer("render"), _answer("render"), refused])
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"a frame the record hashes")
    monkeypatch.setattr(run, "Sampler", _Sampler)
    monkeypatch.setattr(run, "queue_and_wait", lambda *args, **kwargs: next(answers))
    monkeypatch.setattr(run, "grant_pending_consent", lambda driver, cell, *, prompt_id: {
        "granted": True, "key": GUARDS[guard].consent_kind})
    monkeypatch.setattr(run, "frames_for", lambda output_dir, prefix: [frame])
    monkeypatch.setattr(run, "wait_for_memory", lambda *args, **kwargs: {"cleared": True})
    monkeypatch.setattr(run, "journal_lines", lambda host, since: [])
    monkeypatch.setattr(run, "free_cache", lambda driver: "idle")
    config = {"driver": "http://fake.invalid", "out_dir": out, "comfy_dir": tmp_path,
              "sibling": "", "mem_floor_gib": 0.0, "reference": {"nrms_floor": 0.10}}
    record = run.run_cell(cell, config, {}, "client", type("Args", (), {"timeout_s": 0.0})())
    assert [record["legs"][name]["outcome"] for name in ("cold", "waived", "warm", "resident")] \
        == ["refuse:K", "render", "render", "refuse:K"]
    assert record["verdict"] == "CHECK"
    assert any(line.startswith("reference compare: ") and "resident twin" in line
               for line in record["findings"])
    assert record["fidelity"] == {"skipped": "resident reference refuse:K"}


def test_a_twin_that_refuses_another_class_is_a_finding_that_stays(monkeypatch, tmp_path):
    record = _run(monkeypatch, tmp_path, ("refuse", "[dgxm:P] this preset refuses the model"))
    assert record["legs"]["resident"]["outcome"] == "refuse:P"
    assert record["verdict"] == "FINDING" and "resident leg: refuse:P" in record["findings"]
    assert run.settled(record)


@pytest.mark.parametrize("resident", [
    ("refuse", "[dgxm:C] the stock load needs more memory than this box holds"),
    ("refuse", "activation footprint preflight refuses the render at this size"),
])
def test_a_capacity_twin_records_its_reason_in_notes_with_no_fidelity_number(
        monkeypatch, tmp_path, resident):
    record = _run(monkeypatch, tmp_path, resident)
    outcome = record["legs"]["resident"]["outcome"]
    assert record["verdict"] == "PASS" and record["findings"] == []
    assert f"resident reference {outcome}" in record["notes"]
    assert "nrms" not in record["fidelity"] and "identical" not in record["fidelity"]
    assert record["fidelity"] == {"skipped": f"resident reference {outcome}"}


@pytest.mark.parametrize("leg_name", ["warm", "probe"])
def test_warm_and_probe_refuse_k_after_waiver_record_separate_notes(
        monkeypatch, tmp_path, leg_name):
    from dgx_monarch.refusal import GUARDS

    guard = "sol_attn:checkpoint_pin"
    out = tmp_path / "out"
    (out / "graphs").mkdir(parents=True)
    (out / "graphs" / "t.json").write_text(json.dumps({}))
    cell = {"id": "abc123", "template": "t", "session": "cluster", "preset": "uly2",
            "mode": "cluster", "attention": "TORCH_FLASH", "label": "refuse:K",
            "waiver": True, "waiver_guards": [guard], "levers": {}, "loras": [],
            "unets": {}, "auto_gate": "first_use", "gpus_per_host": 0, "batch": 1,
            "batch_toggled": False, "batch_node": "", "capacity_risk": False,
            "probe": leg_name == "probe", "audio": False, "timeout_s": 10,
            "reference": {"kind": "none", "bar": "reference",
                          **({"probe_steps": 1} if leg_name == "probe" else {})}}
    refused = _answer("refuse", "[dgxm:K] pinned kernel")
    seq = [refused, _answer("render"), refused] if leg_name == "warm" else [
        refused, _answer("render"), _answer("render"), refused]
    answers = iter(seq)
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"a frame the record hashes")
    monkeypatch.setattr(run, "Sampler", _Sampler)
    monkeypatch.setattr(run, "queue_and_wait", lambda *args, **kwargs: next(answers))
    monkeypatch.setattr(run, "grant_pending_consent", lambda driver, cell, *, prompt_id: {
        "granted": True, "key": GUARDS[guard].consent_kind})
    monkeypatch.setattr(run, "frames_for", lambda output_dir, prefix: [frame])
    monkeypatch.setattr(run, "wait_for_memory", lambda *args, **kwargs: {"cleared": True})
    monkeypatch.setattr(run, "journal_lines", lambda host, since: [])
    monkeypatch.setattr(run, "free_cache", lambda driver: "idle")
    config = {"driver": "http://fake.invalid", "out_dir": out, "comfy_dir": tmp_path,
              "sibling": "", "mem_floor_gib": 0.0, "reference": {"nrms_floor": 0.10}}
    record = run.run_cell(cell, config, {}, "client", type("Args", (), {"timeout_s": 0.0})())
    assert f"{leg_name} leg refused K again after the waiver" in record["notes"]
    assert record["verdict"] == "PASS" and record["findings"] == []
