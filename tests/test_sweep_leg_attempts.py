"""A leg after the cold one that gives no answer re-runs, but not for ever.

A crash, a timeout or a lost poll of the resident twin, the warm leg or the
probe leg says the rig did not answer, so the record stays unsettled and a
resume runs the cell again. The record counts the attempts in a row on the
same question; at the second, it settles as a finding that names the leg and
the count. ``--skip-crashed-references`` also lets a twin's deterministic crash
stand, as it lets a reference's. Every driver call is faked.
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

PIN = {"comfy_commit": "c", "source_digest": "d", "torch": "t", "nccl": "n", "world": 2}


class _Sampler:
    def __init__(self, hosts, path, label=""):
        self.summary, self.read_errors, self.error = {}, {}, ""

    def start(self):
        pass

    def close(self):
        pass


RENDER = (2.0, {"status": {"status_str": "success", "completed": True, "messages": []},
                "outputs": {}}, "", "p")
TIMEOUT = (9.0, None, "timeout", "p")
CRASH = (3.0, {"status": {"status_str": "error", "messages": [
    ["execution_error", {"exception_message": "CUDA error: an illegal memory access",
                         "exception_type": "torch.AcceleratorError"}]]}}, "", "p")


def _cell(reference: dict) -> dict:
    return {"id": "abc123", "template": "t", "session": "cluster", "preset": "uly2+fsdp",
            "mode": "cluster", "attention": "TORCH_FLASH", "label": "render",
            "waiver": False, "waiver_guards": [], "levers": {}, "loras": [],
            "unets": {}, "auto_gate": "first_use", "gpus_per_host": 0, "batch": 1,
            "batch_toggled": False, "batch_node": "", "capacity_risk": False,
            "probe": False, "audio": False, "timeout_s": 10, "reference": reference}


TWIN = {"kind": "resident-leg", "preset": "uly2", "bar": "bit-identical"}


def _run(monkeypatch, tmp_path: Path, answers: list, reference: dict = TWIN) -> dict:
    out = tmp_path / "out"
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    (out / "graphs" / "t.json").write_text(json.dumps({}))
    queue = iter(answers)
    monkeypatch.setattr(run, "Sampler", _Sampler)
    monkeypatch.setattr(run, "queue_and_wait", lambda *args, **kwargs: next(queue))
    monkeypatch.setattr(run, "drain", lambda driver, prompt_id: "drained")
    monkeypatch.setattr(run, "frames_for", lambda output_dir, prefix: [tmp_path / "f.png"])
    monkeypatch.setattr(run, "frame_digests", lambda output_dir, prefix: [])
    monkeypatch.setattr(run, "wait_for_memory", lambda *args, **kwargs: {"cleared": True})
    monkeypatch.setattr(run, "journal_lines", lambda host, since: [])
    monkeypatch.setattr(run, "free_cache", lambda driver: "idle")
    config = {"driver": "http://fake.invalid", "out_dir": out, "comfy_dir": tmp_path,
              "sibling": "", "mem_floor_gib": 0.0, "reference": {"nrms_floor": 0.10}}
    args = type("Args", (), {"timeout_s": 0.0})()
    return run.run_cell(_cell(reference), config, PIN, "client", args)


@pytest.mark.parametrize("answers, leg, outcome", [
    ([RENDER, TIMEOUT, RENDER], "warm", "timeout"),
    ([RENDER, RENDER, CRASH], "resident", "crash"),
])
def test_a_leg_with_no_answer_reruns_once_then_settles_as_a_finding(
        monkeypatch, tmp_path, answers, leg, outcome):
    first = _run(monkeypatch, tmp_path, answers)
    assert first["unanswered"] == {"leg": leg, "outcome": outcome, "attempts": 1}
    assert first["verdict"] == "FINDING" and not run.settled(first)
    # The runner keeps the unsettled attempt before it runs the cell again.
    run.keep_attempt(tmp_path / "out", "abc123")
    second = _run(monkeypatch, tmp_path, answers)
    assert second["unanswered"] == {"leg": leg, "outcome": outcome, "attempts": 2}
    assert f"{leg} leg: {outcome} on 2 attempts in a row" in " ".join(second["findings"])
    assert second["verdict"] == "FINDING" and run.settled(second)


def test_a_probe_leg_that_crashes_counts_the_same_way():
    reference = {"kind": "cell", "cell": "ref", "bar": "step-nrms", "probe_steps": 1}

    def record() -> dict:
        return {"pin": PIN, "graph_digest": "g", "verdict": "FINDING", "observed": "render",
                "cell": {"label": "render", "reference": reference},
                "legs": {"cold": {"outcome": "render"}, "warm": {"outcome": "render"},
                         "probe": {"outcome": "crash"}},
                "findings": ["probe leg: crash"]}

    first = record()
    run.note_unanswered(first, _cell(reference), {})
    assert first["unanswered"] == {"leg": "probe", "outcome": "crash", "attempts": 1}
    assert not run.settled(first)
    second = record()
    run.note_unanswered(second, _cell(reference), first)
    assert second["unanswered"]["attempts"] == 2 and run.settled(second)


def test_an_attempt_on_another_build_starts_the_count_again(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, [RENDER, TIMEOUT, RENDER])
    kept = run.keep_attempt(tmp_path / "out", "abc123")
    older = json.loads(kept.read_text())
    older["pin"] = dict(PIN, source_digest="older")
    kept.write_text(json.dumps(older))
    again = _run(monkeypatch, tmp_path, [RENDER, TIMEOUT, RENDER])
    assert again["unanswered"]["attempts"] == 1 and not run.settled(again)


def test_skip_crashed_references_lets_a_twins_crash_stand(monkeypatch, tmp_path):
    record = _run(monkeypatch, tmp_path, [RENDER, RENDER, CRASH])
    digest = run.graph_digest(tmp_path / "out", "t")
    assert not run.resumable(record, PIN, digest, "render", TWIN)
    assert run.resumable(record, PIN, digest, "render", TWIN, skip_crashed=True)
    # A twin that timed out did not crash: the flag leaves it to the count.
    timed = _run(monkeypatch, tmp_path, [RENDER, RENDER, TIMEOUT])
    assert not run.resumable(timed, PIN, digest, "render", TWIN, skip_crashed=True)


def test_skip_crashed_references_retries_a_twin_crash_a_fresh_fleet_answers(monkeypatch,
                                                                            tmp_path):
    record = _run(monkeypatch, tmp_path, [RENDER, RENDER, CRASH])
    record["legs"]["resident"]["exception_type"] = "MeshAttachError"
    digest = run.graph_digest(tmp_path / "out", "t")
    assert not run.resumable(record, PIN, digest, "render", TWIN, skip_crashed=True)
