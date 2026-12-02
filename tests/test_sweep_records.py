"""A sweep cell record is on disk whole or not at all, and a cut one stops nothing.

A box can lose power without warning and a long wave writes thousands of
records, so a kill or a power cut during a write must leave the old record or
the new one. A record cut short before writes were whole, or edited by hand,
reads as unsettled: the resume keeps it aside under a name no reader globs
and runs the cell again, a dependent names it, and the report lists it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.sweep import report, run  # noqa: E402

PIN = {"comfy_commit": "c", "source_digest": "d", "torch": "t", "nccl": "n", "world": 2}


def _cut(path: Path) -> None:
    path.write_text(path.read_text()[:17])


def test_a_write_that_dies_part_way_leaves_the_settled_record(tmp_path, monkeypatch):
    run.write_record(tmp_path, "abc", {"verdict": "PASS"})
    path = tmp_path / "cells" / "abc.json"
    good = path.read_text()

    def dies(_descriptor):
        raise KeyboardInterrupt

    monkeypatch.setattr(run.os, "fsync", dies)
    with pytest.raises(KeyboardInterrupt):
        run.write_record(tmp_path, "abc", {"verdict": "FINDING", "findings": ["x" * 50]})
    monkeypatch.undo()
    assert path.read_text() == good
    # The half-written sibling is no record: no reader's glob takes it.
    assert sorted(p.name for p in (tmp_path / "cells").glob("*.json")) == ["abc.json"]


def test_a_cut_record_is_kept_aside_and_reads_as_no_record(tmp_path):
    run.write_record(tmp_path, "abc", {"verdict": "PASS", "observed": "render"})
    _cut(tmp_path / "cells" / "abc.json")
    assert run.current_record(tmp_path, "abc") == {}
    kept = sorted(p.name for p in (tmp_path / "cells").iterdir())
    assert kept == ["abc.json.unreadable1"]
    assert not list((tmp_path / "cells").glob("*.json"))


def _cells(tmp_path: Path) -> tuple[dict, dict]:
    (tmp_path / "graphs").mkdir()
    (tmp_path / "graphs" / "chroma.json").write_text("{}")
    base = {"session": "cluster", "template": "chroma", "sampled_out": False, "label": "render",
            "reference": {"kind": "resident-leg"}, "waiver": False, "waiver_guards": []}
    single = dict(base, id="single01")
    dependent = dict(base, id="cfg01", reference={"kind": "cell", "cell": "single01", "bar": "x"})
    return single, dependent


def test_a_cut_reference_record_does_not_stop_the_resume_plan(tmp_path):
    single, dependent = _cells(tmp_path)
    run.write_record(tmp_path, "single01", {"pin": PIN, "observed": "render"})
    _cut(tmp_path / "cells" / "single01.json")
    ordered, pulled, blocked = run.with_stale_references([dependent], [single, dependent],
                                                         tmp_path, PIN)
    assert [cell["id"] for cell in ordered] == ["single01", "cfg01"]
    assert pulled == ["single01"] and blocked == {}


def test_a_dependent_names_a_cut_reference_record(tmp_path):
    run.write_record(tmp_path, "single01", {"pin": PIN, "observed": "render"})
    _cut(tmp_path / "cells" / "single01.json")
    why = run.stale_reference({"pin": PIN, "graph_digest": "g"},
                              {"kind": "cell", "cell": "single01"}, tmp_path)
    assert "single01" in why and "cannot be read" in why


def _record(cell_id: str) -> dict:
    return {"cell": {"id": cell_id, "label": "render", "template": "flux_dev", "preset": "uly2",
                     "attention": "TORCH_FLASH", "session": "cluster"},
            "pin": dict(PIN, driver="http://127.0.0.1:8191"), "verdict": "PASS",
            "observed": "render", "legs": {"cold": {"outcome": "render", "wall_s": 1.0}},
            "findings": [], "fidelity": {}}


def test_the_report_lists_a_cut_record_and_reports_the_rest(tmp_path, capsys):
    out = tmp_path / "out"
    run.write_record(out, "aaaaaaaaaaaa", _record("aaaaaaaaaaaa"))
    run.write_record(out, "bbbbbbbbbbbb", _record("bbbbbbbbbbbb"))
    _cut(out / "cells" / "bbbbbbbbbbbb.json")
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      'attach_pace_s = 1.0\n')
    assert report.main(["--config", str(config), "--session", "cluster"]) == 0
    text = (out / "summary_cluster.md").read_text()
    payload = json.loads((out / "summary_cluster.json").read_text())
    assert "aaaaaaaaaaaa" in text and payload["unreadable"] == ["bbbbbbbbbbbb.json"]
    assert "## unreadable records" in text and "bbbbbbbbbbbb.json" in text
