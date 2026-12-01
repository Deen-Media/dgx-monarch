"""A cell is scored only against the reference files its reference's record names.

Every wave saves into ComfyUI's one output folder under the same cell ids, so a
newer wave, or a re-run of the reference, replaces the files an older wave's
record describes. Each rendered leg records the name, size and digest of every
file it saved, and a dependent compares only when the files on disk are those:
otherwise, or when the reference leg did not render, or its record predates
the digests, the compare is unproven (CHECK) and names the reference to
re-render. A selected reference also runs before the dependent that reads it.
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

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

PIN = {"comfy_commit": "c" * 40, "source_digest": "d" * 16, "torch": "2.15.0",
       "nccl": "2.32.3", "world": 2}
REF, DEP = "rrrrrrrrrrrr", "dddddddddddd"


def _png(path: Path, value: int) -> None:
    Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(path)


def _waves(tmp_path: Path) -> tuple[Path, Path]:
    output = tmp_path / "ComfyUI" / "output"  # shared by every wave
    output.mkdir(parents=True)
    wave = tmp_path / "wave-a"
    (wave / "cells").mkdir(parents=True)
    return output, wave


def _reference_record(wave: Path, output: Path, legs: dict | None = None) -> None:
    record = {"cell": {"id": REF}, "pin": PIN, "graph_digest": "G-A", "observed": "render",
              "legs": legs if legs is not None else {
                  "warm": {"outcome": "render", "frames": 1,
                           "frame_digests": run.frame_digests(output, f"sweep_{REF}_warm")}}}
    run.write_record(wave, REF, record)


def _score(output: Path, wave: Path) -> dict:
    record = {"pin": PIN, "graph_digest": "G-A", "findings": [], "notes": [],
              "verdict": "PASS", "legs": {}}
    cell = {"id": DEP, "probe": False, "audio": False,
            "reference": {"kind": "cell", "cell": REF, "bar": "bit-identical"}}
    run._fidelity(record, cell, output, 0.10, wave)
    run.settle_verdict(record)
    return record


def test_a_resumed_wave_scores_against_its_own_reference_files(tmp_path):
    output, wave = _waves(tmp_path)
    _png(output / f"sweep_{REF}_warm_00001_.png", 200)
    _reference_record(wave, output)
    _png(output / f"sweep_{DEP}_warm_00001_.png", 200)
    record = _score(output, wave)
    assert record["fidelity"]["identical"] is True and record["verdict"] == "PASS"


def test_files_another_wave_wrote_under_the_same_cell_id_are_not_scored(tmp_path):
    output, wave = _waves(tmp_path)
    _png(output / f"sweep_{REF}_warm_00001_.png", 200)
    _reference_record(wave, output)
    # Another wave, in its own out directory, re-ran the same reference cell.
    _png(output / f"sweep_{REF}_warm_00001_.png", 40)
    _png(output / f"sweep_{DEP}_warm_00001_.png", 200)
    record = _score(output, wave)
    assert "nrms" not in record["fidelity"] and "not the ones its record names" in \
        record["fidelity"]["error"]
    assert record["verdict"] == "CHECK"


@pytest.mark.parametrize("legs, why", [
    ({"warm": {"outcome": "crash", "frames": 0}}, "did not render"),
    ({}, "did not render"),
    ({"warm": {"outcome": "render", "frames": 1}}, "names no files"),
])
def test_a_reference_leg_with_no_recorded_render_is_not_scored(tmp_path, legs, why):
    output, wave = _waves(tmp_path)
    _png(output / f"sweep_{REF}_warm_00001_.png", 200)  # an earlier render's file
    _reference_record(wave, output, legs)
    _png(output / f"sweep_{DEP}_warm_00001_.png", 200)
    record = _score(output, wave)
    assert why in record["fidelity"]["error"] and record["verdict"] == "CHECK"


def test_a_leg_records_the_files_it_saved(tmp_path, monkeypatch):
    class Sampler:
        def __init__(self, hosts, path, label=""):
            self.summary = {}

        def start(self):
            pass

        def close(self):
            pass

    output = tmp_path / "output"
    output.mkdir()
    _png(output / "sweep_abc_cold_00001_.png", 7)
    rendered = {"status": {"status_str": "success", "completed": True, "messages": []},
                "outputs": {}}
    monkeypatch.setattr(run, "Sampler", Sampler)
    monkeypatch.setattr(run, "queue_and_wait", lambda *args, **kwargs: (1.0, rendered, "", "p"))
    leg = run.run_leg({"id": "abc"}, {"driver": "http://fake", "comfy_dir": tmp_path}, "client",
                      "cold", {}, "sweep_abc_cold", 10.0, [""], tmp_path)
    assert leg["frames"] == 1
    [entry] = leg["frame_digests"]
    assert entry["file"] == "sweep_abc_cold_00001_.png"
    assert entry["bytes"] == (output / entry["file"]).stat().st_size
    assert len(entry["sha256"]) == 64


def test_a_selected_reference_runs_before_the_dependent_listed_ahead_of_it(tmp_path):
    (tmp_path / "graphs").mkdir()
    (tmp_path / "graphs" / "chroma.json").write_text("{}")
    base = {"session": "cluster", "template": "chroma", "sampled_out": False, "label": "render",
            "reference": {"kind": "resident-leg"}, "waiver": False, "waiver_guards": []}
    single = dict(base, id="single01")
    dependent = dict(base, id="cfg01", reference={"kind": "cell", "cell": "single01", "bar": "x"})
    (tmp_path / "cells").mkdir()
    (tmp_path / "cells" / "single01.json").write_text(json.dumps({
        "cell": {"id": "single01", "label": "render", "reference": {"kind": "resident-leg"}},
        "pin": dict(PIN, source_digest="old"), "graph_digest": run.graph_digest(tmp_path, "chroma"),
        "verdict": "PASS", "observed": "render", "legs": {"warm": {"outcome": "render"}}}))
    ordered, pulled, blocked = run.with_stale_references([dependent, single], [single, dependent],
                                                         tmp_path, PIN)
    assert [cell["id"] for cell in ordered] == ["single01", "cfg01"]
    assert pulled == [] and blocked == {}
