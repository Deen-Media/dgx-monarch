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


def _file_entry(name: str) -> dict:
    return {"filename": name, "subfolder": "", "type": "output"}


def _png(path: Path, value: int) -> None:
    Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(path)


def _waves(tmp_path: Path) -> tuple[Path, Path]:
    output = tmp_path / "ComfyUI" / "output"  # shared by every wave
    output.mkdir(parents=True)
    wave = tmp_path / "wave-a"
    (wave / "cells").mkdir(parents=True)
    return output, wave


def _prefix_digests(output: Path, prefix: str) -> list[dict]:
    """A leg's record of every file under its prefix: what a leg whose history names no file records."""
    return run.file_digests(run.leg_files(None, output, prefix))


def _reference_record(wave: Path, output: Path, legs: dict | None = None) -> None:
    record = {"cell": {"id": REF}, "pin": PIN, "graph_digest": "G-A", "observed": "render",
              "legs": legs if legs is not None else {
                  "warm": {"outcome": "render", "frames": 1,
                           "frame_digests": _prefix_digests(output, f"sweep_{REF}_warm")}}}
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
    import hashlib

    class Sampler:
        def __init__(self, hosts, path, label=""):
            self.summary = {}

        def start(self):
            pass

        def close(self):
            pass

    output = tmp_path / "output"
    output.mkdir()
    stale = output / "sweep_abc_cold_00001_.png"
    target = output / "sweep_abc_cold_00002_.png"
    _png(stale, 10)
    assert stale.exists() and not target.exists()
    written: dict[str, bytes] = {}

    def run_queue(*_args, **_kwargs):
        assert not target.exists()
        _png(target, 77)
        written["raw"] = target.read_bytes()
        rendered = {
            "status": {"status_str": "success", "completed": True, "messages": []},
            "outputs": {"9": {"images": [_file_entry(target.name)]}},
        }
        return 1.0, rendered, "", "p-origin"

    monkeypatch.setattr(run, "Sampler", Sampler)
    monkeypatch.setattr(run, "queue_and_wait", run_queue)
    leg = run.run_leg({"id": "abc"}, {"driver": "http://fake", "comfy_dir": tmp_path}, "client",
                      "cold", {}, "sweep_abc_cold", 10.0, [""], tmp_path)
    expected = {"file": target.name, "bytes": len(written["raw"]),
                "sha256": hashlib.sha256(written["raw"]).hexdigest()}
    assert leg["prompt_id"] == "p-origin"
    assert leg["frames"] == 1
    assert leg["frame_digests"] == [expected]


def test_a_leg_with_audio_writes_targets_during_queue_and_ignores_stale_siblings(
        tmp_path, monkeypatch):
    import hashlib

    output, _wave = _waves(tmp_path)
    _png(output / "sweep_c2_warm_00001_.png", 10)
    (output / "sweep_c2_warm_00001_.flac").write_bytes(b"stale-audio")
    frame_target = output / "sweep_c2_warm_00002_.png"
    audio_target = output / "sweep_c2_warm_00002_.flac"
    assert not frame_target.exists() and not audio_target.exists()
    written: dict[str, bytes] = {}

    def run_queue(*_args, **_kwargs):
        assert not frame_target.exists() and not audio_target.exists()
        _png(frame_target, 88)
        audio_target.write_bytes(b"fresh-synthetic-audio")
        written["frame"] = frame_target.read_bytes()
        written["audio"] = audio_target.read_bytes()
        rendered = {
            "status": {"status_str": "success", "completed": True, "messages": []},
            "outputs": {
                "9": {"images": [_file_entry(frame_target.name)]},
                "10": {"audio": [_file_entry(audio_target.name)]},
            },
        }
        return 1.0, rendered, "", "p-av-origin"

    monkeypatch.setattr(run, "Sampler", _Sampler)
    monkeypatch.setattr(run, "queue_and_wait", run_queue)
    leg = run.run_leg({"id": "c2"}, {"driver": "http://fake", "comfy_dir": tmp_path / "ComfyUI"},
                      "client", "warm", {}, "sweep_c2_warm", 10.0, [""], tmp_path)
    assert leg["prompt_id"] == "p-av-origin"
    assert leg["frames"] == 1
    assert leg["frame_digests"] == [
        {"file": frame_target.name, "bytes": len(written["frame"]),
         "sha256": hashlib.sha256(written["frame"]).hexdigest()},
        {"file": audio_target.name, "bytes": len(written["audio"]),
         "sha256": hashlib.sha256(written["audio"]).hexdigest()},
    ]


@pytest.mark.parametrize("outputs, expected, expected_frames", [
    ({"9": {"images": [_file_entry("sweep_c3_warm_00002_.png")]}},
     ["sweep_c3_warm_00002_.png", "sweep_c3_warm_00001_.flac", "sweep_c3_warm_00002_.flac"], 1),
    ({"10": {"audio": [_file_entry("sweep_c3_warm_00002_.flac")]}},
     ["sweep_c3_warm_00001_.png", "sweep_c3_warm_00002_.png", "sweep_c3_warm_00002_.flac"], 2),
])
def test_unnamed_per_kind_prefix_fallback_keeps_named_kind_exact(
        tmp_path, monkeypatch, outputs, expected, expected_frames):
    output, _wave = _waves(tmp_path)
    _png(output / "sweep_c3_warm_00001_.png", 7)
    _png(output / "sweep_c3_warm_00002_.png", 9)
    (output / "sweep_c3_warm_00001_.flac").write_bytes(b"audio-1")
    (output / "sweep_c3_warm_00002_.flac").write_bytes(b"audio-2")
    leg = _run_leg(tmp_path, monkeypatch, "c3", outputs)
    assert [entry["file"] for entry in leg["frame_digests"]] == expected
    assert leg["frames"] == expected_frames


def _pair(tmp_path: Path) -> tuple[dict, dict, Path, Path]:
    out, output = tmp_path / "out", tmp_path / "output"
    (out / "graphs").mkdir(parents=True)
    (out / "graphs" / "chroma.json").write_text("{}")
    output.mkdir()
    base = {"session": "cluster", "template": "chroma", "sampled_out": False, "label": "render",
            "reference": {"kind": "resident-leg"}, "waiver": False, "waiver_guards": [],
            "probe": False}
    single = dict(base, id="single01")
    dependent = dict(base, id="cfg01", reference={"kind": "cell", "cell": "single01", "bar": "x"})
    return single, dependent, out, output


def _settled_reference(out: Path, output: Path, digests: bool) -> None:
    _png(output / "sweep_single01_warm_00001_.png", 90)
    warm = {"outcome": "render", "frames": 1}
    if digests:
        warm["frame_digests"] = _prefix_digests(output, "sweep_single01_warm")
    run.write_record(out, "single01", {
        "cell": {"id": "single01", "label": "render", "reference": {"kind": "resident-leg"}},
        "pin": PIN, "graph_digest": run.graph_digest(out, "chroma"), "verdict": "PASS",
        "observed": "render", "legs": {"cold": {"outcome": "render"}, "warm": warm}})


@pytest.mark.parametrize("digests, moved", [(False, False), (True, True)])
def test_a_reference_whose_record_cannot_vouch_for_its_files_is_pulled_in_first(
        tmp_path, digests, moved):
    single, dependent, out, output = _pair(tmp_path)
    _settled_reference(out, output, digests)
    if moved:
        _png(output / "sweep_single01_warm_00001_.png", 10)  # another wave wrote it since
    rerender = run.references_to_rerender([dependent], [single, dependent], out, output)
    assert list(rerender) == ["single01"]
    ordered, pulled, blocked = run.with_stale_references(
        [dependent], [single, dependent], out, PIN, rerender=rerender)
    assert [cell["id"] for cell in ordered] == ["single01", "cfg01"] and pulled == ["single01"]
    assert blocked == {}


def test_a_reference_whose_files_its_record_names_is_left_to_resume(tmp_path):
    single, dependent, out, output = _pair(tmp_path)
    _settled_reference(out, output, digests=True)
    assert run.references_to_rerender([dependent], [single, dependent], out, output) == {}


def test_the_runner_renders_such_a_reference_again_before_its_dependent(tmp_path, monkeypatch):
    single, dependent, out, output = _pair(tmp_path)
    (out / "cells.jsonl").write_text("\n".join(json.dumps(dict(cell, klass="image", levers={},
                                                             preset="uly2", mode="cluster"))
                                               for cell in (single, dependent)))
    _settled_reference(out, output, digests=False)
    # The dependent already settled at CHECK against those files; it runs again
    # once its reference renders again.
    run.write_record(out, "cfg01", {
        "cell": {"id": "cfg01", "label": "render", "reference": dependent["reference"]},
        "pin": PIN, "graph_digest": run.graph_digest(out, "chroma"), "verdict": "CHECK",
        "observed": "render", "legs": {"cold": {"outcome": "render"}}})
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path}"\n')
    ran: list[str] = []

    def run_cell(cell, *_args, **_kwargs):
        ran.append(cell["id"])
        return {"cell": cell, "observed": "render", "verdict": "PASS", "findings": [],
                "legs": {"cold": {"outcome": "render"}}}

    from benchmark.sweep import driver

    def no_network(*_args, **_kwargs):
        raise AssertionError("a test reached the network")

    monkeypatch.setattr(driver, "_open", no_network)
    monkeypatch.setattr(run, "session_pin", lambda config: PIN)
    monkeypatch.setattr(run, "others_queued", lambda *_args, **_kwargs: "")
    monkeypatch.setattr(run, "recycle", lambda driver: "ok")
    monkeypatch.setattr(run, "reset_fleet", lambda *args, **kwargs: {"recycle": "ok"})
    monkeypatch.setattr(run.SessionWatch, "mesh_block", lambda self: {})
    monkeypatch.setattr(run, "probe_transport", lambda *args, **kwargs: "cluster")
    monkeypatch.setattr(run, "run_cell", run_cell)
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    assert run.main(["--config", str(config), "--session", "cluster", "--cells", "cfg01"]) == 0
    assert ran == ["single01", "cfg01"]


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


# One listing serves the record, the reference check and the compare: frames and
# audio, by the names the record holds.


class _Sampler:
    def __init__(self, *_args, **_kwargs):
        self.summary = {}

    def start(self):
        pass

    def close(self):
        pass


def _run_leg(tmp_path: Path, monkeypatch, cell_id: str, outputs: dict, out: Path | None = None) -> dict:
    """One rendered warm leg through run_leg, with ComfyUI's history faked as ``outputs``."""
    rendered = {"status": {"status_str": "success", "completed": True, "messages": []},
                "outputs": outputs}
    monkeypatch.setattr(run, "Sampler", _Sampler)
    monkeypatch.setattr(run, "queue_and_wait", lambda *_args, **_kwargs: (1.0, rendered, "", "p-1"))
    return run.run_leg({"id": cell_id}, {"driver": "http://fake", "comfy_dir": tmp_path / "ComfyUI"},
                       "client", "warm", {}, f"sweep_{cell_id}_warm", 10.0, [""], out or tmp_path)


def _audio_pair(output: Path) -> None:
    """A frame and an audio file for the reference and for the dependent, equal bytes."""
    for cell_id in (REF, DEP):
        _png(output / f"sweep_{cell_id}_warm_00001_.png", 7)
        (output / f"sweep_{cell_id}_warm_00001_.flac").write_bytes(b"the-same-audio-bytes")


def _score_audio(output: Path, wave: Path, monkeypatch, legs: dict | None = None) -> dict:
    """Score the dependent against the reference with the audio decode faked.

    The fake answers after the compare's own check of each file against its
    record, so the digests are still read; no audio library is needed.
    """
    from benchmark.sweep import compare

    monkeypatch.setattr(compare, "_read_audio", lambda path, raw=None: (
        np.linspace(0.0, 1.0, 2048).reshape(-1, 1),
        {"file": path.name, "rate": 8, "channels": 1, "frames": 2048, "seconds": 256.0}))
    record = {"pin": PIN, "graph_digest": "G-A", "findings": [], "notes": [],
              "verdict": "PASS", "legs": legs or {}}
    cell = {"id": DEP, "probe": False, "audio": True,
            "reference": {"kind": "cell", "cell": REF, "bar": "bit-identical"}}
    run._fidelity(record, cell, output, 0.10, wave)
    return record["fidelity"]


@pytest.mark.parametrize("history_names_files", [True, False])
def test_a_leg_with_audio_records_frames_and_audio_and_vouches_for_them(
        tmp_path, monkeypatch, history_names_files):
    output, _wave = _waves(tmp_path)
    _png(output / "sweep_c1_warm_00001_.png", 7)
    (output / "sweep_c1_warm_00001_.flac").write_bytes(b"audio")
    outputs = ({"9": {"images": [_file_entry("sweep_c1_warm_00001_.png")]},
                "10": {"audio": [_file_entry("sweep_c1_warm_00001_.flac")]}}
               if history_names_files else {})
    leg = _run_leg(tmp_path, monkeypatch, "c1", outputs)
    assert [entry["file"] for entry in leg["frame_digests"]] == [
        "sweep_c1_warm_00001_.png", "sweep_c1_warm_00001_.flac"]
    assert leg["frames"] == 1  # frames count PNGs; the audio file is not a frame
    assert run._files_unvouched("c1", "warm", leg, output) == ""


def test_a_save_node_that_reports_no_file_entry_still_counts_its_frames(tmp_path, monkeypatch):
    """History holds outputs, but none names a file: the leg is listed by its prefix."""
    output, _wave = _waves(tmp_path)
    _png(output / "sweep_c1_warm_00001_.png", 7)
    leg = _run_leg(tmp_path, monkeypatch, "c1", {"9": {"text": ["hello"]}})
    assert leg["frames"] == 1
    assert [entry["file"] for entry in leg["frame_digests"]] == ["sweep_c1_warm_00001_.png"]
    assert run._files_unvouched("c1", "warm", leg, output) == ""


def test_a_frame_reported_under_a_key_of_the_nodes_own_is_recorded(tmp_path, monkeypatch):
    output, _wave = _waves(tmp_path)
    _png(output / "sweep_c1_warm_00001_.png", 7)
    _png(output / "sweep_c1_warm_00002_.png", 9)
    leg = _run_leg(tmp_path, monkeypatch, "c1",
                   {"9": {"gifs": [_file_entry("sweep_c1_warm_00002_.png")]}})
    assert [entry["file"] for entry in leg["frame_digests"]] == ["sweep_c1_warm_00002_.png"]


@pytest.mark.parametrize("entry,recorded", [
    # The history names this leg's frame, but not as a file at the output folder's top: the
    # leg's frames are those of its names that are, so none; the top file of that name is not it.
    ({"filename": "sweep_c1_warm_00002_.png", "subfolder": "sub", "type": "output"}, []),
    ({"filename": "sweep_c1_warm_00002_.png", "subfolder": "", "type": "temp"}, []),
    ({"filename": "sweep_c1_warm_00009_.png", "subfolder": "", "type": "output"}, []),  # not on disk
    # Another leg's file names no frame of this one, so this leg's frames are its prefix's.
    ({"filename": "sweep_other_warm_00002_.png", "subfolder": "", "type": "output"},
     ["sweep_c1_warm_00001_.png", "sweep_c1_warm_00002_.png"]),
])
def test_a_history_entry_that_is_not_a_file_of_this_leg_names_nothing(tmp_path, monkeypatch, entry, recorded):
    output, _wave = _waves(tmp_path)
    _png(output / "sweep_c1_warm_00001_.png", 7)
    _png(output / "sweep_c1_warm_00002_.png", 8)
    _png(output / "sweep_other_warm_00002_.png", 9)
    leg = _run_leg(tmp_path, monkeypatch, "c1", {"9": {"images": [entry]}})
    assert [item["file"] for item in leg["frame_digests"]] == recorded
    assert leg["frames"] == len(recorded)


def test_a_history_that_names_this_legs_audio_elsewhere_records_no_audio(tmp_path, monkeypatch):
    """Audio follows the frames' rule: named in a subfolder, the top file of that name is not the leg's."""
    output, _wave = _waves(tmp_path)
    _png(output / "sweep_c1_warm_00001_.png", 7)
    (output / "sweep_c1_warm_00001_.flac").write_bytes(b"audio")
    leg = _run_leg(tmp_path, monkeypatch, "c1", {
        "9": {"images": [_file_entry("sweep_c1_warm_00001_.png")]},
        "10": {"audio": [{"filename": "sweep_c1_warm_00001_.flac", "subfolder": "audio", "type": "output"}]}})
    assert [entry["file"] for entry in leg["frame_digests"]] == ["sweep_c1_warm_00001_.png"]


def test_the_reference_check_reads_the_names_the_record_holds(tmp_path, monkeypatch):
    """A file under the prefix that the prompt did not save is in neither the record nor the check."""
    output, _wave = _waves(tmp_path)
    _png(output / "sweep_c1_warm_00001_.png", 7)
    _png(output / "sweep_c1_warm_00002_.png", 9)
    leg = _run_leg(tmp_path, monkeypatch, "c1",
                   {"9": {"images": [_file_entry("sweep_c1_warm_00002_.png")]}})
    assert [entry["file"] for entry in leg["frame_digests"]] == ["sweep_c1_warm_00002_.png"]
    assert run._files_unvouched("c1", "warm", leg, output) == ""
    _png(output / "sweep_c1_warm_00002_.png", 200)  # the recorded file itself is replaced
    assert "not the ones its record names" in run._files_unvouched("c1", "warm", leg, output)


@pytest.mark.parametrize("entry", [
    {"file": "sweep_c1_warm_00001_.png", "error": "FileNotFoundError"},
    {"file": "../sweep_c1_warm_00001_.png", "bytes": 1, "sha256": "0" * 64},
    {"file": "", "bytes": 1, "sha256": "0" * 64},
    "sweep_c1_warm_00001_.png",
])
def test_a_record_entry_without_a_digest_or_a_plain_name_vouches_for_nothing(tmp_path, entry):
    """A file that left while its leg recorded it has an entry with no digest: no file, present
    or still missing, matches it. A name with a folder in it is not read at all."""
    output, _wave = _waves(tmp_path)
    leg = {"outcome": "render", "frames": 1, "frame_digests": [entry]}
    assert "not the ones its record names" in run._files_unvouched("c1", "warm", leg, output)


def test_an_audio_reference_this_build_rendered_scores(tmp_path, monkeypatch):
    """The reference leg is recorded by run_leg itself, then a dependent is scored against it."""
    output, wave = _waves(tmp_path)
    _audio_pair(output)
    leg = _run_leg(tmp_path, monkeypatch, REF, {
        "9": {"images": [_file_entry(f"sweep_{REF}_warm_00001_.png")]},
        "10": {"audio": [_file_entry(f"sweep_{REF}_warm_00001_.flac")]}}, wave)
    _reference_record(wave, output, {"warm": leg})
    fidelity = _score_audio(output, wave, monkeypatch)
    assert "error" not in fidelity and fidelity["identical"] is True
    assert "error" not in fidelity["audio"] and fidelity["audio"]["identical"] is True


def test_an_audio_reference_whose_record_lists_frames_and_audio_together_scores(tmp_path, monkeypatch):
    """Records written before the leg read the history list every file under the prefix."""
    output, wave = _waves(tmp_path)
    _audio_pair(output)
    _reference_record(wave, output)  # the prefix listing, frames then audio
    fidelity = _score_audio(output, wave, monkeypatch)
    assert "error" not in fidelity and fidelity["identical"] is True
    assert "error" not in fidelity["audio"]


def test_an_audio_reference_is_not_rendered_again_on_every_resume(tmp_path, monkeypatch):
    output, wave = _waves(tmp_path)
    _audio_pair(output)
    leg = _run_leg(tmp_path, monkeypatch, REF, {}, wave)
    _reference_record(wave, output, {"warm": leg})
    reference = {"id": REF, "session": "local", "sampled_out": False, "label": "render"}
    dependent = {"id": DEP, "session": "local", "sampled_out": False, "label": "render",
                 "probe": False, "waiver": False, "waiver_guards": [],
                 "reference": {"kind": "cell", "cell": REF, "bar": "bit-identical"}}
    assert run.references_to_rerender([dependent], [reference, dependent], wave, output) == {}


def _swap_after_check(monkeypatch, swap) -> None:
    """Run ``swap`` once the reference check has passed, before the compare reads a file."""
    real = run.reference_files_moved

    def checked_then_swapped(*args, **kwargs):
        answer = real(*args, **kwargs)
        swap()
        return answer

    monkeypatch.setattr(run, "reference_files_moved", checked_then_swapped)


def test_a_reference_frame_replaced_after_the_check_is_not_scored(tmp_path, monkeypatch):
    """The compare decodes the bytes it held against the record, not the path a second time."""
    output, wave = _waves(tmp_path)
    reference = output / f"sweep_{REF}_warm_00001_.png"
    _png(reference, 7)
    _png(output / f"sweep_{DEP}_warm_00001_.png", 7)
    _reference_record(wave, output)
    _swap_after_check(monkeypatch, lambda: _png(reference, 200))
    record = _score(output, wave)
    assert "changed between check and decode" in record["fidelity"]["error"]
    assert "nrms" not in record["fidelity"] and record["verdict"] == "CHECK"


def test_a_reference_audio_file_replaced_after_the_check_is_not_scored(tmp_path, monkeypatch):
    output, wave = _waves(tmp_path)
    _audio_pair(output)
    _reference_record(wave, output)
    sound = output / f"sweep_{REF}_warm_00001_.flac"
    _swap_after_check(monkeypatch, lambda: sound.write_bytes(b"another-take-of-it!!"))
    fidelity = _score_audio(output, wave, monkeypatch)
    assert "changed between check and decode" in fidelity["audio"]["error"]
    assert "identical" not in fidelity["audio"]


def test_the_decode_reads_the_checked_bytes_of_a_reference_frame(tmp_path, monkeypatch):
    """The file is replaced after the compare read and checked it: the score is of the checked bytes."""
    from benchmark.sweep import compare

    output, wave = _waves(tmp_path)
    reference = output / f"sweep_{REF}_warm_00001_.png"
    _png(reference, 7)
    _png(output / f"sweep_{DEP}_warm_00001_.png", 7)
    _reference_record(wave, output)
    real = compare._checked

    def checked_then_replaced(path, recorded, side):
        raw = real(path, recorded, side)
        if path == reference:
            _png(reference, 200)
        return raw

    monkeypatch.setattr(compare, "_checked", checked_then_replaced)
    record = _score(output, wave)
    assert record["fidelity"]["identical"] is True


@pytest.mark.parametrize("side", ["candidate", "reference"])
def test_each_side_of_a_frame_compare_is_decoded_from_the_bytes_its_check_read(
        tmp_path, monkeypatch, side):
    """Either file may be replaced after its check; the score is of the checked bytes of both."""
    from benchmark.sweep import compare

    mine, theirs = tmp_path / "mine_00001_.png", tmp_path / "theirs_00001_.png"
    _png(mine, 7)
    _png(theirs, 7)
    replaced = mine if side == "candidate" else theirs
    real = compare._checked

    def checked_then_replaced(path, recorded, checked_side):
        raw = real(path, recorded, checked_side)
        if path == replaced:
            _png(replaced, 200)
        return raw

    monkeypatch.setattr(compare, "_checked", checked_then_replaced)
    result = compare.compare_frames([mine], [theirs], candidate_digests=run.file_digests([mine]),
                                    reference_digests=run.file_digests([theirs]))
    assert result.get("identical") is True, result
    # The files now differ on disk, which a compare with no record to hold them to reads.
    monkeypatch.setattr(compare, "_checked", real)
    assert compare.compare_frames([mine], [theirs])["identical"] is False


def test_the_dependents_own_leg_is_read_by_the_names_its_record_holds(tmp_path, monkeypatch):
    """A second file under the dependent's prefix that its prompt did not save is not a frame of it."""
    output, wave = _waves(tmp_path)
    _png(output / f"sweep_{REF}_warm_00001_.png", 7)
    _reference_record(wave, output)
    _png(output / f"sweep_{DEP}_warm_00001_.png", 99)
    _png(output / f"sweep_{DEP}_warm_00002_.png", 7)
    leg = _run_leg(tmp_path, monkeypatch, DEP,
                   {"9": {"images": [_file_entry(f"sweep_{DEP}_warm_00002_.png")]}}, wave)
    record = {"pin": PIN, "graph_digest": "G-A", "findings": [], "notes": [],
              "verdict": "PASS", "legs": {"warm": leg}}
    cell = {"id": DEP, "probe": False, "audio": False,
            "reference": {"kind": "cell", "cell": REF, "bar": "bit-identical"}}
    run._fidelity(record, cell, output, 0.10, wave)
    assert record["fidelity"]["identical"] is True and record["fidelity"]["frames"] == 1


def test_a_frame_digest_is_found_by_file_name_among_frames_and_audio(tmp_path):
    from benchmark.sweep import compare

    output, _wave = _waves(tmp_path)
    _png(output / "a_00001_.png", 7)
    _png(output / "b_00001_.png", 7)
    (output / "b_00001_.flac").write_bytes(b"audio")
    entries = run.file_digests([output / "b_00001_.flac", output / "b_00001_.png"])
    result = compare.compare_frames([output / "a_00001_.png"], [output / "b_00001_.png"],
                                    reference_digests=entries)
    assert result["identical"] is True
    unnamed = compare.compare_frames([output / "a_00001_.png"], [output / "b_00001_.png"],
                                     reference_digests=entries[:1])
    assert "is not one its leg's record names" in unnamed["error"]


def _damage_record(wave: Path, mode: str) -> None:
    record_path = wave / "cells" / f"{REF}.json"
    if mode == "remove":
        record_path.unlink()
    else:
        record_path.write_text("{corrupt json")


@pytest.mark.parametrize("damage", ["remove", "corrupt"])
def test_removing_or_corrupting_the_reference_record_after_check_never_scores_replaced_frame(
        tmp_path, monkeypatch, damage):
    output, wave = _waves(tmp_path)
    reference = output / f"sweep_{REF}_warm_00001_.png"
    _png(reference, 7)
    _png(output / f"sweep_{DEP}_warm_00001_.png", 7)
    _reference_record(wave, output)

    def swap():
        _damage_record(wave, damage)
        _png(reference, 200)

    _swap_after_check(monkeypatch, swap)
    record = _score(output, wave)
    assert "changed between check and decode" in record["fidelity"]["error"]
    assert "nrms" not in record["fidelity"] and "identical" not in record["fidelity"]
    assert record["verdict"] == "CHECK"


@pytest.mark.parametrize("damage", ["remove", "corrupt"])
def test_removing_or_corrupting_the_reference_record_after_check_never_scores_replaced_audio(
        tmp_path, monkeypatch, damage):
    output, wave = _waves(tmp_path)
    _audio_pair(output)
    _reference_record(wave, output)
    sound = output / f"sweep_{REF}_warm_00001_.flac"

    def swap():
        _damage_record(wave, damage)
        sound.write_bytes(b"replaced-audio-bytes")

    _swap_after_check(monkeypatch, swap)
    record = {"pin": PIN, "graph_digest": "G-A", "findings": [], "notes": [],
              "verdict": "PASS", "legs": {}}
    from benchmark.sweep import compare

    monkeypatch.setattr(compare, "_read_audio", lambda path, raw=None: (
        np.linspace(0.0, 1.0, 2048).reshape(-1, 1),
        {"file": path.name, "rate": 8, "channels": 1, "frames": 2048, "seconds": 256.0}))
    cell = {"id": DEP, "probe": False, "audio": True,
            "reference": {"kind": "cell", "cell": REF, "bar": "bit-identical"}}
    run._fidelity(record, cell, output, 0.10, wave)
    run.settle_verdict(record)
    assert "changed between check and decode" in record["fidelity"]["audio"]["error"]
    assert "identical" not in record["fidelity"]["audio"]
    assert record["verdict"] == "CHECK"


@pytest.mark.parametrize("replaced", [True, False])
def test_missing_soundfile_still_enforces_validated_digests_after_record_removal(
        tmp_path, monkeypatch, replaced):
    import builtins

    output, wave = _waves(tmp_path)
    _audio_pair(output)
    _reference_record(wave, output)
    sound = output / f"sweep_{REF}_warm_00001_.flac"

    def swap():
        _damage_record(wave, "remove")
        if replaced:
            sound.write_bytes(b"replaced-without-soundfile")

    _swap_after_check(monkeypatch, swap)
    real_import = builtins.__import__

    def no_soundfile(name, *args, **kwargs):
        if name == "soundfile":
            raise ImportError("no soundfile")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_soundfile)
    record = {"pin": PIN, "graph_digest": "G-A", "findings": [], "notes": [],
              "verdict": "PASS", "legs": {}}
    cell = {"id": DEP, "probe": False, "audio": True,
            "reference": {"kind": "cell", "cell": REF, "bar": "bit-identical"}}
    run._fidelity(record, cell, output, 0.10, wave)
    run.settle_verdict(record)
    audio_err = record["fidelity"]["audio"]["error"]
    if replaced:
        assert "changed between check and decode" in audio_err
    else:
        assert "soundfile is not installed" in audio_err
    assert "identical" not in record["fidelity"]["audio"] and record["verdict"] == "CHECK"


@pytest.mark.parametrize("replaced", [True, False])
def test_missing_pillow_still_enforces_validated_digests_after_record_removal(
        tmp_path, monkeypatch, replaced):
    import builtins

    output, wave = _waves(tmp_path)
    reference = output / f"sweep_{REF}_warm_00001_.png"
    _png(reference, 7)
    _png(output / f"sweep_{DEP}_warm_00001_.png", 7)
    _reference_record(wave, output)

    def swap():
        _damage_record(wave, "remove")
        if replaced:
            _png(reference, 200)

    _swap_after_check(monkeypatch, swap)
    real_import = builtins.__import__

    def no_pil(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("no PIL")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pil)
    record = _score(output, wave)
    err = record["fidelity"]["error"]
    if replaced:
        assert "changed between check and decode" in err
    else:
        assert "ImportError" in err
    assert "nrms" not in record["fidelity"] and record["verdict"] == "CHECK"


def test_bypassed_validation_with_missing_record_never_downgrades_to_prefix_resolution(
        tmp_path, monkeypatch):
    output, wave = _waves(tmp_path)
    _png(output / f"sweep_{REF}_warm_00001_.png", 200)
    _png(output / f"sweep_{DEP}_warm_00001_.png", 200)
    monkeypatch.setattr(run, "stale_reference", lambda *_args, **_kwargs: "")
    monkeypatch.setattr(run, "reference_files_moved", lambda *_args, **_kwargs: "")
    record = _score(output, wave)
    assert "cannot be read or names no files" in record["fidelity"]["error"]
    assert "nrms" not in record["fidelity"] and record["verdict"] == "CHECK"


def test_frame_compare_streams_each_pair_without_preloading_all_frames(tmp_path, monkeypatch):
    from benchmark.sweep import compare

    candidates, references = [], []
    for index in range(1, 5):
        left = tmp_path / f"cand_{index:05d}_.png"
        right = tmp_path / f"ref_{index:05d}_.png"
        _png(left, 10 * index)
        _png(right, 10 * index)
        candidates.append(left)
        references.append(right)
    cand_digests = run.file_digests(candidates)
    ref_digests = run.file_digests(references)
    events: list[tuple[str, str]] = []
    real_checked = compare._checked
    real_pixels = compare._pixels

    def traced_checked(path, recorded, side):
        events.append(("check", path.name))
        raw = real_checked(path, recorded, side)
        # Replace immediately after verification to confirm decode still reads checked bytes.
        _png(path, 250)
        return raw

    def traced_pixels(path, *, raw=None):
        events.append(("decode", path.name))
        return real_pixels(path, raw=raw)

    monkeypatch.setattr(compare, "_checked", traced_checked)
    monkeypatch.setattr(compare, "_pixels", traced_pixels)
    result = compare.compare_frames(
        candidates, references, candidate_digests=cand_digests, reference_digests=ref_digests,
    )
    assert result["identical"] is True and result["frames"] == 4
    expected = [
        event
        for index in range(1, 5)
        for event in (
            ("check", f"cand_{index:05d}_.png"),
            ("check", f"ref_{index:05d}_.png"),
            ("decode", f"cand_{index:05d}_.png"),
            ("decode", f"ref_{index:05d}_.png"),
        )
    ]
    assert events == expected


@pytest.mark.parametrize("missing_pkg", ["PIL", "numpy"])
@pytest.mark.parametrize("tamper_second", [True, False])
def test_missing_image_backend_still_checks_later_frames_without_retaining_earlier_ones(
    tmp_path, monkeypatch, missing_pkg, tamper_second,
):
    import builtins

    from benchmark.sweep import compare

    candidates, references = [], []
    for index in (1, 2):
        left = tmp_path / f"cand_{index:05d}_.png"
        right = tmp_path / f"ref_{index:05d}_.png"
        _png(left, 20 * index)
        _png(right, 20 * index)
        candidates.append(left)
        references.append(right)
    cand_digests = run.file_digests(candidates)
    ref_digests = run.file_digests(references)
    if tamper_second:
        _png(references[1], 240)

    real_import = builtins.__import__

    def block_pkg(name, *args, **kwargs):
        if name == missing_pkg or name.startswith(f"{missing_pkg}."):
            raise ImportError(f"no {missing_pkg}")
        return real_import(name, *args, **kwargs)

    held: set[int] = set()
    held_at_each_read: list[int] = []

    class Frame(bytes):
        def __del__(self):
            held.discard(id(self))

    checked = compare._checked

    def counted(*args):
        held_at_each_read.append(len(held))
        raw = Frame(checked(*args))
        held.add(id(raw))
        return raw

    monkeypatch.setattr(compare, "_checked", counted)
    monkeypatch.setattr(builtins, "__import__", block_pkg)
    result = compare.compare_frames(
        candidates, references, candidate_digests=cand_digests, reference_digests=ref_digests,
    )
    assert held_at_each_read == [0, 1, 0, 1]  # the first pair is gone when the second is read
    if tamper_second:
        assert result == {"error": "reference file ref_00002_.png changed between check and decode"}
    else:
        assert result["error"].startswith("frame not scored: ImportError:")
    assert "nrms" not in result


def _leave_reference(state: str, out: Path, output: Path) -> None:
    """Leave the reference cell in one of the states no compare can read."""
    (out / "cells").mkdir()
    if state == "torn record":
        (out / "cells" / "single01.json").write_text("{")
    elif state == "timed out":
        _settled_with(out, {"outcome": "timeout"})
    elif state == "no digests":
        _settled_reference(out, output, digests=False)
    elif "changed" in state:
        _settled_reference(out, output, digests=True)
    elif state == "files replaced":
        _settled_reference(out, output, digests=True)
        _png(output / "sweep_single01_warm_00001_.png", 10)


def _settled_with(out: Path, warm: dict) -> None:
    run.write_record(out, "single01", {
        "cell": {"id": "single01", "label": "render", "reference": {"kind": "resident-leg"}},
        "pin": PIN, "graph_digest": run.graph_digest(out, "chroma"), "verdict": "CHECK",
        "observed": "timeout", "legs": {"cold": {"outcome": "render"}, "warm": warm}})


def _dependent_record(out: Path, output: Path, dependent: dict) -> dict:
    """The dependent's settled record: it rendered, and was compared with what is there now."""
    _png(output / "sweep_cfg01_warm_00001_.png", 90)
    record = {"cell": {"id": "cfg01", "label": "render", "reference": dependent["reference"]},
              "pin": PIN, "graph_digest": run.graph_digest(out, "chroma"), "verdict": "PASS",
              "observed": "render", "findings": [], "notes": [],
              "legs": {"cold": {"outcome": "render"},
                       "warm": {"outcome": "render", "frames": 1,
                                "frame_digests": _prefix_digests(output, "sweep_cfg01_warm")}}}
    run._fidelity(record, dict(dependent, audio=False), output, 0.10, out)
    run.settle_verdict(record)
    run.write_record(out, "cfg01", record)
    return record


def _resume(monkeypatch, tmp_path, out: Path, cell: dict) -> list[str]:
    """The cells a session of this one dependent runs, with every rig read answered here."""
    ran: list[str] = []

    def run_cell(cell, *_args, **_kwargs):
        ran.append(cell["id"])
        return {"cell": cell, "observed": "render", "verdict": "PASS", "findings": [],
                "legs": {"cold": {"outcome": "render"}}}

    (out / "cells.jsonl").write_text("\n".join(json.dumps(entry) for entry in (
        dict(cell, klass="image", levers={}, preset="uly2", mode="cluster"),
        dict(cell, id="single01", session="local", klass="image", levers={}, preset="single",
             mode="local", reference={"kind": "resident-leg"}))))
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path}"\n')
    monkeypatch.setattr(run, "session_pin", lambda config: PIN)
    monkeypatch.setattr(run, "others_queued", lambda *_args, **_kwargs: "")
    monkeypatch.setattr(run, "recycle", lambda driver: "ok")
    monkeypatch.setattr(run.SessionWatch, "mesh_block", lambda self: {})
    monkeypatch.setattr(run, "probe_transport", lambda *args, **kwargs: "cluster")
    monkeypatch.setattr(run, "run_cell", run_cell)
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    assert run.main(["--config", str(config), "--session", "cluster", "--cells", "cfg01"]) == 0
    return ran


def _changed_under_the_compare(side: str) -> str:
    """The compare's own words for a file of this side that its check no longer finds."""
    from benchmark.sweep import compare

    with pytest.raises(compare.RecordMismatch) as caught:
        compare._checked(Path("sweep_single01_warm_00001_.png"), {}, side)
    return str(caught.value)


@pytest.mark.parametrize("state", ["no record", "torn record", "timed out", "no digests",
                                   "files replaced", "changed under the compare",
                                   "audio changed under the compare"])
def test_a_cell_runs_again_once_the_reference_it_could_not_read_has_rendered(
        tmp_path, monkeypatch, state):
    # The cell rendered, so its record settles at CHECK and its line asks for
    # the reference. A reference in the other session is never pulled in here,
    # so once that session rendered it, only this resume can finish the compare.
    _single, dependent, out, output = _pair(tmp_path)
    _leave_reference(state, out, output)
    record = _dependent_record(out, output, dependent)
    if "changed" in state:
        why = {"error": _changed_under_the_compare("reference")}
        record["fidelity"] = {"bar": "x", **({"audio": why} if "audio" in state else why)}
        run.write_record(out, "cfg01", record)
    else:
        assert record["fidelity"]["error"] and record["verdict"] == "CHECK"
    # Not yet rendered: the record stands, as before.
    if state in ("no record", "timed out"):
        assert _resume(monkeypatch, tmp_path, out, dependent) == []
    _settled_reference(out, output, digests=True)
    assert _resume(monkeypatch, tmp_path, out, dependent) == ["cfg01"]


@pytest.mark.parametrize("error", ["frame count 1 != reference 2", "shape (8, 8, 3) != reference (4, 4, 3)",
                                   "soundfile is not installed on this rig",
                                   _changed_under_the_compare("candidate")])
def test_a_compare_that_failed_on_what_it_read_still_resumes(tmp_path, monkeypatch, error):
    # The same two renders would answer the same again, on every resume.
    _single, dependent, out, output = _pair(tmp_path)
    _settled_reference(out, output, digests=True)
    record = _dependent_record(out, output, dependent)
    record["fidelity"] = {"error": error, "bar": "x"}
    run.write_record(out, "cfg01", record)
    assert _resume(monkeypatch, tmp_path, out, dependent) == []
