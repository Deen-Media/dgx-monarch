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

from benchmark.sweep import records, report, run  # noqa: E402

PIN = {"comfy_commit": "c", "source_digest": "d", "torch": "t", "nccl": "n", "world": 2}


def _cut(path: Path) -> None:
    path.write_text(path.read_text()[:17])


def test_a_write_that_dies_part_way_leaves_the_settled_record(tmp_path, monkeypatch):
    run.write_record(tmp_path, "abc", {"verdict": "PASS"})
    path = tmp_path / "cells" / "abc.json"
    good = path.read_text()

    def dies(_descriptor):
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(run.os, "fsync", dies)
        with pytest.raises(KeyboardInterrupt):
            run.write_record(tmp_path, "abc", {"verdict": "FINDING", "findings": ["x" * 50]})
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


# Each write goes to a new hidden sibling made exclusively, so two writers of
# one record never share a temp file, and a link at the name is replaced.


def test_each_write_uses_a_new_temp_file_made_exclusively_and_leaves_none(tmp_path, monkeypatch):
    import os

    opened: list[tuple[str, int]] = []
    real = os.open

    def spy(path, flags, mode=0o777, **kwargs):
        opened.append((os.path.basename(str(path)), flags))
        return real(path, flags, mode, **kwargs)

    monkeypatch.setattr(records.os, "open", spy)
    target = tmp_path / "r.json"
    records.write_json(target, {"a": 1})
    records.write_json(target, {"a": 2})
    temps = [(name, flags) for name, flags in opened if name.endswith(".tmp")]
    assert len({name for name, _flags in temps}) == 2, temps
    assert all(flags & os.O_EXCL and flags & os.O_NOFOLLOW for _name, flags in temps)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["r.json"]
    assert json.loads(target.read_text()) == {"a": 2}


def test_two_writers_of_one_record_at_once_leave_one_whole_payload(tmp_path, monkeypatch):
    """A second writer runs whole while the first is between its write and its rename. With one
    shared temp name the first would then rename the second's text, or a mix of the two."""
    import os

    target = tmp_path / "r.json"
    long, short = {"text": "x" * 4000}, {"text": "y"}
    real_replace = os.replace
    nested: list[bool] = []

    def replace_after_the_other_writer(src, dst, **kwargs):
        if not nested:
            nested.append(True)
            records.write_json(target, short)  # the other writer, start to finish
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(records.os, "replace", replace_after_the_other_writer)
    records.write_json(target, long)
    assert json.loads(target.read_text()) == long  # the writer that renamed last
    assert sorted(path.name for path in tmp_path.iterdir()) == ["r.json"]


def test_a_link_at_the_records_name_is_replaced_not_written_through(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("original")
    folder = tmp_path / "cells"
    folder.mkdir()
    (folder / "r.json").symlink_to(outside)
    records.write_json(folder / "r.json", {"a": 1})
    assert outside.read_text() == "original" and not (folder / "r.json").is_symlink()
    assert json.loads((folder / "r.json").read_text()) == {"a": 1}


def test_a_write_whose_rename_fails_leaves_no_temp_file(tmp_path, monkeypatch):
    def no_rename(*_args, **_kwargs):
        raise OSError("the rename failed")

    monkeypatch.setattr(records.os, "replace", no_rename)
    with pytest.raises(OSError):
        records.write_json(tmp_path / "r.json", {"a": 1})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("umask, mode", [(0o022, 0o644), (0o002, 0o664), (0o077, 0o600)])
def test_a_record_has_the_mode_a_plain_open_gives_under_the_umask(tmp_path, umask, mode):
    import os

    old = os.umask(umask)
    try:
        records.write_json(tmp_path / "r.json", {"a": 1})
    finally:
        os.umask(old)
    assert (tmp_path / "r.json").stat().st_mode & 0o777 == mode


# A record whose fields have a shape no reader could take is unreadable, and
# its neighbours are still read and reported.


@pytest.mark.parametrize("bad", [
    {"cell": "oops"}, {"cell": ["a"]}, {"legs": "x"}, {"legs": ["cold"]}, {"legs": {"warm": "x"}},
    {"legs": {"cold": {"outcome": "render"}, "warm": None}}, {"fidelity": "x"}, {"pin": "x"},
    {"fidelity": {"audio": "bad"}}, {"fidelity": {"audio": []}},
    {"fidelity": {"audio": {"candidate": [None]}}}, {"fidelity": {"audio": {"candidate": [123]}}},
    {"fidelity": {"audio": {"candidate": "bad"}}}, {"fidelity": {"audio": {"reference": [None]}}},
    {"findings": 5}, {"findings": "one line"}, {"notes": {"a": 1}},
])
def test_a_record_with_a_field_of_the_wrong_shape_is_unreadable_and_the_rest_is_reported(
        tmp_path, bad):
    out = tmp_path / "out"
    run.write_record(out, "aaaaaaaaaaaa", _record("aaaaaaaaaaaa"))
    run.write_record(out, "bbbbbbbbbbbb", {**_record("bbbbbbbbbbbb"), **bad})
    assert records.read_record(out / "cells" / "bbbbbbbbbbbb.json") is None
    rows = report.records_for(out, "cluster")
    assert [row["cell"]["id"] for row in rows] == ["aaaaaaaaaaaa"]
    assert report.unreadable_records(out) == ["bbbbbbbbbbbb.json"]
    payload = report.build(rows, "cluster", report.unreadable_records(out))
    text = report.render(payload)
    assert "aaaaaaaaaaaa" in text and "bbbbbbbbbbbb.json" in text
    # The resume keeps it aside and runs the cell again, as it does a cut record.
    assert run.current_record(out, "bbbbbbbbbbbb") == {}
    assert (out / "cells" / "bbbbbbbbbbbb.json.unreadable1").is_file()


@pytest.mark.parametrize("fine", [
    {"legs": None}, {"fidelity": None}, {"findings": None}, {"pin": None}, {"legs": {}},
    {"fidelity": {"audio": None}}, {"fidelity": {"audio": {"candidate": []}}},
    {"notes": ["a note"]},
])
def test_an_absent_or_null_field_is_no_wrong_shape(tmp_path, fine):
    path = tmp_path / "r.json"
    record = {**_record("aaaaaaaaaaaa"), **fine}
    records.write_json(path, record)
    assert records.read_record(path) == record
    assert records.read_record(tmp_path / "absent.json") == {}


def test_a_cell_key_a_hand_edit_removed_leaves_a_blank_row_not_a_traceback(tmp_path):
    record = _record("aaaaaaaaaaaa")
    del record["cell"]["label"], record["cell"]["preset"]
    payload = report.build([record], "cluster")
    assert payload["rows"][0]["label"] == "" and "aaaaaaaaaaaa" in report.render(payload)


# A file kept aside takes a number past the highest in use, so a gap left by a
# removed file never makes a later one overwrite evidence.


@pytest.mark.parametrize("audio_bad", [
    {"candidate": [None]},
    {"candidate": ["not-a-shape"]},
    {"reference": [None]},
    "not-a-dict",
])
def test_malformed_audio_fidelity_is_reported_quarantined_and_skipped_by_campaign_stats(
        tmp_path, capsys, audio_bad):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "dgxm_tools_campaign_stats_parity", REPO / "tools" / "campaign_stats.py")
    assert spec and spec.loader
    campaign_stats = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = campaign_stats
    spec.loader.exec_module(campaign_stats)

    out = tmp_path / "out"
    run.write_record(out, "aaaaaaaaaaaa", _record("aaaaaaaaaaaa"))
    bad_record = {**_record("bbbbbbbbbbbb"), "fidelity": {"audio": audio_bad}}
    run.write_record(out, "bbbbbbbbbbbb", bad_record)
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      'attach_pace_s = 1.0\n')
    assert report.main(["--config", str(config), "--session", "cluster"]) == 0
    text = (out / "summary_cluster.md").read_text()
    payload = json.loads((out / "summary_cluster.json").read_text())
    assert "aaaaaaaaaaaa" in text and payload["unreadable"] == ["bbbbbbbbbbbb.json"]
    assert "## unreadable records" in text and "bbbbbbbbbbbb.json" in text

    capsys.readouterr()
    loaded = [name for name, _rec in campaign_stats.load_records(out / "cells")]
    assert loaded == ["aaaaaaaaaaaa.json"]
    assert "bbbbbbbbbbbb.json" in capsys.readouterr().err

    assert run.current_record(out, "bbbbbbbbbbbb") == {}
    assert (out / "cells" / "bbbbbbbbbbbb.json.unreadable1").is_file()


@pytest.mark.parametrize("cell_id", ["c1", "c[1]"])
def test_an_unreadable_record_is_kept_past_the_highest_number_in_use(tmp_path, cell_id):
    cells = tmp_path / "cells"
    cells.mkdir()
    (cells / f"{cell_id}.json.unreadable2").write_text("keep-me")
    (cells / f"{cell_id}.json").write_text("{cut")
    assert run.current_record(tmp_path, cell_id) == {}
    assert (cells / f"{cell_id}.json.unreadable2").read_text() == "keep-me"
    assert (cells / f"{cell_id}.json.unreadable3").read_text() == "{cut"


@pytest.mark.parametrize("cell_id", ["c1", "c[1]"])
def test_an_attempt_is_kept_past_the_highest_number_in_use(tmp_path, cell_id):
    cells = tmp_path / "cells"
    cells.mkdir()
    (cells / f"{cell_id}.attempt2.json").write_text("keep-me")
    (cells / f"{cell_id}.json").write_text("new-attempt")
    kept = run.keep_attempt(tmp_path, cell_id)
    assert kept.name == f"{cell_id}.attempt3.json" and kept.read_text() == "new-attempt"
    assert (cells / f"{cell_id}.attempt2.json").read_text() == "keep-me"


# The summary names each row's own pin, and says so when the records come from
# more than one.


def test_a_summary_of_two_builds_says_so_and_names_what_differs(tmp_path):
    first, second = _record("aaaaaaaaaaaa"), _record("bbbbbbbbbbbb")
    second["pin"] = dict(second["pin"], source_digest="another", monarch_commit="abc")
    payload = report.build([first, second], "cluster")
    assert payload["pin"]["mixed"] is True and payload["pin"]["count"] == 2
    assert payload["pin"]["differs"] == ["monarch_commit", "source_digest"]
    assert payload["pin"]["pins"] == [first["pin"], second["pin"]]
    assert [row["pin"] for row in payload["rows"]] == [first["pin"], second["pin"]]
    text = report.render(payload)
    assert "## mixed build pins" in text
    assert "2 distinct build pins, which differ in `monarch_commit`, `source_digest`." in text


def test_a_summary_of_one_build_keeps_its_pin_and_no_mixed_heading():
    first, second = _record("aaaaaaaaaaaa"), _record("bbbbbbbbbbbb")
    payload = report.build([first, second], "cluster")
    assert payload["pin"] == first["pin"]
    assert [row["pin"] for row in payload["rows"]] == [first["pin"], first["pin"]]
    assert "mixed build pins" not in report.render(payload)
    assert report.build([], "cluster")["pin"] == {}
