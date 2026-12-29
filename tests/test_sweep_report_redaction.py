"""The sweep's shared report, Markdown and JSON alike, carries no name of the rig.

The report is the file an operator pastes on a pull request, so the driver's
and the sibling's hosts, this box's host name and any private address in a
finding are redacted in both files, and both are checked before either is
written. Loopback stays: it names no machine. Host names here are fictional
and every address is built at run time, so this file itself holds none.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.sweep import matrix, records, report, run  # noqa: E402

SIBLING = "rigbox-north"
LOCAL = "rigbox-south"
ADDRESS = ".".join(["192", "168", "40", "7"])


@pytest.fixture(autouse=True)
def _this_box(monkeypatch):
    monkeypatch.setattr(matrix.socket, "gethostname", lambda: f"{LOCAL}.lan")


def _record(driver: str, finding: str) -> dict:
    return {"cell": {"id": "abc123def456", "label": "render", "template": "flux_dev",
                     "preset": "uly2", "attention": "TORCH_FLASH", "session": "cluster"},
            "pin": {"comfy_commit": "1" * 40, "source_digest": "3" * 16, "torch": "2.15.0",
                    "nccl": "2.32.3", "gate_protocol_version": "9", "driver": driver, "world": 2},
            "verdict": "FINDING", "observed": "crash",
            "legs": {"cold": {"outcome": "crash", "wall_s": 1.0}},
            "findings": [finding], "fidelity": {}}


def _report(tmp_path: Path, driver: str, finding: str) -> tuple[int, Path]:
    out = tmp_path / "out"
    run.write_record(out, "abc123def456", _record(driver, finding))
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      f'driver = "{driver}"\nsibling = "operator@{SIBLING}"\n'
                      'attach_pace_s = 1.0\n')
    return report.main(["--config", str(config), "--session", "cluster"]), out


def _both(out: Path) -> str:
    return (out / "summary_cluster.md").read_text() + (out / "summary_cluster.json").read_text()


def test_a_driver_off_loopback_is_redacted_in_both_files(tmp_path):
    code, out = _report(tmp_path, f"http://{SIBLING}-driver:8191", "cold leg: crash")
    assert code == 0
    assert f"{SIBLING}-driver" not in _both(out)
    assert json.loads((out / "summary_cluster.json").read_text())["pin"]["driver"] \
        == "[host redacted]"


def test_rig_names_and_private_addresses_in_a_finding_are_redacted(tmp_path):
    finding = (f"cold leg: the Worker on {SIBLING} at {ADDRESS} stopped answering; "
               f"{LOCAL} kept running")
    code, out = _report(tmp_path, "http://127.0.0.1:8191", finding)
    assert code == 0
    text = _both(out)
    assert SIBLING not in text and LOCAL not in text and ADDRESS not in text
    assert "operator" not in text
    assert "the Worker on [host redacted] at [host redacted] stopped answering" in text


def test_a_short_host_name_inside_another_word_neither_redacts_nor_refuses(tmp_path,
                                                                          monkeypatch):
    # A box named like the first part of a template name, and a two-letter ssh
    # account: the check reads a rig name as the redaction does, whole, so a
    # report whose rows merely contain those letters is written as it is.
    monkeypatch.setattr(matrix.socket, "gethostname", lambda: "dgx")
    out = tmp_path / "out"
    record = _record("http://127.0.0.1:8191", "cold leg: crash on the label table")
    record["cell"]["template"] = "dgx-monarch-chroma-t2i"
    run.write_record(out, "abc123def456", record)
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      f'sibling = "ab@{SIBLING}"\nattach_pace_s = 1.0\n')
    assert report.main(["--config", str(config), "--session", "cluster"]) == 0
    text = _both(out)
    assert "dgx-monarch-chroma-t2i" in text and "the label table" in text


def test_a_value_left_only_in_the_json_stops_both_writes(tmp_path, monkeypatch):
    # The Markdown never prints the pin, so a driver address left in the JSON
    # alone is the case the check of the JSON exists for.
    monkeypatch.setattr(matrix, "redact_rig", lambda value, identities, loras=None: value)
    with pytest.raises(SystemExit):
        _report(tmp_path, f"http://{SIBLING}-driver:8191", "cold leg: crash")
    out = tmp_path / "out"
    assert not (out / "summary_cluster.md").exists()
    assert not (out / "summary_cluster.json").exists()


def _dotted(*parts: int) -> str:
    return ".".join(str(part) for part in parts)


@pytest.mark.parametrize("address", [
    _dotted(10, 1, 2, 3), _dotted(172, 16, 0, 1), _dotted(172, 31, 255, 1),
    _dotted(192, 168, 1, 2), _dotted(100, 64, 0, 1), _dotted(100, 127, 255, 1),
    _dotted(169, 254, 3, 4),
])
def test_an_address_in_each_private_range_is_redacted(address):
    assert matrix.redact_rig(f"peer {address} lost", []) == "peer [host redacted] lost"
    assert matrix.private_addresses(f"peer {address} lost") == [address]


@pytest.mark.parametrize("address", [
    _dotted(100, 63, 0, 1), _dotted(100, 128, 0, 1), _dotted(172, 15, 0, 1),
    _dotted(172, 32, 0, 1), _dotted(11, 0, 0, 1), _dotted(127, 0, 0, 1),
])
def test_an_address_beside_the_private_ranges_stays(address):
    assert matrix.redact_rig(f"peer {address} lost", []) == f"peer {address} lost"
    assert matrix.private_addresses(f"peer {address} lost") == []


def _v6(*groups: str, zone: str = "") -> str:
    return ":".join(groups) + (f"%{zone}" if zone else "")


@pytest.mark.parametrize("address", [
    _v6("fc00", "", "1"), _v6("FC00", "", "1"), _v6("fdff", "", "2"), _v6("FD7A", "115C", "", "12"),
    _v6("fe80", "", "1"), _v6("FE80", "", "1", zone="enp1s0"), _v6("Fe9f", "", "1"),
    _v6("FEBF", "", "1"),
])
def test_a_private_ipv6_address_in_any_case_is_redacted(address):
    # An address is read without regard to case, as tools print either.
    assert matrix.redact_rig(f"peer {address} lost", []) == "peer [host redacted] lost"
    assert matrix.private_addresses(f"peer {address} lost") == [address]


@pytest.mark.parametrize("text", [
    _v6("fbff", "", "1"), _v6("FBFF", "", "1"), _v6("fec0", "", "1"), _v6("FEC0", "", "1"),
    _v6("", "", "1"), "FC00:", "FEED:beef", "FE80",
])
def test_ipv6_beside_the_private_blocks_stays(text):
    assert matrix.redact_rig(f"peer {text} lost", []) == f"peer {text} lost"
    assert matrix.private_addresses(f"peer {text} lost") == []


def test_a_recorded_driver_the_config_does_not_name_is_redacted(tmp_path):
    # The record was written under another config, with a host-name driver.
    out = tmp_path / "out"
    run.write_record(out, "abc123def456", _record("http://rigbox-east:8191", "cold leg: crash"))
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      'driver = "http://127.0.0.1:8191"\nattach_pace_s = 1.0\n')
    assert report.main(["--config", str(config), "--session", "cluster"]) == 0
    assert "rigbox-east" not in _both(out)


ULA = ":".join(["fd7a", "115c", "a1e0"]) + "::12"
LINK_LOCAL = _v6("fe80", "", "1")


def test_every_drivers_name_is_redacted_when_the_records_come_from_two_builds(tmp_path):
    """A summary of mixed pins lists each pin and gives each row its own: both shapes
    pass through the redaction, in the Markdown and in the JSON."""
    out = tmp_path / "out"
    first = _record("http://rigbox-east:8191", "cold leg: crash")
    second = _record(f"http://[{ULA}]:8191", "cold leg: crash")
    second["cell"] = dict(second["cell"], id="fed654cba321")
    second["pin"] = dict(second["pin"], source_digest="4" * 16)
    run.write_record(out, "abc123def456", first)
    run.write_record(out, "fed654cba321", second)
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      'driver = "http://127.0.0.1:8191"\nattach_pace_s = 1.0\n')
    assert report.main(["--config", str(config), "--session", "cluster"]) == 0
    text = _both(out)
    assert "rigbox-east" not in text and ULA not in text and "fd7a" not in text.lower()
    payload = json.loads((out / "summary_cluster.json").read_text())
    assert payload["pin"]["mixed"] is True and len(payload["pin"]["pins"]) == 2
    assert payload["pin"]["differs"] == ["driver", "source_digest"]
    assert [row["pin"]["source_digest"] for row in payload["rows"]] == ["3" * 16, "4" * 16]


def test_private_ipv6_and_a_rig_name_in_another_case_are_redacted(tmp_path):
    finding = (f"cold leg: peer {ULA} and {LINK_LOCAL}%enp1s0 lost; {SIBLING.upper()} and "
               f"{LOCAL.title()} stopped; ::1 stays")
    code, out = _report(tmp_path, "http://127.0.0.1:8191", finding)
    assert code == 0
    text = _both(out)
    for gone in (ULA, LINK_LOCAL, SIBLING.upper(), LOCAL.title()):
        assert gone not in text, gone
    assert "::1 stays" in text


def test_the_check_names_private_ipv6_that_survives():
    assert matrix.private_addresses(f"a {ULA} b {LINK_LOCAL} c ::1") == sorted([ULA, LINK_LOCAL])


def test_a_loopback_driver_stays(tmp_path):
    code, out = _report(tmp_path, "http://127.0.0.1:8191", "cold leg: crash")
    assert code == 0
    assert json.loads((out / "summary_cluster.json").read_text())["pin"]["driver"] \
        == "http://127.0.0.1:8191"


def test_a_name_the_redaction_misses_stops_both_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "redact_rig", lambda value, identities, loras=None: value)
    with pytest.raises(SystemExit):
        _report(tmp_path, "http://127.0.0.1:8191", f"cold leg: {SIBLING} stopped")
    out = tmp_path / "out"
    assert not (out / "summary_cluster.md").exists()
    assert not (out / "summary_cluster.json").exists()


def test_a_single_character_sibling_is_redacted_alone_and_kept_inside_longer_words(
        tmp_path, monkeypatch):
    out = tmp_path / "out"
    finding = "cold leg: host q and Q stopped during quick queue q-1 check"
    run.write_record(out, "abc123def456", _record("http://127.0.0.1:8191", finding))
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      'driver = "http://127.0.0.1:8191"\nsibling = "q"\nattach_pace_s = 1.0\n')
    assert report.main(["--config", str(config), "--session", "cluster"]) == 0
    md = (out / "summary_cluster.md").read_text()
    js = (out / "summary_cluster.json").read_text()
    expected = "host [host redacted] and [host redacted] stopped during quick queue q-1 check"
    for content in (md, js):
        assert expected in content
        assert " host q " not in content and " and Q " not in content
        assert "quick" in content and "queue" in content and "q-1" in content

    # Bypassing redaction on a single-character identity must refuse both files.
    out2 = tmp_path / "out2"
    run.write_record(out2, "abc123def456", _record("http://127.0.0.1:8191", finding))
    config2 = tmp_path / "sweep2.toml"
    config2.write_text(f'out_dir = "{out2}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                       'driver = "http://127.0.0.1:8191"\nsibling = "q"\nattach_pace_s = 1.0\n')
    monkeypatch.setattr(matrix, "redact_rig", lambda value, identities, loras=None: value)
    with pytest.raises(SystemExit):
        report.main(["--config", str(config2), "--session", "cluster"])
    assert not (out2 / "summary_cluster.md").exists()
    assert not (out2 / "summary_cluster.json").exists()


def test_a_single_character_sibling_present_in_report_prose_refuses_both_files(tmp_path):
    out = tmp_path / "out"
    run.write_record(out, "abc123def456", _record("http://127.0.0.1:8191", "cold leg: crash"))
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      'driver = "http://127.0.0.1:8191"\nsibling = "a"\nattach_pace_s = 1.0\n')
    with pytest.raises(SystemExit):
        report.main(["--config", str(config), "--session", "cluster"])
    assert not (out / "summary_cluster.md").exists()
    assert not (out / "summary_cluster.json").exists()


def test_markdown_only_and_json_only_leaks_are_each_refused_independently(tmp_path, monkeypatch):
    # Leak in Markdown alone while JSON stays clean.
    out_md = tmp_path / "out_md"
    run.write_record(out_md, "abc123def456", _record("http://127.0.0.1:8191", "cold leg: crash"))
    cfg_md = tmp_path / "md.toml"
    cfg_md.write_text(f'out_dir = "{out_md}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      f'sibling = "{SIBLING}"\nattach_pace_s = 1.0\n')
    monkeypatch.setattr(report, "render", lambda _payload: f"# leaked {SIBLING}\n")
    with pytest.raises(SystemExit):
        report.main(["--config", str(cfg_md), "--session", "cluster"])
    assert not (out_md / "summary_cluster.md").exists()
    assert not (out_md / "summary_cluster.json").exists()

    # Leak in JSON alone while Markdown stays clean.
    out_js = tmp_path / "out_js"
    run.write_record(out_js, "abc123def456", _record("http://127.0.0.1:8191", f"cold leg: {SIBLING}"))
    cfg_js = tmp_path / "js.toml"
    cfg_js.write_text(f'out_dir = "{out_js}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      f'sibling = "{SIBLING}"\nattach_pace_s = 1.0\n')
    monkeypatch.setattr(report, "render", lambda _payload: "# clean summary\n")
    monkeypatch.setattr(matrix, "redact_rig", lambda value, identities, loras=None: value)
    with pytest.raises(SystemExit):
        report.main(["--config", str(cfg_js), "--session", "cluster"])
    assert not (out_js / "summary_cluster.md").exists()
    assert not (out_js / "summary_cluster.json").exists()


def test_configured_and_recorded_driver_hosts_are_both_redacted(tmp_path):
    out = tmp_path / "out"
    run.write_record(out, "abc123def456", _record(
        "http://rigbox-recorded:8191", "cold leg: rigbox-configured lost rigbox-recorded"))
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      'driver = "http://rigbox-configured:8191"\nattach_pace_s = 1.0\n')
    assert report.main(["--config", str(config), "--session", "cluster"]) == 0
    text = _both(out)
    assert "rigbox-configured" not in text and "rigbox-recorded" not in text


def test_the_counts_table_carries_no_rig_name(tmp_path, monkeypatch):
    out = tmp_path / "out"
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      f'sibling = "{SIBLING}"\nattach_pace_s = 1.0\n')
    monkeypatch.setattr(matrix, "build_cells", lambda config: (
        [], [f"flux_dev: the header read on {SIBLING} at {ADDRESS} failed"], []))
    assert matrix.main(["--config", str(config)]) == 0
    table = (out / "cells_counts.md").read_text()
    assert SIBLING not in table and ADDRESS not in table and "[host redacted]" in table


@pytest.mark.parametrize("lora", ["style_of_a_client_v3.safetensors", "clients/ab.safetensors"])
def test_no_shared_file_carries_a_lora_name(tmp_path, monkeypatch, lora):
    """The counts table and both summary files are what an operator hands on.

    The config names the LoRA, a record holds it by its path, and a refusal can
    name the file alone or its stem.
    """
    leaf = lora.rpartition("/")[2]
    stem = leaf.removesuffix(".safetensors")
    out, config = tmp_path / "out", tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\nattach_pace_s = 1.0\n'
                      f'driver = "http://127.0.0.1:8191"\n[loras]\nflux_dev = ["{lora}"]\n')
    record = _record("http://127.0.0.1:8191", f"cold leg: {leaf} patches no layer; {stem} was skipped ({lora}); "
                                              "only_in_the_record was skipped")
    record["cell"]["loras"] = [{"name": lora, "node": "7", "strength": 0.8},
                               {"name": "only_in_the_record.safetensors", "node": "8", "strength": 1.0}]
    run.write_record(out, "abc123def456", record)
    monkeypatch.setattr(matrix, "build_cells", lambda config: ([], [f"flux_dev: {lora} pins attention"], []))
    assert matrix.main(["--config", str(config)]) == 0
    assert report.main(["--config", str(config), "--session", "cluster"]) == 0
    table, text = (out / "cells_counts.md").read_text(), _both(out)
    for shared in (table, text):
        assert matrix.whole_name(stem).search(shared) is None and leaf not in shared
        assert "only_in_the_record" not in shared
    # One number for one file, in every file the sweep writes.
    assert "flux_dev: lora_1 pins attention" in table
    assert "cold leg: lora_1 patches no layer; lora_1 was skipped (lora_1); lora_2 was skipped" in text


@pytest.mark.parametrize("word", [*report.COLUMNS, "session", "rows", "findings", "pin"])
def test_a_lora_named_like_a_word_of_the_report_takes_only_its_own_name(tmp_path, monkeypatch, word):
    out, config = tmp_path / "out", tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\nattach_pace_s = 1.0\n'
                      f'driver = "http://127.0.0.1:8191"\n[loras]\nflux_dev = ["{word}.safetensors"]\n')
    run.write_record(out, "abc123def456", _record("http://127.0.0.1:8191", f"crash on {word}.safetensors"))
    assert report.main(["--config", str(config), "--session", "cluster"]) == 0
    assert "| " + " | ".join(report.COLUMNS) + " |" in (out / "summary_cluster.md").read_text()
    summary = json.loads((out / "summary_cluster.json").read_text())
    assert summary["findings"][0].endswith("crash on lora_1") and set(report.COLUMNS) <= set(summary["rows"][0])
    # The name left in a value still stops both writes.
    (out / "summary_cluster.md").unlink()
    monkeypatch.setattr(matrix, "redact_rig", lambda value, identities, loras=None: value)
    with pytest.raises(SystemExit):
        report.main(["--config", str(config), "--session", "cluster"])
    assert not (out / "summary_cluster.md").exists()


@pytest.mark.parametrize("names", [["lora_1.safetensors"], ["a.safetensors", "sub/LoRA_1.safetensors", "b.safetensors"]])
def test_a_lora_file_that_is_named_like_a_stand_in_is_replaced_too(names):
    stand_ins = records.lora_stand_ins(names)
    text = records.names_replacer(stand_ins)("cell loads " + ", ".join(names))
    assert records.surviving_names(text, stand_ins) == []
    assert len({stand_ins[name] for name in names}) == len(names)


@pytest.mark.parametrize("ends", ["returns", "refuses"])
def test_the_matrix_quiets_the_packs_loggers_only_while_it_runs(tmp_path, monkeypatch, ends):
    # main runs inside other interpreters too (this test session among them),
    # so it hands back each level it raised, on a refusal as on a return.
    logger = logging.getLogger("dgx_monarch.sweep_matrix_probe")
    logger.setLevel(logging.INFO)
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{tmp_path / "out"}"\ncomfy_dir = "{tmp_path}"\n'
                      'attach_pace_s = 1.0\n')
    seen = []

    def build_cells(config):
        seen.append(logger.level)
        if ends == "refuses":
            raise matrix.ConfigError("a bad artifact group")
        return [], [], []

    monkeypatch.setattr(matrix, "build_cells", build_cells)
    try:
        if ends == "refuses":
            with pytest.raises(SystemExit):
                matrix.main(["--config", str(config), "--dry-run"])
        else:
            assert matrix.main(["--config", str(config), "--dry-run"]) == 0
        assert seen == [logging.WARNING]
        assert logger.level == logging.INFO
    finally:
        logger.setLevel(logging.NOTSET)
