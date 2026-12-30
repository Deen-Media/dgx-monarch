"""tools/campaign_stats.py: the campaign exports and the report built from them.

The fixture is three synthetic records in the runner's shape: a one-GPU
reference, a pair cell that names it, and an earlier attempt of the pair cell
that refused class C. Machine names, the address and the private LoRA are
invented here and built at run time, so this file carries none of them as a
literal the leak checker would have to allow.
"""
from __future__ import annotations

import gzip
import importlib.util
import ipaddress
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"dgxm_tools_{name}", REPO / "tools" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


campaign_stats = _load("campaign_stats")
leak_check = _load("leak_check")

HEAD, SIBLING = "node" + "alpha", "node" + "beta"
ADDRESS = ".".join(["192", "168", "40", "2"])
PRIVATE_LORA = "client" + "_style_v3.safetensors"
PUBLIC_LORA = "wan2.1_SCAIL_2_DPO_lora_bf16.safetensors"
PAGE = "docs/campaign-results/fixture-2026-09.md"
COUNTERS = ("MemTotal", "MemFree", "MemAvailable", "Cached", "Buffers", "Shmem", "AnonPages", "Dirty",
            "Writeback", "Active(anon)", "Inactive(anon)", "Active(file)", "Inactive(file)", "Unevictable",
            "Mlocked", "SReclaimable", "SwapTotal", "SwapFree")


def _memory(available: float, anon: float) -> dict:
    values = dict.fromkeys(COUNTERS, 1.0)
    values.update(MemTotal=121.6, MemAvailable=available, AnonPages=anon, SwapTotal=0.0, SwapFree=0.0)
    return {c: {"min": v - 0.5 if c == "MemAvailable" else v, "peak": v, "last": v} for c, v in values.items()}


def _leg(wall: float, outcome: str = "render", message: str = "", hosts=("head", SIBLING)) -> dict:
    return {"prefix": "sweep_leg", "cached_seeded": [], "exception_type": "" if outcome == "render" else
            "dgx_monarch.capacity_agreement.FleetCapacityError", "wall_s": wall, "outcome": outcome,
            "message": message, "frames": 1,
            "memory": {h: _memory(60.0 + i, 20.0 - i) for i, h in enumerate(hosts)}}


def _record(cell_id: str, session: str, *, reference: str = "", legs: dict, loras: list, journal: dict,
            verdict: str = "PASS", observed: str = "render", started: str = "2026-09-20 10:00:00") -> dict:
    return {
        "cell": {"id": cell_id, "family": "chroma", "template": "dgx-monarch-test-chroma-lora", "klass": "image",
                 "label": "render", "quant": "fp8", "artifact_quant": "fp8_scaled", "launch_quant": "fp8",
                 "attention": "TORCH_FLASH", "resolved_attention": "TORCH_FLASH",
                 "preset": "single" if session == "local" else "auto", "mode": session, "session": session,
                 "levers": {}, "loras": loras, "text_tokens": {"positive": 44, "negative": 44}, "audio": False,
                 "reference": {"kind": "cell", "cell": reference, "bar": "step-nrms", "probe_steps": 1}
                 if reference else {"kind": "none", "bar": "reference"},
                 "unets": {"3": "Chroma1-HD-fp8_scaled.safetensors"}, "waiver": False, "waiver_guards": []},
        "pin": {"comfy_commit": "3216c62e" * 5, "monarch_commit": "a6df3d4d" * 5, "source_digest": "191c6831f086ad2c",
                "torch": "2.12.0+cu132", "nccl": "2.29.7", "gate_protocol_version": "13", "world": 2},
        "started": started, "legs": legs, "graph_digest": "db9ce96eb94841bc",
        "reset": {"fleet_kept": True, "available_gib": 68.0, "need_gib": 60.0}, "floor_reset": {},
        "findings": [], "notes": [], "cleared_stale_files": 0,
        "memory_floor": {"readings": {"head": 68.0, SIBLING: 77.0}, "errors": {}, "floor_gib": 60.0, "cleared": True},
        "ledger_rows": [{"verdict": "RETESTING", "blocked_contexts": [json.dumps({
            "resolved_topology": {"cfg": 1, "dp": 1, "fsdp": False, "ring": 1, "ulysses": 2},
            "config_source": "/home/operator/.config/dgx-monarch/cluster.toml"})]},
            {"verdict": "PASS", "max_abs_latent_diff": 0.0}] if session == "cluster" else [],
        "journal": journal, "observed": observed, "verdict": verdict,
        "fidelity": {"frames": 1, "nrms": 0.0153, "max_abs": 25, "identical": False, "bar": "step-nrms"}
        if reference else {},
    }


def _journal(host_name: str, *lines: str) -> list[str]:
    return [f"[dgx-monarch {host_name}] INFO [actor=<root>.<w{{'hosts': 0/2}}>] {line}" for line in lines]


def _write_cells(cells: Path) -> None:
    cells.mkdir(parents=True)
    lora = [{"name": PRIVATE_LORA, "node": "12", "strength": 0.8}, {"name": PUBLIC_LORA, "node": "13", "strength": 1.0}]
    records = {
        "aaaaaaaaaaa1.json": _record(
            "aaaaaaaaaaa1", "local", legs={"cold": _leg(70.0), "warm": _leg(46.0), "probe": _leg(4.0)}, loras=lora,
            journal={"head": _journal(HEAD, f"model store [cond]: load -- {PRIVATE_LORA} in 3.0s")}),
        "bbbbbbbbbbb2.json": _record(
            "bbbbbbbbbbb2", "cluster", reference="aaaaaaaaaaa1", loras=lora,
            legs={"cold": _leg(50.0), "warm": _leg(23.0), "probe": _leg(4.0)},
            journal={"head": _journal(HEAD, "USP attention kernel: TORCH_FLASH (sync_ulysses=True)",
                                      "slab residency: 13.80 GiB slab, reabsorbed 174 strays (0.6 GiB)"),
                     SIBLING: _journal(SIBLING, f"failed to connect, remote=[{ADDRESS}]:15752")}),
        "bbbbbbbbbbb2.attempt1.json": _record(
            "bbbbbbbbbbb2", "cluster", reference="aaaaaaaaaaa1", loras=lora, verdict="PASS-capacity",
            observed="refuse:C", started="2026-09-19 09:00:00",
            legs={"cold": _leg(2.0, "refuse:C", f"[dgxm:C guard=cross_rank_capacity waivable=0] rank 0 (host {HEAD})"
                                                 f' File "/home/operator/ComfyUI/comfy/x.py" {PRIVATE_LORA}')},
            journal={"head": [], SIBLING: []}),
    }
    for name, record in records.items():
        (cells / name).write_text(json.dumps(record), encoding="utf-8")


def _run(tmp_path: Path, root_name: str, check: bool = False) -> tuple[Path, list[str]]:
    cells = tmp_path / "cells"
    if not cells.exists():
        _write_cells(cells)
    root = tmp_path / root_name
    drift = campaign_stats.run({"fixture_2026-09": cells}, root, check, None)
    return root, drift


def test_a_record_cut_short_is_named_and_left_out_of_the_export(tmp_path, capsys):
    # The sweep's own reader decides, so a record the runner would run again
    # is not a traceback here either.
    cells = tmp_path / "cells"
    _write_cells(cells)
    (cells / "ccccccccccc3.json").write_text('{\n  "cell": {"id": "cc', encoding="utf-8")
    names = [name for name, _record in campaign_stats.load_records(cells)]
    assert "ccccccccccc3.json" not in names and len(names) == 3
    assert "ccccccccccc3.json" in capsys.readouterr().err


def _export(root: Path) -> Path:
    return root / "benchmark" / "reports" / "fixture_2026-09_cells.csv.gz"


def test_a_rerun_on_the_same_records_is_byte_identical(tmp_path):
    first, _ = _run(tmp_path, "one")
    second, _ = _run(tmp_path, "two")
    for relative in ("benchmark/reports/fixture_2026-09_cells.csv.gz", "docs/CAMPAIGN_RESULTS.md",
                     "docs/CAMPAIGN_COLUMNS.md", PAGE):
        assert (first / relative).read_bytes() == (second / relative).read_bytes(), relative
    data = _export(first).read_bytes()
    assert data[4:8] == b"\0\0\0\0", "gzip header must carry mtime 0"


def test_one_row_per_record_and_one_sorted_column_per_field(tmp_path):
    root, _ = _run(tmp_path, "out")
    rows = campaign_stats.read_export(_export(root))
    assert [(r["cell_id"], r["attempt"]) for r in rows] == [("aaaaaaaaaaa1", "0"), ("bbbbbbbbbbb2", "0"),
                                                             ("bbbbbbbbbbb2", "1")]
    header = list(rows[0])
    assert header[:4] == list(campaign_stats.IDENTITY)
    assert header[4:] == sorted(header[4:])
    pair = rows[1]
    for leg in ("cold", "warm", "probe"):
        for host in ("head", "sibling"):
            for stat in ("min", "peak", "last"):
                for counter in COUNTERS:
                    assert f"legs.{leg}.memory.{host}.{counter}.{stat}" in header
    assert pair["legs.warm.wall_s"] == "23.0" and pair["fidelity.nrms"] == "0.0153"
    assert pair["derived.topology"] == "auto:uly2" and pair["derived.journal_kernels"] == "TORCH_FLASH"
    assert pair["derived.slab_gib"] == "13.8" and pair["ledger.count"] == "2"
    assert json.loads(pair["ledger.verdict"]) == ["RETESTING", "PASS"]
    assert rows[2]["derived.cold.refusal_class"] == "C"
    assert rows[2]["derived.cold.refusal_guard"] == "cross_rank_capacity"


def test_private_names_are_replaced_everywhere_and_public_ones_kept(tmp_path):
    root, _ = _run(tmp_path, "out")
    outputs = [gzip.decompress(_export(root).read_bytes())]
    outputs += [(root / name).read_bytes() for name in ("docs/CAMPAIGN_RESULTS.md", "docs/CAMPAIGN_COLUMNS.md", PAGE)]
    for data in outputs:
        for secret in (HEAD, SIBLING, ADDRESS, PRIVATE_LORA, PRIVATE_LORA.removesuffix(".safetensors"),
                       "/home/", "operator"):
            assert secret.encode() not in data, secret
        assert not leak_check.scan_bytes("output", data)
    rows = campaign_stats.read_export(_export(root))
    assert json.loads(rows[0]["cell.loras.name"]) == ["lora_1.safetensors", PUBLIC_LORA]
    assert "lora_1.safetensors" in rows[0]["journal.head.text"]
    assert "<ip>" in rows[1]["journal.sibling.text"]
    assert "rank 0 (host head)" in rows[2]["legs.cold.message"]
    assert "~/ComfyUI" in rows[2]["legs.cold.message"]
    assert "~/.config" in rows[1]["ledger.blocked_contexts"]


@pytest.mark.parametrize("block", ["10.0.0.0/8", "169.254.0.0/16", "fc00::/7", "fe80::/10"])
def test_an_export_replaces_every_address_the_leak_check_reports(block):
    address = ipaddress.ip_network(block)[258]
    scrub = campaign_stats.Scrubber({}, {})
    assert scrub.text(f"peer {address}: lost, then {address}") == "peer <ip>: lost, then <ip>"
    # The candidates the leak check rejects stay as they are.
    for kept in ("built with v10.1.2.3", "at 10:20:30", "std::fd00::find", f"any of {block}"):
        assert scrub.text(kept) == kept


def _renamed(cells: Path, sibling: str, lora: str, *, journal: bool = True) -> None:
    """The fixture as a rig writes it that reaches the second machine by another name than its own."""
    for path in cells.glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8").replace(PRIVATE_LORA, lora))
        for by_host in (record["journal"], record["memory_floor"]["readings"],
                        *(leg["memory"] for leg in record["legs"].values())):
            if SIBLING in by_host:
                by_host[sibling] = by_host.pop(SIBLING)
        if not journal:
            record["journal"].pop(sibling, None)
        record["findings"] = [f"cold leg: {SIBLING} stopped; {lora.rpartition('/')[2].removesuffix('.safetensors')} "
                              f"and {lora.rpartition('/')[2]} were on it"]
        path.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize("alias", ["s2", "worker@s2", ADDRESS])
def test_a_machine_reached_by_another_name_is_replaced_by_every_name_it_has(tmp_path, alias):
    # The sweep files the readings under the config's name for the machine; the
    # findings and the log lines carry the machine's own.
    _write_cells(tmp_path / "cells")
    _renamed(tmp_path / "cells", alias, "people/ab.safetensors")
    root, _ = _run(tmp_path, "out")
    text = gzip.decompress(_export(root).read_bytes()).decode()
    pages = [(root / name).read_text() for name in ("docs/CAMPAIGN_RESULTS.md", "docs/CAMPAIGN_COLUMNS.md", PAGE)]
    for data in (text, *pages):
        assert SIBLING not in data and "s2" not in data and ADDRESS not in data
        assert "people/" not in data and "ab.safetensors" not in data
    rows = campaign_stats.read_export(_export(root))
    assert "cold leg: sibling stopped; lora_1 and lora_1.safetensors were on it" in rows[0]["findings"]


def test_the_export_refuses_while_a_machines_own_name_is_unknown(tmp_path, capsys):
    cells = tmp_path / "cells"
    _write_cells(cells)
    _renamed(cells, "s2", PRIVATE_LORA, journal=False)
    argv = ["--campaign", f"fixture_2026-09={cells}", "--root", str(tmp_path / "out")]
    assert campaign_stats.main(argv) == 2
    said = capsys.readouterr().err
    assert "--machine sibling=NAME" in said and "s2" not in said
    assert not (tmp_path / "out").exists()
    assert campaign_stats.main([*argv, "--machine", f"sibling={SIBLING}"]) == 0
    assert SIBLING.encode() not in gzip.decompress(_export(tmp_path / "out").read_bytes())


def test_two_names_of_one_machine_pass_once_each_is_given():
    # A machine renamed between two campaigns that are exported together.
    lines = [f"[dgx-monarch {name}] rank 1 is up" for name in ("boxtwo", "boxthree.lan")]
    campaigns = {"fixture_2026-09": [("a.json", {"journal": {"head": ["[dgx-monarch boxone] up"], "s2": lines}})]}
    for named in (None, {"sibling": ["boxtwo"]}, {"head": ["boxtwo", "boxthree"]}):
        with pytest.raises(campaign_stats.CampaignStatsError, match="give each of its names with --machine sibling="):
            campaign_stats.learn_hosts(campaigns, named)
    hosts = campaign_stats.learn_hosts(campaigns, {"sibling": ["boxtwo", "worker@boxthree"]})
    assert {name for name, label in hosts.items() if label == "sibling"} >= {"boxtwo", "boxthree", "boxthree.lan", "s2"}


def _with_text(cells: Path, said: str, driver: str) -> None:
    path = cells / "aaaaaaaaaaa1.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["pin"]["driver"] = driver
    record["legs"]["cold"]["message"] = said
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize("name", ["render" + "-front", "r1", "render" + "-front.studio.example"])
@pytest.mark.parametrize("account", ["", "ops:word@"])
def test_the_name_the_sweep_reached_the_driver_by_is_replaced(tmp_path, name, account):
    cells = tmp_path / "cells"
    _write_cells(cells)
    _with_text(cells, f"http://{account}{name}:8191 did not answer; {name} is down", f"http://{account}{name}:8191")
    root, _ = _run(tmp_path, "out")
    row = campaign_stats.read_export(_export(root))[0]
    assert row["pin.driver"] == "http://head:8191"
    assert row["legs.cold.message"] == "http://head:8191 did not answer; head is down"
    text = gzip.decompress(_export(root).read_bytes()).decode()
    assert not re.search(rf"\b{re.escape(name)}\b", text) and "ops:word" not in text


@pytest.mark.parametrize("address", ["http://{}:8191", "tcp!{}:26600", "https://{}.example.com:8443/prompt",
                                     "http://{}.lan/"])
def test_the_export_refuses_the_address_of_a_machine_no_record_names(tmp_path, capsys, address):
    cells, name = tmp_path / "cells", "box" + "gamma"
    _write_cells(cells)
    _with_text(cells, f"lost {address.format(name)}", "http://127.0.0.1:8191")
    argv = ["--campaign", f"fixture_2026-09={cells}", "--root", str(tmp_path / "out")]
    assert campaign_stats.main(argv) == 2
    said = capsys.readouterr().err
    assert "aaaaaaaaaaa1.json" in said and "legs.cold.message" in said and "--machine sibling=NAME" in said
    assert name not in said and not (tmp_path / "out").exists()
    given = address.format(name).split("//")[-1].split("!")[-1].split(":")[0].rstrip("/")
    assert campaign_stats.main([*argv, "--machine", f"sibling={given}"]) == 0
    assert name.encode() not in gzip.decompress(_export(tmp_path / "out").read_bytes())


def test_loopback_and_public_sites_name_no_machine(tmp_path):
    cells = tmp_path / "cells"
    _write_cells(cells)
    said = "http://localhost:8191 and http://127.0.0.1:8191, see https://pytorch.org/docs and https://github.com:443/x"
    _with_text(cells, said, "http://localhost:8191")
    root, _ = _run(tmp_path, "out")
    row = campaign_stats.read_export(_export(root))[0]
    assert row["legs.cold.message"] == said and row["pin.driver"] == "http://localhost:8191"


def test_the_report_pairs_a_cell_with_its_one_gpu_reference(tmp_path):
    root, _ = _run(tmp_path, "out")
    text = (root / PAGE).read_text()
    assert '<a id="chroma-fixture_2026-09"></a>chroma' in text
    assert "(campaign-results/fixture-2026-09.md)" in (root / "docs" / "CAMPAIGN_RESULTS.md").read_text()
    # 46.0 s on one GPU against 23.0 s on the pair.
    index = _load("campaign_stats_index")
    summary = json.loads(index.summary_json({"fixture_2026-09": campaign_stats.read_export(_export(root))}))
    pair = next(g for g in summary["fixture_2026-09"]["groups"] if g["topology"] == "auto:uly2")
    assert pair["ref_warm_s"]["median"] == 46.0
    assert pair["walls_s"]["warm"]["median"] == 23.0
    assert pair["speedup"]["median"] == 2.0
    assert "| <a id=\"chroma-fixture_2026-09\"></a>chroma | 2 | 2 | 0 | 0 | 0 | 0 | 1 | 0 |" in text
    assert "2100 MHz" in text


def test_check_passes_on_fresh_output_and_fails_on_drift(tmp_path):
    root, _ = _run(tmp_path, "out")
    assert campaign_stats.run({"fixture_2026-09": tmp_path / "cells"}, root, True, None) == []
    assert campaign_stats.run({}, root, True, None) == []
    doc = root / PAGE
    doc.write_text(doc.read_text().replace("2100 MHz", "2500 MHz"))
    assert campaign_stats.run({}, root, True, None) == [PAGE]
    assert campaign_stats.main(["--check", "--root", str(root)]) == 1


def test_the_nccl_stamp_note_shows_only_for_build_value_records_before_the_change():
    report = _load("campaign_stats_report")

    def header(*rows: dict) -> str:
        records = [{"attempt": "0", **row} for row in rows]
        return "\n".join(report.campaign_header("fixture_2026-09", records))

    old = {"pin.nccl_source": "torch-runtime", "started": "2026-09-20 10:00:00"}
    loaded = {"pin.nccl_source": "loaded-library", "started": "2026-10-07 10:00:00"}
    later_fallback = {"pin.nccl_source": "torch-runtime", "started": "2026-10-07 10:00:00"}
    assert report.NCCL_STAMP_NOTE in header(old)
    assert report.NCCL_STAMP_NOTE in header(old, loaded)
    assert report.NCCL_STAMP_NOTE not in header(loaded)
    assert report.NCCL_STAMP_NOTE not in header(later_fallback)
    assert report.NCCL_STAMP_NOTE not in header({"pin.nccl_source": "torch-runtime"})


def test_the_committed_report_matches_the_committed_exports():
    """CI holds the published pages to the exports without the private records."""
    assert campaign_stats.run({}, REPO, True, None) == []


def test_family_overview_keeps_failed_and_unscored_records():
    report = _load("campaign_stats_report")
    rows = [
        {"cell.family": "example", "verdict": "PASS", "observed": "render", "fidelity.nrms": "0.0"},
        {"cell.family": "example", "verdict": "CHECK", "observed": "render",
         "fidelity.bar": "step-nrms", "fidelity.nrms": "0.25"},
        {"cell.family": "example", "verdict": "CHECK", "observed": "render", "fidelity.bar": "step-nrms"},
        {"cell.family": "example", "verdict": "FINDING", "observed": "crash"},
        {"cell.family": "example", "verdict": "PASS-capacity", "observed": "refuse:C"},
    ]
    text = "\n".join(report.family_overview(rows, "Fixture"))
    assert '| <a id="example-fixture"></a>example | 5 | 1 | 1 | 2 | 1 | 1 | 2 | 1 | 0 |' in text


def test_a_skipped_resident_comparison_has_a_count_of_its_own():
    # A cell whose resident twin met a capacity wall keeps its PASS with no bar
    # and no number; it is in neither the scored nor the missing count, so the
    # table names it in a column of its own.
    report = _load("campaign_stats_report")
    rows = [{"cell.family": "flux2", "verdict": "PASS", "observed": "render",
             "cell.reference.kind": "resident-leg", "cell.reference.bar": "bit-identical",
             "fidelity.skipped": "resident reference refuse:C"}]
    text = "\n".join(report.family_overview(rows, "Fixture"))
    assert "| scored | missing score | skipped compare |" in text
    assert '| <a id="flux2-fixture"></a>flux2 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |' in text
    summary = json.loads(_load("campaign_stats_index").summary_json(
        {"fixture": [dict(row, attempt="0", cell_id="c1") for row in rows]}))
    assert summary["fixture"]["groups"][0]["fidelity"]["skipped"] == 1


def test_the_corrected_pages_say_when_and_what_moved():
    report = _load("campaign_stats_report")
    rows = [{"cell.family": "flux2", "verdict": "PASS", "observed": "render",
             "fidelity.skipped": "resident reference refuse:C"}] * 3
    text = "\n".join(report.family_overview(rows, "Fixture", report.CORRECTIONS["followon_2026-09"]))
    assert "**Correction (2026-12-01).**" in text and "3 primary records" in text


def test_a_recycle_the_driver_refused_is_not_counted_as_a_recycle():
    """The reset column holds the recycle's answer: ``ok``, or the failure as text."""
    rows = [{"cell.family": "flux2", "verdict": "PASS", "observed": "render", "attempt": "0",
             "cell_id": f"c{index}", "reset.recycle": answer}
            for index, answer in enumerate(["ok", "ok", "http 503", "TimeoutError: timed out", ""])]
    summary = json.loads(_load("campaign_stats_index").summary_json({"fixture": rows}))
    reset = summary["fixture"]["groups"][0]["reset"]
    assert reset["recycled"] == 2 and reset["recycle_failed"] == 2


def test_exports_with_different_headers_are_refused_by_name(tmp_path):
    """The column page takes one header for every export, so it checks that they share one."""
    index = _load("campaign_stats_index")
    same = {"one": [{"cell_id": "a", "verdict": "PASS"}], "two": [{"cell_id": "b", "verdict": "PASS"}],
            "empty": []}
    assert index.shared_header(same) == ["cell_id", "verdict"]
    assert index.shared_header({}) == [] and index.shared_header({"empty": []}) == []
    assert "Every export has the same header." in index.render_columns(same)
    for other in ([{"cell_id": "b", "verdict": "PASS", "extra.column": "1"}],
                  [{"cell_id": "b"}],
                  [{"verdict": "PASS", "cell_id": "b"}]):
        differing = {"one": same["one"], "two": other}
        try:
            index.render_columns(differing)
        except index.HeaderMismatch as refusal:
            assert "one" in str(refusal) and "two" in str(refusal)
        else:
            raise AssertionError(f"a second export with header {list(other[0])} was accepted")
    assert "extra.column" in str(_raised(index, {"one": same["one"], "two": [dict(same["two"][0], **{"extra.column": "1"})]}))

    root, _ = _run(tmp_path, "out")
    rows = campaign_stats.read_export(_export(root))
    try:
        campaign_stats.render_documents({"fixture_2026-09": rows, "later_2026-10": [dict(rows[0], new_field="1")]})
    except campaign_stats.CampaignStatsError as refusal:
        assert "new_field" in str(refusal)
    else:
        raise AssertionError("the documents were rendered over two different headers")


def _write_export(root, name, content):
    path = root / campaign_stats.REPORTS / f"{name}{campaign_stats.EXPORT_SUFFIX}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(content.encode("utf-8"), mtime=0))
    return path


@pytest.mark.parametrize("content", [
    "",
    "\n",
    "cell_id,,verdict\na,1,PASS\n",
    'cell_id,verdict,"verdict"\na,FAIL,PASS\n',
    "cell_id,verdict,verdict\n",
    "cell_id,verdict\na,PASS\nb\n",
    "cell_id,verdict\na,PASS\nb,FAIL,extra\n",
    'cell_id,verdict\na,"PASS\n',
])
def test_a_malformed_export_stops_the_report_before_any_write(tmp_path, capsys, content):
    _write_export(tmp_path, "broken", content)
    summary = tmp_path / "summary.json"
    summary.write_bytes(b"previous")
    for options in (["--summary-json", str(summary)], ["--check"]):
        assert campaign_stats.main(["--root", str(tmp_path), *options]) == 2
        assert "broken" in capsys.readouterr().err
        assert not (tmp_path / "docs").exists()
        assert summary.read_bytes() == b"previous"


@pytest.mark.parametrize("damage", ["not gzip", "truncated", "invalid block"])
def test_a_damaged_compressed_export_stops_the_report_before_any_write(tmp_path, capsys, damage):
    path = _write_export(tmp_path, "damaged", "cell_id,verdict\na,PASS\n")
    original = path.read_bytes()
    if damage == "not gzip":
        path.write_bytes(b"cell_id,verdict\na,PASS\n")
    elif damage == "truncated":
        path.write_bytes(original[:-1])
    else:
        # The gzip header is ten bytes. Deflate reserves block type 3.
        path.write_bytes(original[:10] + b"\x07" + original[11:])
    summary = tmp_path / "summary.json"
    assert campaign_stats.main(["--root", str(tmp_path), "--summary-json", str(summary)]) == 2
    error = capsys.readouterr().err
    assert path.name in error and "Traceback" not in error
    assert not (tmp_path / "docs").exists() and not summary.exists()


@pytest.mark.parametrize("first", ["cell_id,verdict\n", "cell_id,verdict\na,PASS\n"])
@pytest.mark.parametrize("second", ["verdict,cell_id\n", "cell_id,verdict,new\n", "verdict,cell_id\nFAIL,b\n"])
def test_export_headers_must_match_even_without_rows(tmp_path, capsys, first, second):
    _write_export(tmp_path, "early", first)
    _write_export(tmp_path, "late", second)
    assert campaign_stats.main(["--root", str(tmp_path)]) == 2
    error = capsys.readouterr().err
    assert "early" in error and "late" in error and "header" in error
    assert not (tmp_path / "docs").exists()


@pytest.mark.parametrize("body", ["", 'a,PASS,"first, second\r\nthird ""quoted"""\r\nb,FAIL,\r\n'])
def test_matching_export_headers_keep_their_columns_and_quoted_values(tmp_path, body):
    _write_export(tmp_path, "early", "cell_id,verdict,details\n")
    path = _write_export(tmp_path, "late", '"cell_id",verdict,details\r\n' + body)
    rows = campaign_stats.read_export(path)
    assert [row["details"] for row in rows] == (['first, second\r\nthird "quoted"', ""] if body else [])
    assert campaign_stats.main(["--root", str(tmp_path)]) == 0
    columns = (tmp_path / campaign_stats.COLUMNS_DOC).read_text()
    assert "| `details` |" in columns
    assert campaign_stats.main(["--root", str(tmp_path), "--check"]) == 0


def _raised(index, campaigns):
    try:
        index.shared_header(campaigns)
    except index.HeaderMismatch as refusal:
        return refusal
    raise AssertionError("no refusal")


def test_both_report_formats_separate_scored_missing_and_skipped_together():
    report = _load("campaign_stats_report")
    index = _load("campaign_stats_index")
    rows = [
        {"attempt": "0", "cell_id": "c1", "cell.family": "flux2", "verdict": "PASS",
         "observed": "render", "fidelity.bar": "step-nrms", "fidelity.nrms": "0.02"},
        {"attempt": "0", "cell_id": "c2", "cell.family": "flux2", "verdict": "CHECK",
         "observed": "render", "fidelity.bar": "step-nrms", "fidelity.nrms": ""},
        {"attempt": "0", "cell_id": "c3", "cell.family": "flux2", "verdict": "PASS",
         "observed": "render", "fidelity.skipped": "resident reference refuse:C"},
        {"attempt": "1", "cell_id": "c3", "cell.family": "flux2", "verdict": "PASS",
         "observed": "render", "fidelity.skipped": "resident reference refuse:C"},
    ]
    md = "\n".join(report.family_overview(report.primary(rows), "Fixture"))
    assert '| <a id="flux2-fixture"></a>flux2 | 3 | 2 | 0 | 1 | 0 | 0 | 1 | 1 | 1 |' in md
    summary = json.loads(index.summary_json({"fixture": rows}))
    fid = summary["fixture"]["groups"][0]["fidelity"]
    assert fid["scored"] == 1 and fid["missing"] == 1 and fid["skipped"] == 1


def test_published_september_pages_match_eleven_primary_and_four_attempt_skips():
    report = _load("campaign_stats_report")
    expected_primary = {
        "stable_source_2026-09": ("stable-source-2026-09.md", 3),
        "followon_2026-09": ("followon-2026-09.md", 3),
        "sweep349_2026-09": ("sweep349-2026-09.md", 5),
    }
    total_primary_skips = 0
    total_attempt_skips = 0
    for campaign, (page_name, want_primary) in expected_primary.items():
        rows = campaign_stats.read_export(REPO / campaign_stats.REPORTS / f"{campaign}{campaign_stats.EXPORT_SUFFIX}")
        prim_skips = sum(report.skipped_compare(r) for r in report.primary(rows))
        att_skips = sum(report.skipped_compare(r) for r in rows if r.get("attempt") != "0")
        assert prim_skips == want_primary
        total_primary_skips += prim_skips
        total_attempt_skips += att_skips
        page = (REPO / "docs" / "campaign-results" / page_name).read_text(encoding="utf-8")
        assert f"**Correction (2026-12-01).** Until this date the table below left the {want_primary} primary records" in page
    assert total_primary_skips == 11 and total_attempt_skips == 4


def test_a_leg_whose_sampler_failed_names_no_machine(tmp_path):
    # Its memory block holds one key, memory_error, and the reason in place of
    # the machines. Read as a machine's name it was a second sibling, and the
    # export of the whole campaign stopped.
    cells = tmp_path / "cells"
    _write_cells(cells)
    path = cells / "aaaaaaaaaaa1.json"
    record = json.loads(path.read_text())
    reason = "OSError: [Errno 28] No space left on device"
    record["legs"]["cold"]["memory"] = {"memory_error": reason}
    path.write_text(json.dumps(record))
    root, _ = _run(tmp_path, "out")
    failed, pair = campaign_stats.read_export(_export(root))[:2]
    assert failed["legs.cold.memory.memory_error"] == reason
    assert failed["derived.sampled_hosts"] == "head+sibling"
    # The other legs still name the second box, and it still reads "sibling".
    assert pair["legs.warm.memory.sibling.MemAvailable.min"] != ""
    assert SIBLING.encode() not in gzip.decompress(_export(root).read_bytes())
    columns = (root / "docs" / "CAMPAIGN_COLUMNS.md").read_text()
    assert "its sampler could not write them" in columns
