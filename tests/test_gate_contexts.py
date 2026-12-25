"""A gate verdict holds in the capability context it was read in, and every view says which.

On the pair a uly2 ceremony's RETESTING row read as "the combination's row"
while an auto render rightly took the auto context's own PASS: two contexts,
one row in every view (the ledger keeps the newest row per combination). The
views now keep the newest row per combination and context, and name it.
"""
from __future__ import annotations

import json

from dgx_monarch.gate_contexts import context_label, contexts_of, latest_by_context


def _context(**fields) -> str:
    return json.dumps({"worker_args": {}, **fields}, sort_keys=True)


AUTO = _context(topology_preset="auto")
ULY2 = _context(topology_preset="uly2")
FLEET = _context(capability="fleet_per_rank_residency")
ULY2_ON = _context(topology_preset="uly2", worker_args={"slab_weights": True})


def test_a_retest_on_one_preset_does_not_read_as_the_other_presets_row():
    rows = [
        {"key": "k", "verdict": "PASS", "capability_context": AUTO, "time": "1"},
        {"key": "k", "verdict": "PASS", "capability_context": FLEET, "time": "1"},
        {"key": "k", "verdict": "RETESTING", "blocked_contexts": [ULY2, FLEET, ULY2_ON],
         "time": "2"},
    ]
    latest = latest_by_context(rows)
    assert {context: row["verdict"] for (_key, context), row in latest.items()} == {
        AUTO: "PASS", FLEET: "RETESTING", ULY2: "RETESTING", ULY2_ON: "RETESTING"}
    assert contexts_of(rows[2]) == [ULY2, FLEET, ULY2_ON]


def test_a_context_is_named_by_its_preset_or_fleet_and_its_residency():
    assert context_label(AUTO) == "topology auto, slab auto, low-RSS auto"
    assert context_label(ULY2_ON) == "topology uly2, slab on, low-RSS auto"
    assert context_label(FLEET).startswith("Fleet, ")
    assert context_label(_context(topology_preset="uly2+fsdp", proof_scope="fsdp")) == (
        "topology uly2+fsdp (FSDP clean reload), slab auto, low-RSS auto")
    assert context_label(None) == "no context (an older row)"
    assert context_label("{not json") == "an unreadable context"


def test_studios_gate_report_keeps_the_newest_rows_and_counts_the_ones_it_leaves_out(tmp_path, monkeypatch):
    from dgx_monarch.gate_ledger import GateLedger
    from dgx_monarch.studio import management_reports

    rows = [{"key": f"k{index:05d}", "verdict": "PASS", "capability_context": AUTO} for index in range(4100)]
    monkeypatch.setattr(GateLedger, "entries", lambda self: rows)
    monkeypatch.setattr(GateLedger, "entries_with_integrity", lambda self: (list(enumerate(rows, 1)), None))
    monkeypatch.setattr(management_reports.gate_repair, "find_orphans",
                        lambda entries: ([(line, row, [AUTO]) for line, row in entries], 0))
    parameters = {"report_dir": str(tmp_path)}
    report = management_reports.gate_plan("gate.inspect", parameters)
    assert (len(report["rows"]), report["omitted_rows"]) == (4096, 4)
    assert (report["rows"][0]["key"], report["rows"][-1]["key"]) == ("k00004", "k04099")
    repair = management_reports.gate_plan("gate.repair.preview", parameters)
    assert (repair["rows"][0]["line"], repair["rows"][-1]["line"], repair["omitted_rows"]) == (5, 4100, 4)
    del rows[4096:]
    assert management_reports.gate_plan("gate.inspect", parameters)["omitted_rows"] == 0


def test_the_gate_list_command_prints_one_line_per_combination_and_context(tmp_path, capsys):
    from types import SimpleNamespace

    from dgx_monarch.cli import main as cli_main
    from dgx_monarch.gate_ledger import GateLedger

    ledger = GateLedger(str(tmp_path))
    ledger.record("k", "a", "c", "PASS", {"model": "m.safetensors"}, json.loads(AUTO))
    ledger.record("k", "a", "c", "INCONCLUSIVE", {"model": "m.safetensors"}, json.loads(ULY2))
    args = SimpleNamespace(gate_action="list", report_dir=str(tmp_path), timeout=60, host=None)
    assert cli_main.cmd_gate(args) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert "PASS" in lines[0] and "[topology auto," in lines[0]
    assert "INCONCLUSIVE" in lines[1] and "[topology uly2," in lines[1]


def test_a_context_as_built_reads_as_its_stored_form():
    assert context_label(json.loads(ULY2_ON)) == context_label(ULY2_ON)
    assert context_label(_context(topology_preset="auto", worker_args={"slab_weights": [1]})) == (
        "topology auto, slab auto, low-RSS auto")  # an odd value never breaks a view


def test_the_stock_refusal_names_the_context_its_state_was_read_in(monkeypatch):
    from dgx_monarch.nodes import refusal_lead
    from test_graph_load_price import _worker_stock_refusal

    worker = _worker_stock_refusal(monkeypatch)
    seen = []

    @refusal_lead.lead_with_refusal
    def render():
        refusal_lead.note_forced_stock("stale", context_label(ULY2_ON))
        seen.append(refusal_lead.forced_stock_text(worker, "stale"))

    render()
    assert "(stale, read in the context topology uly2, slab on, low-RSS auto)" in seen[0]
    assert "read in the context" not in refusal_lead.forced_stock_text(worker, "stale")


def test_the_fleet_fallback_names_its_context(monkeypatch, caplog):
    import logging
    from types import SimpleNamespace

    from dgx_monarch.nodes import fleet_policy, gate

    def unreadable(*_a, **_k):
        raise RuntimeError("ledger unreadable")

    monkeypatch.setattr(gate, "_effective_worker_args", unreadable)
    spec = SimpleNamespace(mesh=SimpleNamespace(worker_args={"slab_weights": True}),
                           request_dict=lambda: {"unet_name": "m.safetensors"})
    handle = SimpleNamespace(config=SimpleNamespace(worker_args={}))
    with caplog.at_level(logging.WARNING):
        fleet_policy._fleet_worker_policy(spec, handle)
    assert any("read in a context the lookup could not build" in record.getMessage()
               for record in caplog.records)


def test_the_finished_notice_names_the_preset_the_verdict_holds_for(monkeypatch):
    from dgx_monarch import first_render

    sent = []
    monkeypatch.setattr(first_render, "notice", lambda *args, **kwargs: sent.append(args))
    monkeypatch.setattr(first_render, "_tell_tracker", lambda *_args: None)
    first_render.gate_started("unknown", None, "uly2")
    first_render.gate_finished({"verdict": "PASS", "wall_s": 3.0})
    assert sent[-1][1].startswith("auto-gate: identity gate PASS on topology uly2 in 3.0s")
    first_render.gate_finished({"verdict": "PASS"})  # the window closed; no preset lingers
    assert sent[-1][1].startswith("auto-gate: identity gate PASS. ")


def test_auto_context_label_distinguishes_resolved_topologies_across_all_views(tmp_path, capsys):
    from types import SimpleNamespace

    from dgx_monarch.cli import main as cli_main
    from dgx_monarch.gate_contexts import ledger_summary
    from dgx_monarch.gate_ledger import GateLedger
    from dgx_monarch.studio import management_reports

    auto_cfg2 = _context(
        topology_preset="auto",
        resolved_topology={"ulysses": 1, "ring": 1, "cfg": 2, "dp": 1, "fsdp": False},
    )
    auto_uly2 = _context(
        topology_preset="auto",
        resolved_topology={"ulysses": 2, "ring": 1, "cfg": 1, "dp": 1, "fsdp": False},
    )
    auto_hyb = _context(
        topology_preset="auto",
        resolved_topology={"ulysses": 2, "ring": 2, "cfg": 1, "dp": 1, "fsdp": False},
    )
    auto_uly4 = _context(
        topology_preset="auto",
        resolved_topology={"ulysses": 4, "ring": 1, "cfg": 1, "dp": 1, "fsdp": False},
    )
    explicit_uly2 = _context(
        topology_preset="uly2",
        resolved_topology={"ulysses": 2, "ring": 1, "cfg": 1, "dp": 1, "fsdp": False},
    )
    bad_auto = _context(topology_preset="auto", resolved_topology={"ulysses": True})
    null_degree_auto = _context(
        topology_preset="auto",
        resolved_topology={"ulysses": 1, "ring": 1, "cfg": None, "dp": 1, "fsdp": False},
    )
    partial_auto = _context(topology_preset="auto", resolved_topology={"fsdp": False})
    missing_fsdp_auto = _context(
        topology_preset="auto",
        resolved_topology={"ulysses": 1, "ring": 1, "cfg": 2, "dp": 1},
    )

    assert context_label(auto_cfg2) == "topology auto (cfg2), slab auto, low-RSS auto"
    assert context_label(auto_uly2) == "topology auto (uly2), slab auto, low-RSS auto"
    assert context_label(auto_hyb) == "topology auto (uly2+ring2), slab auto, low-RSS auto"
    assert context_label(auto_uly4) == "topology auto (uly4), slab auto, low-RSS auto"
    assert context_label(explicit_uly2) == "topology uly2, slab auto, low-RSS auto"
    assert context_label(AUTO) == "topology auto, slab auto, low-RSS auto"
    assert context_label(bad_auto) == "topology auto, slab auto, low-RSS auto"
    assert context_label(null_degree_auto) == "topology auto, slab auto, low-RSS auto"
    assert context_label(partial_auto) == "topology auto, slab auto, low-RSS auto"
    assert context_label(missing_fsdp_auto) == "topology auto, slab auto, low-RSS auto"
    assert context_label(FLEET) == "Fleet, slab auto, low-RSS auto"

    ledger = GateLedger(str(tmp_path))
    for ctx in (auto_cfg2, auto_uly2, auto_hyb, auto_uly4):
        ledger.record("k", "a", "c", "PASS", {"model": "m.safetensors"}, json.loads(ctx))

    # 1. CLI gate list shows every distinct auto resolved topology.
    args = SimpleNamespace(gate_action="list", report_dir=str(tmp_path), timeout=60, host=None)
    assert cli_main.cmd_gate(args) == 0
    out = capsys.readouterr().out
    for tag in ("topology auto (cfg2)", "topology auto (uly2)",
                "topology auto (uly2+ring2)", "topology auto (uly4)"):
        assert tag in out

    # 2. Route ledger_summary and Studio management_reports.gate_plan both surface distinct labels.
    summary = ledger_summary(ledger.entries())
    summary_labels = {row["context"] for row in summary["latest"]}
    assert {
        "topology auto (cfg2), slab auto, low-RSS auto",
        "topology auto (uly2), slab auto, low-RSS auto",
        "topology auto (uly2+ring2), slab auto, low-RSS auto",
        "topology auto (uly4), slab auto, low-RSS auto",
    } <= summary_labels

    plan = management_reports.gate_plan("gate.inspect", {"report_dir": str(tmp_path)})
    studio_labels = {row["context"] for row in plan["rows"]}
    assert studio_labels == summary_labels


def test_studios_gate_inspection_names_the_same_models_as_the_gate_list_command(tmp_path, capsys):
    from types import SimpleNamespace

    from dgx_monarch.cli import main as cli_main
    from dgx_monarch.gate_ledger import GateLedger
    from dgx_monarch.studio import management_reports

    models = ["anima-base-v1.0.safetensors", "kroma-v0.3.1-turbo-opd.safetensors",
              "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "m.safetensors", "m.sft", "m-v1.5.gguf", "m.ckpt", "m.pt", "m-v1.5.pt", "m.pth", "m.bin",
              "krea/turbo-v1.0/kroma-v0.3.1.safetensors", "node-base-v1.0.safetensors", "spark-tests/my-node-v2.sft"]
    ledger = GateLedger(str(tmp_path))
    for index, model in enumerate(models):
        ledger.record(f"k{index}", "a", "c", "PASS", {"model": model}, json.loads(AUTO))
    args = SimpleNamespace(gate_action="list", report_dir=str(tmp_path), timeout=60, host=None)
    assert cli_main.cmd_gate(args) == 0
    printed = capsys.readouterr().out.splitlines()
    rows = management_reports.gate_plan("gate.inspect", {"report_dir": str(tmp_path)})["rows"]
    assert [row["model"] for row in rows] == models
    stored = ledger.entries()
    for field in ("dgx_monarch", "dgx_source"):
        assert [row[field] for row in rows] == [row[field] for row in stored]
    assert [f"{row['verdict']:12s} {row['model']:45s} loras={row.get('loras', '?')} comfy={row.get('comfy', '?')} "
            f"{row.get('time', '')} [{row['context']}]" for row in rows] == printed


def test_studios_gate_inspection_hides_a_path_and_a_host_and_keeps_a_refusal_and_an_empty_field(tmp_path):
    from dgx_monarch.gate_ledger import GateLedger
    from dgx_monarch.studio import management_reports

    shown = {
        "/home/user/models/anima-v1.0.safetensors": "[path redacted]/anima-v1.0.safetensors",
        "~/models/spark-b.safetensors": "[path redacted]",
        "../models/a.safetensors": "[path redacted]",
        "krea/../../a.safetensors": "[path redacted]",
        "192.0.2.5/a.safetensors": "[network identity redacted][path redacted]",
        "nas.example.com/a.safetensors": "[path redacted]",
        "nas.example.com_old/a.safetensors": "[path redacted]",
        "a.safetensors + /home/user/b.safetensors": "a.safetensors + [path redacted]",
        "a/" * 200 + "b.safetensors": "[path redacted]",
        "render.example.internal": "[network identity redacted]",
        "rig-192.0.2.5.safetensors": "rig-[network identity redacted].safetensors",
    }
    ledger = GateLedger(str(tmp_path))
    kept = {"run_id": "", "refusal_type": "UnsupportedModelError/class-P guard=none",
            "capacity_detail": "ActorError/class-C guard=stock_load_preflight", "inconclusive_kind": "RuntimeError/untagged"}
    for index, model in enumerate(shown):
        ledger.record(f"k{index}", "a", "c", "PASS", {"model": model, **kept}, json.loads(AUTO))
    ledger.record("last", "a", "c", "PASS", {
        "model": "", "refusal_type": "models/private/class-P", "capacity_detail": "see /srv/spark-b/notes"},
        json.loads(AUTO))
    *rows, last = management_reports.gate_plan("gate.inspect", {"report_dir": str(tmp_path)})["rows"]
    assert [row["model"] for row in rows] == list(shown.values())
    assert all({name: row[name] for name in kept} == kept for row in rows)
    assert (last["model"], last["refusal_type"], last["capacity_detail"]) == (
        "", "[path redacted]", "see [path redacted]")
