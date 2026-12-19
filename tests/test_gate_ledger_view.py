"""One immutable ledger decision across several Gate capabilities."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from dgx_monarch import gate_ledger as gate


def _row(verdict="PASS", **fields):
    return {"key": "a", "artifacts": "digest", "comfy": "commit", "verdict": verdict,
            "gate_protocol": gate.GATE_PROTOCOL_VERSION, "dgx_monarch": gate.__version__,
            "capability_context": "scope", "dgx_source": "a" * 64, **fields}


@pytest.fixture
def provenance(monkeypatch):
    calls = []

    def read():
        calls.append(True)
        return "a" * 64 if len(calls) == 1 else "b" * 64

    monkeypatch.setattr(gate.runtime_provenance, "cached_dgx_source_manifest_sha256", read)
    return calls


def _lookup(view, key="a", digest="digest", context="scope"):
    return view.lookup_with_integrity(key, digest, "commit", context)


def test_one_scan_and_one_source_despite_intervening_writes(monkeypatch, provenance):
    rows = [_row(), _row(key="b")]
    scans = []

    def read():
        scans.append(len(rows))
        return list(enumerate(rows, 1)), 0

    ledger = SimpleNamespace(entries_with_integrity=read)
    view = gate.GateLedgerView.from_ledger(ledger)
    rows.append(_row("FAIL"))
    monkeypatch.setattr(gate, "__version__", "different")
    monkeypatch.setattr(gate, "GATE_PROTOCOL_VERSION", view.protocol + 1)
    assert [_lookup(view, key).state for key in ("a", "b", "a")] == ["pass"] * 3
    assert view.version == rows[0]["dgx_monarch"]
    assert view.source == rows[0]["dgx_source"]
    assert scans == [2] and len(provenance) == 1
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gate, "__version__", view.version)
        patch.setattr(gate, "GATE_PROTOCOL_VERSION", view.protocol)
        next_view = gate.GateLedgerView.from_ledger(ledger)
        assert _lookup(next_view).state == "fail"
        assert _lookup(next_view, "b").state == "stale"
    assert scans == [2, 3] and len(provenance) == 2


def test_neither_the_reader_nor_a_consumer_can_mutate_the_view(provenance):
    row = _row("RETESTING", blocked_contexts=["scope"], quarantine_levers=[])
    del row["capability_context"]
    view = gate.GateLedgerView.from_ledger(SimpleNamespace(entries_with_integrity=lambda: ([(3, row)], 2)))
    row["blocked_contexts"].clear()
    row["verdict"] = "PASS"
    line, record = view.entries[0]
    assert (line, view.last_damage_line) == (3, 2)
    record["blocked_contexts"].clear()
    result = _lookup(view)
    assert result.state == "inconclusive" and result.session_pass_safe
    result.entry["quarantine_levers"].append("slab")
    result.entry["verdict"] = "PASS"
    assert view.entries[0][1]["quarantine_levers"] == []
    assert _lookup(view).entry["verdict"] == "RETESTING"
    assert _lookup(view, context="elsewhere").state == "stale"


@pytest.mark.parametrize(("verdict", "complete", "expected"), [
    ("PASS", True, "pass"), ("PASS", False, "stale"),
    ("FAIL", True, "fail"), ("FAIL", False, "fail"),
])
def test_legacy_aggregate_policy_survives_batching(provenance, verdict, complete, expected):
    signature = gate.ArtifactSetSignature("current", "digest", complete)
    row = _row(verdict)
    view = gate.GateLedgerView.from_ledger(SimpleNamespace(entries_with_integrity=lambda: ([(1, row)], 0)))
    assert _lookup(view, digest=signature).state == expected
    assert _lookup(view, digest="current").state == "stale"


@pytest.mark.parametrize(("rows", "expected", "safe"), [
    ([], "unknown", False),
    ([_row()], "error", False),
    ([_row("FAIL")], "fail", False),
    ([_row("FAIL"), _row(dgx_source="old")], "fail", False),
    ([_row(), _row("FAIL")], "fail", True),
    ([_row("FAIL"), _row()], "pass", True),
])
def test_damage_and_prior_revocation_match_single_key_lookups(monkeypatch, rows, expected, safe):
    monkeypatch.setattr(gate.runtime_provenance, "cached_dgx_source_manifest_sha256", lambda: "a" * 64)
    lines = [json.dumps(row).encode() for row in rows]
    lines.insert(1, b"{")
    monkeypatch.setattr(gate.gate_ledger_io, "read_lines", lambda path: lines.copy())
    ledger = gate.GateLedger("synthetic")
    view = gate.GateLedgerView.from_ledger(ledger)
    result = _lookup(view)
    assert result == _lookup(ledger)
    assert (result.state, result.session_pass_safe) == (expected, safe)
    assert not _lookup(view, "absent").session_pass_safe


def test_unreadable_source_cannot_hide_a_failure_or_recover_during_the_decision(monkeypatch):
    calls = []

    def unavailable():
        calls.append(True)
        raise OSError("missing manifest")

    monkeypatch.setattr(gate.runtime_provenance, "cached_dgx_source_manifest_sha256", unavailable)
    rows = [(1, _row("FAIL")), (2, _row(key="b"))]
    view = gate.GateLedgerView.from_ledger(SimpleNamespace(entries_with_integrity=lambda: (rows, 0)))
    assert _lookup(view).state == "fail"
    assert _lookup(view, "b", context=None).state == "pass"
    with pytest.raises(OSError, match="missing manifest"):
        _lookup(view, "b")
    monkeypatch.setattr(gate.runtime_provenance, "cached_dgx_source_manifest_sha256", lambda: "a" * 64)
    with pytest.raises(OSError, match="missing manifest"):
        _lookup(view, "b")
    assert len(calls) == 1


def test_failed_scan_never_becomes_an_empty_view(monkeypatch):
    def unreadable(path):
        raise OSError("interrupted read")

    monkeypatch.setattr(gate.gate_ledger_io, "read_lines", unreadable)
    with pytest.raises(gate.GateLedgerReadError):
        gate.GateLedgerView.from_ledger(gate.GateLedger("synthetic"))
