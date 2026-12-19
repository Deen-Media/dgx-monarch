"""Resolve one rescue memo against one ledger snapshot and revoke only that grant."""

import sys
from types import SimpleNamespace

import pytest

from dgx_monarch import consent_store, gate_ledger, runtime_provenance
from dgx_monarch.gate_audit_vocab import waiver_key
from dgx_monarch.nodes import consent_rescue, consent_routes


@pytest.fixture
def memo(monkeypatch):
    name = "synthetic.ckpt"
    context = consent_rescue.memo_context(name, {})
    combo = context["combo_key"]
    kind = consent_rescue.RESCUE_KIND
    record = consent_store.ConsentRecord(
        id="a" * 32, grant_revision="original", kind=kind, waiver_class="C",
        target_guard="loader_footprint_preflight", artifact=name, path=name,
        file_identity="1:2:8:4:5", memo_context=context, granted_epoch=1.0,
        granted_at="2026-01-01 00:00:00", consent_source="panel", reason="capacity",
        ledger_key=waiver_key(kind, combo), combo_key=combo, artifacts="b" * 64,
        artifacts_legacy="legacy", artifacts_legacy_complete=True)
    key = consent_store.record_key(record)
    rows = {key: record.as_json()}
    state = SimpleNamespace(record=record, key=key, rows=rows, identity=record.file_identity,
                            scans=0, audits=[], sources=0, mutations=0)

    def mutate(apply):
        state.mutations += 1
        apply({"consents": rows})

    def source():
        state.sources += 1
        return "source"

    monkeypatch.setattr(consent_store, "file_identity", lambda path: state.identity)
    monkeypatch.setattr(consent_store, "read", lambda: {"consents": rows})
    monkeypatch.setattr(consent_store, "_mutate", mutate)
    monkeypatch.setattr(consent_routes, "_audit_revoke",
                        lambda removed, cause: state.audits.append((removed.grant_revision, cause)))
    monkeypatch.setattr(runtime_provenance, "cached_dgx_source_manifest_sha256", source)
    assert "folder_paths" not in sys.modules
    with pytest.MonkeyPatch.context() as local:
        local.setitem(sys.modules, "folder_paths", SimpleNamespace(get_output_directory=lambda: "synthetic"))
        yield state
    assert "folder_paths" not in sys.modules


@pytest.mark.parametrize("case", ["unreadable", "damage", "denied", "pass", "renewal", "drift", "fail"])
def test_live_grant_and_cleanup_share_the_original_identity(memo, monkeypatch, case):
    record = memo.record
    scope = {"worker_args": {"slab_weights": True}}
    row = {"key": record.combo_key, "artifacts": record.artifacts, "verdict": "PASS",
           "gate_protocol": gate_ledger.GATE_PROTOCOL_VERSION, "dgx_monarch": gate_ledger.__version__,
           "dgx_source": "source", "capability_context": consent_store.canonical_context(scope)}

    def read(self):
        memo.scans += 1
        if memo.scans > 1:
            return [], 0
        if case == "unreadable":
            raise OSError("ledger unavailable")
        if case == "damage":
            return [(1, row)], 2
        if case == "denied":
            return [(2, row), (3, dict(row, capability_context="other", verdict="INCONCLUSIVE"))], 1
        if case == "pass":
            return [(2, row)], 1
        if case == "renewal":
            memo.rows[memo.key]["grant_revision"] = "renewed"
        if case == "drift":
            memo.identity = "1:3:8:4:5"
        return [(2, dict(row, verdict="FAIL"))], 1

    monkeypatch.setattr(gate_ledger.GateLedger, "entries_with_integrity", read)
    grant = consent_rescue.live_grant(
        path=record.path, unet_name=record.path, options={},
        combo=(record.combo_key, record.artifacts), scope=scope)
    if case == "pass":
        assert (grant.key, grant.id, grant.grant_revision) == (memo.key, record.id, "original")
    else:
        assert grant is None
    assert memo.scans == 1
    assert memo.sources == (0 if case == "unreadable" else 1)
    assert memo.mutations == (1 if case in {"renewal", "drift", "fail"} else 0)
    if case in {"drift", "fail"}:
        assert memo.rows == {} and memo.audits == [("original", "gate_fail")]
    else:
        revision = "renewed" if case == "renewal" else "original"
        assert memo.rows == {memo.key: dict(record.as_json(), grant_revision=revision)}
        assert memo.audits == []
