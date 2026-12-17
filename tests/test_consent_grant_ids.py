"""The ledger, memo and dispatch must agree on usable consent identifiers."""

from types import SimpleNamespace

import pytest

from dgx_monarch import accuracy_waiver as waiver
from dgx_monarch import consent_pending as pending
from dgx_monarch import consent_store as store
from dgx_monarch import gate_audit_vocab

BAD = ("", "a" * 31, "a" * 33, "A" * 32, "g" * 32, "a" * 32 + "\n", None, 3)
GOOD = "0123456789abcdef" * 2


@pytest.mark.parametrize("bad", BAD)
def test_bad_memo_id_cannot_supply_authority(monkeypatch, bad):
    identities = {"one": "1:2:3:4:5", "two": "1:3:3:4:5"}
    monkeypatch.setattr(store, "file_identity", identities.__getitem__)
    monkeypatch.setattr(pending, "os", SimpleNamespace(environ={}))
    kind = "rescue-slab"
    combo = "1" * 24
    context = {"combo_key": combo, "weight_dtype": "default"}
    rows = {}
    for name in identities:
        record = store.ConsentRecord(
            id=GOOD, kind=kind, target_guard="stock_load_preflight", waiver_class="C",
            artifact=name, path=name, file_identity=identities[name], memo_context=context,
            granted_at="2026-01-01 00:00:00", granted_epoch=1.0, consent_source="panel",
            reason="capacity", ledger_key=gate_audit_vocab.waiver_key(kind, combo), combo_key=combo,
            artifacts="b" * 64, artifacts_legacy="legacy", artifacts_legacy_complete=True,
        )
        rows[store.memo_key(kind, name, context)] = record.as_json()
    rows[store.memo_key(kind, "one", context)]["id"] = bad
    snapshot = {"schema": store.SCHEMA, "auto_clear": False, "auto_rescue": False, "consents": rows}
    monkeypatch.setattr(store, "read", lambda: snapshot)
    sibling = pending.resolve(kind=kind, path="two", context=context)
    assert sibling is not None and sibling.id == GOOD
    assert (
        store.lookup(kind, "one", context),
        pending.resolve(kind=kind, path="one", context=context),
        [row["artifact"] for row in store.list_active()],
    ) == (None, None, ["two"])


@pytest.mark.parametrize("bad", BAD)
def test_bad_wire_id_does_not_renew_a_previous_dispatch(monkeypatch, bad):
    monkeypatch.setattr(waiver, "_LOCAL", SimpleNamespace())
    guard = "ring_pad"
    kind = waiver.KNOWN_WRONG_GUARDS[guard]
    wire = {"id": GOOD, "kind": kind, "consent_source": "panel"}
    assert waiver.activate({waiver.REQUEST_KEY: {kind: wire}}) == 1
    assert waiver.granted(guard)["id"] == GOOD
    assert gate_audit_vocab.check_hex(GOOD, "consent_id", 32) == GOOD
    with pytest.raises(ValueError):
        gate_audit_vocab.check_hex(bad, "consent_id", 32)
    broken = {**wire, "id": bad}
    count = waiver.activate({waiver.REQUEST_KEY: {kind: broken}})
    fired = waiver.waived(guard)
    assert not fired and not waiver.stamps()
    assert (pending.grant_from_wire(broken), count, waiver.granted(guard)) == (None, 0, None)


def test_wire_source_rules_for_absent_and_invalid_values():
    omitted_rescue = pending.grant_from_wire({"id": GOOD, "kind": "rescue-slab"})
    assert omitted_rescue is not None and omitted_rescue.consent_source == "unknown"
    assert pending.grant_from_wire({"id": GOOD, "kind": "waive-known-wrong:ring-pad"}) is None
    for invalid in ("", "unknown", "telepathy", None, 3):
        assert pending.grant_from_wire(
            {"id": GOOD, "kind": "rescue-slab", "consent_source": invalid}) is None
        assert pending.grant_from_wire(
            {"id": GOOD, "kind": "waive-known-wrong:ring-pad", "consent_source": invalid}) is None
