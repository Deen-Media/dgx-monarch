"""In-memory comparisons for an already offered accuracy card."""

import json
from collections import OrderedDict
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dgx_monarch import accuracy_waiver, consent_descriptor, gate_audit, gate_audit_vocab, gate_ledger, gate_ledger_io
from dgx_monarch import consent_pending as pending
from dgx_monarch import consent_store as store
from dgx_monarch.nodes import consent_routes as route
from dgx_monarch.nodes import consent_waiver

KIND = "waive-known-wrong:ring-pad"
CTX = accuracy_waiver.waiver_context(
    combo_key="c" * 24, topology={"ulysses": 1, "ring": 2, "cfg": 1, "dp": 1, "fsdp": False}, world=2)
A, B = "1:1:8:1:1", "1:2:8:1:1"
FIRST = consent_descriptor.consent_id(KIND, A, "same-context")
SECOND = consent_descriptor.consent_id(KIND, B, "same-context")


@pytest.fixture
def rig(monkeypatch):
    state = SimpleNamespace(ids={"one": A, "two": B}, at_audit=None, before_mutation=None, mutations=0)
    memo = {"schema": store.SCHEMA, "consents": {}, "auto_clear": False, "auto_rescue": False}
    state.saved = memo["consents"]
    monkeypatch.setattr(store, "read", lambda: deepcopy(memo))

    def mutate(apply):
        state.mutations += 1
        if state.before_mutation:
            hook, state.before_mutation = state.before_mutation, None
            hook()
        snapshot = deepcopy(memo)
        if apply(snapshot):
            state.saved.clear()
            state.saved.update(json.loads(json.dumps(snapshot["consents"])))

    monkeypatch.setattr(store, "_mutate", mutate)
    monkeypatch.setattr(store, "file_identity", state.ids.__getitem__)
    monkeypatch.setattr(pending, "_PENDING", OrderedDict())
    monkeypatch.setattr(pending, "_CHECKING", {})
    clock = SimpleNamespace(time=lambda: 100.0, strftime=lambda fmt: "2026-01-01 00:00:00")
    monkeypatch.setattr(pending, "time", clock)
    monkeypatch.setattr(route, "time", clock)
    monkeypatch.setattr(pending, "os", SimpleNamespace(environ={}))

    lines = []
    state.ledger = gate_ledger.GateLedger("synthetic")
    monkeypatch.setattr(gate_ledger_io, "read_lines", lambda path: list(lines))
    monkeypatch.setattr(gate_ledger, "time", clock)
    monkeypatch.setattr(gate_audit, "time", clock)
    monkeypatch.setattr(accuracy_waiver, "_LOCAL", SimpleNamespace())

    def append(path, entry, *, strict_lock):
        lines.append(json.dumps(entry).encode() + b"\n")
        if state.at_audit:
            hook, state.at_audit = state.at_audit, None
            hook()

    def audit(*, kind, artifacts, **fields):
        assert gate_audit.record_waiver(
            state.ledger, artifacts, "fixture", waiver_kind=kind, **fields) is True
        return gate_audit_vocab.waiver_key(kind, fields["combo_key"])

    monkeypatch.setattr(gate_ledger_io, "append_row", append)

    monkeypatch.setattr(route, "record_waiver", audit)
    return state


def offer(rig, path="one", grant=FIRST, card="p-000000000001"):
    key = store.memo_key(KIND, path, CTX)
    desc = pending.ConsentDescriptor(
        kind=KIND, path=path, artifact=path, unet_name=path, file_identity=rig.ids[path],
        target_guard="ring_pad", consent_id=grant, memo_context=CTX,
        combo_key=CTX["combo_key"], artifacts="d" * 64)
    pending._PENDING[key] = pending.PendingConsent(
        id=card, key=key, descriptor=desc, consent_id=grant, first_seen=100.0, seen_at=100.0)
    return {"action": "accept", "key": key, "id": card}


def rows(rig):
    positioned, damage = rig.ledger.entries_with_integrity()
    assert damage == 0
    return [(r["action"], r["consent_id"], r["file_identity"], r["consent_source"],
             r["waiver_kind"], json.loads(r["memo_context"])) for _, r in positioned]


def row(action="grant", grant=FIRST, identity=A):
    return action, grant, identity, "panel", KIND, CTX


def accept(rig, body, grant=FIRST):
    status, reply = route.handle_action(body)
    assert status == 200 and reply["ok"] and reply["consent"]["id"] == grant
    assert rig.saved[body["key"]]["id"] == grant
    assert pending.peek_pending(body["key"], body["id"]) is None
    return reply


def test_transposed_records_never_authorize_the_other_file(rig):
    one = offer(rig)
    two = offer(rig, "two", SECOND, "p-000000000002")
    accept(rig, one)
    accept(rig, two, SECOND)
    left, right = one["key"], two["key"]
    assert store.lookup(KIND, "one", CTX).id == FIRST
    assert store.lookup(KIND, "two", CTX).id == SECOND
    rig.saved[left], rig.saved[right] = rig.saved[right], rig.saved[left]
    before = deepcopy(rig.saved)
    assert [store.lookup(KIND, path, CTX) for path in rig.ids] == [None, None]
    assert rig.saved == before and rows(rig) == [row(), row(grant=SECOND, identity=B)]
    assert pending.pending_count() == 0


@pytest.mark.parametrize("change", ["before", "during", "never"])
def test_identity_at_accept(rig, change):
    body = offer(rig)
    if change == "before":
        rig.ids["one"] = B
    elif change == "during":
        rig.at_audit = lambda: rig.ids.update(one=B)
    else:
        accept(rig, body)
        assert rows(rig) == [row()] and store.lookup(KIND, "one", CTX).file_identity == A
        return
    status, reply = route.handle_action(body)
    assert (status, reply["ok"]) == (409, False)
    assert rows(rig) == ([] if change == "before" else [row()])
    assert rig.saved == {} and pending.pending_count() == 0


def test_second_submission_inside_first_audit(rig):
    body = offer(rig)
    replies = []

    def second_click():
        assert rig.saved == {}
        replies.append(route.handle_action(dict(body, source="studio")))

    rig.at_audit = second_click
    accept(rig, body)
    assert len(replies) == 1 and rows(rig) == [row()]
    assert list(rig.saved) == [body["key"]]
    assert rig.saved[body["key"]]["consent_source"] == "panel"


def test_audit_identity_survives_authorization_and_use(rig, monkeypatch):
    body = offer(rig)
    card = pending.peek_pending(body["key"], body["id"])
    assert card.descriptor.consent_id == card.consent_id == FIRST
    accept(rig, body)
    grant = pending.resolve(kind=KIND, path="one", context=CTX)
    assert grant.id == FIRST and grant.key == body["key"]
    wire = pending.grant_wire(grant)
    assert accuracy_waiver.activate({
        accuracy_waiver.REQUEST_KEY: {KIND: wire}, "_dgxm_render_id": "run",
    }) == 1
    assert accuracy_waiver.waived("ring_pad")
    stamp, = accuracy_waiver.stamps()
    assert stamp["consent_id"] == FIRST
    monkeypatch.setattr(consent_waiver, "_PENDING_AUDIT", {"run": {
        "combo_key": CTX["combo_key"], "artifacts": "d" * 64, "memo_context": CTX,
        "capability_context": {}, "unet_name": "one", "file_identity": A, "loras": 0,
    }})
    consent_waiver._record_use_row(stamp)
    assert rows(rig) == [row(), row("use")]
    assert rig.ledger.entries()[-1]["run_id"] == "run"
    assert route.handle_action({"action": "revoke", "key": grant.key})[0] == 200
    assert rows(rig) == [row(), row("use"), row("revoke")]
    assert pending.resolve(kind=KIND, path="one", context=CTX) is None


@pytest.mark.parametrize("change", [False, True])
def test_legacy_id_compared_inside_deletion(rig, change):
    body = offer(rig)
    accept(rig, body)
    key = body["key"]
    rig.saved[key].pop("grant_revision", None)
    assert store.lookup(KIND, "one", CTX).id == FIRST
    if change:
        rig.before_mutation = lambda: rig.saved[key].update(id=SECOND)
    rig.mutations = 0
    status, payload = route.handle_action({"action": "revoke", "key": key, "id": FIRST})
    assert rig.mutations == 1
    if change:
        assert (status, payload["ok"]) == (409, False)
        assert rig.saved[key]["id"] == SECOND and rows(rig) == [row()]
    else:
        assert (status, payload["ok"]) == (200, True)
        assert rig.saved == {} and rows(rig) == [row(), row("revoke")]


def test_absent_revoke_has_no_second_deletion(rig):
    key = store.memo_key(KIND, "one", CTX)
    status, reply = route.handle_action({"action": "revoke", "key": key})
    assert status == 200 and reply["already"]
    assert rig.mutations == 1 and not rig.saved and not rows(rig)


def revision_click(reply):
    active, = store.list_active()
    revision = active.get("grant_revision")
    assert isinstance(revision, str) and revision
    assert reply["consent"]["grant_revision"] == revision
    return {"action": "revoke", "key": active["key"], "id": active["id"], "grant_revision": revision}


@pytest.mark.parametrize("source", ["panel", "studio"])
def test_revision_survives_replay_and_changes_on_identical_renewal(rig, source):
    def issue(card):
        return accept(rig, dict(offer(rig, card=card), source=source))

    old = revision_click(issue("p-000000000001"))
    replay = issue("p-000000000002")
    assert replay["already"] and revision_click(replay) == old
    assert route.handle_action(old)[0] == 200 and not rig.saved
    new = revision_click(issue("p-000000000003"))
    assert old["id"] == new["id"] == FIRST and old["key"] == new["key"]
    assert old["grant_revision"] != new["grant_revision"]
    before = deepcopy(rig.saved)
    for stale in (old, dict(new, id=SECOND), {"action": "revoke", "key": old["key"], "id": FIRST}):
        status, reply = route.handle_action(stale)
        assert (status, reply["ok"]) == (409, False)
        assert rig.saved == before
    assert route.handle_action(new)[0] == 200 and not rig.saved
    assert rows(rig) == [(action, FIRST, A, source, KIND, CTX)
                         for action in ("grant", "revoke", "grant", "revoke")]
    assert pending.pending_count() == 0


def test_revision_compared_inside_deletion(rig):
    old = revision_click(accept(rig, offer(rig)))
    original = deepcopy(rig.saved)
    assert route.handle_action(old)[0] == 200
    new = revision_click(accept(rig, offer(rig, card="p-000000000002")))
    assert old["id"] == new["id"] and old["grant_revision"] != new["grant_revision"]
    replacement = deepcopy(rig.saved)
    rig.saved.update(original)
    rig.before_mutation = lambda: rig.saved.update(replacement)
    rig.mutations = 0
    status, reply = route.handle_action(old)
    assert (status, reply["ok"]) == (409, False)
    assert rig.mutations == 1 and rig.saved == replacement
    assert rows(rig) == [row(), row("revoke"), row()]
    assert route.handle_action(new)[0] == 200 and not rig.saved
    assert rows(rig) == [row(), row("revoke"), row(), row("revoke")]


def test_placeholder_revoke_id_without_revision_stays_key_scoped(rig):
    accept(rig, offer(rig))
    key = store.memo_key(KIND, "one", CTX)
    before = deepcopy(rig.saved)
    for bad in ({"action": "revoke", "key": key, "id": "bad"},
                {"action": "revoke", "key": key, "id": "c-x", "grant_revision": "rev"}):
        status, reply = route.handle_action(bad)
        assert (status, reply["ok"]) == (409, False) and rig.saved == before
    status, reply = route.handle_action({"action": "revoke", "key": key, "id": "c-x"})
    assert (status, reply) == (200, {"ok": True, "already": False}) and rig.saved == {}
