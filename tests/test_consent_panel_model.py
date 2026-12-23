"""Real-JS unit check for the consent panel's row model.

web/js/dgx_monarch_consent_model.js decides which consent rows are shown; the
server computes every card in full. This runs that module under `node` when it
is available and skips otherwise.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

MODEL = Path(__file__).parents[1] / "web" / "js" / "dgx_monarch_consent_model.js"

CARD = {
    "id": "p-9c2a71f0b4d3",
    "key": "8b1f4c" + "0" * 26,
    "kind": "rescue-slab",
    "class": "C",
    "style": "capacity",
    "title": "Load a_checkpoint.safetensors with slab residency",
    "artifact": "a_checkpoint.safetensors",
    "risk": "Stock residency cannot fit this checkpoint on this box.",
    "evidence": "Every byte is verified against the checkpoint while it loads.",
    "numbers": "needs 61.7 GiB, 44.2 GiB available",
    "measured": None,
    "primary": {"label": "Load with slab residency", "action": "accept"},
    "dismissible": True,
    "auto_eligible": True,
    "occurrences": 2,
    "seen_at": 1754305327.4,
}


def _run_model(fixtures: list[dict]) -> list[dict]:
    node = shutil.which("node")
    if node is None:  # pragma: no cover - environment dependent
        pytest.skip("node not installed; JS model check skipped")
    driver = (
        f"import {{ consentPanelModel }} from {json.dumps(MODEL.as_uri())};\n"
        f"const fixtures = JSON.parse({json.dumps(json.dumps(fixtures))});\n"
        "const out = fixtures.map((f) => consentPanelModel(f.state, f.ui));\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    result = subprocess.run(
        [node, "--input-type=module", "-e", driver],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if result.returncode != 0:  # pragma: no cover - surfaced only on a real break
        raise AssertionError(f"node driver failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def test_rows_badge_and_active_ordering():
    empty, one_card, accepted, active = _run_model([
        {"state": {}, "ui": {"now": 1000}},
        {"state": {"payload": {"pending": [CARD], "active": [], "auto_rescue": False}},
         "ui": {"now": 1000}},
        # The pending entry is gone from the payload (the server dropped it on
        # the grant) and the confirmation must still be on screen.
        {"state": {"payload": {"pending": [], "active": [], "auto_rescue": True}},
         "ui": {"now": 5000,
                "justAccepted": {CARD["key"]: {"card": CARD, "at": 4000, "message": "Allowed"}}}},
        {"state": {"payload": {"pending": [], "auto_rescue": False, "active": [
            {"key": "k-stale", "id": "c-1", "kind": "rescue-slab", "artifact": "old.safetensors",
             "granted_at": "2026-08-04 13:22:07", "granted_by": "panel", "stale": True},
            {"key": "k-fresh", "id": "c-2", "kind": "rescue-slab", "artifact": "new.safetensors",
             "granted_at": "2026-08-04 13:24:07", "granted_by": "auto", "stale": False},
        ]}}, "ui": {"now": 1000}},
    ])

    assert [row["type"] for row in empty["rows"]] == ["empty"]
    assert empty["badge"] == 0
    assert empty["activeCount"] == 0

    assert [row["type"] for row in one_card["rows"]] == ["card"]
    assert one_card["badge"] == 1
    assert one_card["rows"][0]["card"]["primary"]["label"] == "Load with slab residency"

    assert [row["type"] for row in accepted["rows"]] == ["accepted"]
    assert accepted["badge"] == 0
    assert accepted["autoRescue"] is True

    assert [row["key"] for row in active["active"]] == ["k-fresh", "k-stale"]
    assert [row["stale"] for row in active["active"]] == [False, True]
    assert active["active"][1]["grantedBy"] == "panel"


def test_confirmation_expires_and_a_failed_poll_keeps_the_card_clickable():
    expired, errored = _run_model([
        {"state": {"payload": {"pending": [], "active": []}},
         "ui": {"now": 999_000,
                "justAccepted": {CARD["key"]: {"card": CARD, "at": 1000, "message": "Allowed"}}}},
        {"state": {"payload": {"pending": [CARD], "active": []}, "error": "HTTP 503"},
         "ui": {"now": 1000}},
    ])
    assert [row["type"] for row in expired["rows"]] == ["empty"]
    assert [row["type"] for row in errored["rows"]] == ["card", "error"]
    assert errored["badge"] == 1


def test_an_accepted_row_hides_only_the_card_it_accepted():
    """A poll that raced the accept may still serve the card just accepted.

    That card (same id) stays hidden behind the confirmation. After a revoke
    the driver raises the key again with a new id, and that card must show at
    once with its badge, not wait out the confirmation's 15 s.
    """
    accepted = {CARD["key"]: {"card": CARD, "at": 4000, "message": "Allowed"}}
    same_id, new_id = _run_model([
        {"state": {"payload": {"pending": [CARD], "active": []}},
         "ui": {"now": 5000, "justAccepted": accepted}},
        {"state": {"payload": {"pending": [{**CARD, "id": "p-new"}], "active": []}},
         "ui": {"now": 5000, "justAccepted": accepted}},
    ])
    assert [row["type"] for row in same_id["rows"]] == ["accepted"]
    assert same_id["badge"] == 0
    assert [row["type"] for row in new_id["rows"]] == ["card"]
    assert new_id["badge"] == 1
    assert new_id["rows"][0]["card"]["id"] == "p-new"


def test_a_reason_stands_alone_only_while_no_card_or_grant_holds_its_key():
    """A refused accept's reason takes the place of the card the driver withdrew.

    A card or an active row under the key shows the text itself, and a standing
    toggle ("#...") shows it under its own box, so none is listed twice.
    """
    busy = {CARD["key"]: {"error": "Could not allow: the checkpoint changed"},
            "#auto_rescue": {"error": "Could not save the setting: disk full"}}
    withdrawn, standing, granted = _run_model([
        {"state": {"payload": payload}, "ui": {"now": 1000, "busy": busy}} for payload in (
            {"pending": [], "active": []}, {"pending": [CARD], "active": []},
            {"pending": [], "active": [{"key": CARD["key"], "id": "c-1"}]})
    ])
    assert withdrawn["rows"] == [{"type": "refused", "key": CARD["key"],
                                  "detail": "Could not allow: the checkpoint changed"}]
    assert withdrawn["badge"] == 0
    assert [row["type"] for row in standing["rows"]] == ["card"]
    assert [row["type"] for row in granted["rows"]] == ["empty"]


def test_a_malformed_card_or_active_row_is_dropped_not_rendered():
    (only_good,) = _run_model([
        {"state": {"payload": {"pending": [
            {"id": "p-1", "key": "k-1"},                  # no primary
            {"key": "k-2", "primary": {"label": "x"}},    # no id
            CARD,
        ], "active": [{"artifact": "no-key.safetensors"}]}}, "ui": {"now": 1000}},
    ])
    assert only_good["badge"] == 1
    assert only_good["rows"][0]["card"]["id"] == CARD["id"]
    assert only_good["active"] == []


def test_an_active_class_k_row_keeps_the_accuracy_style_without_a_style_field():
    # consent_store.list_active() emits `class`, not `style`: an accuracy
    # waiver must still read as one in the active list.
    (rows,) = _run_model([
        {"state": {"payload": {"pending": [], "active": [
            {"key": "k-k", "id": "c-9", "kind": "waive-known-wrong:ring-pad",
             "class": "K", "artifact": "h3.safetensors", "granted_at": "2026-08-04 13:22:07",
             "consent_source": "panel", "stale": False},
        ]}}, "ui": {"now": 1000}},
    ])
    assert rows["active"][0]["style"] == "accuracy"
    assert rows["active"][0]["grantedBy"] == "panel"


def test_the_env_fallback_reports_the_effective_toggle_state():
    (forced,) = _run_model([
        {"state": {"payload": {"pending": [], "active": [],
                               "auto_rescue": False, "auto_rescue_env": True}},
         "ui": {"now": 1000}},
    ])
    assert forced["autoRescue"] is True
    assert forced["autoRescueEnv"] is True


def test_a_busy_card_reports_its_local_progress_label():
    (busy,) = _run_model([
        {"state": {"payload": {"pending": [CARD], "active": []}},
         "ui": {"now": 1000, "busy": {CARD["key"]: {"busy": True, "label": "allowing"}}}},
    ])
    assert busy["rows"][0]["busy"] is True
    assert busy["rows"][0]["label"] == "allowing"


def test_proto_named_card_is_an_ordinary_own_busy_key():
    proto_card = {**CARD, "id": "p-proto", "key": "__proto__"}
    proto_active = {
        "key": "__proto__", "id": "c-proto", "kind": "rescue-slab",
        "class": "C", "artifact": "a.safetensors", "stale": False,
    }
    (busy, active_busy) = _run_model([
        {"state": {"payload": {"pending": [proto_card], "active": []}},
         "ui": {"now": 1000,
                "busy": {"__proto__": {"busy": True, "label": "allowing"}}}},
        {"state": {"payload": {"pending": [], "active": [proto_active]}},
         "ui": {"now": 1000,
                "busy": {"__proto__": {"busy": True, "label": "revoking"}}}},
    ])
    assert busy["rows"][0]["key"] == "__proto__"
    assert busy["rows"][0]["busy"] is True
    assert busy["rows"][0]["label"] == "allowing"
    assert active_busy["active"][0]["key"] == "__proto__"
    assert active_busy["active"][0]["busy"] is True


def test_two_accuracy_waivers_on_one_checkpoint_are_told_apart_by_their_context():
    """The Revoke button needs a row an operator can identify.

    Both rows read the same kind, class and artifact; only the narrow context
    the memo is keyed on (resolved topology and world) differs.
    """
    (rows,) = _run_model([
        {"state": {"payload": {"pending": [], "active": [
            {"key": "k-1", "id": "c-1", "kind": "waive-known-wrong:ring-pad",
             "class": "K", "artifact": "h3.safetensors", "consent_source": "panel",
             "context": {"topology": "ring2", "world": "2"}, "stale": False},
            {"key": "k-2", "id": "c-2", "kind": "waive-known-wrong:ring-pad",
             "class": "K", "artifact": "h3.safetensors", "consent_source": "panel",
             "context": {"topology": "uly2+ring2", "world": "4"}, "stale": False},
        ]}}, "ui": {"now": 1000}},
    ])
    assert [row["context"] for row in rows["active"]] == [
        "topology ring2, world 2", "topology uly2+ring2, world 4"]
    assert rows["accuracyActive"] == 2


def test_a_live_accuracy_waiver_is_counted_so_the_panel_can_stop_whispering():
    """The panel counts live authorizations to render wrong math so it can show them.

    A stale row (checkpoint replaced since the grant) authorizes nothing, so it
    does not count: the memo is keyed on file identity and misses.
    """
    (none, one, gone) = _run_model([
        {"state": {"payload": {"pending": [], "active": [
            {"key": "k-c", "id": "c-3", "kind": "rescue-slab", "class": "C",
             "artifact": "h3.safetensors", "stale": False}]}}, "ui": {"now": 1000}},
        {"state": {"payload": {"pending": [], "active": [
            {"key": "k-k", "id": "c-4", "kind": "waive-known-wrong:pixeldit-sp",
             "class": "K", "artifact": "pid.safetensors", "stale": False}]}},
         "ui": {"now": 1000}},
        {"state": {"payload": {"pending": [], "active": [
            {"key": "k-k", "id": "c-4", "kind": "waive-known-wrong:pixeldit-sp",
             "class": "K", "artifact": "pid.safetensors", "stale": True}]}},
         "ui": {"now": 1000}},
    ])
    assert none["accuracyActive"] == 0
    assert one["accuracyActive"] == 1
    assert gone["accuracyActive"] == 0


def test_always_clear_and_retry_reports_its_effective_state():
    stored, forced, busy = _run_model([
        {"state": {"payload": {"pending": [], "active": [], "auto_clear": True}},
         "ui": {"now": 1000}},
        {"state": {"payload": {"pending": [], "active": [], "auto_clear": False,
                               "auto_clear_env": True}},
         "ui": {"now": 1000}},
        {"state": {"payload": {"pending": [], "active": []}},
         "ui": {"now": 1000, "busy": {"#auto_clear": {"busy": True}}}},
    ])
    assert stored["autoClear"] is True and stored["autoClearEnv"] is False
    assert forced["autoClear"] is True and forced["autoClearEnv"] is True
    assert busy["autoClear"] is False and busy["autoClearBusy"] is True
    assert stored["autoRescue"] is False



def _signatures(fixtures: list[dict]) -> list[str]:
    node = shutil.which("node")
    if node is None:  # pragma: no cover - environment dependent
        pytest.skip("node not installed; JS model check skipped")
    driver = (
        f"import {{ consentPanelModel, consentSignature }} from {json.dumps(MODEL.as_uri())};\n"
        f"const fixtures = JSON.parse({json.dumps(json.dumps(fixtures))});\n"
        "const out = fixtures.map((f) => consentSignature(consentPanelModel(f.state, f.ui), f.ui.busy));\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    result = subprocess.run([node, "--input-type=module", "-e", driver],
                            capture_output=True, text=True, timeout=60, check=False)
    if result.returncode != 0:  # pragma: no cover - surfaced only on a real break
        raise AssertionError(f"node driver failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def test_the_render_signature_follows_server_ids_and_holds_still_when_nothing_changed():
    """Review F5: a card or grant replaced under the same key and count must re-render."""
    active = {"key": "k-1", "id": "c-1", "kind": "rescue-slab", "artifact": "a.safetensors",
              "consent_source": "panel", "stale": False}

    def state(card, grant):
        return {"state": {"payload": {"pending": [card], "active": [grant]}}, "ui": {"now": 1000, "busy": {}}}
    base, again, new_card, new_grant, new_text = _signatures([
        state(CARD, active),
        state(dict(CARD), dict(active)),
        state({**CARD, "id": "p-1f2e3d4c5b6a"}, active),
        state(CARD, {**active, "id": "c-2", "consent_source": "auto"}),
        state({**CARD, "numbers": "needs 70.1 GiB, 44.2 GiB available"}, active),
    ])
    assert again == base
    assert len({base, new_card, new_grant, new_text}) == 4


def test_a_notice_whose_row_is_gone_is_listed_apart_and_redraws_the_panel():
    """A revoke's notice is listed on its own once its row is gone, never while a
    card or grant under that key is served, and never for a toggle key."""
    grant = {"key": "k-1", "id": "c-2", "kind": "rescue-slab", "artifact": "a.safetensors", "stale": False}
    busy = {"k-1": {"notice": "The consent is revoked."}, "#auto_rescue": {"notice": "The toggle is off."}}

    def state(active, notes):
        return {"state": {"payload": {"pending": [], "active": active}}, "ui": {"now": 1000, "busy": notes}}
    gone, served, card = _run_model([
        state([], busy), state([grant], busy),
        {"state": {"payload": {"pending": [{**CARD, "key": "k-1"}], "active": []}}, "ui": {"now": 1000, "busy": busy}},
    ])
    assert gone["notices"] == [{"key": "k-1", "text": "The consent is revoked."}]
    assert served["notices"] == [] and card["notices"] == []
    quiet, noted, toggled = _signatures([state([], {}), state([], {"k-1": busy["k-1"]}),
                                         state([], {"#auto_rescue": busy["#auto_rescue"]})])
    assert len({quiet, noted, toggled}) == 3


def test_memo_problem_surfaces_diagnostic_unknown_state_and_changes_signature():
    denied = "Could not read consent memo: PermissionError: [Errno 13] Permission denied"
    corrupt = "Could not read consent memo: JSONDecodeError: Expecting value"
    base_payload = {"pending": [], "active": [], "auto_rescue": False, "auto_clear": False}
    denied_payload = {**base_payload, "memo_problem": denied, "auto_rescue_env": True}
    corrupt_payload = {**base_payload, "memo_problem": corrupt, "auto_clear_env": True}
    m_base, m_denied, m_corrupt = _run_model([
        {"state": {"payload": base_payload}, "ui": {"now": 1000}},
        {"state": {"payload": denied_payload}, "ui": {"now": 1000}},
        {"state": {"payload": corrupt_payload}, "ui": {"now": 1000}},
    ])
    assert m_base["memoProblem"] is None and m_base["storedStateUnknown"] is False
    assert m_denied["memoProblem"] == denied and m_denied["storedStateUnknown"] is True
    assert m_denied["autoRescue"] is True and m_denied["autoRescueEnv"] is True
    assert m_denied["autoClear"] is False and m_denied["autoClearEnv"] is False
    assert m_corrupt["memoProblem"] == corrupt and m_corrupt["storedStateUnknown"] is True
    assert m_corrupt["autoClear"] is True and m_corrupt["autoClearEnv"] is True
    s_base, s_denied, s_corrupt = _signatures([
        {"state": {"payload": base_payload}, "ui": {"now": 1000, "busy": {}}},
        {"state": {"payload": denied_payload}, "ui": {"now": 1000, "busy": {}}},
        {"state": {"payload": corrupt_payload}, "ui": {"now": 1000, "busy": {}}},
    ])
    assert len({s_base, s_denied, s_corrupt}) == 3


def test_malformed_pending_cards_emit_a_warning_row_and_count():
    (mixed, only_bad) = _run_model([
        {"state": {"payload": {"pending": [
            {"id": "p-1", "key": "k-1"},
            None,
            CARD,
        ], "active": []}}, "ui": {"now": 1000}},
        {"state": {"payload": {"pending": [{"key": "k-bad"}], "active": []}}, "ui": {"now": 1000}},
    ])
    assert mixed["badge"] == 1
    assert mixed["malformedPending"] == 2
    assert [row["type"] for row in mixed["rows"]] == ["card", "malformed"]
    assert "2 malformed consent cards omitted" in mixed["rows"][1]["detail"]
    assert only_bad["badge"] == 0
    assert only_bad["malformedPending"] == 1
    assert [row["type"] for row in only_bad["rows"]] == ["malformed"]
    assert "1 malformed consent card omitted" in only_bad["rows"][0]["detail"]
