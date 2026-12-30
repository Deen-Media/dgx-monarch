"""Source-level contract for the consent panel's browser assets.

Most of these assertions read the source from Python. What a click does is asked of
the script itself, run under Node with a small DOM (test_consent_panel_refresh.py,
which has the driver); prefer that way for a new check. The one-click rule is held
here: a card with a second accepting button, a dialog in front of a consent, or a
poller that only runs while the sidebar tab is open fails.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from test_consent_panel_refresh import _payload, _run_panel, card

REPO = Path(__file__).parents[1]
WEB = REPO / "web" / "js"
CONSENT = WEB / "dgx_monarch_consent.js"
MODEL = WEB / "dgx_monarch_consent_model.js"
PANEL = WEB / "dgx_monarch_panel.js"


def test_consent_assets_exist_and_are_declared_to_the_entrypoint_canary():
    assert CONSENT.is_file()
    assert MODEL.is_file()
    canary = (REPO / "tests/canary/comfy_entrypoint_canary.py").read_text()
    assert '"dgx_monarch_consent.js"' in canary
    assert '"dgx_monarch_consent_model.js"' in canary


def test_consent_zone_avoids_html_interpolation_and_reuses_the_panel_vocabulary():
    source = CONSENT.read_text()
    assert "innerHTML" not in source
    assert 'from "./dgx_monarch_consent_model.js"' in source
    assert '"X-DGXM-Action": "consent"' in source
    assert "AbortSignal.timeout(" in source
    assert "consentBusy" in source
    assert "typeof app.queuePrompt" in source


def test_consent_browser_maps_do_not_treat_proto_as_an_inherited_entry():
    source = CONSENT.read_text()
    model = MODEL.read_text()
    assert "const justAccepted = Object.create(null)" in source
    assert "const busyState = Object.create(null)" in source
    assert "const served = Object.create(null)" in source
    assert "Object.hasOwn(busyState, key)" in source
    assert "Object.hasOwn(object, key)" in model


def test_consent_zone_never_puts_a_dialog_in_front_of_one_click():
    # Recycle keeps its window.confirm: it is destructive and expensive.
    # A consent must be one click, and the card text is the confirmation.
    called = re.compile(r"""\b(?:confirm|alert|prompt|showModal)["'`\]]*\s*(?:\?\.)?\s*\(""")
    for spelling in ("confirm(x)", "window.alert (x)", "globalThis['prompt'](x)", "self.confirm?.(x)"):
        assert called.search(spelling)
    for path in (CONSENT, MODEL):
        assert called.search(path.read_text()) is None, path.name


@pytest.mark.parametrize("fields", [
    {}, {"style": "accuracy", "measured": "NRMS 0.4"}, {"runs": True, "always": "Do this every time"},
], ids=["capacity", "accuracy", "action"])
def test_one_button_of_a_drawn_card_accepts_and_no_dialog_comes_first(fields):
    """Every button of the drawn card is clicked: one accepts, the other dismisses."""
    drawn, = _run_panel([{"payload": _payload([card("p-1", **fields)]), "click": {"every": "pending"}}])
    assert [body["action"] for body in drawn["posted"]] == ["accept", "dismiss"]
    assert drawn["asked"] == []


def test_card_styling_is_server_driven_so_pr_d_adds_zero_javascript():
    source = CONSENT.read_text()
    assert 'card.style === "accuracy"' in source
    assert "card.measured" in source
    # No consent kind is named in the browser: kinds live in the server registry.
    for kind in ("rescue-slab", "waive-known-wrong", "waive-first-load-stock"):
        assert kind not in source


def test_consent_poller_is_app_lifetime_and_the_badge_is_written_by_the_decorator():
    consent = CONSENT.read_text()
    panel = PANEL.read_text()
    assert "app.registerExtension" in consent
    assert "setInterval(refreshConsents, POLL_MS)" in consent
    # The panel's destroy() clears only the telemetry timer, so the consent
    # poll must never be created inside render(container).
    render_body = panel[panel.index("render: (container)"):panel.index("destroy: ()")]
    assert "startConsentPolling" not in render_body
    assert "startConsentPolling();" in panel
    assert 'from "./dgx_monarch_consent.js"' in panel
    assert "consentPendingCount()" in panel
    assert "data-dgxm-badge" in panel
    assert "dgxmBadge" in panel


def test_panel_keeps_the_consent_zone_when_telemetry_fails():
    panel = PANEL.read_text()
    tail = panel[panel.index("telemetry unreachable"):][:400]
    assert "zones.pending" in tail
    assert "zones.active" in tail


def test_model_module_is_dom_free_and_import_free():
    source = MODEL.read_text()
    assert re.search(r"^\s*import\s", source, re.M) is None
    assert 'from "' not in source
    assert "document" not in source
    assert "window" not in source
    assert "export function consentPanelModel" in source


def test_new_browser_assets_carry_no_em_dashes_and_no_rig_identifiers():
    # Match shapes, never this rig's literals: a guard that names the box it
    # was written on leaks the identifier it looks for, and one that asks the
    # host for its name gives another answer on another host.
    pattern = re.compile(
        r"\b(?:10|127)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"          # RFC1918 / loopback
        r"|\b192\.168\.\d{1,3}\.\d{1,3}\b"
        r"|\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"
        r"|\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"  # CGNAT
        r"|\bspark-[0-9a-f]{4}\b",  # the host name a DGX Spark ships with
        re.IGNORECASE)
    for path in (CONSENT, MODEL):
        source = path.read_text()
        assert "\u2014" not in source  # em dash
        assert "\u2013" not in source  # en dash
        assert not pattern.search(source), f"rig identifier in {path.name}"


def test_the_pre_card_surfaces_tell_an_accuracy_waiver_from_a_capacity_rescue():
    """The toast and the section header are what a user meets before the card.

    "needs one click" fits a capacity rescue and misleads for known-wrong math,
    which refuses by default. The server already computes `style` on every card
    and every active row, so both surfaces branch on data it already sends.
    """
    source = CONSENT.read_text()
    toast = source[source.index("function announce()"):]
    assert 'card.style === "accuracy"' in toast
    assert "refused known-wrong math" in toast
    assert "card.measured" in toast
    assert 'severity: accuracy ? "error" : "warn"' in toast
    # The permanent authorization must not be quieter than the transient card:
    # a live accuracy waiver opens the active list and tints it.
    assert "model.accuracyActive" in source
    assert "activeZone.open = true" in source


def test_an_accepted_accuracy_waiver_stays_a_red_warning_not_a_green_allowance():
    source = CONSENT.read_text()
    accepted = source[source.index("function acceptedNode(row)"):
                      source.index("function activeRowNode(row)")]
    assert "Accuracy waiver recorded:" in source
    assert 'row.card?.style === "accuracy"' in accepted
    assert "const accent = accuracy ? ACCURACY : GRANTED" in accepted
    assert "accuracy waiver; output remains rendered under known-wrong math" in accepted


def test_an_active_row_names_the_narrow_context_it_was_granted_for():
    """Two waivers on one checkpoint differ only by topology and world.

    Each row has its own Revoke, so a row that cannot be told from its
    neighbour may revoke the wrong grant.
    """
    assert "row.context" in CONSENT.read_text()
    model = MODEL.read_text()
    assert "function contextLabel(" in model
    assert "context: contextLabel(row.context)" in model


def test_a_revoke_forgets_the_local_allowed_row_for_its_key():
    """A revoked grant leaves no card behind its local "Allowed" row, and the
    driver may raise a new card for the key at once. The revoke's onDone, the
    third argument to answer(), drops the row instead of waiting out its TTL."""
    source = CONSENT.read_text()
    start = source.index("revoke.onclick = () => answer(")
    handler = source[start:source.index("line.appendChild(revoke)", start)]
    first, done = handler.split("}, () => {", 1)
    assert 'action: "revoke"' in first
    assert "delete justAccepted[row.key]" in done


def test_a_click_waits_longer_than_the_route_that_answers_it():
    """The route can save a click until its own deadline. A panel that gave up
    first would say "Could not allow" of a consent the driver then saves."""
    from dgx_monarch.nodes import consent_routes, routes

    waits = {name: int(ms) for name, ms in re.findall(
        r"^const (\w*POST_TIMEOUT_MS) = (\d+);", CONSENT.read_text(), re.M)}
    assert waits["POST_TIMEOUT_MS"] > consent_routes._ACTION_TIMEOUT_S * 1000
    assert waits["ACTION_POST_TIMEOUT_MS"] > routes._RECYCLE_TIMEOUT_S * 1000


def test_an_action_card_is_server_driven_and_waits_as_long_as_its_reset():
    """The Old model in the way card: its checkbox and its button come from the
    server (card.runs, card.always), and its accept waits out the reset's 260 s
    server deadline rather than the 30 s a consent click gets."""
    source = CONSENT.read_text()
    assert "clear-retry" not in source
    assert "card.runs && card.always" in source
    assert "body.always = always.checked" in source
    assert "const ACTION_POST_TIMEOUT_MS = 270000;" in source
    assert 'verbsKey === "runs" ? ACTION_POST_TIMEOUT_MS : POST_TIMEOUT_MS' in source
    assert 'answer(key, { action, value: box.checked })' in source
    assert '"auto_clear"' in source and "DGXM_ALLOW_CLEAR_RETRY" in source
    assert "card.detail" in source

