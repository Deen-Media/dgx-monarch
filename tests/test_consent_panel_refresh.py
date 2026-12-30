"""The shipped consent panel, run under Node with a minimal DOM and a fake ComfyUI api.

A poll that replaces a card or an active grant under the same key and
count must rebuild the row, so the next click names the id the driver serves now.
The model test covers row selection; this one drives web/js/dgx_monarch_consent.js
itself, its click closures included. It skips when node is not installed.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import pytest

PANEL = Path(__file__).parents[1] / "web" / "js" / "dgx_monarch_consent.js"

KEY = "8b1f4c" + "0" * 26
GRANT = "c4e2a9" + "0" * 26


def card(pending_id: str, **fields) -> dict:
    return {"id": pending_id, "key": KEY, "kind": "rescue-slab", "class": "C", "style": "capacity",
            "title": "Load a_checkpoint.safetensors with slab residency",
            "artifact": "a_checkpoint.safetensors", "risk": "Stock residency cannot fit it.",
            "primary": {"label": "Load with slab residency", "action": "accept"},
            "dismissible": True, "occurrences": 1, "seen_at": 1754305327.4, **fields}


def grant(grant_id: str, source: str, **fields) -> dict:
    return {"key": GRANT, "id": grant_id, "kind": "rescue-slab", "artifact": "b.safetensors",
            "granted_at": "2026-08-04 13:22:07", "consent_source": source, "stale": False, **fields}


DRIVER = r"""
import { registerHooks } from 'node:module';
const steps = JSON.parse(process.argv[1]);
const panel = process.argv[2];
registerHooks({
  resolve(specifier, context, next) {
    const name = specifier.match(/\/scripts\/(app|api)\.js$/)?.[1];
    if (name) return { url: `data:text/javascript,export const ${name} = globalThis.fake_${name};`,
                       shortCircuit: true };
    return next(specifier, context);
  },
});
// Each node gets a serial when it is made, so a test can tell a kept button from a rebuilt one.
let made = 0;
class Node {
  constructor(tag) { Object.assign(this, { tag, children: [], style: {}, textContent: '', serial: ++made }); }
  appendChild(child) { this.children.push(...(child.tag === '#fragment' ? child.children : [child])); return child; }
  replaceChildren(...nodes) { this.children = []; for (const node of nodes) this.appendChild(node); }
}
globalThis.document = {
  createElement: (tag) => new Node(tag),
  createDocumentFragment: () => new Node('#fragment'),
};
let payload = null, poll = null, reply = null, queue = null, meanwhile = [];
const posted = [], prompts = [];
const events = new EventTarget();
const send = (name, requestId) => events.dispatchEvent(new CustomEvent(name, { detail: { requestId } }));
// ComfyUI takes a request and accepts its prompt, whichever Queue button sent it.
const takePrompt = (id) => { send('promptQueueing', id); send('promptQueued', id); };
globalThis.setInterval = (run) => { poll = run; return 1; };
// The browser's own dialogs, each answered yes and noted.
const asked = [];
globalThis.window = globalThis.self = globalThis;
for (const name of ['confirm', 'alert', 'prompt']) globalThis[name] = () => { asked.push(name); return true; };
globalThis.fake_app = {
  registerExtension() {},
  // As the frontend does it: the request gets its id at once, promptQueued follows
  // for each accepted prompt, and a refused one ends in a plain return value.
  async queuePrompt(...args) {
    prompts.push(args);
    if (queue.stops) throw new Error(queue.stops);  // before ComfyUI took the request
    send('promptQueueing', queue.id);
    await null;
    for (const id of queue.accepted) send('promptQueued', id);
    if (queue.throws) throw new Error(queue.throws);
    return queue.returns;
  },
};
globalThis.fake_api = {
  addEventListener: (...args) => events.addEventListener(...args),
  async fetchApi(path, options = {}) {
    if (options.method === 'POST') {
      posted.push(JSON.parse(options.body));
      // A step's `reply` is the driver's answer to its click; a plain 200 otherwise.
      // `lost` is a click no answer came back for, and `then` is what the driver
      // serves from its answer on.
      // `plain` is a refusal in plain text, as aiohttp sends the origin check's.
      const { status = 200, body = { ok: true }, lost, then, plain } = reply || {};
      if (then) payload = then;
      if (plain) return new Response(plain, { status });
      if (lost) throw new TypeError(lost);
      return { ok: status < 400, status, json: async () => structuredClone(body) };
    }
    for (const id of meanwhile.splice(0)) takePrompt(id);
    return { ok: true, status: 200, json: async () => structuredClone(payload) };
  },
};
const { consentZones, startConsentPolling } = await import(panel);
const settle = async () => { for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 0)); };
const walk = (node) => [node, ...node.children.flatMap(walk)];
const text = (zone) => walk(zone).map((node) => node.textContent).filter(Boolean).join(' | ');
const out = [];
for (const step of steps) {
  payload = step.payload;
  reply = step.reply || null;
  queue = step.queue || null;
  // Prompts accepted since the last step.
  for (const id of step.queued || []) takePrompt(id);
  if (poll) poll(); else startConsentPolling();
  await settle();
  const { pending, active } = consentZones();
  // Read the zones before any click: a click re-renders them whatever the poll did.
  const shown = { pending: text(pending), active: text(active), buttons: {}, disabled: [] };
  for (const [name, zone] of [['pending', pending], ['active', active]])
    for (const node of walk(zone).filter((node) => node.tag === 'button')) {
      shown.buttons[`${name}:${node.textContent}`] = node.serial;
      if (node.disabled) shown.disabled.push(node.textContent);
    }
  const sent = posted.length;
  if (step.click) {
    // Prompts accepted between the driver's answer and the panel's next read.
    meanwhile = step.meanwhile || [];
    const zone = step.click.zone === 'active' ? active : pending;
    if (step.click.every) {
      // Every button as it was drawn, one after the other.
      const drawn = step.click.every === 'active' ? active : pending;
      for (const node of walk(drawn).filter((node) => node.tag === 'button')) {
        node.onclick();
        await settle();
      }
    } else if (step.click.toggle) {
      // A standing toggle: flip the checkbox beside its text, as a click does.
      const label = walk(zone).find((node) => node.tag === 'label'
        && node.children.some((child) => child.textContent === step.click.toggle));
      const box = label.children.find((child) => child.tag === 'input');
      box.checked = !box.checked;
      box.onchange();
    } else {
      const target = walk(zone).find((node) => node.tag === 'button' && node.textContent === step.click.label);
      target.onclick();
    }
    await settle();
  }
  out.push({ ...shown, posted: posted.slice(sent), prompts: prompts.splice(0), asked: asked.splice(0) });
}
process.stdout.write(JSON.stringify(out));
"""


def _run_panel(steps: list[dict]) -> list[dict]:
    node = shutil.which("node")
    if node is None:  # pragma: no cover - environment dependent
        pytest.skip("node not installed; consent panel check skipped")
    probe = subprocess.run([node, "--input-type=module", "-e",
                            "import('node:module').then((m) => process.exit(m.registerHooks ? 0 : 1))"],
                           capture_output=True, timeout=30, check=False)
    if probe.returncode != 0:  # pragma: no cover - environment dependent
        pytest.skip("node lacks module.registerHooks (Node 22.15 or later); consent panel check skipped")
    result = subprocess.run(
        [node, "--input-type=module", "-e", DRIVER, json.dumps(steps), PANEL.as_uri()],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if result.returncode != 0:  # pragma: no cover - surfaced only on a real break
        raise AssertionError(f"node driver failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def _payload(pending=(), active=()) -> dict:
    return {"pending": list(pending), "active": list(active), "auto_rescue": False}


def test_a_replaced_pending_card_submits_the_new_id():
    first, replaced = _run_panel([
        {"payload": _payload([card("p-old")])},
        # Another tab dismissed the card and the render raised it again: same key
        # and count, a fresh id.
        {"payload": _payload([card("p-new")]),
         "click": {"zone": "pending", "label": "Load with slab residency"}},
    ])
    assert "Load a_checkpoint.safetensors with slab residency" in first["pending"]
    assert replaced["posted"] == [{"action": "accept", "key": KEY, "id": "p-new"}]
    # The replaced card is a new node, so its button closes over the new id.
    button = "pending:Load with slab residency"
    assert replaced["buttons"][button] != first["buttons"][button]


def test_a_replaced_card_dismisses_the_new_id_and_shows_new_server_text():
    _first, changed = _run_panel([
        {"payload": _payload([card("p-1")])},
        {"payload": _payload([card("p-2", detail="The head holds about 9 GiB an earlier load left.")]),
         "click": {"zone": "pending", "label": "Dismiss"}},
    ])
    assert "The head holds about 9 GiB an earlier load left." in changed["pending"]
    assert changed["posted"] == [{"action": "dismiss", "key": KEY, "id": "p-2"}]


def test_a_regranted_active_row_shows_and_revokes_the_new_grant():
    _first, regranted = _run_panel([
        {"payload": _payload(active=[grant("c-old", "panel")])},
        {"payload": _payload(active=[grant("c-new", "auto")]),
         "click": {"zone": "active", "label": "Revoke"}},
    ])
    assert "rescue-slab \u00b7 b.safetensors \u00b7 auto" in regranted["active"]
    assert regranted["posted"] == [{"action": "revoke", "key": GRANT, "id": "c-new"}]


def test_a_renewed_revision_rebuilds_the_revoke_button_and_posts_it():
    first, renewed = _run_panel([
        {"payload": _payload(active=[grant("a" * 32, "panel", grant_revision="rev-1")])},
        {"payload": _payload(active=[grant("a" * 32, "panel", grant_revision="rev-2")]),
         "click": {"zone": "active", "label": "Revoke"}},
    ])
    assert renewed["buttons"]["active:Revoke"] != first["buttons"]["active:Revoke"]
    assert renewed["posted"] == [
        {"action": "revoke", "key": GRANT, "id": "a" * 32, "grant_revision": "rev-2"},
    ]


def test_an_unchanged_poll_keeps_the_live_nodes():
    """The signature still holds a button across idle polls, so a click is never lost mid-press."""
    first, same = _run_panel([
        {"payload": _payload([card("p-1")], [grant("c-1", "panel")])},
        {"payload": _payload([card("p-1")], [grant("c-1", "panel")]),
         "click": {"zone": "pending", "label": "Load with slab residency"}},
    ])
    # The poll before the click kept every button node: the same objects, not rebuilt copies.
    assert first["buttons"] and same["buttons"] == first["buttons"]
    assert set(first["buttons"]) >= {"pending:Load with slab residency", "pending:Dismiss", "active:Revoke"}
    assert same["posted"] == [{"action": "accept", "key": KEY, "id": "p-1"}]


TOGGLE = "Auto-allow capacity rescue (slab residency)"
TOGGLE_NOTICE = ("The toggle is off. Its revoke row is in the identity-gate ledger and readers read it, but the "
                 "ledger's directory did not sync, so the row may not survive a power cut; check the disk that "
                 "holds the ComfyUI output directory.")
REVOKE_NOTICE = ("The consent is revoked. Its revoke could not be recorded in the identity-gate ledger, so the "
                 "ledger may still show it as granted; check that the ComfyUI output directory is writable.")


def test_a_toggle_answer_with_a_notice_shows_it_until_the_next_click():
    """The toggle went off and the driver says what the user must know of it: the
    words show under the toggle as they are, not as a failure, through the polls
    that follow, and the next click's plain 200 clears them."""
    on = {**_payload(), "auto_rescue": True}
    first, noticed, polled, cleared = _run_panel([
        {"payload": on, "click": {"zone": "active", "toggle": TOGGLE},
         "reply": {"body": {"ok": True, "auto_rescue": False, "cleared": 0, "notice": TOGGLE_NOTICE}}},
        {"payload": _payload()},
        {"payload": _payload(), "click": {"zone": "active", "toggle": TOGGLE},
         "reply": {"body": {"ok": True, "auto_rescue": True, "cleared": 0}}},
        {"payload": on},
    ])
    assert first["posted"] == [{"action": "auto_rescue", "value": False}]
    assert TOGGLE_NOTICE not in first["active"]
    for shown in (noticed, polled):
        assert f"{TOGGLE} | {TOGGLE_NOTICE}" in shown["active"]
        assert "Could not" not in shown["active"]
    assert polled["posted"] == [{"action": "auto_rescue", "value": True}]
    assert TOGGLE_NOTICE not in cleared["active"]


def test_a_revoke_answer_with_a_notice_outlives_its_row_until_the_key_is_served_again():
    """A revoke removes the row it answers, so its notice takes that row's place
    and stays through later polls; a grant served again under the key (another
    id) clears it for good, and a plain 200 shows nothing."""
    revoked, gone, still, regranted, dropped, third, plain = _run_panel([
        {"payload": _payload(active=[grant("c-1", "panel")]), "click": {"zone": "active", "label": "Revoke"},
         "reply": {"body": {"ok": True, "already": False, "notice": REVOKE_NOTICE}}},
        {"payload": _payload()},
        {"payload": _payload()},
        {"payload": _payload(active=[grant("c-2", "panel")])},
        # That grant went another way (a gate FAIL, another tab): the old notice stays gone.
        {"payload": _payload()},
        {"payload": _payload(active=[grant("c-3", "panel")]), "click": {"zone": "active", "label": "Revoke"}},
        {"payload": _payload()},
    ])
    assert revoked["posted"] == [{"action": "revoke", "key": GRANT, "id": "c-1"}]
    for shown in (gone, still):
        assert REVOKE_NOTICE in shown["active"] and "Could not" not in shown["active"]
    assert "rescue-slab · b.safetensors" in regranted["active"]
    for shown in (regranted, dropped, third, plain):
        assert REVOKE_NOTICE not in shown["active"]
    assert third["posted"] == [{"action": "revoke", "key": GRANT, "id": "c-3"}]
    assert "no active consents" in plain["active"]


def test_memo_problem_displays_unknown_state_keeps_env_notes_and_recovers_to_empty():
    """A failed memo read surfaces the exact diagnostic and unknown stored state,
    keeps explicit environment indicators, recovers even when the next valid
    payload is empty, and never triggers a POST while polling."""
    denied = "Could not read consent memo: PermissionError: [Errno 13] Permission denied"
    corrupt = "Could not read consent memo: JSONDecodeError: Expecting value"
    s_denied, s_corrupt, s_recovered = _run_panel([
        {"payload": {**_payload(), "memo_problem": denied, "auto_rescue_env": True}},
        {"payload": {**_payload(), "memo_problem": corrupt, "auto_clear_env": True}},
        {"payload": _payload()},
    ])
    assert denied in s_denied["active"]
    assert "stored consents unknown" in s_denied["active"]
    assert "DGXM_AUTO_RESCUE turns this on" in s_denied["active"]
    assert "stored setting unknown (not confirmed off)" in s_denied["active"]
    assert "no active consents" not in s_denied["active"]
    assert s_denied["posted"] == []

    assert corrupt in s_corrupt["active"]
    assert "DGXM_ALLOW_CLEAR_RETRY turns this on" in s_corrupt["active"]
    assert s_corrupt["posted"] == []

    assert denied not in s_recovered["active"]
    assert corrupt not in s_recovered["active"]
    assert "stored consents unknown" not in s_recovered["active"]
    assert "no active consents" in s_recovered["active"]
    assert s_recovered["posted"] == []


def test_failed_revoke_keeps_reason_only_for_matching_active_grant_revision():
    """A failed revoke shows its reason under the matching (id, grant_revision)
    and clears once a renewed revision or replacement grant arrives."""
    first, failed, renewed, different = _run_panel([
        {"payload": _payload(active=[grant("c-1", "panel", grant_revision="rev-1")]),
         "click": {"zone": "active", "label": "Revoke"},
         "reply": {"status": 500, "body": {"ok": False, "detail": "disk full"}}},
        {"payload": _payload(active=[grant("c-1", "panel", grant_revision="rev-1")])},
        {"payload": _payload(active=[grant("c-1", "panel", grant_revision="rev-2")])},
        {"payload": _payload(active=[grant("c-2", "panel", grant_revision="rev-1")])},
    ])
    assert first["posted"] == [{"action": "revoke", "key": GRANT, "id": "c-1", "grant_revision": "rev-1"}]
    assert "Could not revoke: disk full" in failed["active"]
    assert "Could not revoke: disk full" not in renewed["active"]
    assert "Could not revoke: disk full" not in different["active"]


STALE = "its checkpoint or a LoRA file is missing, changed or on a disk mounted again since you allowed this"


@pytest.mark.parametrize("case", ["checkpoint_changed", "only_a_lora_changed", "file_missing", "disk_mounted_again"])
def test_a_stale_row_gives_a_reason_that_holds_for_every_way_a_grant_goes_stale(monkeypatch, tmp_path, case):
    """The driver sends one ``stale`` flag for all of these, so the row's text must be true in each."""
    from dgx_monarch import consent_store

    monkeypatch.setattr(consent_store, "MEMO_PATH", str(tmp_path / "cache" / "consent_memo.json"))
    checkpoint, lora = tmp_path / "a_checkpoint.safetensors", tmp_path / "a_lora.safetensors"
    for path in (checkpoint, lora):
        path.write_bytes(b"weights")
    context, loras = {"combo_key": "a" * 24, "weight_dtype": "default"}, (str(lora),)
    consent_store.grant(consent_store.ConsentRecord(
        id="1" * 32, kind="rescue-slab", target_guard="stock_load_preflight", waiver_class="C",
        artifact=checkpoint.name, path=str(checkpoint), file_identity=consent_store.file_identity(str(checkpoint)),
        memo_context=context, granted_at="2026-08-04 13:22:07", granted_epoch=time.time(),
        consent_source="panel", reason="Stock residency cannot fit it.", ledger_key="waiver:rescue-slab",
        combo_key=context["combo_key"], artifacts="b" * 64, artifacts_legacy="legacy-digest",
        artifacts_legacy_complete=True, loras=1, lora_paths=loras,
        lora_identities=(consent_store.file_identity(str(lora)),)),
        consent_store.memo_key("rescue-slab", str(checkpoint), context, loras))
    fresh = consent_store.list_active()
    if case == "file_missing":
        checkpoint.unlink()
    elif case == "disk_mounted_again":
        recorded = consent_store.file_identity

        def on_a_new_device_number(path):
            device, rest = recorded(path).split(":", 1)
            return f"{int(device) + 1}:{rest}"

        monkeypatch.setattr(consent_store, "file_identity", on_a_new_device_number)
    else:
        (lora if case == "only_a_lora_changed" else checkpoint).write_bytes(b"other weights")
    gone = consent_store.list_active()
    assert [row["stale"] for row in (*fresh, *gone)] == [False, True]
    allowed, stale = _run_panel([{"payload": _payload(active=fresh)}, {"payload": _payload(active=gone)}])
    assert checkpoint.name in allowed["active"] and "since you allowed this" not in allowed["active"]
    assert STALE in stale["active"]


def test_malformed_pending_entries_warn_without_hiding_valid_siblings():
    (shown,) = _run_panel([
        {"payload": _payload(pending=[{"id": "p-bad", "key": "k-bad"}, None, card("p-good")]),
         "click": {"zone": "pending", "label": "Load with slab residency"}},
    ])
    assert "2 malformed consent cards omitted" in shown["pending"]
    assert "Load a_checkpoint.safetensors with slab residency" in shown["pending"]
    assert shown["posted"] == [{"action": "accept", "key": KEY, "id": "p-good"}]


ALLOW = "Load with slab residency"
AGAIN = "Queue this graph again"
CHANGED = ("the checkpoint or a LoRA file is missing, changed or on a disk mounted again since this question was asked; "
           "queue the render again")
FULL = "consent could not be saved: No space left on device"


def _refused(**step) -> dict:
    """A click on Allow that the driver refuses as it withdraws the card."""
    return {"payload": _payload([card("p-1")]), "click": {"zone": "pending", "label": ALLOW},
            "reply": {"status": 409, "body": {"ok": False, "detail": CHANGED}, "then": _payload()}, **step}


def _kept(**step) -> dict:
    """A click on Allow that the driver refuses while the card stands."""
    return _refused(reply={"status": 503, "body": {"ok": False, "detail": FULL}}, **step)


def test_a_refused_click_keeps_its_reason_where_the_withdrawn_card_was():
    """The driver can refuse an accept and withdraw the card in one answer (the
    checkpoint changed, a gate FAIL arrived). The reason then takes the card's
    place through later polls, until a prompt is queued again."""
    first, gone, still, queued, later = _run_panel([
        _refused(),
        {"payload": _payload()},
        {"payload": _payload()},
        {"payload": _payload(), "queued": [3]},
        {"payload": _payload()},
    ])
    assert first["posted"] == [{"action": "accept", "key": KEY, "id": "p-1"}]
    for shown in (gone, still):
        assert shown["pending"] == f"Could not allow: {CHANGED}"
        assert CHANGED not in shown["active"]
    assert queued["pending"] == later["pending"] == ""


def test_a_reason_without_its_card_goes_once_the_key_is_served_again():
    """A new card under the key asks a new question, and a grant under it (another
    tab accepted the card) says the accept went through: neither shows the old reason."""
    replaced = _run_panel([_refused(), {"payload": _payload()}, {"payload": _payload([card("p-2")])},
                           {"payload": _payload()}])
    assert CHANGED in replaced[1]["pending"]
    assert ALLOW in replaced[2]["pending"]
    assert CHANGED not in replaced[2]["pending"] and replaced[3]["pending"] == ""
    granted = _run_panel([_refused(), {"payload": _payload(active=[{**grant("c-1", "panel"), "key": KEY}])}])
    assert granted[1]["pending"] == "" and CHANGED not in granted[1]["active"]


def test_a_reason_goes_with_a_card_its_refusal_left_standing():
    """The words "wait, then click again" need the card's button. When the card
    goes later (the standing toggle answers it, another tab dismisses it, it
    expires), the reason goes too."""
    clear = card("p-1", kind="clear-retry", runs=True, always="Always clear and retry",
                 primary={"label": "Clear and retry", "action": "accept"})
    busy = "another reset of the Sparks is running or just finished; wait, then click again"
    standing = "Always clear and retry (old model in the way)"
    _first, stands, gone, later = _run_panel([
        {"payload": _payload([clear]), "click": {"zone": "pending", "label": "Clear and retry"},
         "reply": {"status": 429, "body": {"ok": False, "detail": busy}}},
        {"payload": _payload([clear]), "click": {"zone": "active", "toggle": standing},
         "reply": {"body": {"ok": True, "auto_clear": True, "cleared": 1}, "then": _payload()}},
        {"payload": _payload()},
        {"payload": _payload()},
    ])
    assert f"Could not clear: {busy}" in stands["pending"]
    assert stands["posted"] == [{"action": "auto_clear", "value": True}]
    assert gone["pending"] == later["pending"] == ""


@pytest.mark.parametrize(("meanwhile", "queued"), [([3], []), ([], [3])],
                         ids=["before-the-next-read", "after-it"])
def test_a_queued_prompt_leaves_the_reason_under_a_standing_card(meanwhile, queued):
    """The card still asks for its click, so the text under it still applies."""
    _first, shown = _run_panel([
        _kept(meanwhile=meanwhile),
        {"payload": _payload([card("p-1")]), "queued": queued},
    ])
    assert ALLOW in shown["pending"] and f"Could not allow: {FULL}" in shown["pending"]


def test_a_click_the_driver_never_answered_leaves_no_reason_once_its_card_is_gone():
    """No answer says nothing of the card, so a card that went may have been
    accepted: "Could not allow" would then be untrue."""
    lost = _refused(reply={"lost": "Failed to fetch"})
    _first, stands, gone = _run_panel([lost, {"payload": _payload([card("p-1")])}, {"payload": _payload()}])
    assert "Could not allow: Failed to fetch" in stands["pending"]
    assert gone["pending"] == ""
    withdrawn = _run_panel([_refused(reply={"lost": "Failed to fetch", "then": _payload()}), {"payload": _payload()}])
    assert withdrawn[1]["pending"] == ""


def test_a_failed_dismiss_leaves_no_reason_once_its_card_is_gone():
    """A dismiss asks for the card to go, so a card that went leaves nothing to say."""
    dismiss = {"zone": "pending", "label": "Dismiss"}
    _first, stands, gone = _run_panel([_kept(click=dismiss), {"payload": _payload([card("p-1")])},
                                       {"payload": _payload()}])
    assert "Could not dismiss" in stands["pending"]
    assert gone["pending"] == ""
    withdrawn = _run_panel([_refused(click=dismiss), {"payload": _payload()}])
    assert withdrawn[1]["pending"] == ""


NOT_YET = "not queued yet; if ComfyUI shows a message, fix that and press again"


@pytest.mark.parametrize(("queue", "label", "enabled"), [
    # ComfyUI refused the prompt: a missing input, a value not in its list.
    ({"id": 4, "accepted": [], "returns": False}, NOT_YET, True),
    # ComfyUI could not be reached: the frontend shows its error and still returns true.
    ({"id": 4, "accepted": [], "returns": True}, NOT_YET, True),
    # Only another button's prompt was accepted while this one was refused.
    ({"id": 4, "accepted": [5], "returns": False}, NOT_YET, True),
    ({"id": 4, "accepted": [], "throws": "no graph"}, "could not queue: no graph", True),
    ({"id": 4, "accepted": [4], "returns": True}, "queued \u2713", False),
], ids=["refused", "unreachable", "another-prompt", "throws", "accepted"])
def test_queue_again_says_queued_only_for_a_prompt_comfyui_accepted(queue, label, enabled):
    _allowed, clicked, shown = _run_panel([
        {"payload": _payload([card("p-1")]), "click": {"zone": "pending", "label": ALLOW}},
        {"payload": _payload(), "click": {"zone": "pending", "label": AGAIN}, "queue": queue},
        {"payload": _payload()},
    ])
    assert clicked["prompts"] == [[0, 1]]
    assert f"pending:{label}" in shown["buttons"]
    assert (label not in shown["disabled"]) is enabled


def test_queue_again_says_queued_when_comfyui_accepts_the_prompt_later():
    """While ComfyUI still submits another prompt, queuePrompt returns false at
    once and the request waits its turn: ComfyUI has no message to look at, so the
    label sends nobody to one. The request's own event corrects the button."""
    _allowed, _clicked, waiting, accepted = _run_panel([
        {"payload": _payload([card("p-1")]), "click": {"zone": "pending", "label": ALLOW}},
        {"payload": _payload(), "click": {"zone": "pending", "label": AGAIN},
         "queue": {"id": 4, "accepted": [], "returns": False}},
        {"payload": _payload(), "queued": [3]},
        {"payload": _payload(), "queued": [4]},
    ])
    assert f"pending:{NOT_YET}" in waiting["buttons"]
    assert "pending:queued \u2713" in accepted["buttons"] and "queued \u2713" in accepted["disabled"]


def test_a_click_comfyui_never_took_is_not_marked_by_the_next_prompt():
    """queuePrompt can throw before ComfyUI takes the request (an extension wraps
    it). The next request, from another button, is then not this click's."""
    _allowed, _clicked, shown = _run_panel([
        {"payload": _payload([card("p-1")]), "click": {"zone": "pending", "label": ALLOW}},
        {"payload": _payload(), "click": {"zone": "pending", "label": AGAIN},
         "queue": {"stops": "no graph"}},
        {"payload": _payload(), "queued": [5]},
    ])
    assert "pending:could not queue: no graph" in shown["buttons"]


SCENARIO_DRIVER = r"""
import { registerHooks } from 'node:module';
const scenario = process.argv[1];
const panel = process.argv[2];
registerHooks({
  resolve(specifier, context, next) {
    const name = specifier.match(/\/scripts\/(app|api)\.js$/)?.[1];
    if (name) return { url: `data:text/javascript,export const ${name} = globalThis.fake_${name};`,
                       shortCircuit: true };
    return next(specifier, context);
  },
});
class Node {
  constructor(tag) { Object.assign(this, { tag, children: [], style: {}, textContent: '' }); }
  appendChild(child) { this.children.push(...(child.tag === '#fragment' ? child.children : [child])); return child; }
  replaceChildren(...nodes) { this.children = []; for (const node of nodes) this.appendChild(node); }
}
const listeners = new Map();
const doc = {
  hidden: false,
  createElement: (tag) => new Node(tag),
  createDocumentFragment: () => new Node('#fragment'),
  addEventListener: (ev, fn) => {
    if (!listeners.has(ev)) listeners.set(ev, []);
    listeners.get(ev).push(fn);
  },
  dispatch(ev) { for (const fn of listeners.get(ev) || []) fn(); },
};
globalThis.document = doc;
let poll = null;
const toasts = [];
globalThis.setInterval = (run) => { poll = run; return 1; };
globalThis.fake_app = { registerExtension() {}, extensionManager: { toast: { add: (t) => toasts.push(t) } } };
const deferred = () => { let resolve; const promise = new Promise((r) => { resolve = r; }); return { promise, resolve }; };
const settle = async () => { for (let i = 0; i < 30; i++) await new Promise((r) => setTimeout(r, 0)); };
const walk = (node) => [node, ...node.children.flatMap(walk)];
const text = (zone) => walk(zone).map((node) => node.textContent).filter(Boolean).join(' | ');
const okResp = (body, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(body) });

const KEY = '8b1f4c' + '0'.repeat(26);
const GRANT = 'c4e2a9' + '0'.repeat(26);
const CARD = {
  id: 'p-1', key: KEY, kind: 'rescue-slab', class: 'C', style: 'capacity',
  title: 'Allow slab', artifact: 'a.safetensors', risk: 'r',
  primary: { label: 'Allow', action: 'accept' }, dismissible: true, occurrences: 1, seen_at: 1,
};
const ROW = (id, rev) => ({
  key: GRANT, id, ...(rev !== undefined ? { grant_revision: rev } : {}),
  kind: 'rescue-slab', artifact: 'b.safetensors', granted_at: '2026-08-04 13:22:07',
  consent_source: 'panel', stale: false,
});

if (scenario === 'prompt_before_the_first_answer') {
  const events = new EventTarget();
  const waits = [];
  const timeout = AbortSignal.timeout;
  AbortSignal.timeout = (ms) => { waits.push(ms); return timeout.call(AbortSignal, ms); };
  const first = deferred();
  let answer = first.promise;
  globalThis.fake_api = {
    addEventListener: (...args) => events.addEventListener(...args),
    fetchApi: () => answer,
  };
  const { consentZones, startConsentPolling } = await import(panel);
  startConsentPolling();
  events.dispatchEvent(new CustomEvent('promptQueued', { detail: { requestId: 1 } }));
  await settle();
  const { active } = consentZones();
  const before = active.style.display;
  first.resolve(okResp({ pending: [], active: [], auto_rescue: false }));
  await settle();
  process.stdout.write(JSON.stringify({ before, after: active.style.display, text: text(active), waits }));
} else if (scenario === 'stale_get_race') {
  const gets = [];
  const posts = [];
  let postReply = okResp({ ok: true, already: false });
  globalThis.fake_api = {
    addEventListener() {},
    fetchApi(path, opts = {}) {
      if (opts.method === 'POST') { posts.push(JSON.parse(opts.body)); return Promise.resolve(postReply); }
      const d = deferred(); gets.push(d); return d.promise;
    },
  };
  const { consentZones, startConsentPolling } = await import(panel);
  startConsentPolling();
  gets.shift().resolve(okResp({ pending: [], active: [ROW('c-1', 'rev-1')], auto_rescue: false }));
  await settle();
  // Start a GET before clicking Revoke; resolve it AFTER Revoke completes.
  poll();
  const staleGet = gets.shift();
  const revokeBtn = walk(consentZones().active).find((n) => n.tag === 'button' && n.textContent === 'Revoke');
  revokeBtn.onclick();
  await settle();
  staleGet.resolve(okResp({
    pending: [],
    active: [{ ...ROW('c-stale', 'rev-stale'), artifact: 'stale.safetensors' }],
    auto_rescue: false,
  }));
  await settle();
  const afterStale = text(consentZones().active);
  const queuedGet = gets.shift();
  queuedGet.resolve(okResp({ pending: [], active: [], auto_rescue: false }));
  await settle();
  process.stdout.write(JSON.stringify({
    posts,
    queuedGetIssued: Boolean(queuedGet),
    afterStale,
    finalActive: text(consentZones().active),
  }));
} else if (scenario === 'saved_warning_and_late_notice') {
  let payload = { pending: [CARD], active: [], auto_rescue: false };
  let postReply = { ok: true, status: 200, consent: { id: 'g-9', grant_revision: 'rev-9' }, notice: 'Saved but unsynced.' };
  globalThis.fake_api = {
    addEventListener() {},
    async fetchApi(path, opts = {}) {
      if (opts.method === 'POST') return okResp(postReply);
      return okResp(payload);
    },
  };
  const { consentZones, startConsentPolling } = await import(panel);
  startConsentPolling();
  await settle();
  const allowBtn = walk(consentZones().pending).find((n) => n.tag === 'button' && n.textContent === 'Allow');
  payload = { pending: [], active: [ROW('g-9', 'rev-9')], auto_rescue: false };
  payload.active[0].key = KEY;
  allowBtn.onclick();
  await settle();
  const withSaved = text(consentZones().active);
  // Renewed grant under same key clears the saved warning and never resurrects it once gone.
  payload = { pending: [], active: [{ ...ROW('g-9', 'rev-10'), key: KEY }], auto_rescue: false };
  poll();
  await settle();
  const afterRenewal = text(consentZones().active);
  payload = { pending: [], active: [], auto_rescue: false };
  poll();
  await settle();
  const afterGone = text(consentZones().active);
  process.stdout.write(JSON.stringify({ withSaved, afterRenewal, afterGone }));
} else if (scenario === 'hidden_tab_and_malformed_toast') {
  let getCount = 0;
  const badObjKey = { key: Object.create(null), id: 'p-obj', primary: { label: 'Bad' } };
  let payload = { pending: [{ id: 'p-bad', key: 'k-bad' }, badObjKey, CARD], active: [], auto_rescue: false };
  globalThis.fake_api = {
    addEventListener() {},
    async fetchApi() { getCount += 1; return okResp(payload); },
  };
  const { startConsentPolling } = await import(panel);
  startConsentPolling();
  await settle();
  const initialGets = getCount;
  doc.hidden = true;
  poll();
  poll();
  await settle();
  const hiddenGets = getCount;
  doc.hidden = false;
  doc.dispatch('visibilitychange');
  await settle();
  process.stdout.write(JSON.stringify({
    initialGets,
    hiddenGets,
    afterVisibleGets: getCount,
    toastCount: toasts.length,
    toastDetail: toasts[0]?.detail || '',
  }));
} else if (scenario === 'concurrent_replacement_and_error_notice') {
  const postD = deferred();
  let nextGetPayload = { pending: [], active: [ROW('c-1', 'rev-1')], auto_rescue: false };
  let failNextGet = false;
  globalThis.fake_api = {
    addEventListener() {},
    fetchApi(path, opts = {}) {
      if (opts.method === 'POST') return postD.promise;
      if (failNextGet) return Promise.resolve(okResp({ detail: 'down' }, 503));
      return Promise.resolve(okResp(nextGetPayload));
    },
  };
  const { consentZones, startConsentPolling } = await import(panel);
  startConsentPolling();
  await settle();
  const revokeBtn = walk(consentZones().active).find((n) => n.tag === 'button' && n.textContent === 'Revoke');
  revokeBtn.onclick();
  await settle();
  // Concurrent GET replaces active grant with rev-2 while rev-1 revoke POST is still in flight.
  nextGetPayload = { pending: [], active: [ROW('c-1', 'rev-2')], auto_rescue: false };
  poll();
  await settle();
  // Now follow-up GET fails, and rev-1 revoke POST fails with a 409; rev-2 must NOT display rev-1's error!
  failNextGet = true;
  postD.resolve(okResp({ ok: false, detail: 'rev-1 stale conflict', notice: 'Power-cut warning on rev-1.' }, 409));
  await settle();
  const activeWithReplacement = text(consentZones().active);
  process.stdout.write(JSON.stringify({ activeWithReplacement }));
} else if (scenario === 'non_success_notice_preserved') {
  const payload = { pending: [CARD], active: [], auto_rescue: false };
  globalThis.fake_api = {
    addEventListener() {},
    async fetchApi(path, opts = {}) {
      if (opts.method === 'POST') {
        return okResp({ ok: false, detail: 'teardown timed out', notice: 'Toggle saved without sync.' }, 503);
      }
      return okResp(payload);
    },
  };
  const { consentZones, startConsentPolling } = await import(panel);
  startConsentPolling();
  await settle();
  const allowBtn = walk(consentZones().pending).find((n) => n.tag === 'button' && n.textContent === 'Allow');
  allowBtn.onclick();
  await settle();
  process.stdout.write(JSON.stringify({ pendingText: text(consentZones().pending) }));
}
"""


def _run_scenario(name: str) -> dict:
    node = shutil.which("node")
    if node is None:  # pragma: no cover - environment dependent
        pytest.skip("node not installed; consent panel scenario skipped")
    probe = subprocess.run([node, "--input-type=module", "-e",
                            "import('node:module').then((m) => process.exit(m.registerHooks ? 0 : 1))"],
                           capture_output=True, timeout=30, check=False)
    if probe.returncode != 0:  # pragma: no cover - environment dependent
        pytest.skip("node lacks module.registerHooks (Node 22.15 or later)")
    result = subprocess.run(
        [node, "--input-type=module", "-e", SCENARIO_DRIVER, name, PANEL.as_uri()],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if result.returncode != 0:  # pragma: no cover - surfaced only on a real break
        raise AssertionError(f"node scenario failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def test_stale_get_started_before_revoke_cannot_restore_row_or_consume_next_read():
    out = _run_scenario("stale_get_race")
    assert out["posts"] == [{"action": "revoke", "key": GRANT, "id": "c-1", "grant_revision": "rev-1"}]
    assert out["queuedGetIssued"] is True
    assert "stale.safetensors" not in out["afterStale"]
    assert "no active consents" in out["finalActive"]
    assert "b.safetensors" not in out["finalActive"]


def test_saved_grant_warning_binds_to_returned_grant_and_never_reappears_after_renewal():
    out = _run_scenario("saved_warning_and_late_notice")
    assert "Saved but unsynced." in out["withSaved"]
    assert "Saved but unsynced." not in out["afterRenewal"]
    assert "Saved but unsynced." not in out["afterGone"]


def test_hidden_tab_skips_consent_polls_refreshes_on_visibility_and_skips_malformed_toasts():
    out = _run_scenario("hidden_tab_and_malformed_toast")
    assert out["initialGets"] == 1
    assert out["hiddenGets"] == 1
    assert out["afterVisibleGets"] == 2
    assert out["toastCount"] == 1
    assert "Allow slab" in out["toastDetail"]


def test_concurrent_replacement_during_failing_post_clears_stale_error_and_preserves_non_ok_notice():
    replaced = _run_scenario("concurrent_replacement_and_error_notice")
    assert "rev-1 stale conflict" not in replaced["activeWithReplacement"]
    assert "Power-cut warning on rev-1." not in replaced["activeWithReplacement"]
    non_ok = _run_scenario("non_success_notice_preserved")
    assert "teardown timed out" in non_ok["pendingText"]
    assert "Toggle saved without sync." in non_ok["pendingText"]


def test_the_standing_settings_show_when_a_prompt_was_queued_before_the_first_answer():
    out = _run_scenario("prompt_before_the_first_answer")
    assert out["before"] == "none"
    assert out["after"] == ""
    assert "Auto-allow capacity rescue" in out["text"]


def test_a_read_waits_longer_than_the_route_may_take():
    from dgx_monarch.nodes import consent_routes

    waits = _run_scenario("prompt_before_the_first_answer")["waits"]
    assert waits and min(waits) > consent_routes._READ_TIMEOUT_S * 1000


def test_a_click_the_origin_check_refuses_shows_the_drivers_reason():
    reason = "consent Origin does not match the request Host"
    step = {"payload": _payload([card("p-1")])}
    _, shown = _run_panel([
        {**step, "click": {"zone": "pending", "label": "Load with slab residency"},
         "reply": {"status": 403, "plain": reason}}, step])
    assert f"Could not allow: {reason}" in shown["pending"]
