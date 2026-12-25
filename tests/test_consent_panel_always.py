"""The consent panel's "always" checkbox belongs to one card, run under Node with a minimal DOM.

A box checked on one card must not carry to the card that replaces it under the
same key, whether this tab dismissed the first card, its dismiss failed, or
another tab answered it; the same card keeps its check across polls and sends
it. This drives web/js/dgx_monarch_consent.js itself, as
tests/test_consent_panel_refresh.py does, with checkbox reads and toggles. It
skips when node is not installed.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PANEL = Path(__file__).parents[1] / "web" / "js" / "dgx_monarch_consent.js"
KEY = "8b1f4c" + "0" * 26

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
let payload = null, poll = null, failPost = false;
const posted = [];
globalThis.setInterval = (run) => { poll = run; return 1; };
globalThis.fake_app = { registerExtension() {} };
globalThis.fake_api = {
  addEventListener() {},
  async fetchApi(path, options = {}) {
    if (options.method === 'POST') {
      posted.push(JSON.parse(options.body));
      if (failPost) return { ok: false, status: 500, json: async () => ({ ok: false, detail: 'boom' }) };
      return { ok: true, status: 200, json: async () => ({ ok: true }) };
    }
    return { ok: true, status: 200, json: async () => structuredClone(payload) };
  },
};
const { consentZones, startConsentPolling } = await import(panel);
const settle = async () => { for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 0)); };
const walk = (node) => [node, ...node.children.flatMap(walk)];
const out = [];
for (const step of steps) {
  payload = step.payload;
  failPost = Boolean(step.failPost);
  if (poll) poll(); else startConsentPolling();
  await settle();
  const { pending } = consentZones();
  const boxes = walk(pending).filter((node) => node.tag === 'input');
  const shown = { checked: boxes.map((box) => Boolean(box.checked)) };
  const sent = posted.length;
  if (step.check !== undefined) {
    boxes[0].checked = step.check;
    boxes[0].onchange();
  }
  if (step.click) {
    const target = walk(pending).find((node) => node.tag === 'button' && node.textContent === step.click);
    target.onclick();
    await settle();
  }
  out.push({ ...shown, posted: posted.slice(sent) });
}
process.stdout.write(JSON.stringify(out));
"""


def card(pending_id: str) -> dict:
    return {"id": pending_id, "key": KEY, "kind": "clear-old-model", "class": "C", "style": "capacity",
            "title": "Clear the old model", "artifact": "a_checkpoint.safetensors", "risk": "r",
            "primary": {"label": "Clear it", "action": "accept"}, "runs": True,
            "always": "Always clear without asking", "dismissible": True, "occurrences": 1,
            "seen_at": 1754305327.4}


def _run_panel(steps: list[dict]) -> list[dict]:
    node = shutil.which("node")
    if node is None:  # pragma: no cover - environment dependent
        pytest.skip("node not installed; consent panel check skipped")
    probe = subprocess.run([node, "--input-type=module", "-e",
                            "import('node:module').then((m) => process.exit(m.registerHooks ? 0 : 1))"],
                           capture_output=True, timeout=30, check=False)
    if probe.returncode != 0:  # pragma: no cover - environment dependent
        pytest.skip("node lacks module.registerHooks (Node 22.15 or later); consent panel check skipped")
    result = subprocess.run([node, "--input-type=module", "-e", DRIVER, json.dumps(steps), PANEL.as_uri()],
                            capture_output=True, text=True, timeout=60, check=False)
    if result.returncode != 0:  # pragma: no cover - surfaced only on a real break
        raise AssertionError(f"node driver failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def _payload(*cards) -> dict:
    return {"pending": list(cards), "active": [], "auto_rescue": False}


def test_a_replacement_after_a_dismiss_starts_unchecked():
    steps = _run_panel([
        {"payload": _payload(card("p-old")), "check": True},
        {"payload": _payload(card("p-old")), "click": "Dismiss"},
        {"payload": _payload(card("p-new"))},
        {"payload": _payload(card("p-new")), "click": "Clear it"},
    ])
    assert steps[2]["checked"] == [False]
    assert steps[3]["posted"][0].get("always") is False


def test_a_replacement_after_a_failed_dismiss_starts_unchecked():
    steps = _run_panel([
        {"payload": _payload(card("p-old")), "check": True},
        {"payload": _payload(card("p-old")), "click": "Dismiss", "failPost": True},
        {"payload": _payload(card("p-new"))},
    ])
    assert steps[2]["checked"] == [False]


def test_a_replacement_answered_in_another_tab_starts_unchecked():
    # Another tab dismissed the card; this tab only sees the new id.
    steps = _run_panel([
        {"payload": _payload(card("p-old")), "check": True},
        {"payload": _payload(card("p-new"))},
    ])
    assert steps[1]["checked"] == [False]


def test_the_same_card_keeps_its_check_across_polls_and_sends_it():
    steps = _run_panel([
        {"payload": _payload(card("p-1")), "check": True},
        {"payload": _payload(card("p-1"))},
        {"payload": _payload({**card("p-1"), "occurrences": 2})},
        {"payload": _payload({**card("p-1"), "occurrences": 2}), "click": "Clear it"},
    ])
    assert steps[1]["checked"] == [True] and steps[2]["checked"] == [True]
    assert steps[3]["posted"][0]["always"] is True
