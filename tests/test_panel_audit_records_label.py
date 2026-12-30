"""The sidebar panel's audit count, read from the shipped panel module under Node.

The ledger's ``waivers`` figure counts distinct audit keys (waivers and
capacity certificates, revoked ones included), so both places the panel draws
it, the gate chip and the collapsed ledger line, say "audit records", never
"waivers", which reads as waivers in force. The driver loads
web/js/dgx_monarch_panel.js with a minimal DOM and a fake ComfyUI app and api,
opens the sidebar tab once and prints the text it drew. It skips when node is
not installed.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PANEL = Path(__file__).parents[1] / "web" / "js" / "dgx_monarch_panel.js"

DRIVER = r"""
import { registerHooks } from 'node:module';
const telemetry = JSON.parse(process.argv[1]);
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
  constructor(tag) { Object.assign(this, { tag, children: [], style: {}, dataset: {}, textContent: '' }); }
  appendChild(child) { this.children.push(...(child.tag === '#fragment' ? child.children : [child])); return child; }
  replaceChildren(...nodes) { this.children = []; for (const node of nodes) this.appendChild(node); }
  setAttribute() {}
  remove() {}
  querySelector(selector) {
    const all = (node) => [node, ...node.children.flatMap(all)];
    return all(this).slice(1).find((node) => node.tag === selector) || null;
  }
}
globalThis.document = {
  createElement: (tag) => new Node(tag),
  createTextNode: (text) => Object.assign(new Node('#text'), { textContent: text }),
  createDocumentFragment: () => new Node('#fragment'),
  querySelectorAll: () => [],
};
globalThis.window = { confirm: () => false };
globalThis.getComputedStyle = () => ({ backgroundColor: 'rgb(17, 19, 24)', color: 'rgb(230, 230, 230)' });
globalThis.requestAnimationFrame = () => 0;
globalThis.setInterval = () => 1;
globalThis.clearInterval = () => {};
let extension = null, tab = null;
globalThis.fake_app = {
  registerExtension(found) { extension = found; },
  extensionManager: { registerSidebarTab(found) { tab = found; } },
};
globalThis.fake_api = {
  addEventListener() {},
  async fetchApi(path) {
    const body = path === '/dgxm/telemetry' ? telemetry : { pending: [], active: [], auto_rescue: false };
    return { ok: true, status: 200, json: async () => structuredClone(body) };
  },
};
await import(panel);
extension.setup();
const container = new Node('div');
tab.render(container);
for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 0));
const walk = (node) => [node, ...node.children.flatMap(walk)];
process.stdout.write(JSON.stringify(walk(container).map((node) => node.textContent).filter(Boolean)));
process.exit(0);
"""


def _drawn(telemetry: dict) -> list[str]:
    node = shutil.which("node")
    if node is None:  # pragma: no cover - environment dependent
        pytest.skip("node not installed; panel label check skipped")
    probe = subprocess.run([node, "--input-type=module", "-e",
                            "import('node:module').then((m) => process.exit(m.registerHooks ? 0 : 1))"],
                           capture_output=True, timeout=30, check=False)
    if probe.returncode != 0:  # pragma: no cover - environment dependent
        pytest.skip("node lacks module.registerHooks (Node 22.15 or later); panel label check skipped")
    result = subprocess.run(
        [node, "--input-type=module", "-e", DRIVER, json.dumps(telemetry), PANEL.as_uri()],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if result.returncode != 0:  # pragma: no cover - surfaced only on a real break
        raise AssertionError(f"node driver failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def test_both_places_that_draw_the_audit_count_say_audit_records():
    drawn = _drawn({"t": 1754305327.4, "comfy": "0.20.1", "workers": [], "events": [], "render": {},
                    "ledger": {"combinations": {"FAIL": 1}, "waivers": 2}})
    assert "gate ledger: FAIL:1 · audit records:2" in drawn  # the collapsed ledger line
    assert "audit records:2" in drawn  # the gate chip beside the verdicts
    assert not [text for text in drawn if "waivers:" in text]  # the consent zone's heading may say waivers
