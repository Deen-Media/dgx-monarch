"""The page script that shows the driver's notices, run under Node with ComfyUI's toast manager.

The stand-in keeps the parts of the front end's workspaceStore.ts and toastStore.ts
that an extension sees, the same in comfyui-frontend-package 1.58.5 (ComfyUI 0.45.0)
and 1.62.3 (0.50.0): add() returns nothing, the named functions return the notice's
id, a notice without a duration stays, and dismiss(id) is how one notice goes.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "web" / "js" / "dgx_monarch.js"

DRIVER = r"""
import { registerHooks } from 'node:module';
const [script, steps] = [process.argv[1], JSON.parse(process.argv[2])];
registerHooks({
  resolve(specifier, context, next) {
    const name = specifier.match(/\/scripts\/(app|api)\.js$/)?.[1];
    if (name) return { url: `data:text/javascript,export const ${name} = globalThis.fake_${name};`,
                       shortCircuit: true };
    return next(specifier, context);
  },
});
let shown = [], made = 0;
const put = (kind) => (title, options = {}) => {
  const id = `toast-${++made}`;
  shown.push({ id, kind, title, description: options.description, duration: options.duration ?? Infinity });
  return id;
};
const store = { error: put('error'), info: put('info'), success: put('success'), warning: put('warning') };
const legacy = { error: 'error', info: 'info', success: 'success', warn: 'warning' };
const toast = {
  ...store,
  add(message) {
    const kind = legacy[message.severity ?? 'info'];
    if (!kind) return;
    store[kind](message.summary ?? message.detail ?? '', {
      description: message.summary === undefined ? undefined : message.detail,
      duration: message.life || undefined,
    });
  },
  dismiss(id) { const before = shown.length; shown = shown.filter((item) => item.id !== id); return shown.length < before; },
};
const events = new EventTarget();
globalThis.fake_api = events;
globalThis.fake_app = { extensionManager: { toast }, registerExtension(extension) { extension.setup(); } };
await import(script);
const seen = [];
for (const [name, detail] of steps) {
  events.dispatchEvent(new CustomEvent(`dgx-monarch.${name}`, { detail }));
  seen.push(shown.map(({ kind, title, description, duration }) =>
    [kind, title, description, duration === Infinity ? 'stays' : duration]));
}
process.stdout.write(JSON.stringify(seen));
"""


def _shown_after(*steps) -> list:
    node = shutil.which("node")
    if node is None:  # pragma: no cover - environment dependent
        pytest.skip("node not installed; browser notice check skipped")
    probe = subprocess.run([node, "--input-type=module", "-e",
                            "import('node:module').then((m) => process.exit(m.registerHooks ? 0 : 1))"],
                           capture_output=True, timeout=30, check=False)
    if probe.returncode != 0:  # pragma: no cover - environment dependent
        pytest.skip("node lacks module.registerHooks (Node 22.15 or later)")
    result = subprocess.run([node, "--input-type=module", "-e", DRIVER, SCRIPT.as_uri(), json.dumps(steps)],
                            capture_output=True, text=True, timeout=60, check=False)
    if result.returncode != 0:  # pragma: no cover - surfaced only on a real break
        raise AssertionError(f"node notice driver failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def _notice(message: str, **fields) -> tuple:
    return ("notice", {"message": message, "severity": "info", "summary": "DGX Monarch: first render", **fields})


def test_the_gates_sticky_notice_leaves_when_its_verdict_is_shown():
    start, proof, verdict = _shown_after(
        _notice("the identity gate runs once now", sticky=True),
        _notice("proof render 1 of 2-4", toast=False),
        _notice("identity gate INCONCLUSIVE", severity="warn"))
    assert start == [["info", "DGX Monarch: first render", "the identity gate runs once now", "stays"]]
    assert proof == start  # a phase that opts out neither shows nor replaces anything
    assert verdict == [["warning", "DGX Monarch: first render", "identity gate INCONCLUSIVE", 15000]]


def test_a_second_gate_in_one_tab_leaves_no_notice_of_the_first():
    *_, last = _shown_after(
        _notice("first gate", sticky=True), _notice("first verdict"),
        _notice("second gate", sticky=True), _notice("second verdict"))
    assert [row[2] for row in last] == ["first verdict", "second verdict"]


def test_a_notice_from_an_older_driver_and_a_fault_are_shown_as_before():
    old, fault = _shown_after(("notice", {"message": "advice"}), ("fault", {"message": "rank 1 lost"}))
    assert old == [["info", "DGX Monarch: first render", "advice", 15000]]
    assert fault == [*old, ["error", "DGX Monarch cluster fault", "rank 1 lost", 10000]]
