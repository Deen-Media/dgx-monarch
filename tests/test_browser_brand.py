"""Exercise sidebar branding with a small DOM and the real panel setup."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
# ComfyUI serves this folder, and nothing beside it, at /extensions/<the pack's folder>/.
WEB = REPO / re.search(r'^WEB_DIRECTORY = "(.+)"$', (REPO / "__init__.py").read_text(), re.M).group(1)


def test_brand_theme_fallback_and_closed_panel_badge(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for browser behavior checks")
    (tmp_path / "package.json").write_text('{"type":"module"}')
    # A page finds a picture only where ComfyUI serves one, so the modules run
    # in a copy of the served folder and each picture's address must be a file.
    served = tmp_path / "extensions" / "dgx-monarch"
    shutil.copytree(WEB, served)
    for name in ("dgx_monarch_ui.js", "dgx_monarch_brand.js", "dgx_monarch_panel.js", "dgx_monarch_presentation.js"):
        source = (WEB / name).read_text()
        if name == "dgx_monarch_panel.js":
            source = re.sub(
                r'import \{[\s\S]*?\} from "([^"]+)";',
                lambda m: m.group() if m.group(1) in (
                    "./dgx_monarch_ui.js", "./dgx_monarch_brand.js", "./dgx_monarch_presentation.js"
                ) else m.group().replace(m.group(1), "./mocks.js"),
                source,
            )
        (served / name).write_text(source)
    (served / "mocks.js").write_text("""
export const app = {
    registerExtension(extension) { globalThis.extension = extension; },
    extensionManager: { registerSidebarTab(tab) { globalThis.tab = tab; } }
};
export const api = { fetchApi: async () => ({ ok: false, status: 503 }) };
export const consentPendingCount = () => globalThis.pending;
export const consentZones = () => ({ pending: document.createElement('div'), active: document.createElement('div') });
export const setConsentRedrawHook = hook => { globalThis.redraw = hook; };
export const startConsentPolling = () => {};
export const startTimelineRecording = () => {};
export const computeMemorySegments = () => ({});
export const selectMemoryHostCards = () => [];
export const readinessPanelModel = () => ({ state: 'unknown', title: 'Unknown', rows: [] });
export const diagnosticsPanelModel = () => ({ state: 'unavailable', title: 'Diagnostics unavailable', rows: [] });
export const fleetJobRows = () => [];
export const lastTimeline = () => null;
export const activeTopology = () => null;
export const createRailRateTracker = () => ({ update: () => ({}) });
export const hostRailRates = () => new Map();
export const lastRenderFacts = () => "";
export const railLineParts = () => [];
export const railRows = () => [];
""")
    driver = r"""
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
const shows = (picture, name) => {
    assert.equal(picture.src, new URL(`./brand/${name}`, import.meta.url).href);
    assert.ok(existsSync(fileURLToPath(picture.src)), `${name} is not in the folder ComfyUI serves`);
};
class Element {
    constructor(tag) { this.tag = tag; this.children = []; this.dataset = {}; this.style = {}; this.attributes = {}; this.textContent = ''; }
    get parentElement() { return this.parent ?? null; }
    appendChild(child) { child.parent = this; this.children.push(child); return child; }
    replaceChildren(...children) { this.children = []; children.forEach(child => this.appendChild(child)); }
    setAttribute(key, value) { this.attributes[key] = value; }
    querySelector(selector) {
        const match = child => selector === 'img' ? child.tag === 'img' :
            Object.hasOwn(child.dataset, selector.slice(6, -1).replace(/-([a-z])/g, (_, c) => c.toUpperCase()));
        for (const child of this.children) { if (match(child)) return child; const found = child.querySelector(selector); if (found) return found; }
        return null;
    }
    remove() { this.parent.children = this.parent.children.filter(child => child !== this); }
}
const button = new Element('button');
// As ComfyUI draws it once a key is bound to the tab: the shortcut follows the label.
button.setAttribute('aria-label', 'DGX Monarch cluster status (m)');
button.setAttribute('data-testid', 'dgx-monarch-tab-button');
const other = new Element('button');
other.setAttribute('data-testid', 'queue-tab-button');
const click = () => 42;
button.onclick = click;
globalThis.document = {
    createElement: tag => new Element(tag),
    createDocumentFragment: () => new Element('fragment'),
    createTextNode: text => Object.assign(new Element('text'), { textContent: text }),
    querySelectorAll: selector => {
        const [, name, value] = selector.match(/^button\[([a-z-]+)="([^"]+)"\]$/);
        return [button, other].filter(item => item.attributes[name] === value);
    }
};
// The button is transparent in the side bar, which holds the palette's ground.
const sideBar = new Element('nav');
sideBar.appendChild(button);
let ground = 'rgb(7, 54, 66)';
globalThis.getComputedStyle = element => ({
    color: 'rgb(88, 110, 117)',
    backgroundColor: element === sideBar ? ground : 'rgba(0, 0, 0, 0)',
});
globalThis.requestAnimationFrame = callback => callback();
globalThis.setTimeout = () => 1;
const intervals = new Map();
let serial = 0;
globalThis.setInterval = callback => { intervals.set(++serial, callback); return serial; };
globalThis.clearInterval = id => intervals.delete(id);
globalThis.pending = 2;
const brand = await import('./dgx_monarch_brand.js');
await import('./dgx_monarch_panel.js');
extension.setup();
assert.equal(tab.tooltip, 'DGX Monarch cluster status');
assert.equal(button.onclick, click);
assert.equal(button.attributes['aria-label'], `${tab.tooltip} (m)`);
assert.equal(other.children.length, 0);
const mark = button.querySelector('[data-dgxm-size]');
const image = mark.querySelector('img');
shows(image, 'monarch-small-dark.svg');
assert.equal(image.alt, '');
assert.equal(mark.attributes['aria-hidden'], 'true');
assert.equal(button.querySelector('[data-dgxm-badge]').textContent, '2');
for (const [painted, name] of [
    ['rgb(255, 255, 255)', 'monarch-small.svg'],
    ['color(srgb 0.0275 0.2118 0.2588)', 'monarch-small-dark.svg'],
    ['rgba(255, 255, 255, 0.1)', 'monarch-small-dark.svg'],
    ['color(srgb 0.93 0.93 0.93 / 0.9)', 'monarch-small.svg'],
]) {
    ground = painted;
    redraw();
    shows(image, name);
}
image.onerror();
assert.equal(image.hidden, true);
assert.equal(mark.children[1].hidden, false);
assert.equal(mark.children[1].textContent, 'DGX');
image.onload();
assert.equal(mark.children[1].hidden, true);
assert.equal(image.hidden, false);
const header = brand.brandHeader(button);
assert.equal(header.children[1].children[0].textContent, 'DGX Monarch');
shows(header.querySelector('img'), 'monarch.svg');
tab.destroy();
pending = 3;
for (const tick of intervals.values()) tick();
assert.equal(button.querySelector('[data-dgxm-badge]').textContent, '3');
button.replaceChildren();
redraw();
assert.equal(button.querySelector('[data-dgxm-badge]').textContent, '3');
assert.ok(button.querySelector('img'));
pending = 0;
redraw();
assert.equal(button.querySelector('[data-dgxm-badge]'), null);
assert.equal(button.onclick, click);
"""
    script = served / "driver.js"
    script.write_text(driver)
    result = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, json.dumps({"stdout": result.stdout, "stderr": result.stderr})
