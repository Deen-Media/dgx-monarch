"""DOM lifecycle harness for web/js/dgx_monarch_panel.js under Node.

Exercises sidebar reopen during in-flight telemetry fetches, Free memory timer,
Reset completion, hidden-tab poll pausing with visibility refresh, closed-sidebar
badge and toast preservation, and Reset's pinned result label.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

PANEL = Path(__file__).parents[1] / "web" / "js" / "dgx_monarch_panel.js"

DRIVER = r"""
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
  constructor(tag) {
    Object.assign(this, {
      tag, children: [], style: {}, dataset: {}, textContent: '', attrs: {},
      parentNode: null,
    });
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  appendChild(child) {
    if (child.tag === '#fragment') {
      for (const c of child.children) this.appendChild(c);
      return child;
    }
    if (child.parentNode && child.parentNode !== this) {
      child.parentNode.children = child.parentNode.children.filter((x) => x !== child);
    }
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  replaceChildren(...nodes) {
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    for (const node of nodes) this.appendChild(node);
  }
  remove() {
    if (this.parentNode) {
      this.parentNode.children = this.parentNode.children.filter((x) => x !== this);
      this.parentNode = null;
    }
  }
  querySelector(sel) {
    if (/^[a-zA-Z][a-zA-Z0-9-]*$/.test(sel)) {
      const want = sel.toLowerCase();
      return walk(this).find((n) => n !== this && String(n.tag || '').toLowerCase() === want) || null;
    }
    const m = sel.match(/^\[data-dgxm-(stack|size|badge)\]$/);
    if (!m) return null;
    const prop = 'dgxm' + m[1][0].toUpperCase() + m[1].slice(1);
    return walk(this).find((n) => n !== this && n.dataset && n.dataset[prop] !== undefined) || null;
  }
}

const walk = (node) => [node, ...node.children.flatMap(walk)];
const text = (node) => walk(node).map((n) => n.textContent).filter(Boolean).join(' | ');

const tabBtn = new Node('button');
tabBtn.setAttribute('data-testid', 'dgx-monarch-tab-button');
const listeners = new Map();
const doc = {
  hidden: false,
  documentElement: { style: {} },
  createElement: (tag) => new Node(tag),
  createTextNode: (t) => { const n = new Node('#text'); n.textContent = String(t); return n; },
  createDocumentFragment: () => new Node('#fragment'),
  querySelectorAll: (sel) => (sel === 'button[data-testid="dgx-monarch-tab-button"]' ? [tabBtn] : []),
  addEventListener: (ev, fn) => {
    if (!listeners.has(ev)) listeners.set(ev, []);
    listeners.get(ev).push(fn);
  },
  dispatch(ev) { for (const fn of listeners.get(ev) || []) fn(); },
};
globalThis.document = doc;
globalThis.getComputedStyle = () => ({ backgroundColor: 'rgb(17, 19, 24)', color: 'rgb(243, 245, 247)' });
globalThis.requestAnimationFrame = (fn) => { fn(); return 1; };
globalThis.window = { confirm: () => true };

let nextTimerId = 1;
const intervals = new Map();
const timeouts = [];
const realSetTimeout = globalThis.setTimeout;
globalThis.setInterval = (fn, ms) => { const id = nextTimerId++; intervals.set(id, { fn, ms }); return id; };
globalThis.clearInterval = (id) => { intervals.delete(id); };
globalThis.setTimeout = (fn, ms) => { timeouts.push({ fn, ms }); return nextTimerId++; };

const toasts = [];
let sidebar = null;
const extensions = [];
globalThis.fake_app = {
  registerExtension(ext) { extensions.push(ext); },
  extensionManager: {
    registerSidebarTab(cfg) { sidebar = cfg; },
    toast: { add: (t) => toasts.push(t) },
  },
};
const apiListeners = [];
const deferred = () => { let resolve; const promise = new Promise((r) => { resolve = r; }); return { promise, resolve }; };
const settle = async () => { for (let i = 0; i < 30; i++) await new Promise((r) => realSetTimeout(r, 0)); };
const okResp = (body, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(body) });

const TELEMETRY = (comfy) => ({
  comfy,
  readiness: { overall: 'ready', rows: [] },
  render: { active: false },
  ledger: { combinations: {}, waivers: 0 },
  workers: [],
  events: [],
});
const CARD = {
  id: 'p-closed', key: '8b1f4c' + '0'.repeat(26), kind: 'rescue-slab', class: 'C', style: 'capacity',
  title: 'Closed sidebar card', artifact: 'a.safetensors', risk: 'r',
  primary: { label: 'Allow', action: 'accept' }, dismissible: true, occurrences: 1, seen_at: 1,
};

let telemetryHandler = () => Promise.resolve(okResp(TELEMETRY('0.49.1')));
let consentPayload = { pending: [], active: [], auto_rescue: false };
let freeHandler = () => Promise.resolve(okResp({ ok: true }));
let recycleHandler = () => Promise.resolve(okResp({ ok: true }));
let telemetryCalls = 0;
let consentCalls = 0;

globalThis.fake_api = {
  addEventListener(ev, fn) { apiListeners.push([ev, fn]); },
  fetchApi(path, opts = {}) {
    if (path === '/dgxm/telemetry') { telemetryCalls += 1; return telemetryHandler(opts); }
    if (path === '/dgxm/consents') { consentCalls += 1; return Promise.resolve(okResp(consentPayload)); }
    if (path === '/free') return freeHandler(opts);
    if (path === '/dgxm/recycle') return recycleHandler(opts);
    return Promise.resolve(okResp({ ok: true }));
  },
};

await import(panel);
for (const ext of extensions) ext.setup?.();
await settle();

if (scenario === 'reopen_during_fetch') {
  const fetches = [];
  telemetryHandler = () => { const d = deferred(); fetches.push(d); return d.promise; };
  const c1 = new Node('div');
  sidebar.render(c1);
  await settle();
  sidebar.destroy();
  const c2 = new Node('div');
  sidebar.render(c2);
  // New root is populated immediately (brand + consent zones), not blank.
  const immediateNewChildren = c2.children[0].children.length;
  // Stale first fetch resolves after reopen: must not write into old root or stick stale version in new root.
  const oldBeforeStale = text(c1);
  fetches.shift().resolve(okResp(TELEMETRY('stale-old')));
  await settle();
  const oldAfterStale = text(c1);
  const newAfterStaleBeforeSecond = text(c2);
  const secondFetchIssued = fetches.length === 1;
  fetches.shift().resolve(okResp(TELEMETRY('fresh-new')));
  await settle();
  process.stdout.write(JSON.stringify({
    immediateNewChildren,
    oldChangedOnStale: oldAfterStale !== oldBeforeStale,
    newHadStale: newAfterStaleBeforeSecond.includes('stale-old'),
    secondFetchIssued,
    newHasFresh: text(c2).includes('fresh-new'),
  }));
} else if (scenario === 'reopen_free_and_reset') {
  let freeDeferred = deferred();
  let recycleDeferred = deferred();
  freeHandler = () => freeDeferred.promise;
  recycleHandler = () => recycleDeferred.promise;
  const c1 = new Node('div');
  sidebar.render(c1);
  await settle();
  const freeBtn = walk(c1).find((n) => n.tag === 'button' && n.textContent === 'Free driver memory');
  freeBtn.onclick();
  await settle();
  // Reopen while /free is still in flight.
  sidebar.destroy();
  const c2 = new Node('div');
  sidebar.render(c2);
  await settle();
  const freeDuring = walk(c2).find((n) => n.tag === 'button' && n.textContent.includes('freeing'))?.textContent || '';
  freeDeferred.resolve(okResp({ ok: true }));
  await settle();
  const freeQueued = walk(c2).find((n) => n.tag === 'button' && n.textContent.includes('free queued'))?.textContent || '';
  // Close and reopen again during the 2000 ms Free reset delay, then fire timer and verify the new root updates.
  sidebar.destroy();
  const c2b = new Node('div');
  sidebar.render(c2b);
  await settle();
  const freeTimer = timeouts.find((t) => t.ms === 2000);
  freeTimer.fn();
  await settle();
  const freeReset = walk(c2b).find((n) => n.tag === 'button' && n.textContent === 'Free driver memory')?.textContent || '';

  // Start Reset, reopen sidebar during Reset, complete Reset, verify pinned label persists across actual polls.
  const resetBtn = walk(c2b).find((n) => n.tag === 'button' && n.textContent === 'Reset attached mesh');
  resetBtn.onclick();
  await settle();
  sidebar.destroy();
  const c3 = new Node('div');
  sidebar.render(c3);
  await settle();
  recycleDeferred.resolve(okResp({ ok: false, retryable: true, status: 'active_work' }, 409));
  await settle();
  const resetAfterComplete = walk(c3).find((n) => n.tag === 'button' && n.textContent === 'render session active; wait')?.textContent || '';
  const teleBeforePoll = telemetryCalls;
  // Run the actual 2500 ms panel poll interval; verify telemetry poll ran and pinned Reset label stays visible.
  for (const { fn, ms } of intervals.values()) if (ms === 2500) fn();
  await settle();
  const teleAfterPoll = telemetryCalls;
  const resetAfterPoll = walk(c3).find((n) => n.tag === 'button' && n.textContent === 'render session active; wait')?.textContent || '';
  process.stdout.write(JSON.stringify({
    freeDuring, freeQueued, freeReset, resetAfterComplete, resetAfterPoll,
    telePolled: teleAfterPoll > teleBeforePoll,
  }));
} else if (scenario === 'reset_beside_another_fleet') {
  const labels = [];
  for (const others of [1, undefined]) {
    recycleHandler = () => Promise.resolve(okResp({ ok: true, status: 'recycled', others_attached: others }));
    const root = new Node('div');
    sidebar.render(root);
    await settle();
    const button = () => walk(root).find((n) => n.tag === 'button' && /mesh/.test(n.textContent));
    button().onclick();
    await settle();
    labels.push(button().textContent);
    sidebar.destroy();
  }
  process.stdout.write(JSON.stringify({ labels }));
} else if (scenario === 'hidden_polls_and_closed_sidebar') {
  const c1 = new Node('div');
  sidebar.render(c1);
  await settle();
  const beforeHiddenTele = telemetryCalls;
  doc.hidden = true;
  for (const { fn } of intervals.values()) fn();
  await settle();
  const duringHiddenTele = telemetryCalls;
  doc.hidden = false;
  doc.dispatch('visibilitychange');
  await settle();
  const afterVisibleTele = telemetryCalls;

  // A queued forced refresh discarded on destroy must not promote a later
  // ordinary queued interval tick into a forced request while hidden.
  const prevTele = telemetryHandler;
  const slow1 = deferred();
  telemetryHandler = () => slow1.promise;
  for (const { fn, ms } of intervals.values()) if (ms === 2500) fn();
  await settle();
  doc.dispatch('visibilitychange');
  sidebar.destroy();
  telemetryHandler = prevTele;
  slow1.resolve(okResp(TELEMETRY('slow1-done')));
  await settle();

  const c2 = new Node('div');
  sidebar.render(c2);
  await settle();

  // Queued non-forced interval tick during an in-flight GET must NOT fire once tab becomes hidden.
  const slow2 = deferred();
  telemetryHandler = () => slow2.promise;
  for (const { fn, ms } of intervals.values()) if (ms === 2500) fn();
  await settle();
  const queuedBeforeResolve = telemetryCalls;
  for (const { fn, ms } of intervals.values()) if (ms === 2500) fn();
  doc.hidden = true;
  telemetryHandler = prevTele;
  slow2.resolve(okResp(TELEMETRY('slow2-done')));
  await settle();
  const afterQueuedWhileHidden = telemetryCalls;
  doc.hidden = false;

  // Close sidebar; consent poll still updates badge and fires toast while visible.
  sidebar.destroy();
  consentPayload = { pending: [CARD], active: [], auto_rescue: false };
  for (const { fn, ms } of intervals.values()) if (ms === 2500 || ms === 2000) fn();
  await settle();
  const badge = tabBtn.querySelector('[data-dgxm-badge]')?.textContent || '';
  process.stdout.write(JSON.stringify({
    beforeHiddenTele,
    duringHiddenTele,
    afterVisibleTele,
    queuedRanWhileHidden: afterQueuedWhileHidden > queuedBeforeResolve,
    badge,
    toastCount: toasts.length,
    toastSummary: toasts[0]?.summary || '',
  }));
} else if (scenario === 'event_row') {
  const event = { kind: 'notice', t: 1100, seq: 3, phase: 'gate', note: 'sample note', render_ended_at: 1062.5 };
  telemetryHandler = () => Promise.resolve(okResp({ ...TELEMETRY('0.49.1'), events: [event] }));
  const root = new Node('div');
  sidebar.render(root);
  await settle();
  const row = walk(root).find((n) => n.textContent.includes('sample note')).textContent;
  process.stdout.write(JSON.stringify({ row }));
} else if (scenario === 'recent_events') {
  telemetryHandler = () => Promise.resolve(okResp({ ...TELEMETRY('0.50.0'), ...JSON.parse(process.argv[3]) }));
  const root = new Node('div');
  sidebar.render(root);
  await settle();
  const rows = walk(root).filter((n) => / {2}(notice|gate|quarantine|audit_fail|uma_reserve_breach|swap) {2}/.test(n.textContent));
  process.stdout.write(JSON.stringify(rows.map((n) => [n.textContent.split('  ').slice(1).join('  '), n.style.cssText ?? ''])));
} else if (scenario === 'refused') {
  const [status, body] = JSON.parse(process.argv[3]);
  telemetryHandler = () => Promise.resolve(new Response(body, { status }));
  const root = new Node('div');
  sidebar.render(root);
  await settle();
  process.stdout.write(JSON.stringify(text(root)));
} else if (scenario === 'waits') {
  const waits = {};
  const timeout = AbortSignal.timeout;
  let latest = 0;
  AbortSignal.timeout = (ms) => { latest = ms; return timeout.call(AbortSignal, ms); };
  telemetryHandler = () => { waits.telemetry = latest; return Promise.resolve(okResp(TELEMETRY('0.50.0'))); };
  recycleHandler = () => { waits.recycle = latest; return Promise.resolve(new Response(process.argv[3].slice(1, -1), { status: 403 })); };
  const root = new Node('div');
  sidebar.render(root);
  await settle();
  walk(root).find((n) => n.tag === 'button' && n.textContent === 'Reset attached mesh').onclick();
  await settle();
  const shown = text(root);
  recycleHandler = () => Promise.resolve(okResp({ ok: true }));
  walk(root).find((n) => n.tag === 'button' && n.textContent === 'mesh reset refused').onclick();
  await settle();
  process.stdout.write(JSON.stringify({ waits, shown, after: text(root) }));
} else if (scenario === 'worker_cards') {
  // Each poll shows one Worker, which sends one of these readings; the clock moves only between polls.
  const polls = JSON.parse(process.argv[3]);
  let now = 0;
  performance.now = () => now;
  const root = new Node('div');
  const cards = [];
  for (const [at, read, rx, memory] of polls) {
    now = at * 1000;
    const host = { host: 'box', t: read, rails_m: read, rails: { r0: { rx_bytes: rx, tx_bytes: 0 } },
                   mem_gib: { MemTotal: 100, MemAvailable: 50 } };
    telemetryHandler = () => Promise.resolve(okResp({ ...TELEMETRY('0.49.1'), workers: [{ host, memory }] }));
    if (!cards.length) sidebar.render(root);
    else for (const { fn, ms } of intervals.values()) if (ms === 2500) fn();
    await settle();
    const nodes = walk(root);
    const fails = nodes.findIndex((n) => n.textContent.endsWith('verify fails '));
    cards.push({ rails: nodes.find((n) => n.textContent.startsWith('rails '))?.textContent ?? null,
                 lora: fails < 0 ? null : nodes[fails].textContent + nodes[fails + 1].textContent,
                 style: fails < 0 ? null : nodes[fails + 1].style.cssText });
  }
  process.stdout.write(JSON.stringify(cards));
}
"""


def _run_panel_dom(scenario: str, *data) -> Any:
    node = shutil.which("node")
    if node is None:  # pragma: no cover - environment dependent
        pytest.skip("node not installed; readiness panel DOM check skipped")
    probe = subprocess.run([node, "--input-type=module", "-e",
                            "import('node:module').then((m) => process.exit(m.registerHooks ? 0 : 1))"],
                           capture_output=True, timeout=30, check=False)
    if probe.returncode != 0:  # pragma: no cover - environment dependent
        pytest.skip("node lacks module.registerHooks (Node 22.15 or later)")
    result = subprocess.run(
        [node, "--input-type=module", "-e", DRIVER, scenario, PANEL.as_uri(), *map(json.dumps, data)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if result.returncode != 0:  # pragma: no cover - surfaced only on a real break
        raise AssertionError(f"node DOM driver failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def test_reopening_sidebar_during_telemetry_fetch_populates_new_root_and_ignores_stale():
    out = _run_panel_dom("reopen_during_fetch")
    assert out["immediateNewChildren"] >= 3
    assert out["oldChangedOnStale"] is False
    assert out["newHadStale"] is False
    assert out["secondFetchIssued"] is True
    assert out["newHasFresh"] is True


def test_reopening_sidebar_during_free_timer_and_reset_preserves_pinned_result():
    out = _run_panel_dom("reopen_free_and_reset")
    assert "freeing" in out["freeDuring"]
    assert "free queued" in out["freeQueued"]
    assert out["freeReset"] == "Free driver memory"
    assert out["telePolled"] is True
    assert out["resetAfterComplete"] == "render session active; wait"
    assert out["resetAfterPoll"] == "render session active; wait"


def test_the_reset_button_says_when_another_fleet_stays_attached():
    out = _run_panel_dom("reset_beside_another_fleet")
    assert out["labels"] == ["mesh reset \u2713; another stays attached", "mesh reset \u2713"]


def test_hidden_tab_pauses_panel_polls_and_closed_sidebar_keeps_badge_and_toast():
    out = _run_panel_dom("hidden_polls_and_closed_sidebar")
    assert out["duringHiddenTele"] == out["beforeHiddenTele"]
    assert out["afterVisibleTele"] == out["beforeHiddenTele"] + 1
    assert out["queuedRanWhileHidden"] is False
    assert out["badge"] == "1"
    assert out["toastCount"] == 1
    assert "needs one click" in out["toastSummary"]


def test_an_event_row_leaves_out_the_time_only_the_run_summary_reads():
    row = _run_panel_dom("event_row")["row"]
    assert row.endswith("notice  seq=3 phase=gate note=sample note")


def test_a_rate_leaves_the_sidebar_when_dgxm_top_would_drop_it_too():
    # The Worker's last reading is the one of 2.5 s, which the driver serves
    # on every later poll. dgxm top, polling as often, is the reference.
    from dgx_monarch.tui.data import Poller

    polls = [(0.0, 100.0, 0), *((at, 102.5, 5_000_000_000) for at in (2.5, 5.0, 7.5, 10.0, 12.5))]
    poller = Poller(loops=(), interval=2.5)
    top = [poller._rail_rates("box", {"r0": {"rx_bytes": rx, "tx_bytes": 0}}, at, read)["r0"]["rx_gbs"]
           for at, read, rx in polls]
    assert top == [None, 2.0, 2.0, 2.0, 2.0, None]
    cards = _run_panel_dom("worker_cards", [[*poll, {}] for poll in polls])
    assert [card["rails"] for card in cards] == [
        "rails r0 rx - tx - GB/s" if rate is None else f"rails r0 rx {rate:.2f} tx 0.00 GB/s" for rate in top]


def test_a_card_shows_a_verify_count_only_when_the_worker_sent_one():
    memories = [
        {"aimdo_enabled": True, "proc_rss_gib": 1.5},  # a Worker that holds no model
        None,
        {"lora_mode": "hot_swap", "swap_verify_failures": 0},
        {"lora_mode": "low_rss", "unbake_file_backed_gib": 1.2, "swap_verify_failures": 3},
        {"uncond_model": "m", "lora_mode": "n/a"},  # a rank that holds only the second model
    ]
    cards = _run_panel_dom("worker_cards", [[2.5 * n, n, 0, memory] for n, memory in enumerate(memories)])
    assert [card["lora"] for card in cards] == [
        None, None, "hot_swap \u00b7 verify fails 0",
        "low_rss \u00b7 unbake 1.2 GiB file-backed \u00b7 verify fails 3", "n/a \u00b7 verify fails unknown"]
    green, red, plain = (card["style"] for card in cards[2:])
    assert "color:#4ade80" in green and "color:#f87171" in red and "color" not in plain


def test_a_workers_alerts_stand_among_the_drivers_events_in_red():
    out = _run_panel_dom("recent_events", {
        "events": [{"t": at, "kind": "notice", "note": f"n{at}"} for at in (1, 2, 3, 4, 9)],
        "workers": [
            {"host": {"host": "box-a"}, "events": [
                {"t": 5, "kind": "swap", "model": "m"},
                {"t": 6, "kind": "audit_fail", "key": "k", "actual": "a", "expected": "e"}]},
            {"host": {"host": "box-b"}, "events": [
                {"t": 8, "kind": "uma_reserve_breach", "available_gib": 3.2, "reserve_gib": 8.0}]},
            {"status_error": "TimeoutError"}],
    })
    assert [row for row, _ in out] == [
        "notice  note=n9", "uma_reserve_breach  available_gib=3.2 reserve_gib=8 host=box-b",
        "audit_fail  key=k actual=a expected=e host=box-a", "notice  note=n4", "notice  note=n3"]
    assert ["color:#f87171" in style for _, style in out] == [False, True, True, False, False]


def test_a_driver_that_reaches_its_time_limit_still_shows_the_state_of_the_mesh():
    mesh = {"state": "dirty", "verdict": "unresolved", "active_leases": 0, "abandoned_samples": 1}
    late = {"t": 1.0, "workers": [], "telemetry_error": "TimeoutError", "mesh": mesh}
    shown = _run_panel_dom("refused", [503, json.dumps(late)])
    assert "the driver answered, but did not finish reading its telemetry in time" in shown
    assert "The attached mesh is not safe to reuse." in shown
    # As in the server's rule, what is known to be blocked outranks what is not known, in the heading too.
    assert "Readiness  | BLOCKED |" in shown
    assert "older telemetry" not in shown and "unreachable" not in shown
    # Any other refusal says nothing about the mesh.
    for body in ("<html>", json.dumps({"mesh": mesh})):
        other = _run_panel_dom("refused", [502, body])
        assert "telemetry unreachable or malformed" in other and "BLOCKED" not in other


def test_the_panel_waits_longer_than_a_route_may_take_and_shows_an_origin_refusal():
    from dgx_monarch.nodes import routes

    reason = "recycle Origin does not match the request Host"
    out = _run_panel_dom("waits", reason)
    assert out["waits"]["telemetry"] > routes._TELEMETRY_TIMEOUT_S * 1000
    assert out["waits"]["recycle"] > routes._RECYCLE_TIMEOUT_S * 1000
    assert "mesh reset refused" in out["shown"] and reason in out["shown"]
    assert reason not in out["after"]
