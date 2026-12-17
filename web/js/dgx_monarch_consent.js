// Render server-authored consent cards and submit the selected response.
// Poll /dgxm/consents throughout the app's lifetime, including while the panel
// is closed. The server supplies titles, risks, evidence, figures and button
// labels; new consent kinds need no client-side copy.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { consentPanelModel, consentSignature } from "./dgx_monarch_consent_model.js";
import { button, el } from "./dgx_monarch_ui.js";

const POLL_MS = 2500;
const GET_TIMEOUT_MS = 5000;
const POST_TIMEOUT_MS = 15000;
const CAPACITY = "#facc15";
const ACCURACY = "#f87171";
const GRANTED = "#4ade80";
const AUTO_KEY = "#auto_rescue";
const AUTO_CLEAR_KEY = "#auto_clear";
// A card whose accept runs a server action (card.runs) waits as long as that
// action may take: the attached-mesh reset is bounded at 260 s server-side.
const ACTION_POST_TIMEOUT_MS = 270000;

let consentState = { payload: null, error: null };
let consentInFlight = false;
// Suppresses only this zone's re-render while a POST is in flight, so a card
// cannot be destroyed between mousedown and click. The panel's own refresh is
// never blocked: its progress bar and host cards keep updating through a click.
let consentBusy = 0;
let pollTimer = null;
let lastSignature = "";
let redrawHook = null;
let pendingZone = null;
let activeZone = null;
let activeSummary = null;
let activeBody = null;
let accuracyOpened = false;
// Keys arrive from the consent payload. Null-prototype maps keep special
// property names such as "__proto__" inert even against a malformed server.
const justAccepted = Object.create(null);
const busyState = Object.create(null);
// An action card's "always" checkbox, kept across re-renders of the card.
const alwaysChecked = Object.create(null);
const announced = new Set();

function short(error) {
    return String((error && error.message) || error).slice(0, 120);
}

// Preserve the full error below the controls: the server puts remedies last,
// where short()'s 120-character truncation could remove them.
function detail(error) {
    return String((error && error.message) || error).slice(0, 400);
}

function ensureZones() {
    if (pendingZone) return;
    // Stable container nodes: the panel appends these same elements every tick,
    // so root.replaceChildren() MOVES them instead of destroying live buttons.
    pendingZone = el("div", "");
    activeZone = el("details", "margin:6px 0;font-size:12px;");
    activeZone.style.display = "none";
    activeSummary = el("summary", "cursor:pointer;opacity:.85;", "Consents and waivers");
    activeBody = el("div", "padding:4px 0 2px;");
    activeZone.appendChild(activeSummary);
    activeZone.appendChild(activeBody);
}

export function consentZones() {
    ensureZones();
    return { pending: pendingZone, active: activeZone };
}

function localState(key) {
    if (!Object.hasOwn(busyState, key)) {
        busyState[key] = { busy: false, label: null, error: null, notice: null };
    }
    return busyState[key];
}

async function postConsent(body, timeoutMs = POST_TIMEOUT_MS) {
    const response = await api.fetchApi("/dgxm/consent", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-DGXM-Action": "consent" },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(timeoutMs),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok || !payload.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
    return payload;
}

const VERBS = {
    accept: ["allowing…", "allow"],
    dismiss: ["dismissing…", "dismiss"],
    revoke: ["revoking…", "revoke"],
    auto_rescue: ["saving…", "save the setting"],
    auto_clear: ["saving...", "save the setting"],
    runs: ["clearing...", "clear"],
};

async function answer(key, body, onDone, verbsKey) {
    const state = localState(key);
    if (state.busy) return;
    const verbs = VERBS[verbsKey || body.action] || VERBS.accept;
    state.busy = true;
    state.label = verbs[0];
    state.error = null;
    state.notice = null;
    consentBusy += 1;
    renderZones(true);
    try {
        const payload = await postConsent(
            body, verbsKey === "runs" ? ACTION_POST_TIMEOUT_MS : POST_TIMEOUT_MS);
        state.label = null;
        // The action happened, and the server says what the user must know of it
        // (an audit row not durable, say): shown where a failure is, without
        // "Could not", and tied to this card's id as a failure is. Its remedies
        // come last and the longest notice, with the memo's path, passes 400.
        if (payload && typeof payload.notice === "string" && payload.notice) {
            state.notice = payload.notice.slice(0, 800);
            state.labelId = body.id || null;
        }
        if (onDone) onDone(payload);
    } catch (error) {
        state.label = null;
        state.error = `Could not ${verbs[1]}: ${detail(error)}`;
        // Tie the failure to this card's id. The driver gives the card a new id
        // when it raises it again after the old one was answered, expired or
        // dropped, and a stale error must not sit under the new card.
        state.labelId = body.id || null;
    } finally {
        state.busy = false;
        consentBusy -= 1;
        renderZones(true);
        refreshConsents();
    }
}

function cardNode(row) {
    const card = row.card;
    const accent = card.style === "accuracy" ? ACCURACY : CAPACITY;
    const box = el("div",
        `border:1px solid ${accent};border-radius:6px;padding:8px;margin:6px 0;font-size:12px;`);
    if (card.style === "accuracy") {
        box.appendChild(el("div", `font-size:11px;color:${ACCURACY};`, "⚠ accuracy waiver"));
    }
    box.appendChild(el("div", "font-weight:600;", String(card.title || "")));
    box.appendChild(el("div", "font-size:11px;opacity:.75;",
        `${card.artifact || ""}${card.numbers ? ` · ${card.numbers}` : ""}`));
    // A card's own sentence (card.detail) leads; the kind's risk text explains it.
    if (card.detail) box.appendChild(el("div", "margin-top:4px;", String(card.detail)));
    box.appendChild(el("div", card.detail ? "font-size:11px;opacity:.75;margin-top:2px;"
        : "margin-top:4px;", String(card.risk || "")));
    if (card.evidence) {
        box.appendChild(el("div", "font-size:11px;opacity:.75;margin-top:2px;", String(card.evidence)));
    }
    if (card.measured) {
        box.appendChild(el("div", `font-size:11px;color:${ACCURACY};margin-top:2px;`, String(card.measured)));
    }
    const controls = el("div", "margin-top:6px;display:flex;gap:8px;align-items:center;");
    // An action card (card.runs) may carry a checkbox that makes its action
    // standing; the server names both, so no kind is named here.
    let always = null;
    if (card.runs && card.always) {
        always = document.createElement("input");
        always.type = "checkbox";
        always.checked = Boolean(
            alwaysChecked[card.key]
            && alwaysChecked[card.key].id === card.id
            && alwaysChecked[card.key].checked
        );
        always.disabled = row.busy;
        always.onchange = () => {
            alwaysChecked[card.key] = { id: card.id, checked: always.checked };
        };
    }
    const primary = button(row.label || card.primary.label, accent);
    primary.disabled = row.busy;
    primary.onclick = () => {
        const body = { action: "accept", key: card.key, id: card.id };
        if (always) body.always = always.checked;
        answer(card.key, body, (payload) => {
            const message = card.runs
                ? String((payload && payload.detail) || "Done; then queue again.")
                : card.style === "accuracy"
                    ? `Accuracy waiver recorded: ${card.title}`
                    : `Allowed: ${card.title}`;
            justAccepted[card.key] = { card, at: Date.now(), message };
            delete alwaysChecked[card.key];
            announced.delete(card.id);
        }, card.runs ? "runs" : undefined);
    };
    controls.appendChild(primary);
    if (always) {
        const label = el("label", "display:flex;align-items:center;gap:4px;font-size:11px;");
        label.appendChild(always);
        label.appendChild(el("span", "", String(card.always)));
        controls.appendChild(label);
    }
    if (card.dismissible) {
        const dismiss = button("Dismiss", null);
        dismiss.disabled = row.busy;
        dismiss.title = "Hide this card. Dismissing is not consent: nothing is saved and the "
            + "card returns the next time the render fails.";
        dismiss.onclick = () => answer(card.key, { action: "dismiss", key: card.key, id: card.id }, () => {
            delete alwaysChecked[card.key];
        });
        controls.appendChild(dismiss);
    }
    if (card.occurrences > 1) {
        controls.appendChild(el("span", "font-size:11px;opacity:.6;", `asked ${card.occurrences} times`));
    }
    box.appendChild(controls);
    if (row.error) {
        box.appendChild(el("div", `font-size:11px;color:${ACCURACY};margin-top:4px;`, row.error));
    }
    return box;
}

function acceptedNode(row) {
    const accuracy = row.card?.style === "accuracy";
    const accent = accuracy ? ACCURACY : GRANTED;
    const box = el("div",
        `border:1px solid ${accent};border-radius:6px;padding:8px;margin:6px 0;font-size:12px;`);
    if (accuracy) {
        box.appendChild(el("div", `font-size:11px;color:${ACCURACY};`,
            "⚠ accuracy waiver; output remains rendered under known-wrong math"));
    }
    box.appendChild(el("div", "", row.message));
    const controls = el("div", "margin-top:6px;");
    const again = button("Queue this graph again", accent);
    // This queues the workflow open in the tab now, as the Queue button does;
    // no stored prompt is replayed.
    again.title = "Queues the workflow open in this tab. If you switched workflow tabs since "
        + "the render failed, switch back first.";
    again.onclick = async () => {
        if (typeof app.queuePrompt !== "function") {
            again.textContent = "Press Queue to run again.";
            return;
        }
        again.disabled = true;
        try {
            await app.queuePrompt(0, 1);
            again.textContent = "queued ✓";
        } catch (error) {
            again.textContent = `could not queue: ${short(error)}`;
            again.disabled = false;
        }
    };
    controls.appendChild(again);
    box.appendChild(controls);
    return box;
}

function activeRowNode(row) {
    const line = el("div",
        "display:flex;justify-content:space-between;align-items:center;font-size:11px;padding:2px 0;gap:8px;");
    // The context (contextLabel in the model) tells two grants for one
    // checkpoint apart: without it the ring2 and uly2+ring2 waivers read alike.
    const text = `${row.style === "accuracy" ? "⚠ " : ""}${row.kind} · ${row.artifact}`
        + (row.context ? ` · ${row.context}` : "")
        + (row.stale ? " · checkpoint changed since you allowed this" : "")
        + (row.grantedBy ? ` · ${row.grantedBy}` : "");
    const style = row.style === "accuracy" ? `color:${ACCURACY};` : "";
    line.appendChild(el("span", row.stale ? `opacity:.6;${style}` : style, text));
    const revoke = button(
        busyState[row.key] && busyState[row.key].label ? busyState[row.key].label : "Revoke",
        ACCURACY, true);
    revoke.disabled = row.busy;
    // Forget a local "Allowed" row for this key: the grant is gone, and a card
    // the driver raises again for it must show at once.
    revoke.onclick = () => answer(row.key, {
        action: "revoke", key: row.key, id: row.id,
        ...(row.grantRevision ? { grant_revision: row.grantRevision } : {}),
    }, () => {
        delete justAccepted[row.key];
    });
    line.appendChild(revoke);
    const failed = busyState[row.key] && busyState[row.key].error;
    if (!failed) return line;
    const wrap = el("div", "");
    wrap.appendChild(line);
    wrap.appendChild(el("div", `font-size:11px;color:${ACCURACY};`, failed));
    return wrap;
}

function standingToggle(key, action, toggle) {
    const wrap = el("div", "margin-top:6px;");
    const label = el("label", "display:flex;align-items:center;gap:6px;font-size:12px;");
    label.title = toggle.title;
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = toggle.checked;
    box.disabled = toggle.busy || toggle.env;
    box.onchange = () => answer(key, { action, value: box.checked });
    label.appendChild(box);
    label.appendChild(el("span", "", toggle.text));
    wrap.appendChild(label);
    if (toggle.env) {
        wrap.appendChild(el("div", "font-size:11px;opacity:.6;", toggle.envNote));
    }
    const state = busyState[key];
    const note = state && !state.busy && (state.error || state.notice || state.label);
    if (note) {
        wrap.appendChild(el("div", `font-size:11px;color:${ACCURACY};`, note));
    }
    return wrap;
}

function toggleNode(model) {
    const wrap = el("div", "");
    wrap.appendChild(standingToggle(AUTO_KEY, "auto_rescue", {
        checked: model.autoRescue, busy: model.autoRescueBusy, env: model.autoRescueEnv,
        title: "When stock residency cannot fit a checkpoint, load it with slab residency "
            + "without asking. Every rescue is still byte-verified, and the ledger records each "
            + "checkpoint it rescues. Accuracy waivers are never automatic.",
        text: "Auto-allow capacity rescue (slab residency)",
        envNote: "DGXM_AUTO_RESCUE turns this on for the driver process; the panel cannot turn it off",
    }));
    wrap.appendChild(standingToggle(AUTO_CLEAR_KEY, "auto_clear", {
        checked: model.autoClear, busy: model.autoClearBusy, env: model.autoClearEnv,
        title: "When a model loaded earlier is in the way of the next one, reset the "
            + "attached mesh and run again without asking, once per load. The load is priced "
            + "again on the fresh Workers and still refuses if it does not fit.",
        text: "Always clear and retry (old model in the way)",
        envNote: "DGXM_ALLOW_CLEAR_RETRY turns this on for the driver process; the panel cannot "
            + "turn it off",
    }));
    return wrap;
}

function renderZones(force) {
    ensureZones();
    if (consentBusy > 0 && !force) return;
    const model = consentPanelModel(consentState, {
        justAccepted, busy: busyState, now: Date.now(),
    });
    const current = consentSignature(model, busyState);
    // Nothing changed: leave the existing nodes alone so a live button keeps
    // its identity across polls.
    if (!force && current === lastSignature) return;
    lastSignature = current;

    const cards = document.createDocumentFragment();
    for (const row of model.rows) {
        if (row.type === "card") cards.appendChild(cardNode(row));
        else if (row.type === "accepted") cards.appendChild(acceptedNode(row));
        else if (row.type === "error") {
            cards.appendChild(el("div", "font-size:11px;opacity:.7;margin:6px 0;",
                `consent state unavailable: ${row.detail}`));
        }
    }
    pendingZone.replaceChildren(cards);

    activeZone.style.display = model.hasPayload ? "" : "none";
    // Expand when live accuracy waivers first appear so persistent grants are
    // visible. Do not reopen on every poll after the user collapses the section.
    if (model.accuracyActive && !accuracyOpened) {
        activeZone.open = true;
        accuracyOpened = true;
    } else if (!model.accuracyActive) {
        accuracyOpened = false;
    }
    const waived = model.accuracyActive
        ? ` · ${model.accuracyActive} accuracy waiver${model.accuracyActive > 1 ? "s" : ""}`
        : "";
    activeSummary.textContent = `Consents and waivers (${model.activeCount}${waived})`;
    activeSummary.style.color = model.accuracyActive ? ACCURACY : "";
    const body = document.createDocumentFragment();
    for (const row of model.active) body.appendChild(activeRowNode(row));
    for (const note of model.notices) {
        body.appendChild(el("div", `font-size:11px;color:${ACCURACY};`, note.text));
    }
    if (!model.activeCount) {
        body.appendChild(el("div", "font-size:11px;opacity:.6;", "no active consents"));
    }
    body.appendChild(toggleNode(model));
    activeBody.replaceChildren(body);
}

function announce() {
    const payload = consentState.payload || {};
    const pending = Array.isArray(payload.pending) ? payload.pending : [];
    const live = new Set(pending.map((card) => card && card.id));
    for (const id of Array.from(announced)) if (!live.has(id)) announced.delete(id);
    for (const card of pending) {
        if (!card || !card.id || announced.has(card.id)) continue;
        announced.add(card.id);
        const toast = app.extensionManager?.toast;
        if (toast && typeof toast.add === "function") {
            // The toast may arrive before the card. Distinguish a class K
            // accuracy waiver from a routine capacity request.
            const accuracy = card.style === "accuracy";
            toast.add({
                severity: accuracy ? "error" : "warn",
                summary: accuracy
                    ? "DGX Monarch refused known-wrong math"
                    : "DGX Monarch needs one click",
                detail: accuracy
                    ? `${card.title}. Measured: ${card.measured || "see the panel"}. `
                      + "Waiving it stamps the output rendered-under-waiver."
                    : `${card.title}. Open the DGX Monarch panel to allow it.`,
                life: 10000,
            });
        }
    }
}

function forgetStaleLabels(payload) {
    // Clear the label and error once the card they were recorded against is
    // gone or has a new id (the driver raised it again after the old one was
    // answered, expired or dropped), so the button says what it does, not what
    // went wrong with the old card.
    // A notice may outlive its row (a revoke removes the row it answers), so
    // only a card or a grant served again under that key with another id
    // clears it: a stale notice never sits under a new card.
    const served = Object.create(null);
    const again = Object.create(null);
    for (const card of (payload && payload.pending) || []) served[card.key] = card.id;
    for (const row of [...((payload && payload.pending) || []), ...((payload && payload.active) || [])]) {
        if (row && row.key) again[row.key] = row.id;
    }
    for (const [key, state] of Object.entries(busyState)) {
        if (!state || state.busy || !state.labelId) continue;
        if ((state.label || state.error) && served[key] !== state.labelId) {
            state.label = null;
            state.error = null;
        }
        if (state.notice && Object.hasOwn(again, key) && again[key] !== state.labelId) state.notice = null;
        if (!(state.label || state.error || state.notice)) state.labelId = null;
    }
    for (const [key, entry] of Object.entries(alwaysChecked)) {
        if (!entry || served[key] !== entry.id) delete alwaysChecked[key];
    }
}


async function refreshConsents() {
    if (consentInFlight) return;
    consentInFlight = true;
    try {
        const response = await api.fetchApi("/dgxm/consents", {
            signal: AbortSignal.timeout(GET_TIMEOUT_MS),
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        consentState = { payload: await response.json(), error: null };
        forgetStaleLabels(consentState.payload);
    } catch (error) {
        // Keep the last good payload so a failed poll does not drop a card mid-read.
        consentState = { payload: consentState.payload, error: short(error) };
    } finally {
        consentInFlight = false;
    }
    announce();
    renderZones(false);
    if (typeof redrawHook === "function") {
        try {
            redrawHook();
        } catch (error) {
            console.warn("[dgx-monarch] consent redraw hook failed:", short(error));
        }
    }
}

export function consentPendingCount() {
    return consentPanelModel(consentState, { justAccepted, busy: busyState, now: Date.now() }).badge;
}

export function setConsentRedrawHook(hook) {
    redrawHook = typeof hook === "function" ? hook : null;
}

export function startConsentPolling() {
    if (pollTimer) return;
    ensureZones();
    refreshConsents();
    // Never cleared, like the panel's tab decoration: a user whose sidebar is
    // closed still gets the badge and the toast.
    pollTimer = setInterval(refreshConsents, POLL_MS);
}

app.registerExtension({
    name: "dgx_monarch.consent",
    setup() {
        startConsentPolling();
    },
});
