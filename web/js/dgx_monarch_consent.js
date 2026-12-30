// Render server-authored consent cards and submit the selected response.
// Poll /dgxm/consents throughout the app's lifetime, including while the panel
// is closed. The server supplies titles, risks, evidence, figures and button
// labels; new consent kinds need no client-side copy.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
    ACCEPTED_TTL_MS, cardIsRenderable, consentPanelModel, consentSignature, servedKeys,
} from "./dgx_monarch_consent_model.js";
import { button, el, originRefusal } from "./dgx_monarch_ui.js";

const POLL_MS = 2500;
// The route answers a read within 5 s and a click within 20 s, and can save the
// click until then. The panel waits longer, so the server's answer arrives before
// the panel gives up.
const GET_TIMEOUT_MS = 10000;
const POST_TIMEOUT_MS = 30000;
const CAPACITY = "#facc15";
const ACCURACY = "#f87171";
const GRANTED = "#4ade80";
const ACCEPT = "accept";
const AUTO_KEY = "#auto_rescue";
const AUTO_CLEAR_KEY = "#auto_clear";
// A card whose accept runs a server action (card.runs) waits as long as that
// action may take: the attached-mesh reset is bounded at 260 s server-side.
const ACTION_POST_TIMEOUT_MS = 270000;

let consentState = { payload: null, error: null };
let consentInFlight = false;
let consentRefreshQueued = false;
let consentPollGen = 0;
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
let visibilityBound = false;
// Keys arrive from the consent payload. Null-prototype maps keep special
// property names such as "__proto__" inert even against a malformed server.
const justAccepted = Object.create(null);
const busyState = Object.create(null);
// An action card's "always" checkbox, kept across re-renders of the card.
const alwaysChecked = Object.create(null);
const announced = new Set();
// The last "Queue this graph again" click: the "Allowed" row it belongs to and
// the id ComfyUI gave its request.
let queueClick = null;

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
        busyState[key] = {
            busy: false, label: null, error: null, notice: null,
            labelId: null, labelRev: null, action: null, acceptedCardId: null,
        };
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
    const refusal = await originRefusal(response);
    const payload = refusal ? { detail: refusal } : await response.json().catch(() => ({}));
    if (!response.ok || !payload.ok) {
        const err = new Error(payload.detail || `HTTP ${response.status}`);
        err.answered = true;
        if (typeof payload.notice === "string" && payload.notice) err.notice = payload.notice;
        throw err;
    }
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
            const saved = payload.consent && typeof payload.consent === "object" ? payload.consent : null;
            state.labelId = saved && typeof saved.id === "string"
                ? saved.id
                : (typeof body.id === "string" ? body.id : null);
            state.labelRev = (saved && typeof saved.grant_revision === "string"
                ? saved.grant_revision
                : (typeof body.grant_revision === "string" ? body.grant_revision : ""));
            state.action = saved ? "saved" : (body.action || null);
            state.acceptedCardId = saved && typeof body.id === "string" ? body.id : null;
        }
        if (onDone) onDone(payload);
    } catch (error) {
        state.label = null;
        state.error = `Could not ${verbs[1]}: ${detail(error)}`;
        if (error && typeof error.notice === "string" && error.notice) {
            state.notice = error.notice.slice(0, 800);
        }
        // Tie the failure to this card's or active grant's identity so a stale
        // error never sits under a replaced card or a re-granted active row.
        state.labelId = typeof body.id === "string" ? body.id : null;
        state.labelRev = typeof body.grant_revision === "string" ? body.grant_revision : "";
        // The driver's own refusal of an accept outlives a card it withdrew.
        state.action = error?.answered && body.action === ACCEPT ? "refused" : body.action || null;
        state.acceptedCardId = null;
    } finally {
        consentPollGen += 1;
        state.busy = false;
        consentBusy -= 1;
        if (consentState.payload) forgetStaleLabels(consentState.payload);
        renderZones(true);
        refreshConsents({ force: true });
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
        const body = { action: ACCEPT, key: card.key, id: card.id };
        if (always) body.always = always.checked;
        answer(card.key, body, (payload) => {
            const message = card.runs
                ? String((payload && payload.detail) || "Done; then queue again.")
                : card.style === "accuracy"
                    ? `Accuracy waiver recorded: ${card.title}`
                    : `Allowed: ${card.title}`;
            const saved = payload && payload.consent && typeof payload.consent === "object" ? payload.consent : null;
            justAccepted[card.key] = {
                card, at: Date.now(), message,
                ...(saved ? {
                    grantId: typeof saved.id === "string" ? saved.id : "",
                    grantRev: typeof saved.grant_revision === "string" ? saved.grant_revision : "",
                } : {}),
            };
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
    if (row.notice) {
        box.appendChild(el("div", `font-size:11px;color:${ACCURACY};margin-top:4px;`, row.notice));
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
    const again = button(row.queued ? "queued ✓" : "Queue this graph again", accent);
    again.disabled = row.queued;
    const entry = justAccepted[row.key];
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
        const click = { entry, request: undefined };
        queueClick = click;
        try {
            // ComfyUI shows a refused prompt in its own message and queuePrompt
            // returns as usual, as it does for a request that waits behind another
            // submission. So only onPromptQueued marks the row queued.
            await app.queuePrompt(0, 1);
            if (!entry.queued) {
                again.textContent = "not queued yet; if ComfyUI shows a message, fix that and press again";
                again.disabled = false;
            }
        } catch (error) {
            again.textContent = `could not queue: ${short(error)}`;
            again.disabled = false;
        }
        // ComfyUI took no request, so a later one is not this click's.
        if (queueClick === click && click.request === undefined) queueClick = null;
    };
    controls.appendChild(again);
    box.appendChild(controls);
    return box;
}

// ComfyUI sends promptQueueing as it takes a request, then promptQueued under
// the same id once it accepted a prompt of it. While another submission runs,
// queuePrompt returns at once and promptQueued follows later.
function onPromptQueueing(event) {
    if (queueClick) queueClick.request ??= event.detail?.requestId;
}

function onPromptQueued(event) {
    if (queueClick && event.detail?.requestId === queueClick.request) {
        queueClick.entry.queued = true;
        queueClick = null;
    }
    // A refused accept whose card is gone asks for this: queue the render again.
    const served = servedKeys(consentState.payload);
    for (const [key, state] of Object.entries(busyState)) {
        if (state.action === "refused" && !served.has(key)) state.error = null;
    }
    renderZones(false);
}

function activeRowNode(row) {
    const line = el("div",
        "display:flex;justify-content:space-between;align-items:center;font-size:11px;padding:2px 0;gap:8px;");
    // The context (contextLabel in the model) tells two grants for one
    // checkpoint apart: without it the ring2 and uly2+ring2 waivers read alike.
    const text = `${row.style === "accuracy" ? "⚠ " : ""}${row.kind} · ${row.artifact}`
        + (row.context ? ` · ${row.context}` : "")
        + (row.stale
            ? " · its checkpoint or a LoRA file is missing, changed or on a disk mounted again since you allowed this"
            : "")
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
    const rowState = Object.hasOwn(busyState, row.key) ? busyState[row.key] : null;
    const matchesIdentity = !rowState || rowState.labelId === null || rowState.labelId === undefined
        || (rowState.labelId === row.id && (rowState.labelRev || "") === (row.grantRevision || ""));
    const failed = matchesIdentity && rowState && rowState.error;
    const noted = matchesIdentity && rowState && rowState.notice;
    if (!failed && !noted) return line;
    const wrap = el("div", "");
    wrap.appendChild(line);
    if (failed) wrap.appendChild(el("div", `font-size:11px;color:${ACCURACY};`, failed));
    if (noted) wrap.appendChild(el("div", `font-size:11px;color:${ACCURACY};`, noted));
    return wrap;
}

function standingToggle(key, action, toggle) {
    const wrap = el("div", "margin-top:6px;");
    const label = el("label", "display:flex;align-items:center;gap:6px;font-size:12px;");
    label.title = toggle.title;
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = toggle.checked;
    box.indeterminate = Boolean(toggle.unknown && !toggle.checked && !toggle.env);
    box.disabled = toggle.busy || toggle.env;
    box.onchange = () => answer(key, { action, value: box.checked });
    label.appendChild(box);
    label.appendChild(el("span", "", toggle.text));
    wrap.appendChild(label);
    if (toggle.env) {
        wrap.appendChild(el("div", "font-size:11px;opacity:.6;", toggle.envNote));
    } else if (toggle.unknown) {
        wrap.appendChild(el("div", `font-size:11px;color:${ACCURACY};`,
            "stored setting unknown (not confirmed off)"));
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
        unknown: model.storedStateUnknown,
        title: "When stock residency cannot fit a checkpoint, load it with slab residency "
            + "without asking. The load still compares a sample of every tensor with the "
            + "checkpoint, and the ledger records each checkpoint it rescues. Accuracy waivers are never automatic.",
        text: "Auto-allow capacity rescue (slab residency)",
        envNote: "DGXM_AUTO_RESCUE turns this on for the driver process; the panel cannot turn it off",
    }));
    wrap.appendChild(standingToggle(AUTO_CLEAR_KEY, "auto_clear", {
        checked: model.autoClear, busy: model.autoClearBusy, env: model.autoClearEnv,
        unknown: model.storedStateUnknown,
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
        else if (row.type === "refused") {
            cards.appendChild(el("div", `font-size:11px;color:${ACCURACY};margin:6px 0;`, row.detail));
        } else if (row.type === "malformed") {
            cards.appendChild(el("div", `font-size:11px;color:${ACCURACY};margin:6px 0;`,
                `consent payload warning: ${row.detail}`));
        } else if (row.type === "error") {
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
    const unknownTag = model.memoProblem ? " · stored state unknown" : "";
    activeSummary.textContent = model.memoProblem && !model.activeCount
        ? "Consents and waivers (stored state unknown)"
        : `Consents and waivers (${model.activeCount}${waived}${unknownTag})`;
    activeSummary.style.color = (model.accuracyActive || model.memoProblem) ? ACCURACY : "";
    const body = document.createDocumentFragment();
    if (model.memoProblem) {
        body.appendChild(el("div", `font-size:11px;color:${ACCURACY};margin-bottom:4px;`,
            `Stored consent state unknown: ${model.memoProblem}`));
    }
    for (const row of model.active) body.appendChild(activeRowNode(row));
    for (const note of model.notices) {
        body.appendChild(el("div", `font-size:11px;color:${ACCURACY};`, note.text));
    }
    if (!model.activeCount) {
        body.appendChild(el("div", "font-size:11px;opacity:.6;",
            model.memoProblem ? "stored consents unknown" : "no active consents"));
    }
    body.appendChild(toggleNode(model));
    activeBody.replaceChildren(body);
}

function announce() {
    const payload = consentState.payload || {};
    const pending = (Array.isArray(payload.pending) ? payload.pending : []).filter(cardIsRenderable);
    const live = new Set(pending.map((card) => card.id));
    for (const id of Array.from(announced)) if (!live.has(id)) announced.delete(id);
    for (const card of pending) {
        if (announced.has(card.id)) continue;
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

function forgetStaleLabels(payload, fetched) {
    // Clear the label and error once the card or active grant they were
    // recorded against is gone or has a new identity. A notice may outlive its
    // row (a revoke removes the row it answers), so only a card or grant served
    // again under that key with another id clears it. So may the driver's
    // refusal of an accept: it can withdraw the card in the same answer, and
    // the reason then stays until the key is served again or a prompt is queued.
    // A card still served by a payload fetched after the refusal was not
    // withdrawn, so its reason goes with it as any other does.
    const served = Object.create(null);
    const servedActive = Object.create(null);
    const again = Object.create(null);
    const pendingList = Array.isArray(payload && payload.pending) ? payload.pending : [];
    const activeList = Array.isArray(payload && payload.active) ? payload.active : [];
    for (const card of pendingList) {
        if (!card || typeof card !== "object" || typeof card.key !== "string" || !card.key) continue;
        served[card.key] = card.id;
        again[card.key] = { id: card.id || "", rev: "" };
    }
    for (const row of activeList) {
        if (!row || typeof row !== "object" || typeof row.key !== "string" || !row.key) continue;
        const entry = {
            id: typeof row.id === "string" ? row.id : "",
            rev: typeof row.grant_revision === "string" ? row.grant_revision : "",
        };
        servedActive[row.key] = entry;
        again[row.key] = entry;
    }
    for (const [key, state] of Object.entries(busyState)) {
        if (!state || state.busy) continue;
        if (state.labelId !== null && state.labelId !== undefined && (state.label || state.error)) {
            const keepPending = state.action !== "revoke"
                && Object.hasOwn(served, key) && served[key] === state.labelId;
            if (fetched && keepPending && state.action === "refused") state.action = ACCEPT;
            const keepRefused = state.action === "refused" && !Object.hasOwn(again, key);
            const keepActive = state.action === "revoke"
                && Object.hasOwn(servedActive, key)
                && servedActive[key].id === (state.labelId || "")
                && servedActive[key].rev === (state.labelRev || "");
            if (!keepPending && !keepRefused && !keepActive) {
                state.label = null;
                state.error = null;
            }
        }
        if (state.notice && Object.hasOwn(again, key)) {
            const sameIdentity = again[key].id === (state.labelId || "")
                && again[key].rev === (state.labelRev || "");
            const staleAcceptedPending = state.action === "saved"
                && !Object.hasOwn(servedActive, key)
                && Object.hasOwn(served, key)
                && state.acceptedCardId !== null
                && served[key] === state.acceptedCardId;
            if (!sameIdentity && !staleAcceptedPending) state.notice = null;
        }
        if (!(state.label || state.error || state.notice)) {
            state.labelId = null;
            state.labelRev = null;
            state.action = null;
            state.acceptedCardId = null;
            delete busyState[key];
        }
    }
    const now = Date.now();
    for (const [key, entry] of Object.entries(justAccepted)) {
        const replacedPending = entry && entry.card
            && Object.hasOwn(served, key) && served[key] !== entry.card.id;
        const replacedActive = entry && entry.grantRev !== undefined
            && Object.hasOwn(servedActive, key)
            && (servedActive[key].id !== (entry.grantId || "")
                || servedActive[key].rev !== (entry.grantRev || ""));
        if (!entry || typeof entry.at !== "number" || now - entry.at > ACCEPTED_TTL_MS
            || replacedPending || replacedActive) {
            delete justAccepted[key];
        }
    }
    for (const [key, entry] of Object.entries(alwaysChecked)) {
        if (!entry || !Object.hasOwn(served, key) || served[key] !== entry.id) delete alwaysChecked[key];
    }
}


async function refreshConsents(options) {
    const forced = Boolean(options && options.force);
    if (!forced && typeof document !== "undefined" && document.hidden === true) return;
    if (consentInFlight) {
        if (forced) consentRefreshQueued = true;
        return;
    }
    consentInFlight = true;
    const gen = consentPollGen;
    try {
        const response = await api.fetchApi("/dgxm/consents", {
            signal: AbortSignal.timeout(GET_TIMEOUT_MS),
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        if (gen !== consentPollGen) return;
        consentState = { payload: data, error: null };
        forgetStaleLabels(consentState.payload, true);
    } catch (error) {
        if (gen !== consentPollGen) return;
        // Keep the last good payload so a failed poll does not drop a card mid-read.
        consentState = { payload: consentState.payload, error: short(error) };
    } finally {
        consentInFlight = false;
        if (consentRefreshQueued) {
            consentRefreshQueued = false;
            refreshConsents({ force: true });
        }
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
    refreshConsents({ force: true });
    api.addEventListener("promptQueueing", onPromptQueueing);
    api.addEventListener("promptQueued", onPromptQueued);
    // Never cleared, like the panel's tab decoration: a user whose sidebar is
    // closed still gets the badge and the toast. Hidden tabs skip ticks and
    // refresh once when visible again.
    pollTimer = setInterval(refreshConsents, POLL_MS);
    if (!visibilityBound && typeof document !== "undefined" && typeof document.addEventListener === "function") {
        visibilityBound = true;
        document.addEventListener("visibilitychange", () => {
            if (!document.hidden) refreshConsents({ force: true });
        });
    }
}

app.registerExtension({
    name: "dgx_monarch.consent",
    setup() {
        startConsentPolling();
    },
});
