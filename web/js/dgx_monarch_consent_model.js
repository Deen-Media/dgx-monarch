// Pure consent-panel model shared by the sidebar and Node.js tests.
// Keep display decisions here so tests/test_consent_panel_model.py covers them.
// No ComfyUI or DOM imports: this module must load in Node.js and the browser.
//
// The server supplies card content and actions; this model selects and orders
// rows. New consent kinds require no client-side copy.

export const ACCEPTED_TTL_MS = 15000;

function plainObject(value) {
    return value && typeof value === "object" && !Array.isArray(value) ? value : {};
}

function own(object, key) {
    return Object.hasOwn(object, key) ? object[key] : undefined;
}

// consent_store.list_active says why each active row shows its context;
// Keep row-level Revoke consistent with docs/TROUBLESHOOTING.md #55.
function contextLabel(value) {
    return Object.entries(plainObject(value))
        .filter(([, v]) => typeof v === "string" && v)
        .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
        .map(([k, v]) => `${k} ${v}`)
        .join(", ");
}

export function cardIsRenderable(card) {
    return Boolean(card && typeof card === "object"
        && typeof card.key === "string" && card.key.length > 0
        && typeof card.id === "string" && card.id.length > 0
        && card.primary && typeof card.primary === "object"
        && typeof card.primary.label === "string");
}

// The keys the driver serves a card or an active grant for.
export function servedKeys(payload) {
    const { pending, active } = plainObject(payload);
    return new Set([pending, active].filter(Array.isArray).flat().map((row) => plainObject(row).key));
}

// state: { payload: <GET /dgxm/consents body>|null, error: string|null }
// ui:    { justAccepted: {key: {card, at, message, queued}}, busy: {key: {busy, label, error, notice}},
//          now: epoch ms, acceptedTtlMs }
export function consentPanelModel(state = {}, ui = {}) {
    const payload = plainObject(state.payload);
    const justAccepted = plainObject(ui.justAccepted);
    const busy = plainObject(ui.busy);
    const now = typeof ui.now === "number" && Number.isFinite(ui.now) ? ui.now : 0;
    const ttl = typeof ui.acceptedTtlMs === "number" && Number.isFinite(ui.acceptedTtlMs)
        ? ui.acceptedTtlMs
        : ACCEPTED_TTL_MS;

    // Accepted rows are local UI state, not server state: they must survive the
    // poll that drops the pending entry, or the user's confirmation is wiped
    // before it can be read.
    const acceptedByKey = new Map();
    for (const [key, entry] of Object.entries(justAccepted)) {
        const record = plainObject(entry);
        const at = typeof record.at === "number" && Number.isFinite(record.at) ? record.at : 0;
        if (now - at > ttl) continue;
        acceptedByKey.set(key, {
            type: "accepted",
            key,
            at,
            card: plainObject(record.card),
            message: typeof record.message === "string" && record.message
                ? record.message
                : "Allowed.",
            queued: record.queued === true,
        });
    }

    const cards = [];
    let malformedPending = 0;
    for (const card of Array.isArray(payload.pending) ? payload.pending : []) {
        if (!cardIsRenderable(card)) {
            malformedPending += 1;
            continue;
        }
        const done = acceptedByKey.get(card.key);
        if (done) {
            // The same id is the card just accepted, served by a poll that
            // raced the accept: hide it. A new id means the driver asked again
            // after the grant went away, so the card shows and the stale
            // "Allowed" row goes.
            if (done.card.id === card.id) continue;
            acceptedByKey.delete(card.key);
        }
        const local = plainObject(own(busy, card.key));
        cards.push({
            type: "card",
            key: card.key,
            card,
            busy: Boolean(local.busy),
            label: typeof local.label === "string" && local.label ? local.label : null,
            // The error stays out of the label: the button says what it does,
            // and the line under it says what went wrong and how to fix it.
            error: typeof local.error === "string" && local.error ? local.error : null,
            notice: typeof local.notice === "string" && local.notice ? local.notice : null,
        });
    }

    const accepted = Array.from(acceptedByKey.values());
    accepted.sort((a, b) => b.at - a.at);
    // The driver refused an accept and withdrew its card: the reason stands
    // where the card was. Toggle keys start with "#" and show theirs in place.
    const served = servedKeys(payload);
    const refused = Object.entries(busy)
        .map(([key, local]) => ({ type: "refused", key, detail: plainObject(local).error }))
        .filter((row) => !row.key.startsWith("#") && !served.has(row.key)
            && typeof row.detail === "string" && row.detail);
    const rows = accepted.concat(refused, cards);
    if (malformedPending > 0) {
        rows.push({
            type: "malformed",
            detail: `${malformedPending} malformed consent card${malformedPending > 1 ? "s" : ""} omitted`,
        });
    }
    if (state.error) rows.push({ type: "error", detail: String(state.error) });
    if (!rows.length) rows.push({ type: "empty" });

    // Stale rows (a file they name no longer matches the grant) sort last: they are
    // history, and the fresh authorizations are what a user revokes.
    const active = (Array.isArray(payload.active) ? payload.active : [])
        .filter((row) => row && typeof row === "object"
            && typeof row.key === "string" && row.key.length > 0)
        .map((row) => ({
            key: row.key,
            id: typeof row.id === "string" ? row.id : "",
            grantRevision: typeof row.grant_revision === "string" ? row.grant_revision : "",
            kind: typeof row.kind === "string" ? row.kind : "consent",
            // The consent route adds `style` to active rows but falls back to
            // capacity for a kind it does not know, so a class K row is an
            // accuracy waiver either way.
            style: row.style === "accuracy" || row.class === "K" ? "accuracy" : "capacity",
            artifact: typeof row.artifact === "string" ? row.artifact : "",
            context: contextLabel(row.context),
            grantedAt: typeof row.granted_at === "string" ? row.granted_at : "",
            // The server sends `consent_source`. No driver sends `granted_by`;
            // only the Node.js check's fixtures use it. With neither, the row
            // shows nothing there rather than "undefined".
            grantedBy: typeof row.granted_by === "string"
                ? row.granted_by
                : (typeof row.consent_source === "string" ? row.consent_source : ""),
            stale: Boolean(row.stale),
            busy: Boolean(plainObject(own(busy, row.key)).busy),
        }));
    active.sort((a, b) => Number(a.stale) - Number(b.stale));
    // A revoke's notice outlives the row the revoke removed, so it is listed on
    // its own while no card or grant under that key is served. Toggle keys start
    // with "#" and show their notices under their own boxes.
    const listed = new Set([...cards.map((row) => row.key), ...active.map((row) => row.key)]);
    const notices = Object.entries(busy)
        .map(([key, local]) => ({ key, text: plainObject(local).notice }))
        .filter((note) => !note.key.startsWith("#") && !listed.has(note.key)
            && typeof note.text === "string" && note.text);

    const memoProblem = typeof payload.memo_problem === "string" && payload.memo_problem
        ? payload.memo_problem
        : null;

    return {
        rows,
        badge: cards.length,
        malformedPending,
        active,
        activeCount: active.length,
        notices,
        memoProblem,
        storedStateUnknown: Boolean(memoProblem),
        // Live accuracy waivers; renderZones in dgx_monarch_consent.js says why
        // they open the section.
        accuracyActive: active.filter((row) => row.style === "accuracy" && !row.stale).length,
        autoRescue: Boolean(payload.auto_rescue) || Boolean(payload.auto_rescue_env),
        // DGXM_AUTO_RESCUE (the headless setting) wins over the stored toggle,
        // so the checkbox shows the effective state and says who set it.
        autoRescueEnv: Boolean(payload.auto_rescue_env),
        autoRescueBusy: Boolean(plainObject(own(busy, "#auto_rescue")).busy),
        // Always clear and retry, with DGXM_ALLOW_CLEAR_RETRY as its headless form.
        autoClear: Boolean(payload.auto_clear) || Boolean(payload.auto_clear_env),
        autoClearEnv: Boolean(payload.auto_clear_env),
        autoClearBusy: Boolean(plainObject(own(busy, "#auto_clear")).busy),
        hasPayload: Boolean(state.payload),
    };
}

function localText(busy, key) {
    const state = plainObject(own(busy, key));
    return [typeof state.label === "string" ? state.label : "",
        typeof state.error === "string" ? state.error : "",
        typeof state.notice === "string" ? state.notice : ""];
}

// What the panel draws for a model, as one string. Each row's click handlers
// capture the server's ids, so a card or grant replaced under the same key and
// count must change this: the whole server card, every mapped active field and
// the local labels go in. `seen_at`, `numbers` and `detail` change only when
// the driver raises a card again, which bumps `occurrences` as well, so an
// idle poll leaves it unchanged and the live buttons keep their nodes.
export function consentSignature(model, busy = {}) {
    const state = plainObject(model);
    const local = plainObject(busy);
    const rows = Array.isArray(state.rows) ? state.rows : [];
    const active = Array.isArray(state.active) ? state.active : [];
    return JSON.stringify([
        rows.map((row) => [row.type, row.key || "", row.detail || "", row.label || "",
            row.error || "", row.notice || "", row.busy ? 1 : 0, row.message || "", row.queued ? 1 : 0,
            row.card || null]),
        active.map((row) => [row, ...localText(local, row.key)]),
        Array.isArray(state.notices) ? state.notices : [],
        typeof state.memoProblem === "string" ? state.memoProblem : "",
        state.autoRescue, state.autoRescueBusy, state.autoRescueEnv,
        ...localText(local, "#auto_rescue"),
        state.autoClear, state.autoClearBusy, state.autoClearEnv,
        ...localText(local, "#auto_clear"),
        Boolean(state.hasPayload),
    ]);
}
