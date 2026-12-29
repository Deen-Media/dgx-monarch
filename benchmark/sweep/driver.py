"""Communicate with a live ComfyUI driver and classify its responses.

Refusals usually include a class tag. For untagged refusals, read identifying
prefixes from runtime raise sites and supplement them with UNTAGGED_LITERALS
for expressions the AST walk cannot resolve.
"""
from __future__ import annotations

import ast
import http.client
import json
import re
import time
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path, PurePosixPath

from .matrix import INIT_CLASS, REPO, refusal_label

# Untagged refusals that ride a bare ValueError or RuntimeError, or format
# their text from a table, so the raise-site walk cannot read them. Each names
# its site.
UNTAGGED_LITERALS = (
    "explicit topology preset ",  # nodes/render_validation.py _preset_label
    "resolved topology for preset ",  # the same guard under an auto preset
    "cfg-parallel got a model call of batch=",  # adapters/cfg_parallel.py
    "cross-rank latent identity FAILED:",  # render_validation.verify_cross_rank_signatures
    "automatic FSDP ",  # nodes/auto_gate.py _FSDP_DENIAL_REASONS, gate_identity
    "comfy_managed=on ",  # nodes/init.py, both residency conflicts
    # nodes/gate_ceremony.py and nodes/gate_session.py: the FSDP proof abort and
    # the incomplete-proof stop both raise through a runtime subscript or a
    # rebound name, so the AST walk below cannot see either literal.
    "FSDP clean-reload proof ",
)
# A worker refusal reaches /history inside monarch's ActorError, which prints
# the remote type name ahead of the clause every guard opens with.
FRAMING = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception): ")
UNTAGGED_TYPES = ("UnsupportedModelError", "StockLoadCapacityError", "FsdpGateProofError",
                  "PackedCfgParallelError", "PackedDataParallelError")
# A Worker refusal's own line in the message, by the type monarch prints ahead
# of it. A text that opens with a value, or that reaches its raise through a
# variable, has no opening the walk could read. The history's exception_type is
# not asked: a crash can carry a refusal's type there.
REFUSAL_LINE = re.compile(rf"^(?:[A-Za-z_][\w.]*\.)?(?:{'|'.join(UNTAGGED_TYPES)}): ")
MIN_PREFIX = 8  # a shorter literal is not a clause and could match a crash's text


class GraphRejected(RuntimeError):
    """The driver would not take the graph. Every cell on it fails the same."""


class SessionWedged(RuntimeError):
    """A timed-out prompt would not clear, so nothing after it is measurable."""


class OtherClientWork(SessionWedged):
    """The queue holds work the sweep did not queue, so the next leg would wait behind it.

    It ends the session as a wedge does, but the rig is sound: the remedy is
    to let that work finish and resume, never the driver restart a wedge asks
    for, which would kill the very work the drain spared.
    """


OTHER_WORK = "another client's work is still queued"
# How long a runner that is being stopped waits for its own prompt to leave the queue.
INTERRUPT_DRAIN_S = 120.0
_CONSENT_ERR_BODY_LIMIT = 4096
_CONSENT_ERR_DETAIL_LIMIT = 300
_CONTROL_RE = re.compile(r"(?:\x1b\[[0-9;?]*[ -/]*[@-~]|[\x00-\x1f\x7f-\x9f\u2028\u2029])+")


# The driver is one of the sweep's own machines, so no proxy stands before it. urlopen would
# send even a loopback address to the proxy http_proxy names, and the proxy's answer, or its
# refusal, would then read as the driver's.
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def _answer(request: urllib.request.Request | str, timeout: float) -> dict:
    """The driver's JSON answer. An answer urllib cannot read, such as a body cut short or a
    malformed status line, raises ConnectionError like any other transport fault: urllib
    raises http.client's IncompleteRead and BadStatusLine as they are, and neither is an
    OSError, which is what every caller here catches."""
    try:
        with _open(request, timeout=timeout) as resp:
            return json.loads(resp.read().decode() or "{}")
    except http.client.HTTPException as exc:
        raise ConnectionError(f"{type(exc).__name__}: {exc}") from exc


def post(url: str, body: dict, headers: dict | None = None, timeout: float = 120.0) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    request.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    return _answer(request, timeout)


def get(url: str, timeout: float = 60.0) -> dict:
    return _answer(url, timeout)


def address(driver: str, route: str) -> str:
    """Where the driver takes ``route``: under ``/api``, as ComfyUI wants each of its routes and the pack's called."""
    from dgx_monarch.cli.loopback_http import api_path

    return driver + api_path(route)


def action_headers(driver: str, action: str) -> dict:
    return {"X-DGXM-Action": action, "Content-Type": "application/json", "Origin": driver}


@lru_cache(maxsize=1)
def untagged_prefixes(repo: Path = REPO) -> tuple[str, ...]:
    """The untagged refusal openings a text can be known by: UNTAGGED_LITERALS plus the raise sites.

    A hand-copied list alone misses every guard added after it, so this also
    walks the raises of the refusal-shaped exception types: a raise whose
    argument is not ``refusal(...)`` carries no class tag, and its leading
    literal is what its message gives. A raise with no leading literal is not
    here; ``REFUSAL_LINE`` knows it by its type.
    """
    found = set(UNTAGGED_LITERALS)
    for path in sorted((repo / "src" / "dgx_monarch").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Raise) or not isinstance(node.exc, ast.Call):
                continue
            name = getattr(node.exc.func, "id", getattr(node.exc.func, "attr", ""))
            arg = node.exc.args[0] if node.exc.args else None
            if name not in UNTAGGED_TYPES or (
                    isinstance(arg, ast.Call) and getattr(arg.func, "id", "") == "refusal"):
                continue
            if isinstance(arg, ast.JoinedStr):
                arg = arg.values[0] if arg.values else None
            if isinstance(arg, ast.Constant) and len(str(arg.value)) >= MIN_PREFIX:
                found.add(str(arg.value))
    return tuple(sorted(found))


def error_text(entry: dict, key: str = "exception_message") -> str:
    """One field of every status message, joined. The class rides the message;
    the exception type is secondary evidence and keeps its own field."""
    payloads = [message[1] if isinstance(message, list) and len(message) > 1 else message
                for message in ((entry or {}).get("status") or {}).get("messages") or []]
    return "\n".join(str(payload[key]) for payload in payloads
                     if isinstance(payload, dict) and payload.get(key))


def cached_nodes(entry: dict) -> list[str]:
    """Node ids ComfyUI served out of its execution cache for this prompt.

    The history carries one ``execution_cached`` message per prompt naming the
    nodes it did not run; a warm leg whose seeded node is among them measured
    the cache, not a render.
    """
    found: list[str] = []
    for message in ((entry or {}).get("status") or {}).get("messages") or []:
        if not (isinstance(message, list) and len(message) > 1 and message[0] == "execution_cached"):
            continue
        payload = message[1]
        nodes = payload.get("nodes") if isinstance(payload, dict) else None
        found.extend(str(node) for node in (nodes or []))
    return sorted(set(found))


def waiver_run_ids(entry: dict) -> list[str]:
    """Class-K dispatch ids published by sampler UI for this prompt only.

    The gate ledger's ``run_id`` names a render dispatch, while the sweep only
    receives Comfy's prompt id.  Sampler UI is retained in that exact prompt's
    history, making this a narrow ledger-to-render join.  Invalid UI data is
    ignored rather than becoming provenance.
    """
    found: set[str] = set()
    outputs = (entry or {}).get("outputs") or {}
    if not isinstance(outputs, dict):
        return []
    for output in outputs.values():
        if not isinstance(output, dict):
            continue
        runs = output.get("dgxm_waiver_runs")
        if not isinstance(runs, list):
            continue
        for run_id in runs:
            if isinstance(run_id, str) and run_id:
                found.add(run_id)
    return sorted(found)


def _clauses(text: str) -> list[str]:
    """Every message line, and the same line with its remote framing removed."""
    out = []
    for raw in text.splitlines():
        line = raw.lstrip()
        out.append(line)
        if (bare := FRAMING.sub("", line, count=1)) != line:
            out.append(bare)
    return out


def classify_history(entry: dict | None, timed_out: bool = False) -> tuple[str, str]:
    """Outcome and message for one /history entry."""
    if timed_out:
        return "timeout", ""
    status = (entry or {}).get("status") or {}
    if status.get("status_str") == "error":
        text = error_text(entry or {})
        label = refusal_label(text)
        if label:
            return label, text
        prefixes = untagged_prefixes()
        if any(clause.startswith(prefix)
               for clause in _clauses(text) for prefix in prefixes):
            return "refuse:untyped", text
        if any(REFUSAL_LINE.match(clause) for clause in _clauses(text)):
            return "refuse:untyped", text
        return "crash", text
    if status.get("completed") is True:
        return "render", ""
    return "incomplete", json.dumps(status)[:400]


def clear_graph(driver: str, mode: str, comfy_managed: str = "off") -> dict:
    """A ClearVRAM hard graph built from the Init node's own defaults.

    It carries the outgoing cell's comfy_managed: the worker latches that
    setting for its process lifetime, so an Init that contradicts the live
    fleet would refuse instead of clearing.
    """
    inputs = {"topology": "auto"}
    try:
        info = get(address(driver, f"/object_info/{INIT_CLASS}"))[INIT_CLASS]
        for name, spec in (info["input"].get("required") or {}).items():
            if len(spec) > 1 and isinstance(spec[1], dict) and spec[1].get("default") is not None:
                inputs[name] = spec[1]["default"]
    except (OSError, KeyError, ValueError):
        pass
    inputs.update({"mode": mode, "comfy_managed": comfy_managed})
    return {"1": {"class_type": INIT_CLASS, "inputs": inputs},
            "2": {"class_type": "DGXMonarchClearVRAM",
                  "inputs": {"mesh": ["1", 0], "level": "hard", "include_driver": True}}}


def recycle(driver: str, attempts: int = 3) -> str:
    """Replace the worker fleet. The 429 is retried: a recycle that never runs
    leaves the old process and its latched bootstrap, so a rate limit that
    outlasts every retry ends the session instead of letting the next cell run
    on the old fleet.

    Every other failure is the answer, as a string, so each caller (the session
    open and close and every reset) records it: an HTTP status, a transport
    error, or a response it cannot read (a body that is not JSON, or one cut
    short), which is not "ok" either."""
    for attempt in range(attempts):
        try:
            post(address(driver, "/dgxm/recycle"), {}, action_headers(driver, "recycle"), timeout=300)
            return "ok"
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                return f"http {exc.code}"
            if attempt + 1 < attempts:
                time.sleep(float(exc.headers.get("Retry-After") or 2))
        except (OSError, ValueError, http.client.HTTPException) as exc:
            return f"{type(exc).__name__}: {exc}"
    raise SessionWedged(f"the recycle stayed rate limited over {attempts} attempts, so the "
                        "next cell would run on the old fleet and its latched bootstrap")


def _conflict_detail(exc: urllib.error.HTTPError) -> str:
    """Return bounded sanitized JSON ``detail`` from an HTTP 409, else the HTTP reason."""
    fallback = f"http {exc.code}: {exc.reason}"
    if exc.code != 409 or getattr(exc, "fp", None) is None:
        return fallback
    try:
        raw = exc.read(_CONSENT_ERR_BODY_LIMIT + 1)
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        return fallback
    finally:
        try:
            exc.close()
        except (OSError, AttributeError):
            pass
    if not isinstance(raw, bytes | bytearray) or not raw or len(raw) > _CONSENT_ERR_BODY_LIMIT:
        return fallback
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return fallback
    if not isinstance(payload, dict) or not isinstance(payload.get("detail"), str):
        return fallback
    clean = " ".join(_CONTROL_RE.sub(" ", payload["detail"]).split())
    if not clean:
        return fallback
    if len(clean) > _CONSENT_ERR_DETAIL_LIMIT:
        clean = clean[: _CONSENT_ERR_DETAIL_LIMIT - 3].rstrip() + "..."
    return f"http {exc.code}: {clean}"


def _consent_action(driver: str, body: dict) -> dict:
    """POST one consent action, retrying once after Retry-After when rate limited."""
    for attempt in (0, 1):
        try:
            return {"ok": True, "response": post(address(driver, "/dgxm/consent"), body,
                                                 action_headers(driver, "consent"), timeout=60)}
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt == 0:
                time.sleep(float(exc.headers.get("Retry-After") or 2))
                continue
            return {"ok": False, "detail": _conflict_detail(exc)}
        except (OSError, ValueError) as exc:
            return {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    return {"ok": False, "detail": "the consent POST was still rate limited after one retry"}


def _relative_name(name: object) -> str:
    """A checkpoint's name relative to its model folder, in forward slashes."""
    return str(PurePosixPath(str(name or "").replace("\\", "/").lstrip("/")))


def _cell_checkpoints(cell: dict) -> set[str]:
    return {_relative_name(name) for name in (cell.get("unets") or {}).values()} - {"", "."}


def card_names_cell(row: dict, cell: dict) -> bool:
    """Whether a pending card names a checkpoint this cell loads.

    A card names the ``artifact`` its refusal names: the checkpoint as the
    graph named it, folder included, or its file name alone when the refusal
    named none. (It names the prompt that raised it too: ``card_names_prompt``.) Another tab, Studio or a script on the same
    driver raises cards for its own checkpoints, and accepting one writes a
    waiver nobody chose. So the whole relative name must match: the same file
    name in another folder is another checkpoint, and a card naming only the
    file name of a checkpoint this cell loads from a folder could have come
    from any folder's copy, so it is not taken (``file_name_only``).
    """
    return _relative_name(row.get("artifact")) in _cell_checkpoints(cell)


def file_name_only(row: dict, cell: dict) -> bool:
    """A card that names only the file name of a checkpoint this cell loads from a folder."""
    artifact = _relative_name(row.get("artifact"))
    return "/" not in artifact and any(
        "/" in name and PurePosixPath(name).name == artifact for name in _cell_checkpoints(cell))


NO_PROMPT = ("this leg has no prompt id, so no pending card can be known to be the one it "
             "raised; none was taken")


def card_names_prompt(row: dict, prompt_id: str) -> bool:
    """Whether a pending card names this prompt as the one that raised it.

    The driver stamps each card with the prompt that raised it (``prompt_id``).
    A card that names another prompt is another client's. A card that names
    none (a driver build that does not stamp its cards, or a card raised while
    no prompt ran) has no owner the sweep can know, so it is not the sweep's
    to grant or to dismiss either.
    """
    return bool(prompt_id) and row.get("prompt_id") == prompt_id


def grant_pending_consent(driver: str, cell: dict, *, prompt_id: str) -> dict:
    """Accept the card this cell's guard raised, by its key and its pending id.

    A row names its guard in ``kind``; ``key`` is an opaque memo hash that
    matches nothing. A stale card from an earlier waiver, or a card for
    another client's checkpoint (``card_names_cell``) or for another prompt
    than the refused leg's own (``card_names_prompt``), must not be granted
    in its place, so an unmatched or ambiguous list is a finding rather than a
    guess, and a rate-limited POST is retried once after Retry-After. The
    accept names the prompt too, so a driver that checks it refuses when the
    card has passed to a later prompt between this read and the POST.
    """
    from dgx_monarch.refusal import GUARDS

    if not isinstance(prompt_id, str) or not prompt_id.strip():
        return {"granted": False, "detail": NO_PROMPT}
    try:
        pending = get(address(driver, "/dgxm/consents")).get("pending") or []
    except (OSError, ValueError) as exc:
        return {"granted": False, "detail": f"{type(exc).__name__}: {exc}"}
    kinds = {GUARDS[guard].consent_kind for guard in cell["waiver_guards"] if guard in GUARDS}
    for_cell = [row for row in pending
                if str(row.get("kind", "")) in kinds and card_names_cell(row, cell)]
    cards = [row for row in for_cell if card_names_prompt(row, prompt_id)]
    if len(cards) != 1:
        guessed = sum(1 for row in pending
                      if str(row.get("kind", "")) in kinds and file_name_only(row, cell))
        others = len(for_cell) - len(cards)
        return {"granted": False, "pending": len(pending),
                "detail": f"{len(cards)} of {len(pending)} pending cards carry "
                          f"{sorted(kinds)} for this cell's checkpoint and this leg's "
                          "prompt; the grant needs exactly one"
                          + (f" ({others} card(s) for this checkpoint name another prompt "
                             "or none, so none was taken)" if others else "")
                          + (f" ({guessed} card(s) name only the file name of a checkpoint "
                             "this cell loads from a folder, which any folder's copy "
                             "could have raised, so none was taken)" if guessed else "")}
    body = {"action": "accept", "key": cards[0].get("key"), "id": cards[0].get("id"),
            "prompt_id": prompt_id}
    sent = _consent_action(driver, body)
    if not sent["ok"]:
        return {"granted": False, "detail": sent["detail"]}
    return {"granted": True, "key": body["key"], "response": sent["response"]}


def dismiss_pending_consent(driver: str, cell: dict, refusal_class: str = "K", *,
                            prompt_id: str) -> dict:
    """Dismiss the pending cards of this refusal class that this leg's prompt raised; a
    dismissal writes no consent.

    The runner calls this after a leg refuses class K and the cell grants
    nothing more: a cold leg on a cell whose label carries no waiver, or a
    waived leg that still refuses. The card that refusal raised stays pending
    for half an hour (consent_pending.PENDING_TTL_S) and would sit in the
    driver's panel as a question nobody will answer. Only a card for this
    cell's checkpoint that names this leg's prompt is dismissed
    (``card_names_cell``, ``card_names_prompt``): a card for another
    checkpoint, for another prompt or for none belongs to another client of
    the driver, or has no owner the sweep can know, and a grant already live
    is not a card. All of those stay. A card left by an earlier prompt cannot
    make a later grant ambiguous, because the grant reads its own prompt's
    card only.
    """
    if not isinstance(prompt_id, str) or not prompt_id.strip():
        return {"dismissed": [], "detail": NO_PROMPT}
    try:
        pending = get(address(driver, "/dgxm/consents")).get("pending") or []
    except (OSError, ValueError) as exc:
        return {"dismissed": [], "detail": f"{type(exc).__name__}: {exc}"}
    dismissed, failed = [], []
    for row in pending:
        if (str(row.get("class", "")) != refusal_class
                or not card_names_cell(row, cell)
                or not card_names_prompt(row, prompt_id)):
            continue
        sent = _consent_action(driver, {"action": "dismiss", "key": row.get("key"),
                                        "id": row.get("id"), "prompt_id": prompt_id})
        if not sent["ok"]:
            failed.append(f"{row.get('kind')}: {sent['detail']}")
        elif isinstance(sent["response"], dict) and sent["response"].get("dismissed") is True:
            dismissed.append(str(row.get("kind", "")))
        else:
            # The route answers 200 with "dismissed": false when the card was gone or
            # taken by the time it looked; only the route's own yes is a dismissal.
            failed.append(f"{row.get('kind')}: the driver answered {sent['response']!r} and dismissed nothing")
    return {"dismissed": dismissed, **({"failed": failed} if failed else {})}


def queue_and_wait(driver: str, graph: dict, client_id: str,
                   timeout_s: float) -> tuple[float, dict | None, str, str]:
    """(wall, entry, state, prompt_id). state is empty when the prompt settled,
    "timeout", or a poll transport error. Under either the prompt may still be
    running, so the caller drains it. A submit whose response is lost is
    different: without a prompt id the runner cannot safely drain it, so it
    wedges the session rather than let the next cell inherit an unknown queue.

    ``timeout_s`` is one absolute deadline for this prompt, and run_cell passes
    the same value to each leg. Every submit and history request receives only
    the time still available, so the leg timeout (--timeout-s, or the config's
    image_timeout_s or video_timeout_s) also sets the HTTP deadline, not the
    120 s and 60 s defaults of post and get.

    A runner stopped during the wait (KeyboardInterrupt) cancels its prompt
    first, since nothing else will: left alone it holds the driver, and the
    next session waits behind it. The error raised again names the prompt and
    what the drain answered.
    """
    started = time.perf_counter()
    deadline = started + timeout_s

    def remaining() -> float:
        return deadline - time.perf_counter()

    submit_timeout = remaining()
    if submit_timeout <= 0:
        return 0.0, None, "timeout", ""
    try:
        response = post(address(driver, "/prompt"), {"prompt": graph, "client_id": client_id},
                        timeout=submit_timeout)
        if not isinstance(response, dict):
            raise ValueError("the driver returned a non-object prompt response")
        prompt_id = response["prompt_id"]
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise ValueError("the driver returned no usable prompt_id")
    except urllib.error.HTTPError:
        # An HTTP response is a definite driver answer; retain run_leg's 400
        # graph-rejection handling and its visible status detail.
        raise
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SessionWedged(
            "the prompt submission outcome is unknown "
            f"({type(exc).__name__}: {exc}); refusing to queue another cell") from exc
    try:
        while True:
            poll_timeout = remaining()
            if poll_timeout <= 0:
                return time.perf_counter() - started, None, "timeout", prompt_id
            try:
                entry = get(address(driver, f"/history/{prompt_id}"), timeout=poll_timeout).get(prompt_id)
            except (OSError, ValueError) as exc:
                return (time.perf_counter() - started, None,
                        f"poll transport {type(exc).__name__}: {exc}", prompt_id)
            status = (entry or {}).get("status") or {}
            if status.get("status_str") == "error" or status.get("completed") is True:
                return time.perf_counter() - started, entry, "", prompt_id
            if remaining() <= 0:
                return time.perf_counter() - started, entry, "timeout", prompt_id
            time.sleep(max(0.0, min(2.0, remaining())))
    except KeyboardInterrupt as stop:
        answer = drain(driver, prompt_id, INTERRUPT_DRAIN_S)
        raise KeyboardInterrupt(f"stopped by a signal; prompt {prompt_id}: {answer}") from stop


def _still_queued(driver: str, bounded_s: float, own_client: str = "") -> list[str]:
    """Poll the queue until it is empty or the bound passes; what it still holds.

    With ``own_client`` the prompts that client queued do not count, and work
    one read found stands until a later read says otherwise, so a read that
    fails after it only costs that poll. Where no read has found work yet, a
    failed one is asked once more, two seconds later and whatever the bound,
    before the failure is raised. The deadline is on the monotonic clock:
    a wall clock stepped by NTP mid-wait would end it early or stretch it. Both
    the HTTP request timeout and the retry pause clamp to the remaining budget,
    and no other request is sent once the bound has expired.
    """
    deadline = time.monotonic() + bounded_s
    queued: list[str] = []
    first, retried = True, False
    while True:
        remaining = bounded_s if first else deadline - time.monotonic()
        if not first and remaining <= 0:
            return queued
        timeout = min(60.0, remaining) if bounded_s > 0 else 60.0
        try:
            queued = _queued_ids(get(address(driver, "/queue"), timeout=timeout), own_client)
        except (OSError, ValueError):
            if not own_client or (retried and not queued):
                raise
            if not queued:
                retried = True
                time.sleep(2)
                continue
        first = False
        if not queued:
            return queued
        left = deadline - time.monotonic()
        if left <= 0:
            return queued
        time.sleep(min(5.0, left))


def idle(driver: str, bounded_s: float) -> bool:
    return not _still_queued(driver, bounded_s)


def _queued_ids(queue: dict, own_client: str = "") -> list[str]:
    """Every prompt id the queue holds, running first, without ``own_client``'s prompts.

    A row is (number, prompt_id, graph, extra data, ...). ComfyUI keeps the client
    id a prompt came with in the extra data; a row that names no client is not
    ``own_client``'s. A row without an id still counts, as work the queue holds."""
    rows = [row for key in ("queue_running", "queue_pending") for row in queue.get(key) or []]
    return [str(row[1]) if isinstance(row, list | tuple) and len(row) > 1 else "?"
            for row in rows if not (
                own_client and isinstance(row, list | tuple) and len(row) > 3
                and isinstance(row[3], dict) and row[3].get("client_id") == own_client)]


def other_work(count: int) -> str:
    """drain's answer when work the sweep did not queue is still on the driver."""
    return (f"{OTHER_WORK} ({count} prompt(s)); the sweep needs "
            "the driver to itself, so let that work finish, then resume")


def others_queued(driver: str, client_id: str, bounded_s: float = 0.0) -> str:
    """``other_work``'s line when the queue holds a prompt this client did not queue, else "".

    Asked before the runner replaces the fleet, since that work would lose it.
    ``bounded_s`` gives the work that long to finish. The sweep's own prompt may
    still be there after a signal, so it is told apart by its client id. One lost
    read is asked again. A queue that cannot be read twice in a row answers "":
    the driver is then most likely gone, and the caller goes on to its next
    request, which says so, instead of waiting here.
    """
    try:
        others = _still_queued(driver, bounded_s, client_id)
    except (OSError, ValueError):
        return ""
    return other_work(len(others)) if others else ""


def drain(driver: str, prompt_id: str, bounded_s: float = 600.0) -> str:
    """Stop this sweep's timed-out prompt and wait for the queue to settle.

    Without this the prompt keeps running, every later cell queues behind it,
    and one timeout records thousands of phantom ones. Only the sweep's own
    prompt is touched: it leaves the pending queue by its id, then is
    interrupted by its id if it runs (ComfyUI interrupts a named prompt only
    while it runs), so work another tab, Studio or a script queued stays. The
    answer is "drained" once the queue is empty, "still busy" while the
    sweep's prompt has not left it at the bound, and ``other_work`` when only
    work the sweep did not queue is left: the next leg would wait behind it,
    so the session ends on that answer too (run.queue_wedge) and the record
    re-runs on resume.
    """
    if not isinstance(prompt_id, str) or not prompt_id.strip():
        return "no prompt id"
    try:
        post(address(driver, "/queue"), {"delete": [prompt_id]}, timeout=60)
        post(address(driver, "/interrupt"), {"prompt_id": prompt_id}, timeout=60)
        if not (queued := _still_queued(driver, bounded_s)):
            return "drained"
        return "still busy" if prompt_id in queued else other_work(len(queued))
    except (OSError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}"


def free_cache(driver: str, bounded_s: float = 120.0) -> str:
    """Reset the execution cache, which also unloads every model.

    comfy reads the unload flag as ``flags.get("unload_models", free_memory)``
    (ComfyUI main.py), so the reset always unloads too, and a false
    unload_models cannot turn that off because server.py sets that flag only
    when it is true. The next leg therefore loads cold, so the runner never
    calls this before the warm leg, whose moved seed misses the cache instead.
    The flag is read at the end of a loop turn, hence the wait. The sweep has
    nothing queued while it resets, so what the queue still holds at the bound
    is another client's work, named as the drain names it (``other_work``),
    never as a fault of the rig. The answer is "idle", that line or the
    transport error; run_cell ends the session on anything but "idle"
    (run.cache_wedge).
    """
    try:
        post(address(driver, "/free"), {"free_memory": True}, timeout=60)
        if queued := _still_queued(driver, bounded_s):
            return other_work(len(queued))
        time.sleep(2)  # one worker turn past idle
        return "idle"
    except (OSError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}"
