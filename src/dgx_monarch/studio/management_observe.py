"""Bounded diagnostics and reviewed identity-gate execution using fixed APIs."""
from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from typing import Any

from .. import diagnostic_session
from ..cli.gate_last import find_gate_report as _find_gate_report
from ..cli.gate_last import identity_gate, latest_entry, source_graph
from .contracts import StudioError, digest
from .management_config import absolute
from .submission_guard import referenced_uploads, upload_view
from .threads import blocking
from .workflows import compile_workflow

# Seams for a test's clock; production reads the real ones.
_clock = time.monotonic
_sleep = asyncio.sleep


def diagnostics_plan(parameters: dict[str, Any]) -> dict[str, Any]:
    diagnostic_session.Capture(**{key: parameters[key] for key in ("duration_s", "max_events", "max_bytes")})
    if parameters["output"]:
        diagnostic_session.validate_destination(absolute(parameters["output"]))
    return {"limits": {key: parameters[key] for key in ("duration_s", "max_events", "max_bytes")},
            "scope": "Existing telemetry only; no actor attach or ownership inference."}


async def diagnostics(client: Any, parameters: dict[str, Any], checkpoint: Callable[[dict], None]) -> tuple[str, dict]:
    capture = diagnostic_session.Capture(**{key: parameters[key] for key in ("duration_s", "max_events", "max_bytes")})
    slowest = 0.0
    try:
        while not capture.done:
            # The command line's tail rule: a fetch the time left cannot hold is not started,
            # so a healthy capture does not end on a lost race and read as partial.
            window = diagnostic_session.fetch_window(capture.remaining_s, slowest)
            if window is None:
                await _sleep(capture.remaining_s)
                continue
            started = _clock()
            try:
                async with asyncio.timeout(window):
                    capture.ingest(await client.request("GET", "/dgxm/telemetry"))
            except (StudioError, TimeoutError):
                capture.gap("fetch_failed")
            slowest = max(slowest, _clock() - started)
            if not capture.done:
                await _sleep(min(0.5, capture.remaining_s))
    except asyncio.CancelledError:
        capture.gap("interrupted")
        raise
    finally:
        checkpoint({"source": "diagnostic_session", "report": capture.report()})
    # The capture file is written off the event loop, so Studio keeps answering while it is.
    output = await blocking(capture.export, absolute(parameters["output"])) if parameters["output"] else None
    report = capture.report()
    return ("unknown" if report["capture"]["partial"] else "succeeded",
            {"source": "diagnostic_session", "report": report, "output": str(output) if output else None})


async def gate_plan(client: Any, parameters: dict[str, Any], uploads: frozenset[str] = frozenset()) -> dict[str, Any]:
    """Gate the prompt `dgxm gate --last` would gate: the last /history entry.

    ``uploads`` are the input files this companion stored; a last prompt that
    loaded one validates against them, as the job that rendered it did.
    """
    absolute(parameters["report_dir"])
    latest = latest_entry(await client.request("GET", "/history"))
    if latest is None:
        raise StudioError("gate_history", "Render a supported Monarch workflow before gating it.", 409)
    identity, entry = latest
    run_id = uuid.uuid4().hex
    try:
        original = source_graph(entry)
    except ValueError as exc:
        raise StudioError("gate_history", "The last prompt in history has no usable API graph.", 409) from exc
    try:
        built = identity_gate(original, run_id)
    except (TypeError, ValueError, OverflowError) as exc:
        raise StudioError("gate_sampler", "The latest sampler lacks gate inputs or has a seed or cfg the gate cannot use.", 409) from exc
    if built is None:
        raise StudioError("gate_sampler", "The last prompt has no supported Monarch sampler.", 409)
    target, prompt = built
    schema = await client.request("GET", "/object_info")
    prompt = compile_workflow(prompt, upload_view(schema, referenced_uploads(prompt, uploads)), {})
    return {"source_prompt_id": identity, "source_digest": digest(original), "prompt": prompt,
            "run_id": run_id, "schema_digest": digest(schema), "sampler_node": target,
            "scope": "Run the reviewed Identity Gate graph; retain its own prompt and report identities."}


async def _history_entry(client: Any, prompt_id: str) -> dict[str, Any] | None:
    """The driver's history entry of a prompt: empty while its queue holds the prompt, None when it does not know it."""
    for _ in range(2):  # A prompt can end between the two reads; the next history then has it.
        history = await client.history_prompt(prompt_id)
        if isinstance(history, dict) and isinstance(history.get(prompt_id), dict):
            return history[prompt_id]
        queue = await client.request("GET", "/queue")
        rows: list[Any] = [queue.get(key) if isinstance(queue, dict) else None for key in ("queue_running", "queue_pending")]
        if not all(isinstance(held, list) for held in rows):
            return {}
        if any(isinstance(row, list) and row[1:2] == [prompt_id] for held in rows for row in held):
            return {}
    return None


async def gate(client: Any, parameters: dict[str, Any], plan: dict[str, Any],
               checkpoint: Callable[[dict], None]) -> tuple[str, dict]:
    if digest(await client.request("GET", "/object_info")) != plan["schema_digest"]:
        raise StudioError("gate_schema", "Driver schema changed after review.", 409)
    receipt: dict[str, Any] = {"source": "identity_gate", "run_id": plan["run_id"],
                               "source_prompt_id": plan["source_prompt_id"], "phase": "submission_requested"}
    checkpoint(receipt)
    accepted = await client.request("POST", "/prompt", {"prompt": plan["prompt"]})
    if not isinstance(accepted, dict) or not isinstance(accepted.get("prompt_id"), str):
        return "unknown", receipt
    prompt_id = accepted["prompt_id"]
    receipt.update(prompt_id=prompt_id, phase="accepted")
    checkpoint(receipt)
    deadline = time.monotonic() + parameters["timeout_s"]
    while time.monotonic() < deadline:
        try:
            entry = await _history_entry(client, prompt_id)
        except StudioError as exc:
            if exc.code == "driver_not_running":
                # That driver is gone with its queue, and starting one waits for the lock this run holds.
                return "unknown", {**receipt, "phase": "driver_not_running", "recovery": "The driver ended while it "
                                   "held this prompt. Look for its report, then start the driver before retrying."}
            entry = {}  # A driver busy with the render can miss a poll. The render goes on, and so does the wait.
        if entry is None:
            return "unknown", {**receipt, "phase": "prompt_not_found", "recovery": "The driver answered that it does "
                               "not hold this prompt, as after a restart. Look for its report before retrying."}
        status = entry.get("status") or {}
        if status.get("completed") is True or status.get("status_str") in {"success", "error"}:
            report = await asyncio.to_thread(_find_gate_report, str(absolute(parameters["report_dir"])), plan["run_id"])
            receipt.update(phase="completed", backend_status=status, report=report)
            verdict = report.get("verdict") if isinstance(report, dict) else None
            return ("succeeded" if verdict == "PASS" and status.get("status_str") == "success" else
                    "failed" if verdict == "FAIL" else "unknown", receipt)
        await _sleep(min(3.0, max(0, deadline - time.monotonic())))
    return "unknown", {**receipt, "phase": "deadline", "recovery": "Inspect the retained prompt id before retrying."}
