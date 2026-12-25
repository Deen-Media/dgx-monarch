"""Exercise the real companion HTTP routes against mock_driver.py, never a GPU.

Usage: python http_smoke.py --companion http://127.0.0.1:18221 --token-file TOKEN_FILE
The companion must target the isolated mock driver and have no management access.
The script prints a JSON report whose check flags come from the companion's own
responses, and exits 1 when any check fails.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from mock_driver import WORKFLOW

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class _NoRedirectHandler(HTTPRedirectHandler):
    """Refuse every HTTP redirect so bearer credentials never leave the validated origin."""

    def _refuse(self, req, fp, code, msg, headers, newurl=None):
        target = newurl or (headers.get("Location") if headers is not None else None) or "<unknown>"
        raise RuntimeError(f"Refusing HTTP {code} redirect from {req.full_url} to {target}")

    redirect_request = _refuse
    http_error_301 = http_error_302 = http_error_303 = http_error_307 = http_error_308 = _refuse


def validate_origin(raw: str) -> str:
    """Validate a bare HTTP loopback origin with an explicit numeric port (no userinfo/path/query/fragment)."""
    if not isinstance(raw, str) or not raw or raw != raw.strip():
        raise ValueError("Companion origin must be a bare http://<loopback>:<port> URL")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError("Companion origin must not contain ASCII control characters")
    if "?" in raw or "#" in raw:
        raise ValueError("Companion origin must not include a query or fragment")
    parsed = urlsplit(raw)
    if parsed.scheme != "http":
        raise ValueError("Companion origin must use the http scheme")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Companion origin must not include userinfo")
    if parsed.path not in ("", "/"):
        raise ValueError("Companion origin must not include a path")
    if parsed.path == "/" or parsed.query or parsed.fragment:
        raise ValueError("Companion origin must be a bare origin without path, query, or fragment")
    host = parsed.hostname
    if not host:
        raise ValueError("Companion origin must specify a loopback host")
    is_loopback = host == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = False
    if not is_loopback:
        raise ValueError("This fixture is restricted to local loopback companions")
    # Extract the raw port segment explicitly so "+80", "", or trailing characters are rejected.
    host_part, sep, port_text = parsed.netloc.rpartition(":")
    if not sep or not host_part or not port_text.isascii() or not port_text.isdigit() or port_text.startswith("0"):
        raise ValueError("Companion origin must include an explicit numeric port")
    port = int(port_text)
    if not (1 <= port <= 65535) or parsed.port != port:
        raise ValueError("Companion origin port must be between 1 and 65535")
    if ":" in host:
        if host_part != f"[{host}]":
            raise ValueError("IPv6 loopback host must be bracketed")
        return f"http://[{host}]:{port}"
    if host_part.lower() != host.lower():
        raise ValueError("Malformed loopback host in companion origin")
    return f"http://{host}:{port}"


def require(condition: bool, message: str) -> None:
    """Refuse explicitly; unlike assert, this still runs under python -O."""
    if not condition:
        raise RuntimeError(message)


def field(value: Any, *path: str) -> Any:
    """The nested value at path, or None when any level is missing."""
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def checks(*, first: dict, replay: dict, reconciled: dict, summary: dict, detail: dict,
           image: bytes) -> dict[str, bool]:
    """Each evidence flag, computed from what the companion returned."""
    submission = field(detail, "submission") or {}
    job_id = first.get("id")
    return {
        "duplicate_submit_same_id": job_id is not None and replay.get("id") == job_id,
        "request_reconciled": job_id is not None and reconciled.get("id") == job_id,
        "summary_omits_workflow": summary.get("summary") is True and "workflow" not in (summary.get("submission") or {}),
        "immutable_workflow_preserved": submission.get("workflow") == WORKFLOW,
        "submitted_seed_preserved": field(submission, "prompt", "1", "inputs", "seed") == WORKFLOW["1"]["inputs"]["seed"],
        "artifact_is_png": image.startswith(PNG_SIGNATURE),
    }


def _make_opener():
    return build_opener(ProxyHandler({}), _NoRedirectHandler())


def run(origin: str, token: str, *, timeout: float = 15.0, opener=None) -> dict:
    clean_origin = validate_origin(origin)
    http_opener = _make_opener() if opener is None else opener

    def call(path: str, data=None, raw=False):
        request = Request(clean_origin + "/api/v1" + path,
                          data=None if data is None else json.dumps(data).encode(),
                          headers={"Authorization": "Bearer " + token,
                                   "X-DGXM-Schema": "1.0", "Content-Type": "application/json"})
        with http_opener.open(request, timeout=10) as response:
            status = response.status if hasattr(response, "status") else response.getcode()
            if status is not None and 300 <= int(status) < 400:
                raise RuntimeError(f"Refusing HTTP {status} redirect from {request.full_url}")
            payload = response.read()
            return payload if raw else json.loads(payload)

    capabilities = call("/capabilities")
    require(str(capabilities.get("schema_version", "")).split(".")[0] == "1", "Refusing an unsupported schema major")
    catalog = call("/catalog")
    require("StudioCPUFixture" in (catalog.get("object_info") or {}), "Refusing a non-fixture driver")
    require(not any(operation.get("available") and operation.get("requires_confirmation", True)
                    for operation in capabilities.get("operations", [])), "Refusing enabled management")
    inspection = call("/workflows/inspect", {"workflow": WORKFLOW})
    require(not inspection.get("errors"), f"Fixture workflow inspection failed: {inspection.get('errors')}")
    values = {binding["id"]: binding["value"] for binding in inspection["bindings"] if binding["resolved"]}
    preview = call("/jobs/preview", {"workflow": WORKFLOW, "values": values,
                                    "operation": "image", "seed_policy": "fixed",
                                    "styles": [], "lora_stack": [], "parent_artifact_ids": []})
    key = str(uuid.uuid4())
    submission = {"preview_id": preview["id"], "idempotency_key": key}
    first = call("/jobs", submission)
    replay = call("/jobs", submission)
    reconciled = call("/jobs/request/" + key)
    deadline = time.monotonic() + timeout
    while True:
        snapshot = call("/snapshot")
        job = next((row for row in snapshot.get("jobs", []) if row.get("id") == first.get("id")), None)
        require(job is not None, "The submitted fixture job is missing from the snapshot")
        if job["state"] == "succeeded":
            break
        require(job["state"] not in {"failed", "cancelled"}, f"Fixture job ended as {job['state']}")
        require(time.monotonic() < deadline, f"Fixture job did not reach succeeded within {timeout:g} seconds")
        time.sleep(.25)
    artifact = next((row for row in snapshot.get("artifacts", []) if row.get("job_id") == job["id"]), None)
    require(artifact is not None, "The succeeded fixture job has no artifact")
    image = call("/artifacts/" + artifact["id"] + "/file", raw=True)
    detail = call("/jobs/" + job["id"])
    results = checks(first=first, replay=replay, reconciled=reconciled, summary=job, detail=detail, image=image)
    return {"evidence": "synthetic CPU HTTP fixture; no inference or hardware acceptance",
            "job_state": detail.get("state"), **results, "passed": all(results.values()),
            "artifact_kind": artifact.get("kind"), "artifact_bytes": len(image)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--companion", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        origin = validate_origin(args.companion)
    except ValueError as exc:
        parser.error(str(exc))
    report = run(origin, args.token_file.read_text().strip())
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
