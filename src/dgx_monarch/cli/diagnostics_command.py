"""Read-only bounded capture of the driver's existing telemetry endpoint."""
from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
import time
from typing import Any
from urllib.parse import unquote, urlsplit

from .. import diagnostic_session
from . import loopback_http

_MAX_RESPONSE_BYTES = 2_097_152
_LATE = "diagnostics fetch exceeded its deadline"
_MAX_INFLIGHT_RESOLVES = 4
_RESOLVER_CONDITION = threading.Condition()


class _ResolveLookup:
    def __init__(self, key: tuple[str, int]) -> None:
        self.key = key
        self.done = threading.Event()
        self.result: list[Any] | None = None
        self.error: BaseException | None = None


_INFLIGHT_RESOLVES: dict[tuple[str, int], _ResolveLookup] = {}


def _run_resolve(lookup: _ResolveLookup, host: str, port: int) -> None:
    try:
        lookup.result = list(socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM))
    except BaseException as exc:
        lookup.error = exc
    finally:
        with _RESOLVER_CONDITION:
            if _INFLIGHT_RESOLVES.get(lookup.key) is lookup:
                del _INFLIGHT_RESOLVES[lookup.key]
            lookup.done.set()
            _RESOLVER_CONDITION.notify_all()


def _resolve_addresses(host: str, port: int, deadline: float) -> list[Any]:
    """Resolve ``(host, port)`` within ``deadline`` without accumulating stalled lookups.

    A resolver call cannot be interrupted, so it runs in a thread of its own. A
    repeated fetch joins the lookup already running for its address, and at most
    ``_MAX_INFLIGHT_RESOLVES`` lookups run at once.
    """
    key = (host, port)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(_LATE)
        if not _RESOLVER_CONDITION.acquire(timeout=remaining):
            raise TimeoutError(_LATE)
        try:
            lookup = _INFLIGHT_RESOLVES.get(key)
            if lookup is None:
                if len(_INFLIGHT_RESOLVES) >= _MAX_INFLIGHT_RESOLVES:
                    wait_budget = deadline - time.monotonic()
                    if wait_budget <= 0:
                        raise TimeoutError(_LATE)
                    if not _RESOLVER_CONDITION.wait(timeout=wait_budget):
                        raise TimeoutError(_LATE)
                    continue
                lookup = _ResolveLookup(key)
                _INFLIGHT_RESOLVES[key] = lookup
                thread = threading.Thread(
                    target=_run_resolve,
                    args=(lookup, host, port),
                    name="dgxm-diag-resolve",
                    daemon=True,
                )
                try:
                    thread.start()
                except BaseException:
                    if _INFLIGHT_RESOLVES.get(key) is lookup:
                        del _INFLIGHT_RESOLVES[key]
                    _RESOLVER_CONDITION.notify_all()
                    raise
        finally:
            _RESOLVER_CONDITION.release()
        wait_budget = deadline - time.monotonic()
        if wait_budget <= 0:
            raise TimeoutError(_LATE)
        if not lookup.done.wait(timeout=wait_budget):
            raise TimeoutError(_LATE)
        if deadline - time.monotonic() <= 0:
            raise TimeoutError(_LATE)
        if lookup.error is not None:
            raise lookup.error
        if lookup.result is None:
            raise TimeoutError(_LATE)
        return list(lookup.result)


class _DeadlineSocket(socket.socket):
    """A connected socket whose every read waits only until one shared deadline.

    A per-read timeout alone lets a peer that sends a header byte now and then
    hold the fetch far past its window; http.client reads the status line and
    headers through ``recv_into``, so the deadline covers them as well as the body.
    """

    deadline = 0.0

    def recv_into(self, buffer, nbytes=0, flags=0):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(_LATE)
        self.settimeout(remaining)
        return super().recv_into(buffer, nbytes, flags)


class _DeadlineConnection(http.client.HTTPConnection):
    def __init__(self, host: str, port: int, deadline: float) -> None:
        super().__init__(host, port, timeout=max(0.001, deadline - time.monotonic()))
        self._deadline = deadline

    def connect(self) -> None:
        """Resolve and try each address in turn with only what remains of the deadline.

        ``socket.create_connection`` gives every address the whole timeout, and a
        blocking resolver call bypasses socket timeouts altogether. One shared
        deadline bounds resolution and every connect attempt.
        """
        last: OSError | None = None
        for family, kind, proto, _name, address in _resolve_addresses(
                self.host, self.port, self._deadline):
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                break
            bounded = _DeadlineSocket(family, kind, proto)
            bounded.deadline = self._deadline
            try:
                bounded.settimeout(remaining)
                bounded.connect(address)
            except OSError as exc:
                bounded.close()
                last = exc
                continue
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                bounded.close()
                raise TimeoutError(_LATE)
            bounded.settimeout(remaining)
            bounded.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock = bounded
            return
        if last is not None and not isinstance(last, TimeoutError):
            raise last
        raise TimeoutError(_LATE)


def fetch_telemetry(host: str, timeout_s: float) -> object:
    """Fetch fixed-path JSON without redirects, with a byte and time budget.

    One deadline bounds name resolution, connects to every resolved address,
    the request, the headers and the body.
    """
    parsed = urlsplit(f"http://{host}")
    if (not parsed.hostname or parsed.username or parsed.password or parsed.path
            or parsed.query or parsed.fragment):
        raise ValueError("diagnostics host must be HOST:PORT without credentials or a path")
    deadline = time.monotonic() + timeout_s
    # As urllib does for the other commands: %25 before the zone of an IPv6 address stands for the percent sign.
    connection = _DeadlineConnection(unquote(parsed.hostname), parsed.port or 8188, deadline)
    try:
        connection.request("GET", loopback_http.api_path("/dgxm/telemetry"))
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError("telemetry returned an unsuccessful status")
        chunks = []
        size = 0
        while True:
            if response.isclosed():
                break
            if deadline - time.monotonic() <= 0:
                raise TimeoutError(_LATE)
            chunk = response.read1(min(16_384, _MAX_RESPONSE_BYTES - size + 1))
            if not chunk:
                break
            size += len(chunk)
            if size > _MAX_RESPONSE_BYTES:
                raise ValueError("telemetry response exceeds capture input limit")
            chunks.append(chunk)
        return json.loads(b"".join(chunks))
    finally:
        connection.close()


def run(args, *, resolve_host) -> int:
    if args.capabilities:
        print(json.dumps(diagnostic_session.capabilities(), indent=2))
        return 0
    if not args.output:
        print("error: diagnostics capture requires --output to a new private artifact", file=sys.stderr)
        return 2
    try:
        # Check the destination before any capture time is spent; export checks again.
        diagnostic_session.validate_destination(args.output)
        host = resolve_host(args.host)
        capture = diagnostic_session.collect(
            lambda timeout: fetch_telemetry(host, timeout), duration_s=args.duration_s,
            max_events=args.max_events, max_bytes=args.max_bytes)
        output = capture.export(args.output)
    except FileExistsError:
        print("error: diagnostics capture refused: --output already exists; name a new file", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        # Only the session's fixed refusal sentences are printed; anything else
        # could carry caller data, so it is named by type alone.
        reason = str(error) if str(error) in diagnostic_session.REFUSALS else type(error).__name__
        print(f"error: diagnostics capture could not complete ({reason})", file=sys.stderr)
        return 2
    report = capture.report()
    partial = report["capture"]["partial"]
    print(f"{'Partial capture' if partial else 'Capture'} saved: {output}")
    print("Read-only telemetry observations; not ownership, cleanup, or fidelity proof.")
    return 3 if partial else 0
