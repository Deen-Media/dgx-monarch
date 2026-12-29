"""One HTTP opener for the ``dgxm`` commands' reads of ComfyUI, which never go through a proxy.

``urllib.request.urlopen`` follows ``http_proxy`` for a loopback address too,
unless ``no_proxy`` names it. The proxy then answers in ComfyUI's place: its
403 or 404 reads as the driver's own, and a running driver looks absent. An
address given with ``--host`` is read the same way.
"""
from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.request
from typing import Any


class _TimedSocket(socket.socket):
    """A connection whose reads all end at ``ends``; the timeout of a socket bounds each read alone."""

    ends: float

    def recv_into(self, *args: Any) -> int:
        left = self.ends - time.monotonic()
        if left <= 0:
            raise TimeoutError("timed out")
        timeout = self.gettimeout()
        self.settimeout(left if timeout is None else min(timeout, left))
        return super().recv_into(*args)


class _TimedConnection(http.client.HTTPConnection):
    def __init__(self, *args: Any, ends: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._ends = ends

    def connect(self) -> None:
        super().connect()
        timeout = self.sock.gettimeout()
        self.sock = _TimedSocket(fileno=self.sock.detach())
        self.sock.settimeout(timeout)
        self.sock.ends = self._ends


class _Handler(urllib.request.HTTPHandler):
    """urllib's own, except for a request of ``read_json``, which carries the time its reply must end by."""

    def http_open(self, req: urllib.request.Request) -> Any:
        ends = getattr(req, "ends", None)
        return super().http_open(req) if ends is None else self.do_open(
            _TimedConnection, req, ends=ends)  # type: ignore[arg-type]  # do_open gives the class these words


# Process lifetime, read-only after import: urllib's default handlers and an empty proxy table.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}), _Handler)


def api_path(route: str) -> str:
    """The path that ComfyUI wants a route called by: it serves each one, this pack's too, under ``/api`` as well.

    ComfyUI 0.50.0 logs a call without the prefix as deprecated, all but ``/`` and ``/ws``.
    """
    return "/api" + route


def api_url(host: str, route: str) -> str:
    """The address of ``route`` on the ComfyUI at ``host``, a HOST:PORT."""
    return f"http://{host}{api_path(route)}"


def urlopen(url: str | urllib.request.Request, *, timeout: float) -> Any:
    """``urllib.request.urlopen`` without the environment's proxy: same response, same errors."""
    return _DIRECT.open(url, timeout=timeout)


def read_json(target: str | urllib.request.Request, *, timeout: float, whole: float) -> Any:
    """The JSON a server answers, or TimeoutError once ``whole`` seconds have passed, or ``timeout`` with no byte.

    With ``urlopen`` alone a reply that comes in slow pieces has no end: its timeout starts again at every piece.
    ``whole`` does not hold for the reply behind a redirect, for which urllib makes a request of its own.
    """
    request = urllib.request.Request(target) if isinstance(target, str) else target
    request.ends = time.monotonic() + whole  # type: ignore[attr-defined]
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)
