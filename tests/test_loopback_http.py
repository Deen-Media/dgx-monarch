"""Loopback reads go straight to the server on this box, whatever proxy the environment names."""
from __future__ import annotations

import contextlib
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from dgx_monarch.cli import loopback_http
from dgx_monarch.tui.data import Poller


@contextlib.contextmanager
def _server(status: int, body: bytes):
    """One HTTP server on a free loopback port; yields its HOST:PORT and the paths it was asked for."""
    asked: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"127.0.0.1:{server.server_port}", asked
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.fixture
def proxied(monkeypatch):
    """The environment of a machine behind a proxy that refuses loopback addresses."""
    with _server(403, b"denied by the proxy") as (address, asked):
        for name in ("no_proxy", "NO_PROXY", "HTTP_PROXY"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("http_proxy", f"http://{address}")
        # urlopen keeps the first opener it builds, with the proxies of that moment.
        monkeypatch.setattr(urllib.request, "_opener", None)
        yield asked


def test_a_loopback_read_does_not_ask_the_proxy(proxied):
    with _server(200, b"the driver") as (address, asked):
        url = f"http://{address}/dgxm/telemetry"
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(url, timeout=10)
        refused.value.close()
        assert refused.value.code == 403 and proxied == [url] and asked == []

        with loopback_http.urlopen(url, timeout=10) as response:
            assert response.read() == b"the driver" and response.geturl() == url
        with loopback_http.urlopen(urllib.request.Request(url), timeout=10) as response:
            assert response.status == 200
        assert proxied == [url] and asked == ["/dgxm/telemetry"] * 2


def test_the_servers_own_error_status_still_raises(proxied):
    with _server(404, b"") as (address, _asked):
        with pytest.raises(urllib.error.HTTPError) as missing:
            loopback_http.urlopen(f"http://{address}/dgxm/telemetry", timeout=10)
        missing.value.close()
        assert missing.value.code == 404 and proxied == []


def test_dgxm_top_reads_the_driver_past_the_proxy(proxied):
    with _server(200, b'{"comfy": "sample"}') as (address, _asked):
        assert Poller(driver=address, loops=())._driver_telemetry() == {"comfy": "sample"}
    assert proxied == []
