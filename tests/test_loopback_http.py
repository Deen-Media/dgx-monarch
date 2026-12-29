"""Loopback reads go straight to the server on this box, whatever proxy the environment names."""
from __future__ import annotations

import contextlib
import json
import socket
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import comfy_ports, doctor, driver_memory_row, loopback_http, mesh_health_row, vae_decode_row
from dgx_monarch.cli import main as cli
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
    with _server(200, b'{"comfy": "sample"}') as (address, asked):
        assert Poller(driver=address, loops=())._driver_telemetry() == {"comfy": "sample"}
    assert proxied == [] and asked == ["/api/dgxm/telemetry"]


_INIT = {"DGXMonarchInit": {"name": "DGXMonarchInit", "category": "DGX Monarch", "output": ["DGXM_MESH"]}}
_MESH = {"state": "idle", "verdict": "none"}


def _frontend(address, monkeypatch, _capsys):
    monkeypatch.setattr(doctor, "_starting_comfy_processes", tuple)
    monkeypatch.setattr(doctor, "_find_comfy_ports", lambda: {address: None})
    return doctor._frontend_skew_row()["detail"].startswith(f"{address}: could not determine required")


def _gate(address, _monkeypatch, capsys):
    args = SimpleNamespace(gate_action="last", host=address, report_dir="unused", timeout=10, apply=False)
    return cli.cmd_gate(args) == 2 and "nothing in ComfyUI history" in capsys.readouterr().out


@pytest.mark.parametrize(("answer", "read"), [
    (_INIT, lambda address, *_: comfy_ports.driver_probe(None, (address,)) == (address, True)),
    ({"workers": [{"host": "a"}]}, lambda address, *_: comfy_ports._live_worker_count(address) == 1),
    ({"mesh": _MESH}, lambda address, *_: mesh_health_row.fetch_mesh_block((address,)) == _MESH),
    ({"render": {"vae_decode": {"t": 1.0}}}, lambda address, *_: vae_decode_row.fetch_last((address,)) == (True, {"t": 1.0})),
    ({**_INIT, "driver_rules": {"rule": "on"}},
     lambda address, *_: driver_memory_row._driver_rules(address) == {"rule": "on"}),
    (_INIT, lambda address, *_: [found for found, _answer in driver_memory_row.fetch((address,))] == [address]),
    ({"system": {"argv": []}}, _frontend),
    ({}, _gate),
], ids=["pack check", "live workers", "mesh row", "decode row", "driver rules", "memory row", "frontend row", "gate"])
def test_the_commands_read_comfyui_past_the_proxy(proxied, monkeypatch, capsys, answer, read):
    """The proxy answers 403 for every address, a running driver's included.

    Each read asks for the route under /api: ComfyUI 0.50.0 logs the address without it as deprecated.
    """
    with _server(200, json.dumps(answer).encode()) as (address, asked):
        assert read(address, monkeypatch, capsys)
        assert asked and proxied == []
        assert [path for path in asked if not path.startswith("/api/")] == []


def test_a_stopped_comfyui_behind_a_proxy_is_a_definite_no(proxied):
    """The proxy's 403 read as an unknown, so both updates and guided setup refused with ComfyUI stopped."""
    with socket.socket() as held:  # bound and not listening: a connection is refused
        held.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{held.getsockname()[1]}"
        assert comfy_ports.driver_probe(None, (address,)) == (None, True)
    assert proxied == []
