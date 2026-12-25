"""Drive the /dgxm/telemetry, /dgxm/metrics and /dgxm/recycle routes over HTTP
through aiohttp's TestClient; tests/test_routes_cache.py tests the telemetry cache
and recycle helpers without a server."""
import asyncio
import math
import sys
import threading
import time
import types

import pytest

pytest.importorskip("aiohttp")

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

# The route adds this process's driver rules to every telemetry answer, read at that moment.
_RULES = {"driver_rules": {"vae_encode_item": "installed", "vae_decode_relief": "installed"}}


@pytest.fixture(autouse=True)
def _the_encode_rule_reads_installed(monkeypatch):
    from dgx_monarch import vae_decode_relief, vae_encode_item

    monkeypatch.setitem(vae_encode_item._STATE, "state", vae_encode_item.INSTALLED)
    monkeypatch.setitem(vae_decode_relief._STATE, "state", vae_decode_relief.INSTALLED)


async def _build_client(monkeypatch, handle=None):
    """Run register() against a fake PromptServer.instance whose .routes is a real
    RouteTableDef, so the get/post decorators in register() work, then serve that
    table from an Application for TestClient."""
    from dgx_monarch.nodes import routes as routes_mod

    monkeypatch.setattr(
        routes_mod, "_RECYCLE_RATE",
        {"active": False, "last_finished": float("-inf")},
    )

    fake_mesh = types.ModuleType("dgx_monarch.mesh")
    fake_mesh._MESHES = {} if handle is None else {"m": handle}
    fake_mesh._MESH_LOCK = threading.Lock()
    monkeypatch.setitem(sys.modules, "dgx_monarch.mesh", fake_mesh)

    route_table = web.RouteTableDef()
    fake_app = types.SimpleNamespace(routes=route_table)
    fake_server = types.ModuleType("server")
    fake_server.PromptServer = types.SimpleNamespace(instance=fake_app)
    monkeypatch.setitem(sys.modules, "server", fake_server)

    routes_mod.register()
    assert getattr(fake_app, "_dgxm_routes", False) is True

    application = web.Application()
    application.add_routes(route_table)
    client = TestClient(TestServer(application))
    await client.start_server()
    return client


def test_telemetry_route_returns_200_json(monkeypatch):
    from dgx_monarch.nodes import routes as routes_mod

    monkeypatch.setattr(routes_mod, "_telemetry",
                        lambda: {"t": 1.0, "comfy": "abc123", "workers": []})

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await client.get("/dgxm/telemetry")
            assert resp.status == 200
            assert resp.content_type == "application/json"
            assert await resp.json() == {"t": 1.0, "comfy": "abc123", "workers": [], **_RULES}
        finally:
            await client.close()

    asyncio.run(scenario())


def test_telemetry_route_reads_the_driver_rules_for_each_answer(monkeypatch):
    """The snapshot may be the last good one of a failed refresh; the rules beside it are never old.

    Doctor repeats this block. If it came from the snapshot, a rule that
    stepped aside after the snapshot was taken would still read as on.
    """
    from dgx_monarch import vae_decode_relief, vae_encode_item
    from dgx_monarch.nodes import routes as routes_mod

    stale = {"t": 1.0, "workers": [], "telemetry_error": "OSError",
             "driver_rules": {"vae_encode_item": "installed"}}  # even a snapshot that carried a copy
    monkeypatch.setattr(routes_mod, "_telemetry", lambda: dict(stale))

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            first = await (await client.get("/dgxm/telemetry")).json()
            assert first["driver_rules"] == {"vae_encode_item": "installed", "vae_decode_relief": "installed"}
            monkeypatch.setitem(vae_encode_item._STATE, "state", vae_encode_item.STEPPED_ASIDE)
            second = await (await client.get("/dgxm/telemetry")).json()
            assert second["driver_rules"] == {"vae_encode_item": "stepped_aside",
                                              "vae_decode_relief": "installed"}
            # The decode relief's state is read for each answer in the same way.
            monkeypatch.setitem(vae_decode_relief._STATE, "state", vae_decode_relief.STEPPED_ASIDE)
            third = await (await client.get("/dgxm/telemetry")).json()
            assert third["driver_rules"] == {"vae_encode_item": "stepped_aside",
                                             "vae_decode_relief": "stepped_aside"}
            assert second["telemetry_error"] == "OSError" and second["workers"] == []

            # The route's own timeout answer carries the rules too, and the mesh
            # block, read without a lock, so status and doctor still see the mesh.
            async def too_slow(_fn, _timeout_s):
                raise TimeoutError

            monkeypatch.setattr(routes_mod, "_await_bounded", too_slow)
            resp = await client.get("/dgxm/telemetry")
            assert resp.status == 503
            body = await resp.json()
            assert body.pop("mesh")["state"] == "idle"
            assert body == {"t": pytest.approx(time.time(), abs=60), "workers": [],
                                         "telemetry_error": "TimeoutError",
                                         "driver_rules": {"vae_encode_item": "stepped_aside",
                                                          "vae_decode_relief": "stepped_aside"}}
        finally:
            await client.close()

    asyncio.run(scenario())


def test_telemetry_route_replaces_nonfinite_numbers_with_json_null(monkeypatch):
    from dgx_monarch.nodes import routes as routes_mod

    monkeypatch.setattr(routes_mod, "_telemetry", lambda: {
        "t": math.nan,
        "workers": [{"host": {"gpu": {"power_w": math.inf}}}],
    })

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await client.get("/dgxm/telemetry")
            text = await resp.text()
            assert resp.status == 200
            assert "NaN" not in text
            assert "Infinity" not in text
            assert await resp.json() == {
                "t": None,
                "workers": [{"host": {"gpu": {"power_w": None}}}],
                **_RULES,
            }
        finally:
            await client.close()

    asyncio.run(scenario())


def test_telemetry_route_serializes_hostile_event_integers(monkeypatch):
    from dgx_monarch.nodes import routes as routes_mod
    from dgx_monarch.telemetry import public_event_tail

    events = public_event_tail([{
        "kind": "verify",
        "t": 1.0,
        "seq": 10**10000,
        "checked": 10**10000,
        "of": 4,
    }])
    monkeypatch.setattr(
        routes_mod, "_telemetry", lambda: {"t": 1.0, "workers": [], "events": events})

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await client.get("/dgxm/telemetry")
            assert resp.status == 200
            assert await resp.json() == {
                "t": 1.0,
                "workers": [],
                "events": [{
                    "kind": "verify", "t": 1.0, "checked": None, "of": 4,
                }],
                **_RULES,
            }
        finally:
            await client.close()

    asyncio.run(scenario())


def test_metrics_route_returns_200_prometheus_text(monkeypatch):
    from dgx_monarch.nodes import routes as routes_mod

    monkeypatch.setattr(routes_mod, "_telemetry",
                        lambda: {"render": {"active": False}, "workers": []})

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await client.get("/dgxm/metrics")
            assert resp.status == 200
            assert resp.content_type == "text/plain"
            assert "dgxm_render_active 0" in await resp.text()
        finally:
            await client.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("headers", "words"),
    [
        ({}, "X-DGXM-Action"),
        ({"X-DGXM-Action": "recycle", "Sec-Fetch-Site": "cross-site"}, "cross-site"),
        ({"X-DGXM-Action": "recycle", "Origin": "https://comfy.example"}, "Origin does not match"),
    ],
)
def test_recycle_route_rejects_without_csrf_headers(monkeypatch, headers, words):
    from dgx_monarch.nodes import routes as routes_mod

    async def scenario():
        client = await _build_client(monkeypatch)
        logged: list[str] = []
        monkeypatch.setattr(routes_mod.log, "warning", lambda text, *args: logged.append(text % args))
        try:
            resp = await client.post("/dgxm/recycle", headers=headers)
            reply = await resp.text()
            assert resp.status == 403
            assert words in reply
            assert logged == [reply]  # the reply's own words
        finally:
            await client.close()

    asyncio.run(scenario())


def test_recycle_route_reports_no_live_mesh_with_valid_csrf_headers(monkeypatch):
    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            url = client.make_url("/")
            resp = await client.post("/dgxm/recycle", headers={
                "X-DGXM-Action": "recycle",
                "Origin": f"{url.scheme}://{url.host}:{url.port}",
                "Sec-Fetch-Site": "same-origin",
            })
            assert resp.status == 200
            assert await resp.json() == {
                "ok": False,
                "status": "no_live_mesh",
                "retryable": False,
                "detail": "no attached mesh to reset; worker services are unchanged",
            }
        finally:
            await client.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("outcome_status", "detail"),
    [
        ("active_work", "recycle is blocked by active sample/result ownership"),
        ("lifecycle_busy", "recycle is blocked by another lifecycle transition"),
    ],
)
def test_recycle_route_returns_retryable_409_for_busy_work(
        monkeypatch, outcome_status, detail):
    from dgx_monarch import mesh as mesh_mod

    class _BusyHandle:
        def recycle_detailed(self):
            return mesh_mod.RecycleOutcome(
                mesh_mod.RecycleStatus(outcome_status),
                detail,
                retryable=True,
            )

        def call_all(self, *_args, **_kwargs):
            raise AssertionError("route must not mutate a busy worker")

    async def scenario():
        client = await _build_client(monkeypatch, _BusyHandle())
        try:
            url = client.make_url("/")
            resp = await client.post("/dgxm/recycle", headers={
                "X-DGXM-Action": "recycle",
                "Origin": f"{url.scheme}://{url.host}:{url.port}",
                "Sec-Fetch-Site": "same-origin",
            })
            assert resp.status == 409
            assert await resp.json() == {
                "ok": False,
                "status": outcome_status,
                "retryable": True,
                "detail": detail,
            }
        finally:
            await client.close()

    asyncio.run(scenario())


def test_recycle_route_reports_proc_stop_failure_as_non_retryable_503(monkeypatch):
    from dgx_monarch import mesh as mesh_mod

    class _FailedHandle:
        def recycle_detailed(self):
            return mesh_mod.RecycleOutcome(
                mesh_mod.RecycleStatus.PROC_STOP_FAILED,
                "ProcMesh stop failed without a confirmed outcome",
            )

    async def scenario():
        client = await _build_client(monkeypatch, _FailedHandle())
        try:
            url = client.make_url("/")
            resp = await client.post("/dgxm/recycle", headers={
                "X-DGXM-Action": "recycle",
                "Origin": f"{url.scheme}://{url.host}:{url.port}",
                "Sec-Fetch-Site": "same-origin",
            })
            assert resp.status == 503
            assert await resp.json() == {
                "ok": False,
                "status": "proc_stop_failed",
                "retryable": False,
                "detail": "ProcMesh stop failed without a confirmed outcome",
            }
        finally:
            await client.close()

    asyncio.run(scenario())


def test_recycle_route_returns_typed_json_for_unexpected_exception(monkeypatch):
    class _BrokenHandle:
        def recycle_detailed(self):
            raise RuntimeError("private reset detail")

    async def scenario():
        client = await _build_client(monkeypatch, _BrokenHandle())
        try:
            url = client.make_url("/")
            resp = await client.post("/dgxm/recycle", headers={
                "X-DGXM-Action": "recycle",
                "Origin": f"{url.scheme}://{url.host}:{url.port}",
                "Sec-Fetch-Site": "same-origin",
            })
            payload = await resp.json()
            assert resp.status == 503
            assert payload["status"] == "unexpected_failure"
            assert payload["retryable"] is False
            assert "private reset detail" not in str(payload)
        finally:
            await client.close()

    asyncio.run(scenario())


def test_recycle_route_rate_limit_is_typed_json(monkeypatch):
    from dgx_monarch.nodes import routes as routes_mod

    async def scenario():
        client = await _build_client(monkeypatch)
        routes_mod._RECYCLE_RATE["active"] = True
        logged: list[str] = []
        monkeypatch.setattr(routes_mod.log, "warning", lambda text, *args: logged.append(text % args))
        try:
            url = client.make_url("/")
            resp = await client.post("/dgxm/recycle", headers={
                "X-DGXM-Action": "recycle",
                "Origin": f"{url.scheme}://{url.host}:{url.port}",
                "Sec-Fetch-Site": "same-origin",
            })
            payload = await resp.json()
            assert resp.status == 429
            assert resp.headers["Retry-After"] == "1"
            assert payload["status"] == "rate_limited"
            assert payload["retryable"] is True
            assert logged == [payload["detail"]]  # the reply's own words
        finally:
            await client.close()

    asyncio.run(scenario())


def test_await_bounded_raises_timeout_error_on_deadline():
    """A call that outruns its deadline raises TimeoutError instead of hanging the
    caller. The telemetry, metrics and both consent routes rely on this bound."""
    from dgx_monarch.nodes import routes as routes_mod

    def _slow():
        time.sleep(0.15)
        return "done"

    async def scenario():
        with pytest.raises(TimeoutError):
            await routes_mod._await_bounded(_slow, 0.02)

    asyncio.run(scenario())
