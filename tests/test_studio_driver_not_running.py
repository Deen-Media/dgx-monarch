"""A refused connection at the driver origin reads as "driver not running"; every other failure stays unknown."""
from __future__ import annotations

import asyncio
import errno
import logging
import socket
import ssl
import time
from copy import deepcopy
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from dgx_monarch.studio import SCHEMA_VERSION
from dgx_monarch.studio import server as server_module
from dgx_monarch.studio.comfy import DRIVER_NOT_RUNNING, ComfyClient
from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.jobs import Jobs
from dgx_monarch.studio.operations import Operations
from dgx_monarch.studio.server import create_app
from dgx_monarch.studio.store import Store

TOKEN = "first-run-owner-" + "x" * 32
HEADERS = {"Authorization": "Bearer " + TOKEN, "X-DGXM-Schema": SCHEMA_VERSION}
KEY = SimpleNamespace(host="127.0.0.1", port=9, ssl=True)


def closed_port() -> int:
    """A loopback port nothing listens on: bound once to pick it, then closed."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Failing:
    """A driver session whose every request fails before a response, as a connect failure does."""

    def __init__(self, error: BaseException):
        self.error = error

    def request(self, *args, **kwargs):
        error = self.error

        class Context:
            async def __aenter__(self):
                raise error

            async def __aexit__(self, *exc):
                return False
        return Context()


async def failure(error: BaseException) -> StudioError:
    client = ComfyClient("http://127.0.0.1:9")
    client.session = Failing(error)  # type: ignore[assignment]
    with pytest.raises(StudioError) as caught:
        await client.request("GET", "/queue")
    return caught.value


def test_a_refused_connection_is_driver_not_running():
    async def scenario():
        client = ComfyClient(f"http://127.0.0.1:{closed_port()}")
        await client.start()
        try:
            for path in ("/queue", "/object_info"):
                with pytest.raises(StudioError) as caught:
                    await client.request("GET", path)
                assert (caught.value.code, str(caught.value), caught.value.status) == (
                    "driver_not_running", DRIVER_NOT_RUNNING, 503)
        finally:
            await client.close()
        refused = aiohttp.ClientConnectorError(KEY, ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused"))
        mocked = await failure(refused)
        assert (mocked.code, mocked.status) == ("driver_not_running", 503)
        assert mocked.__cause__ is refused
    asyncio.run(scenario())


@pytest.mark.parametrize("error", [
    TimeoutError(),
    aiohttp.ClientConnectorError(KEY, ConnectionResetError(errno.ECONNRESET, "Connection reset by peer")),
    # aiohappyeyeballs merges failures from several addresses into one OSError with no errno.
    aiohttp.ClientConnectorError(KEY, OSError("Multiple exceptions: [Errno 111] refused, [Errno 99] address")),
    aiohttp.ClientConnectorSSLError(KEY, ssl.SSLError(1, "handshake failed")),
    aiohttp.ClientOSError(errno.ECONNREFUSED, "refused after the connection was made"),
    aiohttp.ServerDisconnectedError(),
], ids=["timeout", "reset", "merged", "tls", "not_a_connect", "disconnected"])
def test_other_connect_failures_stay_unknown(error):
    caught = asyncio.run(failure(error))
    assert (caught.code, caught.status) == ("driver_unknown", 503)


def test_one_reconcile_cycle_degrades_without_logging(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    store = Store(tmp_path / "state")

    async def scenario():
        client = ComfyClient(f"http://127.0.0.1:{closed_port()}")
        await client.start()
        try:
            jobs = Jobs(store, client)
            await jobs.reconcile()
            first = jobs.driver["since"]
            await jobs.reconcile()
            return jobs, first
        finally:
            await client.close()
    try:
        jobs, first = asyncio.run(scenario())
    finally:
        store.close()
    assert jobs.driver["state"] == "unavailable" and jobs.driver["code"] == "driver_not_running"
    # The second cycle keeps when the outage began, and an expected outage grows no back-off.
    assert jobs.driver["since"] == first and isinstance(first, float)
    assert (jobs.observer_failures, jobs.observer_retry_at) == (0, 0.0)
    assert caplog.records == []


@pytest.mark.parametrize("start", [
    None,
    {"command": "systemctl --user start comfyui-driver.service", "source": "driver_service",
     "config": "/home/user/.config/dgx-monarch/cluster.toml"},
])
def test_capabilities_carry_driver_start(tmp_path, start):
    async def scenario():
        store = Store(tmp_path / "state")
        client = ComfyClient("http://127.0.0.1:8191")
        hosts: set[str] = set()
        operations = Operations(store, client, driver_start=start)
        app = create_app(store, client, TOKEN, allowed_hosts=hosts, operations=operations, poll=False)
        try:
            async with TestClient(TestServer(app)) as browser:
                hosts.add(str(browser.make_url("/")).split("://", 1)[1].rstrip("/"))
                response = await browser.get("/api/v1/capabilities", headers=HEADERS)
                assert response.status == 200
                return await response.json()
        finally:
            store.close()
    body = asyncio.run(scenario())
    assert body["driver_origin"] == "http://127.0.0.1:8191"
    assert body["driver_start"] == (start or {"command": None, "source": None, "config": None})
    assert set(body["driver_start"]) == {"command", "source", "config"}


@pytest.mark.parametrize("route", ["file", "thumbnail"])
def test_the_file_and_thumbnail_routes_answer_driver_not_running(tmp_path, route):
    # A gallery viewed while ComfyUI is down reads "start the driver" (503), not an internal error (500).
    async def scenario():
        store = Store(tmp_path / "state")
        store.create("artifacts", {"id": "clip", "job_id": "j", "filename": "out.png", "subfolder": "", "type": "output"})
        client = ComfyClient(f"http://127.0.0.1:{closed_port()}")
        hosts: set[str] = set()
        app = create_app(store, client, TOKEN, allowed_hosts=hosts, poll=False)
        try:
            async with TestClient(TestServer(app)) as browser:
                hosts.add(str(browser.make_url("/")).split("://", 1)[1].rstrip("/"))
                response = await browser.get(f"/api/v1/artifacts/clip/{route}", headers=HEADERS)
                return response.status, await response.json()
        finally:
            store.close()
    status, body = asyncio.run(scenario())
    assert (status, body["error"]["code"], body["error"]["message"]) == (503, "driver_not_running", DRIVER_NOT_RUNNING)


@pytest.mark.parametrize("size,pause_s", [
    pytest.param(32 * 1024 * 1024, 0.0, id="steady-slow-link"),
    pytest.param(32 * 1024 * 1024, 2.5, id="pause-with-most-still-to-send"),
    pytest.param(256 * 1024, 2.5, id="pause-with-the-rest-buffered"),
])
def test_a_browser_on_a_slow_link_receives_the_whole_file(tmp_path, monkeypatch, size, pause_s):
    # The browser's pace reaches the driver-side read; a stream longer than one request bound
    # still ends whole, and so does one whose browser stops reading for longer than that bound.
    from dgx_monarch.studio import comfy as comfy_module

    monkeypatch.setattr(comfy_module, "REQUEST_TIMEOUT_S", 1.0)
    # 32 MiB is larger than the socket buffers between the two hops, so the driver-side read
    # waits on the browser; 256 KiB lets the driver finish sending while the browser pauses.
    body = b"x" * size

    async def view(_request):
        return web.Response(body=body, content_type="video/mp4")

    async def scenario():
        driver = web.Application()
        driver.router.add_get("/api/view", view)
        async with TestServer(driver) as upstream:
            store = Store(tmp_path / "state")
            store.create("artifacts", {"id": "clip", "job_id": "j", "filename": "clip.mp4", "subfolder": "",
                                       "type": "output"})
            hosts: set[str] = set()
            client = ComfyClient(str(upstream.make_url("/")).rstrip("/"))
            app = create_app(store, client, TOKEN, allowed_hosts=hosts, poll=False)
            try:
                async with TestClient(TestServer(app)) as browser:
                    hosts.add(str(browser.make_url("/")).split("://", 1)[1].rstrip("/"))
                    response = await browser.get("/api/v1/artifacts/clip/file", headers=HEADERS)
                    assert response.status == 200
                    received, pause = 0, pause_s
                    try:
                        while chunk := await response.content.read(512 * 1024 if size > 1024 * 1024 else 64 * 1024):
                            received += len(chunk)
                            if pause:
                                await asyncio.sleep(pause)  # the browser stops reading past the bound, once
                                pause = 0.0
                            await asyncio.sleep(0.05)  # about 10 MiB/s, so 32 MiB takes over 3 s
                    except aiohttp.ClientPayloadError:
                        pass  # the stream was cut; the count below says how much arrived
                    return received
            finally:
                store.close()
    assert asyncio.run(scenario()) == size


async def _companion_for(tmp_path, view, body):
    """Run ``body(browser, client)`` against a companion whose driver serves ``view`` at /view."""
    driver = web.Application()
    driver.router.add_get("/api/view", view)
    async with TestServer(driver) as upstream:
        store = Store(tmp_path / "state")
        store.create("artifacts", {"id": "clip", "job_id": "j", "filename": "clip.mp4", "subfolder": "",
                                   "type": "output"})
        hosts: set[str] = set()
        client = ComfyClient(str(upstream.make_url("/")).rstrip("/"))
        app = create_app(store, client, TOKEN, allowed_hosts=hosts, poll=False)
        try:
            async with TestClient(TestServer(app)) as browser:
                hosts.add(str(browser.make_url("/")).split("://", 1)[1].rstrip("/"))
                return await body(browser, client)
        finally:
            store.close()


def test_a_browser_that_closes_a_file_part_way_gives_its_slot_back(tmp_path):
    async def view(request):
        response = web.StreamResponse()
        await response.prepare(request)
        for _ in range(4000):
            await response.write(b"x" * 65536)
        await response.write_eof()
        return response

    async def body(browser, client):
        response = await browser.get("/api/v1/artifacts/clip/file", headers=HEADERS)
        assert response.status == 200 and await response.content.read(65536)
        assert client.media_open == 1
        response.close()  # the tab closed
        for _ in range(100):
            if client.media_open == 0:
                break
            await asyncio.sleep(0.05)
        return client.media_open
    assert asyncio.run(_companion_for(tmp_path, view, body)) == 0


def test_a_head_of_a_file_sends_no_body(tmp_path):
    # A HEAD answered with the body after its headers would be read as the next response on
    # the same connection. The route answers GET only.
    async def view(_request):
        return web.Response(body=b"x" * 300_000, content_type="video/mp4")

    async def body(browser, client):
        head = await browser.head("/api/v1/artifacts/clip/file", headers=HEADERS)
        status = head.status
        head.release()
        following = await browser.get("/api/v1/artifacts/clip/file", headers=HEADERS)
        return status, following.status, len(await following.read()), client.media_open
    status, following, size, held = asyncio.run(_companion_for(tmp_path, view, body))
    assert status == 405 and (following, size, held) == (200, 300_000, 0)


def test_a_file_past_the_media_cap_answers_busy_at_once(tmp_path, monkeypatch):
    from dgx_monarch.studio import comfy as comfy_module

    monkeypatch.setattr(comfy_module, "MEDIA_STREAMS", 1, raising=False)
    held = asyncio.Event()

    async def view(request):
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(b"x" * 1024)
        await held.wait()
        return response

    async def scenario():
        driver = web.Application()
        driver.router.add_get("/api/view", view)
        async with TestServer(driver) as upstream:
            store = Store(tmp_path / "state")
            for name in ("one", "two"):
                store.create("artifacts", {"id": name, "job_id": "j", "filename": f"{name}.mp4", "subfolder": "",
                                           "type": "output"})
            hosts: set[str] = set()
            client = ComfyClient(str(upstream.make_url("/")).rstrip("/"))
            app = create_app(store, client, TOKEN, allowed_hosts=hosts, poll=False)
            try:
                async with TestClient(TestServer(app)) as browser:
                    hosts.add(str(browser.make_url("/")).split("://", 1)[1].rstrip("/"))
                    first = await browser.get("/api/v1/artifacts/one/file", headers=HEADERS)
                    assert first.status == 200 and await first.content.read(1024)  # then stops reading
                    second = await asyncio.wait_for(browser.get("/api/v1/artifacts/two/file", headers=HEADERS), 2)
                    body = await second.json()
                    held.set()
                    first.close()
                    return second.status, body["error"]["code"]
            finally:
                store.close()
    assert asyncio.run(scenario()) == (503, "media_busy")


def fixture_driver() -> web.Application:
    """The routes the observer reads, answering as an idle driver."""
    def fixed(value):
        async def handler(request):
            return web.json_response(value)
        return handler

    app = web.Application()
    app.router.add_get("/api/queue", fixed({"queue_running": [], "queue_pending": []}))
    app.router.add_get("/api/history", fixed({}))
    app.router.add_get("/api/dgxm/telemetry", fixed({"workers": []}))
    app.router.add_get("/api/dgxm/execution-events", fixed({"schema_version": 1, "producer_id": "driver-test", "events": [],
                                                        "next_sequence": 0, "omitted_events": 0}))
    app.router.add_get("/api/object_info", fixed({}))
    return app


def test_snapshot_reports_driver_not_running_then_connected(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "OBSERVE_SECONDS", 0.2)
    cycles = {"count": 0, "connected": None}
    reconcile = Jobs.reconcile

    async def counted(self):
        await reconcile(self)
        cycles["count"] += 1
        if self.driver["state"] == "connected" and cycles["connected"] is None:
            cycles["connected"] = cycles["count"]
    monkeypatch.setattr(Jobs, "reconcile", counted)
    port = closed_port()

    async def scenario():
        store = Store(tmp_path / "state")
        client = ComfyClient(f"http://127.0.0.1:{port}")
        hosts: set[str] = set()
        app = create_app(store, client, TOKEN, allowed_hosts=hosts, poll=True)
        runner = web.AppRunner(fixture_driver())
        try:
            async with TestClient(TestServer(app)) as browser:
                hosts.add(str(browser.make_url("/")).split("://", 1)[1].rstrip("/"))

                async def driver_state():
                    response = await browser.get("/api/v1/snapshot", headers=HEADERS)
                    return (await response.json())["driver"]

                async def wait_for(check):
                    deadline = time.monotonic() + 20
                    while not check(state := await driver_state()):
                        assert time.monotonic() < deadline, state
                        await asyncio.sleep(0.05)
                    return state

                state = await wait_for(lambda state: state.get("code") == "driver_not_running")
                assert state["state"] == "unavailable" and isinstance(state["since"], float)
                for response in (await browser.get("/api/v1/catalog", headers=HEADERS),
                                 await browser.post("/api/v1/workflows/inspect", headers=HEADERS,
                                                    json={"workflow": {}, "values": {}})):
                    assert response.status == 503
                    assert (await response.json())["error"] == {"code": "driver_not_running", "message": DRIVER_NOT_RUNNING}
                await runner.setup()
                await web.TCPSite(runner, "127.0.0.1", port).start()
                started = cycles["count"]
                # The snapshot says connected before the cycle's telemetry read has ended, and so before it is counted.
                state = await wait_for(lambda state: state["state"] == "connected" and cycles["connected"] is not None)
                # One cycle may have begun before the driver listened; the next one connects.
                assert cycles["connected"] is not None and cycles["connected"] - started <= 2
                assert "code" not in state
                assert (await browser.get("/api/v1/catalog", headers=HEADERS)).status == 200
        finally:
            await runner.cleanup()
            store.close()
    asyncio.run(scenario())


def test_an_observer_cycle_publishes_the_driver_state_once_and_whole(tmp_path):
    """The snapshot route reads Jobs.driver at every await of an observer cycle.

    A cycle whose queue read succeeds still reads the history, so it must publish
    the state it reports only when the jobs are settled. The telemetry read, which
    can take 10 seconds, comes after that and changes nothing in it.
    """
    seen: list[tuple[str, dict]] = []
    listening = {"on": False}

    class Starting:
        async def request(self, method, path, data=None):
            seen.append((path, dict(jobs.driver)))
            if not listening["on"]:
                raise StudioError("driver_not_running", DRIVER_NOT_RUNNING, 503)
            return {"queue_running": [], "queue_pending": []} if path == "/queue" else {}

    store = Store(tmp_path / "state")
    try:
        jobs = Jobs(store, Starting())
        asyncio.run(jobs.reconcile())
        down = dict(jobs.driver)
        assert down["state"] == "unavailable" and down["code"] == "driver_not_running"
        listening["on"] = True
        seen.clear()
        asyncio.run(jobs.reconcile())
        assert [path for path, _view in seen] == ["/queue", "/history", "/dgxm/telemetry"]
        assert [view for _path, view in seen] == [down, down, jobs.driver], seen
        assert jobs.driver["state"] == "connected" and "code" not in jobs.driver and "history" in jobs.driver
    finally:
        store.close()


def test_an_observer_cycle_publishes_one_telemetry_report_when_it_ends(tmp_path):
    """The snapshot route reads Jobs.telemetry at every await of an observer cycle.

    One report pairs a cycle's runtime event status with that cycle's sample,
    so the cycle publishes it once, after both requests. A failed request keeps
    the last report whole and marks it, as degrade does.
    """
    seen: list[tuple[str, dict]] = []
    cycle = {"number": 0, "answers": False}

    class Observed:
        async def request(self, method, path, data=None):
            seen.append((path, deepcopy(jobs.telemetry)))
            if path == "/queue":
                return {"queue_running": [], "queue_pending": []}
            if path != "/dgxm/telemetry":
                return {}
            if not cycle["answers"]:
                raise StudioError("driver_rejected", "Driver returned HTTP 404; inspect its local diagnostics.", 502)
            return {"cycle": cycle["number"]}

        async def execution_events(self, after, producer=None):
            seen.append(("/dgxm/execution-events", deepcopy(jobs.telemetry)))
            return {"schema_version": 1, "producer_id": f"producer-{cycle['number']}", "events": [],
                    "next_sequence": 0, "omitted_events": 0}

    store = Store(tmp_path / "state")
    try:
        jobs = Jobs(store, Observed())
        reports = []
        for number, answers in ((1, False), (2, True), (3, True), (4, False)):
            cycle.update(number=number, answers=answers)
            before = deepcopy(jobs.telemetry)
            seen.clear()
            asyncio.run(jobs.reconcile())
            assert [path for path, _view in seen] == ["/queue", "/history", "/dgxm/execution-events", "/dgxm/telemetry"]
            assert [view for _path, view in seen if view != before] == [], seen
            reports.append(deepcopy(jobs.telemetry))
        unavailable, first, second, stale = reports
        assert unavailable == {"state": "unavailable"}
        for number, report in ((2, first), (3, second)):
            assert report["state"] == "connected" and report["sample"] == {"cycle": number}
            assert report["runtime_events"]["cursor"]["producer_id"] == f"producer-{number}"
        assert stale == {**second, "state": "stale"}
        assert jobs.driver["state"] == "connected" and "code" not in jobs.driver
    finally:
        store.close()
