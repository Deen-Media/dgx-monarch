"""HTTP and event protocol tests use a loopback mock server, never a real driver."""
from __future__ import annotations

import asyncio
import json
import os
import struct
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from dgx_monarch import finite_json
from dgx_monarch.studio.comfy import ComfyClient
from dgx_monarch.studio.contracts import (
    MAX_BODY_BYTES,
    OBJECT_INFO_BYTES,
    StudioError,
    canonical,
    schema_document,
)

ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def driver(*routes):
    """A driver that serves its routes under /api alone, as a ComfyUI without the deprecated bare routes would."""
    app = web.Application()
    for method, path, handler in routes:
        app.router.add_route(method, path if path == "/ws" else "/api" + path, handler)
    async with TestServer(app) as server:
        client = ComfyClient(str(server.make_url("/")))
        await client.start()
        try:
            yield client
        finally:
            await client.close()


def raw_json(body: bytes, status: int = 200):
    async def handler(request):
        return web.Response(body=body, status=status, content_type="application/json")
    return handler


OUTPUT = {"filename": "out.mp4", "subfolder": "", "type": "output"}


@pytest.mark.parametrize("to_browser", [True, False])
def test_a_media_stream_longer_than_one_request_bound_reaches_its_end(monkeypatch, to_browser):
    # A large video relayed to a browser at a slow but steady pace is not cut at the request bound;
    # only a stalled read is. A body Studio reads for itself (a thumbnail, a copy) keeps that bound.
    from dgx_monarch.studio import comfy as comfy_module

    monkeypatch.setattr(comfy_module, "REQUEST_TIMEOUT_S", 0.6)

    async def view(request):
        response = web.StreamResponse()
        await response.prepare(request)
        for _ in range(6):
            await response.write(b"x" * 1024)
            await asyncio.sleep(0.25)
        await response.write_eof()
        return response

    async def scenario():
        async with driver(("GET", "/view", view)) as client:
            upstream = await client.media(OUTPUT, to_browser=to_browser)
            received = 0
            try:
                async for chunk in upstream.content.iter_chunked(65536):
                    received += len(chunk)
            finally:
                upstream.release()
            return received
    if to_browser:
        assert asyncio.run(scenario()) == 6144
    else:
        with pytest.raises(TimeoutError):
            asyncio.run(scenario())


def test_a_stalled_media_stream_still_ends(monkeypatch):
    from dgx_monarch.studio import comfy as comfy_module

    monkeypatch.setattr(comfy_module, "REQUEST_TIMEOUT_S", 0.3)
    stalled = asyncio.Event()

    async def view(request):
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(b"x" * 1024)
        await stalled.wait()  # the driver sends nothing more
        return response

    async def scenario():
        async with driver(("GET", "/view", view)) as client:
            upstream = await client.media(OUTPUT, to_browser=True)
            try:
                with pytest.raises((TimeoutError, OSError)):
                    async for _chunk in upstream.content.iter_chunked(65536):
                        pass
            finally:
                upstream.release()
                stalled.set()
    asyncio.run(scenario())


def test_held_media_streams_never_take_the_connections_studio_reads_the_queue_on(monkeypatch):
    # A browser that stops reading holds its stream open. Media runs on a pool of its own with a
    # cap: a stream past the cap answers busy at once, and the queue read still answers.
    import aiohttp

    from dgx_monarch.studio import comfy as comfy_module

    monkeypatch.setattr(comfy_module, "MEDIA_STREAMS", 2, raising=False)
    held = asyncio.Event()

    async def view(request):
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(b"x" * 1024)
        await held.wait()  # the browser this relays to has stopped reading
        return response

    async def queue(_request):
        return web.json_response({"queue_running": [], "queue_pending": []})

    async def scenario():
        async with driver(("GET", "/view", view), ("GET", "/queue", queue)) as client:
            # The control session gets a single connection, so one stream on it would block the read.
            await client.session.close()
            client.session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=1),
                                                   timeout=aiohttp.ClientTimeout(total=5))
            streams = [await client.media(OUTPUT, to_browser=True) for _ in range(2)]
            try:
                with pytest.raises(StudioError) as caught:
                    await asyncio.wait_for(client.media(OUTPUT, to_browser=True), 2)
                assert (caught.value.code, caught.value.status) == ("media_busy", 503)
                assert await asyncio.wait_for(client.request("GET", "/queue"), 2) == {
                    "queue_running": [], "queue_pending": []}
                streams.pop().release()
                streams.append(await asyncio.wait_for(client.media(OUTPUT, to_browser=True), 2))
            finally:
                held.set()
                for stream in streams:
                    stream.release()
            assert client.media_open == 0
    asyncio.run(scenario())


def test_a_failed_media_read_gives_its_slot_back():
    # More failed reads than there are slots (thumbnails asked while ComfyUI is down, or files the
    # driver no longer has) must never leave media busy for good; the next good read is served.
    import socket

    from dgx_monarch.studio import comfy as comfy_module

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    async def view(request):
        if request.query["filename"] == "gone.mp4":
            raise web.HTTPNotFound()
        return web.Response(body=b"x" * 1024, content_type="video/mp4")

    async def scenario():
        client = ComfyClient(f"http://127.0.0.1:{port}")
        await client.start()
        try:
            for _ in range(comfy_module.MEDIA_STREAMS + 2):
                with pytest.raises(StudioError) as caught:
                    await client.media(OUTPUT)
                assert (caught.value.code, client.media_open) == ("driver_not_running", 0)
            served = web.Application()
            served.router.add_get("/api/view", view)
            runner = web.AppRunner(served)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", port).start()
            try:
                for _ in range(comfy_module.MEDIA_STREAMS + 2):
                    with pytest.raises(StudioError) as caught:
                        await client.media({**OUTPUT, "filename": "gone.mp4"})
                    assert (caught.value.code, client.media_open) == ("artifact_unavailable", 0)
                stream = await client.media(OUTPUT, to_browser=True)
                try:
                    assert await stream.content.read() == b"x" * 1024
                finally:
                    stream.release()
                assert client.media_open == 0
            finally:
                await runner.cleanup()
        finally:
            await client.close()
    asyncio.run(scenario())


def test_a_media_request_that_reaches_no_driver_is_a_studio_error():
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    async def scenario():
        client = ComfyClient(f"http://127.0.0.1:{port}")
        await client.start()
        try:
            with pytest.raises(StudioError) as caught:
                await client.media(OUTPUT)
            return caught.value
        finally:
            await client.close()
    error = asyncio.run(scenario())
    assert (error.code, error.status) == ("driver_not_running", 503)


def test_every_call_to_the_driver_but_the_event_socket_takes_the_api_prefix():
    """ComfyUI 0.50.0 calls its routes without the prefix deprecated, so a newer one may answer them with 404."""
    from dgx_monarch.studio.comfy import GET_PATHS, POST_PATHS

    asked = []

    async def answer(request):
        asked.append((request.method, request.path))
        return web.json_response({"cancelled": True})

    async def websocket(request):
        asked.append((request.method, request.path))
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        await socket.receive()
        await socket.close()
        return socket

    async def scenario():
        async with driver(("*", "/{path:.*}", answer), ("GET", "/ws", websocket)) as client:
            for method, paths in (("GET", GET_PATHS), ("POST", POST_PATHS)):
                for path in sorted(paths):
                    await client.request(method, path, {} if method == "POST" else None)
            await client.execution_events(0)
            await client.history_prompt("one")
            await client.cancel_prompt("one")
            async with client.update_queue():
                pass
            (await client.media(OUTPUT)).release()
            async for _event in client.stream_events("client"):
                pass
    asyncio.run(scenario())
    assert asked == [*(("GET", "/api" + path) for path in sorted(GET_PATHS)),
                     *(("POST", "/api" + path) for path in sorted(POST_PATHS)),
                     ("GET", "/api/dgxm/execution-events"), ("GET", "/api/history/one"),
                     ("POST", "/api/jobs/one/cancel"), ("GET", "/api/queue"), ("GET", "/api/view"), ("GET", "/ws")]


def test_atomic_cancel_endpoint_has_no_global_fallback_and_binds_safe_path():
    async def scenario():
        seen = []

        async def cancel(request):
            seen.append(request.match_info["id"])
            if request.match_info["id"] == "unsupported":
                raise web.HTTPNotFound()
            return web.json_response({"cancelled": True})

        async def global_interrupt(request):
            pytest.fail("Global interrupt must never be reached")

        app = web.Application()
        app.router.add_post("/api/jobs/{id}/cancel", cancel)
        app.router.add_post("/api/interrupt", global_interrupt)
        async with TestServer(app) as server:
            client = ComfyClient(str(server.make_url("/")))
            await client.start()
            try:
                assert await client.cancel_prompt("safe-id") == {"cancelled": True}
                with pytest.raises(StudioError, match="HTTP 404"):
                    await client.cancel_prompt("unsupported")
                with pytest.raises(StudioError, match="prompt id"):
                    await client.cancel_prompt("../escape")
            finally:
                await client.close()
        assert seen == ["safe-id", "unsupported"]
    asyncio.run(scenario())


def test_websocket_negotiates_identity_metadata_and_ignores_legacy_preview():
    async def scenario():
        async def websocket(request):
            assert request.query["clientId"] == "stable-client"
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            assert (await socket.receive_json())["data"]["supports_preview_metadata"] is True
            await socket.send_json({"type": "execution_start", "data": {"prompt_id": "bound"}})
            await socket.send_bytes(struct.pack(">II", 1, 2) + b"unbound")
            metadata = json.dumps({"prompt_id": "bound", "image_type": "image/png"}).encode()
            await socket.send_bytes(struct.pack(">II", 4, len(metadata)) + metadata + b"image")
            await socket.close()
            return socket

        app = web.Application()
        app.router.add_get("/ws", websocket)
        async with TestServer(app) as server:
            client = ComfyClient(str(server.make_url("/")))
            await client.start()
            try:
                messages = [row async for row in client.stream_events("stable-client")]
            finally:
                await client.close()
        assert [row["type"] for row in messages] == ["execution_start", "preview_frame"]
        assert messages[1]["data"]["prompt_id"] == "bound"
    asyncio.run(scenario())


def test_websocket_redirect_is_never_followed():
    async def scenario():
        touched = []

        async def redirect(request):
            raise web.HTTPFound("/elsewhere")

        async def destination(request):
            touched.append(True)
            return web.Response()

        app = web.Application()
        app.router.add_get("/ws", redirect)
        app.router.add_get("/elsewhere", destination)
        async with TestServer(app) as server:
            client = ComfyClient(str(server.make_url("/")))
            await client.start()
            try:
                with pytest.raises(StudioError):
                    _ = [row async for row in client.stream_events("client")]
            finally:
                await client.close()
        assert touched == []
    asyncio.run(scenario())


def test_driver_client_sends_no_credentials():
    # No flag ever set a driver token; HTTPS with a server certificate works
    # and a proxy that checks credentials refuses the companion.
    with pytest.raises(TypeError):
        ComfyClient("https://driver.example:8188", bearer="private")
    seen = []

    async def stats(request):
        seen.append(request.headers.get("Authorization"))
        return web.json_response({"system": {}})

    async def scenario():
        async with driver(("GET", "/system_stats", stats)) as client:
            assert await client.request("GET", "/system_stats") == {"system": {}}
    asyncio.run(scenario())
    assert seen == [None]


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e400", "-1E+400", "1" + "0" * 400 + ".5",
                                   "9" * 300 + "e9"])
def test_finite_loads_replaces_every_nonfinite_source(token):
    assert finite_json.loads('{"value": [' + token + ', 1.5, "NaN"]}') == {"value": [None, 1.5, "NaN"]}
    assert finite_json.loads(('[' + token + ']').encode()) == [None]


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-32"])
def test_finite_loads_walks_wide_encodings(encoding):
    assert finite_json.loads('{"value": [NaN, Infinity, 2.5]}'.encode(encoding)) == {"value": [None, None, 2.5]}


def test_finite_loads_keeps_large_finite_numbers():
    assert finite_json.loads('[18446744073709551615, 1.7e308, 1e-400]') == [18446744073709551615, 1.7e308, 0.0]


def test_transport_replaces_nonfinite_numbers_with_null():
    # An API client may send "nan" or "inf" for a FLOAT input; ComfyUI stores
    # the converted value and serves it back in /queue and /history.
    history = (b'{"prompt-1": {"prompt": [0, "prompt-1", {"1": {"class_type": "Render", "inputs": {"cfg": NaN, '
               b'"denoise": Infinity, "shift": -Infinity, "scale": 1e400}}}, {}], "status": {"completed": true}, '
               b'"outputs": {}}}')
    queue = b'{"queue_running": [[0, "prompt-2", {"1": {"inputs": {"cfg": NaN}}}, {}]], "queue_pending": []}'

    async def websocket(request):
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        await socket.receive_json()
        await socket.send_str('{"type": "progress", "data": {"prompt_id": "prompt-2", "value": NaN, "max": Infinity}}')
        metadata = b'{"prompt_id": "prompt-2", "node_id": NaN, "image_type": "image/png"}'
        await socket.send_bytes(struct.pack(">II", 4, len(metadata)) + metadata + b"image")
        await socket.close()
        return socket

    async def scenario():
        async with driver(("GET", "/history", raw_json(history)), ("GET", "/queue", raw_json(queue)),
                          ("GET", "/ws", websocket)) as client:
            observed = await client.request("GET", "/history")
            assert observed["prompt-1"]["prompt"][2]["1"]["inputs"] == {"cfg": None, "denoise": None, "shift": None,
                                                                       "scale": None}
            pending = await client.request("GET", "/queue")
            assert pending["queue_running"][0][2]["1"]["inputs"]["cfg"] is None
            # Canonical encoding refuses non-finite numbers; these now store cleanly.
            canonical([observed, pending])
            messages = [row async for row in client.stream_events("client")]
        assert messages[0]["data"] == {"prompt_id": "prompt-2", "value": None, "max": None}
        assert messages[1]["type"] == "preview_frame" and messages[1]["data"]["node_id"] is None
    asyncio.run(scenario())


def test_companion_transport_does_not_load_the_comfy_node_surface():
    code = ("import sys, dgx_monarch.studio.comfy, dgx_monarch.studio.live_preview, dgx_monarch.finite_json; "
            "print(sorted(name for name in sys.modules if name.startswith('dgx_monarch.nodes')))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert result.stdout.strip() == "[]"


def test_driver_refusals_carry_status_and_cleaned_detail():
    private = "/home/user/models/private-model.safetensors"
    bodies = {
        "values": {"error": {"type": "prompt_outputs_failed_validation", "message": "m", "details": private,
                             "extra_info": {}},
                   "node_errors": {"3": {"errors": [{"type": "value_not_in_list", "message": f"Value not in list: {private}",
                                                     "details": private, "extra_info": {"input_name": "ckpt_name",
                                                                                         "received_value": private}}],
                                         "dependent_outputs": ["9"], "class_type": "CheckpointLoaderSimple"}}},
        "many": {"error": {"type": "prompt_outputs_failed_validation"},
                 "node_errors": {str(index): {"errors": [{"type": "required_input_missing",
                                                          "extra_info": {"input_name": "image\n\x1b[2J"}}],
                                              "class_type": "Node"} for index in range(70)}},
        # As ComfyUI's validate_inputs and validate_prompt write a check that raised.
        "raised": {"error": {"type": "prompt_outputs_failed_validation"},
                   "node_errors": {"4": {"class_type": "LoadImage", "errors": [
                       {"type": "exception_during_inner_validation", "message": "Exception when validating inner node",
                        "details": "the list is\nempty", "extra_info": {
                            "input_name": "images", "input_config": ["IMAGE", {}], "exception_message": "the list is\nempty",
                            "exception_type": "IndexError", "traceback": [private], "linked_node": ["3", 0]}}]},
                                   "9": {"class_type": "SaveImage", "errors": [
                       {"type": "exception_during_validation", "message": "Exception when validating node", "details": "y" * 500,
                        "extra_info": {"exception_type": "ValueError", "traceback": [private]}}]}}},
        "graph": {"error": {"type": "missing_node_type", "message": "Node 'Gone' not found.", "details": "#7",
                            "extra_info": {"node_id": "7", "class_type": "Gone", "node_title": "Gone"}},
                  "node_errors": {}},
    }
    mode = {"value": "values"}

    async def prompt(request):
        if mode["value"] == "text":
            return web.Response(text="Internal Server Error", status=500)
        if mode["value"] == "huge":
            return web.json_response({"node_errors": {}, "padding": "x" * (MAX_BODY_BYTES + 1024)}, status=400)
        return web.json_response(bodies[mode["value"]], status=400)

    async def consent(request):
        return web.json_response({"ok": False, "detail": "no pending consent\x00 for that request;\n" + "y" * 500},
                                 status=409)

    async def recycle(request):
        raise web.HTTPForbidden(text="cross-origin action refused")

    async def queue(request):
        raise web.HTTPNotFound()

    async def scenario():
        async with driver(("POST", "/prompt", prompt), ("POST", "/dgxm/consent", consent),
                          ("POST", "/dgxm/recycle", recycle), ("POST", "/queue", queue)) as client:
            async def refusal(path):
                with pytest.raises(StudioError) as caught:
                    await client.request("POST", path, {})
                assert caught.value.code == "driver_rejected" and caught.value.status == 502
                return caught.value

            error = await refusal("/prompt")
            assert "HTTP 400" in str(error) and error.upstream_status == 400
            assert error.upstream_detail == [{"node_id": "3", "class_type": "CheckpointLoaderSimple",
                                              "input_name": "ckpt_name", "type": "value_not_in_list"}]
            assert "private" not in canonical(error.upstream_detail) and error.upstream_omitted == 0
            mode["value"] = "raised"
            error = await refusal("/prompt")
            assert error.upstream_detail == [
                {"node_id": "4", "class_type": "LoadImage", "input_name": "images",
                 "type": "exception_during_inner_validation", "reason": "the list is empty"},
                {"node_id": "9", "class_type": "SaveImage", "input_name": None,
                 "type": "exception_during_validation", "reason": "y" * 231 + "... (cut)"}]
            assert "private" not in canonical(error.upstream_detail)
            mode["value"] = "many"
            error = await refusal("/prompt")
            rows = error.upstream_detail
            assert len(rows) == 64 and error.upstream_omitted == 6
            assert all(row["input_name"] == "image [2J" for row in rows)
            mode["value"] = "graph"
            assert (await refusal("/prompt")).upstream_detail == [
                {"node_id": "7", "class_type": "Gone", "input_name": None, "type": "missing_node_type"}]
            mode["value"] = "text"
            error = await refusal("/prompt")
            assert (error.upstream_status, error.upstream_detail) == (500, None)
            # A refusal stays a refusal at any size; only its detail is dropped.
            mode["value"] = "huge"
            error = await refusal("/prompt")
            assert (error.upstream_status, error.upstream_detail) == (400, None)
            error = await refusal("/dgxm/consent")
            assert error.upstream_status == 409 and error.upstream_detail.startswith("no pending consent for that request; y")
            assert len(error.upstream_detail) == 300 and all(ord(char) >= 32 for char in error.upstream_detail)
            error = await refusal("/dgxm/recycle")
            assert (error.upstream_status, error.upstream_detail) == (403, "cross-origin action refused")
            error = await refusal("/queue")
            assert (error.upstream_status, error.upstream_detail) == (404, None)
    asyncio.run(scenario())
    local = StudioError("local", "A companion refusal names no driver status.")
    assert (local.upstream_status, local.upstream_detail, local.upstream_omitted) == (None, None, 0)


def test_unreadable_driver_bodies_are_unknown_responses(monkeypatch):
    from dgx_monarch.studio import comfy

    # Since 3.14 the depth a parser accepts follows the size of the stack: tens of thousands
    # on an ordinary one. An event that is too deep needs a larger budget where the stack is larger.
    depth = 500_000
    monkeypatch.setattr(comfy, "MAX_EVENT_BYTES", 2 * depth)
    deep = b"[" * depth + b"]" * depth
    digits = b'{"value": ' + b"1" * 5000 + b"}"

    async def websocket(request):
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        await socket.receive_json()
        await socket.send_str(deep.decode())
        await socket.close()
        return socket

    async def scenario():
        async with driver(("GET", "/queue", raw_json(deep)), ("GET", "/system_stats", raw_json(digits)),
                          ("GET", "/ws", websocket)) as client:
            for path in ("/queue", "/system_stats"):
                with pytest.raises(StudioError) as caught:
                    await client.request("GET", path)
                assert caught.value.code == "driver_unknown"
            with pytest.raises(StudioError) as caught:
                _ = [row async for row in client.stream_events("client")]
            assert caught.value.code == "driver_events"
    asyncio.run(scenario())


def test_object_info_has_its_own_published_budget():
    assert schema_document()["limits"]["object_info_bytes"] == OBJECT_INFO_BYTES == 16 * 1024 * 1024
    schema = json.dumps({"Render": {"description": "d" * (MAX_BODY_BYTES + 1024)}}).encode()
    oversized = json.dumps({"Render": {"description": "d" * OBJECT_INFO_BYTES}}).encode()
    bodies = {"/object_info": schema}

    async def object_info(request):
        return web.Response(body=bodies["/object_info"], content_type="application/json")

    async def scenario():
        async with driver(("GET", "/object_info", object_info), ("GET", "/queue", raw_json(schema))) as client:
            assert set(await client.request("GET", "/object_info")) == {"Render"}
            with pytest.raises(StudioError, match=r"from /queue exceeds its 4 MiB budget") as caught:
                await client.request("GET", "/queue")
            assert caught.value.code == "driver_response_limit"
            bodies["/object_info"] = oversized
            with pytest.raises(StudioError, match=r"from /object_info exceeds its 16 MiB budget") as caught:
                await client.request("GET", "/object_info")
            assert caught.value.code == "driver_response_limit"
    asyncio.run(scenario())


def test_maintenance_routes_wait_past_the_driver_deadline_and_reads_do_not():
    """Each route's bound, read from the request the client actually makes."""
    from dgx_monarch.nodes import consent_routes, routes
    from dgx_monarch.studio import comfy

    async def scenario():
        async def answer(request):
            return web.json_response({"ok": True})

        routes_table = [("POST", "/dgxm/recycle", answer), ("POST", "/dgxm/consent", answer),
                        ("GET", "/dgxm/consents", answer), ("GET", "/queue", answer),
                        ("POST", "/prompt", answer), ("POST", "/free", answer)]
        async with driver(*routes_table) as client:
            seen = {}
            original = client.session.request

            def recording(method, url, **kwargs):
                seen[(method, url.removeprefix(client.origin))] = kwargs["timeout"].total
                return original(method, url, **kwargs)
            client.session.request = recording
            for method, path, _handler in routes_table:
                await client.request(method, path, {} if method == "POST" else None)
        return seen

    seen = asyncio.run(scenario())
    long = routes._RECYCLE_TIMEOUT_S + comfy.MAINTENANCE_MARGIN_S
    assert seen == {("POST", "/api/dgxm/recycle"): long, ("POST", "/api/dgxm/consent"): long,
                    ("GET", "/api/dgxm/consents"): 20.0, ("GET", "/api/queue"): 20.0,
                    ("POST", "/api/prompt"): 20.0, ("POST", "/api/free"): 20.0}
    # One deadline for the reset and for a clear-and-retry accept, read from the same value.
    assert comfy.RECYCLE_HTTP_DEADLINE_S == routes._RECYCLE_TIMEOUT_S
    assert comfy.MAINTENANCE_MARGIN_S >= 10.0
    assert long > consent_routes._ACTION_TIMEOUT_S


def test_a_slow_reset_is_the_driver_answer_and_only_a_lost_one_is_unknown(monkeypatch):
    """The same contract on a scaled clock: reads 0.3 s, the reset deadline 0.6 s plus 0.6 s."""
    from dgx_monarch.studio import comfy

    monkeypatch.setattr(comfy, "REQUEST_TIMEOUT_S", 0.3)
    monkeypatch.setattr(comfy, "RECYCLE_HTTP_DEADLINE_S", 0.6)
    monkeypatch.setattr(comfy, "MAINTENANCE_MARGIN_S", 0.6)
    delay = {"/dgxm/recycle": 0.5, "/queue": 0.5}

    async def scenario():
        def slow(path):
            async def handler(request):
                await asyncio.sleep(delay[path])
                return web.json_response({"ok": True, "status": "recycled"})
            return handler

        async with driver(("POST", "/dgxm/recycle", slow("/dgxm/recycle")),
                          ("GET", "/queue", slow("/queue"))) as client:
            # Longer than any read may take, inside the driver's reset deadline: the driver's answer.
            assert await client.request("POST", "/dgxm/recycle", {}) == {"ok": True, "status": "recycled"}
            with pytest.raises(StudioError) as read:
                await client.request("GET", "/queue")
            assert read.value.code == "driver_unknown"
            # Past the deadline and its margin the answer is lost, so the outcome stays unknown.
            delay["/dgxm/recycle"] = 1.5
            with pytest.raises(StudioError) as lost:
                await client.request("POST", "/dgxm/recycle", {})
            assert lost.value.code == "driver_unknown"
    asyncio.run(scenario())
