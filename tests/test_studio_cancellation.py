"""Cancellation retries reconcile one durable intent and never repeat a mutator."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from dgx_monarch.studio.cancellation import cancel_job, reserve
from dgx_monarch.studio.comfy import ComfyClient
from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.jobs import Jobs
from dgx_monarch.studio.store import Store


def owner(store, client):
    async def reconcile(*, telemetry=True):
        pass
    return SimpleNamespace(store=store, client=client, reconcile=reconcile)


def job(store, identity="job", state="queued"):
    return store.create("jobs", {"id": identity, "state": state, "prompt_id": "prompt-" + identity,
                                  "submission": {"original": True}})


def test_a_cancel_and_a_live_event_pass_a_telemetry_read_that_waits_for_a_silent_worker(tmp_path):
    """The driver answers the telemetry only after 10 seconds when a Worker is silent, which is when a user cancels."""
    class Driver:
        history_limit = 200

        def __init__(self):
            self.calls, self.asked, self.answer = [], asyncio.Event(), asyncio.Event()

        async def request(self, method, path, data=None):
            self.calls.append(path)
            if path == "/dgxm/telemetry":
                self.asked.set()
                await self.answer.wait()
            return {"queue_running": [[1, "prompt-job", {}, {}, []]], "queue_pending": []} if path == "/queue" else {}

        async def cancel_prompt(self, prompt_id):
            self.calls.append("cancel " + prompt_id)
            return {"cancelled": True}

        async def stream_events(self, _client_id):
            yield {"type": "progress", "data": {"prompt_id": "prompt-job", "value": 3, "max": 20, "node": "5"}}
            await asyncio.Event().wait()

    async def scenario():
        store, driver = Store(tmp_path / "state"), Driver()
        job(store, state="running")
        jobs = Jobs(store, driver)
        observer = asyncio.create_task(jobs.reconcile())
        await driver.asked.wait()
        watcher = asyncio.create_task(jobs.watch_events())
        try:
            async with asyncio.timeout(5):
                while not store.get("jobs", "job").get("progress"):
                    await asyncio.sleep(0.01)
                await jobs.cancel("job", {"confirmed": True, "idempotency_key": "now"})
            assert not observer.done() and driver.calls.count("/dgxm/telemetry") == 1
            assert driver.calls[-1] == "cancel prompt-job"
        finally:
            driver.answer.set()
            await observer
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        assert jobs.driver["state"] == jobs.telemetry["state"] == "connected"
        store.close()
    asyncio.run(scenario())


@pytest.mark.parametrize("atomic", [True, False])
def test_concurrent_cancellation_keys_share_one_driver_dispatch(tmp_path, atomic):
    async def scenario():
        store = Store(tmp_path / "state")
        job(store)
        started, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def dispatch(*args):
            calls.append(args)
            value = store.get("jobs", "job")
            intent = store.get("job_cancellations", value["cancellation_intent_id"])
            assert intent["state"] == "unknown" and intent["prompt_id"] == "prompt-job"
            assert value["state"] == "cancel_requested"
            started.set()
            await release.wait()
            return {"cancelled": True}

        client = SimpleNamespace(**({"cancel_prompt": dispatch} if atomic else {"request": dispatch}))
        selected = owner(store, client)
        request = {"confirmed": True, "idempotency_key": "first"}
        task = asyncio.create_task(cancel_job(selected, "job", request))
        await started.wait()
        try:
            repeated = await cancel_job(selected, "job", request)
            fresh_key = await cancel_job(selected, "job", {**request, "idempotency_key": "second"})
            assert repeated["cancellation_intent_id"] == fresh_key["cancellation_intent_id"]
            assert len(calls) == 1
        finally:
            release.set()
            result = await task
        assert result["cancellation"]["completion"] == "awaiting_driver_evidence"
        assert result["submission"] == {"original": True}
        assert calls == ([("prompt-job",)] if atomic else [("POST", "/queue", {"delete": ["prompt-job"]})])
        store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("outcome", ["network", "cancelled", "malformed"])
def test_ambiguous_cancellation_survives_reopen_without_redispatch(tmp_path, outcome):
    async def scenario():
        store = Store(tmp_path / "state")
        job(store)
        calls = []

        async def dispatch(prompt):
            calls.append(prompt)
            if outcome == "network":
                raise StudioError("driver_timeout", "unknown", 502)
            if outcome == "cancelled":
                raise asyncio.CancelledError
            return None

        selected = owner(store, SimpleNamespace(cancel_prompt=dispatch))
        request = {"confirmed": True, "idempotency_key": "stable"}
        with pytest.raises(asyncio.CancelledError if outcome == "cancelled" else StudioError):
            await cancel_job(selected, "job", request)
        result = store.get("jobs", "job")
        assert result["state"] == "unknown" and result["cancellation"]["prompt_id"] == "prompt-job"
        store.close()
        store = Store(tmp_path / "state")
        selected = owner(store, SimpleNamespace(cancel_prompt=dispatch))
        for key in ("stable", "new"):
            recovered = await cancel_job(selected, "job", {**request, "idempotency_key": key})
            assert recovered["cancellation_intent_id"] == result["cancellation_intent_id"]
        assert calls == ["prompt-job"]
        store.close()

    asyncio.run(scenario())


def test_key_binds_job_and_payload_and_confirmation_is_required(tmp_path):
    async def scenario():
        store = Store(tmp_path / "state")
        job(store, state="succeeded")
        job(store, "other", state="succeeded")
        selected = owner(store, object())
        request = {"confirmed": True, "idempotency_key": "stable"}
        assert (await cancel_job(selected, "job", request))["state"] == "succeeded"
        for identity, payload in (("other", request), ("job", {**request, "extra": "changed"})):
            with pytest.raises(StudioError, match="different request"):
                await cancel_job(selected, identity, payload)
        with pytest.raises(StudioError, match="confirmation"):
            await cancel_job(selected, "job", {"idempotency_key": "stable"})
        store.close()

    asyncio.run(scenario())


def test_legacy_pending_cancellation_and_keyless_calls_never_redispatch(tmp_path):
    async def scenario():
        store = Store(tmp_path / "state")
        job(store, state="cancel_requested")
        selected = owner(store, object())
        first = await cancel_job(selected, "job", {"confirmed": True})
        second = await cancel_job(selected, "job", {"confirmed": True})
        assert first["cancellation_intent_id"] == second["cancellation_intent_id"]
        intent = store.get("job_cancellations", first["cancellation_intent_id"])
        assert intent["dispatch_reserved"] is False and intent["state"] == "unknown"
        store.close()

    asyncio.run(scenario())


def test_nonatomic_driver_cannot_cancel_running_job(tmp_path):
    async def scenario():
        store = Store(tmp_path / "state")
        job(store, state="running")
        with pytest.raises(StudioError, match="atomic prompt cancellation is unavailable"):
            await cancel_job(owner(store, object()), "job", {"confirmed": True})
        assert store.all("job_cancellations") == []
        store.close()

    asyncio.run(scenario())


def test_failed_intent_transaction_does_not_consume_key_or_job(tmp_path, monkeypatch):
    store = Store(tmp_path / "state")
    job(store)

    def fail(*args):
        raise OSError("synthetic event failure")

    monkeypatch.setattr(store, "_event", fail)
    with pytest.raises(OSError, match="event failure"):
        reserve(store, "job", "key", {"confirmed": True}, scoped=True)
    assert store.request("job_cancellations", "key", {"confirmed": True}) is None
    assert "cancellation_intent_id" not in store.get("jobs", "job")
    assert store.all("job_cancellations") == []
    store.close()


def test_distinct_connections_reserve_only_one_dispatch(tmp_path):
    first, second = Store(tmp_path / "state"), Store(tmp_path / "state")
    job(first)
    barrier = threading.Barrier(2)

    def attempt(store, key):
        barrier.wait(timeout=5)
        return reserve(store, "job", key, {"key": key}, scoped=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(attempt, store, key) for store, key in ((first, "one"), (second, "two"))]
        results = [future.result(timeout=10) for future in futures]
    assert sum(result[1] for result in results) == 1
    assert results[0][0]["id"] == results[1][0]["id"]
    first.close()
    second.close()


def test_crash_after_reservation_never_grants_redispatch(tmp_path):
    store = Store(tmp_path / "state")
    job(store)
    intent, dispatch = reserve(store, "job", "original", {"original": True}, scoped=True)
    assert dispatch
    store.close()  # Simulate death before a driver result can be recorded.

    async def scenario():
        store = Store(tmp_path / "state")

        async def forbidden(*args):
            pytest.fail("orphaned reservation granted duplicate cancellation")

        value = await cancel_job(owner(store, SimpleNamespace(cancel_prompt=forbidden)), "job",
                                 {"confirmed": True, "idempotency_key": "new"})
        assert value["cancellation_intent_id"] == intent["id"]
        assert value["cancellation"]["completion"] == "unknown"
        store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("outcome", ["negative", "transport"])
def test_a_job_that_finished_during_its_cancel_keeps_its_state_and_records_the_outcome(tmp_path, outcome):
    # The job and its intent tell one story: the cancel's outcome is written beside the finished state.
    async def scenario():
        store = Store(tmp_path / "state")
        job(store, state="running")

        async def scoped(prompt):
            store.update("jobs", "job", {"state": "succeeded"})  # a reconcile cycle settled it meanwhile
            if outcome == "negative":
                return {"cancelled": False}
            raise StudioError("driver_unknown", "The driver did not return a complete response.", 503)

        with pytest.raises(StudioError) if outcome == "transport" else _nothing():
            await cancel_job(owner(store, SimpleNamespace(cancel_prompt=scoped)), "job",
                             {"confirmed": True, "idempotency_key": "k"})
        value = store.get("jobs", "job")
        intent = store.get("job_cancellations", value["cancellation_intent_id"])
        store.close()
        return value, intent

    value, intent = asyncio.run(scenario())
    assert value["state"] == "succeeded"
    if outcome == "negative":
        assert value["cancellation"]["completion"] == intent["completion"] == "not_dispatched"
        assert value["cancellation"]["receipt"] == intent["receipt"] == {"cancelled": False}
    else:
        assert value["cancellation"]["completion"] == "unknown" and value["cancellation"]["code"] == "driver_unknown"
        assert intent["state"] == "unknown" and intent["error"] == "driver_unknown"


class _nothing:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def route_missing(status=404):
    exc = StudioError("driver_rejected", f"Driver returned HTTP {status}; inspect its local diagnostics.", 502)
    exc.upstream_status = status  # as the driver transport raises it
    return exc


@pytest.mark.parametrize("page_files", [True, False], ids=["comfyui", "no_page_files"])
def test_a_driver_without_the_cancel_route_gets_a_queue_deletion_over_http(tmp_path, page_files):
    """ComfyUI's route for its page files covers every path and takes no POST, so the missing route reads 405."""
    async def scenario():
        deleted, answers = [], []

        async def queue(request):
            deleted.append(await request.json())
            return web.json_response({})

        async def one_job(request):
            return web.json_response({"id": request.match_info["job_id"]})

        @web.middleware
        async def record(request, handler):
            try:
                return await handler(request)
            except web.HTTPException as exc:
                answers.append((request.method, exc.status))
                raise

        app = web.Application(middlewares=[record])
        app.router.add_post("/api/queue", queue)
        app.router.add_get("/api/jobs/{job_id}", one_job)
        if page_files:
            (tmp_path / "web").mkdir()
            app.router.add_static("/", tmp_path / "web")
        store = Store(tmp_path / "state")
        job(store)
        async with TestServer(app) as server:
            client = ComfyClient(str(server.make_url("/")))
            await client.start()
            try:
                result = await cancel_job(owner(store, client), "job", {"confirmed": True, "idempotency_key": "first"})
            finally:
                await client.close()
        store.close()
        return deleted, answers, result

    deleted, answers, result = asyncio.run(scenario())
    assert answers == [("POST", 405 if page_files else 404)]
    assert deleted == [{"delete": ["prompt-job"]}]
    assert result["cancellation_scope"] == "queued_only"
    assert result["cancellation"]["receipt"] == {"deletion_requested": True, "scoped_route": "unavailable"}


@pytest.mark.parametrize("status", [404, 405])
def test_missing_scoped_route_falls_back_to_queue_delete_for_a_queued_job(tmp_path, status):
    async def scenario():
        store = Store(tmp_path / "state")
        job(store)
        calls = []

        async def scoped(prompt):
            calls.append(("CANCEL", prompt))
            raise route_missing(status)

        async def request(method, path, data=None):
            calls.append((method, path, data))
            return {}
        selected = owner(store, SimpleNamespace(cancel_prompt=scoped, request=request))
        result = await cancel_job(selected, "job", {"confirmed": True, "idempotency_key": "first"})
        assert calls == [("CANCEL", "prompt-job"), ("POST", "/queue", {"delete": ["prompt-job"]})]
        # A queue deletion proves nothing was removed, so the job reads unknown until the driver shows it gone.
        assert result["state"] == "unknown" and result["cancellation_scope"] == "queued_only"
        assert result["cancellation"]["receipt"] == {"deletion_requested": True, "scoped_route": "unavailable"}
        intent = store.get("job_cancellations", result["cancellation_intent_id"])
        assert intent["state"] == "acknowledged" and intent["scope"] == "queued_only"
        assert selected.scoped_cancel_missing_since is not None
        store.close()

    asyncio.run(scenario())


def test_a_missing_scoped_route_is_asked_again_after_a_pause(tmp_path, monkeypatch):
    # ComfyUI updated under a running Studio gains the route; one 404 must not refuse running cancels for good.
    from dgx_monarch.studio import cancellation

    now = [1000.0]
    monkeypatch.setattr(cancellation, "_clock", lambda: now[0])

    async def scenario():
        store = Store(tmp_path / "state")
        job(store, "queued-job")
        job(store, "running-job", state="running")
        calls, route = [], {"present": False}

        async def scoped(prompt):
            calls.append(("CANCEL", prompt))
            if not route["present"]:
                raise route_missing()
            return {"cancelled": True}

        async def request(method, path, data=None):
            calls.append((method, path, data))
            return {}
        selected = owner(store, SimpleNamespace(cancel_prompt=scoped, request=request))
        await cancel_job(selected, "queued-job", {"confirmed": True, "idempotency_key": "first"})
        route["present"] = True  # the driver was updated
        now[0] += cancellation.SCOPED_ROUTE_RECHECK_S - 1
        with pytest.raises(StudioError, match="atomic prompt cancellation is unavailable"):
            await cancel_job(selected, "running-job", {"confirmed": True, "idempotency_key": "second"})
        now[0] += 2
        result = await cancel_job(selected, "running-job", {"confirmed": True, "idempotency_key": "third"})
        assert result["cancellation_scope"] == "atomic_prompt" and result["cancellation"]["receipt"] == {"cancelled": True}
        assert calls[-1] == ("CANCEL", "prompt-running-job")
        store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("status", [404, 405])
def test_missing_scoped_route_for_a_running_job_spends_neither_key_nor_intent(tmp_path, status):
    async def scenario():
        store = Store(tmp_path / "state")
        job(store, state="running")
        calls = []

        async def scoped(prompt):
            calls.append(("CANCEL", prompt))
            raise route_missing(status)

        async def request(method, path, data=None):
            calls.append((method, path, data))
            return {}
        selected = owner(store, SimpleNamespace(cancel_prompt=scoped, request=request))
        request_body = {"confirmed": True, "idempotency_key": "first"}
        with pytest.raises(StudioError) as caught:
            await cancel_job(selected, "job", request_body)
        assert caught.value.code == "cancellation_scope" and caught.value.status == 409
        assert calls == [("CANCEL", "prompt-job")]
        value = store.get("jobs", "job")
        assert value["state"] == "running"
        assert not {"cancellation_intent_id", "cancellation", "cancellation_scope"} & set(value)
        assert store.all("job_cancellations") == []
        assert store.request("job_cancellations", "first", {**request_body, "job_id": "job", "action": "cancel"}) is None
        # The same key is evaluated again, now against the known route set.
        with pytest.raises(StudioError, match="atomic prompt cancellation is unavailable"):
            await cancel_job(selected, "job", request_body)
        assert calls == [("CANCEL", "prompt-job")]
        store.close()

    asyncio.run(scenario())


def test_other_scoped_route_failures_keep_the_durable_unknown_intent(tmp_path):
    async def scenario():
        store = Store(tmp_path / "state")
        job(store)

        async def scoped(prompt):
            exc = StudioError("driver_rejected", "Driver returned HTTP 500.", 502)
            exc.upstream_status = 500
            raise exc
        selected = owner(store, SimpleNamespace(cancel_prompt=scoped))
        with pytest.raises(StudioError):
            await cancel_job(selected, "job", {"confirmed": True, "idempotency_key": "first"})
        value = store.get("jobs", "job")
        assert value["state"] == "unknown" and value["cancellation"]["code"] == "driver_rejected"
        assert value["cancellation"]["reserved_state"] == "queued"
        store.close()

    asyncio.run(scenario())


def test_a_released_intent_frees_every_key_that_joined_it(tmp_path):
    """A waits on the scoped route, B joins its intent, the route is missing."""
    async def scenario():
        store = Store(tmp_path / "state")
        job(store, state="running")
        started, answer = asyncio.Event(), asyncio.Event()
        calls = []

        async def scoped(prompt):
            calls.append(("CANCEL", prompt))
            started.set()
            await answer.wait()
            raise route_missing()

        async def request(method, path, data=None):
            calls.append((method, path, data))
            return {}
        selected = owner(store, SimpleNamespace(cancel_prompt=scoped, request=request))
        first = {"confirmed": True, "idempotency_key": "first"}
        second = {"confirmed": True, "idempotency_key": "second"}
        task = asyncio.create_task(cancel_job(selected, "job", first))
        await started.wait()
        joined = await cancel_job(selected, "job", second)
        assert joined["state"] == "cancel_requested"
        answer.set()
        with pytest.raises(StudioError) as caught:
            await task
        assert caught.value.code == "cancellation_scope"
        value = store.get("jobs", "job")
        assert value["state"] == "running"
        assert not {"cancellation_intent_id", "cancellation", "cancellation_scope"} & set(value)
        assert store.all("job_cancellations") == []
        # Neither key points at the released intent: each is unspent, so neither replay says not_found.
        for body in (first, second):
            binding = {**body, "job_id": "job", "action": "cancel"}
            assert store.request("job_cancellations", body["idempotency_key"], binding) is None
        for body in (first, second):
            with pytest.raises(StudioError, match="atomic prompt cancellation is unavailable") as replay:
                await cancel_job(selected, "job", body)
            assert replay.value.code == "cancellation_scope"
        assert calls == [("CANCEL", "prompt-job")]
        store.close()

    asyncio.run(scenario())
