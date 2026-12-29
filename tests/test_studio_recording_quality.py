"""Recording append remains valid JSONL across external file boundaries."""
from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import closing
from types import SimpleNamespace

import pytest

from dgx_monarch.studio import management
from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.management import Management, recording_bytes
from dgx_monarch.studio.store import Store


class Driver:
    origin = "http://127.0.0.1:8188"

    async def request(self, method, path):
        assert (method, path) == ("GET", "/dgxm/telemetry")
        return {"render": {"active": False}, "workers": [], "driver_host": {"host": "fake"}}


@pytest.mark.parametrize("ending", ["", "\n", "\r\n"])
def test_append_preserves_replayable_jsonl_and_exact_digest(tmp_path, ending):
    path = tmp_path / "external.jsonl"
    prior = ('{"t":1}' + ending).encode()
    path.write_bytes(prior)
    path.chmod(0o600)
    with closing(Store(tmp_path / "state")) as store:
        adapter = Management(store, Driver(), None, None)
        parameters, plan = adapter.preview("top.record", {"path": str(path), "samples": 1, "interval_s": 0.1})
        store.create("operations", {"id": "operation", "state": "applying"})
        state, receipt = asyncio.run(adapter.record(parameters, "operation", plan))
        raw = recording_bytes(path)
        assert state == "succeeded" and raw.startswith(prior)
        assert len(raw.splitlines()) == receipt["samples"] == 2
        assert receipt["bytes"] == len(raw)
        assert receipt["sha256"] == hashlib.sha256(raw).hexdigest()
        _, replay_plan = adapter.preview("top.replay", {"recording_id": receipt["recording_id"]})
        state, replay = adapter.replay(replay_plan)
        assert state == "succeeded" and len(replay["samples"]) == 2
        assert json.loads(raw.splitlines()[0]) == {"t": 1}


def test_missing_newline_separator_counts_against_budget_without_partial_write(tmp_path, monkeypatch):
    path = tmp_path / "external.jsonl"
    prior = b'{"t":1}'
    path.write_bytes(prior)
    path.chmod(0o600)
    monkeypatch.setattr(management.RecordedPoller, "tick", lambda self: {"t": 2, "events": []})
    class SmallDriver(Driver):
        async def request(self, method, path):
            return {"ok": True}
    # Without accounting for the required separator this sample just fits.
    sample = b'{"events":[],"source_telemetry":{"ok":true},"t":2}\n'
    monkeypatch.setattr(management, "RECORD_BYTES", len(prior) + len(sample))
    with closing(Store(tmp_path / "state")) as store:
        adapter = Management(store, SmallDriver(), None, None)
        parameters, plan = adapter.preview("top.record", {"path": str(path), "samples": 1, "interval_s": 0.1})
        store.create("operations", {"id": "operation", "state": "applying"})
        state, receipt = asyncio.run(adapter.record(parameters, "operation", plan))
        assert state == "unknown" and receipt["samples"] == 1
        assert path.read_bytes() == prior
        assert receipt["bytes"] == len(prior)
        assert receipt["sha256"] == hashlib.sha256(prior).hexdigest()


def test_a_recording_that_meets_its_byte_limit_says_so(tmp_path, monkeypatch):
    class WideDriver(Driver):
        async def request(self, method, path):
            return {**await super().request(method, path), "timings": "x" * 90_000}

    async def no_wait(seconds):
        assert seconds == 1

    monkeypatch.setattr(management.asyncio, "sleep", no_wait)
    with closing(Store(tmp_path / "state")) as store:
        adapter = Management(store, WideDriver(), None, None)
        parameters, plan = adapter.preview("top.record", {})
        assert parameters["samples"] == 60 and plan["byte_limit"] == management.RECORD_BYTES
        store.create("operations", {"id": "operation", "state": "applying"})
        state, receipt = asyncio.run(adapter.record(parameters, "operation", plan))
        kept = receipt["samples"]
        assert state == "unknown" and receipt["complete"] is False and 40 < kept < 47
        assert receipt["stop_reason"] == "byte_limit"
        assert receipt["message"] == f"The recording reached its 4 MiB limit after {kept} of 60 samples; it keeps those."
        assert store.get("operations", "operation")["receipt"] == receipt
        assert store.get("recordings", receipt["recording_id"])["stop_reason"] == "byte_limit"
        _, replay_plan = adapter.preview("top.replay", {"recording_id": receipt["recording_id"]})
        assert len(adapter.replay(replay_plan)[1]["samples"]) == kept
        # A recording that ends on its own count gives no such reason.
        parameters, plan = adapter.preview("top.record", {"samples": 2})
        state, receipt = asyncio.run(adapter.record(parameters, "operation", plan))
        assert state == "succeeded" and not {"stop_reason", "message"} & set(receipt)


def test_append_refuses_changed_review_before_inserting_separator(tmp_path):
    path = tmp_path / "external.jsonl"
    path.write_bytes(b'{"t":1}')
    path.chmod(0o600)
    with closing(Store(tmp_path / "state")) as store:
        adapter = Management(store, Driver(), None, None)
        parameters, plan = adapter.preview("top.record", {"path": str(path), "samples": 1, "interval_s": 0.1})
        path.write_bytes(b'{"t":3}')
        store.create("operations", {"id": "operation", "state": "applying"})
        with pytest.raises(StudioError, match="changed after review"):
            asyncio.run(adapter.record(parameters, "operation", plan))
        assert path.read_bytes() == b'{"t":3}'


def test_a_repeated_reading_keeps_its_rate_for_the_recordings_own_interval(tmp_path, monkeypatch):
    # A Worker busy with a render does not answer, so the driver sends its last reading again.
    from dgx_monarch.tui import data

    now = [100.0]
    monkeypatch.setattr(data, "time", SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0]))
    readings = [(0.0, 0.0), (5.0, 10e9), (5.0, 10e9)]

    class Rails(Driver):
        async def request(self, method, path):
            at, count = readings.pop(0)
            return {**await super().request(method, path), "driver_host": {
                "host": "fake", "rails_m": at, "rails": {"r0": {"rx_bytes": count, "tx_bytes": 0}}}}

    async def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(management.asyncio, "sleep", sleep)
    with closing(Store(tmp_path / "state")) as store:
        adapter = Management(store, Rails(), None, None)
        parameters, plan = adapter.preview("top.record", {"samples": 3, "interval_s": 5})
        store.create("operations", {"id": "operation", "state": "applying"})
        state, receipt = asyncio.run(adapter.record(parameters, "operation", plan))
        _, replay_plan = adapter.preview("top.replay", {"recording_id": receipt["recording_id"]})
        ticks = adapter.replay(replay_plan)[1]["samples"]
    assert state == "succeeded"
    assert [tick["hosts"]["fake"]["rails"]["r0"]["rx_gbs"] for tick in ticks] == [None, 2.0, 2.0]


def test_a_recording_holds_each_event_of_the_driver_once(tmp_path, monkeypatch):
    """The driver sends its whole tail of events with every reading; a replay draws what each sample holds."""
    gate = {"t": 90.0, "kind": "gate", "verdict": "PASS"}

    class Tail(Driver):
        async def request(self, method, path):
            return {**await super().request(method, path), "events": [gate]}

    async def sleep(_seconds):
        return None

    monkeypatch.setattr(management.asyncio, "sleep", sleep)
    with closing(Store(tmp_path / "state")) as store:
        adapter = Management(store, Tail(), None, None)
        parameters, plan = adapter.preview("top.record", {"samples": 3, "interval_s": 5})
        store.create("operations", {"id": "operation", "state": "applying"})
        _state, receipt = asyncio.run(adapter.record(parameters, "operation", plan))
        _, replay_plan = adapter.preview("top.replay", {"recording_id": receipt["recording_id"]})
        ticks = adapter.replay(replay_plan)[1]["samples"]
    assert [[event["kind"] for event in tick["events"]] for tick in ticks] == [["gate"], [], []]


def test_a_replay_keeps_more_samples_than_the_live_view_does(tmp_path):
    from dgx_monarch.tui.data import RingStore

    count = RingStore().ticks.maxlen + 400
    path = tmp_path / "long.jsonl"
    path.write_text("".join(f'{{"t":{at}}}\n' for at in range(count)))
    path.chmod(0o600)
    with closing(Store(tmp_path / "state")) as store:
        adapter = Management(store, Driver(), None, None)
        _, plan = adapter.preview("top.replay", {"path": str(path)})
        ticks = adapter.replay(plan)[1]["samples"]
    assert (len(ticks), ticks[0]["t"]) == (count, 0)
