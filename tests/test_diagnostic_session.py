"""Finite captures remain advisory, private, sanitized and explicit about gaps."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from dgx_monarch import diagnostic_session as sessions
from dgx_monarch import runtime_diagnostics
from dgx_monarch.cli import diagnostics_command


def _payload(capture, *, sequence=1, worker=False, private_text="private prompt"):
    identity = {"source_manifest_sha256": "a" * 64, "transport_sha256": "b" * 64,
                "torchmonarch": "0.7.0", "torch": "2.12.0", "dgx_monarch": "1.2.0",
                "path": private_text}
    block = {"schema": 1, "available": True, "sequence": sequence, "process_nonce": "c" * 32, "recent": [{
        "sequence": sequence, "phase": "collect", "outcome": "ok", "return_mode": "message",
        "duration_s": 0.02, "finished_at": capture.started_at + 0.01, "token": private_text}]}
    payload = {"diagnostics": block, "diagnostic_identity": identity, "prompt": private_text}
    if worker:
        payload["workers"] = [{"diagnostics": block, "diagnostic_identity": identity,
                               "rank": 0, "world": 1, "nccl": True, "models": [private_text]}]
    return payload


def test_capture_sanitizes_all_streams_and_keeps_runtime_identity(tmp_path):
    capture = sessions.Capture()
    capture.ingest(_payload(capture, worker=True))
    path = capture.export(tmp_path / "capture.json")
    content = path.read_text()
    assert "private prompt" not in content
    assert os.stat(path).st_mode & 0o777 == 0o600
    report = json.loads(content)
    assert len(report["traceEvents"]) == 2
    assert report["identities"]["worker-0"]["torchmonarch"] == "0.7.0"
    assert report["topology"] == [{"participant": "worker-0", "rank": 0, "world": 1, "nccl": True}]
    assert report["capture"]["partial"] is False


def test_partial_start_worker_loss_and_stale_snapshots_are_preserved():
    capture = sessions.Capture()
    capture.ingest({"telemetry_error": "private network error"})
    capture.ingest(_payload(capture, worker=True))
    capture.ingest(_payload(capture, sequence=3))
    report = capture.report()
    assert report["capture"]["partial"] is True
    assert report["capture"]["gaps"] == {"stale_snapshot": 1, "ring_evicted": 1, "collector_missing": 1}
    assert len(report["traceEvents"]) == 3


@pytest.mark.parametrize("marker", ["status_poll", "status_error", "telemetry_error"])
def test_stale_workers_leave_valid_driver_events_and_explicit_coverage_gap(marker):
    capture = sessions.Capture()
    payload = _payload(capture, worker=True)
    if marker == "status_poll":
        payload["status_poll"] = {"fresh": False}
    else:
        payload["workers"][0][marker] = "failed"
    capture.ingest(payload)
    report = capture.report()
    assert [event["pid"] for event in report["traceEvents"]] == ["driver"]
    assert report["topology"] == []
    assert report["capture"]["gaps"]["stale_worker"] == 1
    assert report["capture"]["partial"] is True


def test_event_limit_retains_partial_capture(tmp_path):
    capture = sessions.Capture(max_events=1)
    capture.ingest(_payload(capture, worker=True))
    assert capture.done
    assert capture.report()["capture"]["stop_reason"] == "event_limit"
    assert len(capture.report()["traceEvents"]) == 1
    assert capture.export(tmp_path / "limited.json").stat().st_size <= capture.max_bytes


def test_a_capture_that_stopped_takes_no_later_stream_and_keeps_its_first_reason():
    """Once one stream meets a bound, the snapshot's later streams add nothing:
    a smaller worker event that would still fit is not kept, and the reason the
    capture names is the bound it met first."""
    def payload(capture, driver_duration, worker_duration):
        identity = {"source_manifest_sha256": "a" * 64}

        def block(duration):
            return {"schema": 1, "available": True, "sequence": 1, "recent": [{
                "sequence": 1, "phase": "collect", "outcome": "ok", "return_mode": "message",
                "duration_s": duration, "finished_at": capture.started_at + 1.0}]}
        return {"diagnostics": block(driver_duration), "diagnostic_identity": identity,
                "workers": [{"diagnostics": block(worker_duration), "diagnostic_identity": identity,
                             "rank": 0, "world": 1}]}

    long, short = 0.123456789123, 0.5
    probe = sessions.Capture(max_bytes=65_536)
    probe.ingest(payload(probe, long, short))
    driver_cost, worker_cost = (
        len(json.dumps(event, separators=(",", ":")).encode()) + 1
        for event in probe.report()["traceEvents"])
    assert driver_cost > worker_cost  # the case: the second stream's event is smaller

    capture = sessions.Capture(max_bytes=65_536)
    capture._event_bytes = capture.max_bytes // 2 - worker_cost  # room for the worker's alone
    capture.ingest(payload(capture, long, short))
    report = capture.report()
    assert report["traceEvents"] == []
    assert report["capture"]["stop_reason"] == "byte_limit"


def test_missing_identity_is_partial_not_a_runtime_attestation():
    capture = sessions.Capture()
    payload = _payload(capture)
    payload.pop("diagnostic_identity")
    capture.ingest(payload)
    assert capture.report()["capture"]["identity_coverage"] == "partial"
    assert capture.report()["capture"]["partial"] is True


def test_old_events_and_repeated_snapshots_are_not_replayed():
    capture = sessions.Capture()
    payload = _payload(capture)
    payload["diagnostics"]["recent"][0]["finished_at"] = capture.started_at - 1
    capture.ingest(payload)
    capture.ingest(_payload(capture, sequence=2))
    capture.ingest(_payload(capture, sequence=2))
    assert len(capture.report()["traceEvents"]) == 1


def test_a_row_above_the_cursor_is_new_whatever_its_clock_says():
    """A later snapshot's new sequence is a new phase, also where the snapshot has no time of its own."""
    capture = sessions.Capture()
    capture.ingest(_payload(capture, worker=True))
    later = _payload(capture, sequence=2, worker=True)
    later["workers"][0]["diagnostics"]["recent"][0]["finished_at"] = capture.started_at - 10
    capture.ingest(later)
    report = capture.report()
    assert [event["pid"] for event in report["traceEvents"]] == ["driver", "worker-0", "driver", "worker-0"]
    assert report["capture"]["gaps"] == {} and report["capture"]["partial"] is False


@pytest.mark.parametrize(("skew", "step"), [
    (0.0, 0.0), (-10.0, 0.0), (-4000.0, 0.0), (10.0, 0.0), (0.0, 10.0), (-10.0, 10.0), (10.0, -10.0)])
def test_a_box_whose_clock_differs_neither_loses_nor_adds_a_phase(monkeypatch, skew, step):
    """Real measurement stores on two boxes: the Worker's clock is ``skew`` seconds off this one.

    A time server sets both clocks by ``step`` seconds after a phase ended and before the
    snapshot that first shows it.
    """
    clock = _Clock()
    stores = {"driver": runtime_diagnostics.PhaseMeasurements(),
              "worker": runtime_diagnostics.PhaseMeasurements()}
    offsets = {"driver": 0.0, "worker": skew}

    def on(box, call, *args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(runtime_diagnostics, "time", SimpleNamespace(
                time=lambda: clock.time() + offsets[box], monotonic=clock.monotonic))
            return getattr(stores[box], call)(*args, **kwargs)

    def both_record():
        for box in stores:
            assert on(box, "record", "compute", 0.02, return_mode="message")

    def payload():
        identity = {"source_manifest_sha256": "a" * 64, "transport_sha256": "b" * 64,
                    "torchmonarch": "0.8.0", "dgx_monarch": "1.5.0"}
        return {"diagnostics": on("driver", "snapshot"), "diagnostic_identity": identity,
                "workers": [{"diagnostics": on("worker", "snapshot"), "diagnostic_identity": identity}]}

    both_record()  # finished 5 s before the capture starts: never part of it
    clock.sleep(5.0)
    monkeypatch.setattr(sessions, "time", clock)
    capture = sessions.Capture(duration_s=8)
    for turn in range(3):  # the first of these finishes before the first snapshot
        clock.sleep(0.25)
        both_record()
        if turn == 1:
            offsets = {box: offset + step for box, offset in offsets.items()}
        clock.sleep(0.25)
        capture.ingest(payload())
    report = capture.report()
    assert [event["pid"] for event in report["traceEvents"]] == ["driver", "worker-0"] * 3
    assert report["capture"]["gaps"] == {} and report["capture"]["partial"] is False


def test_same_version_new_process_does_not_reuse_old_cursor():
    capture = sessions.Capture()
    capture.ingest(_payload(capture, sequence=10))
    replacement = _payload(capture, sequence=10)
    replacement["diagnostics"]["process_nonce"] = "d" * 32
    capture.ingest(replacement)
    assert len(capture.report()["traceEvents"]) == 2
    assert capture.report()["capture"]["gaps"]["identity_changed"] == 1


@pytest.mark.parametrize("options", [
    {"duration_s": float("nan")}, {"duration_s": 301}, {"max_events": True},
    {"max_events": 20001}, {"max_bytes": 100}, {"max_bytes": 9_000_000},
])
def test_invalid_budgets_reject_before_collection(options):
    with pytest.raises(ValueError):
        sessions.Capture(**options)


def test_deadline_and_fetch_failure_leave_no_collectors(monkeypatch):
    monkeypatch.setitem(sys.modules, "monarch.actor", None)
    timeouts = []

    def failed(timeout):
        timeouts.append(timeout)
        raise ConnectionError("private endpoint")

    before = time.monotonic()
    capture = sessions.collect(failed, duration_s=0.1)
    assert time.monotonic() - before < 1
    assert capture.done and capture.report()["capture"]["gaps"] == {"fetch_failed": 1}
    assert 0 < timeouts[0] <= 0.1


class _Clock:
    """Deterministic stand-in for the module's time: fetches and sleeps advance it."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def time(self):
        return 1_000_000.0 + self.now

    def sleep(self, seconds):
        self.now += max(0.0, seconds) + 1e-9


def _healthy(clock, costs, payload, timeouts):
    """An endpoint that honors its deadline: a fetch longer than it times out."""
    calls = iter(costs)

    def fetch(timeout):
        timeouts.append(timeout)
        cost = next(calls)
        if cost > timeout:
            clock.now += timeout
            raise TimeoutError("fetch exceeded its deadline")
        clock.now += cost
        return payload
    return fetch


def _steady_payload():
    identity = {"source_manifest_sha256": "a" * 64, "transport_sha256": "b" * 64,
                "torchmonarch": "0.7.0", "dgx_monarch": "1.2.0"}
    return {"diagnostics": {"schema": 1, "available": True, "sequence": 0,
                            "process_nonce": "c" * 32, "recent": []},
            "diagnostic_identity": identity}


@pytest.mark.parametrize("costs", [
    pytest.param(lambda: iter(lambda: 0.2, None), id="steady-0.2s"),
    pytest.param(lambda: (0.2 if index % 2 == 0 else 0.01 for index in range(10_000)),
                 id="alternating-cache"),
])
def test_partial_reflects_coverage_not_where_the_deadline_falls(monkeypatch, costs):
    clock = _Clock()
    monkeypatch.setattr(sessions, "time", clock)
    outcomes = []
    for step in range(20):
        clock.now = 0.0
        timeouts = []
        duration = round(1.0 + 0.07 * step, 2)
        capture = sessions.collect(
            _healthy(clock, costs(), _steady_payload(), timeouts), duration_s=duration)
        report = capture.report()["capture"]
        outcomes.append((duration, report["partial"], report["gaps"], report["stop_reason"]))
        # Only the first fetch, with no cost observed yet, may run in a short window.
        assert all(timeout >= 0.2 for timeout in timeouts[1:]), (duration, timeouts)
    assert all(partial is False and gaps == {} and stop == "deadline"
               for _duration, partial, gaps, stop in outcomes), outcomes


def test_a_failing_endpoint_still_records_fetch_failures(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(sessions, "time", clock)

    def refused(_timeout):
        clock.now += 0.001
        raise ConnectionRefusedError("private endpoint")

    capture = sessions.collect(refused, duration_s=1.3)
    report = capture.report()["capture"]
    assert report["gaps"]["fetch_failed"] >= 2
    assert report["partial"] is True and report["stop_reason"] == "deadline"


def test_a_slow_endpoint_keeps_full_windows_and_skips_only_the_short_tail(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(sessions, "time", clock)
    timeouts = []
    capture = sessions.collect(
        _healthy(clock, iter(lambda: 1.0, None), _steady_payload(), timeouts), duration_s=3.8)
    # Fetches run 0 to 1 s and 1.5 to 2.5 s; the 0.8 s window left at 3.0 s
    # cannot hold a 1 s fetch, so it is slept rather than recorded as a failure.
    assert timeouts == [2.0, 2.0]
    report = capture.report()["capture"]
    assert report["gaps"] == {} and report["stop_reason"] == "deadline"
    clock.now, timeouts[:] = 0.0, []
    capture = sessions.collect(
        _healthy(clock, iter(lambda: 1.0, None), _steady_payload(), timeouts), duration_s=4.4)
    # A final window that can hold the slowest fetch is still polled.
    assert timeouts == [2.0, 2.0, pytest.approx(1.4, abs=1e-6)]
    assert capture.report()["capture"]["gaps"] == {}


def _studio_diagnostics(monkeypatch, clock, cost, duration_s, output=None):
    """Studio's diagnostics operation on the fake clock, against a telemetry route that takes ``cost``.

    The route honors its deadline as asyncio.timeout does: a fetch longer than the window
    (two seconds, or the capture's end if sooner) ends at the window and raises TimeoutError.
    """
    import asyncio

    from dgx_monarch.studio import management_observe
    from dgx_monarch.studio.management_fields import parse

    monkeypatch.setattr(sessions, "time", clock)
    monkeypatch.setattr(management_observe, "_clock", clock.monotonic, raising=False)
    made = []
    original = sessions.Capture

    def capture(**kwargs):
        made.append(original(**kwargs))
        return made[-1]
    monkeypatch.setattr(management_observe.diagnostic_session, "Capture", capture)

    async def sleep(seconds):
        clock.sleep(seconds)
    monkeypatch.setattr(management_observe, "_sleep", sleep, raising=False)
    windows = []

    class Client:
        async def request(self, method, path, data=None):
            end = min(clock.now + 2.0, made[-1].deadline)
            windows.append(round(end - clock.now, 6))
            if clock.now + cost > end:
                clock.now = end
                raise TimeoutError("fetch exceeded its deadline")
            clock.now += cost
            return _steady_payload()
    parameters = parse("diagnostics", {"duration_s": duration_s, **({"output": output} if output else {})})
    state, receipt = asyncio.run(management_observe.diagnostics(Client(), parameters, lambda report: None))
    return state, receipt, windows


def test_studio_diagnostics_sleeps_a_tail_too_short_for_its_slowest_fetch(monkeypatch):
    # The command line's rule: a 1.9 s route in a 4 s capture fetches from 0 to 1.9 s, pauses
    # 0.5 s, and the 1.6 s left cannot hold another 1.9 s fetch, so it is slept, not started
    # and lost, and a healthy capture reads complete.
    state, receipt, windows = _studio_diagnostics(monkeypatch, _Clock(), 1.9, 4)
    report = receipt["report"]["capture"]
    assert windows == [2.0]
    assert (state, report["partial"], report["gaps"], report["stop_reason"]) == ("succeeded", False, {}, "deadline")


def test_studio_diagnostics_writes_its_capture_off_the_event_loop(monkeypatch, tmp_path):
    loop_thread = threading.get_ident()
    writers = []
    export = sessions.Capture.export

    def recording_export(self, destination):
        writers.append(threading.get_ident())
        return export(self, destination)
    monkeypatch.setattr(sessions.Capture, "export", recording_export)
    target = tmp_path / "capture.json"
    _state, receipt, _windows = _studio_diagnostics(monkeypatch, _Clock(), 0.1, 1, output=str(target))
    assert len(writers) == 1 and writers[0] != loop_thread
    assert receipt["output"] == str(target) and target.stat().st_mode & 0o777 == 0o600


def test_a_tail_shorter_than_the_slowest_fetch_goes_unpolled_and_unflagged(monkeypatch):
    """rev-pr-c nit 6 records the current trade: no gap, but up to fetch + poll unpolled."""
    clock = _Clock()
    monkeypatch.setattr(sessions, "time", clock)
    timeouts, ended = [], []

    def fetch(timeout):
        result = _healthy(clock, iter([1.9]), _steady_payload(), timeouts)(timeout)
        ended.append(clock.now)
        return result

    report = sessions.collect(fetch, duration_s=4.2).report()["capture"]
    # One fetch from 0 to 1.9 s, a 0.5 s poll sleep, then the 1.8 s window is slept.
    assert timeouts == [2.0] and report["samples"] == 1
    assert report["partial"] is False and report["gaps"] == {} and report["stop_reason"] == "deadline"
    assert 4.2 - ended[-1] == pytest.approx(2.3)


def test_export_refuses_overwrite_and_symlink(tmp_path):
    capture = sessions.Capture()
    existing = tmp_path / "existing.json"
    existing.write_text("keep")
    with pytest.raises(FileExistsError):
        capture.export(existing)
    assert existing.read_text() == "keep"
    link = tmp_path / "link.json"
    link.symlink_to(existing)
    with pytest.raises(FileExistsError):
        capture.export(link)
    assert existing.read_text() == "keep"


def test_export_failure_cleans_owned_artifact_without_affecting_instrumentation(monkeypatch, tmp_path):
    capture = sessions.Capture()
    capture.ingest(_payload(capture))

    def fail(_fd):
        raise OSError("disk full")

    monkeypatch.setattr(sessions.os, "fsync", fail)
    output = tmp_path / "failed.json"
    with pytest.raises(OSError):
        capture.export(output)
    assert not output.exists()
    with runtime_diagnostics.phase("compute"):
        completed = True
    assert completed


def test_capabilities_do_not_claim_clean_admin_ownership(monkeypatch):
    monkeypatch.setattr(sessions, "TORCHMONARCH_PIN", "9.9.9")
    result = sessions.capabilities()
    assert result["torchmonarch"] == "9.9.9" and "/v9.9.9/" in result["source"]
    for key in ("attached_admin", "distributed_sql", "owned_process_stacks"):
        assert result[key]["available"] is False
        assert "no_stop_or_partial_start_recovery" in result[key]["reason"]


def test_capabilities_cli_never_resolves_or_connects(capsys):
    args = SimpleNamespace(capabilities=True)
    assert diagnostics_command.run(args, resolve_host=lambda _: pytest.fail("must not resolve")) == 0
    assert json.loads(capsys.readouterr().out)["phase_capture"]["available"] is True


def _capture_args(output, **overrides):
    values = {"capabilities": False, "output": str(output), "host": "127.0.0.1:9",
              "duration_s": 0.1, "max_events": 4096, "max_bytes": 1_048_576}
    values.update(overrides)
    return SimpleNamespace(**values)


def _never_resolve(_host):
    pytest.fail("the destination must be refused before any capture starts")


def test_cli_refuses_an_existing_output_before_capturing(tmp_path, capsys):
    existing = tmp_path / "existing.json"
    existing.write_text("keep")
    assert diagnostics_command.run(_capture_args(existing), resolve_host=_never_resolve) == 2
    err = capsys.readouterr().err
    assert "--output already exists" in err and str(tmp_path) not in err
    assert existing.read_text() == "keep"
    dangling = tmp_path / "dangling.json"
    dangling.symlink_to(tmp_path / "absent.json")
    assert diagnostics_command.run(_capture_args(dangling), resolve_host=_never_resolve) == 2
    assert "--output already exists" in capsys.readouterr().err


@pytest.mark.parametrize("layout", ["missing_directory", "symlink_parent", "file_parent",
                                    "symlink_loop", "unknown_user"])
def test_cli_refuses_an_unusable_directory_with_the_fixed_reason(tmp_path, capsys, layout):
    real = tmp_path / "real"
    real.mkdir()
    if layout == "missing_directory":
        output = tmp_path / "absent" / "capture.json"
    elif layout == "symlink_parent":
        (tmp_path / "link").symlink_to(real)
        output = tmp_path / "link" / "capture.json"
    elif layout == "symlink_loop":
        # rev-pr-c 4: resolve() raises RuntimeError naming the loop's path.
        (tmp_path / "loopa").symlink_to(tmp_path / "loopb")
        (tmp_path / "loopb").symlink_to(tmp_path / "loopa")
        output = tmp_path / "loopa" / "capture.json"
    elif layout == "unknown_user":
        output = "~dgxm-no-such-user-for-tests/capture.json"
    else:
        (tmp_path / "file").write_text("")
        output = tmp_path / "file" / "capture.json"
    with pytest.raises(ValueError, match=r"^capture output requires an existing directory"):
        sessions.validate_destination(output)
    assert diagnostics_command.run(_capture_args(output), resolve_host=_never_resolve) == 2
    err = capsys.readouterr().err
    assert "capture output requires an existing directory without symbolic links" in err
    assert str(tmp_path) not in err and "no-such-user" not in err
    assert list(real.iterdir()) == []


def test_an_output_named_through_a_parent_step_is_written_where_it_points(tmp_path, monkeypatch):
    """``..`` is no link: the relative and the absolute spelling both name the folder above."""
    from dgx_monarch.studio import management_observe

    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    for spelling in ("../capture.json", work / ".." / "capture.json", "../work/../capture.json"):
        assert sessions.validate_destination(spelling) == tmp_path / "capture.json"
    limits = {"duration_s": 1, "max_events": 10, "max_bytes": 65_536}
    management_observe.diagnostics_plan({**limits, "output": f"{work}/../capture.json"})
    assert sessions.Capture().export("../capture.json") == tmp_path / "capture.json"
    assert json.loads((tmp_path / "capture.json").read_text())["schema"] == 1


@pytest.mark.parametrize("spelling", ["link/../capture.json", "link/inner/../../capture.json",
                                      "absent/../capture.json", "file/../capture.json"])
def test_a_parent_step_hides_no_link_and_no_missing_directory(tmp_path, monkeypatch, spelling):
    """The step is checked as typed: past a link it leaves another folder than the text shows."""
    elsewhere = tmp_path / "elsewhere" / "real"
    (elsewhere / "inner").mkdir(parents=True)
    (tmp_path / "link").symlink_to(elsewhere)
    (tmp_path / "file").write_text("")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="existing directory without symbolic links"):
        sessions.validate_destination(spelling)


def test_cli_prints_fixed_budget_refusals_and_hides_other_error_text(tmp_path, capsys):
    output = tmp_path / "capture.json"
    args = _capture_args(output, duration_s=301)
    assert diagnostics_command.run(args, resolve_host=lambda host: host) == 2
    assert "(capture duration must be between 0.1 and 300 seconds)" in capsys.readouterr().err

    def hostile(_host):
        raise ValueError("private host detail")

    assert diagnostics_command.run(_capture_args(output), resolve_host=hostile) == 2
    err = capsys.readouterr().err
    assert "(ValueError)" in err and "private" not in err
    assert not output.exists()


def test_large_capture_never_exceeds_artifact_byte_budget(tmp_path):
    capture = sessions.Capture(max_bytes=65536)
    for sequence in range(1, 500):
        capture.ingest(_payload(capture, sequence=sequence))
        if capture.done:
            break
    artifact = capture.export(tmp_path / "bounded.json")
    assert artifact.stat().st_size <= 65536
    result = json.loads(artifact.read_text())
    assert result["capture"]["partial"] is True
    assert result["capture"]["stop_reason"] == "byte_limit"


def test_http_fetch_ends_at_its_deadline_while_headers_trickle():
    # Each header byte arrives inside the per-read timeout, so only one
    # deadline over the whole exchange ends the fetch on time.
    import socket

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    stop = threading.Event()

    def serve():
        conn, _ = listener.accept()
        try:
            conn.recv(4096)
            conn.sendall(b"HTTP/1.1 200 OK\r\n")
            for byte in b"X-Slow: " + b"a" * 40:
                if stop.wait(0.2):
                    break
                conn.sendall(bytes([byte]))
        except OSError:
            pass
        finally:
            conn.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            diagnostics_command.fetch_telemetry(f"127.0.0.1:{listener.getsockname()[1]}", 0.5)
        elapsed = time.monotonic() - started
    finally:
        stop.set()
        listener.close()
        thread.join(5)
    assert elapsed < 3.0, f"a 0.5 s fetch took {elapsed:.2f} s while headers trickled"


def test_each_read_waits_only_for_what_remains_of_the_deadline(monkeypatch):
    # A peer that answers once and falls silent must not hold the next read for
    # the timeout set at connect: every read's own timeout is what remains.
    import socket

    clock = [97.5]
    monkeypatch.setattr(diagnostics_command.time, "monotonic", lambda: clock[0])
    left, right = socket.socketpair()
    bounded = diagnostics_command._DeadlineSocket(left.family, left.type, left.proto,
                                                  fileno=left.detach())
    timeouts = []
    real = diagnostics_command._DeadlineSocket.settimeout

    def record(self, value):
        timeouts.append(value)
        return real(self, value)

    monkeypatch.setattr(diagnostics_command._DeadlineSocket, "settimeout", record)
    try:
        bounded.deadline = 100.0
        right.sendall(b"xy")
        buffer = bytearray(1)
        assert bounded.recv_into(buffer) == 1
        clock[0] = 99.75
        assert bounded.recv_into(buffer) == 1
        clock[0] = 100.0
        with pytest.raises(TimeoutError):
            bounded.recv_into(buffer)
    finally:
        bounded.close()
        right.close()
    assert timeouts == [2.5, 0.25]


def test_the_connect_shares_one_deadline_across_every_address(monkeypatch):
    # create_connection gives each resolved address the whole window; a name
    # with two addresses that hang would take two windows.
    import socket

    clock = [100.0]
    monkeypatch.setattr(diagnostics_command.time, "monotonic", lambda: clock[0])
    addresses = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", 8188)),
                 (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.2", 8188))]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: list(addresses))
    attempts = []

    def hang(self, address):  # no packet leaves: each attempt spends time, then fails
        attempts.append((address, self.gettimeout()))
        clock[0] += min(self.gettimeout(), 1.5)
        raise TimeoutError("timed out")

    monkeypatch.setattr(socket.socket, "connect", hang)
    with pytest.raises(TimeoutError):
        diagnostics_command.fetch_telemetry("driver.invalid:8188", 2.0)
    assert attempts == [(("192.0.2.1", 8188), 2.0), (("192.0.2.2", 8188), 0.5)]
    assert clock[0] == pytest.approx(102.0)


def test_http_fetch_reads_only_fixed_endpoint_and_rejects_oversize(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            content = json.dumps({"private": "x" * 100}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host = f"127.0.0.1:{server.server_port}"
    try:
        assert diagnostics_command.fetch_telemetry(host, 1) == {"private": "x" * 100}
        monkeypatch.setattr(diagnostics_command, "_MAX_RESPONSE_BYTES", 32)
        with pytest.raises(ValueError, match="input limit"):
            diagnostics_command.fetch_telemetry(host, 1)
        assert requests == ["/api/dgxm/telemetry", "/api/dgxm/telemetry"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert not thread.is_alive()


def test_a_stalled_resolver_ends_with_the_capture_and_never_connects_late(monkeypatch):
    """Repeated polls join one stalled lookup, record fetch_failed, and connect nowhere when it returns."""
    import socket

    monkeypatch.setattr(sessions, "_FETCH_WINDOW_S", 0.15)
    monkeypatch.setattr(sessions, "_POLL_INTERVAL_S", 0.05)
    release = threading.Event()
    finished = threading.Event()
    lookups: list[str] = []
    connects: list[object] = []

    def stalled_getaddrinfo(host, *_args, **_kwargs):
        lookups.append(host)
        try:
            release.wait(5.0)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", 8188))]
        finally:
            finished.set()

    monkeypatch.setattr(socket, "getaddrinfo", stalled_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", lambda self, addr: connects.append(addr))
    started = time.monotonic()
    try:
        capture = sessions.collect(
            lambda timeout: diagnostics_command.fetch_telemetry("stalled-resolver.invalid:8188", timeout),
            duration_s=0.65,
        )
        elapsed = time.monotonic() - started
        report = capture.report()["capture"]
        assert elapsed < 2.0
        assert report["partial"] is True and report["stop_reason"] == "deadline"
        assert report["gaps"].get("fetch_failed", 0) >= 2
        assert lookups == ["stalled-resolver.invalid"]
    finally:
        release.set()
        assert finished.wait(2.0)

    with diagnostics_command._RESOLVER_CONDITION:
        assert diagnostics_command._RESOLVER_CONDITION.wait_for(
            lambda: not diagnostics_command._INFLIGHT_RESOLVES, timeout=2.0)
    assert connects == []


def test_at_most_four_stalled_lookups_run_at_once(monkeypatch):
    import socket

    release, lock = threading.Event(), threading.Lock()
    running: list[str] = []
    most: list[int] = []

    def stalled(host, *_args, **_kwargs):
        with lock:
            running.append(host)
            most.append(len(running))
        release.wait(5.0)
        with lock:
            running.remove(host)
        return []

    def ask(number):
        with pytest.raises(TimeoutError):
            diagnostics_command._resolve_addresses(f"stalled-{number}.invalid", 8188, time.monotonic() + 0.5)

    monkeypatch.setattr(socket, "getaddrinfo", stalled)
    threads = [threading.Thread(target=ask, args=(number,)) for number in range(6)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5.0)
    finally:
        release.set()
    with diagnostics_command._RESOLVER_CONDITION:
        assert diagnostics_command._RESOLVER_CONDITION.wait_for(
            lambda: not diagnostics_command._INFLIGHT_RESOLVES, timeout=5.0)
    assert max(most) == 4


def test_an_address_resolved_after_the_deadline_is_not_connected(monkeypatch):
    import socket

    clock = [100.0]
    connects: list[object] = []

    def slow_resolve(*_args, **_kwargs):
        clock[0] += 2.5
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.9", 8188))]

    monkeypatch.setattr(diagnostics_command.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(socket, "getaddrinfo", slow_resolve)
    monkeypatch.setattr(socket.socket, "connect", lambda self, addr: connects.append(addr))
    with pytest.raises(TimeoutError):
        diagnostics_command.fetch_telemetry("slow-clock.invalid:8188", 2.0)
    assert connects == []


def test_a_connect_that_ends_after_the_deadline_sends_nothing(monkeypatch):
    import socket

    clock, sent = [100.0], []

    def slow_connect(_self, _address):
        clock[0] += 2.5

    monkeypatch.setattr(diagnostics_command.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.9", 8188))])
    monkeypatch.setattr(socket.socket, "connect", slow_connect)
    monkeypatch.setattr(socket.socket, "sendall", lambda _self, data, *_a: sent.append(data))
    with pytest.raises(TimeoutError, match="exceeded its deadline"):
        diagnostics_command.fetch_telemetry("slow-connect.invalid:8188", 2.0)
    assert sent == []


def test_waiting_for_the_resolver_lock_counts_against_the_deadline(monkeypatch):
    held = threading.Event()
    release = threading.Event()

    def hold_lock():
        with diagnostics_command._RESOLVER_CONDITION:
            held.set()
            release.wait(2.0)

    holder = threading.Thread(target=hold_lock, daemon=True)
    holder.start()
    assert held.wait(2.0)
    try:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            diagnostics_command._resolve_addresses("locked.invalid", 8188, started + 0.05)
        assert time.monotonic() - started < 1.0
    finally:
        release.set()
        holder.join(timeout=2.0)
