"""Poller.tick() on malformed telemetry: a field of the wrong type is dropped and
the rest of the tick kept, and anything that still raises becomes an UNKNOWN
tick (the `except Exception` in Poller.tick), so no AttributeError or TypeError
reaches Textual's polling timer. The HTTP fetch is stubbed at
Poller._driver_telemetry."""
from __future__ import annotations

import socket
import subprocess
import types

import pytest

from dgx_monarch.tui.braille import braille_rows
from dgx_monarch.tui.data import Poller


def _poller_with_telemetry(monkeypatch, telemetry: dict) -> Poller:
    poller = Poller(loops=())
    monkeypatch.setattr(poller, "_driver_telemetry", lambda: telemetry)
    return poller


def _kept(poller: Poller) -> dict:
    """A tick that dropped one field. The UNKNOWN tick would show the running driver as down."""
    tick = poller.tick()
    assert tick["driver_up"] is True and "telemetry_error" not in tick
    return tick


def test_tick_survives_non_dict_driver_host(monkeypatch):
    poller = _poller_with_telemetry(monkeypatch, {"driver_host": "not-a-dict"})
    tick = _kept(poller)
    assert tick["hosts"] == {}


def test_tick_survives_non_list_events(monkeypatch):
    poller = _poller_with_telemetry(monkeypatch, {"events": "not-a-list"})
    tick = _kept(poller)
    assert tick["events"] == []


def test_tick_survives_non_list_workers(monkeypatch):
    poller = _poller_with_telemetry(monkeypatch, {"workers": True})
    tick = _kept(poller)
    assert tick["hosts"] == {}
    assert tick["workers"] == {}


def test_tick_passes_through_canonical_readiness_without_another_observation(monkeypatch):
    report = {
        "schema_version": 1,
        "overall": "ready",
        "lifecycle": {},
        "actions": [],
    }
    poller = _poller_with_telemetry(monkeypatch, {"readiness": report})
    assert poller.tick()["readiness"] is report


def test_tick_survives_non_list_events_inside_a_worker(monkeypatch):
    poller = _poller_with_telemetry(monkeypatch, {
        "workers": [{"host": {"host": "spark-b"}, "events": "not-a-list"}],
    })
    tick = _kept(poller)
    assert tick["events"] == []
    assert "spark-b" in tick["hosts"]


def test_tick_rejects_wrong_type_render(monkeypatch):
    poller = _poller_with_telemetry(monkeypatch, {"render": [1, 2, 3]})
    tick = _kept(poller)
    assert tick["render"] == {"active": False}


def test_tick_survives_every_malformed_field_at_once(monkeypatch):
    poller = _poller_with_telemetry(monkeypatch, {
        "driver_host": "not-a-dict",
        "events": "not-a-list",
        "render": [1, 2, 3],
        "ledger": 5,
        "workers": "also-not-a-list",
    })
    tick = _kept(poller)
    assert tick["hosts"] == {}
    assert tick["events"] == []
    assert tick["workers"] == {}


def test_tick_filters_malformed_event_rows_and_rail_counters(monkeypatch):
    poller = _poller_with_telemetry(monkeypatch, {
        "events": [1, None, {"t": 2, "kind": "ok"}],
        "driver_host": {
            "host": "driver",
            "rails": {
                "bad-row": "oops",
                "bad-number": {"rx_bytes": "one", "tx_bytes": 2},
                "good": {"rx_bytes": 3, "tx_bytes": 4},
            },
        },
    })
    tick = _kept(poller)
    assert tick["events"] == [{"t": 2, "kind": "ok"}]
    assert tick["hosts"]["driver"]["rails"] == {
        "good": {"rx_gbs": None, "tx_gbs": None},
    }


def test_non_numeric_event_times_do_not_erase_known_blocked_readiness(monkeypatch):
    report = {"schema_version": 1, "overall": "blocked", "lifecycle": {}, "actions": []}
    poller = _poller_with_telemetry(monkeypatch, {
        "readiness": report,
        "events": [
            {"t": "not-a-number", "kind": "notice", "note": "first"},
            {"t": [1], "kind": "notice", "note": "second"},
            {"t": float("nan"), "kind": "notice", "note": "third"},
            {"t": 3.0, "kind": "notice", "note": "last"},
        ],
    })

    tick = poller.tick()

    assert tick["driver_up"] is True
    assert tick["readiness"] is report
    assert "telemetry_error" not in tick
    assert [event["note"] for event in tick["events"]] == [
        "first", "second", "third", "last"]


def test_nonfinite_rail_rates_are_unknown_before_labels_and_braille(monkeypatch):
    poller = Poller(loops=())
    poller._prev_rails[("driver", "rail0")] = {
        "m": 0.0, "rx": -float.fromhex("0x1.fffffffffffffp+1023"), "tx": 0.0,
    }
    rates = poller._rail_rates(
        "driver",
        {"rail0": {"rx_bytes": float.fromhex("0x1.fffffffffffffp+1023"), "tx_bytes": 1.0}},
        1.0,
    )

    assert rates == {"rail0": {"rx_gbs": None, "tx_gbs": 1e-09}}
    assert braille_rows([float("nan"), float("inf"), -float("inf"), 1.0], 2, 1)


def test_rail_rate_interval_is_monotonic_across_wall_clock_steps(monkeypatch):
    """NTP can step the wall clock between two polls. The rail rate divides by
    the monotonic interval, so it reads the true 10 GB/s, and the tick stamp
    that the header shows and recordings store stays wall clock."""
    from dgx_monarch.tui import data

    counters = {"rx_bytes": 0, "tx_bytes": 0}
    poller = _poller_with_telemetry(monkeypatch, {
        "driver_host": {"host": "driver", "rails": {"rail0": counters}},
    })
    wall, mono = [1001.0], [50.0]
    monkeypatch.setattr(data.time, "time", lambda: wall[0])
    monkeypatch.setattr(data.time, "monotonic", lambda: mono[0])

    first = poller.tick()
    assert first["hosts"]["driver"]["rails"] == {"rail0": {"rx_gbs": None, "tx_gbs": None}}

    # The wall clock steps back 2 s while 1 s really passes.
    wall[0], mono[0] = 999.0, 51.0
    counters["rx_bytes"] = 10 * 10**9
    back = poller.tick()
    assert "telemetry_error" not in back
    assert back["t"] == 999.0
    assert back["hosts"]["driver"]["rails"] == {"rail0": {"rx_gbs": 10.0, "tx_gbs": 0.0}}

    # The wall clock steps forward 11 s while 1 s really passes.
    wall[0], mono[0] = 1010.0, 52.0
    counters["rx_bytes"] = 20 * 10**9
    forward = poller.tick()
    assert forward["t"] == 1010.0
    assert forward["hosts"]["driver"]["rails"] == {"rail0": {"rx_gbs": 10.0, "tx_gbs": 0.0}}


def test_rail_rate_uses_the_boxs_monotonic_stamp_across_its_wall_clock_steps(monkeypatch):
    """A normal reading carries both of the box's stamps. Its wall clock jumps
    forward an hour, then back two, between readings one second apart, and each
    reading waits 3 s in the driver's cache. Timed by the wall-clock stamps, a
    true 10 GB/s would read about 0.003 GB/s. Timed by the box's monotonic
    stamps it reads 10 GB/s, not the 3.3 GB/s the poller's own clock gives."""
    from dgx_monarch.tui import data

    stats = {"host": "driver", "rails_t": 1000.0, "rails_m": 50.0,
             "rails": {"rail0": {"rx_bytes": 0, "tx_bytes": 0}}}
    poller = _poller_with_telemetry(monkeypatch, {"driver_host": stats})
    mono = [10.0]
    monkeypatch.setattr(data.time, "monotonic", lambda: mono[0])
    assert poller.tick()["hosts"]["driver"]["rails"] == {"rail0": {"rx_gbs": None, "tx_gbs": None}}

    for wall in (4601.0, -2598.0):
        mono[0] += 3.0
        stats["rails_t"], stats["rails_m"] = wall, stats["rails_m"] + 1.0
        stats["rails"]["rail0"]["rx_bytes"] += 10 * 10**9
        assert poller.tick()["hosts"]["driver"]["rails"] == {"rail0": {"rx_gbs": 10.0, "tx_gbs": 0.0}}


def test_rail_rate_ignores_a_wall_clock_stamp_without_a_monotonic_one(monkeypatch):
    """A driver that publishes only the wall-clock stamp is timed by the
    poller's monotonic clock, so an hour's jump in that stamp between two
    readings one second apart still reads the true 10 GB/s."""
    from dgx_monarch.tui import data

    stats = {"host": "driver", "rails_t": 1000.0,
             "rails": {"rail0": {"rx_bytes": 0, "tx_bytes": 0}}}
    poller = _poller_with_telemetry(monkeypatch, {"driver_host": stats})
    mono = [10.0]
    monkeypatch.setattr(data.time, "monotonic", lambda: mono[0])
    poller.tick()

    mono[0] = 11.0
    stats["rails_t"] = 4601.0
    stats["rails"]["rail0"]["rx_bytes"] = 10 * 10**9
    assert poller.tick()["hosts"]["driver"]["rails"] == {"rail0": {"rx_gbs": 10.0, "tx_gbs": 0.0}}


def test_a_pool_scan_that_runs_out_of_time_keeps_the_last_figure(monkeypatch):
    from dgx_monarch import telemetry

    monkeypatch.setattr(telemetry, "_POOL_CACHE", {"t": 45.0, "gib": 12.5, "read": 45.0})
    monkeypatch.setattr(telemetry, "_POOL_INFLIGHT", False)
    monkeypatch.setattr(telemetry, "_POOL_SCAN_BUDGET_S", 0.0)
    monkeypatch.setattr(telemetry.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(
        telemetry.subprocess,
        "run",
        lambda *_args, **_kwargs: types.SimpleNamespace(stdout="123\n", returncode=0),
    )
    monkeypatch.setattr(
        "builtins.open",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("expired scan must not open smaps")),
    )

    assert telemetry._retained_pool_gib() == 12.5
    assert telemetry._POOL_CACHE == {"t": 100.0, "gib": 12.5, "read": 45.0}


def test_retained_pool_uses_monotonic_clock_is_unknown_after_a_failure_and_zero_when_empty(
    monkeypatch,
):
    import os
    import threading

    from dgx_monarch import telemetry, telemetry_pool

    # Both processes belong to this account; the made-up ids may be real ones here.
    monkeypatch.setattr(telemetry_pool, "process_owner", lambda _pid: os.geteuid())
    clock = [20.0]
    monkeypatch.setattr(telemetry, "_POOL_CACHE", {"t": float("-inf"), "gib": 9.25, "read": 9.0})
    monkeypatch.setattr(telemetry, "_POOL_INFLIGHT", False)
    monkeypatch.setattr(telemetry, "_POOL_SCAN_BUDGET_S", 5.0)
    monkeypatch.setattr(telemetry.time, "monotonic", lambda: clock[0])
    # Wall-clock jumps backwards must not disturb the monotonic 10 s cache.
    monkeypatch.setattr(telemetry.time, "time", lambda: 1.0)

    # Nonzero nvidia-smi exit drops the last reading, recent as it is, and backs off for 10 s.
    run_calls = 0

    def fail_nvidia_smi(*_a, **_k):
        nonlocal run_calls
        run_calls += 1
        return types.SimpleNamespace(stdout="", returncode=1)

    monkeypatch.setattr(telemetry.subprocess, "run", fail_nvidia_smi)
    assert telemetry._retained_pool_gib() is None
    assert telemetry._POOL_CACHE == {"t": 20.0, "gib": None, "read": 9.0}
    clock[0] = 25.0
    assert telemetry._retained_pool_gib() is None
    assert run_calls == 1

    # Advance past 10 s: unreadable smaps on second PID gives no figure (no subtotal).
    clock[0] = 31.0
    telemetry._POOL_CACHE["gib"] = 9.25
    monkeypatch.setattr(
        telemetry.subprocess, "run",
        lambda *_a, **_k: types.SimpleNamespace(stdout="101\n102\n", returncode=0),
    )
    closed: list[str] = []

    class _FakeSmaps:
        def __init__(self, path: str, lines: list[str]) -> None:
            self._path = path
            self._lines = lines

        def __enter__(self):
            return iter(self._lines)

        def __exit__(self, *_a):
            closed.append(self._path)

    def fake_open(path, *_a, **_k):
        if path == "/proc/101/smaps":
            return _FakeSmaps(path, ["7f0000-7f1000 rw-p 00000000 00:00 0\n", "Rss: 5242880 kB\n"])
        raise PermissionError("denied")

    monkeypatch.setattr("builtins.open", fake_open)
    assert telemetry._retained_pool_gib() is None
    assert closed == ["/proc/101/smaps"]

    # Advance past 10 s: duplicate PIDs are deduplicated and concurrent callers run a single scan.
    clock[0] = 42.0
    telemetry._POOL_CACHE["gib"] = 9.25
    scan_started = threading.Event()
    release_scan = threading.Event()
    scan_runs = 0
    opened_paths: list[str] = []

    def concurrent_nvidia_smi(*_a, **_k):
        nonlocal scan_runs
        scan_runs += 1
        scan_started.set()
        assert release_scan.wait(timeout=2.0)
        return types.SimpleNamespace(stdout="101\n101\n", returncode=0)

    def dedup_open(path, *_a, **_k):
        opened_paths.append(path)
        return _FakeSmaps(path, ["7f0000-7f1000 rw-p 00000000 00:00 0\n", "Rss: 5242880 kB\n"])

    monkeypatch.setattr(telemetry.subprocess, "run", concurrent_nvidia_smi)
    monkeypatch.setattr("builtins.open", dedup_open)
    concurrent_out: list[float] = []
    t1 = threading.Thread(target=lambda: concurrent_out.append(telemetry._retained_pool_gib()))
    t1.start()
    assert scan_started.wait(timeout=2.0)
    # Second caller sees _POOL_INFLIGHT and immediately gets cached value without starting a second scan.
    assert telemetry._retained_pool_gib() == 9.25
    release_scan.set()
    t1.join(timeout=2.0)
    assert scan_runs == 1
    assert opened_paths == ["/proc/101/smaps"]
    assert concurrent_out == [5.0]
    assert telemetry._POOL_CACHE == {"t": 42.0, "gib": 5.0, "read": 42.0}

    # Advance past 10 s: clean empty compute-app list legitimately records 0.0.
    clock[0] = 53.0
    monkeypatch.setattr(
        telemetry.subprocess, "run",
        lambda *_a, **_k: types.SimpleNamespace(stdout="", returncode=0),
    )
    assert telemetry._retained_pool_gib() == 0.0
    assert telemetry._POOL_CACHE == {"t": 53.0, "gib": 0.0, "read": 53.0}


_FIVE_GIB = ["7f0000-7f1000 rw-p 00000000 00:00 0\n", "Rss: 5242880 kB\n"]


def _new_process_telemetry():
    """A private copy of the telemetry module, with the pool cache a new process starts with."""
    import importlib.util

    spec = importlib.util.find_spec("dgx_monarch.telemetry")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._POOL_SCAN_BUDGET_S = 60.0
    return module


def _readable_smaps(monkeypatch, readable: str):
    import contextlib

    def fake_open(path, *_a, **_k):
        if path == f"/proc/{readable}/smaps":
            return contextlib.nullcontext(iter(_FIVE_GIB))
        raise PermissionError("denied")

    monkeypatch.setattr("builtins.open", fake_open)


def test_a_pool_no_scan_has_measured_is_unknown_never_zero(monkeypatch):
    telemetry = _new_process_telemetry()
    monkeypatch.setattr(telemetry.subprocess, "run",
                        lambda *_a, **_k: types.SimpleNamespace(stdout="", returncode=9))
    assert telemetry._retained_pool_gib() is None  # tests/test_tui_memory_breakdown.py draws it


@pytest.fixture
def pool_scans(monkeypatch):
    """``pool_scans(seconds, answer)``: what the driver sends after that time, if a scan then gives ``answer``."""
    telemetry = _new_process_telemetry()
    clock, answers = [100.0], []
    monkeypatch.setattr(telemetry, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))

    def scan(_deadline):
        answer = answers.pop()
        if isinstance(answer, BaseException):
            raise answer
        return None if answer is None else answer * 2**20

    def after(seconds: float, *answer) -> float | None:
        clock[0] += seconds
        answers[:] = answer
        sent = telemetry._retained_pool_gib()
        assert not answers, "no scan ran"
        return sent

    monkeypatch.setattr(telemetry, "scan_retained_pool_kb", scan)
    return after


@pytest.mark.parametrize("failure", [None, PermissionError("denied"), subprocess.TimeoutExpired("nvidia-smi", 3)])
def test_a_pool_scan_that_fails_leaves_no_figure_until_one_completes(pool_scans, failure):
    assert pool_scans(0.0, 5) == 5.0
    assert pool_scans(11.0, failure) is None
    assert pool_scans(9.0) is None  # no new scan for 10 s
    assert pool_scans(2.0, TimeoutError()) is None  # and no figure to keep
    assert pool_scans(11.0, 6) == 6.0


def test_pool_scans_out_of_time_keep_the_last_figure_for_a_minute(pool_scans):
    assert pool_scans(0.0, 60) == 60.0
    assert [pool_scans(11.0, TimeoutError()) for _ in range(5)] == [60.0] * 5  # 55 s later
    assert pool_scans(5.0) == 60.0
    assert pool_scans(1.0) is None  # 61 s, between two scans
    assert pool_scans(5.0, TimeoutError()) is None
    assert pool_scans(11.0, 61) == 61.0


def test_a_smaps_read_past_its_time_is_told_from_a_failed_one(monkeypatch):
    import os

    from dgx_monarch import telemetry_pool

    monkeypatch.setattr(telemetry_pool, "process_owner", lambda _pid: os.geteuid())
    clock = iter([0.0, 0.0, 1.0])  # in time at the process and at its first line, late at the second
    monkeypatch.setattr(telemetry_pool, "time", types.SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(telemetry_pool.subprocess, "run",
                        lambda *_a, **_k: types.SimpleNamespace(stdout="101\n", returncode=0))
    _readable_smaps(monkeypatch, "101")
    with pytest.raises(TimeoutError):
        telemetry_pool.scan_retained_pool_kb(0.5)


def test_another_accounts_cuda_process_does_not_hide_this_accounts_pool(monkeypatch):
    import os

    telemetry = _new_process_telemetry()
    from dgx_monarch import telemetry_pool

    owner = {"101": os.geteuid(), "102": os.geteuid() + 1}
    monkeypatch.setattr(telemetry_pool, "process_owner", owner.__getitem__)
    monkeypatch.setattr(telemetry.subprocess, "run",
                        lambda *_a, **_k: types.SimpleNamespace(stdout="101\n102\n", returncode=0))
    _readable_smaps(monkeypatch, "101")
    assert telemetry._retained_pool_gib() == 5.0


@pytest.mark.parametrize(("owners", "figure"), [
    ((0, 0), 10.0), ((0, 1), 5.0), ((1, 0), 5.0), ((1, 1), 0.0),
])
def test_the_pool_counts_this_accounts_processes_alone_where_all_can_be_read(monkeypatch, owners, figure):
    import contextlib
    import os

    telemetry = _new_process_telemetry()
    from dgx_monarch import telemetry_pool

    opened: list[str] = []

    def readable(path, *_a, **_k):
        opened.append(path)
        return contextlib.nullcontext(iter(_FIVE_GIB))

    owner = {pid: os.geteuid() + other for pid, other in zip(("101", "102"), owners, strict=True)}
    monkeypatch.setattr(telemetry_pool, "process_owner", owner.__getitem__)
    monkeypatch.setattr(telemetry.subprocess, "run",
                        lambda *_a, **_k: types.SimpleNamespace(stdout="101\n102\n", returncode=0))
    monkeypatch.setattr("builtins.open", readable)
    assert telemetry._retained_pool_gib() == figure
    assert opened == [f"/proc/{pid}/smaps" for pid, uid in owner.items() if uid == os.geteuid()]


@pytest.mark.parametrize(("mappings", "figure"), [
    ([("0", 9, 3)], 6), ([("0", 9, 6)], 0), ([("0", 4, 0)], 4), ([("0", 9, 3), ("0", 5, 0), ("0", 5, 2)], 11),
    ([("7 /weights", 9, 3), ("0", 5, 0)], 5), ([("0", 5, 0), ("7 /weights", 9, 3)], 5),
], ids=["part of it is given back", "under 4 GiB is left", "just 4 GiB", "three mappings", "a file first", "a file last"])
def test_the_pool_leaves_out_the_pages_a_process_has_given_back(monkeypatch, mappings, figure):
    """``mappings``: the end of the first line, then ``Rss`` and ``LazyFree`` in GiB, in the kernel's order."""
    import contextlib
    import os

    from dgx_monarch import telemetry_pool

    lines = [line for end, rss, lazy in mappings for line in (
        f"7f0000-7f1000 rw-p 00000000 00:00 {end}\n", f"Rss: {rss * 2**20} kB\n", f"Anonymous: {rss * 2**20} kB\n",
        f"LazyFree: {lazy * 2**20} kB\n", "VmFlags: rd wr mr mw me ac\n")]
    monkeypatch.setattr(telemetry_pool, "process_owner", lambda _pid: os.geteuid())
    monkeypatch.setattr(telemetry_pool.subprocess, "run",
                        lambda *_a, **_k: types.SimpleNamespace(stdout="101\n", returncode=0))
    monkeypatch.setattr("builtins.open", lambda *_a, **_k: contextlib.nullcontext(iter(lines)))
    assert telemetry_pool.scan_retained_pool_kb(float("inf")) == figure * 2**20


def test_the_owner_of_a_process_whose_files_the_kernel_gives_to_root_is_its_account():
    """An own process whose map this account may not read must fail the scan, not drop out of it unseen."""
    import os
    import subprocess
    import sys

    from dgx_monarch import telemetry_pool

    child = subprocess.Popen(
        [sys.executable, "-c", "import ctypes, sys; assert ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) == 0; "  # PR_SET_DUMPABLE
         "print('hidden', flush=True); sys.stdin.read()"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline() == "hidden\n"
        if os.geteuid() != 0:
            assert os.stat(f"/proc/{child.pid}/smaps").st_uid != os.geteuid()
        assert telemetry_pool.process_owner(str(child.pid)) == os.geteuid()
    finally:
        child.communicate(timeout=30)


@pytest.mark.parametrize("ends", ["before its owner is read", "before its map is opened"])
def test_a_process_that_ends_during_the_scan_leaves_no_figure(monkeypatch, ends):
    import os

    telemetry = _new_process_telemetry()
    from dgx_monarch import telemetry_pool

    def gone(*_a, **_k):
        raise FileNotFoundError("ended")

    monkeypatch.setattr(telemetry_pool, "process_owner",
                        gone if ends == "before its owner is read" else lambda _pid: os.geteuid())
    monkeypatch.setattr(telemetry.subprocess, "run",
                        lambda *_a, **_k: types.SimpleNamespace(stdout="101\n", returncode=0))
    monkeypatch.setattr("builtins.open", gone)
    with pytest.raises(FileNotFoundError):
        telemetry_pool.scan_retained_pool_kb(float("inf"))
    assert telemetry._retained_pool_gib() is None


def test_an_unreadable_process_of_this_account_leaves_a_first_scan_unknown(monkeypatch):
    import os

    telemetry = _new_process_telemetry()
    from dgx_monarch import telemetry_pool

    monkeypatch.setattr(telemetry_pool, "process_owner", lambda _pid: os.geteuid())
    monkeypatch.setattr(telemetry.subprocess, "run",
                        lambda *_a, **_k: types.SimpleNamespace(stdout="101\n102\n", returncode=0))
    _readable_smaps(monkeypatch, "101")
    assert telemetry._retained_pool_gib() is None


def test_gpu_memory_that_could_not_be_read_is_unknown_never_zero(monkeypatch):
    import subprocess

    from dgx_monarch import telemetry

    def answer(result):
        def run(*_a, **_k):
            if isinstance(result, Exception):
                raise result
            return types.SimpleNamespace(stdout=result[1], returncode=result[0])

        monkeypatch.setattr(telemetry.subprocess, "run", run)
        return telemetry._gpu_proc_gib()

    assert answer((9, "")) is None
    assert answer(subprocess.TimeoutExpired("nvidia-smi", 3)) is None
    assert answer((0, "1024\n[N/A]\n")) is None
    assert answer((0, "1024\n2048\n")) == 3.0
    assert answer((0, "")) == 0.0  # no CUDA process is a reading


def test_nvml_first_init_is_synchronized_across_concurrent_callers(monkeypatch):
    import sys
    import threading

    from dgx_monarch import telemetry

    calls = 0
    started = threading.Event()
    release = threading.Event()

    class _FakeNvml:
        NVML_CLOCK_SM = 0
        NVML_TEMPERATURE_GPU = 0

        @staticmethod
        def nvmlInit():
            nonlocal calls
            calls += 1
            started.set()
            release.wait(timeout=5.0)

        @staticmethod
        def nvmlDeviceGetHandleByIndex(_i):
            return "h0"

        @staticmethod
        def nvmlDeviceGetUtilizationRates(_h):
            return types.SimpleNamespace(gpu=10)

        @staticmethod
        def nvmlDeviceGetClockInfo(_h, _c):
            return 1500

        @staticmethod
        def nvmlDeviceGetPowerUsage(_h):
            return 25000

        @staticmethod
        def nvmlDeviceGetTemperature(_h, _t):
            return 45

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(telemetry, "_NVML", None)
    monkeypatch.setitem(sys.modules, "pynvml", _FakeNvml)
    results: list[dict] = []
    t1 = threading.Thread(target=lambda: results.append(telemetry._gpu_stats()))
    t2 = threading.Thread(target=lambda: results.append(telemetry._gpu_stats()))
    t1.start()
    assert started.wait(timeout=5.0)
    t2.start()
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert calls == 1
    assert len(results) == 2 and all(r["util_pct"] == 10 for r in results)


def test_tick_publishes_unknown_if_normalization_raises(monkeypatch):
    poller = _poller_with_telemetry(monkeypatch, {"driver_host": {"host": "driver"}})
    monkeypatch.setattr(
        poller, "_rail_rates",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("private detail")),
    )
    tick = poller.tick()
    assert tick["driver_up"] is False
    assert tick["readiness"] is None
    assert tick["telemetry_error"] == "RuntimeError"
    assert "private detail" not in str(tick)


def test_tick_prefers_driver_reported_loop_state(monkeypatch):
    poller = Poller(loops=("tcp://192.0.2.2:26600", "tcp://[2001:db8::2]:26600"))
    monkeypatch.setattr(poller, "_driver_telemetry", lambda: {
        "loops": [
            {"address": "192.0.2.2:26600", "up": True},
            {"addr": "tcp://[2001:db8::2]:26600", "healthy": False},
        ],
    })

    assert poller.tick()["loops"] == [
        {"addr": "tcp://192.0.2.2:26600", "up": True},
        {"addr": "tcp://[2001:db8::2]:26600", "up": False},
    ]


def test_tick_reports_unknown_without_driver_attestation(monkeypatch):
    from dgx_monarch import telemetry

    poller = Poller(loops=("tcp://192.0.2.2:26600",))
    monkeypatch.setattr(poller, "_driver_telemetry", lambda: None)
    monkeypatch.setattr(telemetry, "host_stats", lambda: {"host": "driver", "rails": {}})
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("the TUI must not connect to Monarch worker sockets")
        ),
    )

    tick = poller.tick()
    assert tick["driver_up"] is False
    assert tick["loops"] == [{"addr": "tcp://192.0.2.2:26600", "up": None}]


def test_tick_reports_observation_errors_as_unknown(monkeypatch):
    poller = Poller(loops=("tcp://192.0.2.2:26600",))
    monkeypatch.setattr(poller, "_driver_telemetry", lambda: {
        "loops": [{"address": "192.0.2.2:26600", "status_error": "TimeoutError"}],
    })

    assert poller.tick()["loops"] == [
        {"addr": "tcp://192.0.2.2:26600", "up": None},
    ]


def _services(rows, *, expires_in: float = 10.0) -> dict:
    """A reply in the route's shape: Worker service checks, and status rows that carry no address."""
    import time

    return {"workers": [{"rank": rank, "world": len(rows)} for rank in range(len(rows))],
            "worker_services": {"state": "fresh", "expected": len(rows), "expires_at": time.time() + expires_in,
                                "observations": rows}}


def test_the_header_dots_read_the_drivers_own_worker_service_checks(monkeypatch):
    # The Workers stand in another order in this dashboard's cluster.toml than in the driver's.
    from dgx_monarch import service_observations
    from dgx_monarch.cli import worker_health
    from dgx_monarch.config import ClusterConfig, HostConfig

    health = {"tcp://192.0.2.1:26600": True, "tcp://192.0.2.2:26600": False}
    monkeypatch.setattr(worker_health, "passive_worker_health", lambda _config, host, **_kwargs: {
        "running": True, "listening": True, "healthy": health[host.address], "error": None})
    rows = service_observations.observe(ClusterConfig(hosts=tuple(
        HostConfig(name=f"box-{index}", address=address) for index, address in enumerate(health))))

    poller = Poller(loops=("tcp://192.0.2.2:26600", "tcp://192.0.2.1:26600", "tcp://192.0.2.3:26600"))
    reply = _services(rows)
    monkeypatch.setattr(poller, "_driver_telemetry", lambda: reply)
    assert poller.tick()["loops"] == [
        {"addr": "tcp://192.0.2.2:26600", "up": False},
        {"addr": "tcp://192.0.2.1:26600", "up": True},
        {"addr": "tcp://192.0.2.3:26600", "up": None},  # the driver does not check it
    ]

    reply["worker_services"]["expires_at"] -= 20.0
    assert [loop["up"] for loop in poller.tick()["loops"]] == [None, None, None]


def test_a_worker_check_that_failed_draws_no_state(monkeypatch):
    address = "tcp://192.0.2.1:26600"
    poller = Poller(loops=())
    monkeypatch.setattr(poller, "_driver_telemetry", lambda: _services([
        {"ordinal": 0, "address": address, "healthy": True, "health_error": True}]))
    assert poller.tick()["loops"] == [{"addr": address, "up": None}]
