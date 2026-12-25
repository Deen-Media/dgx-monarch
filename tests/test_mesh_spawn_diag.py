"""Deterministic schedule controls for correlated Worker spawn diagnostics."""
from __future__ import annotations

import dataclasses
import sys
import threading
from types import SimpleNamespace

import pytest

from dgx_monarch import mesh_factory, mesh_spawn_diag
from dgx_monarch.config import ClusterConfig

WORDS = "RuntimeError: deliberate constructor refusal"
ALT_WORDS = "ValueError: secondary rank refusal"
GENERIC = "error spawning actor mesh: statuses: Failed(stopping)=0..1"
DETAILED = (
    "error spawning actor mesh: statuses: Failed(supervisor proxy: failed:\n"
    "  Supervision event: actor <root>.<pkg.W dgxm_worker{'gpus': 0/1}> failed:\n"
    "    actor explicitly aborted due to: Traceback (most recent call last):\n"
    "      File \"pkg.py\", line 10, in __init__\n"
    "        raise RuntimeError(\"deliberate constructor refusal\")\n"
    f"    {WORDS}\n)=0..1"
)


def _fault_text(mesh_name: str, words: str = WORDS) -> str:
    return (
        f"MeshFailure(mesh_name={mesh_name}, crashed_ranks=[0], "
        "event=Supervision event: actor <root>.<pkg.W dgxm_worker{'gpus': 0/1}> failed:\n"
        "  actor explicitly aborted due to: Traceback (most recent call last):\n"
        "    File \"pkg.py\", line 10, in __init__\n"
        "      raise RuntimeError(\"refusal\")\n"
        f"  {words}\n)"
    )


class _Fault:
    def __init__(
        self,
        mesh_name: str | None,
        text: str | None = None,
        report: str | None = None,
        *,
        str_raises: Exception | None = None,
        report_raises: Exception | None = None,
    ) -> None:
        self.mesh_name = mesh_name
        self._text = text
        self._report = report
        self._str_raises = str_raises
        self._report_raises = report_raises

    def __str__(self) -> str:
        if self._str_raises is not None:
            raise self._str_raises
        return self._text or ""

    def report(self) -> str:
        if self._report_raises is not None:
            raise self._report_raises
        return self._report or ""


class _FakeFuture:
    def __init__(self, value=None, exc: BaseException | None = None, on_get=None) -> None:
        self._value = value
        self._exc = exc
        self._on_get = on_get

    def get(self, timeout=None):
        if self._on_get is not None:
            self._on_get(timeout)
        if self._exc is not None:
            raise self._exc
        return self._value


def _run_factory(
    monkeypatch,
    *,
    mesh_name: str = "dgxm_worker-attempt1",
    name_future: _FakeFuture | None = None,
    init_exc: BaseException | None = None,
    status_exc: BaseException | None = None,
    on_spawn=None,
    on_stop=None,
    startup_timeout_s: float = 30.0,
    initial_hook=None,
    clock=None,
):
    """Run ``mesh_factory.spawn_worker_fleet`` with deterministic fakes."""
    forwarded: list[object] = []

    def default_hook(failure) -> None:
        forwarded.append(failure)

    fake_actor = SimpleNamespace(
        unhandled_fault_hook=initial_hook if initial_hook is not None else default_hook,
    )
    fake_proc_mod = SimpleNamespace(
        register_proc_mesh_spawn_callback=lambda cb: None,
        unregister_proc_mesh_spawn_callback=lambda cb: None,
    )
    fake_worker_mod = SimpleNamespace(GPUWorker=object)

    monkeypatch.setitem(sys.modules, "monarch.actor", fake_actor)
    monkeypatch.setitem(sys.modules, "monarch._src.actor.proc_mesh", fake_proc_mod)
    monkeypatch.setitem(sys.modules, "dgx_monarch.actor", fake_worker_mod)

    workers = SimpleNamespace(
        _name=name_future if name_future is not None else _FakeFuture(mesh_name),
        initialized=_FakeFuture(None, exc=init_exc),
        status=SimpleNamespace(call=lambda: _FakeFuture("ok", exc=status_exc)),
    )

    stops: list[str] = []

    class _FakeProcs:
        def __init__(self) -> None:
            self._host_mesh = None
            self.initialized = _FakeFuture(None)

        def spawn(self, name, cls):
            assert name == "dgxm_worker"
            if on_spawn is not None:
                on_spawn(fake_actor, workers)
            return workers

    procs = _FakeProcs()

    class _FakeHost:
        def spawn_procs(self, **_kwargs):
            procs._host_mesh = self
            return procs

    fake_host = _FakeHost()
    fake_actor.this_host = lambda: fake_host

    def fake_stop_procs(target, reason, timeout_s, thread_name):
        stops.append(reason)
        if on_stop is not None:
            on_stop(fake_actor, target, reason)

    monkeypatch.setattr(mesh_factory, "stop_procs", fake_stop_procs)
    if clock is not None:
        monkeypatch.setattr(mesh_factory.time, "monotonic", clock)
        monkeypatch.setattr(mesh_spawn_diag.time, "monotonic", clock)

    base_config = ClusterConfig()
    config = dataclasses.replace(
        base_config,
        monarch=dataclasses.replace(base_config.monarch, startup_timeout_s=startup_timeout_s),
    )
    handoff = mesh_factory.FleetHandoff()
    with pytest.raises(mesh_factory.WorkerSpawnError) as caught:
        mesh_factory.spawn_worker_fleet(config, False, 1, None, None, handoff=handoff)
    return caught.value, fake_actor, forwarded, stops, handoff


def test_detailed_readiness_failure_keeps_existing_parser_and_skips_recovery(monkeypatch):
    read_called = []

    def fail_if_read(_timeout):
        read_called.append(True)

    err, fake_actor, forwarded, stops, _ = _run_factory(
        monkeypatch,
        init_exc=RuntimeError(DETAILED),
        name_future=_FakeFuture("dgxm_worker-1", on_get=fail_if_read),
        on_spawn=lambda actor, _w: actor.unhandled_fault_hook(_Fault("dgxm_worker-1", _fault_text("dgxm_worker-1", ALT_WORDS))),
    )
    assert err.original_text.startswith(WORDS)
    assert ALT_WORDS not in err.original_text
    assert read_called == []
    assert len(forwarded) == 1
    assert len(stops) == 1
    assert err.rollback_confirmed is True
    assert fake_actor.unhandled_fault_hook.__name__ == "default_hook"


def test_generic_stopping_with_pre_delivered_fault_recovers_worker_words(monkeypatch):
    def deliver(actor, _w):
        actor.unhandled_fault_hook(_Fault("dgxm_worker-a1", _fault_text("dgxm_worker-a1")))

    err, fake_actor, forwarded, stops, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-a1",
        init_exc=RuntimeError(GENERIC),
        on_spawn=deliver,
    )
    assert err.original_text == f"{WORDS}; Monarch reported: {GENERIC}"
    assert isinstance(err.original, RuntimeError) and str(err.original) == GENERIC
    assert err.rollback_confirmed is True
    assert err.cleanup is None
    assert len(stops) == 1
    assert len(forwarded) == 1
    assert fake_actor.unhandled_fault_hook.__name__ == "default_hook"


def test_generic_stopping_waits_boundedly_for_delayed_correlated_fault(monkeypatch):
    delivered = threading.Event()
    threads: list[threading.Thread] = []

    def release_after_stop(actor, _target, _reason):
        def worker():
            delivered.wait(timeout=2.0)
            actor.unhandled_fault_hook(_Fault("dgxm_worker-delayed", _fault_text("dgxm_worker-delayed")))

        t = threading.Thread(target=worker, daemon=True)
        threads.append(t)
        t.start()

    def signal_on_name(_timeout):
        delivered.set()

    err, _, forwarded, stops, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-delayed",
        name_future=_FakeFuture("dgxm_worker-delayed", on_get=signal_on_name),
        init_exc=RuntimeError(GENERIC),
        on_stop=release_after_stop,
    )
    assert len(threads) == 1
    threads[0].join(timeout=2.0)
    assert not threads[0].is_alive()
    assert err.original_text.startswith(WORDS)
    assert GENERIC in err.original_text
    assert err.rollback_confirmed is True
    assert len(stops) == 1
    assert len(forwarded) == 1


def test_initialized_succeeds_and_status_failure_recovers_correlated_words(monkeypatch):
    err, _, forwarded, stops, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-status",
        init_exc=None,
        status_exc=RuntimeError(GENERIC),
        on_spawn=lambda actor, _w: actor.unhandled_fault_hook(
            _Fault("dgxm_worker-status", _fault_text("dgxm_worker-status"))),
    )
    assert err.original_text.startswith(WORDS)
    assert GENERIC in err.original_text
    assert err.rollback_confirmed is True
    assert len(stops) == 1
    assert len(forwarded) == 1


def test_foreign_mesh_fault_is_rejected(monkeypatch):
    monkeypatch.setattr(mesh_spawn_diag, "_DIAG_WAIT_S", 0.02)
    err, _, forwarded, stops, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-mine",
        init_exc=RuntimeError(GENERIC),
        on_spawn=lambda actor, _w: actor.unhandled_fault_hook(
            _Fault("dgxm_worker-foreign", _fault_text("dgxm_worker-foreign"))),
    )
    assert err.original_text == GENERIC
    assert len(forwarded) == 1
    assert len(stops) == 1


def test_late_fault_from_retired_attempt_never_leaks_to_next_spawn(monkeypatch):
    monkeypatch.setattr(mesh_spawn_diag, "_DIAG_WAIT_S", 0.02)
    err1, fake_actor, _, _, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-same-name",
        init_exc=RuntimeError(GENERIC),
    )
    assert err1.original_text == GENERIC
    # Late delivery between attempts reaches only the restored caller hook.
    fake_actor.unhandled_fault_hook(_Fault("dgxm_worker-same-name", _fault_text("dgxm_worker-same-name")))
    err2, _, _, _, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-same-name",
        init_exc=RuntimeError(GENERIC),
    )
    assert err2.original_text == GENERIC


def test_duplicate_and_conflicting_rank_faults_are_deterministic(monkeypatch):
    def deliver_duplicates(actor, _w):
        actor.unhandled_fault_hook(_Fault("dgxm_worker-dup", _fault_text("dgxm_worker-dup", WORDS)))
        actor.unhandled_fault_hook(_Fault("dgxm_worker-dup", _fault_text("dgxm_worker-dup", WORDS)))

    err_dup, _, _, _, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-dup",
        init_exc=RuntimeError(GENERIC),
        on_spawn=deliver_duplicates,
    )
    assert err_dup.original_text == f"{WORDS}; Monarch reported: {GENERIC}"

    def deliver_conflict_ab(actor, _w):
        actor.unhandled_fault_hook(_Fault("dgxm_worker-c", _fault_text("dgxm_worker-c", ALT_WORDS)))
        actor.unhandled_fault_hook(_Fault("dgxm_worker-c", _fault_text("dgxm_worker-c", WORDS)))

    def deliver_conflict_ba(actor, _w):
        actor.unhandled_fault_hook(_Fault("dgxm_worker-c", _fault_text("dgxm_worker-c", WORDS)))
        actor.unhandled_fault_hook(_Fault("dgxm_worker-c", _fault_text("dgxm_worker-c", ALT_WORDS)))

    err_ab, _, _, _, _ = _run_factory(
        monkeypatch, mesh_name="dgxm_worker-c", init_exc=RuntimeError(GENERIC), on_spawn=deliver_conflict_ab)
    err_ba, _, _, _, _ = _run_factory(
        monkeypatch, mesh_name="dgxm_worker-c", init_exc=RuntimeError(GENERIC), on_spawn=deliver_conflict_ba)
    expected_prefix = f"{WORDS}; {ALT_WORDS}"
    assert err_ab.original_text == f"{expected_prefix}; Monarch reported: {GENERIC}"
    assert err_ba.original_text == err_ab.original_text


def test_no_diagnostic_or_expired_deadline_preserves_generic_without_inventing_words(monkeypatch):
    monkeypatch.setattr(mesh_spawn_diag, "_DIAG_WAIT_S", 0.01)
    err_none, _, _, _, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-silent",
        init_exc=RuntimeError(GENERIC),
    )
    assert err_none.original_text == GENERIC

    now = [100.0]
    name_called = []

    def expire_during_stop(_actor, _target, _reason):
        now[0] = 105.0

    err_expired, _, _, _, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-expired",
        startup_timeout_s=1.0,
        clock=lambda: now[0],
        init_exc=RuntimeError(GENERIC),
        name_future=_FakeFuture("dgxm_worker-expired", on_get=lambda _t: name_called.append(True)),
        on_spawn=lambda actor, _w: actor.unhandled_fault_hook(
            _Fault("dgxm_worker-expired", _fault_text("dgxm_worker-expired"))),
        on_stop=expire_during_stop,
    )
    assert err_expired.original_text == GENERIC
    assert name_called == []


def test_broken_fault_formatting_or_name_read_preserves_original_and_cleanup(monkeypatch):
    monkeypatch.setattr(mesh_spawn_diag, "_DIAG_WAIT_S", 0.01)

    # str() raises, but mesh_name + report() still recover the exact words.
    err_report, _, _, stops, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-rep",
        init_exc=RuntimeError(GENERIC),
        on_spawn=lambda actor, _w: actor.unhandled_fault_hook(
            _Fault("dgxm_worker-rep", report=_fault_text("dgxm_worker-rep"), str_raises=RuntimeError("bad str"))),
    )
    assert err_report.original_text.startswith(WORDS)
    assert len(stops) == 1

    # Both str() and report() raise: original error and rollback remain intact.
    err_broken, _, _, stops2, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-broken",
        init_exc=RuntimeError(GENERIC),
        on_spawn=lambda actor, _w: actor.unhandled_fault_hook(
            _Fault("dgxm_worker-broken", str_raises=RuntimeError("bad str"), report_raises=RuntimeError("bad rep"))),
    )
    assert err_broken.original_text == GENERIC
    assert err_broken.rollback_confirmed is True
    assert len(stops2) == 1

    # workers._name fails: original error and rollback remain intact.
    err_name, _, _, stops3, _ = _run_factory(
        monkeypatch,
        name_future=_FakeFuture(exc=RuntimeError("name unavailable")),
        init_exc=RuntimeError(GENERIC),
    )
    assert err_name.original_text == GENERIC
    assert err_name.rollback_confirmed is True
    assert len(stops3) == 1


def test_fault_arriving_during_rollback_and_stop_failure_preserve_rollback_semantics(monkeypatch):
    # Arrives during stop_procs: one stop, rollback confirmed, words recovered.
    err_ok, _, forwarded, stops, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-during-stop",
        init_exc=RuntimeError(GENERIC),
        on_stop=lambda actor, _target, _reason: actor.unhandled_fault_hook(
            _Fault("dgxm_worker-during-stop", _fault_text("dgxm_worker-during-stop"))),
    )
    assert err_ok.original_text.startswith(WORDS)
    assert err_ok.rollback_confirmed is True
    assert err_ok.cleanup is None
    assert len(stops) == 1
    assert len(forwarded) == 1

    # stop_procs fails: rollback_confirmed is False and cleanup error is retained.
    stop_failure = TimeoutError("stop timed out")

    def fail_stop(actor, _target, _reason):
        actor.unhandled_fault_hook(_Fault("dgxm_worker-stop-fail", _fault_text("dgxm_worker-stop-fail")))
        raise stop_failure

    err_fail, _, _, stops_fail, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-stop-fail",
        init_exc=RuntimeError(GENERIC),
        on_stop=fail_stop,
    )
    assert err_fail.original_text.startswith(WORDS)
    assert err_fail.rollback_confirmed is False
    assert err_fail.cleanup is stop_failure
    assert len(stops_fail) == 1


def test_cancellation_during_readiness_rollback_or_diagnostic_preserves_winner(monkeypatch):
    # 1. Cancellation during readiness: diagnostic recovery skipped, winner is KeyboardInterrupt.
    name_called = []
    ki = KeyboardInterrupt("readiness cancel")
    err_ready, fake_actor, _, stops, _ = _run_factory(
        monkeypatch,
        init_exc=ki,
        name_future=_FakeFuture("dgxm_worker-ki1", on_get=lambda _t: name_called.append(True)),
    )
    assert err_ready.original is ki
    assert name_called == []
    assert len(stops) == 1
    assert fake_actor.unhandled_fault_hook.__name__ == "default_hook"
    with pytest.raises(KeyboardInterrupt) as raised:
        err_ready.raise_cancellation()
    assert raised.value is ki

    # 2. Cancellation during rollback: cleanup winner preserved, diagnostic recovery skipped.
    name_called.clear()
    ki_stop = KeyboardInterrupt("rollback cancel")
    err_stop, _, _, _, _ = _run_factory(
        monkeypatch,
        init_exc=RuntimeError(GENERIC),
        name_future=_FakeFuture("dgxm_worker-ki2", on_get=lambda _t: name_called.append(True)),
        on_stop=lambda _actor, _target, _reason: (_ for _ in ()).throw(ki_stop),
    )
    assert err_stop.cleanup is ki_stop
    assert err_stop.rollback_confirmed is False
    assert name_called == []
    with pytest.raises(KeyboardInterrupt) as raised2:
        err_stop.raise_cancellation()
    assert raised2.value is ki_stop

    # 3. Cancellation during diagnostic name read: rollback stays confirmed, cancellation wins.
    ki_diag = KeyboardInterrupt("diag cancel")
    err_diag, fake_actor3, _, stops3, _ = _run_factory(
        monkeypatch,
        init_exc=RuntimeError(GENERIC),
        name_future=_FakeFuture(exc=ki_diag),
    )
    assert err_diag.original is ki_diag
    assert err_diag.rollback_confirmed is True
    assert len(stops3) == 1
    assert fake_actor3.unhandled_fault_hook.__name__ == "default_hook"
    with pytest.raises(KeyboardInterrupt) as raised3:
        err_diag.raise_cancellation()
    assert raised3.value is ki_diag


def test_concurrent_observers_stay_isolated_and_restore_hook_on_last_close(monkeypatch):
    seen: list[object] = []

    def original_hook(failure) -> None:
        seen.append(failure)

    fake_actor = SimpleNamespace(unhandled_fault_hook=original_hook)
    monkeypatch.setitem(sys.modules, "monarch.actor", fake_actor)

    obs_a = mesh_spawn_diag.observe_spawn_faults()
    obs_b = mesh_spawn_diag.observe_spawn_faults()
    assert fake_actor.unhandled_fault_hook is not original_hook

    fake_actor.unhandled_fault_hook(_Fault("dgxm_worker-A", _fault_text("dgxm_worker-A", WORDS)))
    fake_actor.unhandled_fault_hook(_Fault("dgxm_worker-B", _fault_text("dgxm_worker-B", ALT_WORDS)))

    assert obs_a.wait_for_mesh("dgxm_worker-A", 0.05) == WORDS
    assert obs_b.wait_for_mesh("dgxm_worker-B", 0.05) == ALT_WORDS
    assert len(seen) == 2

    obs_a.close()
    assert fake_actor.unhandled_fault_hook is not original_hook
    obs_b.close()
    assert fake_actor.unhandled_fault_hook is original_hook


def test_wrapping_and_reassignment_across_overlapping_observers_never_recurses(monkeypatch):
    events: list[str] = []

    def original_hook(failure) -> None:
        events.append(f"orig:{failure.mesh_name}")

    fake_actor = SimpleNamespace(unhandled_fault_hook=original_hook)
    monkeypatch.setitem(sys.modules, "monarch.actor", fake_actor)

    obs_a = mesh_spawn_diag.observe_spawn_faults()
    saved_dispatcher = fake_actor.unhandled_fault_hook

    # External component wraps our active dispatcher and forwards to it.
    def external_wrapper(failure) -> None:
        events.append(f"wrap:{failure.mesh_name}")
        saved_dispatcher(failure)

    fake_actor.unhandled_fault_hook = external_wrapper

    # Second overlapping observer installs an immutable link over external_wrapper.
    obs_b = mesh_spawn_diag.observe_spawn_faults()
    assert fake_actor.unhandled_fault_hook is not external_wrapper
    assert fake_actor.unhandled_fault_hook is not saved_dispatcher

    fake_actor.unhandled_fault_hook(_Fault("dgxm_worker-wrap", _fault_text("dgxm_worker-wrap", WORDS)))
    assert events == ["wrap:dgxm_worker-wrap", "orig:dgxm_worker-wrap"]
    assert obs_a.wait_for_mesh("dgxm_worker-wrap", 0.05) == WORDS
    assert obs_b.wait_for_mesh("dgxm_worker-wrap", 0.05) == WORDS

    obs_a.close()
    obs_b.close()
    # Final close restores the external wrapper cleanly; subsequent calls do not recurse.
    assert fake_actor.unhandled_fault_hook is external_wrapper
    events.clear()
    fake_actor.unhandled_fault_hook(_Fault("dgxm_worker-after", _fault_text("dgxm_worker-after", ALT_WORDS)))
    assert events == ["wrap:dgxm_worker-after", "orig:dgxm_worker-after"]


def test_deadline_expiry_during_name_read_or_wait_rejects_buffered_evidence(monkeypatch):
    # Case 1: deadline expires while workers._name is resolving, even with buffered fault.
    now = [100.0]

    def expire_during_name(_timeout):
        now[0] = 105.0

    err_after_name, _, _, _, _ = _run_factory(
        monkeypatch,
        mesh_name="dgxm_worker-late-name",
        startup_timeout_s=1.0,
        clock=lambda: now[0],
        init_exc=RuntimeError(GENERIC),
        name_future=_FakeFuture("dgxm_worker-late-name", on_get=expire_during_name),
        on_spawn=lambda actor, _w: actor.unhandled_fault_hook(
            _Fault("dgxm_worker-late-name", _fault_text("dgxm_worker-late-name"))),
    )
    assert err_after_name.original_text == GENERIC

    # Case 2: condition wakeup occurs at or after deadline even if a fault arrived then.
    obs = mesh_spawn_diag.SpawnFaultObserver()
    ticks = iter([50.0, 50.0, 51.0])
    monkeypatch.setattr(mesh_spawn_diag.time, "monotonic", lambda: next(ticks, 51.0))

    def wait_and_deliver(_timeout):
        obs._words_by_mesh["dgxm_worker-wakeup"] = [WORDS]
        return True

    monkeypatch.setattr(obs._cond, "wait", wait_and_deliver)
    assert obs.wait_for_mesh("dgxm_worker-wakeup", 0.5, deadline=50.5) is None


def test_final_close_unwinds_earlier_registry_dispatcher_when_wrapper_restores_it(monkeypatch):
    events: list[str] = []

    def original_hook(failure) -> None:
        events.append(f"orig:{failure.mesh_name}")

    fake_actor = SimpleNamespace(unhandled_fault_hook=original_hook)
    monkeypatch.setitem(sys.modules, "monarch.actor", fake_actor)

    obs_a = mesh_spawn_diag.observe_spawn_faults()
    d1 = fake_actor.unhandled_fault_hook

    def wrapper(failure) -> None:
        events.append(f"wrap:{failure.mesh_name}")
        d1(failure)

    fake_actor.unhandled_fault_hook = wrapper
    obs_b = mesh_spawn_diag.observe_spawn_faults()
    assert fake_actor.unhandled_fault_hook is not wrapper

    # External wrapper tears down and restores D1 before final observer close.
    fake_actor.unhandled_fault_hook = d1
    obs_a.close()
    obs_b.close()

    # Final close unwinds D1 back to original_hook rather than leaving D1 installed.
    assert fake_actor.unhandled_fault_hook is original_hook
    fake_actor.unhandled_fault_hook(_Fault("dgxm_worker-clean", _fault_text("dgxm_worker-clean")))
    assert events == ["orig:dgxm_worker-clean"]


def test_distinct_nested_fault_delivered_through_wrapper_reaches_observers(monkeypatch):
    seen: list[str] = []

    def original_hook(failure) -> None:
        seen.append(str(failure.mesh_name))

    fake_actor = SimpleNamespace(unhandled_fault_hook=original_hook)
    monkeypatch.setitem(sys.modules, "monarch.actor", fake_actor)

    obs_a = mesh_spawn_diag.observe_spawn_faults()
    d1 = fake_actor.unhandled_fault_hook
    nested_fault = _Fault("dgxm_worker-nested", _fault_text("dgxm_worker-nested", ALT_WORDS))

    def wrapper(failure) -> None:
        # Synchronously deliver a distinct fault through D1 while handling failure.
        d1(nested_fault)
        d1(failure)

    fake_actor.unhandled_fault_hook = wrapper
    obs_b = mesh_spawn_diag.observe_spawn_faults()

    primary_fault = _Fault("dgxm_worker-primary", _fault_text("dgxm_worker-primary", WORDS))
    fake_actor.unhandled_fault_hook(primary_fault)

    assert obs_a.wait_for_mesh("dgxm_worker-primary", 0.05) == WORDS
    assert obs_b.wait_for_mesh("dgxm_worker-primary", 0.05) == WORDS
    assert obs_a.wait_for_mesh("dgxm_worker-nested", 0.05) == ALT_WORDS
    assert obs_b.wait_for_mesh("dgxm_worker-nested", 0.05) == ALT_WORDS
    assert seen == ["dgxm_worker-nested", "dgxm_worker-primary"]

    obs_a.close()
    obs_b.close()
    assert fake_actor.unhandled_fault_hook is wrapper


def test_final_close_restores_unhashable_callable_hook_by_identity(monkeypatch):
    seen: list[str] = []

    class _UnhashableHook:
        __hash__ = None  # type: ignore[assignment]

        def __call__(self, failure) -> None:
            seen.append(str(failure.mesh_name))

    unhashable = _UnhashableHook()
    fake_actor = SimpleNamespace(unhandled_fault_hook=unhashable)
    monkeypatch.setitem(sys.modules, "monarch.actor", fake_actor)

    obs = mesh_spawn_diag.observe_spawn_faults()
    assert fake_actor.unhandled_fault_hook is not unhashable
    fake_actor.unhandled_fault_hook(_Fault("dgxm_worker-u", _fault_text("dgxm_worker-u", WORDS)))
    assert obs.wait_for_mesh("dgxm_worker-u", 0.05) == WORDS
    assert seen == ["dgxm_worker-u"]

    obs.close()
    assert fake_actor.unhandled_fault_hook is unhashable
