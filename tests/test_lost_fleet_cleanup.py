"""A lost fleet's cleanup: started when the loss is seen, and waited for by the next render.

The fault hook starts the stop of a fleet whose Worker mesh Monarch reports
with crashed ranks (``fault_cleanup``), so an idle loss no longer waits for a
status call or a render to be cleaned up. A render that meets that stop, or
any cleanup of the driver's, waits for it at ``mesh.get_mesh`` and
``mesh.ensure_live`` and then attaches (``cleanup_wait``), where it used to be
refused until the stop ended.

CPU only: the driver fixture of test_restart_reattach (no Monarch, no ssh).
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from dgx_monarch import cleanup_wait, driver_exit, fault_cleanup, mesh_helpers, reconcile_running, retired_meshes
from dgx_monarch import mesh as mesh_mod
from test_restart_reattach import (
    SOURCE,
    _reconcile_running,
    driver,  # noqa: F401  # a fixture, used by name
)

NAME = "dgxm_worker-LostMesh01"
# The event the pair's driver logged about 30 s after an idle Worker loss (uids replaced).
LIVENESS = ("MeshFailure(mesh_name={name}, crashed_ranks={ranks}, event=Supervision event: actor "
            "<root>.<dgx_monarch.actor.worker.GPUWorker dgxm_worker{{'hosts': 1/2, 'gpus': 0/1}}> "
            "failed:\n  supervision liveness failed)")


class _MeshFailure:
    """What Monarch hands the fault hook: its text, mesh name and crashed ranks."""

    def __init__(self, name: str = NAME, ranks: list[int] | None = None) -> None:
        self.mesh_name, self.crashed_ranks = name, [1] if ranks is None else ranks

    def __str__(self) -> str:
        return LIVENESS.format(name=self.mesh_name, ranks=self.crashed_ranks)


@pytest.fixture
def hooked(driver, monkeypatch):  # noqa: F811
    """The real fault hook, installed on the driver fixture's Monarch, and a held fleet recorded as NAME."""
    import monarch.actor as monarch_actor

    from test_restart_reattach import _HeldProcs

    monkeypatch.setattr(monarch_actor, "unhandled_fault_hook", None)
    assert mesh_helpers.install_unhandled_fault_hook(lambda: (True, False, False), lambda: frozenset())
    handle = mesh_mod.get_mesh(mode="cluster", config_path=SOURCE)
    release = threading.Event()
    handle.procs = _HeldProcs(release)
    retired_meshes.remember(handle.workers, NAME)
    yield SimpleNamespace(hook=monarch_actor.unhandled_fault_hook, handle=handle, release=release,
                          driver=driver)
    release.set()
    retired_meshes.reset()


def _until(predicate, within_s: float = 5.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def test_the_fault_hook_starts_the_stop_of_a_held_fleet_it_reports_lost(hooked):
    """An idle loss was cleaned up only when a status call or a render asked (on the
    pair the stop began 76 s in, right after an outside status call)."""
    hooked.release.set()  # the stop confirms at once
    hooked.hook(_MeshFailure())
    assert _until(lambda: hooked.handle.teardown_complete)
    assert hooked.handle.defunct and len(hooked.handle.procs.stops) == 1
    assert any("fault hook starts the stop" in line for line in hooked.driver.lines)


def test_a_render_queued_behind_the_hooks_stop_waits_for_it_and_attaches(hooked):
    """Race 1 of the handed-on design: the stop the hook started is still running when
    the next render arrives. It waits for that stop, then attaches a fresh fleet."""
    hooked.hook(_MeshFailure())
    assert hooked.handle.procs.entered.wait(5.0)  # the hook's cleanup is inside its stop
    timer = threading.Timer(0.5, hooked.release.set)
    timer.start()
    try:
        fresh = mesh_mod.ensure_live(hooked.handle)
    finally:
        timer.cancel()
    assert fresh is not hooked.handle and hooked.handle.teardown_complete
    assert len(hooked.handle.procs.stops) == 1 and len(hooked.driver.dials) == 2


def test_the_hook_never_waits_on_the_handles_lock(hooked):
    """The hook runs on Monarch's thread: a render holding the fleet's lock must not
    hold it. The cleanup starts on its own thread once the lock is free."""
    holding, release = threading.Event(), threading.Event()

    def hold() -> None:
        with hooked.handle.lock:
            holding.set()
            release.wait(5.0)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert holding.wait(5.0)
    hooked.release.set()  # the stop confirms once it can run
    started = time.monotonic()
    try:
        hooked.hook(_MeshFailure())
        assert time.monotonic() - started < 0.5  # returned while the lock was still held
        assert not hooked.handle.defunct  # the publication waits for the lock on its own thread
    finally:
        release.set()
    assert _until(lambda: hooked.handle.teardown_complete)


@pytest.mark.parametrize("case", ["no_crashed_rank", "retired", "unrecorded", "defunct", "exiting"])
def test_the_hook_leaves_every_other_fleet_and_fault_alone(hooked, monkeypatch, case):
    failure = _MeshFailure()
    if case == "no_crashed_rank":
        failure = _MeshFailure(ranks=[])
    elif case == "retired":
        retired_meshes.retire(hooked.handle.workers)  # the pack began to stop it: its faults are expected
    elif case == "unrecorded":
        failure = _MeshFailure(name="dgxm_worker-SomeoneElse")
    elif case == "defunct":
        hooked.handle.defunct = True
    else:
        monkeypatch.setattr(driver_exit, "_EXITING", threading.Event())
        driver_exit._EXITING.set()
    assert fault_cleanup.on_fault(failure, str(failure)) is False
    hooked.hook(failure)
    time.sleep(0.3)
    assert hooked.handle.procs.stops == []
    assert hooked.handle._supervision_reconcile_thread is None


def test_the_crashed_ranks_are_read_from_the_text_when_the_field_is_missing():
    text = LIVENESS.format(name=NAME, ranks=[0, 1])
    assert fault_cleanup.crashed_ranks(object(), text) == (0, 1)
    assert fault_cleanup.crashed_ranks(object(), LIVENESS.format(name=NAME, ranks=[])) == ()


@pytest.mark.parametrize("door", ["ensure_live", "get_mesh"])
def test_a_render_that_meets_a_running_cleanup_waits_for_it_and_attaches(driver, door):  # noqa: F811
    """The render queued behind a lost Worker's render was refused "the driver is
    still stopping the previous Worker fleet" until the stop ended (on the pair,
    four renders refused over 70 s). It waits for that stop and attaches."""
    release = threading.Event()
    handle = _reconcile_running(driver, release)

    def waits():
        return any("waits for the driver's stop of the previous Worker fleet" in line for line in list(driver.lines))

    def end_the_stop():
        _until(waits)
        time.sleep(0.5)
        release.set()

    started = time.monotonic()
    threading.Thread(target=end_the_stop, daemon=True).start()
    try:
        fresh = (mesh_mod.ensure_live(handle) if door == "ensure_live"
                 else mesh_mod.get_mesh(mode="cluster", config_path=SOURCE))
    finally:
        release.set()
    assert time.monotonic() - started >= 0.4  # it waited for the running stop
    assert fresh is not handle and handle.teardown_complete
    assert len(handle.procs.stops) == 1 and len(driver.dials) == 2  # no stop of its own
    assert waits()


def test_a_status_poll_that_meets_a_running_cleanup_does_not_wait(driver):  # noqa: F811
    release = threading.Event()
    handle = _reconcile_running(driver, release)
    try:
        started = time.monotonic()
        with reconcile_running.caller_does_not_wait(), \
                pytest.raises(mesh_mod.MeshAttachError, match="still stopping"):
            mesh_mod.ensure_live(handle)
        assert time.monotonic() - started < 0.4
    finally:
        release.set()


def test_the_wait_ends_with_the_cleanups_own_bound_or_the_exit(monkeypatch):
    """A cleanup stuck past its bound is not waited for any longer, and the exit ends the wait."""
    gate = threading.Event()
    thread = threading.Thread(target=gate.wait, args=(10.0,), daemon=True)
    thread.start()
    handle = SimpleNamespace(_supervision_reconcile_thread=thread)
    setattr(handle, reconcile_running.RECONCILE_STARTED, time.monotonic())
    monkeypatch.setattr(reconcile_running, "reconcile_join_s", lambda: 0.3)
    started = time.monotonic()
    assert cleanup_wait.join_running(handle) is True
    assert time.monotonic() - started < 1.0
    monkeypatch.setattr(reconcile_running, "reconcile_join_s", lambda: 30.0)
    setattr(handle, reconcile_running.RECONCILE_STARTED, time.monotonic())
    exiting = threading.Event()
    monkeypatch.setattr(driver_exit, "_EXITING", exiting)
    threading.Timer(0.2, exiting.set).start()
    started = time.monotonic()
    cleanup_wait.join_running(handle)
    assert time.monotonic() - started < 1.0
    gate.set()


def test_cancel_ends_the_wait_within_one_slice(monkeypatch):
    """A render that waited for a running cleanup (up to its 170 s limit) ignored
    ComfyUI's Cancel; it was refused at once before the wait existed."""
    import sys
    import types

    class Interrupted(Exception):
        pass

    pressed = threading.Event()
    model_management = types.ModuleType("comfy.model_management")
    model_management.processing_interrupted = pressed.is_set

    def throw() -> None:
        if pressed.is_set():
            raise Interrupted()

    model_management.throw_exception_if_processing_interrupted = throw
    monkeypatch.setitem(sys.modules, "comfy.model_management", model_management)
    gate = threading.Event()
    thread = threading.Thread(target=gate.wait, args=(10.0,), daemon=True)
    thread.start()
    handle = SimpleNamespace(_supervision_reconcile_thread=thread)
    setattr(handle, reconcile_running.RECONCILE_STARTED, time.monotonic())
    threading.Timer(0.3, pressed.set).start()
    started = time.monotonic()
    try:
        with pytest.raises(Interrupted):
            cleanup_wait.join_running(handle)
        assert time.monotonic() - started < 0.3 + 2 * cleanup_wait.SLICE_S
    finally:
        gate.set()


def test_a_cleanup_never_waits_for_itself():
    handle = SimpleNamespace(_supervision_reconcile_thread=threading.current_thread())
    setattr(handle, reconcile_running.RECONCILE_STARTED, time.monotonic())
    assert cleanup_wait.join_running(handle) is False
