"""One progress receiver shared by every DP group's result leader.

Normal submission hands one receiver's port to every rank. Each DP group has
its own result leader, and each leader sends its steps and then its own done.
The first leader's done therefore says nothing about the other groups: the
pump must keep draining, and keep the liveness stamp fresh, until the driver
that owns the receiver closes it.
"""
from __future__ import annotations

import queue
import sys
import threading
import time
import types

import pytest

import comfy_interrupt_helpers
from dgx_monarch import first_render, mesh_lease, mesh_runtime, telemetry
from dgx_monarch.progress import ProgressReceiver


@pytest.fixture
def inert_channel(monkeypatch):
    """The real receiver over a queue-backed channel, never a native client."""
    monkeypatch.setattr(telemetry, "render_progress", telemetry.RenderProgress())
    monkeypatch.setattr(first_render, "note_proof_render", lambda: None)

    class Future:
        def __init__(self, messages):
            self.messages = messages

        def get(self, timeout=None):
            return self.messages.get(timeout=timeout)

    class Receiver:
        def __init__(self, messages):
            self.messages = messages

        def recv(self):
            return Future(self.messages)

    class Port:
        def __init__(self, messages):
            self.messages = messages

        def send(self, value):
            self.messages.put(value)

    class Channel:
        @staticmethod
        def open():
            messages = queue.Queue()
            return Port(messages), Receiver(messages)

    actor = types.ModuleType("monarch.actor")
    actor.Channel = Channel
    monkeypatch.setitem(sys.modules, "monarch.actor", actor)
    opened: list[ProgressReceiver] = []
    yield opened
    for receiver in opened:
        receiver.__exit__(None, None, None)


def _open(opened, on_step):
    receiver = ProgressReceiver(8, on_step=on_step)
    opened.append(receiver)
    receiver.__enter__()
    return receiver


def test_a_leaders_done_does_not_stop_the_shared_pump(inert_channel):
    """The second DP group's steps still reach the bar after the first's done."""
    seen: list[dict] = []
    second_step = threading.Event()

    def on_step(message):
        seen.append(message)
        if message.get("leader") == "b":
            second_step.set()

    receiver = _open(inert_channel, on_step)
    receiver.port.send({"step": 8, "total": 8, "leader": "a"})
    receiver.port.send({"done": True})
    receiver.port.send({"step": 3, "total": 8, "leader": "b"})
    assert second_step.wait(2.0), "the pump stopped at the first leader's done"
    assert receiver._thread.is_alive()
    stamp = receiver.activity()
    receiver.port.send({"step": 4, "total": 8, "leader": "b"})
    deadline = time.monotonic() + 2.0
    while receiver.activity() == stamp and time.monotonic() < deadline:
        time.sleep(0.01)
    assert receiver.activity() > stamp
    receiver.__exit__(None, None, None)
    assert not receiver._thread.is_alive()
    assert [m.get("leader") for m in seen] == ["a", "b", "b"]


def test_a_late_dp_group_outlives_the_silence_budget_and_still_collects(
        inert_channel, monkeypatch):
    """The review's case: one shared receiver, the first leader done, the
    second leader stepping for longer than the stall budget, then success."""
    monkeypatch.setenv(mesh_lease.SAMPLE_STALL_ENV, "0.5")
    monkeypatch.setattr(mesh_lease, "_STALL_SLICE_S", 0.02)
    landed = threading.Event()

    def fake_get(future, timeout_s, thread_name="x"):
        if landed.wait(timeout_s):
            return "value-mesh"
        raise TimeoutError("slice elapsed")

    monkeypatch.setattr(mesh_runtime, "get_off_loop", fake_get)
    receiver = _open(inert_channel, lambda _message: None)
    receiver.port.send({"step": 8, "total": 8})
    receiver.port.send({"done": True})

    def second_leader():
        # Three budgets of steps, each well inside the budget, then its done.
        end = time.monotonic() + 1.5
        step = 0
        while time.monotonic() < end:
            step += 1
            receiver.port.send({"step": step, "total": 64})
            time.sleep(0.05)
        receiver.port.send({"done": True})
        landed.set()

    worker = threading.Thread(target=second_leader, daemon=True)
    worker.start()
    try:
        out = mesh_lease.collect_with_liveness(
            None, object(), 30.0, receiver.activity)
    finally:
        landed.set()
        worker.join(5.0)
    assert out == "value-mesh"


def test_a_zero_step_render_still_ends_its_pump_at_close(inert_channel):
    """No leader message at all (a one-element custom schedule): the owner's
    close alone ends the pump, as before."""
    receiver = _open(inert_channel, lambda _message: None)
    assert receiver._thread.is_alive()
    receiver.__exit__(None, None, None)
    assert not receiver._thread.is_alive()


def test_a_leader_message_after_close_is_dropped(inert_channel):
    """Close is final: a step queued behind the owner's close never reaches
    the bar, so a late leader cannot drive a retired render."""
    seen: list[dict] = []
    receiver = _open(inert_channel, seen.append)
    receiver.port.send({"done": True})
    receiver.__exit__(None, None, None)
    receiver.port.send({"step": 1, "total": 8})
    time.sleep(0.05)
    assert seen == []
    assert not receiver._thread.is_alive()


def test_step_callback_and_progress_bar_exceptions_log_once_and_keep_receiving(
    inert_channel, monkeypatch,
):
    """An ordinary exception in on_step or ProgressBar.update_absolute logs once
    and leaves the pump alive so later messages still advance activity."""
    import logging
    import sys
    import types

    from dgx_monarch import progress

    clock = [10.0]
    monkeypatch.setattr(progress.time, "monotonic", lambda: clock[0])

    captured: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record):
            captured.append(record.getMessage())

    handler = _CaptureHandler(level=logging.WARNING)
    progress.log.addHandler(handler)
    try:
        seen: list[int] = []
        step1_done = threading.Event()
        step2_done = threading.Event()

        def flaky_step(msg):
            seen.append(msg["step"])
            if msg["step"] == 1:
                step1_done.set()
            elif msg["step"] == 2:
                step2_done.set()
            raise RuntimeError("callback boom")

        receiver = _open(inert_channel, flaky_step)
        t0 = receiver._last_activity
        clock[0] = 11.0
        receiver.port.send({"step": 1, "total": 4})
        assert step1_done.wait(timeout=2.0)
        t1 = receiver._last_activity
        assert t1 > t0
        clock[0] = 12.0
        receiver.port.send({"step": 2, "total": 4})
        assert step2_done.wait(timeout=2.0)
        t2 = receiver._last_activity
        assert t2 > t1
        assert seen == [1, 2]
        assert receiver._thread.is_alive()
        receiver.__exit__(None, None, None)
        warnings = [m for m in captured if "progress step callback failed" in m]
        assert len(warnings) == 1

        # Now exercise the ProgressBar.update_absolute branch too.
        captured.clear()
        bar_calls: list[int] = []
        bar1_done = threading.Event()
        bar2_done = threading.Event()

        class _FlakyBar:
            def __init__(self, _total):
                pass

            def update_absolute(self, step, _total):
                bar_calls.append(step)
                if step == 1:
                    bar1_done.set()
                elif step == 2:
                    bar2_done.set()
                raise RuntimeError("bar boom")

        monkeypatch.setitem(sys.modules, "comfy.utils", types.SimpleNamespace(ProgressBar=_FlakyBar))
        clock[0] = 20.0
        receiver = _open(inert_channel, None)
        b0 = receiver._last_activity
        clock[0] = 21.0
        receiver.port.send({"step": 1, "total": 4})
        assert bar1_done.wait(timeout=2.0)
        b1 = receiver._last_activity
        assert b1 > b0
        clock[0] = 22.0
        receiver.port.send({"step": 2, "total": 4})
        assert bar2_done.wait(timeout=2.0)
        b2 = receiver._last_activity
        assert b2 > b1
        assert bar_calls == [1, 2]
        assert receiver._thread.is_alive()
        receiver.__exit__(None, None, None)
        warnings = [m for m in captured if "progress step callback failed" in m]
        assert len(warnings) == 1
    finally:
        progress.log.removeHandler(handler)


def _until(condition, seconds=10.0):
    """Wait for ``condition``; the bound only ends a test that fails."""
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


@pytest.mark.parametrize("surface", ["the receiver's own bar", "a node's step hook"])
def test_a_cancel_the_progress_bar_meets_first_still_reaches_the_workers(
        inert_channel, monkeypatch, surface):
    """ComfyUI's progress hook clears the interrupt flag as it raises. The pump
    gives the flag back, so the cancel monitor and the render still see it."""
    flag = comfy_interrupt_helpers.install(monkeypatch)
    updates: list[int] = []

    class Bar:
        def __init__(self, _total):
            pass

        def update_absolute(self, step, _total):
            updates.append(step)
            flag.throw_exception_if_processing_interrupted()

    monkeypatch.setitem(sys.modules, "comfy.utils", types.SimpleNamespace(ProgressBar=Bar))
    bar = Bar(8)
    hook = None if surface == "the receiver's own bar" else (
        lambda message: bar.update_absolute(message["step"], message["total"]))
    cancelled = threading.Event()
    receiver = ProgressReceiver(8, on_step=hook, on_cancel=cancelled.set)
    inert_channel.append(receiver)
    # The user cancels, and the step arrives before the monitor's next look.
    flag.monitor_may_read.clear()
    flag.interrupt_current_processing()
    receiver.__enter__()
    receiver.port.send({"step": 1, "total": 8})

    assert flag.taken.wait(10.0)
    assert cancelled.wait(10.0), "the Workers were never told of the cancel"
    # The render's own check reads the same flag when the Workers answer.
    assert flag.processing_interrupted()
    # The stream goes on, and no later step takes the flag again.
    stamp = receiver.activity()
    receiver.port.send({"step": 2, "total": 8})
    assert _until(lambda: receiver.activity() > stamp)
    assert receiver._thread.is_alive()
    receiver.__exit__(None, None, None)
    assert flag.processing_interrupted()
    assert updates == [1]


def test_a_step_after_the_cancel_was_sent_leaves_the_flag_for_the_render(
        inert_channel, monkeypatch):
    """A step already on its way when the cancel goes out must not take the flag
    the render reads to end as an interrupt rather than as a failed node."""
    flag = comfy_interrupt_helpers.install(monkeypatch)
    cancelled = threading.Event()
    receiver = ProgressReceiver(
        8, on_step=lambda _message: flag.throw_exception_if_processing_interrupted(),
        on_cancel=cancelled.set)
    inert_channel.append(receiver)
    receiver.__enter__()
    flag.interrupt_current_processing()
    assert cancelled.wait(10.0)
    receiver.port.send({"step": 1, "total": 8})
    assert flag.taken.wait(10.0)
    assert _until(flag.processing_interrupted)
    assert receiver._thread.is_alive()


class _Exit(BaseException):
    """An exit neither ComfyUI nor the receiver knows."""


def test_an_exit_that_is_no_interrupt_still_ends_the_pump(inert_channel, monkeypatch):
    """Only ComfyUI's interrupt is given back. Any other exit is not hidden."""
    flag = comfy_interrupt_helpers.install(monkeypatch)
    escaped: list[type] = []
    monkeypatch.setattr(threading, "excepthook", lambda args: escaped.append(args.exc_type))

    def leave(_message):
        raise _Exit()

    receiver = _open(inert_channel, leave)
    receiver.port.send({"step": 1, "total": 8})
    receiver._thread.join(10.0)
    assert not receiver._thread.is_alive()
    assert escaped == [_Exit]
    assert not flag.processing_interrupted()


class _SilentReceive:
    """One native receive: a get() that times out leaves it running."""

    def __init__(self, messages, silences):
        self.messages = messages
        self.silences = silences

    def get(self, timeout=None):
        assert timeout == 3600
        if self.silences:
            self.silences.pop()()
        return self.messages.get(timeout=timeout)


def _silent_channel(monkeypatch, silences, send=None):
    """A channel whose first receive goes silent; returns every receive opened."""
    messages: queue.Queue = queue.Queue()
    receives: list[_SilentReceive] = []

    def recv():
        receives.append(_SilentReceive(messages, silences if not receives else []))
        return receives[-1]

    port = types.SimpleNamespace(send=send or messages.put)
    monkeypatch.setattr(
        sys.modules["monarch.actor"], "Channel",
        types.SimpleNamespace(open=lambda: (port, types.SimpleNamespace(recv=recv))))
    return messages, receives


def test_a_render_that_waits_past_the_receive_limit_keeps_its_progress(
        inert_channel, monkeypatch):
    """A pipelined render is silent until the renders before it end, which can
    take hours. Its receive timing out is not the end of its stream, and the
    receive still runs, so a second one could lose the first step."""
    silent = threading.Event()

    def time_out():
        silent.set()
        raise TimeoutError

    _messages, receives = _silent_channel(monkeypatch, [time_out])
    seen: list[int] = []
    receiver = _open(inert_channel, lambda message: seen.append(message["step"]))
    assert silent.wait(10.0)
    stamp = receiver.activity()
    receiver.port.send({"step": 1, "total": 8})
    assert _until(lambda: seen == [1]), "nobody read the step the render sent in its turn"
    assert receiver.activity() > stamp
    assert receiver._thread.is_alive()
    # The first receive delivered the step; the second one waits for the next.
    assert _until(lambda: len(receives) == 2)
    receiver.__exit__(None, None, None)
    assert not receiver._thread.is_alive()


def test_a_closed_receiver_whose_close_message_failed_ends_at_the_receive_limit(
        inert_channel, monkeypatch):
    """The receive limit still bounds the thread of a render that is over."""
    limit = threading.Event()

    def time_out():
        limit.wait(10.0)
        raise TimeoutError

    def broken(_message):
        raise RuntimeError("the port is gone")

    _messages, receives = _silent_channel(monkeypatch, [time_out], send=broken)
    receiver = _open(inert_channel, lambda _message: None)
    receiver.signal_close()
    assert receiver._thread.is_alive()
    limit.set()
    receiver._thread.join(10.0)
    assert not receiver._thread.is_alive()
    assert len(receives) == 1


def test_a_receive_that_only_ever_times_out_does_not_keep_the_thread_busy(
        inert_channel, monkeypatch):
    """A receive can end in a TimeoutError of its own, and then every wait on it
    returns at once. The thread pauses between waits, and a close ends the pause."""
    waits: list[float] = []

    class Failed:
        def get(self, timeout=None):
            waits.append(time.monotonic())
            raise TimeoutError

    monkeypatch.setattr(
        sys.modules["monarch.actor"], "Channel",
        types.SimpleNamespace(open=lambda: (
            types.SimpleNamespace(send=lambda _message: None),
            types.SimpleNamespace(recv=Failed))))
    receiver = _open(inert_channel, lambda _message: None)
    assert _until(lambda: waits)
    time.sleep(0.2)
    # A second or more lies between two waits, however slow this machine is.
    assert len(waits) <= time.monotonic() - waits[0] + 1
    receiver.signal_close()
    receiver._thread.join(10.0)
    assert not receiver._thread.is_alive()
