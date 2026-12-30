"""Signal observer startup/lifetime without a GUI or model runtime."""
from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from dgx_monarch.cli import comfy_top_signal

# The driver's own entry point, telling when it comes to read its gate.
_AT_THE_GATE = """import os, runpy, sys
arrived, real_read = sys.argv[1], os.read
def read(fd, count):
    open(arrived, "w").close()
    return real_read(fd, count)
os.read = read
del sys.argv[:2]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def test_driver_cannot_execute_before_ready_foreground_release(tmp_path, monkeypatch):
    """The observer starts only once the driver has read its gate or run past it, and the
    order of the ready byte and the release byte is recorded, so no fast start hides a lost gate."""
    marker, arrived = tmp_path / "driver-executed", tmp_path / "at-the-gate"
    real_popen, real_read, real_write = subprocess.Popen, os.read, os.write
    order = []

    def spawn(command, **kwargs):
        if command[4] == "driver":
            command = [*command[:3], "-c", _AT_THE_GATE, str(arrived), *command[3:]]
        else:
            deadline = time.monotonic() + 30
            while not (arrived.exists() or marker.exists()):
                assert time.monotonic() < deadline, "the driver neither reached its gate nor ran"
                time.sleep(.01)
            order.append("observer")
        return real_popen(command, **kwargs)

    def read(fd, count):
        data = real_read(fd, count)
        if data == b"R":
            order.append("ready")
        return data

    def write(fd, data):
        if data == b"G":
            order.append("release")
        return real_write(fd, data)

    monkeypatch.setattr(comfy_top_signal.subprocess, "Popen", spawn)
    monkeypatch.setattr(comfy_top_signal.os, "read", read)
    monkeypatch.setattr(comfy_top_signal.os, "write", write)
    command = [sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"]
    bridge = comfy_top_signal.ForegroundDriver(command)
    try:
        assert arrived.exists() and not marker.exists()
        assert order == ["observer", "ready"]
        assert bridge.driver is not None
        bridge.release()
        assert bridge.driver.wait(timeout=30) == 0
        assert marker.exists()
    finally:
        bridge.close()
    assert order == ["observer", "ready", "release"]
    assert bridge.observer is not None and bridge.observer.returncode == 0


def test_observer_handshake_failure_never_executes_driver_and_reaps_children(tmp_path, monkeypatch):
    marker = tmp_path / "must-not-exist"
    real_popen = subprocess.Popen
    children = []
    def spawn(command, **kwargs):
        if command[4] == "observe":
            command = [sys.executable, "-I", "-S", "-c", "pass"]
        child = real_popen(command, **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(comfy_top_signal.subprocess, "Popen", spawn)
    with pytest.raises(OSError, match="observer did not become ready"):
        comfy_top_signal.ForegroundDriver([
            sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()",
        ])
    assert not marker.exists()
    assert len(children) == 2 and all(child.poll() is not None for child in children)
