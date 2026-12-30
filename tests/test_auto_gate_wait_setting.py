"""DGXM_AUTO_GATE_WAIT is read at use, and a malformed value never stops the pack.

It was read at import with a bare ``float()``, so a typo in the setting raised
while ComfyUI imported the node pack and every DGX Monarch node went missing.
Now each wait reads it, and a value that is not a number of seconds, zero or
more, takes the default with one warning (nodes/gate_process_state.py).
"""
from __future__ import annotations

import importlib
import logging
import threading

import pytest

from dgx_monarch.nodes import gate_process_state

DEFAULT = gate_process_state._AUTO_GATE_WAIT_DEFAULT_S


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(gate_process_state, "_AUTO_GATE_WAIT_S", None)
    monkeypatch.setattr(gate_process_state, "_WAIT_WARNED", set())


@pytest.mark.parametrize("raw", ["junk", "", "nan", "NaN", "inf", "-inf", "-5", "1e999"])
def test_a_malformed_wait_takes_the_default_with_one_warning(monkeypatch, caplog, raw):
    monkeypatch.setenv("DGXM_AUTO_GATE_WAIT", raw)
    with caplog.at_level(logging.WARNING):
        assert gate_process_state.auto_gate_wait_s() == DEFAULT
        assert gate_process_state.auto_gate_wait_s() == DEFAULT
    warned = [record for record in caplog.records if "DGXM_AUTO_GATE_WAIT" in record.getMessage()]
    assert len(warned) == 1


@pytest.mark.parametrize(("raw", "seconds"), [("90", 90.0), ("0", 0.0), (" 12.5 ", 12.5)])
def test_a_good_wait_is_read_at_use(monkeypatch, caplog, raw, seconds):
    monkeypatch.setenv("DGXM_AUTO_GATE_WAIT", raw)
    with caplog.at_level(logging.WARNING):
        assert gate_process_state.auto_gate_wait_s() == seconds
    assert not caplog.records


@pytest.mark.parametrize("raw", ["1e10", "1e300"])
def test_a_wait_meant_as_for_ever_is_one_a_condition_can_take(monkeypatch, caplog, raw):
    monkeypatch.setenv("DGXM_AUTO_GATE_WAIT", raw)
    condition = threading.Condition()
    answers = iter([False, True])
    waker = threading.Timer(0.05, lambda: condition.acquire() and (condition.notify_all(), condition.release()))
    with condition:
        waker.start()
        assert condition.wait_for(lambda: next(answers), timeout=gate_process_state.auto_gate_wait_s())
    assert not caplog.records


def test_no_setting_waits_the_default(monkeypatch):
    monkeypatch.delenv("DGXM_AUTO_GATE_WAIT", raising=False)
    assert gate_process_state.auto_gate_wait_s() == DEFAULT


def test_a_malformed_setting_does_not_stop_the_module_from_importing(monkeypatch):
    monkeypatch.setenv("DGXM_AUTO_GATE_WAIT", "thirty minutes")
    reloaded = importlib.reload(gate_process_state)
    try:
        assert reloaded.auto_gate_wait_s() == DEFAULT
    finally:
        monkeypatch.delenv("DGXM_AUTO_GATE_WAIT")
        importlib.reload(gate_process_state)


def test_a_test_override_still_wins(monkeypatch):
    monkeypatch.setenv("DGXM_AUTO_GATE_WAIT", "junk")
    monkeypatch.setattr(gate_process_state, "_AUTO_GATE_WAIT_S", 1.0)
    assert gate_process_state.auto_gate_wait_s() == 1.0
