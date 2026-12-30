"""No render waits without end for a lock that another process holds.

A second process takes the lock and stops there, as one does under Ctrl-Z or in a frozen
cgroup. Every write on a render's way gives up at its deadline and then does what it does
when the file cannot be written, and the log names the file and the command that shows the
holder.
"""
from __future__ import annotations

import fcntl
import re
import subprocess
import sys
import threading
import time
import types

import pytest

from dgx_monarch import consent_store, file_lock, gate_ledger, gate_ledger_io
from dgx_monarch.actor import store_family
from test_consent_endpoints import _seam_fields

_HOLD = """import fcntl, sys, time
handle = open(sys.argv[1], "a+b")
fcntl.flock(handle, fcntl.LOCK_EX)
print("held", flush=True)
time.sleep(600)
"""


@pytest.fixture
def stopped_holder(monkeypatch):
    """Hold a file's lock in a process of its own until the test ends."""
    for module in (file_lock, gate_ledger_io):
        monkeypatch.setattr(module, "WRITE_DEADLINE_S", 0.6)
    # told at the first refused try, before any sleep: a pause of the machine cannot skip it
    monkeypatch.setattr(file_lock, "_TOLD_AFTER_S", 0.0)
    holders = []

    def hold(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        holder = subprocess.Popen([sys.executable, "-c", _HOLD, str(path)], stdout=subprocess.PIPE, text=True)
        holders.append(holder)
        assert holder.stdout.readline() == "held\n"

    yield hold
    for holder in holders:
        holder.kill()
        holder.communicate()


@pytest.fixture
def output(tmp_path, monkeypatch):
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_output_directory = lambda: str(tmp_path)
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    return tmp_path


def _bounded(write, *errors):
    """Run ``write`` in a thread, so that a wait without end fails here and does not hang."""
    answer = []

    def run():
        try:
            answer.append(write())
        except errors as exc:
            answer.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    started = time.monotonic()
    thread.start()
    thread.join(20)
    assert not thread.is_alive(), "the write still waits for the lock"
    assert time.monotonic() - started >= 0.5
    return answer[0]


def _says_who_holds(caplog, path):
    waiting, missed = [record.getMessage() for record in caplog.records
                       if file_lock.holder_command(str(path)) in record.getMessage()]
    told = re.match(r"waiting up to (\S+) s for the lock on ", waiting)
    assert told and 0 < float(told[1]) <= 0.6 and str(path) in waiting  # what is left once the file is open
    assert f"another process held the lock on {str(path)!r} for more than 0.6 s" in missed


@pytest.mark.parametrize("deadline_s, lines", [(1.9, 0), (30.0, 1)])
def test_a_wait_of_more_than_two_seconds_is_told_once(tmp_path, monkeypatch, caplog, deadline_s, lines):
    clock = types.SimpleNamespace(now=100.0)

    def sleep(seconds):
        clock.now += seconds

    monkeypatch.setattr(file_lock, "time", types.SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    path = tmp_path / "row.jsonl"
    with open(path, "a+b") as holder, open(path, "a+b") as waiter:
        fcntl.flock(holder, fcntl.LOCK_EX)
        assert file_lock.flock_within(waiter.fileno(), fcntl.LOCK_EX, deadline_s, path=str(path)) is False
    assert clock.now == pytest.approx(100.0 + deadline_s)
    said = [record.getMessage() for record in caplog.records]
    assert said == [f"waiting up to {deadline_s:g} s for the lock on {path}, which another process holds; "
                    f"`{file_lock.holder_command(str(path))}` shows which one"] * lines


def test_a_verdict_row_ends_as_an_unwritten_one(output, stopped_holder, caplog):
    ledger = gate_ledger.GateLedger(str(output))
    stopped_holder(output / gate_ledger.LEDGER_NAME)
    assert _bounded(lambda: ledger.record("combo", "sig", "commit", "PASS")) is False
    _says_who_holds(caplog, ledger.path)
    assert ledger.entries() == []


def test_a_first_use_does_not_start_without_its_row(output, stopped_holder):
    ledger = gate_ledger.GateLedger(str(output))
    stopped_holder(output / gate_ledger.LEDGER_NAME)
    refused = _bounded(lambda: ledger.begin_retest_required("combo", "sig", "commit", [{"mode": "uly2"}]),
                       gate_ledger.GateLedgerWriteError)
    assert isinstance(refused, gate_ledger.GateLedgerWriteError)
    assert "another process held the lock" in str(refused)
    assert file_lock.holder_command(ledger.path) in str(refused)


@pytest.mark.parametrize("row", ["use", "bypass"])
def test_a_waived_render_goes_on_and_the_log_says_its_row_is_missing(
        output, monkeypatch, stopped_holder, caplog, row):
    from dgx_monarch.nodes import consent_projection, consent_waiver

    fields = _seam_fields()
    monkeypatch.setattr(consent_waiver, "_PENDING_AUDIT", {"run": fields})
    monkeypatch.setattr(consent_projection, "_AUDITED_NON_MEMO_GRANTS", {})
    bypass = types.SimpleNamespace(key=None, consent_source="env", kind=fields["kind"], id="c" * 32,
                                   reason="headless", file_identity="1:2:3")
    ledger = output / gate_ledger.LEDGER_NAME
    stopped_holder(ledger)
    if row == "use":
        _bounded(lambda: consent_waiver._record_use_row({
            "run_id": "run", "kind": "waive-known-wrong:ring-pad", "guard": "ring_pad", "consent_id": "d" * 32,
            "stamp": "rendered-under-waiver"}))
    else:
        _bounded(lambda: consent_projection.audit_non_memo_grant(
            bypass, combo_key=fields["combo_key"], artifacts=fields["artifacts"], unet_name="m.safetensors",
            path=str(output / "m.safetensors"), context={}))
        assert consent_projection._AUDITED_NON_MEMO_GRANTS == {}  # the next bypass tries again
    _says_who_holds(caplog, ledger)
    assert "was not written to the identity-gate ledger, for the reason logged above" in caplog.text
    assert ledger.read_bytes() == b""


def test_a_load_goes_on_without_the_family_memo(tmp_path, monkeypatch, stopped_holder, caplog):
    monkeypatch.setattr(store_family, "_MEMO_LOCK_DEADLINE_S", 0.6)
    memo = tmp_path / "cache" / "family_memo.json"
    stopped_holder(memo.with_name(f"{memo.name}.lock"))
    _bounded(lambda: store_family.memoize_family(
        "model", "krea2", identity=lambda path: path, memo_path=str(memo), lock=threading.Lock(),
        limit=4, logger=store_family.log))
    _says_who_holds(caplog, f"{memo}.lock")
    assert "family memo not written, and the load goes on" in caplog.text
    assert not memo.exists()


def test_a_consent_write_without_a_deadline_lets_the_renders_look_up(tmp_path, monkeypatch, stopped_holder):
    """The writer holds the process lock while it waits, and every render's lookup takes it."""
    memo = tmp_path / "consent_memo.json"
    monkeypatch.setattr(consent_store, "MEMO_PATH", str(memo))
    stopped_holder(memo.with_name(f"{memo.name}.lock"))
    refused = _bounded(lambda: consent_store.remove_grant("key"), consent_store.MemoTimeoutError)
    assert isinstance(refused, consent_store.MemoTimeoutError)
    assert "was not written: another process held the lock" in str(refused)
    assert consent_store.read()["consents"] == {}
