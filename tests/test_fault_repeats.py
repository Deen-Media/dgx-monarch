"""The repeat gate behind the unhandled fault hook.

The hook-level behavior (one whole report, one toast, counted repeats) is
pinned beside the other hook tests in ``test_teardown_and_preflight.py``.
"""
from __future__ import annotations

import threading

from dgx_monarch import fault_repeats

_FAULT = ("MeshFailure(event=Supervision event: actor <client> failed:\n"
          "  undeliverable message to cast.anon-0<abc>:castmessage<def>\n"
          "  \terror: delivery failure: ttl expired for cast.anon-0<abc>\n)")


class _Log:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self._lock = threading.Lock()

    def error(self, message: str, *args) -> None:
        with self._lock:
            self.lines.append(message % args)


def test_the_first_report_is_whole_and_repeats_are_counted_at_powers_of_two():
    gate, log = fault_repeats.RepeatGate(), _Log()
    verdicts = [gate.first_report(_FAULT, log) for _ in range(792)]
    assert verdicts[0] is True and not any(verdicts[1:])
    # The 2026-10-04 session, 792 identical faults: nine lines instead of 791.
    assert [line.split(" times: ")[0] for line in log.lines] == [
        f"cluster fault repeated {count}" for count in (2, 4, 8, 16, 32, 64, 128, 256, 512)]
    assert all("undeliverable message to cast.anon-0<abc>" in line for line in log.lines)


def test_a_different_fault_is_news_and_starts_a_new_count():
    gate, log = fault_repeats.RepeatGate(), _Log()
    other = _FAULT.replace("abc", "xyz")
    assert gate.first_report(_FAULT, log) is True
    assert gate.first_report(_FAULT, log) is False
    assert gate.first_report(other, log) is True
    # The earlier fault returning is a change too, so it is reported whole.
    assert gate.first_report(_FAULT, log) is True
    assert gate.first_report(_FAULT, log) is False
    assert [line.split(" times: ")[0] for line in log.lines] == [
        "cluster fault repeated 2", "cluster fault repeated 2"]


def test_two_gates_do_not_share_a_count():
    first, second, log = fault_repeats.RepeatGate(), fault_repeats.RepeatGate(), _Log()
    assert first.first_report(_FAULT, log) is True
    assert second.first_report(_FAULT, log) is True
    assert log.lines == []


def test_the_headline_names_the_failed_actor_and_the_reason():
    assert fault_repeats.headline(_FAULT) == (
        "MeshFailure(event=Supervision event: actor <client> failed: "
        "undeliverable message to cast.anon-0<abc>:castmessage<def>")
    assert fault_repeats.headline("one line") == "one line"
    assert len(fault_repeats.headline("x" * 500)) == 200


def test_concurrent_reports_lose_no_repeat():
    """One report is held between reading the count and writing it back until a second has
    either come to wait for the lock or, with no lock to stop it, run to its end."""
    inside, second_is_out = threading.Event(), threading.Event()

    class HeldGate(fault_repeats.RepeatGate):
        @property
        def _count(self) -> int:
            count = self.__dict__["count"]
            if threading.current_thread().name == "held" and not inside.is_set():
                inside.set()
                assert second_is_out.wait(30)
            return count

        @_count.setter
        def _count(self, value: int) -> None:
            self.__dict__["count"] = value

    class Watched:
        """The gate's own lock, telling when a thread finds it taken."""

        def __init__(self, lock) -> None:
            self._lock = lock

        def __enter__(self):
            if getattr(self._lock, "locked", lambda: False)():
                second_is_out.set()
            return self._lock.__enter__()

        def __exit__(self, *exc):
            return self._lock.__exit__(*exc)

    gate, log = HeldGate(), _Log()
    assert gate.first_report(_FAULT, log) is True
    gate._lock = Watched(gate._lock)

    def second() -> None:
        gate.first_report(_FAULT, log)
        second_is_out.set()

    threads = [threading.Thread(target=gate.first_report, args=(_FAULT, log), name="held"),
               threading.Thread(target=second)]
    threads[0].start()
    assert inside.wait(30)
    threads[1].start()
    for thread in threads:
        thread.join(timeout=30)
    assert gate._count == 3
    assert [int(line.split()[3]) for line in log.lines] == [2]
