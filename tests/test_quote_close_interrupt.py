"""Check cancellation priority and late readers when closing a quote batch is interrupted."""
from asyncio import CancelledError
from concurrent.futures import CancelledError as FutureCancelled
from copy import deepcopy
from types import SimpleNamespace

import pytest

import test_quote_wait_priority as priority
from dgx_monarch import quote_wait
from dual_bake_examples import example


class _Round(priority._Schedule):
    def __init__(self, patch, boundary, fault):
        super().__init__(patch)
        self.boundary = boundary
        self.fault = fault
        self.armed = False
        self.injected = []
        self.caller = CancelledError("caller")
        self.peer = FutureCancelled("reader")
        self.timeout = TimeoutError("setup expired")
        self.rows = example(world=4).receipts
        self.futures = quote_wait.ReceiptFutures()
        for rank in range(4):
            self.futures[rank] = SimpleNamespace(rank=rank)
        self.outcomes = {
            0: lambda: self.rows[0],
            1: lambda: self.rows[1],
            2: priority._raise(self.peer),
            3: lambda: self.rows[3],
        }
        self.batch = quote_wait._Batch(self.futures.partial)
        self.flight = False
        self.caught = None

        def shared_batch(receipts):
            assert receipts is self.futures.partial
            return self.batch

        patch.setattr(quote_wait, "_Batch", shared_batch)

    def __enter__(self):
        if self.armed and self.fault is not None:
            self.armed = False
            self.injected.append(self.fault)
            raise self.fault
        return self

    def __exit__(self, *_):
        # Here next_events has handed the cancelled reader to the caller.
        if self.boundary == "consumed" and 2 in self.published and not self.batch.events:
            self.armed = not self.injected

    def notify(self):
        self.published.append(next(reversed(self.batch.events)))

    def submit(self, future, read, cutoff):
        accepted = super().submit(future, read, cutoff)
        if future.rank == 0 and self.flight:
            # Its real batch.read frame is already suspended in get below.
            self.jobs.pop(0)
        if future.rank == 3 and self.boundary == "consumed":
            self.run(2)
        return accepted

    def current(self):
        if len(self.sent) < 4:
            return True
        if self.boundary not in ("timeout", "empty"):
            self.run(2)
        self.armed = True
        if self.boundary == "caller":
            raise self.caller
        if self.boundary in ("stale", "empty"):
            return False
        raise self.timeout

    def collect(self):
        try:
            quote_wait.observe(object(), self.futures, [], started=self.now, cutoff=self.cutoff, current=self.current)
        except BaseException as exc:
            self.caught = exc

    def check_receipts(self):
        assert self.futures.partial == {1: quote_wait.Observation(0.0, self.rows[1])}
        assert self.futures.partial[1].reply is not self.rows[1]
        assert self.futures.partial[1].reply["slots"] is not self.rows[1]["slots"]


@pytest.mark.parametrize("boundary, fault, primary", [
    ("consumed", KeyboardInterrupt, "fault"),
    ("consumed", RuntimeError, "peer"),
    ("pending", KeyboardInterrupt, "fault"),
    ("pending", RuntimeError, "peer"),
    ("pending", None, "peer"),
    ("stale", None, "peer"),
    ("caller", KeyboardInterrupt, "caller"),
    ("caller", RuntimeError, "caller"),
    ("timeout", KeyboardInterrupt, "fault"),
    ("timeout", None, "timeout"),
    ("empty", RuntimeError, "fault"),
])
def test_close_keeps_exact_primary(monkeypatch, boundary, fault, primary):
    schedule = _Round(monkeypatch, boundary, fault("during close") if fault else None)
    schedule.collect()
    assert schedule.injected == ([schedule.fault] if fault else [])
    assert schedule.published == ([1] if boundary in ("timeout", "empty") else [1, 2])
    schedule.check_receipts()
    assert schedule.caught is getattr(schedule, primary)


@pytest.mark.parametrize("fault", [KeyboardInterrupt, RuntimeError, None])
def test_no_queued_peer_can_start_after_close(monkeypatch, fault):
    schedule = _Round(monkeypatch, "caller", fault("during close") if fault else None)
    schedule.collect()
    assert schedule.caught is schedule.caller
    assert schedule.injected == ([schedule.fault] if fault else [])
    assert schedule.reads == schedule.published == [1, 2]
    assert list(schedule.jobs) == [0, 3]
    schedule.check_closed()
    schedule.check_receipts()


@pytest.mark.parametrize("fault", [KeyboardInterrupt, None])
@pytest.mark.parametrize("late", ["receipt", "cancel"])
def test_inflight_peer_cannot_publish_after_close(monkeypatch, fault, late):
    schedule = _Round(monkeypatch, "pending", fault("during close") if fault else None)
    schedule.flight = True
    finished = []

    def complete():
        # Suspend a genuine get while the collector processes ranks one
        # and two and exits. Resume it with a value or a fresh cancellation.
        schedule.collect()
        finished.append(deepcopy(schedule.futures.partial))
        if late == "cancel":
            raise FutureCancelled("late reader")
        return schedule.rows[0]

    schedule.outcomes[0] = complete
    schedule.batch.read(0, schedule.futures[0], schedule.cutoff)
    assert schedule.injected == ([schedule.fault] if fault else [])
    assert schedule.caught is (schedule.fault if fault else schedule.peer)
    assert finished == [{1: quote_wait.Observation(0.0, schedule.rows[1])}]
    assert schedule.reads == [0, 1, 2]
    assert schedule.published == [1, 2]
    schedule.check_receipts()
    schedule.check_closed()


def test_a_receipt_published_while_the_batch_closes_costs_no_reader(monkeypatch):
    """close() clears the receipts without the readers' lock, so a reader takes them once and keeps that one."""
    reads = []

    class Closing(quote_wait._Batch):
        @property
        def receipts(self):
            reads.append(1)
            return kept if len(reads) <= 2 else None  # cleared between the reader's look and its write

        @receipts.setter
        def receipts(self, value):
            pass

    kept = {}
    monkeypatch.setattr(quote_wait.mesh_helpers, "get_off_loop", lambda future, _seconds: future)
    monkeypatch.setattr(quote_wait, "_snapshot_receipt", lambda reply: reply)
    batch = Closing(kept)
    batch.read(0, {"rank": 0}, quote_wait.time.monotonic() + 30)
    assert kept[0].reply == {"rank": 0} and kept[0].failure is None
