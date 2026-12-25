"""Keep published quote interruptions visible across setup checks."""
from asyncio import CancelledError
from concurrent.futures import CancelledError as FutureCancelled
from types import SimpleNamespace

import pytest

from dgx_monarch import quote_wait
from dgx_monarch.delivery_faults import WorkerDeliveryError
from dgx_monarch.driver_exit import DriverExitingError
from dgx_monarch.mesh_safety import ArtifactBindingError


class _Schedule:
    """Run the actual batch callbacks at chosen points on a virtual timeline."""

    def __init__(self, patch):
        self.now = 10.0
        self.cutoff = 12.0
        self.jobs = {}
        self.inline = 1
        self.sent = []
        self.reads = []
        self.published = []
        self.outcomes = {}
        self.exit_error = None
        patch.setattr(quote_wait, "time", SimpleNamespace(monotonic=lambda: self.now))
        patch.setattr(quote_wait, "threading", SimpleNamespace(Condition=lambda: self))
        patch.setattr(quote_wait, "_READERS", self)
        patch.setattr(quote_wait, "mesh_helpers", SimpleNamespace(get_off_loop=self.read))
        patch.setattr(quote_wait, "driver_exit", SimpleNamespace(
            DriverExitingError=DriverExitingError, exiting=lambda: self.exit_error is not None,
            refuse_new_call=self.check_exit,
        ))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def notify(self):
        self.published.append(self.reads[-1])

    def wait(self, *_args, **_kwargs):
        pytest.fail("the schedule does not require another wait")

    def check_exit(self):
        if self.exit_error is not None:
            raise self.exit_error

    def submit(self, future, read, cutoff):
        assert cutoff == self.cutoff
        rank = future.rank
        assert rank not in self.sent
        self.sent.append(rank)
        self.jobs[rank] = read
        if rank == self.inline:
            self.run(rank)
        return True

    def run(self, rank):
        self.jobs.pop(rank)()

    def read(self, future, timeout):
        rank = future.rank
        assert timeout == self.cutoff - self.now > 0
        assert rank not in self.reads
        self.reads.append(rank)
        return self.outcomes[rank]()

    def observe(self, current, count=3):
        futures = {rank: SimpleNamespace(rank=rank) for rank in range(count)}
        try:
            return quote_wait.observe(object(), futures, [], started=self.now, cutoff=self.cutoff, current=current)
        finally:
            self.exit_error = None
            self.check_closed()

    def check_closed(self):
        before = self.reads[:], self.published[:]
        for rank in list(self.jobs):
            self.run(rank)
        assert (self.reads, self.published) == before


def _raise(error):
    def fail():
        raise error

    return fail


@pytest.mark.parametrize("error_type", [CancelledError, FutureCancelled], ids=["asyncio", "future"])
def test_interruption_published_before_next_rank_setup(monkeypatch, error_type):
    schedule = _Schedule(monkeypatch)
    cancelled = error_type("first reader")
    schedule.outcomes[0] = _raise(cancelled)

    def current():
        if schedule.sent:
            assert schedule.published == [0]
            raise ArtifactBindingError("setup changed")
        return True

    # The slot can finish between its acceptance and the next setup check.
    schedule.inline = 0
    with pytest.raises(error_type) as caught:
        schedule.observe(current)
    assert caught.value is cancelled
    assert schedule.sent == schedule.reads == schedule.published == [0]


@pytest.mark.parametrize("boundary", ["stale", "timeout", "delivery", "normal", "caller", "second"])
def test_interruption_published_during_the_collectors_setup_check(monkeypatch, boundary):
    schedule = _Schedule(monkeypatch)
    cancelled = CancelledError("first reader")
    caller = CancelledError("caller")
    schedule.outcomes = {0: _raise(cancelled), 1: object, 2: _raise(CancelledError("other reader"))}

    def current():
        # Rank one has already been taken out of the batch. The collector
        # has not yet observed either of the other two readers.
        if len(schedule.sent) < 3:
            return True
        schedule.run(0)
        assert schedule.published == [1, 0]
        if boundary == "timeout":
            raise TimeoutError("setup budget")
        if boundary == "delivery":
            raise WorkerDeliveryError("lost peer")
        if boundary == "caller":
            raise caller
        if boundary == "second":
            schedule.run(2)
            assert schedule.published == [1, 0, 2]
        return boundary == "normal"

    with pytest.raises(CancelledError) as caught:
        schedule.observe(current)
    assert caught.value is (caller if boundary == "caller" else cancelled)
    assert schedule.reads == schedule.published == ([1, 0, 2] if boundary == "second" else [1, 0])


@pytest.mark.parametrize("outcome", ["failure", "success", "late", "exit", "delivery"])
def test_ordinary_outcomes_do_not_acquire_interruption_priority(monkeypatch, outcome):
    schedule = _Schedule(monkeypatch)
    result = object()
    ordinary = RuntimeError("rank failed")
    delivery = WorkerDeliveryError("peer lost")
    exiting = DriverExitingError("exit during setup")

    def finish():
        if outcome == "late":
            schedule.now = schedule.cutoff + 1
        if outcome == "failure":
            raise ordinary
        if outcome == "delivery":
            raise delivery
        return result

    schedule.outcomes[1] = finish

    def current():
        if outcome == "exit" and schedule.published:
            schedule.exit_error = exiting
        return True

    if outcome in ("delivery", "exit"):
        expected = delivery if outcome == "delivery" else exiting
        with pytest.raises(type(expected)) as caught:
            schedule.observe(current, count=2)
        assert caught.value is expected
    else:
        # Rank zero gets an independent successful read before the cutoff.
        schedule.outcomes[0] = object

        def ready():
            if 0 in schedule.jobs:
                schedule.run(0)
            return True

        answers = schedule.observe(ready, count=2)
        assert answers[0].failure is None
        if outcome == "late":
            assert list(answers) == [0]
        elif outcome == "failure":
            assert answers[1].failure is ordinary
        else:
            assert answers[1].reply is result and answers[1].failure is None
    assert schedule.reads == ([1] if outcome in ("delivery", "exit") else [0, 1])
    assert schedule.published == ([0] if outcome == "late" else schedule.reads)
