"""Run quote readers one at a time on a test's virtual clock."""

import asyncio
from collections import deque
from types import SimpleNamespace

from dgx_monarch import (
    capacity_agreement,
    delivery_faults,
    mesh_helpers,
    mesh_runtime,
    quote_wait,
    restart_reattach,
)


def quote_slots(patch, width=2, cutoff=capacity_agreement.CAPACITY_QUOTE_DEADLINE_S):
    """Keep real submission, observation and inline future reads on the scheduled slots."""
    clock = SimpleNamespace(now=0.0, slots=[], active=None, steps=deque(), pauses=[], reads=[])
    clock.monotonic = lambda: clock.now
    clock.joins = []
    for module in (capacity_agreement, quote_wait, delivery_faults, restart_reattach):
        patch.setattr(module, "time", clock)

    pool = quote_wait._Readers(width + 1)

    def allocate():
        slot = object()
        clock.slots.append(slot)
        return slot

    def run(index):
        assert clock.active is None
        clock.active = index
        try:
            pool._run(clock.slots[index])
        finally:
            clock.active = None

    def pause(batch, seconds):
        assert 0 < seconds <= min(delivery_faults.POLL_S, cutoff - clock.now)
        clock.pauses.append((clock.now, seconds))
        if clock.steps:
            clock.steps.popleft()()
            return
        for index, slot in enumerate(clock.slots):
            if pool.jobs[slot] is not None:
                run(index)
                return
        clock.now += seconds

    bridge = mesh_runtime.run_blocking_off_loop

    def off_loop(fn, timeout_s, thread_name):
        # A join margin is only used on a running event loop. Reject that
        # path before the bridge could create its scratch thread.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            clock.joins.append((clock.now, timeout_s))
            raise AssertionError("A virtual reader cannot start a scratch thread")
        return bridge(fn, timeout_s, thread_name)

    inline = mesh_helpers.get_off_loop

    def read(future, timeout):
        clock.reads.append((clock.active, clock.now, timeout))
        assert clock.active is not None
        assert 0 < timeout <= cutoff - clock.now
        return inline(future, timeout)

    clock.run = run
    patch.setattr(pool, "_start", allocate)
    patch.setattr(quote_wait, "_READERS", pool)
    patch.setattr(quote_wait._Batch, "_pause", pause)
    patch.setattr(mesh_runtime, "run_blocking_off_loop", off_loop)
    patch.setattr(mesh_helpers, "get_off_loop", read)
    return clock
