"""A refused quote in a KSampler Pipeline returns within its deadline, with renders in flight.

docs/DESIGN.md 5.1: a refused capacity quote never waits for the stop its
failure sets off. In the KSampler Pipeline node at pipeline_depth 2 or more,
the seeds pushed before the refusal are still in flight when it comes. Their
sample leases defer the fleet's failure (mesh_helpers), so no stop runs yet,
and the pipeline's abort used to run on the prompt thread: it waited for the
renders in flight (up to DGXM_PIPELINE_ABORT_TIMEOUT, 30 s), and closing the
render with the last lease started the stop and joined it. On the pair that
put the refusal about 89 s after the prompt began, against the quote's 30 s.

Now the abort, after a refused quote on a fleet already marked lost, runs on
a thread of its own: it abandons the renders in flight without waiting for
them, which starts the stop when the last lease retires, waits for that stop
holding no lock, and closes the pipeline's session. The prompt thread raises
the refusal at once. The handle carries the abort from before the hand-over,
so the next render waits at its door for the abort and then the stop
(cleanup_wait), and every reader of a running cleanup says a stop is running.

The renders are real PendingRenders dispatched through the real
submit_render, guard, pipeline session and SetupBoundFuture; the abort, the
lease retirement, the deferred resume, the stop's launch and join and the
stop itself are real. Stand-ins: the push's preflights, the quote, the
Workers' sample replies and the proc stop, which ``release`` holds.

Fates of the renders in flight: "stuck" (their Worker never answers, the
pair's frozen loop), "done" (they finished before the refusal) and "lost"
(their Worker is reported lost when collected). Orders: "quote_evicts" (the
quote's own wait evicts the fleet first, as on the pair) and "hook_starts"
(the quote refuses and the render's failure hook marks the fleet).

CPU only: the driver fixture of test_restart_reattach (no Monarch, no ssh).
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

import dgx_monarch.nodes.common as common
from dgx_monarch import (
    capacity_agreement,
    cleanup_wait,
    driver_exit,
    mesh_health,
    mesh_helpers,
    mesh_recycle,
    mesh_rpc,
    mesh_session,
    mesh_setup,
    mesh_teardown,
    reconcile_running,
)
from dgx_monarch import mesh as mesh_mod
from dgx_monarch.nodes import (
    adaptive_steps,
    h3_ring_pad,
    pipeline_abort,
    recycle_drain,
    render_preflight,
    render_submit,
    residency_record,
)
from dgx_monarch.nodes import pipeline as pipeline_mod
from dgx_monarch.nodes.pending import PendingRender, PendingRenderHandoff
from dgx_monarch.nodes.pipeline import RenderPipeline
from render_sessions_helpers import _stub_direct_submit
from test_quote_refusal_stop import _held_fleet, _LostRankFuture, _quote_refusal, _stop_ended
from test_restart_reattach import (
    SOURCE,
    _supervision_error,
    driver,  # noqa: F401  # a fixture, used by name
)

TOKEN = mesh_setup.SetupToken(1, ("ready",), ("policy",))
FATES = ("stuck", "done", "lost")
# A quote refusal whose silent rank names no lost Worker: the fleet stays live.
SILENT_LIVE = ("cross-rank capacity unavailable: rank 1 (the sibling) failed to answer "
               "(TimeoutError) within the 30 s deadline")


class _SampleFuture:
    """One Worker's reply to a dispatched sample, by the render's fate."""

    def __init__(self, fate: str, answer: threading.Event) -> None:
        self.fate, self.answer = fate, answer

    def get(self, timeout=None):
        if self.fate == "done":
            return SimpleNamespace()
        if self.fate == "lost":
            raise _supervision_error()
        if not self.answer.wait(30.0 if timeout is None else min(timeout, 30.0)):
            raise TimeoutError("sample reply timed out")
        return SimpleNamespace()


class _Lines:
    """The cleanup thread's log lines, as (level, text)."""

    def __init__(self, lines: list[tuple[str, str]]) -> None:
        self.lines = lines

    def info(self, template, *args):
        self.lines.append(("info", template % args))

    def warning(self, template, *args):
        self.lines.append(("warning", template % args))

    def error(self, template, *args):
        self.lines.append(("error", template % args))


class _Run:
    """A KSampler Pipeline sweep whose quote refuses at push ``refuse_at``, on a fleet whose stop ``release`` holds."""

    def __init__(self, monkeypatch, *, depth: int, order: str, fate: str, refuse_at: int,
                 refusal=None) -> None:
        self.release, self.answer = threading.Event(), threading.Event()
        self.refused, self.ended = threading.Event(), threading.Event()
        self.refused_at = self.ended_at = 0.0
        self.error: BaseException | None = None
        self.handle = handle = _held_fleet(self.release)
        handle.setup_cleanup_state = None
        handle.setup_generation = 1
        handle.setup_key = ("ready",)
        handle.worker_args_key = ("policy",)
        handle.workers = SimpleNamespace(sample=SimpleNamespace(
            call=lambda _request, progress_port=None: _SampleFuture(fate, self.answer)))
        real_off_loop = mesh_helpers.get_off_loop
        monkeypatch.setattr(mesh_helpers, "get_off_loop", lambda future, timeout: (
            future.get(timeout) if isinstance(future, _LostRankFuture) else real_off_loop(future, timeout)))
        monkeypatch.setattr(recycle_drain, "drop_residency_memos", lambda *_fleet: None)
        self.spec = _stub_direct_submit(monkeypatch, handle, mesh_setup.submit_sample)  # the real submit_sample
        monkeypatch.setattr(mesh_setup, "ensure_request_setup", lambda *_a, **_k: TOKEN)
        monkeypatch.setattr(mesh_rpc, "verify_request_artifacts", lambda *_a, **_k: None)
        monkeypatch.setattr(mesh_rpc, "read_values", lambda *_a, **_k: [])
        # The preflights RenderPipeline.push runs before submit_render; none is on the wait path.
        monkeypatch.setattr(render_preflight, "activation_footprint_preflight_for_request", lambda *_a, **_k: None)
        monkeypatch.setattr(residency_record, "dispatched", lambda *_a, **_k: None)  # the record writes nothing here
        monkeypatch.setattr(common, "_bind_packed_render_model", lambda model, *_a: (model, None))
        monkeypatch.setattr(h3_ring_pad, "preflight_for_render", lambda *_a, **_k: None)
        monkeypatch.setattr(adaptive_steps, "preflight_for_render", lambda *_a, **_k: None)
        monkeypatch.setattr(common, "_restore_requested_levers", lambda *_a, **_k: None)
        monkeypatch.setattr(common, "auto_gate_required", lambda *_a, **_k: False)
        monkeypatch.setattr(common, "model_for_request", lambda model, _request: model)
        # One setup serves the whole sweep, as in a seed sweep on the pair.
        monkeypatch.setattr(render_submit, "_setup_changes", lambda *_a, **_k: False)
        calls = [0]

        def quote(h, _request):
            calls[0] += 1
            if calls[0] < refuse_at:
                return None
            if order == "quote_evicts":
                with reconcile_running.caller_does_not_wait(), pytest.raises(Exception, match="stopped before report"):
                    h._await_or_evict(_LostRankFuture(), 0.0)
            error = _quote_refusal() if refusal is None else refusal()
            self.refused_at = time.monotonic()
            self.refused.set()
            raise error

        monkeypatch.setattr(capacity_agreement, "agree_sample", quote)
        self.publications: list[str] = []
        real_publish = mesh_helpers.publish_supervision_failure_state

        def publish(h, exc, text, **kwargs):
            out = real_publish(h, exc, text, **kwargs)
            self.publications.append("deferred" if out[3] else "deliberate" if out[1] else "launch")
            return out

        monkeypatch.setattr(mesh_helpers, "publish_supervision_failure_state", publish)
        self.launches: list[SimpleNamespace] = []
        real_launch = mesh_helpers._launch_reconcile_thread

        def launch(h, exc, token, *, wait=False):
            self.launches.append(SimpleNamespace(
                thread=threading.current_thread().name, wait=wait,
                caller_waits=mesh_teardown.caller_waits(), lock_held=h.lock._is_owned()))
            return real_launch(h, exc, token, wait=wait)

        monkeypatch.setattr(mesh_helpers, "_launch_reconcile_thread", launch)
        self.drains = 0
        real_drain = pipeline_mod._cancel_and_drain_inflight

        def drain(inflight):
            self.drains += 1
            return real_drain(inflight)

        monkeypatch.setattr(pipeline_mod, "_cancel_and_drain_inflight", drain)
        self.abandons: list[tuple[int, str]] = []
        real_abandon = PendingRender.abandon

        def abandon(pending):
            self.abandons.append((id(pending), threading.current_thread().name))
            return real_abandon(pending)

        monkeypatch.setattr(PendingRender, "abandon", abandon)
        # The prompt thread's steps after the refusal, in order: the submission's handoff, then the hand-over.
        self.steps: list[str] = []
        real_handoff_abort, real_hand_off = PendingRenderHandoff.abort, pipeline_abort.hand_off

        def handoff_abort(slot):
            self.steps.append("handoff abort")
            return real_handoff_abort(slot)

        def hand_off(pipeline, primary):
            took = real_hand_off(pipeline, primary)
            self.steps.append("handed over" if took else "kept")
            return took

        monkeypatch.setattr(PendingRenderHandoff, "abort", handoff_abort)
        monkeypatch.setattr(pipeline_abort, "hand_off", hand_off)
        self.lines: list[tuple[str, str]] = []
        monkeypatch.setattr(pipeline_abort, "log", _Lines(self.lines))
        self.pipe = RenderPipeline(depth=depth)
        self.seeds = refuse_at
        self.pusher = threading.Thread(target=self._push_all, name="prompt", daemon=True)

    def _push_all(self) -> None:
        try:
            for seed in range(self.seeds):
                self.pipe.push(self.spec, {"kind": "ksampler", "noise_seed": seed}, {"samples": object()}, 1.0, 2)
        except BaseException as exc:
            self.error = exc
        self.ended_at = time.monotonic()
        self.ended.set()

    def start(self) -> _Run:
        self.pusher.start()
        assert self.refused.wait(10.0), "the quote never refused"
        return self

    def returned_while_held(self) -> float | None:
        """Seconds from the refusal to push()'s raise, if it raised while the stop is still held."""
        if not self.ended.wait(5.0) or self.release.is_set():
            return None
        return self.ended_at - self.refused_at

    def finish(self) -> None:
        """Let the stop and the stuck renders go, then wait for the prompt thread and the cleanup."""
        self.release.set()
        self.answer.set()
        self.pusher.join(60.0)
        assert not self.pusher.is_alive()
        _cleanup_ended(self.handle)


def _abort_record(handle):
    """The last pipeline cleanup handed this fleet, or None."""
    records = reconcile_running.pipeline_aborts(handle)
    return records[-1] if records else None


def _cleanup_ended(handle) -> None:
    """Wait for every pipeline cleanup thread handed this fleet, then for the stop."""
    for record in reconcile_running.pipeline_aborts(handle):
        if record.thread is not None and record.thread.ident is not None:
            record.thread.join(30.0)
            assert not record.thread.is_alive()
    _stop_ended(handle)


def _stop_takes_the_lock_first(monkeypatch, run) -> list[bool]:
    """The race the hand-over must survive: before the prompt thread goes on, the cleanup thread
    retires the last lease and the stop it starts holds the fleet's lock. One entry a hand-over:
    whether another thread held that lock when the prompt thread went on."""
    held: list[bool] = []
    real = pipeline_abort.hand_off

    def hand_off(pipeline, primary):
        took = real(pipeline, primary)
        if took:
            assert run.handle.procs.entered.wait(10.0), "the stop never started"
            free = run.handle.lock.acquire(blocking=False)
            if free:
                run.handle.lock.release()
            held.append(not free)
        return took

    monkeypatch.setattr(pipeline_abort, "hand_off", hand_off)
    return held


def _owner_cleared(handle) -> bool:
    state = mesh_session._handle_state(handle)
    return state is None or state.owner is None


def _lease_total(handle, name: str) -> int:
    return sum(int(count) for count in dict(getattr(handle, name)).values())


@pytest.mark.parametrize("hand_over", ["as_it_comes", "stop_holds_the_lock"])
@pytest.mark.parametrize("fate", FATES)
@pytest.mark.parametrize("order", ["quote_evicts", "hook_starts"])
@pytest.mark.parametrize("depth", [2, 3])
def test_a_refused_quote_with_renders_in_flight_returns_while_the_fleets_stop_is_held(
        driver, monkeypatch, depth, order, fate, hand_over):  # noqa: F811
    """Within 2 s of the refusal, and the cleanup it leaves behind ends as it did inline.

    "stop_holds_the_lock": the prompt thread goes on from the hand-over only
    once the stop holds the fleet's lock, so nothing it still runs may need it.
    """
    run = _Run(monkeypatch, depth=depth, order=order, fate=fate, refuse_at=depth)
    held = _stop_takes_the_lock_first(monkeypatch, run) if hand_over == "stop_holds_the_lock" else None
    run.start()
    try:
        waited = run.returned_while_held()
        stop_started = waited is not None and run.handle.procs.entered.wait(10.0)
    finally:
        run.finish()
    assert waited is not None and waited < 2.0, (
        f"push() had not raised {'5' if waited is None else f'{waited:.1f}'} s after the refused quote")
    assert stop_started, "the fleet's stop never started"
    assert held == ([True] if hand_over == "stop_holds_the_lock" else None)
    # Handed over only once the submission's own handoff was cleaned up; push()'s own abort then did nothing.
    assert run.steps == ["handoff abort", "handed over"]
    assert isinstance(run.error, capacity_agreement.FleetQuoteUnavailableError)
    handle = run.handle
    # Every render in flight retired, each counted once as abandoned; the owner let go.
    assert _lease_total(handle, "sample_leases") == 0
    assert _lease_total(handle, "abandoned_sample_leases") == depth - 1
    assert _owner_cleared(handle)
    # The deferred failure resumed once, into exactly one stop, which ended as it always did.
    assert run.publications.count("launch") == 1
    assert handle.deferred_supervision_error is None
    assert len(handle.procs.stops) == 1 and handle.teardown_complete is True
    # That stop was launched by the cleanup's own thread, which joined it holding no lock.
    assert [(x.thread, x.wait, x.caller_waits, x.lock_held) for x in run.launches if x.wait] == [
        ("dgxm-pipeline-abort", True, True, False)]
    assert _abort_record(handle).outcome == "done"
    # Each render in flight abandoned once, on that thread; push()'s own abort did nothing more.
    assert len(run.abandons) == depth - 1 == len({key for key, _name in run.abandons})
    assert {name for _key, name in run.abandons} == {pipeline_abort.THREAD_NAME}
    assert run.drains == 0
    assert not run.pipe._inflight
    assert [level for level, _text in run.lines] == ["info", "info"]
    assert run.lines[0][1].startswith(f"a refused quote ended this KSampler Pipeline with {depth - 1} render(s)")
    assert run.lines[1][1] == (f"the KSampler Pipeline's cleanup after the refused quote ended: {depth - 1} "
                               "render(s) abandoned and its session closed")


def _price_refused(rank_1) -> capacity_agreement.FleetQuoteUnavailableError:
    """The refusal ``capacity_agreement.decide`` raises when rank 0 priced the load and rank 1 gave no price."""
    from dgx_monarch.actor.capacity_quote import RankPrice
    from dgx_monarch.capacity_fit import StockFit

    row = RankPrice(verdict="fits", rung="stock_fits", priced=True,
                    measured=dict(StockFit(True, True, 19 << 30, 200 << 30).measured()),
                    would_load="fresh", checkpoint_bytes=0, slot="cond", reason="fits")
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError) as raised:
        capacity_agreement.decide([capacity_agreement.RankAnswer(0, "box-a", (row,)), rank_1], 2)
    return raised.value


def _refused_for_a_lost_worker() -> capacity_agreement.FleetQuoteUnavailableError:
    """Rank 1's wait failed with its Worker's loss: a fault of the fleet alone, so the typed stall refusal."""
    return _price_refused(capacity_agreement.RankAnswer(
        1, silent="failed to answer (SupervisionError)", failure=_supervision_error()))


def _refused_for_a_stalled_io_thread() -> capacity_agreement.FleetQuoteUnavailableError:
    """Rank 1 reported a stuck read holding its I/O thread; its Worker lives."""
    return _price_refused(capacity_agreement._answer_from(1, {
        "host": "box-b", "rank": 1, "stalled": {"held_by": "the artifact identity", "held_s": 31.0}}, 0.01))


@pytest.mark.parametrize("order", ["quote_evicts", "hook_starts"])
def test_a_price_refused_as_a_fault_of_the_fleet_returns_at_once_like_any_refused_quote(
        driver, monkeypatch, order):  # noqa: F811
    """The typed stall refusal is a FleetQuoteUnavailableError: on a lost fleet with seeds in flight it is
    handed over and returns while the fleet's stop is held, as any refused quote does."""
    run = _Run(monkeypatch, depth=2, order=order, fate="stuck", refuse_at=2, refusal=_refused_for_a_lost_worker)
    run.start()
    try:
        waited = run.returned_while_held()
    finally:
        run.finish()
    assert type(run.error) is capacity_agreement.FleetQuoteStalledError
    assert run.error.faults == ("SupervisionError",)
    assert waited is not None and waited < 2.0
    assert run.steps == ["handoff abort", "handed over"]
    assert [x.thread for x in run.launches if x.wait] == [pipeline_abort.THREAD_NAME]
    assert _abort_record(run.handle).outcome == "done" and run.drains == 0
    assert _lease_total(run.handle, "sample_leases") == 0 and _owner_cleared(run.handle)


def test_a_price_refused_for_a_stalled_io_thread_on_a_live_fleet_keeps_the_drain(
        driver, monkeypatch):  # noqa: F811
    """A stuck read loses no Worker, so no failure waits on the seeds' leases: the abort drains inline,
    as for any refused quote on a fleet not marked lost."""
    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="done", refuse_at=2,
               refusal=_refused_for_a_stalled_io_thread)
    run.release.set()
    run.start()
    run.finish()
    assert type(run.error) is capacity_agreement.FleetQuoteStalledError
    assert run.error.faults == ("IoThreadStalled",)
    assert run.handle.defunct is False and run.handle.deferred_supervision_error is None
    assert run.steps == ["handoff abort", "kept"]
    assert run.drains == 2 and _abort_record(run.handle) is None
    assert _lease_total(run.handle, "sample_leases") == 0 and _owner_cleared(run.handle)


@pytest.mark.parametrize("refusal", [None, _refused_for_a_lost_worker], ids=["plain", "typed_stall"])
@pytest.mark.parametrize("order", ["quote_evicts", "hook_starts"])
@pytest.mark.parametrize(("depth", "refuse_at"), [(2, 1), (1, 2)], ids=["first_push", "depth1"])
def test_a_refused_quote_with_nothing_in_flight_keeps_its_own_path(
        driver, monkeypatch, order, depth, refuse_at, refusal):  # noqa: F811
    """A refused first push, and depth 1 (each seed collected first), hand nothing to a thread.

    The typed stall refusal returns the same way: ``unless_quote_refused`` reads it as the subclass it is.
    """
    run = _Run(monkeypatch, depth=depth, order=order, fate="done", refuse_at=refuse_at, refusal=refusal).start()
    try:
        waited = run.returned_while_held()
    finally:
        run.finish()
    assert waited is not None and waited < 2.0
    assert type(run.error) is (capacity_agreement.FleetQuoteUnavailableError if refusal is None
                               else capacity_agreement.FleetQuoteStalledError)
    assert _abort_record(run.handle) is None
    assert not any(x.thread == "dgxm-pipeline-abort" for x in run.launches)
    assert _lease_total(run.handle, "sample_leases") == 0 and _owner_cleared(run.handle)


def test_any_other_error_with_renders_in_flight_keeps_the_drain_on_the_prompt_thread(
        driver, monkeypatch):  # noqa: F811
    """Not a refused quote: the pipeline's abort drains and closes inline, as before."""
    def refusal():
        return RuntimeError("the sampler's submission failed")

    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="done", refuse_at=2, refusal=refusal)
    run.release.set()
    run.start()
    run.finish()
    assert isinstance(run.error, RuntimeError) and "submission failed" in str(run.error)
    assert run.drains == 2  # the submission's handler, then push()'s own, as before
    assert _abort_record(run.handle) is None
    assert _lease_total(run.handle, "sample_leases") == 0 and _owner_cleared(run.handle)
    assert _lease_total(run.handle, "abandoned_sample_leases") == 0  # the done render was collected


def test_a_lost_workers_own_error_with_its_failure_deferred_keeps_the_drain_on_the_prompt_thread(
        driver, monkeypatch):  # noqa: F811
    """The fleet's failure waits on the renders' leases, as after a refused quote, but the push failed
    with the Worker's own error: the abort drains, abandons and joins the stop inline, as before."""
    run = _Run(monkeypatch, depth=2, order="quote_evicts", fate="done", refuse_at=2, refusal=_supervision_error)
    run.release.set()
    run.start()
    run.finish()
    assert not isinstance(run.error, capacity_agreement.FleetQuoteUnavailableError)
    assert run.steps == ["handoff abort", "kept"]
    assert run.drains == 2
    assert _abort_record(run.handle) is None
    assert [x.thread for x in run.launches if x.wait] == ["prompt"]
    assert _lease_total(run.handle, "sample_leases") == 0 and _owner_cleared(run.handle)


def test_a_refused_quote_on_a_fleet_not_marked_lost_keeps_the_drain_on_the_prompt_thread(
        driver, monkeypatch):  # noqa: F811
    """A silent rank that names no lost Worker leaves the fleet live: the abort drains inline, as before."""
    def refusal():
        with pytest.raises(capacity_agreement.FleetQuoteUnavailableError) as raised:
            capacity_agreement._refuse_unavailable(SILENT_LIVE)
        return raised.value

    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="done", refuse_at=2, refusal=refusal)
    run.release.set()
    run.start()
    run.finish()
    assert isinstance(run.error, capacity_agreement.FleetQuoteUnavailableError)
    assert run.handle.defunct is False
    assert run.drains == 2
    assert _abort_record(run.handle) is None
    assert _lease_total(run.handle, "sample_leases") == 0 and _owner_cleared(run.handle)


def test_a_refused_quote_on_a_lost_fleet_whose_failure_waits_on_nothing_keeps_the_drain(
        driver, monkeypatch):  # noqa: F811
    """Marked lost, but no failure is deferred to its leases, so no stop is coming for them:
    its renders are not abandoned unread, and the abort drains inline, as before."""
    def refusal():
        with pytest.raises(capacity_agreement.FleetQuoteUnavailableError) as raised:
            capacity_agreement._refuse_unavailable(SILENT_LIVE)
        run.handle.defunct = True
        return raised.value

    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="done", refuse_at=2, refusal=refusal)
    run.release.set()
    run.start()
    run.finish()
    assert isinstance(run.error, capacity_agreement.FleetQuoteUnavailableError)
    assert run.handle.defunct is True and run.handle.deferred_supervision_error is None
    assert run.drains == 2
    assert _abort_record(run.handle) is None
    assert _lease_total(run.handle, "sample_leases") == 0 and _owner_cleared(run.handle)


# The door: a second prompt, which ComfyUI's --max-concurrent-workflows can run
# between two nodes of the first, reaching mesh.ensure_live on the same fleet.


def _facts(handle) -> dict:
    record = _abort_record(handle)
    return {"leases": _lease_total(handle, "sample_leases"), "owner_cleared": _owner_cleared(handle),
            "teardown_complete": handle.teardown_complete, "stops": len(handle.procs.stops),
            "cleanup": None if record is None else record.outcome}


class _Pause:
    """Hold the first call of ``owner.name`` on the cleanup thread until ``go``; ``reached`` marks it."""

    def __init__(self, monkeypatch, owner, name: str) -> None:
        self.reached, self.go = threading.Event(), threading.Event()
        real, held = getattr(owner, name), []

        def paused(*args, **kwargs):
            if threading.current_thread().name == pipeline_abort.THREAD_NAME and not held:
                held.append(True)
                self.reached.set()
                assert self.go.wait(20.0)
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, paused)


class _Door:
    """A second prompt's render at its door, on a thread of its own: every slice of its wait is counted."""

    def __init__(self, monkeypatch, handle) -> None:
        self.handle = handle
        self.slices, self.changed = 0, threading.Condition()
        self.locks: set[bool] = set()  # whether it held the fleet's lock, at each slice of its wait
        self.returned = threading.Event()
        self.result = self.error = self.facts = None
        real = cleanup_wait._end_on_cancel

        def each_slice():
            if threading.current_thread() is self.thread:
                with self.changed:
                    self.slices += 1
                    self.locks.add(handle.lock._is_owned())
                    self.changed.notify_all()
            return real()

        monkeypatch.setattr(cleanup_wait, "_end_on_cancel", each_slice)
        self.thread = threading.Thread(target=self._enter, name="second-prompt", daemon=True)

    def _enter(self) -> None:
        try:
            self.result = mesh_mod.ensure_live(self.handle)
            self.facts = _facts(self.handle)  # what it found the moment its door let it on
        except BaseException as exc:
            self.error = exc
        with self.changed:
            self.returned.set()
            self.changed.notify_all()

    def start(self) -> _Door:
        self.thread.start()
        return self

    def still_waiting(self, more: int = 2) -> bool:
        """Whether it takes ``more`` slices of its wait from now without going on."""
        with self.changed:
            target = self.slices + more
            self.changed.wait_for(lambda: self.slices >= target or self.returned.is_set(), 10.0)
            return self.slices >= target and not self.returned.is_set()

    def done(self) -> None:
        assert self.returned.wait(30.0), "the second prompt's door never let it on"


def _went_on(door: _Door, handle, depth: int = 2) -> None:
    """The second prompt went on to a new fleet, holding no lock while it waited, past a cleanup all done."""
    door.done()
    assert door.error is None, door.error
    assert door.result is not None and door.result is not handle
    assert door.locks == {False}
    assert door.facts == {"leases": 0, "owner_cleared": True, "teardown_complete": True, "stops": 1,
                          "cleanup": "done"}
    assert _lease_total(handle, "abandoned_sample_leases") == depth - 1


def test_a_second_prompt_between_the_hand_over_and_the_raise_waits_for_the_cleanup_and_the_stop(
        driver, monkeypatch):  # noqa: F811
    """It arrives before any stop exists: the cleanup it waits for is on the handle from the hand-over."""
    run = _Run(monkeypatch, depth=2, order="quote_evicts", fate="stuck", refuse_at=2)
    handed, raise_now = threading.Event(), threading.Event()
    real_hand_off = pipeline_abort.hand_off

    def hand_off(pipeline, primary):
        took = real_hand_off(pipeline, primary)
        if took:
            handed.set()
            assert raise_now.wait(20.0)
        return took

    monkeypatch.setattr(pipeline_abort, "hand_off", hand_off)
    abandon = _Pause(monkeypatch, PendingRender, "abandon")
    door = _Door(monkeypatch, run.handle)
    run.start()
    try:
        assert handed.wait(10.0) and abandon.reached.wait(10.0)
        # Handed over, not raised yet; the stop not started and the render's lease still live.
        assert run.handle._supervision_reconcile_thread is None and _lease_total(run.handle, "sample_leases") == 1
        door.start()
        assert door.still_waiting() and not run.ended.is_set()
        raise_now.set()
        waited = run.returned_while_held()
        # The cleanup thread still holds its render; the pipeline kept none of those it handed over.
        assert not run.pipe._inflight and _lease_total(run.handle, "sample_leases") == 1
        abandon.go.set()
        assert run.handle.procs.entered.wait(10.0)
        assert door.still_waiting(), "the door went on while the fleet's stop was held"
    finally:
        raise_now.set()
        abandon.go.set()
        run.finish()
    assert waited is not None and waited < 2.0
    _went_on(door, run.handle)


def test_a_second_prompt_while_the_cleanup_waits_on_the_stop_waits_for_both(driver, monkeypatch):  # noqa: F811
    run = _Run(monkeypatch, depth=3, order="hook_starts", fate="lost", refuse_at=3)
    close = _Pause(monkeypatch, pipeline_mod, "_close_pipeline_session")
    door = _Door(monkeypatch, run.handle)
    run.start()
    try:
        assert run.returned_while_held() is not None
        assert run.handle.procs.entered.wait(10.0)
        assert [x.thread for x in run.launches if x.wait] == [pipeline_abort.THREAD_NAME]
        door.start()
        assert door.still_waiting(), "the door went on while the fleet's stop was held"
        run.release.set()
        # After the stop's outcome, the cleanup still closes its session: the door waits that out too.
        assert close.reached.wait(10.0)
        assert run.handle.teardown_complete is True and door.still_waiting()
        close.go.set()
    finally:
        close.go.set()
        run.finish()
    _went_on(door, run.handle, depth=3)


def test_while_the_cleanup_runs_each_reader_says_the_stop_is_running(driver, monkeypatch):  # noqa: F811
    """The Reset, status and both doors' refusals, before the stop, during it, and once it ended."""
    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="stuck", refuse_at=2)
    abandon = _Pause(monkeypatch, PendingRender, "abandon")
    close = _Pause(monkeypatch, pipeline_mod, "_close_pipeline_session")
    running = ("the driver is still stopping the previous Worker fleet; that stop ends within about "
               f"{reconcile_running.reconcile_stop_limit_s() + reconcile_running.ABORT_STEP_S:.0f} s; "
               "try again when it ends")
    readings = []

    def read(stage: str) -> None:
        outcome = mesh_recycle.recycle_detailed_impl(run.handle, lambda: None, lambda: None)
        readings.append((stage, outcome.status, outcome.retryable, outcome.detail,
                         mesh_health._busy_phase(run.handle),
                         mesh_teardown.blocked_refusal(run.handle, "ensure_live"),
                         mesh_teardown.unresolved_refusal(run.handle)))

    run.start()
    try:
        assert abandon.reached.wait(10.0)
        read("before the stop")
        abandon.go.set()
        assert run.handle.procs.entered.wait(10.0)
        read("during the stop")
        run.release.set()
        assert close.reached.wait(10.0)
        after = (reconcile_running.cleanup_running(run.handle), reconcile_running.abort_running(run.handle),
                 mesh_health._busy_phase(run.handle), run.handle.teardown_complete)
        close.go.set()
    finally:
        abandon.go.set()
        close.go.set()
        run.finish()
    for stage, status, retryable, detail, phase, blocked, unresolved in readings:
        assert (status, retryable, detail) == (
            mesh_recycle.RecycleStatus.LIFECYCLE_BUSY, True, f"recycle is blocked: {running}"), stage
        assert phase == mesh_health.CLEANUP_STOP_PHASE, stage
        assert blocked == f"the cached mesh cannot be used yet: {running}", stage
        assert unresolved == f"the previous fleet cannot be replaced yet: {running}", stage
    # Once the stop ended, status reads its outcome: only the session's close is left, which the door waits out.
    assert after == (False, True, "", True)


# An abort thread that died, outlived its bound, or left no outcome is never read as done.


def _refused_until_restart(run, how: str) -> None:
    """Each door, and the Reset, refuses with what the cleanup left; no stop ran and no fleet replaced it."""
    held = (f"a KSampler Pipeline's cleanup after a refused quote {how}, and 1 sample lease(s) still hold "
            "this fleet, so its stop waits for them and replacement is unsafe; restart ComfyUI only after "
            "confirming the old Workers are gone")
    fleets = len(mesh_mod._MESHES)
    with pytest.raises(mesh_mod.MeshAttachError) as render:
        mesh_mod.ensure_live(run.handle)
    assert str(render.value) == f"the cached mesh cannot be used or replaced: {held}"
    with pytest.raises(mesh_mod.MeshAttachError) as init:
        mesh_mod.get_mesh(mode="cluster", config_path=SOURCE)
    assert str(init.value) == f"the previous fleet cannot be replaced: {held}"
    reset = mesh_recycle.recycle_detailed_impl(run.handle, lambda: None, lambda: None)
    assert (reset.status, reset.retryable, reset.detail) == (
        mesh_recycle.RecycleStatus.ACTIVE_WORK, False, f"recycle is blocked: {held}")
    assert run.handle.procs.stops == [] and len(mesh_mod._MESHES) == fleets
    assert _lease_total(run.handle, "sample_leases") == 1


def test_a_cleanup_that_failed_with_its_leases_live_is_never_read_as_done(driver, monkeypatch):  # noqa: F811
    run = _Run(monkeypatch, depth=2, order="quote_evicts", fate="done", refuse_at=2)

    def broken(_pending):
        raise RuntimeError("abandon broke")

    monkeypatch.setattr(PendingRender, "abandon", broken)
    run.release.set()
    run.start()
    run.finish()
    assert isinstance(run.error, capacity_agreement.FleetQuoteUnavailableError)
    outcome = _abort_record(run.handle).outcome
    assert outcome.startswith("RuntimeError(") and "abandon broke" in outcome
    assert run.lines[-1][0] == "error" and run.lines[-1][1].endswith("; 1 sample lease(s) still live on the fleet")
    _refused_until_restart(run, f"failed ({outcome})")


def test_a_cleanup_that_ended_without_an_outcome_is_never_read_as_done(driver, monkeypatch):  # noqa: F811
    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="done", refuse_at=2)
    monkeypatch.setattr(pipeline_abort, "_cleanup", lambda *_args: None)
    run.release.set()
    run.start()
    run.finish()
    assert _abort_record(run.handle).outcome is None and not _abort_record(run.handle).thread.is_alive()
    # Its thread is gone, so nothing runs: no reader says a stop is running and no door waits for it.
    assert not reconcile_running.abort_running(run.handle)
    assert not reconcile_running.cleanup_running(run.handle)
    assert reconcile_running.running_thread(run.handle) is None
    _refused_until_restart(run, "ended without an outcome")


def test_a_cleanup_past_its_bound_is_never_read_as_done_and_its_end_lifts_the_refusal(
        driver, monkeypatch):  # noqa: F811
    run = _Run(monkeypatch, depth=2, order="quote_evicts", fate="stuck", refuse_at=2)
    monkeypatch.setattr(reconcile_running, "reconcile_join_s", lambda: 0.5)
    monkeypatch.setattr(reconcile_running, "ABORT_STEP_S", 0.25)
    abandon = _Pause(monkeypatch, PendingRender, "abandon")
    run.release.set()
    run.start()
    try:
        assert abandon.reached.wait(10.0)
        # The door waits out the cleanup's bound, then refuses: still running, it is not done.
        _refused_until_restart(run, "has not ended within about 1 s")
        assert any(line.startswith("this render waits for the driver's stop") for line in driver.lines)
        abandon.go.set()
    finally:
        abandon.go.set()
        run.finish()
    assert _facts(run.handle) == {"leases": 0, "owner_cleared": True, "teardown_complete": True, "stops": 1,
                                  "cleanup": "done"}
    replacement = mesh_mod.ensure_live(run.handle)
    assert replacement is not run.handle


def _not_let_go(how: str) -> str:
    return (f"a KSampler Pipeline's cleanup after a refused quote {how}, and the driver cannot confirm that the "
            "cleanup let go of this fleet, so replacement is unsafe; restart ComfyUI only after confirming the "
            "old Workers are gone")


def _refused_after_the_stop(run, how: str) -> None:
    """The stop ended with its proof, but the cleanup did not say it let go: no door attaches, no Reset runs."""
    held = _not_let_go(how)
    fleets = dict(mesh_mod._MESHES)
    with pytest.raises(mesh_mod.MeshAttachError) as render:
        mesh_mod.ensure_live(run.handle)
    assert str(render.value) == f"the previous fleet cannot be replaced: {held}"
    with pytest.raises(mesh_mod.MeshAttachError) as init:
        mesh_mod.get_mesh(mode="cluster", config_path=SOURCE)
    assert str(init.value) == f"the previous fleet cannot be replaced: {held}"
    reset = mesh_recycle.recycle_detailed_impl(run.handle, lambda: None, lambda: None)
    assert (reset.status, reset.retryable, reset.detail) == (
        mesh_recycle.RecycleStatus.ACTIVE_WORK, False, f"recycle is blocked: {held}")
    assert dict(mesh_mod._MESHES) == fleets and len(run.handle.procs.stops) == 1


def test_a_cleanup_that_failed_before_its_session_let_go_is_never_read_as_done(driver, monkeypatch):  # noqa: F811
    """Its leases retired, so the stop ran and proved the Workers gone; its session still holds the fleet."""
    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="stuck", refuse_at=2)

    def broken(_session, _primary):
        raise RuntimeError("close broke")

    monkeypatch.setattr(pipeline_mod, "_close_pipeline_session", broken)
    run.release.set()
    run.start()
    run.finish()
    outcome = _abort_record(run.handle).outcome
    assert outcome.startswith("RuntimeError(") and "close broke" in outcome
    assert run.lines[-1][1].endswith("; 0 sample lease(s) still live on the fleet")
    assert run.handle.teardown_complete is True and not _owner_cleared(run.handle)
    _refused_after_the_stop(run, f"failed ({outcome})")


def test_a_cleanup_that_failed_after_its_session_let_go_leaves_the_door_to_the_stops_outcome(
        driver, monkeypatch):  # noqa: F811
    """Its leases retired, its thread ended and its session let go: the stop's own proof decides."""
    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="stuck", refuse_at=2)
    real_close = pipeline_mod._close_pipeline_session

    def closed_then_broke(session, primary):
        real_close(session, primary)
        raise RuntimeError("telemetry broke")

    monkeypatch.setattr(pipeline_mod, "_close_pipeline_session", closed_then_broke)
    run.release.set()
    run.start()
    run.finish()
    assert _abort_record(run.handle).outcome.startswith("RuntimeError(")
    assert run.handle.teardown_complete is True and _owner_cleared(run.handle)
    assert reconcile_running.unfinished_abort(run.handle) == ""
    replacement = mesh_mod.ensure_live(run.handle)
    assert replacement is not run.handle and _owner_cleared(replacement)


def test_the_record_is_on_the_fleet_before_the_cleanup_thread_runs(driver, monkeypatch):  # noqa: F811
    """The publication gets half a second in which a thread already started would act first; it never has."""
    run = _Run(monkeypatch, depth=2, order="quote_evicts", fate="done", refuse_at=2)
    acted, seen = threading.Event(), []
    real_publish, real_abandon = reconcile_running.publish_abort, PendingRender.abandon

    def publish(handle, record):
        acted.wait(0.5)
        return real_publish(handle, record)

    def abandon(pending):
        if threading.current_thread().name == pipeline_abort.THREAD_NAME:
            seen.append(any(record.thread is threading.current_thread()
                            for record in reconcile_running.pipeline_aborts(run.handle)))
            acted.set()
        return real_abandon(pending)

    monkeypatch.setattr(reconcile_running, "publish_abort", publish)
    monkeypatch.setattr(PendingRender, "abandon", abandon)
    run.release.set()
    run.start()
    run.finish()
    assert seen == [True]
    assert _abort_record(run.handle).outcome == "done"


def test_a_cleanup_thread_that_cannot_start_aborts_on_the_prompt_thread_as_before(driver, monkeypatch):  # noqa: F811
    class _NoStart(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(pipeline_abort, "threading", SimpleNamespace(Thread=_NoStart))
    run = _Run(monkeypatch, depth=2, order="quote_evicts", fate="done", refuse_at=2)
    run.release.set()
    run.start()
    run.finish()
    assert isinstance(run.error, capacity_agreement.FleetQuoteUnavailableError)
    assert run.lines == [("warning", "the KSampler Pipeline's cleanup thread did not start (RuntimeError(\"can't "
                          "start new thread\")); the cleanup runs on the prompt thread, and the refusal comes "
                          "once it ends")]
    assert _abort_record(run.handle) is None and run.pipe._abort_handed is False
    assert run.drains == 2  # the submission's handler, then push()'s own, as before
    assert [x.thread for x in run.launches if x.wait] == ["prompt"]
    assert _facts(run.handle) == {"leases": 0, "owner_cleared": True, "teardown_complete": True, "stops": 1,
                                  "cleanup": None}


def test_at_exit_the_cleanup_thread_does_nothing(driver, monkeypatch):  # noqa: F811
    """Monarch's exit step stops the actors; the thread abandons nothing, starts no stop and writes no line."""
    def refusal():
        driver_exit._EXITING.set()
        return _quote_refusal()

    run = _Run(monkeypatch, depth=2, order="quote_evicts", fate="done", refuse_at=2, refusal=refusal)
    try:
        run.start()
        assert run.returned_while_held() is not None
        record = _abort_record(run.handle)
        record.thread.join(10.0)
    finally:
        driver_exit.reset()
        run.finish()
    assert not record.thread.is_alive() and record.outcome is None
    assert run.lines == [] and run.abandons == [] and run.handle.procs.stops == []


# Windows a second prompt can reach under --max-concurrent-workflows that the
# record alone does not cover, each with what that prompt is told.

# What a door says of a lost fleet whose stop has no outcome: not started yet, or stuck. These
# words predate the pipeline's cleanup thread; they name no cleanup and never say it is done.
NO_OUTCOME_RENDER = (
    "the cached mesh cannot be used or replaced: group cleanup is dirty, a prior proc stop failed, or a "
    "teardown outcome was lost or is unknown. Reset the Attached mesh; restart ComfyUI only after "
    "confirming the worker processes are gone.")
NO_OUTCOME_INIT = (
    "the previous fleet's group or process teardown is unconfirmed (dirty, in flight, or its outcome was "
    "lost); replacement is unsafe. Reset the Attached mesh; if that reset cannot confirm the stop, restart "
    "ComfyUI only after confirming the old workers are gone")


def _told(call) -> str:
    """The refusal a door gives; it attaches nothing and starts no fleet."""
    fleets = dict(mesh_mod._MESHES)
    with pytest.raises(mesh_mod.MeshAttachError) as refused:
        call()
    assert dict(mesh_mod._MESHES) == fleets
    return str(refused.value)


def test_a_second_prompt_between_the_quotes_deferral_and_the_hand_over_is_refused(
        driver, monkeypatch):  # noqa: F811
    """Defunct, its failure deferred, its leases live and no thread yet: neither attached nor read as done."""
    run = _Run(monkeypatch, depth=2, order="quote_evicts", fate="stuck", refuse_at=2)
    at_hand_over, go = threading.Event(), threading.Event()
    real = pipeline_abort.hand_off

    def hand_off(pipeline, primary):
        at_hand_over.set()
        assert go.wait(20.0)
        return real(pipeline, primary)

    monkeypatch.setattr(pipeline_abort, "hand_off", hand_off)
    run.start()
    try:
        assert at_hand_over.wait(10.0)
        handle = run.handle
        assert (handle.defunct, handle.deferred_supervision_error is not None, _lease_total(handle, "sample_leases"),
                handle._supervision_reconcile_thread, reconcile_running.pipeline_aborts(handle)) == (
            True, True, 1, None, ())
        render = _told(lambda: mesh_mod.ensure_live(handle))
        init = _told(lambda: mesh_mod.get_mesh(mode="cluster", config_path=SOURCE))
        go.set()
        waited = run.returned_while_held()
    finally:
        go.set()
        run.finish()
    assert waited is not None and waited < 2.0
    assert (render, init) == (NO_OUTCOME_RENDER, NO_OUTCOME_INIT)


def _other_prompts_lease(handle):
    """A lease another prompt's render holds on the same fleet, registered as a dispatch registers it."""
    from dgx_monarch import mesh_lease

    lease = mesh_lease.SetupBoundFuture.prepared(handle, TOKEN.generation)
    with handle.lock:
        lease._register_locked()
    return lease


def _quote_with_another_lease(monkeypatch, run) -> list:
    """The refusing quote of ``run`` finds another prompt's lease on the fleet, taken just before it."""
    taken: list = []
    real, calls = capacity_agreement.agree_sample, [0]

    def quote(h, request):
        calls[0] += 1
        if calls[0] == run.seeds:
            taken.append(_other_prompts_lease(h))
        return real(h, request)

    monkeypatch.setattr(capacity_agreement, "agree_sample", quote)
    return taken


def test_a_second_prompt_after_the_cleanup_ended_beside_another_prompts_lease_is_refused(
        driver, monkeypatch):  # noqa: F811
    """The cleanup's leases were not the last: it ended with no stop started. Ended, failure still
    deferred, no stop thread: the door reads that as not done. The stop runs once the other lease goes."""
    run = _Run(monkeypatch, depth=2, order="quote_evicts", fate="done", refuse_at=2)
    other = _quote_with_another_lease(monkeypatch, run)
    run.start()
    try:
        assert run.returned_while_held() is not None
        record = _abort_record(run.handle)
        record.thread.join(10.0)
        handle = run.handle
        assert (record.outcome, record.thread.is_alive(), handle.deferred_supervision_error is not None,
                handle._supervision_reconcile_thread, _lease_total(handle, "sample_leases"), handle.procs.stops) == (
            "done", False, True, None, 1, [])
        render = _told(lambda: mesh_mod.ensure_live(handle))
        init = _told(lambda: mesh_mod.get_mesh(mode="cluster", config_path=SOURCE))
        # The other prompt's render ends: its lease was the last, and its own thread starts the stop.
        run.release.set()
        retire = threading.Thread(target=other[0].abandon, name="other-prompt", daemon=True)
        retire.start()
        retire.join(30.0)
        assert not retire.is_alive()
    finally:
        run.finish()
    assert (render, init) == (NO_OUTCOME_RENDER, NO_OUTCOME_INIT)
    assert [x.thread for x in run.launches if x.wait] == ["other-prompt"]
    assert handle.teardown_complete is True and len(handle.procs.stops) == 1
    assert mesh_mod.ensure_live(handle) is not handle


def test_a_door_that_met_no_stop_waits_through_the_stop_another_prompt_started(
        driver, monkeypatch):  # noqa: F811
    """The door came while only the cleanup ran, no stop yet; the stop another prompt then started
    holds the fleet's lock, so the cleanup's session close waits for it, and the door waits for both."""
    run = _Run(monkeypatch, depth=2, order="quote_evicts", fate="done", refuse_at=2)
    other = _quote_with_another_lease(monkeypatch, run)
    close = _Pause(monkeypatch, pipeline_mod, "_close_pipeline_session")
    door = _Door(monkeypatch, run.handle)
    retire = threading.Thread(target=lambda: other[0].abandon(), name="other-prompt", daemon=True)
    run.start()
    try:
        assert run.returned_while_held() is not None and close.reached.wait(10.0)
        assert run.handle._supervision_reconcile_thread is None
        door.start()
        assert door.still_waiting(), "the door went on while the cleanup ran"
        retire.start()
        assert run.handle.procs.entered.wait(10.0)
        close.go.set()
        record = _abort_record(run.handle)
        record.thread.join(1.0)
        assert record.thread.is_alive() and record.outcome is None  # its close waits on the stop's lock
        assert door.still_waiting(), "the door went on while the other prompt's stop was held"
    finally:
        close.go.set()
        run.release.set()
        if retire.ident is not None:
            retire.join(30.0)
        run.finish()
    assert [x.thread for x in run.launches if x.wait] == ["other-prompt"]
    door.done()
    assert door.error is None and door.result is not run.handle and door.locks == {False}
    assert door.facts["teardown_complete"] is True and door.facts["cleanup"] == "done"


def test_two_cleanups_on_one_fleet_are_both_kept_and_a_failed_one_is_never_hidden():
    """Two refused pipelines cannot both have renders in flight on one fleet (one render-session owner a
    fleet, and a lost fleet takes no new session), but no record overwrites another."""
    handle = SimpleNamespace(sample_leases={1: 1}, teardown_complete=False, replacement_blocked=None,
                             _supervision_reconcile_thread=None)
    gate = threading.Event()
    first = reconcile_running.PipelineAbort(renders=1, thread=threading.Thread(target=gate.wait, args=(10,)))
    second = reconcile_running.PipelineAbort(renders=2, thread=threading.Thread(target=gate.wait, args=(10,)))
    try:
        for record in (first, second):
            reconcile_running.publish_abort(handle, record)
            record.thread.start()
        assert reconcile_running.pipeline_aborts(handle) == (first, second)
        assert reconcile_running.running_thread(handle) is first.thread
        assert reconcile_running.cleanup_limit_s(handle) == (
            reconcile_running.reconcile_stop_limit_s() + 3 * reconcile_running.ABORT_STEP_S)
        first.outcome = "RuntimeError('abandon broke')"
        assert reconcile_running.abort_running(handle) and reconcile_running.running_thread(handle) is second.thread
        second.outcome = "done"
    finally:
        gate.set()
        first.thread.join(10.0)
        second.thread.join(10.0)
    assert not reconcile_running.abort_running(handle)
    assert reconcile_running.unfinished_abort(handle).startswith(
        "a KSampler Pipeline's cleanup after a refused quote failed (RuntimeError('abandon broke')), "
        "and 1 sample lease(s) still hold this fleet")
    third = reconcile_running.PipelineAbort(renders=1)
    reconcile_running.publish_abort(handle, third)
    assert reconcile_running.pipeline_aborts(handle) == (first, third)  # the done one goes, the failed one stays
    reconcile_running.withdraw_abort(handle, third)
    assert reconcile_running.pipeline_aborts(handle) == (first,)


def test_a_stop_past_its_join_gets_its_own_refusal_and_no_door_attaches_until_the_cleanup_let_go(
        driver, monkeypatch):  # noqa: F811
    """The stop outlives its join: the cleanup thread's join returns and it waits on the stuck stop,
    past every bound, and no running cleanup is read. The door gives the stuck stop's refusal; once
    the stop ends, it still attaches nothing while that thread has not let the session go."""
    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="stuck", refuse_at=2)
    monkeypatch.setattr(mesh_teardown, "reconcile_join_s", lambda: 0.5)  # the cleanup thread's join of the stop
    monkeypatch.setattr(reconcile_running, "reconcile_join_s", lambda: 0.5)
    monkeypatch.setattr(reconcile_running, "ABORT_STEP_S", 0.25)
    close = _Pause(monkeypatch, pipeline_mod, "_close_pipeline_session")
    closed, go_on = threading.Event(), threading.Event()
    real_close = pipeline_mod._close_pipeline_session

    def close_then_hold(session, primary):  # the cleanup's last step done, its thread not ended yet
        real_close(session, primary)
        closed.set()
        assert go_on.wait(20.0)

    monkeypatch.setattr(pipeline_mod, "_close_pipeline_session", close_then_hold)
    run.start()
    try:
        assert run.returned_while_held() is not None and run.handle.procs.entered.wait(10.0)
        record = _abort_record(run.handle)
        past = threading.Event()
        while reconcile_running.cleanup_running(run.handle) or reconcile_running.abort_running(run.handle):
            assert not past.wait(0.05)
        assert record.thread.is_alive() and record.outcome is None and not run.handle.teardown_complete
        stuck_render = _told(lambda: mesh_mod.ensure_live(run.handle))
        stuck_init = _told(lambda: mesh_mod.get_mesh(mode="cluster", config_path=SOURCE))
        run.release.set()
        assert close.reached.wait(10.0)
        assert run.handle.teardown_complete is True and record.thread.is_alive() and record.outcome is None
        assert not _owner_cleared(run.handle)
        _refused_after_the_stop(run, "has not ended within about 1 s")
        close.go.set()
        assert closed.wait(10.0)
        # Its session let go, its thread not ended: still not done.
        assert _owner_cleared(run.handle) and record.thread.is_alive() and record.outcome is None
        _refused_after_the_stop(run, "has not ended within about 1 s")
        go_on.set()
        record.thread.join(10.0)
        assert record.outcome == "done"
    finally:
        close.go.set()
        go_on.set()
        run.finish()
    assert (stuck_render, stuck_init) == (NO_OUTCOME_RENDER, NO_OUTCOME_INIT)
    assert mesh_mod.ensure_live(run.handle) is not run.handle


def test_neither_cleanup_thread_waits_at_a_door_for_the_other(driver, monkeypatch):  # noqa: F811
    """The pipeline's cleanup joins the stop; were either to wait at a door for the other, each would
    wait for the other until its bound."""
    run = _Run(monkeypatch, depth=2, order="hook_starts", fate="stuck", refuse_at=2)
    monkeypatch.setattr(reconcile_running, "reconcile_join_s", lambda: 3.0)  # so a wait that should not be ends
    seen: dict[str, tuple] = {}

    def at_door(name: str) -> None:
        started = time.monotonic()
        waited = cleanup_wait.join_running(run.handle)
        seen[name] = (threading.current_thread().name, waited, time.monotonic() - started < 0.5,
                      reconcile_running.abort_running(run.handle))

    real_stop, real_abandon = run.handle.procs.stop, PendingRender.abandon

    def stop(reason):
        at_door("stop")
        return real_stop(reason)

    def abandon(pending):
        at_door("cleanup")
        return real_abandon(pending)

    run.handle.procs.stop = stop
    monkeypatch.setattr(PendingRender, "abandon", abandon)
    run.start()
    try:
        assert run.returned_while_held() is not None and run.handle.procs.entered.wait(10.0)
    finally:
        run.finish()
    assert seen == {"cleanup": (pipeline_abort.THREAD_NAME, False, True, True),
                    "stop": ("dgxm-reconcile-stop", False, True, True)}


def test_depth_eight_stuck_receivers_share_one_bounded_join_deadline_without_dropping_ownership(
        driver, monkeypatch):  # noqa: F811
    """Seven stuck earlier seeds at depth 8 share one ~2 s join bound instead of 28 s across both abort modes."""
    from dgx_monarch import progress as progress_mod

    release_threads = threading.Event()
    created_receivers: list[progress_mod.ProgressReceiver] = []
    finished_tokens: list[object] = []

    class _StuckPort:
        def __init__(self):
            self.sent: list[object] = []

        def send(self, msg):
            self.sent.append(msg)

    def _make_stuck_receiver(idx: int) -> progress_mod.ProgressReceiver:
        rec = progress_mod.ProgressReceiver(4, track_render=True)
        rec.port = _StuckPort()
        rec._thread = threading.Thread(
            target=lambda: release_threads.wait(30.0), name=f"stuck-pump-{idx}", daemon=True)
        rec._cancel_thread = threading.Thread(
            target=lambda: release_threads.wait(30.0), name=f"stuck-cancel-{idx}", daemon=True)
        rec._thread.start()
        rec._cancel_thread.start()
        created_receivers.append(rec)
        return rec

    # 1. Detached lost-fleet cleanup at depth 8 with 7 earlier stuck seeds and held stop.
    run = _Run(monkeypatch, depth=8, order="quote_evicts", fate="stuck", refuse_at=8)
    from dgx_monarch.telemetry import render_progress
    real_finish = render_progress.finish

    def _track_finish(token=None):
        if token is not None:
            finished_tokens.append(token)
        return real_finish(token)

    monkeypatch.setattr(render_progress, "finish", _track_finish)
    real_submit = common.submit_render
    submit_idx = [0]

    def _submit_with_stuck_receiver(*args, **kwargs):
        item = real_submit(*args, **kwargs)
        item._progress = _make_stuck_receiver(submit_idx[0])
        submit_idx[0] += 1
        return item

    monkeypatch.setattr(common, "submit_render", _submit_with_stuck_receiver)
    try:
        run.start()
        refusal_s = run.returned_while_held()
        assert refusal_s is not None and refusal_s < 1.5
        t_retire_start = time.monotonic()
        assert run.handle.procs.entered.wait(6.0), "last lease did not retire within bounded shared join"
        retire_s = time.monotonic() - t_retire_start
        # Shared 2.0 s join bound across all 7 receivers (14 stuck threads) instead of 28 s.
        assert retire_s < 5.0
        assert len(created_receivers) == 7
        assert all(rec._closed.is_set() and rec.port.sent == [{progress_mod._CLOSE: True}]
                   for rec in created_receivers)
        assert _lease_total(run.handle, "sample_leases") == 0
        assert _lease_total(run.handle, "abandoned_sample_leases") == 7
    finally:
        release_threads.set()
        run.finish()
        for rec in created_receivers:
            if rec._thread is not None:
                rec._thread.join(5.0)
            if rec._cancel_thread is not None:
                rec._cancel_thread.join(5.0)
    assert len(finished_tokens) >= 7

    # 2. Synchronous live pipe._abort() at depth 8 with 7 immediately-collectible seeds whose
    # receivers stay stuck shares one ~2 s join bound across drain + abandon (never 7 * 2 s = 14 s).
    release_sync = threading.Event()
    sync_receivers: list[progress_mod.ProgressReceiver] = []
    released_leases: list[int] = []
    monkeypatch.setattr(mesh_setup, "release_sample", lambda fut: released_leases.append(id(fut)))
    monkeypatch.setattr(mesh_setup, "abandon_sample", lambda fut: released_leases.append(id(fut)))

    class _ImmediateHandle:
        active_worker_args = None

        def collect_sample(self, _future, **_kwargs):
            return []

    pipe = RenderPipeline(depth=8)
    for i in range(7):
        rec = progress_mod.ProgressReceiver(4, track_render=True)
        rec.port = _StuckPort()
        rec._thread = threading.Thread(
            target=lambda: release_sync.wait(30.0), name=f"sync-pump-{i}", daemon=True)
        rec._cancel_thread = threading.Thread(
            target=lambda: release_sync.wait(30.0), name=f"sync-cancel-{i}", daemon=True)
        rec._thread.start()
        rec._cancel_thread.start()
        sync_receivers.append(rec)
        item = PendingRender(
            _ImmediateHandle(), SimpleNamespace(), rec, None, {},
            1.0, f"sync-{i}", lambda *_a: {"samples": None}, execution_scope=f"sync-{i}")
        monkeypatch.setattr(item, "cancel", lambda: None)
        pipe._inflight.append(item)
    try:
        t0 = time.monotonic()
        pipe._abort()
        elapsed_sync = time.monotonic() - t0
        assert elapsed_sync < 5.0
        assert not pipe._inflight
        assert len(released_leases) == 7
        assert all(rec._closed.is_set() and rec.port.sent == [{progress_mod._CLOSE: True}]
                   for rec in sync_receivers)
    finally:
        release_sync.set()
        for rec in sync_receivers:
            if rec._thread is not None:
                rec._thread.join(5.0)
            if rec._cancel_thread is not None:
                rec._cancel_thread.join(5.0)

    # 3. Interrupted or failing port.send in signal_close() leaves _port_signaled False so retry succeeds.
    for first_failure in (RuntimeError("transient send error"), KeyboardInterrupt("interrupted send")):
        sent_after_retry: list[dict] = []
        attempts = [0]

        class _FlakyPort:
            def send(self, msg, _err=first_failure, _attempts=attempts, _sent=sent_after_retry):
                _attempts[0] += 1
                if _attempts[0] == 1:
                    raise _err
                _sent.append(msg)

        rec_retry = progress_mod.ProgressReceiver(2)
        rec_retry.port = _FlakyPort()
        if isinstance(first_failure, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                rec_retry.signal_close()
        else:
            rec_retry.signal_close()
        assert rec_retry._port_signaled is False
        rec_retry.close(join_deadline=time.monotonic())
        assert rec_retry._port_signaled is True
        assert sent_after_retry == [{progress_mod._CLOSE: True}]

    # 4. Custom progress double with zero-arg close() uses __exit__ cleanly under a shared deadline.
    exited: list[bool] = []

    class _ZeroArgCloseProgress:
        def close(self) -> None:
            raise AssertionError("PendingRender must not pass join_deadline to non-ProgressReceiver close()")

        def __exit__(self, *_args):
            exited.append(True)
            return False

    custom_item = PendingRender(
        SimpleNamespace(active_worker_args=None), SimpleNamespace(), _ZeroArgCloseProgress(),
        None, {}, 1.0, "custom-progress", lambda *_a: {}, execution_scope="custom-progress")
    monkeypatch.setattr(custom_item, "cancel", lambda: None)
    custom_item._progress_join_deadline = time.monotonic() + 2.0
    custom_item.abandon()
    assert exited == [True]
