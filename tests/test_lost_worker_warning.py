"""The moment a render's call fails on a lost Worker, the log says so once, in plain words.

The driver stops the dead fleet once no render holds it, and the render that
retires the last lease waits for that stop before its error shows (on loopback
98.5 s after the loss of a box beside a live one, 10 s of it detection).
worker_box.warn_lost_once, called by mesh_lease.collect_sample right after the
words are recorded, says at once what happened and how long a waiting render's
error can take. One line per fleet: in a two-deep Pipeline both renders'
collects fail on the same loss, render 1's error at once and render 2's after
the stop. Other waits of a render (MeshHandle._await_or_evict and the dual
render's own round) say the same line through worker_box.warn_in_wait, ahead of
the eviction that waits for the fleet's stop.

These run a real MeshHandle's sample lease, collect_sample and
PendingRender.result under the node layer, or the wait itself, with Monarch's
own SupervisionError built from a captured text, as
tests/test_lost_worker_words.py does.
"""
from __future__ import annotations

import logging
import sys
import time
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest

import test_worker_loss as captured
from dgx_monarch import mesh_safety, mesh_setup, mesh_stop, reconcile_running, worker_loss
from dgx_monarch.log import get_logger
from dgx_monarch.nodes import refusal_lead
from test_lost_worker_words import _supervision_error

WORDS = "The Worker for GPU 1 on this box was stopped by signal 9 (SIGKILL)"


class _Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture(autouse=True)
def toasts(monkeypatch):
    """The browser events sent, through a stand-in for ComfyUI's server module."""
    sent: list[tuple[str, dict[str, str]]] = []
    server = ModuleType("server")
    server.PromptServer = SimpleNamespace(instance=SimpleNamespace(
        send_sync=lambda event, payload: sent.append((event, payload))))
    monkeypatch.setitem(sys.modules, "server", server)
    return sent


@pytest.fixture
def warnings_seen():
    logger, capture = get_logger("dgx_monarch.worker_box"), _Records()
    logger.addHandler(capture)
    yield capture.records
    logger.removeHandler(capture)


def _renders(error_texts: list[str], make_error=_supervision_error, activity=None):
    """A real handle with one dispatched render per text, each of whose calls fails with it.

    ``activity``, the progress receiver's stamp, arms the stall guard as a render's own does.
    """
    import torch

    from dgx_monarch.mesh_session import RenderSession, claim_render_session
    from dgx_monarch.nodes import render_result, render_submit
    from topology_transition_helpers import _acks, _dispatch_sample, _Future, _handle, _Workers

    handle, old, _new = _handle(_Workers([_Future(_acks())]))
    token = mesh_setup.current_setup_token(handle)
    session, _owned = claim_render_session(handle, RenderSession())  # a Pipeline's one session
    progress = SimpleNamespace(__exit__=lambda *_args: None)
    if activity is not None:
        progress.activity = activity
    pendings = []
    for index, text in enumerate(error_texts):
        error = make_error(text)
        with session.activate():
            submission = _dispatch_sample(handle, lambda error=error: _Future(error=error), setup_token=token)
            session.track(submission)
        pendings.append(render_submit.PendingRender(
            handle, submission, progress, old,
            {"samples": torch.zeros((1, 4, 1, 1))}, 10.0, f"render-{index}", render_result._finish_render))

    def collect(pending, during=None):
        """The node method that collects, under its wrapper; ``during`` runs inside it first."""
        def node():
            if during is not None:
                during()
            return pending.result()

        with session.activate():
            return refusal_lead.lead_with_refusal(node)()

    return handle, pendings, collect


def _lost_lines(records):
    return [r.getMessage() for r in records if r.levelno == logging.WARNING and WORDS in r.getMessage()]


def test_a_lost_worker_is_logged_at_the_failure_with_the_stops_own_limit(warnings_seen, toasts):
    handle, [pending], collect = _renders([captured.KILL_ERROR])
    with pytest.raises(worker_loss.WorkerLostError):
        collect(pending)
    [line] = _lost_lines(warnings_seen)
    assert line.startswith(WORDS + "; the kernel's out-of-memory killer sends signal 9"), line
    # The actor stop's cap plus the proc stop's own limit, read from the stop code.
    bound = mesh_stop.ACTOR_STOP_S + mesh_stop.proc_stop_bound_s()
    assert reconcile_running.lost_fleet_stop_s() == bound
    assert line.endswith("The driver stops that fleet once no render holds it; a render still waiting "
                         f"on it gets its error when that stop ends, within about {bound:.0f} s."), line
    # Monarch's fault hook can stay silent for a loss that a pending call met, so this sends its own toast.
    assert toasts == [("dgx-monarch.fault", {"message": line})]
    assert handle.defunct


def test_two_renders_failing_on_one_loss_log_it_once(warnings_seen, toasts):
    """A two-deep Pipeline: render 1's error is early (render 2 still holds a lease), render 2's follows the stop."""
    handle, pendings, collect = _renders([captured.KILL_ERROR, captured.KILL_ERROR])
    for pending in pendings:
        with pytest.raises(worker_loss.WorkerLostError):
            collect(pending)
    assert len(_lost_lines(warnings_seen)) == 1 == len(toasts)
    assert handle.defunct


def test_a_driver_with_no_comfyui_server_still_warns(warnings_seen, monkeypatch):
    monkeypatch.setitem(sys.modules, "server", None)  # the import fails, as in a headless driver
    _handle, [pending], collect = _renders([captured.KILL_ERROR])
    with pytest.raises(worker_loss.WorkerLostError):
        collect(pending)
    assert len(_lost_lines(warnings_seen)) == 1


@pytest.mark.parametrize("exiting", [False, True], ids=["running", "exiting"])
def test_at_exit_a_stopped_call_is_no_lost_worker(warnings_seen, toasts, monkeypatch, exiting):
    """Monarch's exit step stops a render's call, which then reads "monitor ... stopped before
    reporting a failure", one of the lost-contact texts. While the driver runs that is a lost
    Worker; once it exits, the collect words nothing, warns nothing and flags nothing. The
    call is in flight and its node already running when the exit begins (inside the node's
    wrapper, before the collect reads the call), as a sampler's own collect is."""
    from dgx_monarch import driver_exit
    from dgx_monarch.worker_box import LOSS_WARNED, LOST_WORKER

    handle, [pending], collect = _renders([captured.RESTART_ERROR_080])

    def begin_exit() -> None:  # the exit hook runs while this node waits on its call
        monkeypatch.setattr(driver_exit, "_main_thread_alive", lambda: False)
        driver_exit._begin()

    try:
        with pytest.raises(Exception) as caught:  # the type is what this test reads
            collect(pending, during=begin_exit if exiting else None)
    finally:
        driver_exit.reset()
    lost = [r for r in warnings_seen if r.levelno == logging.WARNING and "lost contact" in r.getMessage()]
    if exiting:
        assert lost == toasts == [] and not getattr(handle, LOSS_WARNED, False)
        # Reversed on purpose in 1.5.0: the node holds as one that starts at exit does,
        # so ComfyUI prints nothing after the notice; only at the hold's bound does it
        # raise the exit's words, chained from Monarch's own error, which carries no
        # lost-Worker mark.
        assert isinstance(caught.value, driver_exit.DriverExitingError), type(caught.value)
        assert str(caught.value).startswith(driver_exit.STOPPED_HERE)
        cause = caught.value.__cause__
        assert type(cause).__name__ == "SupervisionError", type(cause)  # as Monarch wrote it
        assert getattr(cause, LOST_WORKER, None) is None
    else:
        assert len(lost) == 1 and getattr(handle, LOSS_WARNED, False) is True
        assert isinstance(caught.value, worker_loss.WorkerLostError)


def test_a_collect_that_starts_at_exit_holds_and_reads_no_call(warnings_seen, monkeypatch):
    """A node that only starts once the driver is exiting, its render's call dispatched
    before: it holds at its wrapper (driver_exit.hold_at_entry) and never reads the call;
    at the bound it raises the exit refusal, with no lost-Worker words, warning or flag.
    (Before the wrapper held, this collect read the stopped call as the row above does.)"""
    from dgx_monarch import driver_exit
    from dgx_monarch.worker_box import LOSS_WARNED

    handle, [pending], collect = _renders([captured.RESTART_ERROR_080])
    read: list[int] = []
    real_result = pending.result
    monkeypatch.setattr(pending, "result", lambda *a, **k: read.append(1) or real_result(*a, **k))
    monkeypatch.setattr(driver_exit, "_main_thread_alive", lambda: False)
    driver_exit._begin()
    try:
        with pytest.raises(driver_exit.DriverExitingError):
            collect(pending)
    finally:
        driver_exit.reset()
    lost = [r for r in warnings_seen if r.levelno == logging.WARNING and "lost contact" in r.getMessage()]
    assert read == [] and lost == [] and not getattr(handle, LOSS_WARNED, False)


def test_a_stall_eviction_logs_no_lost_worker(warnings_seen, toasts, monkeypatch):
    """The WARNING's figure leaves the group phase out, so a stall must never log it.

    A stalled Worker can be alive and hold its GPU lock, and its group teardown
    then waits its whole phase (tests/test_cleanup_running_wording.py). Through
    the render's own collect the stall guard raises SampleStallError, whose
    text names no Worker mesh and which collect_sample sends down its own
    branch: nothing is worded, warned or flagged, even when its text reaches
    warn_lost_once.
    """
    from dgx_monarch import mesh_lease, worker_box

    monkeypatch.setenv(mesh_lease.SAMPLE_STALL_ENV, "0.05")
    stale = time.monotonic() - 1000.0
    handle, [pending], collect = _renders(["slice elapsed"], make_error=TimeoutError, activity=lambda: stale)
    with pytest.raises(mesh_lease.SampleStallError) as caught:
        collect(pending)
    assert str(caught.value).startswith("render stalled: the fleet reported no progress for ")
    assert handle.defunct and not getattr(handle, worker_box.LOSS_WARNED, False)
    assert worker_box.lost_worker_words(caught.value) is None
    worker_box.warn_lost_once(caught.value, handle)
    assert [r for r in warnings_seen if r.levelno >= logging.WARNING] == [] == toasts


# --- The render's other waits on a Worker -------------------------------------

SPECS = {"model": {"unet_name": "x.safetensors"}}


def _waiting(monkeypatch, toasts, wait: str, error: BaseException | None = None):
    """A real fleet whose Worker is lost while the render waits on ``wait``: the handle, the call
    that waits, and how many toasts were out each time the fleet's stop began."""
    from dgx_monarch import dual_bake_wait, mesh_rpc, vae_decode_remote
    from dgx_monarch.actor import model_store
    from topology_transition_helpers import _acks, _Endpoint, _Future, _handle, _Workers

    error = _supervision_error(captured.KILL_ERROR) if error is None else error
    workers = _Workers([_Future(_acks())])
    handle, _old, _new = _handle(workers)
    at_stop: list[int] = []
    stop = handle.procs.stop
    handle.procs.stop = lambda reason: at_stop.append(len(toasts)) or stop(reason)
    lost = _Endpoint(*[_Future(error=error) for _ in range(4)])
    monkeypatch.setattr(model_store, "request_artifact_identity", lambda *_a: {})
    monkeypatch.setattr(mesh_safety, "assert_request_artifact_binding", lambda *_a: None)
    monkeypatch.setattr(mesh_safety, "assert_normal_render_residency_mode", lambda *_a: None)
    token = mesh_setup.current_setup_token(handle)
    if wait == "identity":
        workers.artifact_identity = lost
        return handle, lambda: mesh_rpc.verify_request_artifacts(handle, dict(SPECS)), at_stop
    if wait == "scheduler":
        workers.compute_sigmas = lost
        return handle, lambda: handle.call_all("compute_sigmas", SPECS["model"], "simple", 4, 1.0,
                                               setup_token=token), at_stop
    if wait == "decode":
        return handle, lambda: vae_decode_remote.waiter(handle)(lost.call(), 5.0), at_stop
    if wait == "fleet_job":
        return handle, lambda: handle.collect_one(lost.call(), timeout_s=5.0), at_stop
    # One rank's proof (a Fleet job) and a dual render's own round ask each actor by itself.
    workers.slice = lambda **_coords: SimpleNamespace(
        artifact_identity=SimpleNamespace(call_one=lambda _specs: lost.call()))
    if wait == "one_rank_identity":
        return handle, lambda: mesh_rpc.verify_request_artifacts(handle, dict(SPECS), 1), at_stop
    assert wait == "dual_identity"
    guard = SimpleNamespace(handle=handle, workers=workers, world=2, gpus=2, request={},
                            snapshot=(None, dual_bake_wait.capacity_reply.setup_stamp(handle)),
                            deadline=time.monotonic() + 10.0, current=lambda: True)
    return handle, lambda: dual_bake_wait.parity(guard, [{}, {}], [{}, {}]), at_stop


def test_a_price_that_meets_a_lost_worker_never_says_its_fleet_still_stands(toasts, monkeypatch):
    """The quote evicts the fleet, so its refusal must not claim that nothing was torn down; the
    same sentence closes a refusal that left the fleet attached, and there names the Reset."""
    from dgx_monarch import capacity_agreement
    from topology_transition_helpers import _Future

    handle, _call, _at_stop = _waiting(monkeypatch, toasts, "decode")
    error = _supervision_error(captured.KILL_ERROR)
    handle.workers.extent = SimpleNamespace(labels=["hosts", "gpus"])
    handle.workers.slice = lambda **_coords: SimpleNamespace(
        capacity_quote=SimpleNamespace(call_one=lambda _request: _Future(error=error)))
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError) as caught:
        capacity_agreement.agree_load(handle, "x.safetensors", {}, [], "cond")
    assert handle.defunct
    _stopped(handle)
    text = str(caught.value)
    assert "not torn down" not in text and "Nothing was loaded on any rank" in text
    assert "it stops the fleet and the next render attaches a fresh one" in text
    assert "if a rank did not answer, click Reset attached mesh" in text


def _stopped(handle) -> None:
    """Wait for the stop, which a dual render's round and a setup leave to its own thread."""
    handle._supervision_reconcile_thread.join(timeout=10.0)
    assert not handle._supervision_reconcile_thread.is_alive() and handle.teardown_complete


@pytest.mark.parametrize("wait", ["identity", "one_rank_identity", "dual_identity", "scheduler", "decode",
                                  "fleet_job"])
def test_a_loss_that_another_wait_meets_warns_once_before_the_stop(warnings_seen, toasts, monkeypatch, wait):
    """The file identity check, the scheduler's model load and the split decode hold no sample
    lease, so their own wait stops the fleet: the line and the toast must not wait for that."""
    from dgx_monarch import worker_box
    from topology_transition_helpers import _Future

    error = _supervision_error(captured.KILL_ERROR)
    handle, call, at_stop = _waiting(monkeypatch, toasts, wait, error)
    with pytest.raises(type(error)) as caught:
        call()
    _stopped(handle)
    [line] = _lost_lines(warnings_seen)
    assert line.startswith(WORDS) and "a render still waiting on it gets its error when that stop ends" in line
    assert toasts == [("dgx-monarch.fault", {"message": line})]
    assert at_stop == [1]  # the toast was out when the stop began
    # The words are on the error, so the node layer leads the prompt error with them.
    assert line.startswith(worker_box.lost_worker_words(caught.value))
    # Another call of the render that fails on the same loss adds nothing.
    with pytest.raises(type(error)):
        handle._await_or_evict(_Future(error=_supervision_error(captured.KILL_ERROR)), 1.0)
    assert len(_lost_lines(warnings_seen)) == 1 == len(toasts)


def test_calls_that_fail_together_on_one_loss_warn_once(warnings_seen, toasts):
    """A Fleet's jobs and a split decode's ranks each wait on a thread of their own."""
    import threading

    from dgx_monarch import worker_box

    class Slow:
        """A handle whose flag read lets every other thread read it too."""
        world, config = 2, None

        def __getattr__(self, name):
            if name == worker_box.LOSS_WARNED:
                time.sleep(0.05)
            raise AttributeError(name)

    handle, start = Slow(), threading.Barrier(4)
    errors = [_supervision_error(captured.KILL_ERROR) for _ in range(4)]

    def fail(error):
        worker_box.name(error, handle)
        start.wait(timeout=10.0)
        worker_box.warn_lost_once(error, handle)

    threads = [threading.Thread(target=fail, args=(error,)) for error in errors]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
    assert len(toasts) == 1 == len([r for r in warnings_seen if r.levelno == logging.WARNING])


@pytest.mark.parametrize("case", ["status_poll", "reset", "reset_done", "worker_error", "timeout"])
def test_a_wait_that_met_no_loss_of_its_render_says_nothing(warnings_seen, toasts, monkeypatch, case):
    """A panel's status poll waits for no render, a stop somebody asked for can end a process with
    signal 9 after its grace, and a Worker's own error or a timeout lost no Worker."""
    from monarch.actor import ActorError

    from dgx_monarch import worker_box

    error = _supervision_error(captured.KILL_ERROR)
    if case == "worker_error":
        error = ActorError(RuntimeError(captured.KILL_ERROR))
    elif case == "timeout":
        error = TimeoutError(captured.KILL_ERROR.replace("Killed(sig=9)", "slice elapsed"))
    handle, call, _at_stop = _waiting(monkeypatch, toasts, "decode", error)
    if case == "reset":
        mesh_safety.begin_deliberate_teardown(id(handle))
    elif case == "reset_done":
        handle.teardown_complete = True
    try:
        with reconcile_running.caller_does_not_wait() if case == "status_poll" else nullcontext():
            with pytest.raises(type(error)):
                call()
    finally:
        mesh_safety.end_deliberate_teardown(id(handle), stop_confirmed=False)
    assert toasts == [] and not getattr(handle, worker_box.LOSS_WARNED, False)
    assert [r for r in warnings_seen if r.levelno >= logging.WARNING] == []


def test_a_loss_the_fault_hook_reported_first_still_warns_the_waiting_render(warnings_seen, toasts, monkeypatch):
    """The hook or a status poll can start the lost fleet's stop before the render's own call
    fails; that stop is no Reset, so the render's line still comes."""
    handle, call, _at_stop = _waiting(monkeypatch, toasts, "decode")
    handle._supervision_death_report = "the fault hook's report"
    mesh_safety.begin_deliberate_teardown(id(handle))
    try:
        with pytest.raises(Exception, match="Killed"):
            call()
    finally:
        mesh_safety.end_deliberate_teardown(id(handle), stop_confirmed=False)
    assert len(_lost_lines(warnings_seen)) == 1 == len(toasts)


# Every reason the pack stops a fleet with (a stall's reconcile gives "dgx-monarch client detach"
# to a call it ends, tests/stall_cleanup_probe.py), and the proc stop's own words.
DELIBERATE_STOPS = [captured.RECYCLE_ERROR_070.replace("dgx-monarch recycle", reason)
                    for reason in mesh_safety._TEARDOWN_REASON_MARKERS] + [captured.DRAINING_ERROR_080]


@pytest.mark.parametrize("text", DELIBERATE_STOPS)
def test_a_deliberate_stops_failure_logs_no_lost_worker(warnings_seen, text):
    from monarch._rust_bindings.monarch_hyperactor.supervision import SupervisionError

    _handle, [pending], collect = _renders([text])
    with pytest.raises(SupervisionError):  # left as Monarch wrote it (test_lost_worker_words.py)
        collect(pending)
    assert [r for r in warnings_seen if r.levelno >= logging.WARNING] == []
