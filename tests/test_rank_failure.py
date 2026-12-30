"""A rank that fails inside a render tells the driver at once, though its peer can never answer.

Measured on two Sparks: one rank's first forward raised a PermissionError, its
peer sat in the all-to-all, and the driver, which gets no answer until every
rank has one, waited out the 600 s stall budget and never named the cause. The
failed rank now sends one report on the progress port (rank_failure.py,
actor/sample_fleet.tell_driver), and the driver's wait gives the others a short
grace before it raises with that rank's own words.
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import math
import queue
import sys
import time
import types
from pathlib import Path

import pytest

from dgx_monarch import (
    consent_descriptor,
    driver_footprint,
    mesh_helpers,
    mesh_lease,
    mesh_safety,
    rank_failure,
    refusal,
    sample_drain,
    telemetry,
)
from dgx_monarch.actor import (
    backup_agreement,
    cancellation,
    cond_batch_agreement,
    dm_cfg2_residency,
    dual_model_guider,
    failure,
    partial_load_guard,
    rank_readiness,
    render_stage,
    sample_fleet,
    sample_protocol,
    sampling,
)
from dgx_monarch.log import get_logger
from dgx_monarch.nodes import gate_abort, gate_retest
from dgx_monarch.progress import ProgressReceiver

LIMIT_S = 6.0  # the hard timeout of every wait here: without the fix a test fails at it, not hangs
PROBE = Path(__file__).with_name("rank_failure_probe.py")
REQUEST = {"_dgxm_render_id": "r-1", "model": {"unet_name": "m.safetensors", "options": {}}}


# --- The failing rank ----------------------------------------------------------

class _Port:
    def __init__(self, events, error=None):
        self.events, self.error = events, error

    def send(self, message):
        self.events.append(message)
        if self.error is not None:
            raise self.error


class _Worker(cancellation.CancellableSampleMixin):
    """The real endpoint, cleanup wrapper and fleet body around a stand-in render."""

    def __init__(self, events, *, rank=1, world=2, topology=None, poisoned=False):
        self.rank, self.world = rank, world
        self.topology = {"ulysses": 2} if topology is None else topology
        self._setup_key, self._setup_generation = ("k",), 1
        self._cuda_context_poisoned = poisoned
        self._gpu_lock = asyncio.Lock()
        self.store = types.SimpleNamespace(cleanup_active=lambda: events.append("cleanup"))
        self._init_cancellation()

    async def _on_gpu(self, fn, *args):
        return fn(*args)

    @failure.cleanup_on_failure
    def _sample_impl(self, request, progress_port=None, cancel_event=None):
        return sample_fleet.run_sample_in_fleet(self, request, progress_port, cancel_event)


class _Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def journal():
    """What the failing rank's modules log, the lines `journalctl` shows on that box."""
    capture = _Records()
    loggers = [get_logger(module.__name__) for module in (sample_fleet, rank_readiness, dm_cfg2_residency)]
    for logger in loggers:
        logger.addHandler(capture)
    yield capture.records
    for logger in loggers:
        logger.removeHandler(capture)


@pytest.fixture
def render(monkeypatch):
    """Run one render whose body raises ``error`` (or returns), and give back what happened in order."""
    manager = types.ModuleType("comfy.model_management")
    manager.soft_empty_cache = lambda: None
    monkeypatch.setitem(sys.modules, "comfy", types.ModuleType("comfy"))
    monkeypatch.setitem(sys.modules, "comfy.model_management", manager)
    monkeypatch.setattr(failure, "_cuda_context_dead", lambda: False)
    method = cancellation.CancellableSampleMixin.sample._method
    sample = getattr(method, "__wrapped__", method)

    def run(error=None, *, body=None, port_error=None, **worker):
        events: list = []

        def raises(*_args, **_seams):
            if error is not None:
                raise error
            return {"latent": "wire"}

        monkeypatch.setattr(sample_protocol, "run_sample", body or raises)
        raised = reply = None
        try:
            reply = asyncio.run(sample(_Worker(events, **worker), dict(REQUEST), _Port(events, port_error)))
        except BaseException as exc:
            raised = exc
        return types.SimpleNamespace(events=events, raised=raised, reply=reply,
                                     reports=[event for event in events if isinstance(event, dict)])

    return run


@pytest.fixture
def prepare(monkeypatch):
    """One preparation through the real guard, which passes; ``other``: the render prepares a second checkpoint next."""
    monkeypatch.setattr(partial_load_guard, "_all_ranks_full", lambda _flag: 1)
    monkeypatch.setattr(partial_load_guard, "_all_ranks_min", list)
    monkeypatch.setattr(backup_agreement, "vote", lambda *_args: types.SimpleNamespace(elements=[1]))
    monkeypatch.setattr(backup_agreement, "settle", lambda *_args: None)

    def run(world, whole_model, other):
        monkeypatch.setattr(partial_load_guard, "_distributed_world", lambda: world)
        staged = {dual_model_guider._DUAL_COND_KEY: ["cond"]} if other else {}
        patcher = types.SimpleNamespace(get_additional_models_with_key=lambda key: staged.get(key, []))
        guard = partial_load_guard.make_prepare_sampling_guard(whole_model=whole_model)
        guard(lambda *_args: (staged.clear(), {}, []), patcher, (1, 4, 2, 2), {})  # handoff moves it on the way

    return run


def test_a_failed_rank_tells_the_driver_once_and_before_its_cleanup(render, journal):
    """Its cleanup can wait on the collective its peer never left, so the report goes first."""
    error = PermissionError(13, "Permission denied", "/compile/x")
    done = render(error)
    assert done.raised is error  # the Worker's own error still answers the call
    [report] = done.reports
    assert done.events == [report, "cleanup"]
    said = report[rank_failure.KEY]
    assert said["rank"] == 1 and said["host"] and said["waiting"] == [0]
    assert said["error"] == "PermissionError: [Errno 13] Permission denied: '/compile/x'"
    [line] = journal  # and the box's journal names the cause, with the traceback
    assert line.levelno == logging.ERROR and line.exc_info[1] is error
    assert "Permission denied" in line.getMessage()


@pytest.mark.parametrize("error,worker", [
    (None, {}),
    (sampling.RenderCancelledError("distributed render cancelled by the ComfyUI driver"), {}),
    (KeyboardInterrupt(), {}),
    (RuntimeError("the one rank failed"), {"world": 1, "rank": 0, "topology": {}}),
], ids=["success", "cancel", "interrupt", "one rank"])
def test_a_success_a_cancel_and_a_fleet_of_one_send_and_log_nothing(render, journal, error, worker):
    done = render(error, **worker)
    assert done.raised is error and done.reports == [] == journal
    assert (done.reply is not None) is (error is None)


@pytest.mark.parametrize("fault", [ConnectionError("the driver is gone"), BaseException("a native panic")])
def test_a_port_that_cannot_send_never_replaces_the_error(render, journal, fault):
    error = RuntimeError("CUDA out of memory")
    done = render(error, port_error=fault)
    assert done.raised is error and len(journal) == 1


def test_an_fsdp_rank_votes_before_it_reports(render, monkeypatch):
    """A vote can wait minutes for a peer that still loads; a report ahead of it would run out the grace."""
    order: list = []
    monkeypatch.setattr(partial_load_guard, "vote_prepare_failed", lambda _agreeing: order.append("vote"))
    monkeypatch.setattr(rank_failure, "message", lambda *_args: order.append("report") or {})
    render(RuntimeError("could not place the weights"), topology={"ulysses": 2, "fsdp": True})
    assert order == ["vote", "report"]


@pytest.mark.parametrize("topology,world,rank,in_a_step", [
    ({"ulysses": 2}, 2, 1, [0]), ({"cfg": 2}, 2, 0, [1]), ({"dp": 2, "fsdp": True}, 2, 1, [0]), ({"dp": 2}, 2, 1, []),
    ({"ulysses": 2, "dp": 2}, 4, 2, [3]), ({"cfg": 2, "dp": 2}, 4, 1, [0]), ({"ulysses": 4}, 4, 2, [0, 1, 3])])
def test_the_report_names_the_ranks_that_need_this_one(render, prepare, monkeypatch, topology, world, rank, in_a_step):
    """Until its last preparation passed the guard a rank meets the whole world, then the ranks of its model calls."""
    monkeypatch.setattr(partial_load_guard, "vote_prepare_failed", lambda _agreeing: None)

    def body(*_args, prepares, **_seams):
        assert not render_stage.passed() and not render_stage.sampled()  # not the last render's
        for whole_model, other in prepares:
            prepare(world, whole_model, other)
        raise RuntimeError("boom")

    everyone = [peer for peer in range(world) if peer != rank]
    for prepares, waiting in (([(True, False)], in_a_step), ([(False, False)], in_a_step), ([], everyone),
                              ([(True, True)], everyone), ([(True, True), (True, False)], in_a_step)):
        [report] = render(body=functools.partial(body, prepares=prepares),
                          topology=topology, world=world, rank=rank).reports
        assert report[rank_failure.KEY]["waiting"] == waiting


@pytest.mark.parametrize("path", ["run_ksampler", "run_custom"])
@pytest.mark.parametrize("inside,waiting", [(True, [3]), (False, [])], ids=["in a step", "after the sampler"])
def test_nobody_needs_a_rank_whose_sampler_returned(render, prepare, monkeypatch, path, inside, waiting):
    """uly2+dp2, a rank fails on its own result: its peer has answered, while the other group may sample on for minutes."""
    import torch

    def sampler(*_args, **_kwargs):
        if inside:
            raise RuntimeError("boom")
        return torch.full((1, 4, 2, 2), float("nan"))

    comfy_sample = types.ModuleType("comfy.sample")
    comfy_sample.sample = sampler
    comfy_sample.fix_empty_latent_channels = lambda _model, samples, *_tags: samples
    monkeypatch.setitem(sys.modules, "comfy.sample", comfy_sample)
    monkeypatch.setitem(sys.modules, "comfy.samplers", types.ModuleType("comfy.samplers"))
    for name, stand_in in (("_dp_info", lambda: (0, 1)), ("is_result_leader", lambda: False),
                           ("require_known_sampler", lambda *_args: None),
                           ("build_guider", lambda *_args: types.SimpleNamespace(sample=sampler))):
        monkeypatch.setattr(sampling, name, stand_in)
    request = {"latent": {"samples": torch.zeros(1, 4, 2, 2)}, "noise_seed": 1, "steps": 1, "cfg": 1.0,
               "sampler_name": "euler", "scheduler": "simple", "positive": [], "negative": [],
               "advanced": {"add_noise": False}, "add_noise": False, "sigmas": torch.tensor([1.0, 0.0]),
               "guider": {}, "sampler_object": None}

    def body(*_args, **_seams):
        prepare(4, True, False)
        getattr(sampling, path)(types.SimpleNamespace(), request)

    done = render(body=body, topology={"ulysses": 2, "dp": 2}, world=4, rank=2)
    [report] = done.reports
    assert report[rank_failure.KEY]["waiting"] == waiting, done.raised


def test_the_ranks_of_a_model_call_are_xfusers_own_groups():
    """The arithmetic holds only while xFuser lays the data-parallel axis outermost."""
    from xfuser.core.distributed import parallel_state as state
    from xfuser.core.distributed.utils import RankGenerator as generator
    order = inspect.getsource(state.initialize_model_parallel).split('"tp-', 1)[1].split('"', 1)[0]
    for sp, cfg, dp in ((2, 1, 2), (1, 2, 2), (2, 2, 2), (4, 1, 2)):
        world = sp * cfg * dp
        groups = generator(1, sp, 1, cfg, dp, 1, "tp-" + order).get_ranks("sp-cfg")
        for group in groups:
            for rank in group:
                assert cond_batch_agreement.ranks_that_share_calls(
                    {"ulysses": sp, "cfg": cfg, "dp": dp}, world, rank) == tuple(p for p in group if p != rank)


def test_a_failure_ahead_of_the_render_reports_though_no_cancel_event_exists_yet():
    """A request refused before the GPU lock: the endpoint has no event to mark."""
    sent: list = []
    worker = types.SimpleNamespace(rank=0, world=2, topology={"dp": 2})
    sample_fleet.tell_driver(worker, types.SimpleNamespace(send=sent.append), RuntimeError("boom"), None, began=False)
    assert [message[rank_failure.KEY]["waiting"] for message in sent] == [[1]]


@pytest.mark.parametrize("topology", [{"ulysses": 2}, {"dp": 2}])
def test_a_rank_that_refuses_before_the_render_begins_reports_too(render, monkeypatch, topology):
    """A poisoned CUDA context stops the call ahead of its body, and the peers of any
    layout then wait in the exchange that follows their load."""
    monkeypatch.setattr(render_stage._STAGE, "passed", True, raising=False)  # the render before this one
    done = render(RuntimeError("never reached"), topology=topology, poisoned=True)
    assert isinstance(done.raised, failure.CudaContextPoisonedError)
    [report] = done.reports
    said = report[rank_failure.KEY]
    assert said["error"].startswith("CudaContextPoisonedError: ") and said["waiting"] == [0]
    assert "[dgxm:" not in said["error"]


def test_a_refusal_is_one_journal_line_and_no_tag_crosses(render, journal):
    """Words, never authority: a tag in the report could make the driver read a refusal that never answered."""
    error = RuntimeError(refusal.refusal(
        refusal.RefusalClass.PHYSICS, "this layout cannot run x [dgxm:P] y. Use another topology"))
    [report] = render(error).reports
    said = report[rank_failure.KEY]["error"]
    assert said.startswith("RuntimeError: this layout cannot run x")
    assert refusal.parse_refusal_tag(said) is None
    [line] = journal
    assert line.levelno == logging.WARNING and not line.exc_info


@pytest.mark.parametrize("module", [rank_readiness, dm_cfg2_residency])
def test_a_failed_load_the_journal_already_names_is_not_named_twice(render, journal, monkeypatch, module):
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: flag)
    error = RuntimeError("could not read the checkpoint")
    done = render(body=lambda *_args, **_seams: module.not_ready(error))
    assert done.raised is error and len(done.reports) == 1
    assert [record.getMessage().count("could not read the checkpoint") for record in journal] == [1]


def test_the_words_are_one_bounded_line_without_a_rank_mark():
    exc = RuntimeError(refusal.mark_rank("first line\n" + "x" * 5000, 1))
    said = rank_failure.words(exc)
    assert len(said) <= rank_failure._WORDS_LIMIT and "\n" not in said and "dgxm:rank" not in said
    assert said.startswith("RuntimeError: first line x") and said.endswith(" (cut)")
    assert rank_failure.words(ValueError()) == "ValueError"


def test_a_consent_block_never_crosses():
    """A rescue offer that no rank answered with: half a block would only be noise to its reader."""
    block = consent_descriptor.DESCRIPTOR_BEGIN + '{"consent_id": "' + "c" * 32
    assert rank_failure.words(RuntimeError(f"no room for this model.\n{block}")) == "RuntimeError: no room for this model."


# --- The driver's receiver -----------------------------------------------------

@pytest.fixture
def receivers(monkeypatch):
    """Real receivers over a queue-backed channel, never a native client."""
    from dgx_monarch import first_render

    monkeypatch.setattr(telemetry, "render_progress", telemetry.RenderProgress())
    monkeypatch.setattr(first_render, "note_proof_render", lambda: None)

    class Channel:
        @staticmethod
        def open():
            messages: queue.Queue = queue.Queue()
            return (types.SimpleNamespace(send=messages.put),
                    types.SimpleNamespace(recv=lambda: types.SimpleNamespace(
                        get=lambda timeout=None: messages.get(timeout=timeout))))

    actor = types.ModuleType("monarch.actor")
    actor.Channel = Channel
    monkeypatch.setitem(sys.modules, "monarch.actor", actor)
    opened: list[ProgressReceiver] = []

    def make(**kwargs):
        receiver = ProgressReceiver(4, **kwargs)
        opened.append(receiver)
        return receiver.__enter__()

    yield make
    for receiver in opened:
        receiver.close()


def _until(condition) -> None:
    deadline = time.monotonic() + 5.0
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert condition()


def _message(rank=1, error=None, waiting=None):
    return rank_failure.message(rank, "box-b", error or RuntimeError("boom"),
                                [1 - rank] if waiting is None else waiting)


def test_the_pump_keeps_the_report_from_the_bar_the_leader_count_and_the_stamp(receivers, monkeypatch):
    """An on_step user (a Pipeline's bar) would count a report as a step, telemetry as step 0."""
    steps: list = []
    receiver = receivers(on_step=steps.append, leaders=1)
    told: list = []
    monkeypatch.setattr(telemetry.render_progress, "step", lambda *args, **_kw: told.append(args))
    stamp = receiver.activity()
    receiver.port.send(_message())
    _until(receiver.failures)
    [report] = receiver.failures()
    assert (report.rank, report.words, report.waiting) == (1, "RuntimeError: boom", (0,))
    assert steps == [] == told and receiver.activity() == stamp
    receiver.port.send({"step": 1, "total": 4})  # the pump still runs, and one done still ends it
    receiver.port.send({"done": True})
    receiver._thread.join(5.0)
    assert not receiver._thread.is_alive() and steps == [{"step": 1, "total": 4}] and len(told) == 1


def test_a_malformed_report_is_dropped_and_one_after_the_close_is_never_read(receivers):
    receiver = receivers(on_step=lambda _message: None)
    stamp = receiver.activity()  # before the step that must move it
    receiver.port.send({rank_failure.KEY: "not a report"})
    receiver.port.send({"step": 1, "total": 4})
    _until(lambda: receiver.activity() > stamp)
    assert receiver.failures() == ()
    receiver.close()
    receiver.port.send(_message())  # a rank that fails late: the send succeeds and wakes nobody
    assert not receiver._thread.is_alive() and receiver.failures() == ()


# --- The driver's wait ---------------------------------------------------------

class _Reply:
    """A call Monarch answers after ``polls`` waits, or never."""

    def __init__(self, polls=None, error=None):
        self.polls, self.error, self.waits = polls, error, []

    def get(self, timeout=None):
        self.waits.append(timeout)
        if self.polls is not None and len(self.waits) > self.polls:
            raise self.error
        time.sleep(timeout)
        raise TimeoutError("no answer yet")


@pytest.fixture
def pair(monkeypatch):
    """Two Sparks, a grace of a fifth of a second, and the evictions the wait asks for."""
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda name: name == "box-a")
    monkeypatch.setattr(rank_failure, "GRACE_S", 0.2)
    monkeypatch.setattr(mesh_lease, "_STALL_SLICE_S", 0.05)
    evicted: list = []
    for name in ("mark_defunct_deliberate", "mark_defunct_preserving_primary"):
        monkeypatch.setattr(mesh_helpers, name, lambda _handle, exc, name=name, **_kw: evicted.append((name, exc)))
    hosts = tuple(types.SimpleNamespace(name=name, address=name) for name in ("box-a", "box-b"))
    handle = types.SimpleNamespace(world=2, gpus_per_host=1, owns_hosts=True,
                                   config=types.SimpleNamespace(hosts=hosts))
    return types.SimpleNamespace(handle=handle, evicted=evicted)


def _reported(error=None, waiting=None, rank=1):
    reports = (rank_failure.read(_message(rank, error, waiting)),)
    return lambda: reports


def _failed(rank, waiting, ago=0.0):
    return rank_failure.Report(rank, f"box-{rank}", "RuntimeError: boom", tuple(waiting), time.monotonic() - ago)


@pytest.mark.parametrize("budget", ["600", "0"], ids=["guarded", "stall guard off"])
@pytest.mark.parametrize("activity", [time.monotonic, None], ids=["progress", "no activity_fn"])
@pytest.mark.parametrize("drain", [False, True], ids=["render", "pipeline drain"])
def test_a_reported_failure_ends_the_wait_after_the_grace(pair, monkeypatch, budget, activity, drain):
    """Every way into the wait, the stall guard off included: seconds, never the budget or the deadline."""
    monkeypatch.setenv(mesh_lease.SAMPLE_STALL_ENV, budget)
    started = time.monotonic()
    watched = {"drain_deadline": started + 5.0} if drain else {}
    with pytest.raises(rank_failure.RankFailedError) as caught:
        mesh_lease.collect_sample(
            pair.handle, _Reply(), LIMIT_S, activity,
            failures_fn=_reported(PermissionError(13, "Permission denied", "/compile/x")), **watched)
    assert 0.1 < time.monotonic() - started < 3.0
    assert pair.evicted == [("mark_defunct_deliberate", caught.value)]  # retired once, as a stall is
    text = str(caught.value)
    assert text.startswith("On the sibling, this render failed: PermissionError: [Errno 13] "
                           "Permission denied: '/compile/x'. The head needs that Worker for a step")
    assert "next render starts new Worker processes" in text and "TROUBLESHOOTING.md #86" in text


def test_the_error_names_the_head_and_stays_whole_without_a_box_name(pair):
    with pytest.raises(rank_failure.RankFailedError, match=r"^On the head, .* The sibling needs that Worker"):
        mesh_lease.collect_with_liveness(pair.handle, _Reply(), LIMIT_S, failures_fn=_reported(rank=0))
    with pytest.raises(rank_failure.RankFailedError, match=r"^On box-b, this render failed: RuntimeError: boom\. Rank 0"):
        mesh_lease.collect_with_liveness(None, _Reply(), LIMIT_S, failures_fn=_reported(rank=7, waiting=[0]))


def _four(monkeypatch):
    """Four boxes: two data-parallel groups of two that share each model call."""
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda name: name == "box-0")
    hosts = tuple(types.SimpleNamespace(name=f"box-{rank}", address=f"box-{rank}") for rank in range(4))
    return types.SimpleNamespace(world=4, gpus_per_host=1, owns_hosts=True, config=types.SimpleNamespace(hosts=hosts))


def test_a_whole_data_parallel_group_that_fails_alike_costs_no_fleet(pair, monkeypatch):
    """uly2+dp2, both ranks of one group out of memory: nobody waits for them, and the other group renders on."""
    failures = (_failed(2, [3]), _failed(3, [2]))
    answered = ValueError("the Worker's own error")
    with pytest.raises(ValueError) as caught:
        mesh_lease.collect_sample(
            _four(monkeypatch), _Reply(8, answered), LIMIT_S, time.monotonic, failures_fn=lambda: failures)
    assert caught.value is answered
    assert pair.evicted == [("mark_defunct_preserving_primary", answered)]


def test_one_rank_of_a_data_parallel_group_ends_the_wait_and_only_its_peer_is_named(pair, monkeypatch):
    handle, alone, ahead = _four(monkeypatch), (_failed(2, [3]),), (_failed(2, [0, 1, 3]),)
    with pytest.raises(rank_failure.RankFailedError) as caught:
        mesh_lease.collect_with_liveness(handle, _Reply(), LIMIT_S, failures_fn=lambda: alone)
    needs = str(caught.value).split(" need")[0].rsplit(". ", 1)[1]
    names = rank_failure._names(handle)
    assert needs == names[3][:1].upper() + names[3][1:] and names[2] in str(caught.value).split(",")[0]
    with pytest.raises(rank_failure.RankFailedError, match=r"\. The head, .* and .* need that Worker .* have not answered"):
        mesh_lease.collect_with_liveness(handle, _Reply(), LIMIT_S, failures_fn=lambda: ahead)  # ahead of the guard


def test_the_grace_counts_from_the_last_report():
    """A second report 29 s after the first, at the real 30 s: its rank gets the time for its cleanup."""
    began, two, four, six = time.monotonic() - 60.0, *(types.SimpleNamespace(world=world) for world in (2, 4, 6))
    first, second = _failed(1, [0], ago=29.0), _failed(0, [1])
    assert 0.0 < rank_failure.grace_left(two, lambda: (first,), began) < 1.5
    assert 29.0 < rank_failure.grace_left(two, lambda: (first, second), began) <= 30.0
    assert rank_failure.grace_left(four, lambda: (first, second), began) == math.inf  # uly2+dp2: a group renders on
    first, second = _failed(1, [0, 2, 3], ago=31.0), _failed(0, [1, 2, 3], ago=2.0)  # uly4: two ranks still owe one
    one = rank_failure.unanswered(four, lambda: (first, second), began)
    assert one.report is first and one.owing == (2, 3) and 27.0 < one.end - time.monotonic() <= 28.0
    other = _failed(5, [4], ago=29.0)  # a second group's grace runs by itself, and the earlier end counts
    assert rank_failure.unanswered(six, lambda: (first, second, other), began).report is other


@pytest.mark.parametrize("waiting", [[[0], [1]], [[], []]], ids=["uly2", "dp2"])
@pytest.mark.parametrize("budget", ["600", "0"], ids=["guarded", "stall guard off"])
@pytest.mark.parametrize("drain", [False, True], ids=["render", "pipeline drain"])
def test_a_fleet_whose_ranks_all_failed_and_never_answer_is_not_waited_for(pair, monkeypatch, waiting, budget, drain):
    """A cleanup can wait for good in torch.cuda.synchronize on an exchange its rank had queued."""
    monkeypatch.setenv(mesh_lease.SAMPLE_STALL_ENV, budget)
    failures = (_failed(1, waiting[0]), _failed(0, waiting[1]))
    watched = {"drain_deadline": time.monotonic() + 5.0} if drain else {}
    with pytest.raises(rank_failure.RankFailedError) as caught:
        mesh_lease.collect_sample(
            pair.handle, _Reply(), LIMIT_S, time.monotonic, failures_fn=lambda: failures, **watched)
    assert str(caught.value).startswith("On the sibling, this render failed: RuntimeError: boom. "
                                        "Every Worker of this render failed, and no answer came, so the driver")
    assert pair.evicted == [("mark_defunct_deliberate", caught.value)]


def test_a_fleet_that_answers_inside_the_grace_keeps_its_own_error(pair, monkeypatch):
    """Both ranks failed, the usual case: the reply comes, and its type, class and fleet are as before."""
    monkeypatch.setattr(rank_failure, "GRACE_S", 30.0)
    answered = ValueError("both ranks refused")
    with pytest.raises(ValueError) as caught:
        mesh_lease.collect_sample(
            pair.handle, _Reply(2, answered), LIMIT_S, time.monotonic, failures_fn=_reported())
    assert caught.value is answered
    assert pair.evicted == [("mark_defunct_preserving_primary", answered)]


@pytest.mark.parametrize("drain", [False, True], ids=["render", "pipeline drain"])
def test_an_answer_that_came_before_the_wait_is_read_though_the_grace_is_over(pair, monkeypatch, drain):
    """A Pipeline collects a render long after it failed; its Worker's own error must still win."""
    failures_fn = _reported()
    time.sleep(0.25)
    watched = {"drain_deadline": time.monotonic() + 5.0} if drain else {}
    reply = _Reply(0, ValueError("answered long ago"))
    with pytest.raises(ValueError, match="answered long ago"):
        mesh_lease.collect_with_liveness(pair.handle, reply, LIMIT_S, failures_fn=failures_fn, **watched)
    assert reply.waits[0] > 0.0


def test_ranks_that_share_no_step_are_waited_for_and_a_stall_still_names_the_cause(pair, monkeypatch):
    """dp2: the healthy rank finishes its own slice and then the failed rank's error answers the call."""
    alone = _reported(waiting=[])
    with pytest.raises(ValueError, match="its own error"):
        mesh_lease.collect_with_liveness(
            pair.handle, _Reply(8, ValueError("its own error")), LIMIT_S, time.monotonic, failures_fn=alone)
    monkeypatch.setenv(mesh_lease.SAMPLE_STALL_ENV, "0.3")
    with pytest.raises(mesh_lease.SampleStallError) as caught:
        mesh_lease.collect_with_liveness(pair.handle, _Reply(), LIMIT_S, lambda: 0.0, failures_fn=alone)
    assert str(caught.value).endswith("On the sibling, this render failed: RuntimeError: boom.")


def test_no_report_leaves_the_wait_as_it_was(pair, monkeypatch):
    """A render that succeeds, or one that only stalls, meets no new end and no new words."""
    monkeypatch.setenv(mesh_lease.SAMPLE_STALL_ENV, "0.1")
    with pytest.raises(mesh_lease.SampleStallError) as caught:
        mesh_lease.collect_with_liveness(pair.handle, _Reply(), LIMIT_S, lambda: 0.0, failures_fn=tuple)
    assert str(caught.value).endswith("(docs/TROUBLESHOOTING.md #86).")
    monkeypatch.setenv(mesh_lease.SAMPLE_STALL_ENV, "0")
    with pytest.raises(TimeoutError):
        mesh_lease.collect_with_liveness(pair.handle, _Reply(), 0.3, failures_fn=tuple)


@pytest.mark.parametrize("drain", [False, True], ids=["render", "pipeline drain"])
def test_the_poll_slices_end_with_the_grace(pair, monkeypatch, drain):
    """A report lands mid-slice, so no slice may outlast the grace, and the next one is cut to its end."""
    assert mesh_lease._STALL_SLICE_S == 0.05 and rank_failure.GRACE_S == 0.2  # the pair's; the real ones below
    monkeypatch.setattr(mesh_lease, "_STALL_SLICE_S", 0.15)
    watched = {"drain_deadline": time.monotonic() + 5.0} if drain else {}
    reply = _Reply()
    with pytest.raises(rank_failure.RankFailedError):
        mesh_lease.collect_with_liveness(pair.handle, reply, LIMIT_S, failures_fn=_reported(), **watched)
    assert reply.waits[0] == 0.15 and reply.waits[1] < 0.06
    monkeypatch.undo()
    assert mesh_lease._STALL_SLICE_S < rank_failure.GRACE_S


def test_only_the_native_collector_is_given_the_report():
    """A handle whose collector knows two arguments keeps its call, as it does for the drain's deadline."""
    calls: list = []

    def collect(future, *, timeout_s, activity_fn):
        calls.append(timeout_s)
        return []

    handle = types.SimpleNamespace(collect_sample=collect)
    assert sample_drain.collect(handle, object(), 9.0, None, None, _reported()) == []
    assert sample_drain.collect(handle, object(), 9.0, None, time.monotonic() + 60.0, _reported()) == []
    assert calls == [9.0, 9.0]


def test_a_render_node_passes_its_receivers_report_and_retires_a_real_fleet_once(monkeypatch):
    """PendingRender.result to a real MeshHandle: the report reaches the wait and the handle goes defunct."""
    from test_lost_worker_warning import _renders

    monkeypatch.setattr(rank_failure, "GRACE_S", 0.2)
    handle, [pending], collect = _renders(["no answer yet"], make_error=TimeoutError, activity=time.monotonic)
    pending._progress.failures = _reported(PermissionError(13, "Permission denied", "/compile/x"))
    procs = handle.procs
    said: list = []
    monkeypatch.setattr(rank_failure.log, "warning", lambda text, *args: said.append((text % args, len(procs.reasons))))
    with pytest.raises(rank_failure.RankFailedError) as caught:
        collect(pending)
    assert said == [(str(caught.value), 0)]  # the driver's log has it before the old fleet's stop begins
    assert str(caught.value).startswith("On GPU 1 on this box, this render failed: PermissionError: ")
    assert handle.defunct and handle.teardown_complete and len(procs.reasons) == 1  # one stop, once its lease retired


def test_an_identity_check_reads_it_as_the_workers_own_error(pair):
    """Neither a fault of the fleet, which would excuse the path under test, nor a typed refusal."""
    refused = RuntimeError(refusal.refusal(
        refusal.RefusalClass.CAPACITY, "out of memory. Free some", guard="cross_rank_capacity", waivable=False))
    for error in (refused, RuntimeError("CUDA out of memory"), failure.CudaContextPoisonedError("poisoned")):
        with pytest.raises(rank_failure.RankFailedError) as caught:
            mesh_lease.collect_with_liveness(pair.handle, _Reply(), LIMIT_S, failures_fn=_reported(error))
        assert not gate_retest.fleet_fault(caught.value)
        assert gate_abort.settled_refusal_tag(caught.value) is None
        assert refusal.parse_refusal_tag(str(caught.value)) is None
    assert "RankFailedError" in gate_retest.NOT_FLEET_FAULTS


@pytest.mark.parametrize("error,reader", [
    (mesh_safety.StockLoadCapacityError("no room"), mesh_safety.is_stock_load_capacity_error),
    (mesh_safety.ArtifactBindingError("changed"), mesh_safety.is_artifact_binding_error)], ids=["capacity", "binding"])
def test_a_class_name_in_the_words_is_no_refusal_to_the_readers_of_remote_errors(pair, error, reader):
    """The identity check would unload models and render again on the fleet this error just retired."""
    with pytest.raises(rank_failure.RankFailedError, match=type(error).__name__) as caught:
        mesh_lease.collect_with_liveness(pair.handle, _Reply(), LIMIT_S, failures_fn=_reported(error))
    assert not reader(caught.value)
    assert reader(error) and reader(RuntimeError(repr(error)))  # an answered call still reads by its class name


def test_monarch_itself_a_real_pair_whose_second_rank_fails(tmp_path):
    """The two halves over Monarch's own channel and call (tests/rank_failure_probe.py).

    It also holds the premise: with one rank silent the call never answers, or
    the collect would have raised the Worker's error and not this one.
    """
    pytest.importorskip("monarch.actor")
    from test_exit_clean import _actors_gone, _run

    proc, records, exited = _run(tmp_path, "rank-failure", probe=PROBE)
    detail = f"stdout: {proc.stdout[-3000:]}\nstderr: {proc.stderr[-3000:]}"
    assert proc.returncode == 0 and records, detail
    both, one = records[-1]["both"], records[-1]["one"]
    assert (both["error"], both["inner"]) == ("ActorError", "PermissionError"), detail
    assert both["defunct"] is False and both["steps"] == 0, detail
    assert one["error"] == "RankFailedError" and one["reported_rank"] == 1, detail
    assert "PermissionError: [Errno 13] Permission denied: '/compile/rank1'" in one["text"], detail
    assert one["defunct"] is True and one["steps"] == 0 and one["reported_after_s"] < 5.0, detail
    _actors_gone(records[-1]["actors"], exited)  # the rank that held its GPU thread too
