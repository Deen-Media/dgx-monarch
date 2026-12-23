"""How a cancelled Fleet queue ends, and how long the driver waits for a wave.

ComfyUI reports a cancel only when the node raises ComfyUI's own interrupt. Any
other exception is a failed node with a traceback, and Studio then records the
job as failed. A Fleet job samples like any render on one GPU, so it gets the
sample deadline such a render gets.
"""
from __future__ import annotations

import sys
import threading
from types import SimpleNamespace

import pytest
import torch

import comfy_interrupt_helpers
from dgx_monarch import mesh_setup
from dgx_monarch.actor.sampling import RenderCancelledError
from dgx_monarch.mesh import MeshHandle
from dgx_monarch.nodes import fleet, fleet_cleanup, fleet_jobs, render_rows
from dgx_monarch.nodes.common import MeshSpec, ModelSpec

MESSAGE_LATENT = {"kind": "message", "tensor": "stand-in"}


class _Handle:
    """Two one-GPU Workers. ``answer`` collects a job and may raise."""

    world = 2

    def __init__(self, answer):
        self.answer = answer
        self.timeouts: dict[int, float] = {}
        self.cancelled: list[str] = []

    def effective_worker_args(self, args):
        return dict(args)

    def ensure_setup(self, *_args, **_kwargs):
        return None

    def submit_sample_to(self, _index, request, **_kwargs):
        return request["render_seq"]

    def collect_one(self, future, timeout_s):
        self.timeouts[future] = timeout_s
        return self.answer(future)

    def cancel_sample(self, render_id, *, wait):
        self.cancelled.append(render_id)


class _Progress:
    """The receiver's part in a cancel: ComfyUI's flag was seen, so tell the owner."""

    live: list[_Progress] = []

    def __init__(self, *_args, on_cancel=None, **_kwargs):
        self.port = 1234
        self.on_cancel = on_cancel
        self.live.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


@pytest.fixture
def run(monkeypatch):
    """Drive the whole node, with stand-ins for the Workers and the transport."""
    monkeypatch.setattr(_Progress, "live", [])
    settled: list[tuple[int, str]] = []
    monkeypatch.setattr(mesh_setup, "release_sample", lambda job: settled.append((job, "released")))
    monkeypatch.setattr(mesh_setup, "abandon_sample", lambda job: settled.append((job, "abandoned")))
    monkeypatch.setattr(fleet, "ProgressReceiver", _Progress)
    monkeypatch.setattr(fleet, "_enforce_persisted_quarantine", lambda *_args: None)
    monkeypatch.setattr(fleet, "ensure_live", lambda value: value)
    monkeypatch.setattr(
        fleet, "_fleet_worker_policy", lambda *_args: fleet._FleetAuthorization({}, {}, None))
    monkeypatch.setattr(fleet.consent_waiver, "stamp_request", lambda *_args: None)
    monkeypatch.setattr(fleet, "pack_latent", lambda value: value)
    monkeypatch.setattr(fleet, "conditioning_for_wire", lambda value: value)
    monkeypatch.setattr(fleet, "read_latent_result", lambda *_args: torch.zeros(1, 1, 1, 1))

    def node(answer, *, jobs=2, steps=8):
        handle = _Handle(answer)
        spec = ModelSpec(
            mesh=MeshSpec(handle=handle, topology_preset="auto", attention="TORCH_FLASH",
                          sync_ulysses=True, worker_args={}),
            unet_name="model.safetensors")

        def call():
            return fleet.DGXMonarchFleetKSampler().fleet(
                [spec], [object()], ["NEG"], [{"samples": torch.zeros(1, 1, 1, 1)}],
                [""], [42], [steps], [1.0], ["euler"], ["simple"],
                positive=[f"POS-{index}" for index in range(jobs)])

        return SimpleNamespace(call=call, handle=handle, settled=settled)

    return node


@pytest.mark.parametrize("flag_left", [True, False], ids=["flag set", "flag taken by the bar"])
@pytest.mark.parametrize("ending, cause", [
    ("the Workers raise their cancel", RenderCancelledError),
    ("the Workers still return a latent", RenderCancelledError),
    ("the Workers stay silent", TimeoutError),
])
def test_a_cancelled_queue_ends_with_comfyuis_interrupt(run, monkeypatch, ending, cause, flag_left):
    flag = comfy_interrupt_helpers.install(monkeypatch)
    over = threading.Event()
    both = threading.Barrier(2, timeout=10.0)
    if ending == "the Workers stay silent":
        monkeypatch.setattr(fleet_cleanup, "_ABORT_DRAIN_TIMEOUT_S", 0.05)

    def answer(job):
        if both.wait() == 0:  # one collector plays the user and the monitors
            flag.interrupt_current_processing(flag_left)
            for progress in _Progress.live:
                progress.on_cancel()
        both.wait()
        if ending == "the Workers stay silent":
            over.wait(10.0)
        elif ending == "the Workers raise their cancel":
            raise RenderCancelledError(f"job {job} cancelled")
        return {"latent": dict(MESSAGE_LATENT), "host": "fixture", "sample_s": 0.1}

    node = run(answer)
    try:
        with pytest.raises(comfy_interrupt_helpers.InterruptProcessingException) as raised:
            node.call()
    finally:
        over.set()
    assert isinstance(raised.value.__cause__, cause)
    # As when ComfyUI raises it: the flag is down for the next prompt.
    assert not flag.processing_interrupted()
    # Every lease was settled before the interrupt left the node.
    assert sorted(job for job, _how in node.settled) == [0, 1]


def test_a_failure_the_monitor_had_not_yet_answered_ends_as_the_cancel_it_met(run, monkeypatch):
    """The user cancelled, and a job failed before the monitor's next look."""
    flag = comfy_interrupt_helpers.install(monkeypatch)

    def answer(_job):
        flag.interrupt_current_processing()
        raise RuntimeError("the sample ended early")

    with pytest.raises(comfy_interrupt_helpers.InterruptProcessingException):
        run(answer).call()
    assert not flag.processing_interrupted()


def test_a_failure_with_no_cancel_keeps_its_own_error(run, monkeypatch):
    comfy_interrupt_helpers.install(monkeypatch)

    def answer(_job):
        raise RuntimeError("the sample failed")

    with pytest.raises(RuntimeError, match="the sample failed"):
        run(answer).call()


class _Exit(BaseException):
    """An exit that is no ordinary error, as KeyboardInterrupt is."""


def test_an_exit_during_a_cancel_is_not_turned_into_the_cancel(run, monkeypatch):
    flag = comfy_interrupt_helpers.install(monkeypatch)

    def answer(_job):
        flag.interrupt_current_processing()
        raise _Exit()

    with pytest.raises(_Exit):
        run(answer).call()


def _finished(_job):
    return {"latent": dict(MESSAGE_LATENT), "host": "fixture", "sample_s": 0.1}


def test_the_deadline_setting_reaches_a_fleet_job(run, monkeypatch):
    monkeypatch.setenv("DGXM_SAMPLE_TIMEOUT", "14400")
    node = run(_finished)
    node.call()
    assert node.handle.timeouts == {0: 14400.0, 1: 14400.0}


class _Receive:
    """One Monarch receive. Its timeout becomes a native duration, which holds
    no infinite value and none of 2**64 seconds or more."""

    def __init__(self, job):
        self.job = job

    def get(self, timeout=None):
        if not 0 <= timeout < 2.0 ** 64:
            raise ValueError(f"invalid timeout {timeout}: cannot convert float seconds to Duration")
        return _finished(self.job)


@pytest.mark.parametrize("setting", ["inf", "1e300"])
def test_a_deadline_set_to_have_no_end_lets_the_wave_finish(run, monkeypatch, setting):
    """A normal render waits in short slices and never hands Monarch the whole
    deadline. A Fleet job does, through the handle's own collect."""
    monkeypatch.setenv("DGXM_SAMPLE_TIMEOUT", setting)
    node = run(_finished)
    owner = MeshHandle.__new__(MeshHandle)
    collected = []

    def collect_one(job, timeout_s):
        result = owner.collect_one(_Receive(job), timeout_s)
        collected.append(job)
        return result

    monkeypatch.setattr(node.handle, "collect_one", collect_one)
    node.call()
    assert sorted(collected) == [0, 1]


def test_a_short_fleet_job_gets_the_floor_of_every_render(run, monkeypatch):
    monkeypatch.delenv("DGXM_SAMPLE_TIMEOUT", raising=False)
    node = run(_finished, steps=7)
    node.call()
    assert node.handle.timeouts == {0: 3600.0, 1: 3600.0}


def test_a_wave_waits_as_long_as_its_longest_job_needs(run, monkeypatch):
    """The 15 second MiniMax H3 clip, 20 steps on one GPU, takes 80 minutes to
    sample. A job's prompt changes its rows, so each wave has its own deadline."""
    monkeypatch.delenv("DGXM_SAMPLE_TIMEOUT", raising=False)
    # The longest job is the first of one wave and the last of the other.
    rows = {42: 109_466, 43: 54_733, 44: 20_000, 45: 54_733}
    monkeypatch.setattr(
        render_rows, "packed_rows_for_request",
        lambda _model, request, _latent: (rows[request["noise_seed"]], "minimax_h3"))
    node = run(_finished, jobs=4, steps=20)
    node.call()
    assert node.handle.timeouts == {0: 12000.0, 1: 12000.0, 2: 6000.0, 3: 6000.0}


def _bar(monkeypatch):
    """ComfyUI's progress bar as a list of what it was told."""
    told: list[tuple[int, int]] = []

    class Bar:
        def __init__(self, total):
            told.append((0, total))

        def update_absolute(self, value, total):
            told.append((value, total))

    utils = SimpleNamespace(ProgressBar=Bar)
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(utils=utils))
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    return told


def test_one_bar_adds_up_the_steps_of_every_job(monkeypatch):
    told = _bar(monkeypatch)
    on_step = fleet_jobs.step_bar(8, 3)
    first, last = on_step(0), on_step(2)
    first({"step": 3})
    last({"step": 5})
    first({"step": 4})
    assert told == [(0, 24), (3, 24), (8, 24), (9, 24)]


def test_a_jobs_first_step_may_arrive_while_the_bar_adds_up_another(monkeypatch):
    """Each job steps on its own thread. This step count sends the other job's
    first step from inside the sum, where a thread switch could put it."""
    told = _bar(monkeypatch)
    on_step = fleet_jobs.step_bar(8, 2)
    arriving = [lambda: on_step(1)({"step": 5})]

    class Step(int):
        def __radd__(self, other):
            if arriving:
                arriving.pop()()
            return other + int(self)

    on_step(0)({"step": Step(3)})
    assert told == [(0, 16), (8, 16), (8, 16)]
