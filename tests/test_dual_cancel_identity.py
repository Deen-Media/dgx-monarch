"""One outgoing render, monitor, admission and lease across dual pricing."""
from __future__ import annotations

import json
from asyncio import CancelledError
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from dgx_monarch import (
    cancel_landing,
    capacity_agreement,
    dual_bake_prequote,
    dual_bake_wait,
    mesh,
    mesh_helpers,
    mesh_session,
    mesh_setup,
    quote_wait,
    runtime_diagnostics,
)
from dgx_monarch.actor import model_store
from dgx_monarch.capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from dgx_monarch.dual_bake_binding import BINDING
from dgx_monarch.mesh_safety import ArtifactBindingError
from dual_bake_examples import example

_ID = "_dgxm_render_id"
_CANDIDATE = "_dgxm_dual_bake_candidate"
_PATHS = ["sealed", "fallback"]


class _Lock:
    """Inline session condition and reentrant mesh lock. Never wait."""

    def __init__(self):
        self.depth = 0

    def acquire(self, blocking=True, timeout=None):
        self.depth += 1
        return True

    def _recursion_count(self):
        return self.depth

    def _is_owned(self):
        return self.depth > 0

    def release(self):
        self.depth -= 1
        assert self.depth >= 0

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_):
        self.release()

    def wait_for(self, predicate, *, timeout):
        assert self.depth and predicate()
        return True

    def notify_all(self):
        assert self.depth


class _Rig:
    def __init__(self, patch):
        self.row = example(world=2)
        self.rid = self.row.facts["render_id"]
        self.now = 10.0
        clock = NS(monotonic=lambda: self.now)
        for module in (mesh_setup, mesh_session, dual_bake_wait, capacity_agreement, cancel_landing):
            patch.setattr(module, "time", clock)
        patch.setattr(dual_bake_prequote, "monotonic", clock.monotonic)
        patch.setattr(mesh_session, "threading", NS(Lock=_Lock, RLock=_Lock))
        patch.setattr(mesh_session, "env_seconds", NS(seconds=lambda key, default: default))
        patch.setattr(runtime_diagnostics, "phase", lambda name: nullcontext())
        patch.setattr(mesh_helpers, "mark_defunct_preserving_primary", self.unexpected)
        self.warnings = []
        patch.setattr(mesh, "log", NS(warning=lambda *args: self.warnings.append(args)))
        self.receipts = deepcopy(self.row.receipts)
        self.sends, self.prices, self.samples, self.releases = [], [], [], []
        self.cancels, self.hooks, self.leases = [], {}, []
        self.targets = {}
        context = self.row.context
        active = context["active_context"]
        workers = NS(extent=NS(labels=["gpus"]), slice=self.select,
                     sample=NS(call=self.sample), cancel_sample=NS(broadcast=self.broadcast))
        self.handle = h = mesh.MeshHandle(
            config=None, hosts=None, procs=None, workers=workers, world=2, gpus_per_host=2,
            n_hosts=1, comfy_dir="synthetic", owns_hosts=False, lock=_Lock(),
            topology=NS(world=2, **active["resolved_topology"]), setup_generation=3,
            setup_key=tuple(context["setup_key"]), worker_args_key=tuple(map(tuple, context["worker_args_key"])),
            active_worker_args=deepcopy(active["worker_args"]))
        h.worker_capabilities = [{"host": "local", "world": 2, "rank": i} for i in range(2)]
        h.call_all = self.unexpected
        h._dgxm_render_session_state = NS(condition=h.lock, owner=None)
        self.session = mesh_session.RenderSession()
        self.session.bind(h)
        with h.lock:
            self.token = mesh_setup.current_setup_token(h)
        patch.setattr(dual_bake_prequote, "require_evidence", self.evidence)
        patch.setattr(model_store, "request_artifact_identity", self.identity)
        patch.setattr(quote_wait, "observe", self.observe)
        patch.setattr(capacity_agreement, "agree_or_refuse", self.price)

    @staticmethod
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected fleet supervision or unaddressed call")

    def fire(self, event):
        callback = self.hooks.pop(event, None)
        if callback:
            callback()

    def broadcast(self, rid):
        self.cancels.append((rid, self.handle.lock.depth))
        self.fire("broadcast")

    def evidence(self, owner, payload, proof):
        assert owner is self.handle and not owner.lock.depth
        assert payload[_ID] == json.loads(proof)["render_id"] == self.rid
        assert proof in (self.row.core, self.row.binding)

    def identity(self, name, stack):
        for spec, identity in zip(self.row.facts["specs"], self.row.facts["artifact_sets"], strict=True):
            if spec["unet_name"] == name:
                assert spec["loras"] == stack
                return deepcopy(identity)
        pytest.fail("unrecognized synthetic checkpoint")

    def select(self, *, gpus):
        target = object()

        def prequote(core):
            assert core == self.row.core
            self.targets[gpus] = target
            self.sends.append(("prequote", gpus))
            self.fire("prequote")
            return NS(reply=self.receipts[gpus])

        def release(core, receipt):
            self.releases.append((gpus, target, core, deepcopy(receipt), self.handle.lock.depth))
            self.fire("release")
            return object()

        def parity(specs):
            assert specs == self.row.facts["specs"]
            self.sends.append(("parity", gpus))
            return NS(reply={"host": "local", "rank": gpus, "artifact_sets": deepcopy(self.row.facts["artifact_sets"])})

        return NS(dual_bake_prequote=NS(call_one=prequote), dual_bake_release=NS(call_one=release),
                  artifact_identity=NS(call_one=parity))

    def observe(self, owner, futures, watched, *, started, cutoff, current):
        assert owner is self.handle and not owner.lock.depth and not watched and current()
        assert started == self.now < cutoff and list(futures) == [0, 1]
        answers = {}
        for rank, future in futures.items():
            answers[rank] = quote_wait.Observation(0.0, reply=future.reply)
            if isinstance(futures, quote_wait.ReceiptFutures):
                futures.partial[rank] = quote_wait.Observation(0.0, reply=quote_wait._snapshot_receipt(future.reply))
                self.fire("partial")
        return answers

    def price(self, owner, question, *, deadline=None, **kwargs):
        assert owner is self.handle and not owner.lock.depth
        if deadline is not None:
            assert deadline == self.now + capacity_agreement.CAPACITY_QUOTE_DEADLINE_S
        self.prices.append(deepcopy(question))
        self.fire("price")

    def sample(self, payload, *, progress_port):
        h = self.handle
        assert h.lock.depth and progress_port is None
        future = object()
        self.samples.append((deepcopy(payload), future, set(getattr(h, "_cancel_admissions", ())),
                             dict(h.sample_leases)))
        self.fire("sample")
        return future

    def prepare(self, path, *, early=False, rid=None):
        request = deepcopy(self.row.request)
        if path == "ordinary":
            request = {_ID: rid or self.rid, "model": request["model"],
                       "_dgxm_artifact_preflight": {"generation": 3, "worker_index": None}}
        elif path == "fallback":
            self.receipts[0] = None
        elif path == "no_candidate":
            del request[_CANDIDATE]
            del request[IN_PLACE_BAKE_PROVEN]
        monitor = cancel_landing.Monitor(self.handle, request[_ID])
        if early:
            monitor()
        lease = mesh_setup.prepare_sample(self.handle, self.token)
        monitor.bind(lease)
        self.session.track(lease)
        self.leases.append(lease)
        return NS(request=request, lease=lease, monitor=monitor, stamp=monitor._cancel_request)

    def submit(self, job):
        with self.session.activate():
            result = mesh_setup.submit_sample(self.handle, job.request, None, self.token, job.lease)
        assert result is job.lease and result.future is self.samples[-1][1]
        assert result._registered and result._enqueue_started

    def clean(self):
        assert not self.handle.sample_leases and not self.handle.abandoned_sample_leases
        assert not getattr(self.handle, "_cancel_admissions", ())
        assert not any(owner.live() for owner in getattr(self.handle, "_dual_render_owners", ()))
        assert not self.handle.lock.depth

    def unsent(self, job):
        self.clean()
        assert not self.samples and not job.lease._registered and not job.lease._enqueue_started
        assert job.lease.future is None and job.stamp.generation is None
        assert not cancel_landing.landing(self.handle)


@pytest.fixture
def rig(monkeypatch):
    rig = _Rig(monkeypatch)
    try:
        yield rig
    finally:
        for lease in rig.leases:
            if lease.state == "active":
                lease.release()
        rig.session.close()


def _admitted(rig, job):
    payload, future, admissions, counts = rig.samples[-1]
    assert job.lease.future is future and counts == {3: 1}
    assert job.lease._cancel_request is job.stamp and payload[_ID] == job.stamp.render_id
    assert admissions == {job.stamp} == rig.handle._cancel_admissions
    assert job.stamp.generation == 3 and not job.stamp.retired


def _released(rig, ranks):
    assert rig.releases == [
        (rank, rig.targets[rank], rig.row.core, rig.row.receipts[rank], 0) for rank in ranks]


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("when", ["early", "prequote", "late"])
def test_only_the_outgoing_id_owns_the_attempt(rig, path, when):
    job = rig.prepare(path, early=when == "early")
    if when == "prequote":
        rig.hooks["prequote"] = job.monitor
    early = job.stamp.attempt
    rig.hooks["price"] = lambda: job.request.update({_ID: "b" * 32})
    rig.submit(job)
    if when == "late":
        assert not cancel_landing.landing(rig.handle)
        job.monitor()
    assert rig.cancels == [(rig.rid, 0)]
    assert job.stamp.attempt.sent
    if when == "early":
        assert job.stamp.attempt is early
    (price,) = rig.prices
    ((sample, _, _, _),) = rig.samples
    assert sample[_ID] == rig.rid != job.request[_ID]
    assert rig.sends == [(phase, rank) for phase in ("prequote", "parity") for rank in range(2)]
    assert price["in_place_bake_proven"] is (path == "sealed")
    if path == "sealed":
        assert price[BINDING] == sample[BINDING] == rig.row.binding
    else:
        assert BINDING not in price and BINDING not in sample and IN_PLACE_BAKE_PROVEN not in sample
    assert not rig.releases
    _admitted(rig, job)
    assert cancel_landing.landing(rig.handle)
    rig.now += cancel_landing.LANDING_S
    assert cancel_landing.landing(rig.handle)
    rig.now += 1
    assert not cancel_landing.landing(rig.handle) and cancel_landing.still_landing_text(rig.handle)
    job.lease.release()
    assert job.stamp.retired
    rig.clean()

@pytest.mark.parametrize("path", ["ordinary", "no_candidate"])
def test_without_a_prequote_the_same_monitor_must_be_admitted(rig, path):
    job = rig.prepare(path, early=True)
    assert not cancel_landing.landing(rig.handle)
    rig.submit(job)
    assert len(rig.prices) == len(rig.samples) == 1 and not rig.releases
    assert rig.sends == ([] if path == "ordinary" else [("parity", 0), ("parity", 1)])
    assert rig.cancels == [(rig.rid, 0)]
    _admitted(rig, job)
    assert cancel_landing.landing(rig.handle)
    job.lease.release()
    rig.clean()


@pytest.mark.parametrize("path", _PATHS)
def test_rejected_new_attempt_does_not_inherit_a_late_success(rig, path):
    job = rig.prepare(path)
    rig.submit(job)
    captured = []

    def reject():
        raise RuntimeError("cancel refused")

    def newer():
        captured.append(job.stamp.attempt)
        rig.hooks["broadcast"] = reject
        job.monitor()

    rig.hooks["broadcast"] = newer
    job.monitor()
    (old,) = captured
    assert old.sent and job.stamp.attempt is not old and not job.stamp.attempt.sent
    assert len(rig.warnings) == 1 and rig.cancels == [(rig.rid, 0)] * 2
    assert not cancel_landing.landing(rig.handle)
    assert len(rig.samples) == 1 and not rig.releases
    _admitted(rig, job)
    job.lease.release()
    rig.clean()


@pytest.mark.parametrize("path", _PATHS)
def test_same_id_cannot_issue_twice_or_transfer_its_reply(rig, path):
    first = rig.prepare(path)
    rig.submit(first)
    duplicate = rig.prepare(path)
    with pytest.raises(ArtifactBindingError, match="already in flight"):
        rig.submit(duplicate)
    assert not duplicate.lease._registered and not duplicate.lease._enqueue_started
    assert len(rig.samples) == len(rig.prices) == 1 and len(rig.sends) == 4
    assert rig.handle.sample_leases == {3: 1}
    second = rig.prepare("ordinary")

    def replace():
        first.lease.release()
        rig.submit(second)

    rig.hooks["broadcast"] = replace
    first.monitor()
    assert first.stamp.retired and first.stamp.attempt.sent
    _admitted(rig, second)
    assert second.stamp.attempt is None and not cancel_landing.landing(rig.handle)
    cancel_landing.cancel(rig.handle, rig.rid, first.lease)
    assert second.stamp.attempt is None
    second.monitor()
    assert cancel_landing.landing(rig.handle)
    assert rig.cancels == [(rig.rid, 0)] * 3
    assert len(rig.samples) == len(rig.prices) == 2 and not rig.releases
    second.lease.release()
    rig.clean()


@pytest.mark.parametrize("path", _PATHS)
def test_dual_cancellation_never_covers_the_ordinary_sibling(rig, path):
    sibling = rig.prepare("ordinary", rid="c" * 32)
    rig.submit(sibling)
    _admitted(rig, sibling)
    job = rig.prepare(path, early=True)
    rig.submit(job)
    assert rig.handle.sample_leases == {3: 2}
    assert sibling.stamp.attempt is None and not cancel_landing.landing(rig.handle)
    assert rig.samples[-1][2] == {sibling.stamp, job.stamp}
    sibling.monitor()
    assert cancel_landing.landing(rig.handle)
    job.lease.release()
    assert rig.handle._cancel_admissions == {sibling.stamp}
    assert rig.handle.sample_leases == {3: 1} and cancel_landing.landing(rig.handle)
    assert rig.cancels == [(rig.rid, 0), (sibling.stamp.render_id, 0)]
    assert len(rig.samples) == 2 and not rig.releases
    sibling.lease.release()
    rig.clean()


@pytest.mark.parametrize("path", _PATHS)
def test_veto_releases_only_first_validated_receipts(rig, path):
    job = rig.prepare(path, early=True)
    primary = ArtifactBindingError("pricing veto")

    def veto():
        rig.receipts[1]["nonce"] = "f" * 32
        raise primary

    def interrupted():
        raise CancelledError("release interrupted")

    rig.hooks.update(price=veto, release=interrupted)
    with pytest.raises(ArtifactBindingError) as caught:
        rig.submit(job)
    assert caught.value is primary
    assert rig.sends == [("prequote", 0), ("prequote", 1)] and len(rig.prices) == 1
    assert rig.cancels == [(rig.rid, 0)] and job.stamp.attempt.sent
    _released(rig, [0, 1] if path == "sealed" else [1])
    rig.unsent(job)


@pytest.mark.parametrize("path", _PATHS)
def test_expired_price_cannot_issue_or_spend_another_budget(rig, path):
    job = rig.prepare(path)
    start = rig.now

    def expire():
        job.monitor()
        rig.now += capacity_agreement.CAPACITY_QUOTE_DEADLINE_S

    rig.hooks["price"] = expire
    with pytest.raises(TimeoutError):
        rig.submit(job)
    assert job.stamp.attempt.started == start and job.stamp.attempt.sent
    assert rig.cancels == [(rig.rid, 0)] and len(rig.prices) == 1
    assert rig.sends == [("prequote", 0), ("prequote", 1)] and not rig.releases
    rig.unsent(job)


def test_prequote_interruption_preserves_the_first_snapshot(rig):
    job = rig.prepare("sealed")
    primary = CancelledError("peer interrupted")

    def interrupt():
        job.monitor()
        rig.receipts[0]["nonce"] = "e" * 32
        raise primary

    rig.hooks["partial"] = interrupt
    with pytest.raises(CancelledError) as caught:
        rig.submit(job)
    assert caught.value is primary and not rig.prices
    assert rig.cancels == [(rig.rid, 0)] and rig.sends == [("prequote", 0), ("prequote", 1)]
    _released(rig, [0])
    rig.unsent(job)


@pytest.mark.parametrize("path", _PATHS)
def test_lost_sample_return_never_proves_non_delivery(rig, path):
    job = rig.prepare(path, early=True)
    primary = CancelledError("possibly sent")

    def interrupt():
        raise primary

    rig.hooks["sample"] = interrupt
    with pytest.raises(CancelledError) as caught:
        rig.submit(job)
    assert caught.value is primary
    assert len(rig.samples) == len(rig.prices) == 1 and not rig.releases
    assert job.lease._enqueue_started and job.lease.future is None
    assert job.lease.state == "abandoned" and rig.handle.abandoned_sample_leases == {3: 1}
    assert not rig.handle.sample_leases and not getattr(rig.handle, "_cancel_admissions", ())
    assert not cancel_landing.landing(rig.handle) and rig.cancels == [(rig.rid, 0)]
    assert rig.samples[0][2] == {job.stamp} and job.stamp.retired


@pytest.mark.parametrize("path", _PATHS)
def test_registration_does_not_renew_expired_cancellation(rig, path):
    job = rig.prepare(path, early=True)
    old = job.stamp.attempt
    rig.now += cancel_landing.NAMED_S + 1
    rig.submit(job)
    assert old.sent and job.stamp.attempt is old
    assert not cancel_landing.landing(rig.handle)
    assert cancel_landing.still_landing_text(rig.handle) is None
    job.monitor()
    assert job.stamp.attempt is not old and job.stamp.attempt.started == rig.now
    assert rig.cancels == [(rig.rid, 0)] * 2 and len(rig.samples) == 1
    _admitted(rig, job)
    assert cancel_landing.landing(rig.handle)
    job.lease.release()
    rig.clean()


@pytest.mark.parametrize("path", _PATHS)
def test_prequote_callback_cannot_issue_the_same_render_again(rig, path):
    job = rig.prepare(path)
    duplicate = rig.prepare(path)
    rejected = []

    def reenter():
        with pytest.raises(ArtifactBindingError, match="already in flight") as caught:
            rig.submit(duplicate)
        rejected.append(caught.value)

    rig.hooks["prequote"] = reenter
    rig.submit(job)
    assert len(rejected) == len(rig.prices) == len(rig.samples) == 1
    assert not duplicate.lease._registered and duplicate.stamp.generation is None
    assert not duplicate.lease._enqueue_started and not rig.releases
    assert rig.sends == [(phase, rank) for phase in ("prequote", "parity") for rank in range(2)]
    _admitted(rig, job)
    job.lease.release()
    rig.clean()
