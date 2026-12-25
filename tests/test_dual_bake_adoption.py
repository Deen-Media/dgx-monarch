"""Worker adoption under delayed reads, crossed requests and local load failures."""
from __future__ import annotations

from asyncio import CancelledError
from contextvars import copy_context
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dgx_monarch import adoption_evidence, dual_bake_binding, dual_bake_prequote, gate_runtime
from dgx_monarch.actor import (
    backup_agreement,
    cancellation,
    comfy_bridge,
    comfy_ephemeral,
    dual_bake_use,
    dual_open,
    in_place_fallback,
    partial_load_guard,
    rank_readiness,
    sample_fleet,
    sampling,
    store_fsdp,
    worker_authorization,
    worker_compile,
    worker_env,
    worker_io,
    worker_lifecycle,
)
from dgx_monarch.adapters import cfg_dispatch, cfg_pad_rows
from dgx_monarch.capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from dgx_monarch.mesh_safety import ArtifactBindingError
from test_dual_bake_use import _consume, _dispatch, _price, _ReachedCompile, _rows
from test_dual_bake_use import receiver as receiver


@pytest.mark.parametrize("error", [TimeoutError, CancelledError])
def test_abandoned_reader_cannot_replace_the_next_round(receiver, monkeypatch, error):
    s = receiver()
    callbacks = []

    async def delay(owner, fn, worker, core, *, limit):
        assert owner is worker is s.worker and limit is worker_io.QUOTE
        context = copy_context()
        callbacks.append(lambda: context.run(fn, worker, core))
        raise error("prequote abandoned")

    monkeypatch.setattr(worker_io, "off_loop", delay)
    call = dual_bake_use.prequote_off_loop(s.worker, s.example.core)
    with pytest.raises(error, match="prequote abandoned"):
        call.send(None)
    s.next_nonce = "c" * 32
    receipts = deepcopy(s.example.receipts)
    receipts[0] = s.issue()
    assert receipts[0]["nonce"] == s.next_nonce
    s.request[dual_bake_binding.BINDING] = dual_bake_binding.seal(s.example.core, rank_receipts=receipts)
    late, = callbacks
    with pytest.raises(ArtifactBindingError):
        late()
    assert s.events == ["capture"]
    s.quote()
    _consume(s)


@pytest.mark.parametrize("reason", ["expired", "cancelled"])
def test_inflight_read_cannot_publish_after_expiry_or_cancel(receiver, monkeypatch, reason):
    s = receiver()
    capture = dual_open.capture

    def during(worker, *, specs, artifact_sets):
        pair = capture(worker, specs=specs, artifact_sets=artifact_sets)
        if reason == "expired":
            s.now = 30.0
        else:
            dual_bake_use.invalidate(worker, render_id=s.request["_dgxm_render_id"])
        return pair

    monkeypatch.setattr(dual_open, "capture", during)
    with pytest.raises(ArtifactBindingError):
        s.issue()
    assert s.events == ["capture"]
    with pytest.raises(ArtifactBindingError):
        s.quote()


def _strip(request):
    del request[dual_bake_binding.BINDING]
    del request[IN_PLACE_BAKE_PROVEN]


def test_classic_after_incomplete_round_discards_the_unused_receipt(receiver):
    s = receiver()
    s.issue()
    original = deepcopy(s.request)
    _strip(s.request)
    with s.sample() as use:
        for slot in ("cond", "uncond"):
            with use.slot_load(slot), in_place_fallback.permission(s.request):
                assert not in_place_fallback.permitted()
    s.request.update(original)
    with pytest.raises(ArtifactBindingError):
        s.validate()
    with pytest.raises(ArtifactBindingError):
        _consume(s)
    assert s.events == ["capture"]


@pytest.mark.parametrize("change", ["slot", "name", "options", "strength", "request"])
def test_store_projection_is_checked_inside_the_claimed_slot(receiver, monkeypatch, change):
    s = receiver()
    s.issue()
    s.quote()
    _dispatch(s, monkeypatch)
    s.worker.store.ensure = lambda *a, **kw: pytest.fail("an unbound projection reached the store")
    spec = deepcopy(s.request["model"])
    request = s.request
    slot = "cond"
    if change == "slot":
        slot = "uncond"
    elif change == "name":
        spec["unet_name"] = s.request["uncond_model"]["unet_name"]
    elif change == "options":
        spec["options"] = {}
    elif change == "strength":
        spec["loras"][0]["strength"] += 1e-8
    else:
        request = deepcopy(request)
    with pytest.raises(ArtifactBindingError), s.sample() as use, use.slot_load("cond"):
        store_fsdp.ensure(s.worker, spec["unet_name"], spec["options"], spec["loras"],
                          slot=slot, on_base_loaded=None, sample_request=request)
    assert s.events == ["capture", "enter", ("begin", "cond"), "exit"]
    assert not in_place_fallback.permitted()


def test_old_scope_stays_revoked_through_interrupted_unwind(receiver):
    s = receiver()
    s.issue()
    s.quote()
    with pytest.raises(KeyboardInterrupt, match="retiring"):
        with s.sample() as use, use.slot_load("cond"):
            s.publish("cond")
            dual_bake_use.invalidate(s.worker)
            assert s.events[-1] == ("adopt", "cond")
            with pytest.raises(ArtifactBindingError):
                use.check()
            raise KeyboardInterrupt("retiring")
    assert s.events[-1] == "exit" and s.inside is None
    with pytest.raises(ArtifactBindingError):
        _consume(s)
    s.next_nonce = "b" * 32
    rows = deepcopy(s.example.receipts)
    rows[0] = s.issue()
    s.request[dual_bake_binding.BINDING] = dual_bake_binding.seal(s.example.core, rank_receipts=rows)
    with pytest.raises(ArtifactBindingError):
        use.check()
    s.quote()
    _consume(s)
    assert s.events.count("exit") == 2


class _AfterPreparation(Exception):
    """Stop after the last readiness check, without running a model."""


def _through_preparation(s, patch, events, rank, compile_agreement):
    worker = s.worker
    sets = s.example.facts["artifact_sets"]

    def identity(name, stack):
        index = len(events)
        spec = s.example.facts["specs"][index]
        assert (name, stack) == (spec["unet_name"], spec["loras"])
        events.append(("identity", index))
        return deepcopy(sets[index])

    def evidence(owner, request, artifacts, *, resolver, identity_fn):
        assert owner is worker and request is s.request and artifacts == sets
        assert identity_fn is identity and s.events[-1] == "exit"
        events.append("evidence")
        return None

    def sample(primary, request, progress_port, **kwargs):
        assert not in_place_fallback.permitted()
        assert request is s.request
        events.append("prepare")
        guard = partial_load_guard.make_prepare_sampling_guard(whole_model=True)
        guard(lambda *args: (primary.model,), primary, (1,), {})
        raise _AfterPreparation

    patch.setattr(worker_env, "verify_sample_artifact_authorization",
                  worker_authorization.verify_sample_artifact_authorization)
    patch.setattr(gate_runtime, "runtime_build_identity", lambda: {})
    patch.setattr(worker_compile, "agree_on_compile", compile_agreement)
    patch.setattr(worker_compile, "os", SimpleNamespace(environ={"DGXM_COMPILE_DIT": "1"}))
    patch.setattr(adoption_evidence, "build_worker_evidence", evidence)
    patch.setattr(cfg_dispatch, "record_cfg_pair_lengths", lambda lengths: None)
    patch.setattr(cfg_pad_rows, "record_render", lambda family: None)
    patch.setattr(comfy_bridge, "gpu_load_seconds_reset", lambda: 0)
    patch.setattr(comfy_ephemeral, "release_ephemeral_models", lambda: events.append("released"))
    patch.setattr(sampling, "_dp_info", lambda: (0, 1))
    patch.setattr(partial_load_guard, "_rank", lambda: rank)
    vote = backup_agreement.Vote(rank=rank)
    patch.setattr(backup_agreement, "vote", lambda *args: vote)
    s.request[adoption_evidence.CONTEXT_REQUEST_KEY] = {
        "schema": adoption_evidence.CONTEXT_SCHEMA,
        "prompt_id": "123e4567-e89b-12d3-a456-426614174000",
        "capsule_sha256": "a" * 64, "pre_attestation_sha256": "b" * 64, "leg_nonce": "c" * 64,
    }
    from dgx_monarch.adapters import quant_scale_plan

    empty_plan = tuple(quant_scale_plan.encode_plan_words(quant_scale_plan.wrapped_plan()))
    with pytest.raises(_AfterPreparation):
        sample_fleet.run_sample_in_fleet(
            worker, s.request, None, None, equalize_cond_lengths=None,
            model_sampling_render_clone=lambda patcher, wire: patcher,
            request_artifact_identity=identity, run_ksampler=sample, run_custom=None, latent_signature=None)
    assert events == [("identity", 0), ("identity", 1), "configure", "cond", "uncond",
                      (1,), empty_plan, (1,), "evidence", (1,), "prepare", (1, *vote.elements), "released"]


def test_both_loads_finish_before_the_original_collective_sequence(receiver, monkeypatch):
    for rank in (0, 1):
        with monkeypatch.context() as patch:
            s = receiver(rank=rank, resident=bool(rank))
            s.issue()
            s.quote()
            compile_agreement = worker_compile.agree_on_compile
            events = _dispatch(s, patch)
            _through_preparation(s, patch, events, rank, compile_agreement)
            assert s.events.count("enter") == s.events.count("exit") == 1
            with pytest.raises(ArtifactBindingError):
                s.quote()


@pytest.mark.parametrize("change", ["strip", "interrupt", "cancel"])
def test_each_local_stop_meets_the_peers_readiness_once(receiver, monkeypatch, change):
    verdict = partial_load_guard.CANCELLED if change == "cancel" else 0
    for rank in (1, 0):
        with monkeypatch.context() as patch:
            s = receiver(rank=rank)
            s.issue()
            s.quote()
            events = _dispatch(s, patch, peer=1 if rank else verdict)
            if not rank:
                error = sampling.RenderCancelledError if change == "cancel" else rank_readiness.PeerLoadFailureError
                expected = ["configure", "cond", "uncond", (1,)]
            elif change == "strip":
                _strip(s.request)
                error = ArtifactBindingError
                expected = [(0,)]
            else:
                error = KeyboardInterrupt if change == "interrupt" else sampling.RenderCancelledError

                def stop(owner=s, cause=error):
                    dual_bake_use.invalidate(owner.worker, render_id=owner.request["_dgxm_render_id"])
                    raise cause("stopped between loads")

                s.worker._check_uma_reserve = stop
                expected = ["configure", "cond", (verdict,)]
            with pytest.raises(error):
                s.dispatch()
            assert events == expected
            assert not in_place_fallback.permitted() and s.inside is None
            assert s.events.count("enter") == s.events.count("exit")


@pytest.mark.parametrize("cancel", [True, False])
def test_open_guard_rechecks_the_sample_window_before_effect(receiver, cancel):
    s = receiver()
    s.issue()
    s.quote()
    flag = SimpleNamespace(cancelled=False)
    flag.is_set = lambda: flag.cancelled
    failure = sampling.RenderCancelledError if cancel else ArtifactBindingError
    with pytest.raises(failure):
        with dual_bake_use.sample(s.worker, s.request, s.example.facts["artifact_sets"], cancel_event=flag) as use:
            with use.slot_load("cond"):
                # The admission deadline cannot expire an already owned load.
                s.now = 45.0
                use.scope.guard()
                if cancel:
                    flag.cancelled = True
                else:
                    s.request["uncond_model"]["loras"][1]["strength"] += 1e-8
                use.scope.guard()
                pytest.fail("a stale load reached its first weight write")
    assert s.events == ["capture", "enter", ("begin", "cond"), "exit"]
    with pytest.raises(ArtifactBindingError):
        s.quote()


class _Flag:
    raised = False

    def set(self):
        self.raised = True

    def is_set(self):
        return self.raised


class _Queue:
    held = False

    async def __aenter__(self):
        assert not self.held
        self.held = True

    async def __aexit__(self, *args):
        self.held = False


def _endpoint(method, *args):
    body = method._method
    call = getattr(body, "__wrapped__", body)(*args)
    with pytest.raises(StopIteration) as result:
        call.send(None)
    return result.value.value


def _registered(s, patch):
    """Run the real endpoint bodies synchronously, with no actor or executor."""
    events = _dispatch(s, patch)
    worker = s.worker
    mixin = cancellation.CancellableSampleMixin
    patch.setattr(cancellation, "threading", SimpleNamespace(Event=_Flag))
    patch.setattr(cancellation, "socket", SimpleNamespace(gethostname=lambda: "local"))
    worker._gpu_lock = _Queue()
    worker._cancel_lock = type(worker._dual_bake.lock)()
    worker._active_cancel = None
    worker._pending_cancels = {}
    worker._sample_impl = s.dispatch

    async def execute(fn, request, port, event):
        assert fn is s.dispatch and request is s.request and port is None
        assert worker._active_cancel == (request["_dgxm_render_id"], event)
        assert worker._gpu_lock.held and not worker._cancel_lock.held
        return fn(event)

    worker._on_gpu = execute
    s.send = lambda: _endpoint(mixin.sample, worker, s.request)
    s.cancel = lambda key: _endpoint(mixin.cancel_sample, worker, key)
    return events


@pytest.mark.parametrize("stage", ["queued", "event", "validation", "registration"])
@pytest.mark.parametrize("successor", [False, True])
def test_failure_before_registration_retires_only_its_receipt(receiver, monkeypatch, stage, successor):
    s = receiver()
    events = _registered(s, monkeypatch)
    worker = s.worker
    receipt = s.issue()
    s.quote()
    request = deepcopy(s.request)
    if successor:
        assert dual_bake_use.release(worker, s.example.core, receipt)
        rows = deepcopy(s.example.receipts)
        s.next_nonce = "f" * 32
        rows[0] = s.issue()
        s.request[dual_bake_binding.BINDING] = dual_bake_binding.seal(s.example.core, rank_receipts=rows)
        s.quote()
        assert not dual_bake_use.release(worker, s.example.core, receipt)
    owner = worker._dual_bake.current
    assert owner is not None and owner.quoted
    installed = ("d" * 32, _Flag())
    worker._active_cancel = installed
    worker._pending_cancels[installed[0]] = None

    async def blocked(queue):
        assert not queue.held
        raise CancelledError("waiting for queue")

    def interrupt():
        assert worker._gpu_lock.held
        raise KeyboardInterrupt("creating event")

    async def unexpected(*args):
        pytest.fail("failed registration dispatched a sample")

    worker._on_gpu = unexpected
    if stage == "registration":
        class InterruptedLock(type(worker._cancel_lock)):
            stopped = False

            def __enter__(self):
                if not self.stopped:
                    self.stopped = True
                    raise KeyboardInterrupt("entering registration")
                return super().__enter__()

        worker._cancel_lock = InterruptedLock()
        error, message = KeyboardInterrupt, "entering registration"
    elif stage == "event":
        monkeypatch.setattr(cancellation.threading, "Event", interrupt)
        error, message = KeyboardInterrupt, "creating event"
    else:
        monkeypatch.setattr(_Queue, "__aenter__", blocked)
        error, message = CancelledError, "waiting for queue"
        if stage == "validation":
            request["model"]["options"]["weight_dtype"] = "bad"
            error, message = ValueError, "unsupported weight_dtype"
    with pytest.raises(error, match=message):
        _endpoint(cancellation.CancellableSampleMixin.sample, worker, request)
    assert not events and not worker._gpu_lock.held and not worker._cancel_lock.held
    assert worker._active_cancel is installed and not installed[1].is_set()
    assert worker._pending_cancels == {installed[0]: None}
    if successor:
        assert worker._dual_bake.current is owner
        _consume(s)
        assert s.events.count("exit") == 1
    else:
        assert worker._dual_bake.current is None
        with pytest.raises(ArtifactBindingError):
            s.validate()


def test_interrupted_registration_retires_the_exact_event_and_receipt(receiver, monkeypatch):
    s = receiver()
    events = _registered(s, monkeypatch)
    s.issue()
    s.quote()
    lock = s.worker._cancel_lock
    release = type(lock).__exit__
    seen = []

    def interrupt(owner, *args):
        release(owner, *args)
        if owner is lock and s.worker._active_cancel is not None and not seen:
            seen.append(s.worker._active_cancel)
            raise KeyboardInterrupt("registered")

    monkeypatch.setattr(type(lock), "__exit__", interrupt)
    with pytest.raises(KeyboardInterrupt, match="registered"):
        s.send()
    assert len(seen) == 1 and not lock.held and not s.worker._gpu_lock.held
    assert s.worker._active_cancel is None and not s.worker._pending_cancels
    assert not events and s.worker._dual_bake.current is None
    with pytest.raises(ArtifactBindingError):
        s.quote()


def test_validation_alone_cannot_reach_registered_load(receiver, monkeypatch):
    s = receiver()
    events = _registered(s, monkeypatch)
    s.issue()
    s.validate()
    with pytest.raises(ArtifactBindingError):
        s.send()
    assert events == [(0,)] and s.worker._active_cancel is None
    assert s.events == ["capture"] and not in_place_fallback.permitted()


@pytest.mark.parametrize("fault", ["measuring", "raised", "signal", "refuse", "no_claim", "projection"])
def test_unfinished_or_refused_measurement_cannot_reach_registered_load(receiver, monkeypatch, fault):
    s = receiver()
    events = _registered(s, monkeypatch)
    s.issue()
    calls = []

    def refuse_load():
        with pytest.raises(ArtifactBindingError):
            s.send()
        assert events == [(0,)] and s.worker._active_cancel is None
        assert s.events == ["capture"] and not in_place_fallback.permitted()

    def measure(worker, question):
        assert worker is s.worker
        calls.append(fault)
        if fault == "measuring":
            refuse_load()
            raise LookupError("price abandoned")
        if fault == "raised":
            raise LookupError("price abandoned")
        if fault == "signal":
            raise KeyboardInterrupt("measurement interrupted")
        if fault == "projection":
            question["specs"][1]["loras"][0]["strength"] += 1e-8
            return _rows(s)
        return _rows(s, fault)

    if fault == "refuse":
        assert _price(s, measure)["quotes"][1]["verdict"] == "refuse"
    else:
        error = {"raised": LookupError, "measuring": LookupError, "signal": KeyboardInterrupt}
        with pytest.raises(error.get(fault, ArtifactBindingError)):
            _price(s, measure)
    assert calls == [fault]
    if fault != "measuring":
        refuse_load()


@pytest.mark.parametrize("change", ["peer", "setup", "expired", "queued", "between", "other", "success"])
def test_queued_dispatch_stays_bound_through_both_loads(receiver, monkeypatch, change):
    s = receiver()
    events = _registered(s, monkeypatch)
    s.issue()
    result = s.quote()
    assert result[dual_bake_prequote.ECHO] == dual_bake_prequote.echo(s.request)
    key = s.request["_dgxm_render_id"]
    if change == "peer":
        rows = deepcopy(s.example.receipts)
        rows[1]["nonce"] = "f" * 32
        s.request[dual_bake_binding.BINDING] = dual_bake_binding.seal(s.example.core, rank_receipts=rows)
    elif change == "setup":
        with worker_lifecycle._changing(s.worker):
            with pytest.raises(ArtifactBindingError):
                s.issue()
    elif change == "expired":
        s.now = 30.0
    elif change == "queued":
        s.cancel(key)
    elif change == "between":
        s.worker._check_uma_reserve = lambda: s.cancel(key)
    elif change == "other":
        s.cancel("d" * 32)

    from dgx_monarch.adapters import quant_scale_plan

    empty_plan = tuple(quant_scale_plan.encode_plan_words(quant_scale_plan.wrapped_plan()))
    if change in ("other", "success"):
        with pytest.raises(_ReachedCompile):
            s.send()
        assert events == ["configure", "cond", "uncond", (1,), empty_plan, "compile"]
        assert [item for item in s.events if isinstance(item, tuple) and item[0] == "adopt"] == [
            ("adopt", "cond"), ("adopt", "uncond")]
    elif change in ("queued", "between"):
        with pytest.raises(sampling.RenderCancelledError):
            s.send()
        loaded = ["configure", "cond"] if change == "between" else []
        assert events == [*loaded, (partial_load_guard.CANCELLED,)]
    else:
        with pytest.raises(ArtifactBindingError):
            s.send()
        assert events == [(0,)]
    assert s.worker._active_cancel is None and key not in s.worker._pending_cancels
    assert not s.worker._gpu_lock.held and not in_place_fallback.permitted()
    assert s.inside is None and s.events.count("enter") == s.events.count("exit")


def test_never_priced_classic_request_uses_both_slots_without_permission(receiver, monkeypatch):
    s = receiver()
    events = _registered(s, monkeypatch)
    _strip(s.request)
    sets = s.example.facts["artifact_sets"]

    def ensure(name, options, stack, *, slot, **kwargs):
        assert not in_place_fallback.permitted() and s.inside is None
        events.append(slot)
        index = ("cond", "uncond").index(slot)
        resident = SimpleNamespace(artifact_identity=sets[index], family=None)
        setattr(s.worker.store, "uncond" if index else "current", resident)
        return SimpleNamespace(model=SimpleNamespace(diffusion_model=SimpleNamespace())), "ordinary"

    from dgx_monarch.adapters import quant_scale_plan

    empty_plan = tuple(quant_scale_plan.encode_plan_words(quant_scale_plan.wrapped_plan()))
    s.worker.store.ensure = ensure
    with pytest.raises(_ReachedCompile):
        s.send()
    assert events == ["configure", "cond", "uncond", (1,), empty_plan, "compile"]
    assert not s.events and s.worker._active_cancel is None


def test_unsent_release_cannot_revoke_a_distinct_successor(receiver, monkeypatch):
    s = receiver()
    events = _registered(s, monkeypatch)
    s.issue()
    s.quote()
    old = s.request["_dgxm_render_id"]
    dual_bake_use.invalidate(s.worker, render_id=old)
    s.request["_dgxm_render_id"] = key = "c" * 32
    s.example.core = dual_bake_binding.core(s.example.candidate, **{**s.example.facts, "render_id": key})
    for row in s.example.receipts:
        row["render_id"] = key
    s.next_nonce = "d" * 32
    rows = [s.issue(), s.example.receipts[1]]
    s.request[dual_bake_binding.BINDING] = dual_bake_binding.seal(s.example.core, rank_receipts=rows)
    s.quote()
    from dgx_monarch.adapters import quant_scale_plan

    empty_plan = tuple(quant_scale_plan.encode_plan_words(quant_scale_plan.wrapped_plan()))
    dual_bake_use.invalidate(s.worker, render_id=old)
    with pytest.raises(_ReachedCompile):
        s.send()
    assert events == ["configure", "cond", "uncond", (1,), empty_plan, "compile"]
