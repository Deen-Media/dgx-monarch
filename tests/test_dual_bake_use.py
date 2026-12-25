"""Worker-local ownership of a dual bake receipt, with synthetic open and rank boundaries."""
from __future__ import annotations

import ast
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch import accuracy_waiver, capacity_fit, dual_bake_binding, dual_bake_prequote
from dgx_monarch.actor import (
    capacity_quote,
    dual_bake_use,
    dual_open,
    in_place_fallback,
    partial_load_guard,
    rank_readiness,
    sample_fleet,
    sample_protocol,
    sampling,
    store_fsdp,
    worker_env,
    worker_io,
    worker_lifecycle,
)
from dgx_monarch.adapters import attention_capability
from dgx_monarch.capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from dgx_monarch.mesh_safety import ArtifactBindingError
from dual_bake_examples import example


def _price(s, measure):
    specs = [{**deepcopy(spec), "slot": slot} for slot, spec in
             zip(("cond", "uncond"), s.example.facts["specs"], strict=True)]
    question = {"specs": specs, "rescue_consent": None, "in_place_bake_proven": True,
                dual_bake_binding.BINDING: s.request[dual_bake_binding.BINDING]}
    return dual_bake_prequote.worker_quote(s.worker, question, measure)


def _rows(s, last="fits"):
    """Two readings from one synthetic host, charging the first load before the second."""
    size = 1 << 30
    room = capacity_fit.stock_required_bytes(size) + size - int(last == "refuse")
    slots = ("cond", "uncond")
    names = {slot: spec["unet_name"] for slot, spec in zip(slots, s.example.facts["specs"], strict=True)}
    rows = []
    for slot, verdict in zip(slots, ("fits", last), strict=True):
        if verdict == "no_claim":
            price = capacity_quote.RankPrice(verdict, "", slot=slot)
        elif s.resident:
            price = capacity_quote.RankPrice(verdict, "explicit_stock", slot=slot, would_load="reuse",
                                             holds_resident=dict.fromkeys(slots, "stock"), resident_names=names)
        else:
            fit = capacity_fit.StockFit(verdict == "fits", True, size, room)
            price = capacity_quote.RankPrice(verdict, "explicit_stock", slot=slot, would_load="fresh",
                                             priced=True, checkpoint_bytes=size, measured=fit.measured())
            room -= size
        rows.append(price.to_row())
    return {"host": "local", "rank": s.worker.rank, "world": s.worker.world, "setup": True, "quotes": rows}


@pytest.fixture
def receiver(monkeypatch):
    def make(*, rank=0, world=2, resident=False):
        e = example(world=world)
        expected = e.receipts[rank]
        active = e.context["active_context"]
        topology = deepcopy(active["resolved_topology"])
        env = {"setup_generation": 3, "rank": rank, "world": world, "topology": topology,
               "master_addr": "192.0.2.1", "master_port": 29500, "comfy_dir": "synthetic",
               "gpus_per_host": world, "local_gpu_index": rank}
        state = SimpleNamespace(now=0.0, events=[], versions=[int(resident)] * 2, available=True,
                                inside=None, hook=None, next_nonce=expected["nonce"])

        class Lock:
            held = False

            def __enter__(self):
                assert not self.held
                self.held = True

            def __exit__(self, *args):
                self.held = False

        lock = Lock()
        worker = SimpleNamespace(
            _setup_key=worker_env._setup_key(env, {}), _setup_generation=3, rank=rank,
            world=world, topology=topology, _setup_cleanup_failed=False,
            _active_worker_args=deepcopy(active["worker_args"]), store=SimpleNamespace(),
            _dual_bake=dual_bake_use.Pending(lock=lock, clock=lambda: state.now, nonce=lambda: state.next_nonce),
        )
        request = {**e.request, "kind": "ksampler", dual_bake_binding.BINDING: e.binding}
        del request["_dgxm_dual_bake_candidate"]
        quote = [{**deepcopy(spec), "slot": slot} for spec, slot in
                 zip(e.facts["specs"], ("cond", "uncond"), strict=True)]

        def capture(owner, *, specs, artifact_sets):
            assert owner is worker and not lock.held
            assert specs == e.facts["specs"] and artifact_sets == e.facts["artifact_sets"]
            state.events.append("capture")
            return tuple(state.versions) if state.available else None

        def identity(pair, *, core, receipt):
            assert core == e.core and len(pair) == 2 and not lock.held
            facts = expected.copy()
            del facts["local_identity"]
            assert receipt["nonce"] in (facts["nonce"], state.next_nonce)
            assert receipt == {**facts, "nonce": receipt["nonce"]}
            return expected["local_identity"]

        def check(owner, pair):
            assert owner is worker and not lock.held
            if state.hook is not None:
                hook, state.hook = state.hook, None
                hook()
            if tuple(state.versions) != tuple(pair):
                raise ArtifactBindingError("local evidence changed")

        @contextmanager
        def use(owner, pair):
            assert owner is worker and not lock.held
            live = list(pair)
            state.events.append("enter")

            @contextmanager
            def ensure(slot):
                check(owner, live)
                assert state.inside is None and not lock.held
                state.inside = slot
                state.events.append(("begin", slot))
                try:
                    yield
                    check(owner, live)
                    state.events.append(("end", slot))
                finally:
                    state.inside = None

            try:
                state.live = live
                yield SimpleNamespace(check=lambda: check(owner, live), ensure=ensure)
            finally:
                state.events.append("exit")

        def publish(slot):
            assert state.inside == slot
            index = ("cond", "uncond").index(slot)
            if not resident:
                state.versions[index] += 1
                state.live[index] += 1
            state.events.append(("reuse" if resident else "adopt", slot))

        monkeypatch.setattr(dual_open, "capture", capture)
        monkeypatch.setattr(dual_open, "local_identity", identity)
        monkeypatch.setattr(dual_open, "check", check)
        monkeypatch.setattr(dual_open, "use", use)
        state.worker, state.request, state.example, state.publish = worker, request, e, publish
        state.issue = lambda: dual_bake_use.prequote(worker, e.core)
        state.resident = resident
        state.validate = lambda: dual_bake_use.require_quote(worker, e.binding, quote)
        state.quote = lambda: _price(state, lambda *_: _rows(state))
        state.sample = lambda: dual_bake_use.sample(worker, request, deepcopy(e.facts["artifact_sets"]))
        return state

    return make


def _consume(state):
    with state.sample() as use:
        for slot in ("cond", "uncond"):
            with use.slot_load(slot):
                state.publish(slot)


def test_prequote_endpoint_delegates_once_without_constructing_an_actor():
    path = Path(sample_protocol.__file__).with_name("worker.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    actor, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GPUWorker"]
    method, = [node for node in actor.body if isinstance(node, ast.AsyncFunctionDef)
               and node.name == "dual_bake_prequote"]
    assert [ast.unparse(node) for node in method.decorator_list] == ["concurrent_endpoint"]
    assert [arg.arg for arg in method.args.args] == ["self", "core"]
    expected = ast.parse("return await dual_bake_use.prequote_off_loop(self, core)").body[0]
    assert ast.dump(method.body[-1]) == ast.dump(expected)
    assert sum(isinstance(node, ast.Call) for node in ast.walk(method)) == 1


def test_prequote_uses_the_bounded_reader(receiver, monkeypatch):
    s = receiver()
    calls = []

    async def read(owner, fn, worker, core, *, limit):
        assert owner is worker is s.worker and fn is dual_bake_use.prequote
        assert limit is worker_io.QUOTE
        calls.append(core)
        return fn(worker, core)

    monkeypatch.setattr(worker_io, "off_loop", read)
    call = dual_bake_use.prequote_off_loop(s.worker, s.example.core)
    with pytest.raises(StopIteration) as done:
        call.send(None)
    assert done.value.value == s.example.receipts[0]
    assert calls == [s.example.core] and s.events == ["capture"]


@pytest.mark.parametrize(("rank", "world"), [(0, 1), (0, 2), (1, 2)])
@pytest.mark.parametrize("resident", [False, True])
def test_quote_is_read_only_and_use_is_once(receiver, rank, world, resident):
    s = receiver(rank=rank, world=world, resident=resident)
    row = s.issue()
    assert row == s.example.receipts[rank]
    row["slots"].reverse()
    row["nonce"] = "e" * 32
    s.validate()
    s.validate()
    if world > 1:
        with pytest.raises(ArtifactBindingError):
            _consume(s)
        s.quote()
        s.validate()
    assert s.events == ["capture"]
    _consume(s)
    action = "reuse" if resident else "adopt"
    assert s.events == ["capture", "enter", ("begin", "cond"), (action, "cond"), ("end", "cond"),
                        ("begin", "uncond"), (action, "uncond"), ("end", "uncond"), "exit"]
    with pytest.raises(ArtifactBindingError):
        _consume(s)
    with pytest.raises(ArtifactBindingError):
        s.quote()
    assert s.events.count("enter") == 1


@pytest.mark.parametrize("change", ["generation", "rank", "policy", "topology", "setup", "teardown",
                                     "expiry", "resident", "replacement", "missing"])
def test_old_quote_never_supplies_a_new_use(receiver, change):
    s = receiver(resident=True)
    s.issue()
    s.validate()
    if change not in ("replacement", "missing", "expiry"):
        s.quote()
    if change == "generation":
        s.worker._setup_generation += 1
    elif change == "rank":
        s.worker.rank = False
    elif change == "policy":
        s.worker._active_worker_args["slab_weights"] = 0
    elif change == "topology":
        s.worker.topology["ring"] = True
    elif change == "setup":
        s.worker._setup_key = None
    elif change == "teardown":
        dual_bake_use.invalidate(s.worker)
    elif change == "expiry":
        s.now = 29.0
        s.quote()
        s.now = 30.0
    elif change == "resident":
        s.versions[1] += 1
    else:
        s.available = change != "missing"
        s.next_nonce = "f" * 32
        row = s.issue()
        if s.available:
            assert row["nonce"] == s.next_nonce
        else:
            assert row is None
    with pytest.raises(ArtifactBindingError):
        s.validate()
    with pytest.raises(ArtifactBindingError):
        s.quote()
    with pytest.raises(ArtifactBindingError):
        _consume(s)
    assert "enter" not in s.events


@pytest.mark.parametrize("field", [dual_bake_binding.BINDING, IN_PLACE_BAKE_PROVEN,
                                   "_dgxm_render_id", "_dgxm_artifact_sets", "sync_ulysses"])
def test_missing_authority_cannot_be_filled_from_pending_evidence(receiver, field):
    s = receiver()
    s.issue()
    s.quote()
    del s.request[field]
    with pytest.raises(ArtifactBindingError):
        _consume(s)
    assert "enter" not in s.events


@pytest.mark.parametrize("interrupted", [False, True])
def test_setup_teardown_retires_a_priced_receipt_before_cleanup(receiver, interrupted):
    s = receiver()
    s.issue()
    s.quote()
    worker = s.worker
    pending = worker._dual_bake
    calls = []

    def cleanup():
        assert pending.current is None and pending.changing == 1 and not pending.lock.held
        assert worker._setup_key is worker._setup_generation is None
        calls.append("cleanup")
        if interrupted:
            raise KeyboardInterrupt("during teardown")

    worker._teardown_parallel_state = cleanup
    if interrupted:
        with pytest.raises(KeyboardInterrupt, match="during teardown"):
            worker_env.teardown_existing_setup(worker)
    else:
        assert worker_env.teardown_existing_setup(worker)
    assert calls == ["cleanup"] and worker._setup_cleanup_failed is interrupted
    assert pending.changing == 0 and pending.current is pending.active is None
    with pytest.raises(ArtifactBindingError):
        s.validate()
    with pytest.raises(ArtifactBindingError):
        _consume(s)
    assert s.events == ["capture"]


def test_release_cannot_displace_an_active_consumer(receiver):
    s = receiver()
    receipt = s.issue()
    s.quote()
    with s.sample() as use:
        for slot in ("cond", "uncond"):
            with use.slot_load(slot):
                assert not dual_bake_use.release(s.worker, s.example.core, receipt)
                s.publish(slot)
    assert s.events.count("exit") == 1
    assert not dual_bake_use.release(s.worker, s.example.core, receipt)


def test_invalidation_during_quote_cannot_be_undone_by_late_success(receiver):
    s = receiver()
    s.issue()
    s.hook = lambda: dual_bake_use.invalidate(s.worker)
    with pytest.raises(ArtifactBindingError):
        s.quote()
    assert s.hook is None
    with pytest.raises(ArtifactBindingError):
        _consume(s)


@pytest.mark.parametrize("fault", ["cancel", "late", "replay", "other", "reversed", "incomplete"])
def test_no_transfer_or_early_release_of_consumed_pair(receiver, fault):
    s = receiver()
    s.issue()
    s.quote()
    error = sampling.RenderCancelledError if fault == "cancel" else ArtifactBindingError
    with pytest.raises(error):
        with s.sample() as use:
            if fault == "replay":
                _consume(s)
            if fault == "reversed":
                with use.slot_load("uncond"):
                    pytest.fail("second slot ran first")
            with use.slot_load("cond"):
                s.publish("cond")
                assert "exit" not in s.events
                if fault == "other":
                    s.versions[1] += 1
            if fault == "late":
                dual_bake_use.invalidate(s.worker)
                assert "exit" not in s.events
            if fault != "incomplete":
                with use.slot_load("uncond"):
                    if fault == "cancel":
                        raise sampling.RenderCancelledError("cancelled inside second load")
                    pytest.fail("a changed pair reached the second load")
    assert s.events.count("enter") == s.events.count("exit") == 1
    assert s.events[-1] == "exit" and s.inside is None
    with pytest.raises(ArtifactBindingError):
        _consume(s)


def test_late_invalidation_does_not_retire_the_next_receipt(receiver):
    s = receiver()
    s.issue()
    receipts = deepcopy(s.example.receipts)

    def replace():
        s.next_nonce = "c" * 32
        receipts[0] = s.issue()

    s.hook = replace
    with pytest.raises(ArtifactBindingError):
        s.validate()
    assert receipts[0]["nonce"] == "c" * 32
    s.request[dual_bake_binding.BINDING] = dual_bake_binding.seal(s.example.core, rank_receipts=receipts)
    s.quote()
    _consume(s)
    assert s.events.count("capture") == 2 and s.events.count("exit") == 1


@pytest.mark.parametrize("change", ["fleet", "unsealed", "wrong_render", "false_flag", "candidate"])
def test_no_entry_on_crossed_dispatch(receiver, change):
    s = receiver()
    s.issue()
    s.quote()
    if change == "fleet":
        s.request["_dgxm_fleet_job"] = True
    elif change == "unsealed":
        s.request[dual_bake_binding.BINDING] = s.example.core
    elif change == "wrong_render":
        s.request["_dgxm_render_id"] = "c" * 32
    elif change == "false_flag":
        s.request[IN_PLACE_BAKE_PROVEN] = False
    else:
        s.request["_dgxm_dual_bake_candidate"] = s.example.candidate
    with pytest.raises(ArtifactBindingError):
        _consume(s)
    assert s.events == ["capture"]


class _ReachedCompile(Exception):
    """No compiler, sampler or model is needed beyond the two local loads."""


def _dispatch(s, patch, *, fault=None, peer=1):
    guard = partial_load_guard
    worker = s.worker
    events = []
    sets = s.example.facts["artifact_sets"]

    def configure(*args, **kwargs):
        events.append("configure")
        if fault == "configure":
            s.versions[1] += 1

    def ensure(name, options, stack, *, slot, on_base_loaded, rescue_consent=None):
        index = ("cond", "uncond").index(slot)
        spec = s.example.facts["specs"][index]
        assert (name, options, stack) == (spec["unet_name"], spec["options"], spec["loras"])
        assert in_place_fallback.permitted() and s.inside == slot
        events.append(slot)
        if fault == "cancel" and index:
            raise sampling.RenderCancelledError("second load cancelled")
        s.publish(slot)
        resident = SimpleNamespace(artifact_identity=sets[index], family=None)
        setattr(worker.store, "uncond" if index else "current", resident)
        if fault == "after" and index:
            s.versions[0] += 1
        return SimpleNamespace(model=SimpleNamespace(diffusion_model=SimpleNamespace())), "hot"

    def reserve():
        if fault == "between":
            s.request["model"]["loras"][0]["strength"] = 0.125

    def ready(value):
        events.append((int(value),))
        return min(int(value), peer)

    def reduce(values):
        events.append(tuple(values))
        return values

    def stop(*args):
        events.append("compile")
        raise _ReachedCompile

    worker._attn = SimpleNamespace(configure=configure)
    worker._inject_for_topology = None
    worker._check_uma_reserve = reserve
    worker.store.ensure = ensure
    patch.setattr(guard, "_EXCHANGED", SimpleNamespace())
    patch.setattr(rank_readiness, "_NOTED", SimpleNamespace())
    patch.setattr(guard, "_distributed_world", lambda: worker.world)
    patch.setattr(guard, "_all_ranks_full", ready)
    patch.setattr(guard, "_all_ranks_min", reduce)
    patch.setattr(worker_env, "verify_sample_artifact_authorization", lambda w, r, fn: deepcopy(sets))
    patch.setattr(worker_env, "activate_accuracy_waivers", lambda request: None)
    patch.setattr(accuracy_waiver, "bind_model", lambda *a, **kw: None)
    patch.setattr(store_fsdp, "_assert_artifact_runnable", lambda args, kwargs: None)
    patch.setattr(store_fsdp, "_assert_comfy_managed_supported", lambda *a: None)
    patch.setattr(sample_protocol.context_windows_render, "stock_node", lambda: None)
    patch.setattr(attention_capability, "raise_if_unbuilt", lambda kernel, head_dim: None)
    patch.setattr(sample_protocol.worker_compile, "agree_on_compile", stop)
    if fault == "entry":
        s.versions[0] += 1
    s.dispatch = lambda cancel_event=None: sample_fleet.run_sample_in_fleet(
        worker, s.request, None, cancel_event, equalize_cond_lengths=None, model_sampling_render_clone=None,
        request_artifact_identity=None, run_ksampler=None, run_custom=None, latent_signature=None)
    return events


@pytest.mark.parametrize("fault", ["entry", "configure", "between", "after", "cancel", None])
def test_real_load_guard_aligns_both_ranks_without_slot_votes(receiver, monkeypatch, fault):
    from dgx_monarch.adapters import quant_scale_plan

    empty_plan = tuple(quant_scale_plan.encode_plan_words(quant_scale_plan.wrapped_plan()))
    cancel = fault == "cancel"
    verdict = partial_load_guard.CANCELLED if cancel else 0
    before = {
        "entry": [], "configure": ["configure"], "between": ["configure", "cond"],
    }
    loaded = ["configure", "cond", "uncond"]
    for rank in (1, 0):
        with monkeypatch.context() as patch:
            s = receiver(rank=rank)
            s.issue()
            s.quote()
            local = fault if rank else None
            events = _dispatch(s, patch, fault=local, peer=1 if rank or not fault else verdict)
            if not fault:
                error = _ReachedCompile
            elif cancel:
                error = sampling.RenderCancelledError
            else:
                error = ArtifactBindingError if rank else rank_readiness.PeerLoadFailureError
            with pytest.raises(error):
                s.dispatch()
            if fault:
                assert events == [*before.get(local, loaded), (verdict if rank else 1,)]
            else:
                assert events == [*loaded, (1,), empty_plan, "compile"]
            assert not in_place_fallback.permitted()
            assert s.events.count("exit") == s.events.count("enter")
            with pytest.raises(ArtifactBindingError):
                s.quote()


def test_direct_store_entry_cannot_spend_pending_authority(receiver, monkeypatch):
    s = receiver()
    s.issue()
    _dispatch(s, monkeypatch)
    spec = s.request["model"]
    with pytest.raises(ArtifactBindingError):
        store_fsdp.ensure(s.worker, spec["unet_name"], spec["options"], spec["loras"],
                          slot="cond", on_base_loaded=None, sample_request=s.request)
    s.quote()
    with pytest.raises(ArtifactBindingError):
        store_fsdp.ensure(s.worker, spec["unet_name"], spec["options"], spec["loras"],
                          slot="cond", on_base_loaded=None, sample_request=s.request)
    assert s.events == ["capture"] and not in_place_fallback.permitted()


def test_classic_request_never_opens_a_dual_use(receiver):
    s = receiver()
    del s.request[dual_bake_binding.BINDING]
    del s.request[IN_PLACE_BAKE_PROVEN]
    with s.sample() as use:
        for slot in ("cond", "uncond"):
            with use.slot_load(slot), in_place_fallback.permission(s.request):
                assert not in_place_fallback.permitted()
    assert not s.events


@pytest.mark.parametrize("stage", ["reserve", "load", "change"])
def test_interrupt_after_unlock_does_not_strand_the_worker(receiver, monkeypatch, stage):
    s = receiver()
    state = s.worker._dual_bake
    if stage != "reserve":
        s.issue()
        s.quote()
    events = _dispatch(s, monkeypatch)
    original = type(state.lock).__exit__
    stopped = []

    def release(lock, *args):
        original(lock, *args)
        published = {"reserve": state.current is not None, "load": state.active is not None,
                     "change": state.changing > 0}
        if not stopped and published[stage]:
            stopped.append(stage)
            raise KeyboardInterrupt("after publication")

    monkeypatch.setattr(type(state.lock), "__exit__", release)
    with pytest.raises(KeyboardInterrupt, match="after publication"):
        if stage == "reserve":
            s.issue()
        elif stage == "load":
            s.dispatch()
        else:
            with worker_lifecycle._changing(s.worker):
                pytest.fail("interrupted setup reached its body")
    assert stopped == [stage] and not state.lock.held
    assert events == ([(0,)] if stage == "load" else [])
    assert state.active is state.current is None and state.changing == 0
    assert s.inside is None and not in_place_fallback.permitted()
    s.next_nonce = "b" * 32
    assert s.issue()["nonce"] == s.next_nonce
