"""Exercise the collective driver from setup capture through lease publication."""

import re
from asyncio import CancelledError
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from dgx_monarch import (
    capacity_agreement,
    capacity_quote_errors,
    consent_observe,
    dual_bake_prequote,
    dual_bake_wait,
    mesh_helpers,
    mesh_rpc,
    mesh_runtime,
    mesh_setup,
    quote_wait,
)
from dgx_monarch.actor import capacity_quote, model_store
from dgx_monarch.capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from dgx_monarch.capacity_quote_errors import FleetQuoteUnavailableError
from dgx_monarch.dual_bake_binding import BINDING
from dgx_monarch.mesh_safety import ArtifactBindingError
from dgx_monarch.nodes import old_model_clear
from dgx_monarch.nodes.dual_bake_candidate import CANDIDATE
from dual_bake_examples import example

START = 100.0
END = START + capacity_agreement.CAPACITY_QUOTE_DEADLINE_S
STALE = (mesh_setup.SetupVerdictError, mesh_setup.StaleSetupGenerationError, ArtifactBindingError)


class _Lock:
    """Record acquisition bounds and allow a change while acquisition is pending."""

    def __init__(self, clock):
        self.clock = clock
        self.depth = 0
        self.before = None
        self.bounds = []

    def acquire(self, *, timeout):
        self.bounds.append((self.clock.now, timeout))
        self.__enter__()
        return True

    def release(self):
        self.depth -= 1
        assert self.depth >= 0

    def locked(self):  # threading.Condition takes this from its lock since 3.14
        return self.depth > 0

    def __enter__(self):
        if self.before:
            run, self.before = self.before, None
            run()
        self.depth += 1
        return self

    def __exit__(self, *_):
        self.release()


def _virtual_readers(patch, clock, reverse):
    """Run pending readers in the chosen order. No native calls, threads or sleeps."""
    pool = quote_wait._Readers(4)

    def pause(batch, seconds):
        assert 0 < seconds <= END - clock.now
        slots = list(pool.jobs)
        if reverse:
            slots.reverse()
        for slot in slots:
            if pool.jobs[slot] is not None:
                pool._run(slot)
                return
        clock.now += seconds

    patch.setattr(pool, "_start", object)
    patch.setattr(mesh_runtime, "run_blocking_off_loop", lambda fn, *_: fn())
    patch.setattr(quote_wait, "_READERS", pool)
    patch.setattr(quote_wait._Batch, "_pause", pause)
    for module in (mesh_setup, mesh_rpc, dual_bake_wait, capacity_agreement, quote_wait):
        patch.setattr(module, "time", clock, raising=False)
    patch.setattr(dual_bake_prequote, "monotonic", clock.monotonic)


def _case(patch, world=2, *, cached=False, reverse=True):
    row = example(world=world)
    clock = NS(now=START)
    clock.monotonic = lambda: clock.now
    _virtual_readers(patch, clock, reverse)
    lock = _Lock(clock)
    active = row.context["active_context"]
    topo = NS(**active["resolved_topology"], world=world)
    handle = NS(world=world, gpus_per_host=world, n_hosts=1, config=None, lock=lock, topology=topo,
                active_worker_args=deepcopy(active["worker_args"]), setup_generation=3,
                setup_key=tuple(row.context["setup_key"]), worker_args_key=tuple(map(tuple, row.context["worker_args_key"])),
                defunct=False, setup_cleanup_state=None, sample_leases={}, abandoned_sample_leases={},
                worker_capabilities=[{"rank": i, "world": world, "host": "local"} for i in range(world)])
    request = row.request
    if cached:
        request["_dgxm_artifact_preflight"] = {"generation": 3, "worker_index": None}
    with lock:
        token = mesh_setup.current_setup_token(handle)
    state = NS(row=row, clock=clock, request=request, token=token, handle=handle, lock=lock, events=[],
               sent=[], reads=[], receipts=deepcopy(row.receipts), io=[], fail_at=None, expire_at=None,
               targets={}, releases=[], release_reads=[], on_release=None, on_lookup=None,
               mutation=None, failures=[], prices=[], samples=[], checks=[], endpoint_result=object())
    state.parity = [{"host": "local", "rank": i, "artifact_sets": deepcopy(row.facts["artifact_sets"])}
                    for i in range(world)]

    def boundary(name):
        state.events.append(name)
        if state.fail_at == name:
            raise state.error
        clock.now += 0.125
        if state.expire_at == name:
            clock.now = END
        if state.mutation and state.mutation[0] == name:
            state.mutation[1]()

    def sender(rank, phase, payload):
        assert not lock.depth
        assert clock.now < END
        assert payload == (row.core if phase == "receipt" else row.facts["specs"])
        state.sent.append((phase, rank))
        boundary(f"{phase}-send-{rank}")

        def get(*, timeout):
            state.reads.append((phase, rank, clock.now, timeout, lock.depth))
            boundary(f"{phase}-read-{rank}")
            return deepcopy((state.receipts if phase == "receipt" else state.parity)[rank])

        return NS(get=get)

    def select(*, gpus):
        assert type(gpus) is int and 0 <= gpus < world
        target = object()  # Even a second slice of the same rank has a distinct identity.

        def prequote(core):
            state.targets[gpus] = target
            return sender(gpus, "receipt", core)

        def release(core, receipt):
            # Production preserves the original exception on cleanup failure.
            # Record first, then let the test assert outside that boundary.
            state.releases.append((gpus, target, core, deepcopy(receipt), clock.now, lock.depth))
            if state.on_release is not None:
                state.on_release(gpus)
            return NS(get=lambda *a, **kw: state.release_reads.append(gpus))

        class Release:
            @property
            def call_one(self):
                if state.on_lookup is not None:
                    state.on_lookup(gpus)
                return release

        return NS(dual_bake_prequote=NS(call_one=prequote), dual_bake_release=Release(),
                  artifact_identity=NS(call_one=lambda specs: sender(gpus, "parity", specs)))

    def sample(payload, *, progress_port):
        state.samples.append(deepcopy(payload))
        assert progress_port is None and lock.depth and clock.now < END
        assert handle.sample_leases == {3: 1}
        boundary("sample")
        return state.endpoint_result

    handle.workers = NS(slice=select, extent=NS(labels=["gpus"]), sample=NS(call=sample))

    def identity(name, stack):
        assert not lock.depth and clock.now < END
        index = [spec["unet_name"] for spec in row.facts["specs"]].index(name)
        assert stack == row.facts["specs"][index]["loras"]
        state.io.append(index)
        boundary(f"identity-{index}")
        return deepcopy(row.facts["artifact_sets"][index])

    def evidence(owner, payload, proof):
        assert owner is handle and not lock.depth and clock.now < END
        assert proof in (row.core, row.binding)
        state.checks.append(proof)
        boundary("evidence")
        if state.veto and state.prices:
            raise state.veto

    def price(owner, quote, *, deadline, **kwargs):
        assert owner is handle and not lock.depth and clock.now < END
        assert deadline == END
        state.prices.append(deepcopy(quote))
        boundary("price")

    prepare = dual_bake_prequote.prepare

    def prequote(owner, payload, *, setup_token, deadline, collect):
        assert not lock.depth and owner is handle and setup_token == token
        assert deadline == END and collect is dual_bake_wait.collect
        boundary("prepare")
        prepare(owner, payload, setup_token=setup_token, deadline=deadline, collect=collect)
        boundary("prepared")

    verify = mesh_rpc.verify_request_artifacts

    def parity(owner, payload, *, deadline):
        assert owner is handle and not lock.depth and deadline == END
        state.payload = payload
        boundary("parity")
        verify(owner, payload, deadline=deadline)
        boundary("verified")
        if state.final_change:
            lock.before = state.final_change

    def record_failure(owner, exc, **kwargs):
        assert owner is handle
        state.failures.append(exc)

    state.final_change = None
    state.veto = None
    patch.setattr(model_store, "request_artifact_identity", identity)
    patch.setattr(dual_bake_prequote, "require_evidence", evidence)
    patch.setattr(dual_bake_prequote, "prepare", prequote)
    patch.setattr(capacity_agreement, "agree_or_refuse", price)
    patch.setattr(mesh_rpc, "verify_request_artifacts", parity)
    patch.setattr(mesh_helpers, "mark_defunct_preserving_primary", record_failure)
    state.dispatch = lambda: mesh_setup.dispatch_collective_sample(handle, request, None, state.token)
    return state


def _bounds(state):
    assert all(START <= start < END and 0 < timeout <= END - start and not held
               for _, _, start, timeout, held in state.reads)
    pairs = [(phase, rank) for phase, rank, *_ in state.reads]
    assert len(set(pairs)) == len(pairs)
    assert len(set(state.sent)) == len(state.sent)
    assert len(state.samples) <= 1
    assert state.events.count("prepare") <= 1 and len(state.prices) <= 1
    assert all(0 < timeout <= END - start for start, timeout in state.lock.bounds)
    assert not state.lock.depth


def _unsent(state):
    _bounds(state)
    assert not state.samples
    assert not state.handle.sample_leases and not state.handle.abandoned_sample_leases


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("cached", [False, True])
def test_one_decision_reaches_both_price_and_locked_send(monkeypatch, world, cached):
    state = _case(monkeypatch, world, cached=cached)
    lease = state.dispatch()
    try:
        assert lease.future is state.endpoint_result
        assert state.handle.sample_leases == {3: 1}
        assert state.sent == [(phase, i) for phase in ("receipt", "parity") for i in range(world)]
        assert [(phase, i) for phase, i, *_ in state.reads] == [
            (phase, i) for phase in ("receipt", "parity") for i in reversed(range(world))]
        assert state.io == [0, 1]
        assert state.events.index("prepared") < state.events.index("price") < state.events.index("parity")
        assert state.events.index("verified") < state.events.index("sample")
        assert state.checks[0] == state.row.core and state.checks[-1] == state.row.binding
        price, = state.prices
        sample, = state.samples
        assert price[BINDING] == sample[BINDING] == state.row.binding
        assert price["in_place_bake_proven"] is sample[IN_PLACE_BAKE_PROVEN] is True
        assert CANDIDATE not in sample and sample["_dgxm_artifact_sets"] == state.row.facts["artifact_sets"]
        assert state.lock.bounds
        assert not state.releases
        _bounds(state)
    finally:
        lease.release()
    assert not state.handle.sample_leases


def test_explicit_unsupported_needs_every_reply_and_selects_classic_once(monkeypatch):
    state = _case(monkeypatch)
    state.receipts[0] = None
    lease = state.dispatch()
    try:
        price, = state.prices
        sample, = state.samples
        assert [i for phase, i, *_ in state.reads if phase == "receipt"] == [1, 0]
        assert BINDING not in price and price["in_place_bake_proven"] is False
        assert not any(key in sample for key in (CANDIDATE, BINDING, IN_PLACE_BAKE_PROVEN))
        assert not state.releases
        _bounds(state)
    finally:
        lease.release()


@pytest.mark.parametrize("bad", ["old", "missing", "float", "bool_key", "policy", "dirty"])
def test_invalid_setup_never_starts_a_round(monkeypatch, bad):
    state = _case(monkeypatch)
    handle = state.handle
    if bad == "old":
        state.token = replace(state.token, generation=2)
    elif bad == "missing":
        state.token = None
    elif bad == "float":
        handle.setup_generation = 3.0
    elif bad == "bool_key":
        handle.setup_key = (*handle.setup_key[:-1], 1)
    elif bad == "policy":
        handle.worker_args_key = ()
    else:
        handle.setup_cleanup_state = mesh_setup.cleanup_in_progress(3, "sample", 1.0)
    with pytest.raises((*STALE, mesh_setup.TopologyTransitionError)):
        state.dispatch()
    assert not state.sent and not state.prices
    _unsent(state)


@pytest.mark.parametrize("fault", ["unsupported_and_bad", "duplicate", "rank", "generation", "swap"])
def test_a_bad_reply_is_never_a_classic_retry(monkeypatch, fault):
    state = _case(monkeypatch)
    left, right = state.receipts
    if fault == "unsupported_and_bad":
        state.receipts[1] = None
        left["slots"].reverse()
    elif fault == "duplicate":
        right["nonce"] = left["nonce"]
    elif fault == "rank":
        right["rank"] = True
    elif fault == "generation":
        left["setup_generation"] -= 1
    else:
        state.receipts.reverse()
    with pytest.raises(ArtifactBindingError):
        state.dispatch()
    assert not state.prices
    _unsent(state)


@pytest.mark.parametrize("phase", [
    "prepare", "evidence", "receipt-send-0", "receipt-send-1", "receipt-read-0", "receipt-read-1",
    "prepared", "price", "identity-0", "identity-1", "parity-send-0", "parity-send-1",
    "parity-read-0", "parity-read-1", "verified",
])
@pytest.mark.parametrize("error", [RuntimeError, CancelledError])
def test_abort_at_each_boundary_preserves_primary_without_retry(monkeypatch, phase, error):
    state = _case(monkeypatch, cached=True)
    state.error = error("interrupted")
    state.fail_at = phase
    with pytest.raises(error) as caught:
        state.dispatch()
    assert caught.value is state.error and phase in state.events
    _unsent(state)


@pytest.mark.parametrize("phase", [
    "prepare", "evidence", "receipt-send-0", "receipt-send-1", "receipt-read-1", "receipt-read-0",
    "prepared", "price", "identity-0", "identity-1", "parity-send-0", "parity-send-1",
    "parity-read-1", "parity-read-0", "verified",
])
def test_spent_budget_stops_the_next_operation(monkeypatch, phase):
    state = _case(monkeypatch, cached=True)
    state.expire_at = phase
    # The peer read first takes the whole budget, so the other rank is never heard: the refusal names it.
    unheard = phase in ("receipt-read-1", "parity-read-1")
    with pytest.raises(FleetQuoteUnavailableError if unheard else TimeoutError):
        state.dispatch()
    assert state.events[-1] == phase
    assert not state.releases
    _unsent(state)


@pytest.mark.parametrize("slot", [0, 1])
def test_cached_marker_cannot_hide_a_changed_peer(monkeypatch, slot):
    state = _case(monkeypatch, cached=True)
    state.parity[1]["artifact_sets"][slot]["digest"] = "0" * 64
    with pytest.raises(RuntimeError):
        state.dispatch()
    assert state.io == [0, 1] and ("parity", 1) in state.sent
    _unsent(state)


@pytest.mark.parametrize("change", ["generation", "workers", "policy", "second", "binding", "clock"])
def test_recheck_after_waiting_for_the_final_lock(monkeypatch, change):
    state = _case(monkeypatch, cached=True)
    touched = []

    def replace_at_lock():
        touched.append(change)
        if change == "generation":
            state.handle.setup_generation += 1
        elif change == "workers":
            state.handle.workers = NS(**vars(state.handle.workers))
        elif change == "policy":
            state.handle.active_worker_args["slab_weights"] = 0
        elif change == "second":
            state.payload["uncond_model"]["loras"].reverse()
        elif change == "binding":
            state.payload.pop(BINDING)
        else:
            state.clock.now = END

    state.final_change = replace_at_lock
    with pytest.raises(TimeoutError if change == "clock" else STALE):
        state.dispatch()
    assert touched == [change]
    _unsent(state)


@pytest.mark.parametrize("phase", ["receipt", "parity"])
def test_one_missing_rank_stops_dispatch_even_with_an_unsupported_peer(monkeypatch, phase):
    state = _case(monkeypatch)
    if phase == "receipt":
        state.receipts[1] = None
    pause = quote_wait._Batch._pause

    def hold_first(batch, seconds):
        if any(kind == phase and rank == 1 for kind, rank, *_ in state.reads):
            assert 0 < seconds <= END - state.clock.now
            state.clock.now += seconds
            return
        pause(batch, seconds)

    monkeypatch.setattr(quote_wait._Batch, "_pause", hold_first)
    with pytest.raises(FleetQuoteUnavailableError) as caught:
        state.dispatch()
    text = str(caught.value)
    assert text.startswith("[dgxm:C guard=cross_rank_capacity") and "Nothing was loaded on any rank" in text
    asked = {"receipt": "the LoRA bake check", "parity": "its model files"}[phase]
    assert re.search(rf"GPU 0 on [^;]* did not \w+ {asked} in time \(deadline 2\d\.\d s\)", text), text
    assert "starved or gone" in text
    assert re.search(r"GPU 1 on [^;]* answered in \d+\.\d\d s", text), text
    assert not state.failures and not state.handle.defunct
    assert state.clock.now == END
    assert [i for kind, i, *_ in state.reads if kind == phase] == [1]
    assert len(state.prices) == int(phase == "parity")
    _unsent(state)


_REAL_PRICE = capacity_agreement.agree_or_refuse


def _price_with(monkeypatch, state, sealed, silent, faults=None):
    """Ask the real price of Workers of which the ``silent`` ranks use up the deadline.

    ``faults`` maps a rank that answers at once without a price to its error, or to the stall it reports.
    """
    monkeypatch.setattr(capacity_agreement, "agree_or_refuse", _REAL_PRICE)
    monkeypatch.setattr(consent_observe, "observe_refusal", lambda *_: None)
    if not sealed:
        del state.request[CANDIDATE]
    select = state.handle.workers.slice

    def asked(rank, question):
        assert (BINDING in question) is sealed

        def get(*, timeout):
            state.reads.append(("price", rank, state.clock.now, timeout, state.lock.depth))
            if rank in silent:
                state.clock.now += timeout
                raise TimeoutError
            fault = (faults or {}).get(rank)
            if isinstance(fault, Exception):
                raise fault
            if fault:
                return {"rank": rank, "world": 2, "host": "local", "setup": True, "stalled": fault}
            rows = [capacity_quote.RankPrice("no_claim", "", slot=spec["slot"], reason="not priced here").to_row()
                    for spec in question["specs"]]
            return {"rank": rank, "world": 2, "host": "local", "setup": True, "quotes": rows}

        return NS(get=get)

    def with_price(*, gpus):
        worker = select(gpus=gpus)
        worker.capacity_quote = NS(call_one=lambda question: asked(gpus, question))
        return worker

    state.handle.workers.slice = with_price


@pytest.mark.parametrize("sealed", [True, False])
@pytest.mark.parametrize("silent", [0, 1])
def test_a_rank_silent_in_the_price_is_named_by_the_refusal(monkeypatch, silent, sealed):
    """The price and the dispatch share one deadline, so a silent rank always ends at it."""
    state = _case(monkeypatch, reverse=silent == 0)  # the rank that answers is read first
    _price_with(monkeypatch, state, sealed, {silent})
    with pytest.raises(FleetQuoteUnavailableError) as caught:
        state.dispatch()
    text = str(caught.value)
    assert text.startswith("[dgxm:C guard=cross_rank_capacity") and "Nothing was loaded on any rank" in text
    assert re.search(rf"GPU {silent} on [^;]* did not answer in time", text), text
    assert "starved or gone" in text
    assert state.clock.now == END and [read[0] for read in state.reads].count("price") == 2
    if not sealed:  # a sealed pair needs two prices, which this peer does not claim
        assert re.search(rf"GPU {1 - silent} on [^;]* answered in", text), text
    _unsent(state)


@pytest.mark.parametrize("asked", ["sealed price", "price", "files"])
def test_a_rank_asked_with_little_time_left_is_not_called_gone(monkeypatch, asked):
    """A slow bake check can leave the next question a second or less, which a healthy rank can miss too."""
    state = _case(monkeypatch)
    if asked == "files":
        state.expire_at = "parity-read-1"  # rank 0 is still unheard at the deadline
    else:
        _price_with(monkeypatch, state, asked == "sealed price", {0, 1})
    before = "parity" if asked == "files" else "prepared"
    state.mutation = (before, lambda: setattr(state.clock, "now", END - 1.0))
    with pytest.raises(FleetQuoteUnavailableError) as caught:
        state.dispatch()
    text = str(caught.value)
    missed = "confirm its model files" if asked == "files" else "answer"
    left = "1" if asked == "price" else "0.8"  # the other two read files first, an eighth of a second each
    assert re.search(rf"GPU 0 on [^;]* did not {missed} in time[^(]*\(deadline {re.escape(left)} s\)", text), text
    assert "may be slow and not gone" in text and "starved or gone" not in text
    assert text.index("Queue again.") < text.index("click Reset attached mesh")
    _unsent(state)


@pytest.mark.parametrize("other", ["answers", "runs out of time"])
@pytest.mark.parametrize("fault, words", [
    (ConnectionError("lost"), "failed to answer (ConnectionError)"),
    ({"held_by": "the artifact identity", "held_s": 31.0}, "has held its I/O thread for 31 s")],
    ids=["error", "stuck read"])
def test_little_time_left_excuses_only_a_rank_that_ran_out_of_it(monkeypatch, fault, words, other):
    """An error or a stuck read is no matter of time, so such a rank alone is not said to be slow."""
    state = _case(monkeypatch)  # rank 1, which has the fault, is read first
    late = other == "runs out of time"
    _price_with(monkeypatch, state, False, {0} if late else set(), {1: fault})
    state.mutation = ("prepared", lambda: setattr(state.clock, "now", END - 1.0))
    with pytest.raises(FleetQuoteUnavailableError) as caught:
        state.dispatch()
    text = str(caught.value)
    assert words in text and "(deadline 1 s)" in text, text
    assert ("GPU 0 on this box did not answer in time" in text) is late, text
    assert ("a rank that ran out of time may be slow and not gone" in text) is late, text
    assert ("starved or gone" in text) is not late, text
    _unsent(state)


def test_the_shortest_fair_wait_is_the_loaders():
    """The loader puts the same question to the Workers under its own limit."""
    assert capacity_quote_errors._FAIR_WAIT_S == old_model_clear.LOADER_QUOTE_DEADLINE_S


@pytest.mark.parametrize("phase", ["receipt-read-1", "prepared", "price", "parity-read-1"])
def test_replacement_during_an_unlocked_operation_is_terminal(monkeypatch, phase):
    state = _case(monkeypatch)

    def change():
        state.handle.setup_generation += 1

    state.mutation = (phase, change)
    with pytest.raises(STALE):
        state.dispatch()
    assert phase in state.events
    if phase in ("receipt-read-1", "prepared"):
        assert not state.prices
    _unsent(state)


@pytest.mark.parametrize("deadline", [float("nan"), float("inf"), -1.0, START, True])
def test_collector_refuses_an_invalid_or_expired_budget_before_sending(monkeypatch, deadline):
    state = _case(monkeypatch)
    with pytest.raises((TimeoutError, ValueError)):
        dual_bake_wait.collect(state.handle, state.row.core, setup_token=state.token, deadline=deadline)
    assert not state.sent
    _unsent(state)


def test_an_ambiguous_sample_send_keeps_its_abandoned_lease(monkeypatch):
    state = _case(monkeypatch)
    state.fail_at = "sample"
    state.error = RuntimeError("lost return")
    with pytest.raises(RuntimeError) as caught:
        state.dispatch()
    assert caught.value is state.error
    assert len(state.samples) == len(state.prices) == 1
    assert not state.handle.sample_leases
    assert state.handle.abandoned_sample_leases == {3: 1}
    assert not state.releases
    _bounds(state)


def test_veto_during_post_price_refresh_does_not_fall_back(monkeypatch):
    state = _case(monkeypatch, cached=True)
    state.veto = ArtifactBindingError("decision withdrawn")
    with pytest.raises(ArtifactBindingError) as caught:
        state.dispatch()
    assert caught.value is state.veto
    assert len(state.prices) == 1 and state.checks[-1] == state.row.binding
    _unsent(state)


def test_cancellation_inside_sample_call_cannot_release_its_receipts(monkeypatch):
    state = _case(monkeypatch, cached=True)
    state.error = CancelledError()
    state.fail_at = "sample"
    with pytest.raises(CancelledError) as caught:
        state.dispatch()
    assert caught.value is state.error and state.clock.now < END
    assert len(state.prices) == len(state.samples) == 1
    assert state.prices[0][BINDING] == state.samples[0][BINDING] == state.row.binding
    assert not state.releases and not state.handle.sample_leases
    assert state.handle.abandoned_sample_leases == {3: 1}
    _bounds(state)
