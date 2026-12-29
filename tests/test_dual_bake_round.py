"""Run a paired price from two Worker receipts to one fleet decision in memory."""
from asyncio import CancelledError
from contextlib import contextmanager
from contextvars import copy_context
from copy import deepcopy
from types import SimpleNamespace as NS
from types import coroutine

import pytest

from dgx_monarch import (
    capacity_agreement,
    capacity_classic_bake,
    capacity_fit,
    consent_observe,
    dual_bake_binding,
    dual_bake_prequote,
    dual_bake_wait,
    lora_file_sizes,
    mesh_helpers,
    mesh_rpc,
    mesh_setup,
    quote_wait,
)
from dgx_monarch.actor import (
    actor_footprint,
    capacity_quote,
    dual_bake_use,
    dual_open,
    in_place_fallback,
    model_store,
    worker_capacity,
    worker_env,
    worker_io,
)
from dgx_monarch.capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from dgx_monarch.dual_bake_binding import BINDING
from dgx_monarch.mesh_safety import ArtifactBindingError
from dgx_monarch.topology import Topology
from dual_bake_examples import example

_GIB = 1 << 30
_SIZE = 10 * _GIB
_BAKE = 8 * _GIB
_STOCK = 21 * _GIB + capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
_CLASSIC_PAIR = 2 * (_STOCK + _BAKE)
_TIGHT = _CLASSIC_PAIR - _BAKE
_END = 25.0


class _Lock:
    held = False

    def acquire(self, *, timeout):
        assert not self.held and 0 < timeout <= _END
        self.held = True
        return True

    def release(self):
        assert self.held
        self.held = False

    def __enter__(self):
        self.acquire(timeout=_END)

    def __exit__(self, *args):
        self.release()


def _actor(rank, case):
    active = case.context["active_context"]
    topology = deepcopy(active["resolved_topology"])
    env = {"setup_generation": 3, "rank": rank, "world": 2, "topology": topology, "master_addr": "192.0.2.1",
           "master_port": 29500, "comfy_dir": "synthetic", "gpus_per_host": 2, "local_gpu_index": rank}
    pending = dual_bake_use.Pending(lock=_Lock(), clock=lambda: 1.0, nonce=lambda: case.receipts[rank]["nonce"])
    store = NS(current=None, uncond=None, snapshot=dict, slab_blocked_reason="", **active["worker_args"])
    return NS(rank=rank, world=2, topology=topology, _setup_key=worker_env._setup_key(env, {}),
              _setup_generation=3, _active_worker_args=deepcopy(active["worker_args"]), store=store,
              _dual_bake=pending)


def _measurements(patch, state):
    """Supply only external readings and file costs. Both slots use the stock decision ladder."""
    def stock(path, options):
        if state.rank == 1 and path == "other.sft" and not state.changed:
            state.changed = True
            state.during(state.actors[1])
            if state.no_claim:
                return capacity_fit.StockFit(False, False, _SIZE, None)
        return capacity_fit.StockFit(True, True, _SIZE, state.room[state.rank])

    patch.setattr(capacity_fit, "stock_load_fit", stock)
    patch.setattr(capacity_fit, "slab_load_fit", lambda *a, **kw: capacity_fit.SlabFit(False, False, _SIZE, None))
    patch.setattr(lora_file_sizes, "os", NS(path=NS(getsize=lambda path: 1024)))
    patch.setattr(capacity_quote, "default_resolve_lora_path", lambda name: name)
    patch.setattr(capacity_classic_bake, "classic_charge", lambda *a, **kw: _BAKE)
    patch.setattr(capacity_quote, "os", NS(path=NS(exists=lambda path: True, getsize=lambda path: _SIZE)))
    patch.setattr(capacity_quote.capacity_memory, "read_meminfo", lambda: {"Shmem": 0})
    patch.setattr(capacity_quote.slab_posture, "gpu_is_discrete", lambda: False)
    patch.setattr(capacity_quote, "compile_dit_active", lambda: False)
    patch.setattr(capacity_quote, "comfy_managed_active", lambda: False)
    patch.setattr(model_store, "resolve_model_path", lambda kind, name: name)
    patch.setattr(model_store, "_to_comfy_model_options", lambda options: {})
    patch.setattr(worker_capacity, "_pinned_staging", lambda: False)
    patch.setattr(worker_capacity, "_host", lambda: "local")
    patch.setattr(worker_capacity, "_spec_bytes", lambda spec: _SIZE)
    patch.setattr(in_place_fallback, "worker_reserve", lambda: 0)
    patch.setattr(actor_footprint, "arena_bytes", lambda: 0)


@pytest.fixture
def paired(monkeypatch):
    case = example()
    ctx = case.context
    active = ctx["active_context"]
    state = NS(case=case, actors=[_actor(i, case) for i in range(2)], room=[_TIGHT, _TIGHT],
               changed=False, no_claim=False, during=lambda actor: None, unsupported=False,
               sent=[], questions=[], replies={}, errors=[], lose=None, releases=[], now=1.0)
    handle = NS(world=2, n_hosts=1, gpus_per_host=2, owns_hosts=False, lock=_Lock(),
                topology=Topology(world=2, **active["resolved_topology"]), setup_generation=3,
                active_worker_args=deepcopy(active["worker_args"]), defunct=False, setup_cleanup_state=None,
                setup_key=tuple(ctx["setup_key"]), worker_args_key=tuple(map(tuple, ctx["worker_args_key"])),
                worker_capabilities=[{"rank": i, "world": 2, "host": "local"} for i in range(2)])

    def capture(actor, *, specs, artifact_sets):
        assert specs == case.facts["specs"] and artifact_sets == case.facts["artifact_sets"]
        return None if state.unsupported and actor.rank == 1 else actor.rank

    def identity(pair, *, core, receipt):
        assert dual_bake_binding.core_parts(core)["render_id"] == receipt["render_id"]
        assert receipt["rank"] == pair
        return case.receipts[pair]["local_identity"]

    def check(actor, pair):
        assert not actor._dual_bake.lock.held and actor.rank == pair

    def evidence(owner, request, proof):
        assert owner is handle and not handle.lock.held and proof in (case.core, case.binding)

    def select(*, gpus):
        actor = state.actors[gpus]
        requested = []

        def send(kind, payload):
            assert not handle.lock.held
            if kind == "receipt":
                requested.append(payload)
            state.sent.append((kind, gpus))
            return actor, kind, deepcopy(payload)

        def release(core, receipt):
            retired = dual_bake_use.release(actor, core, deepcopy(receipt))
            state.releases.append((gpus, core, deepcopy(receipt), retired, requested == [core], handle.lock.held))
            return retired

        return NS(dual_bake_prequote=NS(call_one=lambda core: send("receipt", core)),
                  dual_bake_release=NS(call_one=release),
                  capacity_quote=NS(call_one=lambda request: send("price", request)))

    def observe(owner, futures, watched, *, started, cutoff, current):
        assert owner is handle and not watched and current() and cutoff == _END
        assert list(futures) == [0, 1]
        observed = {}
        for rank in (1, 0):
            state.rank = rank
            actor, kind, payload = futures[rank]
            assert actor.rank == rank
            if kind == "receipt":
                result = dual_bake_use.prequote(actor, payload)
            else:
                state.questions.append(deepcopy(payload))
                try:
                    result = worker_capacity.quote(actor, payload)
                except ArtifactBindingError as exc:
                    state.errors.append((rank, exc))
                    observed[rank] = quote_wait.Observation(0.1, failure=exc)
                    continue
                state.replies[rank] = deepcopy(result)
                if state.lose == rank:
                    state.now = cutoff  # only the shared deadline ends the wait for a rank that never answers
                    continue
            observed[rank] = quote_wait.Observation(0.1, reply=deepcopy(result))
        return observed

    for module in (mesh_setup, dual_bake_wait, capacity_agreement):
        monkeypatch.setattr(module, "time", NS(monotonic=lambda: state.now))
    monkeypatch.setattr(dual_bake_prequote, "monotonic", lambda: state.now)
    monkeypatch.setattr(dual_bake_prequote, "require_evidence", evidence)
    monkeypatch.setattr(dual_open, "capture", capture)
    monkeypatch.setattr(dual_open, "local_identity", identity)
    monkeypatch.setattr(dual_open, "check", check)
    monkeypatch.setattr(quote_wait, "observe", observe)
    monkeypatch.setattr(mesh_helpers, "mark_defunct_preserving_primary", lambda handle, exc: None)
    monkeypatch.setattr(consent_observe, "observe_refusal", lambda *a: None)
    _measurements(monkeypatch, state)
    handle.workers = NS(extent=NS(labels=["gpus"]), slice=select)
    with handle.lock:
        token = mesh_setup.current_setup_token(handle)

    def run():
        dual_bake_prequote.prepare(handle, case.request, setup_token=token, deadline=_END,
                                   collect=dual_bake_wait.collect)
        capacity_agreement.agree_sample(handle, case.request, setup_token=token, deadline=_END)

    state.run = run
    state.handle = handle
    state.token = token
    return state


def _round(state, sealed=True, candidate=True):
    earlier = [("receipt", 0), ("receipt", 1)] if candidate else []
    assert state.sent == [*earlier, ("price", 0), ("price", 1)]
    assert state.changed and len(state.questions) == 2 and state.questions[0] == state.questions[1]
    question = state.questions[0]
    assert "_dgxm_dual_bake_candidate" not in state.case.request
    assert "_dgxm_dual_bake_candidate" not in question
    assert question["in_place_bake_proven"] is sealed and question["rescue_consent"] is None
    assert [row["slot"] for row in question["specs"]] == ["cond", "uncond"]
    if sealed:
        assert state.case.request[BINDING] == question[BINDING] == state.case.binding
        assert state.case.request[IN_PLACE_BAKE_PROVEN] is True
    else:
        assert BINDING not in question and BINDING not in state.case.request
        assert IN_PLACE_BAKE_PROVEN not in state.case.request


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("short", [0, 1])
def test_one_remote_byte_decides_the_second_load(paired, supported, short):
    paired.unsupported = not supported
    room = _TIGHT if supported else _CLASSIC_PAIR
    paired.room = [room, room - short]
    if short:
        with pytest.raises(capacity_agreement.FleetCapacityError, match="1 of 2 cannot"):
            paired.run()
    else:
        paired.run()
    _round(paired, supported)
    for rank in (0, 1):
        first, second = paired.replies[rank]["quotes"]
        assert first["measured"]["bake"] == "classic"
        assert first["measured"]["required_bytes"] == _STOCK + _BAKE
        assert second["measured"]["mem_available_bytes"] == paired.room[rank] - _STOCK - _BAKE
        refuses = bool(rank and short)
        assert second["verdict"] == ("refuse" if refuses else "fits")
        assert second["measured"]["bake"] == ("in_place" if supported and not refuses else "classic")
        if not supported and not short:
            with dual_bake_use.sample(paired.actors[rank], paired.case.request, paired.case.facts["artifact_sets"]):
                assert paired.actors[rank]._dual_bake.current is None


def test_missing_candidate_keeps_the_ordinary_no_claim(paired):
    del paired.case.request["_dgxm_dual_bake_candidate"]
    paired.room = [_CLASSIC_PAIR] * 2
    paired.no_claim = True
    paired.run()
    _round(paired, sealed=False, candidate=False)
    assert paired.replies[1]["quotes"][1]["verdict"] == "no_claim"
    assert paired.replies[0]["quotes"][1]["measured"]["bake"] == "classic"


@pytest.mark.parametrize("failure", ["replacement", "policy", "lost", "no_claim"])
def test_a_late_failure_cannot_restart_at_the_full_price(paired, failure):
    paired.room = [_CLASSIC_PAIR] * 2
    paired.no_claim = failure == "no_claim"
    replacement = []
    later_facts = {**paired.case.facts, "render_id": "b" * 32}
    later = dual_bake_binding.core(paired.case.candidate, **later_facts)

    def replace(actor):
        dual_bake_use.invalidate(actor, render_id=paired.case.facts["render_id"])
        actor._dual_bake.nonce = lambda: "c" * 32
        replacement.append(dual_bake_use.prequote(actor, later))

    if failure == "replacement":
        paired.during = replace
    elif failure == "policy":
        paired.during = lambda actor: actor._active_worker_args.update(lora_low_rss=True)
    elif failure == "lost":
        paired.lose = 1
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError):
        paired.run()
    _round(paired)
    if failure == "lost":
        assert set(paired.replies) == {0, 1} and not paired.errors
    else:
        assert set(paired.replies) == {0} and [rank for rank, _ in paired.errors] == [1]
    if failure == "replacement":
        first = paired.actors[0]
        dual_bake_use.invalidate(first)
        first._dual_bake.nonce = lambda: "d" * 32
        successor = dual_bake_binding.seal(later, rank_receipts=[dual_bake_use.prequote(first, later), *replacement])
        dual_bake_use.require_quote(paired.actors[1], successor, paired.questions[0]["specs"])


@pytest.fixture
def admission(paired, monkeypatch):
    """Keep the receipt and both permission checks real. Replace the pinned files only."""
    paired.loads = []

    @contextmanager
    def opened(actor, pair):
        assert pair == actor.rank and not actor._dual_bake.lock.held
        scope = NS(check=lambda: scope.guard())

        @contextmanager
        def slot(name):
            scope.check()
            yield
            scope.check()

        scope.ensure = slot
        yield scope

    monkeypatch.setattr(dual_open, "use", opened)
    return paired


def _consume(state, rank, payload):
    actor = state.actors[rank]
    request = deepcopy(payload)
    with dual_bake_use.sample(actor, request, request["_dgxm_artifact_sets"]) as use:
        for slot, key in (("cond", "model"), ("uncond", "uncond_model")):
            with use.slot_load(slot):
                dual_bake_use.require_load(actor, request, slot=slot, **request[key])
                state.loads.append((rank, slot, dual_bake_use.require_permission(request)))


def _question(state):
    case = state.case
    for rank, actor in enumerate(state.actors):
        assert dual_bake_use.prequote(actor, case.core) == case.receipts[rank]
    payload = deepcopy(case.request)
    del payload["_dgxm_dual_bake_candidate"]
    payload[BINDING] = case.binding
    specs = [dict(spec, slot=slot) for spec, slot in zip(case.facts["specs"], ("cond", "uncond"), strict=True)]
    state.rank = 1
    return payload, {"specs": specs, BINDING: case.binding, "in_place_bake_proven": True, "rescue_consent": None}


def _stripped(payload):
    classic = deepcopy(payload)
    del classic[BINDING], classic[IN_PLACE_BAKE_PROVEN]
    return classic


@pytest.mark.parametrize("phase", ["receipt", "validation", "measurement", "complete"])
def test_only_a_completed_affordable_quote_admits_both_slots(admission, phase):
    payload, question = _question(admission)
    actor = admission.actors[1]
    if phase == "receipt":
        with pytest.raises(ArtifactBindingError):
            _consume(admission, 1, payload)
    elif phase == "validation":
        dual_bake_use.require_quote(actor, payload[BINDING], question["specs"])
        with pytest.raises(ArtifactBindingError):
            _consume(admission, 1, payload)
    else:
        def probe(current):
            assert current is actor
            with pytest.raises(ArtifactBindingError):
                _consume(admission, 1, _stripped(payload))
            with pytest.raises(ArtifactBindingError):
                _consume(admission, 1, payload)

        if phase == "measurement":
            admission.during = probe
        result = worker_capacity.quote(actor, question)
        assert admission.changed and result["quotes"][1]["measured"]["bake"] == "in_place"
        with pytest.raises(ArtifactBindingError):
            _consume(admission, 1, _stripped(payload))
        assert not admission.loads
        _consume(admission, 1, payload)
        assert admission.loads == [(1, "cond", True), (1, "uncond", True)]
        return
    assert not admission.loads


def test_incomplete_receipt_set_allows_only_the_classic_pair(admission):
    admission.unsupported = True
    admission.room = [_CLASSIC_PAIR] * 2
    admission.run()
    _round(admission, sealed=False)
    for rank in (0, 1):
        _consume(admission, rank, admission.case.request)
    assert admission.loads == [(rank, slot, False) for rank in (0, 1) for slot in ("cond", "uncond")]


@pytest.mark.parametrize("fault", ["raised", "declined", "no_claim", "cancelled", "projection"])
def test_failed_local_measurement_cannot_be_spent(admission, fault):
    payload, question = _question(admission)
    actor = admission.actors[1]
    admission.no_claim = fault == "no_claim"

    def interrupt(current):
        if fault == "raised":
            raise RuntimeError("measurement failed")
        if fault == "cancelled":
            dual_bake_use.invalidate(current, render_id=payload["_dgxm_render_id"])
        if fault == "projection":
            question["specs"][1]["options"]["dtype"] = "fp16"

    admission.during = interrupt
    if fault == "declined":
        admission.room[1] -= 1
        assert worker_capacity.quote(actor, question)["quotes"][1]["verdict"] == "refuse"
    else:
        with pytest.raises(RuntimeError if fault == "raised" else ArtifactBindingError):
            worker_capacity.quote(actor, question)
    assert admission.changed
    with pytest.raises(ArtifactBindingError):
        _consume(admission, 1, payload)
    # Nor may the same render drop its binding and load the pair with no price.
    with pytest.raises(ArtifactBindingError):
        _consume(admission, 1, _stripped(payload))
    assert not admission.loads


def _advance(state, *, same_render=False):
    case = example()
    if not same_render:
        case.facts["render_id"] = case.request["_dgxm_render_id"] = "b" * 32
    case.core = dual_bake_binding.core(case.candidate, **case.facts)
    for actor, row in zip(state.actors, case.receipts, strict=True):
        row.update(render_id=case.facts["render_id"], nonce=f"{actor.rank + 3:032x}")
        actor._dual_bake.nonce = lambda row=row: row["nonce"]
    case.binding = dual_bake_binding.seal(case.core, rank_receipts=case.receipts)
    state.case = case
    state.changed = False


def test_expired_history_never_supplies_permission_or_consumes_a_successor(admission):
    old, question = _question(admission)
    actor = admission.actors[1]
    worker_capacity.quote(actor, question)
    now = 2.0 + actor._dual_bake.ttl
    for peer in admission.actors:
        peer._dual_bake.clock = lambda: now
    _advance(admission)
    new, question = _question(admission)
    worker_capacity.quote(actor, question)
    with pytest.raises(ArtifactBindingError):
        _consume(admission, 1, old)
    assert not admission.loads
    _consume(admission, 1, new)
    assert admission.loads == [(1, "cond", True), (1, "uncond", True)]
    # No surviving local evidence distinguishes this from a normal classic pair.
    _consume(admission, 1, _stripped(old))
    assert admission.loads[2:] == [(1, "cond", False), (1, "uncond", False)]


class _MeshLock(_Lock):
    """Lease registration can reenter the mesh lock on this same virtual driver."""
    depth = 0

    def acquire(self, *, timeout):
        assert 0 < timeout <= _END
        self.depth += 1
        self.held = True
        return True

    def release(self):
        assert self.depth
        self.depth -= 1
        self.held = bool(self.depth)


@pytest.fixture
def driver(admission, monkeypatch):
    """Drive real agreement and lease registration with inert parity and enqueue."""
    state = admission
    handle = state.handle
    handle.lock = _MeshLock()
    handle.sample_leases = {}
    handle.abandoned_sample_leases = {}
    state.parity = lambda: None
    state.samples = []
    state.ambiguous = False

    def evidence(owner, payload, proof):
        assert owner is handle and not handle.lock.held
        assert payload["_dgxm_render_id"] == state.case.facts["render_id"]
        assert proof in (state.case.core, state.case.binding)

    def verify(owner, payload, *, deadline):
        assert owner is handle and not handle.lock.held and deadline == _END
        assert payload[BINDING] == state.case.binding
        state.parity()

    def send(payload, *, progress_port):
        assert handle.lock.held and progress_port is None and handle.sample_leases == {3: 1}
        state.samples.append(deepcopy(payload))
        if state.ambiguous:
            raise RuntimeError("sample return lost")
        return object()

    # Match the direct agreement fixture's absolute cutoff at virtual time one.
    monkeypatch.setattr(capacity_agreement, "CAPACITY_QUOTE_DEADLINE_S", _END - 1.0)
    monkeypatch.setattr(dual_bake_prequote, "require_evidence", evidence)
    monkeypatch.setattr(mesh_rpc, "verify_request_artifacts", verify)
    handle.workers.sample = NS(call=send)
    state.dispatch = lambda: mesh_setup.dispatch_collective_sample(handle, state.case.request, None, state.token)
    return state


def _veto():
    raise ArtifactBindingError("parity failed")


def _unsent(driver, stop):
    if stop == "capacity":
        driver.room[1] -= 1
        error = capacity_agreement.FleetCapacityError
    elif stop == "peer":
        driver.lose = 1
        error = capacity_agreement.FleetQuoteUnavailableError
    else:
        driver.parity = _veto
        error = ArtifactBindingError
    with pytest.raises(error):
        driver.dispatch()
    assert not driver.samples and not driver.handle.sample_leases
    assert set(driver.replies) == {0, 1} and not driver.errors
    assert driver.replies[1]["quotes"][1]["verdict"] == ("refuse" if stop == "capacity" else "fits")
    assert len(driver.questions) == 2 and all(q[BINDING] == driver.case.binding for q in driver.questions)
    if stop == "peer":
        # The wait for a lost answer ends at the shared deadline, which leaves no time to send a
        # release. Each Worker's own limit retires its receipt instead.
        assert driver.now == _END and not driver.releases
        for actor in driver.actors:
            assert actor._dual_bake.current is not None
            actor._dual_bake.clock = lambda ttl=actor._dual_bake.ttl: 1.0 + ttl
        driver.now = 1.0
        return
    assert driver.releases == [
        (rank, driver.case.core, driver.case.receipts[rank], rank == 0 or stop != "capacity", True, False)
        for rank in (0, 1)]
    assert all(actor._dual_bake.current is None for actor in driver.actors)


@pytest.mark.parametrize("stop", ["capacity", "parity", "peer"])
def test_unsent_round_releases_both_ranks_for_the_next_render(driver, stop):
    _unsent(driver, stop)
    _advance(driver)
    driver.room[1] = _TIGHT
    driver.lose = None
    driver.parity = lambda: None
    lease = driver.dispatch()
    try:
        assert len(driver.questions) == 4 and len(driver.samples) == 1
        assert driver.samples[0][BINDING] == driver.case.binding
        for rank in (0, 1):
            _consume(driver, rank, driver.samples[0])
        assert driver.loads == [(rank, slot, True) for rank in (0, 1) for slot in ("cond", "uncond")]
    finally:
        lease.release()


@pytest.mark.parametrize("stop", ["capacity", "parity", "peer"])
def test_unsent_decision_cannot_adopt_even_on_the_rank_that_fit(driver, stop):
    _unsent(driver, stop)
    assert driver.replies[0]["quotes"][1]["measured"]["bake"] == "in_place"
    old = deepcopy(driver.case.request)
    del old["_dgxm_dual_bake_candidate"]
    old[BINDING] = driver.case.binding
    with pytest.raises(ArtifactBindingError):
        _consume(driver, 0, old)
    assert not driver.loads


def test_ambiguous_sample_return_preserves_the_actual_recipient(driver):
    driver.ambiguous = True
    with pytest.raises(RuntimeError, match="sample return lost"):
        driver.dispatch()
    assert len(driver.samples) == 1 and driver.handle.abandoned_sample_leases == {3: 1}
    assert not driver.releases
    for rank in (0, 1):
        _consume(driver, rank, driver.samples[0])
    assert driver.loads == [(rank, slot, True) for rank in (0, 1) for slot in ("cond", "uncond")]


def test_parity_abort_cannot_revoke_a_replacement_receipt(driver):
    """Inject a new Worker reservation with the same render label and fresh nonces."""
    original = driver.case
    replacement = []

    def replace():
        for actor in driver.actors:
            dual_bake_use.invalidate(actor, render_id=driver.case.facts["render_id"])
        _advance(driver, same_render=True)
        payload, question = _question(driver)
        for rank, actor in enumerate(driver.actors):
            driver.rank = rank
            worker_capacity.quote(actor, deepcopy(question))
        replacement.append(payload)
        _veto()

    driver.parity = replace
    with pytest.raises(ArtifactBindingError, match="parity failed"):
        driver.dispatch()
    assert not driver.samples and len(replacement) == 1
    assert replacement[0][BINDING] != driver.questions[0][BINDING]
    assert driver.releases == [
        (rank, original.core, original.receipts[rank], False, True, False) for rank in (0, 1)]
    for rank in (0, 1):
        _consume(driver, rank, replacement[0])
    assert driver.loads == [(rank, slot, True) for rank in (0, 1) for slot in ("cond", "uncond")]


def test_release_reaches_the_original_worker_after_the_rank_is_rebound(driver):
    original = list(driver.actors)

    def replace():
        driver.actors = [_actor(rank, driver.case) for rank in (0, 1)]
        for rank, actor in enumerate(driver.actors):
            # Even an identical wire row cannot make this actor the original recipient.
            assert dual_bake_use.prequote(actor, driver.case.core) == driver.case.receipts[rank]
        _veto()

    driver.parity = replace
    with pytest.raises(ArtifactBindingError, match="parity failed"):
        driver.dispatch()
    assert not driver.samples and not driver.handle.sample_leases
    assert driver.releases == [
        (rank, driver.case.core, driver.case.receipts[rank], True, True, False) for rank in (0, 1)]
    assert all(actor._dual_bake.current is None for actor in original)
    for actor in driver.actors:
        dual_bake_use.require_quote(actor, driver.case.binding, driver.questions[0]["specs"])


@pytest.mark.parametrize("outcome", [
    "complete", "refuse", "cancel_before", "cancel_during", "cancel_after", "lost", "stall_before",
    "stall_after", "expired", "changed_result", "changed_projection",
])
def test_only_a_received_measurement_can_publish(admission, monkeypatch, outcome):
    """Advance the submitting task and its copied reader context independently, without a loop."""
    payload, question = _question(admission)
    actor = admission.actors[1]
    task = copy_context()
    waiting = object()
    readers = []

    @coroutine
    def pause():
        return (yield waiting)

    async def submit(worker, read, *args, limit):
        assert worker is actor and limit is worker_io.QUOTE
        reader = copy_context()
        readers.append(lambda: reader.run(read, *args))
        return await pause()

    monkeypatch.setattr(worker_io, "off_loop", submit)
    warnings = []
    monkeypatch.setattr(worker_capacity, "log", NS(warning=lambda *args: warnings.append(args)))
    pending = worker_capacity.quote_off_loop(actor, question)
    assert task.run(pending.send, None) is waiting and len(readers) == 1
    assert not admission.changed

    def cancel():
        with pytest.raises(CancelledError):
            task.run(pending.throw, CancelledError())

    def stall():
        with pytest.raises(StopIteration) as done:
            task.run(pending.throw, worker_io.IoThreadStalled("delayed", "price", 25.0))
        result = done.value.value
        assert result["quotes"] == [] and result["stalled"] == {"held_by": "price", "held_s": 25.0, "read": ""}
        assert len(warnings) == 1 and isinstance(warnings[0][1], worker_io.IoThreadStalled)

    if outcome in ("cancel_before", "stall_before"):
        if outcome == "cancel_before":
            cancel()
        else:
            stall()
        with pytest.raises(ArtifactBindingError):
            readers[0]()
        assert not admission.changed
    elif outcome == "cancel_during":
        admission.during = lambda current: cancel()
        with pytest.raises(ArtifactBindingError):
            readers[0]()
        assert admission.changed
    else:
        if outcome == "refuse":
            admission.room[1] -= 1
        answer = readers[0]()
        assert admission.changed and isinstance(answer, str)
        with pytest.raises(ArtifactBindingError):
            _consume(admission, 1, payload)
        assert not admission.loads
        if outcome == "cancel_after":
            cancel()
        elif outcome == "stall_after":
            stall()
        elif outcome == "lost":
            with pytest.raises(RuntimeError, match="answer lost"):
                task.run(pending.throw, RuntimeError("answer lost"))
        elif outcome in ("changed_result", "changed_projection", "expired"):
            if outcome == "changed_result":
                answer += " "
            elif outcome == "changed_projection":
                question["specs"][0]["options"]["dtype"] = "bf16"
            else:
                actor._dual_bake.clock = lambda: 1.0 + actor._dual_bake.ttl
            with pytest.raises(ArtifactBindingError):
                task.run(pending.send, answer)
        else:
            with pytest.raises(StopIteration) as done:
                task.run(pending.send, answer)
            result = done.value.value
            assert result[dual_bake_prequote.ECHO] == dual_bake_prequote.echo(question)
            first, second = result["quotes"]
            assert first["verdict"] == "fits"
            if outcome == "complete":
                assert second["verdict"] == "fits" and second["measured"]["bake"] == "in_place"
                _consume(admission, 1, payload)
                assert admission.loads == [(1, "cond", True), (1, "uncond", True)]
                return
            assert second["verdict"] == "refuse" and second["measured"]["bake"] == "classic"
            assert second["measured"]["headroom_bytes"] == -_BAKE - 1
    with pytest.raises(ArtifactBindingError):
        _consume(admission, 1, payload)
    assert not admission.loads


@pytest.mark.parametrize("fault", [
    "none", "no_display", "missing_name", "wrong_name", "no_resident", "charged_reuse",
    "missing_price", "unpriced_load", "understated", "unknown_placement", "cleanup", "slot_order",
    "partial", "rank_bool", "setup_missing",
])
def test_only_identified_reuse_can_skip_the_first_charge(admission, monkeypatch, fault):
    payload, question = _question(admission)
    actor = admission.actors[1]
    spec = question["specs"][0]
    name = spec["unet_name"]
    base, key = model_store.ModelStore.make_keys(name, spec["options"], spec["loras"], "")
    resident = NS(base_key=base, request_key=key, resident_bytes=_SIZE, lora_sig=key[2], base_baked=False)
    actor.store.current = resident
    actor.store.snapshot = lambda: {"cond": {"request_key": repr(key), "quant": "", "residency": "stock",
                                             "residency_rung": "stock_fits"}, "uncond": None}
    monkeypatch.setattr(in_place_fallback, "checkpoint_moved", lambda *args: False)
    monkeypatch.setattr(in_place_fallback, "stack_files_moved", lambda *args: False)
    monkeypatch.setattr(in_place_fallback, "backup_covers", lambda *args: False)
    monkeypatch.setattr(in_place_fallback, "held_bytes", lambda stored: _SIZE if stored is resident else 0)
    monkeypatch.setattr(worker_capacity, "_backup_bytes", lambda *args: 0)
    monkeypatch.setattr(worker_capacity.resident_ledger, "drop_copies_nothing", lambda *args: False)
    monkeypatch.setattr(capacity_quote.mesh_safety, "mem_available_bytes",
                        lambda: None if fault == "no_display" else _TIGHT)
    measure = worker_capacity._quote
    readings = []

    def observed(worker, request):
        result = measure(worker, request)
        first, second = result["quotes"]
        assert first["would_load"] == "reuse" and first["verdict"] == "fits" and not first["priced"]
        assert first["holds_resident"]["cond"] == "stock" and first["resident_names"]["cond"] == name
        if fault == "no_display":
            assert first["measured"] is None
        else:
            assert first["measured"]["required_bytes"] == 0 and not first["measured"]["applies"]
        assert second["would_load"] == "fresh" and second["priced"] and second["verdict"] == "fits"
        assert second["measured"]["mem_available_bytes"] == _TIGHT
        readings.append(deepcopy(result))
        if fault in ("missing_name", "wrong_name"):
            for row in result["quotes"]:
                row["resident_names"]["cond"] = None if fault == "missing_name" else "wrong.sft"
        elif fault == "no_resident":
            first["holds_resident"]["cond"] = None
        elif fault == "charged_reuse":
            first["priced"] = True
        elif fault == "missing_price":
            second["measured"] = None
        elif fault == "unpriced_load":
            second.update(priced=False, measured=None)
        elif fault == "understated":
            second["measured"]["required_bytes"] -= 1
            second["measured"]["headroom_bytes"] += 1
        elif fault == "unknown_placement":
            second["would_load"] = capacity_quote.WOULD_LOAD_UNKNOWN
        elif fault == "cleanup":
            second["failed_load_cleanup_pending"] = True
        elif fault == "slot_order":
            result["quotes"].reverse()
        elif fault == "partial":
            result["quotes"].pop()
        elif fault == "rank_bool":
            result["rank"] = True
        elif fault == "setup_missing":
            del result["setup"]
        return result

    monkeypatch.setattr(worker_capacity, "_quote", observed)
    if fault in ("none", "no_display"):
        result = worker_capacity.quote(actor, question)
        assert result["quotes"] == readings[0]["quotes"]
        _consume(admission, 1, payload)
        assert admission.loads == [(1, "cond", True), (1, "uncond", True)]
    else:
        with pytest.raises(ArtifactBindingError):
            worker_capacity.quote(actor, question)
        with pytest.raises(ArtifactBindingError):
            _consume(admission, 1, payload)
        assert not admission.loads
    assert admission.changed and len(readings) == 1
