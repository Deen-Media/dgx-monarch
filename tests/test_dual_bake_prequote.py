"""A dual Gate candidate must earn the same price at the driver and at both Workers."""
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_agreement as agreement
from dgx_monarch import capacity_fit, capacity_question, capacity_reply, mesh_setup
from dgx_monarch.actor import actor_footprint, in_place_fallback, worker_capacity
from dgx_monarch.actor.capacity_quote import RankPrice
from dgx_monarch.capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from dgx_monarch.mesh_safety import ArtifactBindingError
from dgx_monarch.nodes.dual_bake_candidate import CANDIDATE
from dgx_monarch.topology import Topology

_BINDING = "_dgxm_dual_bake_binding"
_GIB = 1 << 30


def _projection(specs):
    return [{"unet_name": spec["unet_name"], "options": deepcopy(spec["options"]),
             "loras": deepcopy(spec["loras"]), "slot": slot}
            for spec, slot in zip(specs, ("cond", "uncond"), strict=True)]


@pytest.fixture
def prices(monkeypatch):
    """No endpoint, filesystem, reserve, memory or hostname probe."""
    events = []
    store = SimpleNamespace(current=None, uncond=None, snapshot=lambda: {},
                            lora_low_rss=False, slab_weights=False)
    worker = SimpleNamespace(rank=0, world=2, store=store, _setup_key=("ready",),
                             topology={"ulysses": 2, "ring": 1, "cfg": 1, "dp": 1, "fsdp": False})
    state = SimpleNamespace(worker=worker, events=events, fail=None)
    monkeypatch.setattr(worker_capacity, "_host", lambda: "local")
    monkeypatch.setattr(worker_capacity, "_pinned_staging", lambda: False)
    monkeypatch.setattr(worker_capacity, "_spec_bytes", lambda spec: _GIB)
    monkeypatch.setattr(actor_footprint, "arena_bytes", lambda: 0)
    monkeypatch.setattr(in_place_fallback, "worker_reserve", lambda: 0)
    select = worker_capacity.dm_cfg2_residency.priced_specs

    def slots(actor, specs, slot_of):
        events.append("filter")
        return select(actor, specs, slot_of)

    def price(actor, held, spec, *, in_place_bake_proven, charged, **kwargs):
        assert actor is worker and held is store
        route = in_place_fallback.route(held, None, False, in_place_bake_proven)
        allowed = route["in_place"] is True
        events.append((spec["slot"], allowed, charged))
        if state.fail == spec["slot"]:
            return worker_capacity._no_claim(spec["slot"], "probe unavailable")
        fit = capacity_fit.StockFit(True, True, _GIB, 100 * _GIB - charged,
                                    bake_bytes=0 if allowed else 12 * _GIB,
                                    in_place_bytes=8 * _GIB if allowed else 0)
        return RankPrice("fits", "stock_fits", priced=True, measured=fit.measured(),
                         checkpoint_bytes=_GIB, slot=spec["slot"], shmem_bytes=0, would_load="fresh")

    monkeypatch.setattr(worker_capacity.dm_cfg2_residency, "priced_specs", slots)
    monkeypatch.setattr(worker_capacity, "_price", price)
    return state


@pytest.mark.parametrize("dual", [False, True])
def test_bare_flag_cannot_reduce_a_pair_price(monkeypatch, prices, dual):
    spec = {"unet_name": "base.sft", "loras": [{"name": "one.sft", "strength": 0.5}]}
    request = {"model": spec, IN_PLACE_BAKE_PROVEN: True}
    if dual:
        request["uncond_model"] = {**spec, "unet_name": "other.sft"}
    quotes = []
    monkeypatch.setattr(agreement, "agree_or_refuse", lambda handle, quote, **kw: quotes.append(quote))
    agreement.agree_sample(SimpleNamespace(world=2), request)
    assert len(quotes) == 1
    quote = quotes[0]
    assert quote["in_place_bake_proven"] is (not dual)
    assert _BINDING not in quote
    result = worker_capacity.quote(prices.worker, quote)
    assert [row["measured"]["bake"] for row in result["quotes"]] == (
        ["classic", "classic"] if dual else ["in_place"])


def test_question_and_worker_do_not_trust_a_bare_pair_flag(prices):
    specs = [{"unet_name": slot + ".sft", "slot": slot} for slot in ("cond", "uncond")]
    quote = capacity_reply.quote_request(specs)
    quote["in_place_bake_proven"] = True
    question = capacity_question.Question.for_rank(SimpleNamespace(world=2), quote, 0)
    assert question.in_place is False
    rows = worker_capacity.quote(prices.worker, quote)["quotes"]
    assert [r["measured"]["bake"] for r in rows] == ["classic", "classic"]


@pytest.fixture
def stage(monkeypatch):
    from dgx_monarch import dual_bake_prequote as boundary
    from dual_bake_examples import example

    def make(world=2):
        e = example(world)
        ctx = e.context
        active = ctx["active_context"]
        handle = SimpleNamespace(
            setup_generation=e.facts["setup_generation"], setup_key=tuple(ctx["setup_key"]),
            worker_args_key=tuple(tuple(row) for row in ctx["worker_args_key"]),
            active_worker_args=deepcopy(active["worker_args"]), workers=object(),
            topology=Topology(world=world, **active["resolved_topology"]), world=world,
            defunct=False, setup_cleanup_state=None, owns_hosts=False, gpus_per_host=world, n_hosts=1,
            worker_capabilities=[{"host": "local", "rank": rank, "world": world,
                                  "topology": deepcopy(active["resolved_topology"])} for rank in range(world)])
        held = []

        class Lock:
            def __enter__(self):
                held.append(True)

            def __exit__(self, *args):
                held.pop()

        handle.lock = Lock()
        with handle.lock:
            token = mesh_setup.current_setup_token(handle)
        s = SimpleNamespace(e=e, handle=handle, request=e.request, token=token, now=1.0, cutoff=5.0,
                            receipts=tuple(deepcopy(e.receipts)), collected=[], proofs=[], changed=False,
                            during=lambda: None)

        def evidence(target, request, proof):
            assert not held
            assert target is handle and request == s.request
            assert proof in (e.core, e.binding)
            s.proofs.append(proof)
            if s.changed:
                raise ArtifactBindingError("unconditional signature moved")

        def collect(target, core, *, setup_token, deadline):
            assert not held
            assert target is handle and core == e.core
            assert setup_token == token and deadline == s.cutoff
            s.collected.append(core)
            s.during()
            return s.receipts

        monkeypatch.setattr(boundary, "monotonic", lambda: s.now)
        monkeypatch.setattr(boundary, "require_evidence", evidence)
        s.prepare = lambda: boundary.prepare(handle, s.request, setup_token=token, deadline=s.cutoff, collect=collect)
        s.current = lambda: boundary.require_current(handle, s.request, setup_token=token, deadline=s.cutoff)
        return s

    return make


def _ask(monkeypatch, s):
    seen = []

    def agree(handle, question, *, deadline, **kwargs):
        assert handle is s.handle and deadline == s.cutoff
        seen.append(question)

    monkeypatch.setattr(agreement, "agree_or_refuse", agree)
    agreement.agree_sample(s.handle, s.request, deadline=s.cutoff)
    assert len(seen) == 1
    return seen[0]


def _issue(monkeypatch, worker, case, question, verify):
    """Use the real pending measurement, observing both checks at the file boundary."""
    from dgx_monarch.actor import dual_bake_use, dual_open, worker_env

    active = case.context["active_context"]
    row = case.receipts[worker.rank]
    worker._setup_generation = case.facts["setup_generation"]
    worker._active_worker_args = deepcopy(active["worker_args"])
    env = {"setup_generation": worker._setup_generation, "rank": worker.rank, "world": worker.world,
           "topology": worker.topology, "master_addr": "192.0.2.1", "master_port": 29500,
           "comfy_dir": "synthetic", "gpus_per_host": worker.world, "local_gpu_index": worker.rank}
    worker._setup_key = worker_env._setup_key(env, {})
    worker._dual_bake = dual_bake_use.Pending(lock=nullcontext(), clock=lambda: 1.0, nonce=lambda: row["nonce"])

    def capture(actor, *, specs, artifact_sets):
        assert actor is worker and specs == case.facts["specs"] and artifact_sets == case.facts["artifact_sets"]
        return actor.rank

    def identity(pair, *, core, receipt):
        assert pair == row["rank"] == receipt["rank"] and core == case.core
        return row["local_identity"]

    def check(actor, pair):
        assert pair == row["rank"]
        verify(actor, question[_BINDING], question["specs"])

    monkeypatch.setattr(dual_open, "capture", capture)
    monkeypatch.setattr(dual_open, "local_identity", identity)
    monkeypatch.setattr(dual_open, "check", check)
    assert dual_bake_use.prequote(worker, case.core) == row


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("supported", [True, False])
def test_price_and_sample_share_one_decision(stage, prices, monkeypatch, world, supported):
    s = stage(world)
    if not supported:
        s.receipts = None
    s.prepare()
    assert s.collected == [s.e.core] and CANDIDATE not in s.request
    assert s.request.get(IN_PLACE_BAKE_PROVEN, False) is supported
    assert s.request.get(_BINDING) == (s.e.binding if supported else None)
    s.current()
    if world == 1:
        return  # No ordinary multi-rank agreement required, but the same proof is owed.
    question = _ask(monkeypatch, s)
    assert question["specs"] == _projection(s.e.facts["specs"])
    assert question.get(_BINDING) == s.request.get(_BINDING)
    assert question["in_place_bake_proven"] is supported and question["rescue_consent"] is None
    assert CANDIDATE not in question
    original = deepcopy(question)

    def verify(worker, binding, specs):
        assert worker is prices.worker and binding == s.e.binding
        assert specs == _projection(s.e.facts["specs"])
        prices.events.append("verified")

    for rank in range(world):
        prices.worker.rank = rank
        if supported:
            _issue(monkeypatch, prices.worker, s.e, question, verify)
        prices.events.clear()
        asked = capacity_question.Question.for_rank(s.handle, question, rank)
        assert asked.in_place is supported and len(asked.loads) == 2
        reply = worker_capacity.quote(prices.worker, question)
        rows = reply["quotes"]
        assert [r["measured"]["bake"] for r in rows] == ["in_place" if supported else "classic"] * 2
        cost = rows[0]["measured"]["required_bytes"]
        assert rows[1]["measured"]["mem_available_bytes"] == 100 * _GIB - cost
        assert [event for event in prices.events if isinstance(event, tuple)] == [
            ("cond", supported, 0), ("uncond", supported, cost)]
        assert prices.events[0] == ("verified" if supported else "filter")
        if supported:
            assert prices.events[-1] == "verified"
            assert prices.events.count("verified") == 2
            assert prices.worker._dual_bake.current.quoted is True
        assert question == original
        answer = agreement._answer_from(rank, reply, 0.01, world=world, question=asked,
                                        slots=capacity_reply.requested_slots(question))
        assert not answer.silent and len(answer.quotes) == 2
    s.request["uncond_model"]["loras"].reverse()
    assert question == original


@pytest.mark.parametrize("fault", ["partial", "duplicate", "slot", "origin", "backend", "placement", "generation"])
def test_inconsistent_receipt_set_never_selects_a_price(stage, fault):
    s = stage()
    if fault == "partial":
        s.receipts = s.receipts[:1]
    elif fault == "duplicate":
        s.receipts = (s.receipts[0], s.receipts[0])
    else:
        field, bad = {"slot": ("slots", ["cond"]), "origin": ("render_id", "b" * 32),
                      "backend": ("backend", "mmap"), "placement": ("placement", "split"),
                      "generation": ("setup_generation", True)}[fault]
        s.receipts[1][field] = bad
    with pytest.raises(ArtifactBindingError):
        s.prepare()
    assert s.collected == [s.e.core] and _BINDING not in s.request


@pytest.mark.parametrize("fault", ["deadline", "generation", "strength", "policy", "signature"])
def test_prequote_rechecks_before_selection(stage, fault):
    s = stage()

    def change():
        if fault == "deadline":
            s.now = s.cutoff
        elif fault == "generation":
            s.handle.setup_generation += 1
        elif fault == "strength":
            s.request["uncond_model"]["loras"][0]["strength"] = 0.75
        elif fault == "policy":
            s.handle.active_worker_args["slab_weights"] = 0
        else:
            s.changed = True

    s.during = change
    error = {"deadline": TimeoutError, "generation": mesh_setup.StaleSetupGenerationError}
    error = error.get(fault, ArtifactBindingError)
    with pytest.raises(error):
        s.prepare()
    assert s.collected == [s.e.core] and _BINDING not in s.request


@pytest.mark.parametrize("fault", ["signature", "order", "artifact", "cohort", "fleet", "lost_flag", "replay"])
def test_cached_parity_never_substitutes_for_current_evidence(stage, monkeypatch, fault):
    s = stage()
    s.prepare()
    s.request["_dgxm_artifact_preflight"] = {"generation": 3, "worker_index": None}
    if fault == "signature":
        s.changed = True
    elif fault == "order":
        s.request["uncond_model"]["loras"].reverse()
    elif fault == "artifact":
        s.request["_dgxm_artifact_sets"][1]["digest"] = "f" * 64
    elif fault == "cohort":
        s.request["_dgxm_normal_residency_grant"] = {"capability": "unrelated"}
    elif fault == "fleet":
        s.request["_dgxm_fleet_job"] = True
    elif fault == "lost_flag":
        del s.request[IN_PLACE_BAKE_PROVEN]
    else:
        s.request["_dgxm_render_id"] = "b" * 32
    monkeypatch.setattr(agreement, "agree_or_refuse", lambda *_a, **_k: pytest.fail("stale price"))
    with pytest.raises(ArtifactBindingError):
        agreement.agree_sample(s.handle, s.request, deadline=s.cutoff)
    assert s.collected == [s.e.core]


@pytest.mark.parametrize("fault", ["order", "slot", "strength", "missing", "scheduler", "rescue",
                                   "lost_flag", "before", "after", "no_claim"])
def test_worker_refuses_before_filtering_or_returning_a_stale_price(stage, prices, monkeypatch, fault):
    s = stage()
    s.prepare()
    question = _ask(monkeypatch, s)
    if fault == "order":
        question["specs"].reverse()
    elif fault == "slot":
        question["specs"][1]["slot"] = "cond"
    elif fault == "strength":
        question["specs"][1]["loras"][0]["strength"] = True
    elif fault == "missing":
        question["specs"].pop()
    elif fault == "scheduler":
        question["sigma"] = {}
    elif fault == "rescue":
        question["rescue_consent"] = {}
    elif fault == "lost_flag":
        question["in_place_bake_proven"] = False
    elif fault == "no_claim":
        prices.fail = "uncond"

    def verify(worker, binding, specs):
        assert worker is prices.worker and binding == s.e.binding
        if fault == "before" or (fault == "after" and "filter" in prices.events):
            raise ArtifactBindingError("stale rank evidence")

    _issue(monkeypatch, prices.worker, s.e, question, verify)
    with pytest.raises(ArtifactBindingError):
        worker_capacity.quote(prices.worker, question)
    if fault in ("after", "no_claim"):
        assert "filter" in prices.events
    else:
        assert not prices.events


def test_committed_request_cannot_restart_prequote(stage):
    s = stage()
    s.prepare()
    with pytest.raises(ArtifactBindingError):
        s.prepare()
    assert s.collected == [s.e.core]


@pytest.mark.parametrize("fault", ["identity", "evidence", "lost"])
def test_driver_cannot_accept_a_quote_for_an_earlier_decision(stage, monkeypatch, fault):
    s = stage()
    s.prepare()
    received = []

    def answered(handle, question, *, deadline, **kwargs):
        assert handle is s.handle and deadline == s.cutoff
        received.append(question[_BINDING])
        if fault == "identity":
            s.request["_dgxm_render_id"] = "b" * 32
        elif fault == "evidence":
            s.changed = True
        else:
            del s.request[_BINDING]

    monkeypatch.setattr(agreement, "agree_or_refuse", answered)
    with pytest.raises(ArtifactBindingError):
        agreement.agree_sample(s.handle, s.request, deadline=s.cutoff)
    assert received == [s.e.binding] and s.collected == [s.e.core]
