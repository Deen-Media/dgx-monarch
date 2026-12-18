"""Dispatch ownership at the independent wave, scheduler and eager load boundaries."""

from types import SimpleNamespace

import pytest

from dgx_monarch.nodes import fleet_jobs, pending_load_relief, sigma_load
from dgx_monarch.nodes import residency_record as record

ROUTES = ("wave", "scheduler", "provisional")
NAME = "current"
OPTIONS = {"weight_dtype": "fp8_e4m3fn"}


class Interrupted(BaseException):
    pass


class _Scope:
    active = False

    def __enter__(self):
        assert not self.active
        self.active = True

    def __exit__(self, *_):
        self.active = False


class _Store(dict):
    fault = None

    def __setitem__(self, slot, value):
        if self.fault and slot == "cond" and value.state == record.HOLDS and value.token is None:
            point, error = self.fault
            self.fault = None
            if point == "after":
                super().__setitem__(slot, value)
            raise error
        super().__setitem__(slot, value)


@pytest.fixture
def case(monkeypatch):
    scope, store = _Scope(), _Store()
    monkeypatch.setattr(record, "_SLOTS", store)
    monkeypatch.setattr(record, "_LOCK", scope)
    monkeypatch.setattr(record, "_UNLOADED", False)
    monkeypatch.setattr(record, "_DROPS", 0)
    return SimpleNamespace(
        spec={"unet_name": NAME, "options": OPTIONS.copy()}, error=Interrupted(),
        scope=scope, store=store, events=[], assignment=None, reject=False,
    )


def _credit(ask, options=OPTIONS):
    return record.credit(NAME, ask, options=options)


def _unexpected():
    pytest.fail("an in-flight or proven record must not ask for status")


def _in_flight():
    assert not record.held(NAME, options=OPTIONS)
    assert _credit(_unexpected) == (False, "")


def _earned():
    assert record.held(NAME, options=OPTIONS)
    assert _credit(_unexpected) == (True, "")
    assert _credit(_unexpected, {}) == (False, "")


def _unanswered(case):
    calls = []

    def ask():
        assert not case.scope.active
        calls.append(1)

    assert not record.held(NAME, options=OPTIONS)
    assert _credit(ask) == (False, record.DOUBT_NOTE)
    assert calls == [1]


def _producer(case):
    assert not case.scope.active
    case.events.append("entered")
    _in_flight()
    if case.reject:
        raise case.error
    case.events.append("reply")


def _wave(case):
    class Wave(fleet_jobs.WaveResidency):
        def __setattr__(self, key, value):
            if key == "token" and value is not None and case.assignment is not None:
                case.written = value
                if case.assignment == "after":
                    super().__setattr__(key, value)
                raise case.error
            super().__setattr__(key, value)

    handle = SimpleNamespace(
        world=1, workers=object(), setup_generation=2, worker_args_key=(), owns_hosts=False,
        setup_key=(1, 1, 1, 1, False, 1, "TORCH_FLASH", True, "fleet"),
        worker_capabilities=[{"host": "virtual", "rank": 0, "world": 1}],
    )
    case.wave = Wave((0,), 1, case.spec, handle)
    case.wave.dispatch(0)
    _producer(case)
    case.wave.confirm(0, {"host": "virtual", "rank": 0})
    assert case.wave.confirmed == {0}
    case.wave.finish()


def _scheduler(case, monkeypatch):
    # Use the real compute path and its setup, locality and ownership branches.
    # Neither agreement nor parsing a returned grid requires a live actor here.
    mesh = SimpleNamespace(attention="TORCH_FLASH", sync_ulysses=True)
    topo = SimpleNamespace(ulysses=1, ring=1, cfg=1, dp=1, fsdp=False, world=1)
    auth = SimpleNamespace(model_request=case.spec, residency_mode="stock", residency_grant=None,
                           worker_args={})
    setup = sigma_load.mesh_setup
    token = setup.SetupToken(2, setup.nccl_setup_key(topo, mesh.attention, True), ())
    monkeypatch.setattr(sigma_load, "mesh_setup", SimpleNamespace(
        SetupToken=setup.SetupToken, nccl_setup_key=setup.nccl_setup_key,
        ensure_request_setup=lambda *args: token, current_setup_token=lambda h: token))
    monkeypatch.setattr(sigma_load, "_authorize", lambda *args: (auth, mesh.attention))
    monkeypatch.setattr(sigma_load, "box_names", SimpleNamespace(local_actor_indices=lambda h: (0,)))
    price = SimpleNamespace(skipped=(), require_current=lambda *args, **kwargs: None,
                            wire=lambda: {"operation": "virtual"})
    monkeypatch.setattr(sigma_load, "capacity_agreement", SimpleNamespace(
        agree_sigma_load=lambda *args, **kwargs: price))
    reply = object()

    def dispatch(endpoint, spec, *args, **kwargs):
        assert endpoint == "compute_sigmas" and spec is case.spec
        assert kwargs["setup_token"] is token
        _producer(case)
        return reply

    def parse(handle, replies, current, quoted, operation, *args):
        assert replies is reply and current is token and quoted is price and operation == "virtual"
        _in_flight()
        return reply, {0}

    monkeypatch.setattr(sigma_load, "_schedule", parse)
    handle = SimpleNamespace(call_all=dispatch, _verify_request_artifacts=lambda request: None)
    assert sigma_load.compute(handle, SimpleNamespace(mesh=mesh), topo, "virtual", 2, 1.0) is reply


def _run(case, route, monkeypatch):
    if route == "wave":
        _wave(case)
    elif route == "scheduler":
        _scheduler(case, monkeypatch)
    else:
        # Loader residency stays provisional through its certificate check.
        with record.loading({"cond": case.spec}, provisional=True):
            _producer(case)
            _in_flight()


def _interrupt(case, route, monkeypatch, expected):
    with pytest.raises(Interrupted) as caught:
        _run(case, route, monkeypatch)
    assert caught.value is case.error
    assert not case.scope.active
    assert case.events == expected


@pytest.mark.parametrize("point", ["before", "after"])
def test_wave_adopts_its_own_assignment(case, monkeypatch, point):
    case.assignment = point
    _interrupt(case, "wave", monkeypatch, [])
    assert case.wave.token is (case.written if point == "after" else None)
    # Inspect before the outer Fleet error path gets a chance to call finish.
    _unanswered(case)
    case.wave.finish()
    _unanswered(case)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("event", ["none", "unload", "same", "independent", "after unload"])
def test_lost_return_cannot_claim_a_successor(case, monkeypatch, route, event):
    publish = record.dispatched
    claims = []

    def lose(*args, **kwargs):
        first = publish(*args, **kwargs)
        assert first is not None and not case.scope.active
        claims.append(first)
        _in_flight()
        if event in ("unload", "after unload"):
            record.note_unloaded()
        if event in ("same", "independent", "after unload"):
            later = publish({"cond": case.spec}, independent=event == "independent")
            assert later is not None and later is not first
            claims.append(later)
        raise case.error

    monkeypatch.setattr(record, "dispatched", lose)
    _interrupt(case, route, monkeypatch, [])
    assert len(claims) == (1 if event in ("none", "unload") else 2)
    if route == "wave":
        assert case.wave.token is None
        case.wave.finish()
    # No caller received the original dispatch. Do not supply it to cleanup.
    if event == "none":
        _unanswered(case)
    elif event == "unload":
        assert record.unloaded() and not case.store
        assert _credit(_unexpected) == (False, "")
    else:
        assert case.store["cond"].token is claims[1]
        if event == "independent":
            _in_flight()
        else:
            _earned()
        record.settled(claims[1])
        _earned()
        assert not record.unloaded()


@pytest.mark.parametrize("route", ROUTES)
def test_uncertain_attempt_needs_confirmation(case, monkeypatch, route):
    case.reject = True
    _interrupt(case, route, monkeypatch, ["entered"])
    if route == "wave":
        # Unlike a lost assignment this failure belongs to the wave owner.
        _in_flight()
        case.wave.finish()
    _unanswered(case)
    key = repr((NAME, tuple(OPTIONS.items()), (), "stock"))
    row = {"models": {"gpu_evicted": [], "cond": {"request_key": key}}}
    assert _credit(lambda: [row]) == (True, "")
    _earned()


@pytest.mark.parametrize("route", ROUTES)
def test_option_interruption_preserves_a_reentrant_owner(case, monkeypatch, route):
    class Options(dict):
        def items(self):
            assert not case.scope.active
            case.successor = record.dispatched({"cond": {"unet_name": NAME, "options": OPTIONS}})
            raise case.error

    case.spec["options"] = Options(OPTIONS)
    _interrupt(case, route, monkeypatch, [])
    assert case.store["cond"].token is case.successor
    record.settled(case.successor)
    _earned()


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("point", ["before", "after"])
@pytest.mark.parametrize("unloaded", [False, True])
def test_interrupted_settlement_after_a_confirmed_reply(case, monkeypatch, route, point, unloaded):
    if unloaded:
        record.note_unloaded()
    case.store.fault = point, case.error
    _interrupt(case, route, monkeypatch, ["entered", "reply"])
    assert case.store.fault is None
    if route == "wave":
        # Fleet retries finish when its first finish raises. Observe the state
        # before that retry separately from the fully confirmed wave afterward.
        if point == "before":
            _in_flight()
        else:
            _earned()
        case.wave.finish()
        _earned()
    elif point == "after":
        _earned()
    else:
        _unanswered(case)
    # A committed placement and the pending-load decision must agree. A
    # pre-store failure can remain uncertain until the owner confirms it.
    held = record.held(NAME, options=OPTIONS)
    model = SimpleNamespace(unet_name=NAME, options=OPTIONS)
    assert pending_load_relief.load_pending(model, None) is (not held)


@pytest.mark.parametrize("route", ROUTES)
def test_complete_load_after_an_unload_clears_the_pending_decision(case, monkeypatch, route):
    model = SimpleNamespace(unet_name=NAME, options=OPTIONS)
    record.note_unloaded()
    assert pending_load_relief.load_pending(model, None)
    _run(case, route, monkeypatch)
    assert case.events == ["entered", "reply"]
    _earned()
    assert not record.unloaded()
    assert not pending_load_relief.load_pending(model, None)
