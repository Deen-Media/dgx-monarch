"""Only the latest load of a compatible base can earn a slot's memory credit."""
from dataclasses import replace

import pytest

import test_residency_record as record
import test_residency_rule as rule
from dgx_monarch import mesh_safety
from dgx_monarch.nodes import gate_capacity_stop, pending_load_relief
from dgx_monarch.nodes import residency_record as residency
from residency_status_helpers import ready_group, status_row
from test_driver_unload import UNET, _h3_latent

_isolated, box, _fresh = record._isolated, record.box, record._fresh
direct, h3 = record.direct, record.h3
CAST = {"weight_dtype": "fp8_e4m3fn"}
OPTIONS = {"weight_dtype": "default", "fp8_optimizations": False}
NORMALIZED = (("fp8_optimizations", "False"), ("weight_dtype", "default"))


def _answer(rank=0, *, slot="cond", name=UNET, options=(), evicted=()):
    models = {"cond": None, "uncond": None, "gpu_evicted": list(evicted)}
    if name:
        models[slot] = {"request_key": repr((name, options, (), "int8"))}
    return status_row(rank, 2, **models)


@pytest.mark.parametrize("outcome", ["success", "failed", "abandoned"])
def test_a_warm_dispatch_still_owns_its_result(direct, outcome):
    name = direct.spec.unet_name
    residency.placed({"cond": direct.spec})
    pending = record._submit(direct.spec)

    def collect(*args, **kwargs):
        if outcome == "failed":
            raise RuntimeError("reload failed")
        return []

    direct.handle.collect_sample = collect
    if outcome == "abandoned":
        pending.abandon()
    elif outcome == "failed":
        with pytest.raises(RuntimeError, match="reload failed"):
            pending.result()
    else:
        pending.result()
    questions = []
    credited, _ = residency.credit(name, lambda: questions.append(name) or [_answer(name=None)])
    assert credited == (outcome == "success")
    assert questions == ([] if credited else [name])


@pytest.mark.parametrize("slot", ["cond", "uncond"])
@pytest.mark.parametrize("synchronous", [False, True])
@pytest.mark.parametrize("present", [False, True])
def test_a_failed_reuse_requires_fresh_confirmation(slot, synchronous, present):
    slots = {slot: UNET}
    residency.placed(slots)
    if synchronous:
        with pytest.raises(RuntimeError, match="reload failed"), residency.loading(slots):
            raise RuntimeError("reload failed")
    else:
        residency.failed(residency.dispatched(slots))
    asked = []
    answer = _answer(slot=slot, name=UNET if present else None)
    assert not residency.held(UNET, slot)
    assert residency.credit(UNET, lambda: asked.append(slot) or [answer], slot) == (present, "")
    assert asked == [slot]
    assert residency.held(UNET, slot) == present


@pytest.mark.parametrize("slot", ["cond", "uncond"])
@pytest.mark.parametrize("latest", [UNET, record.OTHER])
@pytest.mark.parametrize("newest_first", [False, True])
@pytest.mark.parametrize("latest_succeeds", [False, True])
def test_only_the_latest_dispatch_can_settle_the_slot(slot, latest, newest_first, latest_succeeds):
    older = residency.dispatched({slot: UNET})
    newer = residency.dispatched({slot: latest})
    success, failure = (newer, older) if latest_succeeds else (older, newer)
    if newest_first == latest_succeeds:
        residency.settled(success)
        residency.failed(failure)
    else:
        residency.failed(failure)
        residency.settled(success)
    assert residency.held(latest, slot) == latest_succeeds
    if latest != UNET:
        assert not residency.held(UNET, slot)
    if not latest_succeeds:
        assert residency.credit(latest, lambda: None, slot) == (False, residency.DOUBT_NOTE)


@pytest.mark.parametrize("event", ["drop", "unanswered", "replacement", "failed reuse"])
def test_an_older_synchronous_return_cannot_undo_a_later_event(event):
    with residency.loading({"cond": UNET}):
        if event == "drop":
            residency.note_unloaded()
        elif event == "unanswered":
            residency.unload_unanswered()
        elif event == "replacement":
            residency.settled(residency.dispatched({"cond": record.OTHER}))
        else:
            residency.failed(residency.dispatched({"cond": UNET}))
    assert not residency.held(UNET)
    assert residency.unloaded() == (event == "drop")
    assert residency.held(record.OTHER) == (event == "replacement")
    if event in ("unanswered", "failed reuse"):
        assert residency.credit(UNET, lambda: None) == (False, residency.DOUBT_NOTE)


@pytest.mark.parametrize("event", ["drop", "replacement", "failed reuse"])
def test_a_status_answer_cannot_restore_an_older_slot(event):
    residency.failed(residency.dispatched({"cond": UNET}))

    def answer():
        if event == "drop":
            residency.note_unloaded()
        elif event == "replacement":
            residency.placed({"cond": {"unet_name": UNET, "options": CAST}})
        else:
            residency.failed(residency.dispatched({"cond": UNET}))
        return [_answer()]

    assert not residency.credit(UNET, answer)[0]
    assert not residency.held(UNET)
    if event == "failed reuse":
        assert residency.credit(UNET, lambda: None) == (False, residency.DOUBT_NOTE)


@pytest.mark.parametrize("loaded,requested", [(CAST, {}), ({}, CAST)])
@pytest.mark.parametrize("doubt", [True, False])
def test_a_dtype_switch_alone_costs_a_reload(monkeypatch, h3, loaded, requested, doubt):
    residency.placed({"cond": replace(h3, options=loaded)})
    if doubt:
        residency.unload_unanswered()
        normalized = tuple(sorted(loaded.items()))
        ready_group(h3.mesh.handle)
        h3.mesh.handle.call_all = lambda *a, **kw: [
            _answer(rank, options=normalized) for rank in range(2)]
    model = replace(h3, options=requested)
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        rule._render(model)
    assert pending_load_relief.load_pending(model, None)
    assert not residency.held(UNET, options=requested)
    request = rule._sampler_request(monkeypatch, model)
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        gate_capacity_stop.ceremony_activation_preflight(model, request, _h3_latent())


@pytest.mark.parametrize("event", ["failure", "abandon"])
def test_a_doubtful_warm_model_cannot_skip_relief_or_the_gate(monkeypatch, direct, event, h3):
    request = rule._sampler_request(monkeypatch, h3)
    spec = replace(direct.spec, unet_name=UNET)
    residency.placed({"cond": spec})
    pending = record._submit(spec)
    if event == "abandon":
        pending.abandon()
    else:
        def failed(*args, **kwargs):
            raise RuntimeError("collection failed")

        direct.handle.collect_sample = failed
        with pytest.raises(RuntimeError, match="collection failed"):
            pending.result()
    ready_group(h3.mesh.handle)
    h3.mesh.handle.call_all = lambda *a, **kw: [_answer(rank, name=None) for rank in range(2)]
    assert pending_load_relief.load_pending(spec, None)
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        gate_capacity_stop.ceremony_activation_preflight(h3, request, _h3_latent())
    assert "cond" not in residency._SLOTS



@pytest.mark.parametrize("site", ["render", "gate", "relief"])
@pytest.mark.parametrize("options", [{}, {"weight_dtype": "default"}, dict(reversed(OPTIONS.items()))])
def test_each_check_compares_the_normalized_base_options(monkeypatch, h3, site, options):
    residency.placed({"cond": replace(h3, options=OPTIONS)})
    model = replace(h3, options=options)
    matches = options == OPTIONS
    if site == "relief":
        assert pending_load_relief.load_pending(model, None) == (not matches)
        return
    if site == "gate":
        request = rule._sampler_request(monkeypatch, model)

        def check():
            gate_capacity_stop.ceremony_activation_preflight(model, request, _h3_latent())
    else:
        def check():
            rule._render(model)

    if matches:
        check()
    else:
        with pytest.raises(mesh_safety.StockLoadCapacityError):
            check()


@pytest.mark.parametrize("slot", ["cond", "uncond"])
def test_a_cast_in_either_slot_does_not_earn_default_credit(slot):
    residency.placed({slot: {"unet_name": UNET, "options": CAST}})
    assert not residency.held(UNET, slot)
    residency.unload_unanswered()
    answer = _answer(slot=slot, options=(("weight_dtype", "fp8_e4m3fn"),))
    assert not residency.credit(UNET, lambda: [answer], slot)[0]


@pytest.mark.parametrize("answer", [
    [_answer(), _answer(1)],
    [_answer(options=NORMALIZED), _answer(1, options=NORMALIZED)],
    [_answer(options=NORMALIZED)],
    [_answer(options=NORMALIZED), _answer(options=NORMALIZED)],
    [_answer(options=NORMALIZED), _answer(2, options=NORMALIZED)],
    [_answer(options=NORMALIZED), _answer(1)],
    [_answer(options=NORMALIZED), _answer(1, slot="uncond", options=NORMALIZED)],
    [_answer(options=NORMALIZED), _answer(1, options=NORMALIZED, evicted=("cond",))],
    [_answer(options=NORMALIZED), _answer(1, options="invalid")],
    [_answer(options=NORMALIZED), _answer(1, name=None)],
], ids=["default", "match", "partial", "duplicate", "wrong-rank", "split", "other-slot",
        "evicted", "bad-options", "empty"])
def test_a_warm_retry_needs_all_local_ranks_to_confirm_the_options(monkeypatch, h3, answer):
    ready_group(h3.mesh.handle)
    # The endpoint answers status only. Isolate the first price from the
    # optional cache trim and its retry after a refusal.
    monkeypatch.setattr("dgx_monarch.driver_unload.trimmable", lambda handle: False)
    model = replace(h3, options=dict(reversed(OPTIONS.items())))
    slots = {"cond": replace(h3, options=OPTIONS)}
    residency.placed(slots)
    residency.failed(residency.dispatched(slots))
    asks = []
    model.mesh.handle.call_all = lambda method, **kw: asks.append(method) or answer
    if answer == [_answer(options=NORMALIZED), _answer(1, options=NORMALIZED)]:
        rule._render(model)
        rule._render(model)
        with pytest.raises(mesh_safety.StockLoadCapacityError):
            rule._render(h3)
    else:
        with pytest.raises(mesh_safety.StockLoadCapacityError):
            rule._render(model)
    assert asks == ["status"]


@pytest.mark.parametrize("site", ["gate", "relief"])
@pytest.mark.parametrize("options", [(), (("weight_dtype", "fp8_e4m3fn"),)])
def test_early_checks_confirm_a_doubtful_model_once(monkeypatch, h3, box, site, options):
    request = rule._sampler_request(monkeypatch, h3)
    residency.failed(residency.dispatched({"cond": UNET}))
    calls = []

    def status(method, **kwargs):
        calls.append(method)
        return [_answer(rank, options=options) for rank in range(2)]

    ready_group(h3.mesh.handle)
    h3.mesh.handle.call_all = status
    box.mem = 100 * 2**30
    pending = []

    def relief(model, request, **kwargs):
        pending.append(pending_load_relief.load_pending(model, kwargs["weights_loaded"]))

    monkeypatch.setattr(pending_load_relief, "relieve", relief)
    for _ in range(2):
        if site == "gate":
            gate_capacity_stop.ceremony_activation_preflight(h3, request, _h3_latent())
        else:
            # The render asks once before relief. Relief reads that answer
            # and never makes a second status call on its own.
            rule._render(h3)
    assert pending == [bool(options), bool(options)]
    assert calls == ["status"]


@pytest.mark.parametrize("slot", ["cond", "uncond"])
def test_confirming_a_cast_restores_only_the_matching_credit(slot):
    residency.failed(residency.dispatched({slot: {"unet_name": UNET, "options": CAST}}))
    status = _answer(slot=slot, options=(("weight_dtype", "fp8_e4m3fn"),))
    assert residency.credit(UNET, lambda: [status], slot, options=CAST) == (True, "")
    assert residency.held(UNET, slot, options=CAST)
    assert not residency.held(UNET, slot)


@pytest.mark.parametrize("key", [
    (UNET,), [UNET, (), (), "int8"], (UNET, {}, (), "int8"),
    (UNET, (), (None,), "int8"), (UNET, (), (), ""),
])
def test_a_parseable_name_alone_does_not_prove_the_base_key(key):
    residency.failed(residency.dispatched({"cond": UNET}))
    row = _answer()
    row["models"]["cond"]["request_key"] = repr(key)
    assert not residency.credit(UNET, lambda: [row])[0]
