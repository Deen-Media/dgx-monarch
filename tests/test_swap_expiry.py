"""A swap quote is conditional on the Worker still holding the old model."""
import sys
from contextvars import copy_context
from dataclasses import replace
from types import SimpleNamespace

import pytest

import test_local_worker_demand as local
from dgx_monarch import (
    capacity_agreement,
    capacity_fit,
    driver_unload,
    mesh_safety,
    mesh_setup,
    restart_reattach,
    swap_credit,
)
from dgx_monarch.delivery_faults import WorkerDeliveryError
from dgx_monarch.nodes import (
    common,
    gate_capacity_stop,
    graph_load_price,
    loader_relief,
    pending_load_relief,
    reattach_retry,
    recycle_drain,
    render_preflight,
    residency_record,
)
from render_sessions_helpers import _stub_direct_submit
from test_driver_unload import DIT_BYTES, UNET, _h3_latent, _h3_need, _h3_request
from test_loader_swap_credit import _held, _shape, _stock_windows
from test_residency_doors import GATE_STOCK, _reply
from test_residency_status import _question
from topology_transition_helpers import _Endpoint, _Future, _handle, _ValueMesh, _Workers

_isolated, box, h3, _isolated_status = local._isolated, local.box, local.h3, local._isolated_status
_GIB = 2**30


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    pending_load_relief.reset()
    monkeypatch.setenv(driver_unload.DRIVER_UNLOAD_DISABLE_ENV, "1")
    monkeypatch.delenv(swap_credit.DISABLE_ENV, raising=False)
    monkeypatch.setattr(pending_load_relief, "relieve", lambda *args, **kwargs: None)
    yield
    pending_load_relief.reset()


def _answers(local_index, *, peer="b"):
    return [capacity_agreement.RankAnswer(
        i, host="actor" if i == local_index else peer, quotes=(_held("previous.safetensors", 2 if i == local_index else 4),))
        for i in range(2)]


@pytest.fixture(params=[("a", "b"), ("b", "a")])
def quoted(request, monkeypatch, h3, box):
    hosts = request.param
    binding, _ = _question(hosts)
    handle = h3.mesh.handle
    vars(handle).update(vars(binding.mesh.handle))
    handle.setup_generation = 3
    handle.workers = object()
    residency_record.note_unloaded()
    active = [handle]
    calls = []
    monkeypatch.setattr(recycle_drain, "attached_fleet", lambda _: active[0])

    def collect(current, request, world, **kwargs):
        calls.append(request)
        return _answers(hosts.index("a")) if len(calls) == 1 else []

    monkeypatch.setattr(capacity_agreement, "collect", collect)
    box.mem = _h3_need(weights=DIT_BYTES) - _GIB
    return h3, active, calls


def _render(model):
    return render_preflight.activation_footprint_preflight_for_request(
        model, _h3_request(), _h3_latent())


@pytest.mark.parametrize("route", ["render", "loader", "ceremony"])
@pytest.mark.parametrize("change", [
    "none", "generation", "replacement", "lost", "unloaded", "unanswered", "teardown", "cleanup",
])
def test_injected_change_while_naming_the_box_expires_the_answer(monkeypatch, quoted, change, route):
    """Deliberate injection after collect, before applying the price."""
    model, active, calls = quoted
    handle = model.mesh.handle
    original = graph_load_price.driver_box

    def label(mesh):
        value = original(mesh)
        if change == "generation":
            handle.setup_generation += 1
        elif change == "replacement":
            active[0] = SimpleNamespace(**vars(handle))
        elif change == "lost":
            active[0] = None
        elif change == "unloaded":
            residency_record.note_unloaded()
        elif change == "unanswered":
            residency_record.unload_unanswered()
        elif change == "teardown":
            handle.teardown_complete = True
        elif change == "cleanup":
            handle.setup_cleanup_state = object()
        return value

    monkeypatch.setattr(graph_load_price, "driver_box", label)
    if route == "loader":
        # 10 GiB file, 11 GiB staging and 5 GiB reserve. One GiB short.
        shape = _shape("minimax_h3", avail=25, file=10)
        result = loader_relief.relieve(
            shape, _stock_windows, mesh=model.mesh, unet_name=UNET, options={}, slot="cond")
        assert bool(result.credit) is (change == "none")
        assert result.fits is (change == "none")
        assert (result.asked is None) is (change != "none")
    else:
        def check():
            if route == "ceremony":
                gate_capacity_stop.ceremony_activation_preflight(model, _h3_request(), _h3_latent())
            else:
                _render(model)

        if change == "none":
            check()
        else:
            with pytest.raises(mesh_safety.StockLoadCapacityError):
                check()
    assert len(calls) == 1


def test_injected_drop_at_the_reading_cannot_add_bytes(monkeypatch, quoted, box):
    """Even an already handed-off credit has to hold when the price takes it."""
    model, _, calls = quoted
    original = swap_credit.credited
    fired = []

    def reading(value):
        if calls and not fired:
            fired.append(True)
            residency_record.note_unloaded()
        return original(value)

    monkeypatch.setattr(swap_credit, "credited", reading)
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        _render(model)
    assert fired and len(calls) == 1
    assert original(box.mem) == box.mem


@pytest.mark.parametrize("room", ["still_short", "recovered", "no_credit_needed"])
def test_a_recycle_after_the_price_only_requires_a_recheck_for_used_credit(quoted, box, room):
    model, _, calls = quoted
    if room == "no_credit_needed":
        box.mem += _GIB
    stamp = _render(model)
    assert len(calls) == int(room != "no_credit_needed")
    with residency_record.credited_at(stamp):
        recycle_drain.drop_residency_memos()
        box.mem += _GIB if room == "recovered" else 0
        if room == "still_short":
            with pytest.raises(mesh_safety.StockLoadCapacityError):
                render_preflight.price_again_after_drop(model, _h3_request(), _h3_latent())
            assert len(calls) == 2
        else:
            render_preflight.price_again_after_drop(model, _h3_request(), _h3_latent())
            assert len(calls) == int(room == "recovered")
    assert not residency_record.dropped_since_credit()


@pytest.mark.parametrize("outcome", ["adopt", "short", "pipeline_short", "recovered", "no_discount"])
def test_policy_push_between_price_and_dispatch(monkeypatch, tmp_path, h3, box, outcome):
    """Run the real setup and submit path with CPU-only endpoint replies."""
    monkeypatch.setattr(sys.modules["folder_paths"], "get_output_directory", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(common, "_maybe_auto_gate", lambda *args, **kwargs: "PASS")
    workers = _Workers([])
    reply = _reply() if outcome == "adopt" else _reply("cond")
    workers.apply_worker_args = _Endpoint(_Future(_ValueMesh([reply, reply])))
    handle, topo, _ = _handle(workers)
    events = []
    real_setup = mesh_setup.ensure_request_setup
    spec = _stub_direct_submit(monkeypatch, handle, lambda *args: events.append("dispatch") or args[-1])
    handle.world = 2
    mesh_setup.publish_worker_capabilities(handle, [
        {"host": "actor", "rank": rank, "world": 2} for rank in range(2)])
    handle.collect_sample = lambda *args, **kwargs: []
    mesh = replace(spec.mesh, topology_preset="uly2", sync_ulysses=True,
                   worker_args=dict(GATE_STOCK), auto_gate="off")
    model = replace(spec, mesh=mesh, unet_name=UNET)
    monkeypatch.setattr(common, "ensure_live", lambda current, **kwargs: current)
    monkeypatch.setattr(common, "resolve_topology", lambda *args, **kwargs: (topo, False, "test"))
    monkeypatch.setattr(mesh_setup, "release_sample", lambda future: None)
    monkeypatch.setattr(mesh_setup, "abandon_sample", lambda future: None)

    def setup(*args, **kwargs):
        token = real_setup(*args, **kwargs)
        events.append("setup")
        if outcome == "recovered":
            box.mem += _GIB
        return token

    def collect(*args, **kwargs):
        events.append("quote")
        return [] if "setup" in events else _answers(0, peer="actor")

    monkeypatch.setattr(mesh_setup, "ensure_request_setup", setup)
    monkeypatch.setattr(capacity_agreement, "collect", collect)
    # Explicit stock placement peaks above this sample, so that wall binds.
    peak = capacity_fit.stock_required_bytes(DIT_BYTES)
    assert peak > _h3_need(weights=DIT_BYTES)
    box.mem = peak - (0 if outcome == "no_discount" else _GIB)
    start = residency_record.drops()

    def render():
        return common.run_render(model, _h3_request(), _h3_latent(), cfg_value=1.0, steps_hint=2)

    if outcome in ("short", "pipeline_short"):
        with pytest.raises(mesh_safety.StockLoadCapacityError):
            if outcome == "pipeline_short":
                pipeline = common.RenderPipeline(depth=2)
                pipeline.push(model, _h3_request(), _h3_latent(), 1.0, 2)
                pipeline.drain()
            else:
                render()
        assert events == ["quote", "setup", "quote"]
        assert not residency_record.held(UNET)
    else:
        render()
        expected = [] if outcome == "no_discount" else ["quote"]
        assert events == [*expected, "setup", "dispatch"]
        assert residency_record.held(UNET)
    assert len(workers.apply_worker_args.calls) == 1
    assert (residency_record.drops() > start) is (outcome != "adopt")


def test_a_restarted_fleet_cannot_inherit_a_swap_from_the_previous_attempt(monkeypatch, quoted):
    model, active, calls = quoted
    stamp = _render(model)
    before = residency_record.drops()
    assert stamp == before
    new = SimpleNamespace(**vars(active[0]))
    new.workers = object()

    def heal(*args):
        active[0] = new
        return SimpleNamespace(handle=new, wall_s=0.0)

    monkeypatch.setattr(restart_reattach, "heal", heal)
    error = WorkerDeliveryError("[dgxm:C guard=cross_rank_capacity waivable=0] undeliverable")
    with residency_record.credited_at(stamp):
        with pytest.raises(mesh_safety.StockLoadCapacityError):
            reattach_retry.attempt_after_restart(
                lambda: pytest.fail("retry ran without room"), model.mesh.handle, error,
                model, _h3_request(), _h3_latent())
    assert residency_record.drops() > before
    assert len(calls) == 2
    assert not residency_record.dropped_since_credit()


def test_cancellation_retires_the_check_even_in_a_copied_context():
    with pytest.raises(KeyboardInterrupt):
        with swap_credit.applying(swap_credit.SwapCredit(10), current=lambda: True) as applied:
            copied = copy_context()
            assert copied.run(swap_credit.credited, 5) == 15
            raise KeyboardInterrupt
    assert applied.used and applied.current is None
    assert copied.run(swap_credit.credited, 5) == 5


@pytest.mark.parametrize("expire", [False, True])
@pytest.mark.parametrize(("route", "stage", "change"), [
    ("quoted", "window", "host"), ("quoted", "window", "generation"), ("quoted", "window", "drop"),
    ("quoted", "rescue", "host"), ("quoted", "rescue", "generation"), ("quoted", "rescue", "drop"),
    ("quoted", "gain", "replace"), ("quoted", "body", "doubt"),
    ("disabled", "gain", "generation"), ("no_slot", "body", "host"),
    ("uncredited", "rescue", "drop"), ("uncredited", "gain", "owner"),
    ("quoted", "gain", "newer"), ("quoted", "body", "retry"),
    ("quoted", "reply", "missing"), ("quoted", "reply", "bytes"),
    ("quoted", "reply", "name"), ("quoted", "reply", "bool"),
    ("quoted", "reply", "zero"), ("quoted", "reply", "missing_size"),
    ("quoted", "reply", "missing_required"), ("in_place", "body", "generation"),
])
def test_loader_clear_needs_the_current_answer(monkeypatch, tmp_path, expire, route, stage, change):
    """Exercise the real collector and card construction. Intercept publication itself."""
    from dgx_monarch import consent_pending, delivery_faults, driver_footprint, old_model
    from dgx_monarch.nodes import loader_preflight
    from test_capacity_agreement import _FakeHandle, _reply
    from test_capacity_old_model import NEW, _loader_rig, _stock
    from test_loader_swap_credit import LONGCAT

    collect = capacity_agreement.collect
    mesh = _loader_rig(monkeypatch, tmp_path, held_gib=4)
    monkeypatch.setattr(capacity_agreement, "collect", collect)
    monkeypatch.setattr(delivery_faults, "fleet_addresses", lambda _: [])
    path = tmp_path / NEW
    path.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(
        get_full_path=lambda *_: str(path), get_output_directory=lambda: str(tmp_path)))
    monkeypatch.setattr(loader_preflight, "_register_offer", lambda *_: None)
    cards = []
    monkeypatch.setattr(consent_pending, "register_pending", lambda card, **kw: cards.append(card))
    handle = mesh.handle
    row = _held(LONGCAT, 4, arena_gib=6)
    if route == "in_place":
        fit = capacity_fit.StockFit(True, True, 4 * _GIB, 200 * _GIB, credit_bytes=4 * _GIB)
        row = replace(_held(NEW, 4, arena_gib=6), checkpoint_bytes=4 * _GIB, measured=dict(fit.measured()))
    if route == "uncredited":
        fit = capacity_fit.StockFit(True, True, 1 * _GIB, 200 * _GIB)
        row = replace(_stock("fits", size_gib=1, avail_gib=200, resident=LONGCAT, resident_gib=4, arena_gib=6),
                      measured=dict(fit.measured()))
    if route == "disabled":
        monkeypatch.setenv(swap_credit.DISABLE_ENV, "1")
    reply = dict(_reply(0, row, host="host0"), world=1)
    if stage == "reply" and expire:
        data = reply["quotes"][0]
        if change == "missing":
            data["measured"] = None
        elif change == "name":
            data["measured"]["dropped"] = "different.safetensors"
        elif change == "bytes":
            data["measured"]["credit_bytes"] += 1
        elif change == "missing_required":
            del data["measured"]["required_bytes"]
        elif change == "missing_size":
            del data["resident_bytes"]
        else:
            data["measured"]["credit_bytes"] = 0 if change == "zero" else True
    transport = _FakeHandle(1, {0: reply}, labels=("gpus",))
    handle.workers = transport.workers
    handle._await_or_evict = transport._await_or_evict
    seen = []
    newer = []
    slot = "" if route == "no_slot" else "cond"

    def refuse():
        with pytest.raises(driver_footprint.DriverFootprintCapacityError) as failure:
            loader_preflight.preflight_loader_footprint(mesh, NEW, {}, None, slot=slot)
        return failure.value

    def boundary(name):
        if name != stage or seen:
            return
        seen.append(name)
        if not expire:
            return
        if change == "host":
            handle.worker_capabilities[0]["host"] = "other"
        elif change == "generation":
            handle.setup_generation += 1
        elif change == "replace":
            handle.workers = object()
        elif change == "owner":
            handle.owns_hosts = True
        elif change == "newer":
            residency_record.placed({"cond": "newer.safetensors"})
        elif change == "retry":
            handle.setup_generation += 1
            transport.replies[0] = dict(_reply(0, _held("later.safetensors", 4, arena_gib=7),
                                                host="host0"), world=1)
            newer.append(refuse())
        elif change == "drop":
            residency_record.note_unloaded()
        else:
            residency_record.unload_unanswered()

    windows = loader_preflight._windows

    def price(shape, *, slab):
        result = windows(shape, slab=slab)
        if shape.mem_available == 44 * _GIB:
            boundary("window")
        if slab and transport.events:
            boundary("rescue")
        return result

    def observe(function, name):
        def observed(*args, **kwargs):
            result = function(*args, **kwargs)
            boundary(name)
            return result
        return observed

    monkeypatch.setattr(loader_preflight, "_windows", price)
    monkeypatch.setattr(old_model, "rank_gain", observe(old_model.rank_gain, "gain"))
    monkeypatch.setattr(old_model, "card_body", observe(old_model.card_body, "body"))
    failure = refuse()
    retry = expire and change == "retry"
    assert transport.events == [("send", 0), ("await", 0)] * (2 if retry else 1)
    assert seen == ([] if stage == "reply" else [stage])
    if expire:
        assert not isinstance(failure, old_model.LoaderOldModelError)
        assert old_model.offer_of(failure) is None
        assert "DGXM_ALLOW_CLEAR_RETRY" not in str(failure)
        assert "longcat_image_bf16" not in str(failure)
        if retry:
            assert len(cards) == len(newer) == 1
            assert "7.0 GiB" in cards[0]["detail"]
            assert newer[0].offer.boxes[0].dropped == ("later",)
            assert newer[0].offer.boxes[0].gain_bytes == 11 * _GIB
        else:
            assert not cards
        if change == "newer":
            assert residency_record.held("newer.safetensors")
    else:
        assert isinstance(failure, old_model.LoaderOldModelError)
        assert [card["kind"] for card in cards] == ["clear-retry"]
        box, = failure.offer.boxes
        assert (box.required_bytes, box.available_bytes, box.gain_bytes) == (47 * _GIB, 40 * _GIB, 10 * _GIB)
        assert box.dropped == (("longcat_image_bf16",) if route == "quoted" else ())
        assert box.left_bytes == (6 * _GIB if route == "quoted" else 0)
        if route == "in_place":
            assert box.old_models == (old_model.display_name(NEW),)


@pytest.mark.parametrize("interleave", [False, True])
def test_refresh_publishes_the_binding_with_its_offer(monkeypatch, interleave):
    """Use a private map only. Pause the first caller just after it publishes."""
    from collections import OrderedDict

    from dgx_monarch import consent_pending, old_model
    from dgx_monarch.nodes import old_model_clear

    pending = OrderedDict()
    monkeypatch.setattr(consent_pending, "_PENDING", pending)
    monkeypatch.setattr(consent_pending.consent_store, "memo_key", lambda *_: "same")
    monkeypatch.setattr(consent_pending.consent_store, "identity_key", lambda *_: "same")
    monkeypatch.setattr(consent_pending.consent_store, "file_identity", lambda path: path)
    monkeypatch.setattr(old_model_clear, "_local_path", lambda name: name)
    register = consent_pending.register_pending
    seen = []

    def publish(name):
        short = old_model.ShortBox("this box", (name,), 47 * _GIB, 40 * _GIB, 10 * _GIB)
        offer = old_model.ClearOffer("new.safetensors", (short,), 1, True, fleet=object())
        seen.append(offer)
        return old_model_clear.register_card(offer, old_model.LOADER_GUARD)

    def observe(*args, **kwargs):
        result = register(*args, **kwargs)
        if interleave and len(seen) == 1:
            publish("second")
        return result

    monkeypatch.setattr(consent_pending, "register_pending", observe)
    first = publish("first")
    if not interleave:
        assert pending["same"].binding == (seen[0].fleet, seen[0])
        publish("second")
    entry, = pending.values()
    assert entry.id == first["id"] and entry.occurrences == 2
    assert "second" in entry.descriptor.detail
    assert entry.binding == (seen[1].fleet, seen[1])
