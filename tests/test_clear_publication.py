"""Loader clear publication with deterministic handoffs and a private pending map."""
import sys
from collections import OrderedDict
from types import SimpleNamespace

import pytest

import dgx_monarch.consent_pending as pending
from dgx_monarch import (
    capacity_agreement,
    delivery_faults,
    driver_footprint,
    driver_unload,
    old_model,
    swap_credit,
)
from dgx_monarch.nodes import loader_preflight, old_model_clear, residency_record
from test_capacity_agreement import _FakeHandle, _reply
from test_capacity_old_model import NEW, _LiveHandle, _loader_rig
from test_loader_swap_credit import _held

_GIB = 2**30


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setattr(pending, "_PENDING", OrderedDict())
    monkeypatch.setattr(pending.consent_store, "memo_key", lambda kind, path, context, loras=(): path)
    monkeypatch.setattr(pending.consent_store, "identity_key", lambda kind, identity, context, loras=(): identity)
    monkeypatch.setattr(pending.consent_store, "file_identity", lambda path: path)
    monkeypatch.setattr(old_model_clear, "_local_path", lambda name: name)
    monkeypatch.setattr(pending, "raising_prompt_id", lambda: "original")
    yield
    pending.clear_all()
    residency_record.reset()
    loader_preflight.reset_memos()


def _install_handoff(monkeypatch, when, action):
    """Pause one outer registration. All nested reads and writes use the real lock."""
    lock = pending._PENDING_LOCK
    register = pending.register_pending
    visits = []
    active = False
    waits = 0

    def fire(point):
        if active and not visits and point == when:
            if lock.locked():
                pytest.fail("handoff while holding the registry lock")
            visits.append(point)
            action()

    class Boundary:
        def locked(self):
            return lock.locked()

        def __enter__(self):
            nonlocal waits
            if active and not visits:
                waits += 1
                fire(f"wait{waits}")
            return lock.__enter__()

        def __exit__(self, *args):
            return lock.__exit__(*args)

    def observe(*args, **kwargs):
        nonlocal active
        if active or visits:
            return register(*args, **kwargs)
        check = kwargs["clear_current"]

        def current():
            if lock.locked():
                pytest.fail("ownership check under pending lock")
            if waits:
                fire("validation")
            return check()

        active = True
        try:
            result = register(*args, **{**kwargs, "clear_current": current})
            fire("returned")
            return result
        finally:
            active = False

    monkeypatch.setattr(pending, "_PENDING_LOCK", Boundary())
    monkeypatch.setattr(pending, "register_pending", observe)
    return visits


def _worker(handle, arena):
    row = _held(f"resident{arena}.safetensors", 4, arena_gib=arena)
    transport = _FakeHandle(1, {0: dict(_reply(0, row, host="host0"), world=1)}, labels=("gpus",))
    handle.workers = transport.workers
    handle._await_or_evict = transport._await_or_evict
    return transport


@pytest.mark.parametrize("when", ["wait1", "validation", "wait2", "returned"])
@pytest.mark.parametrize("next_action", ["replace", "refresh", "dismiss"])
def test_loader_publication_while_the_mesh_changes(monkeypatch, tmp_path, store, when, next_action):
    """The second wait can only finish a publication that readers can already see."""
    residency_record.reset()
    collect = capacity_agreement.collect
    mesh = _loader_rig(monkeypatch, tmp_path, held_gib=4)
    monkeypatch.setattr(capacity_agreement, "collect", collect)
    monkeypatch.setattr(delivery_faults, "fleet_addresses", lambda _: [])
    monkeypatch.setenv(driver_unload.DRIVER_UNLOAD_DISABLE_ENV, "1")
    monkeypatch.delenv(swap_credit.DISABLE_ENV, raising=False)
    monkeypatch.setattr(loader_preflight, "_register_offer", lambda *_: None)
    monkeypatch.setattr(pending.consent_store, "MEMO_PATH", str(tmp_path / "memo.json"))
    path = tmp_path / NEW
    path.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(
        get_full_path=lambda *_: str(path), get_output_directory=lambda: str(tmp_path)))
    old, live = mesh.handle, _LiveHandle()
    first, second = _worker(old, 6), _worker(live, 7)
    published = when in ("wait2", "returned")
    observed = []
    newer = []

    def refuse():
        with pytest.raises(driver_footprint.DriverFootprintCapacityError) as failure:
            loader_preflight.preflight_loader_footprint(mesh, NEW, {}, None, slot="cond")
        return failure.value

    def handoff():
        observed.extend(pending.pending_cards())
        mesh.handle = live
        if next_action == "refresh":
            newer.append(refuse())
        elif next_action == "dismiss" and observed:
            pending.take_pending(NEW, observed[0]["id"])

    visits = _install_handoff(monkeypatch, when, handoff)
    error = refuse()
    assert visits == [when]
    assert bool(observed) == published
    assert first.events == [("send", 0), ("await", 0)]
    assert old_model.offer_of(error) is None and not isinstance(error, old_model.LoaderOldModelError)
    assert "resident6" not in str(error) and "DGXM_ALLOW_CLEAR_RETRY" not in str(error)
    if next_action == "refresh":
        assert second.events == first.events
        entry, = pending.pending_cards()
        assert entry["occurrences"] == 1 + int(published)
        assert "7.0 GiB" in entry["detail"]
        assert old_model_clear.bound_fleet(NEW) is live
        assert pending.peek_pending(NEW, entry["id"]).binding[1] is newer[0].offer
    elif published and next_action == "replace":
        assert pending.pending_cards() == observed
        assert old_model_clear.bound_fleet(NEW) is old
    else:
        assert not pending.pending_cards() and not pending.pending_count()
        assert old_model_clear.bound_fleet(NEW) is None


def _publish(label, *, key=NEW, current=None):
    box = old_model.ShortBox("this box", (label,), 47 * _GIB, 40 * _GIB, 10 * _GIB)
    offer = old_model.ClearOffer(key, (box,), 1, True, fleet=object())
    return old_model_clear.register_card(offer, old_model.LOADER_GUARD, current=current)


@pytest.mark.parametrize("action", [
    "stable", "reject", "exception", "interrupt", "refresh", "failed_refresh", "take",
    "expire", "clear", "limit", "wrong_prompt",
])
def test_an_unconfirmed_refresh_cannot_change_the_previous_card(monkeypatch, store, action):
    prior = _publish("prior")
    card_id = prior["id"]
    original = pending.peek_pending(NEW, card_id)
    old_binding = original.binding
    monkeypatch.setattr(pending, "raising_prompt_id", lambda: "next")
    monkeypatch.setattr(pending, "PENDING_LIMIT", 1)
    snapshots = []

    def intervene():
        snapshots.append(pending.pending_cards())
        assert pending.pending_count() == 1
        assert old_model_clear.is_clear_card(NEW, card_id)
        assert old_model_clear.bound_fleet(NEW) is old_binding[0]
        assert pending.peek_pending(NEW, card_id, "original").binding == old_binding
        if action == "refresh":
            _publish("newest")
        elif action == "failed_refresh":
            # The newer publisher also loses its proof after reserving the key.
            with monkeypatch.context() as nested:
                changed = _install_handoff(nested, "validation", lambda: None)
                assert _publish("rejected", current=lambda: not changed) is None
                assert changed == ["validation"]
        elif action == "take":
            assert pending.take_pending(NEW, card_id, "original").binding == old_binding
        elif action == "wrong_prompt":
            assert pending.take_pending(NEW, card_id, "different") is None
        elif action == "expire":
            monkeypatch.setattr(pending, "PENDING_TTL_S", -1)
            assert pending.pending_count() == 0
            monkeypatch.setattr(pending, "PENDING_TTL_S", 1800)
        elif action == "clear":
            pending.clear_all()
        elif action == "limit":
            _publish("different", key="other.safetensors")
        elif action == "exception":
            raise RuntimeError("the quote is unreadable")
        elif action == "interrupt":
            raise KeyboardInterrupt

    visits = _install_handoff(monkeypatch, "validation", intervene)
    if action == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            _publish("proposed", current=lambda: True)
        receipt = None
    else:
        receipt = _publish("proposed", current=lambda: action != "reject" or not visits)
    assert visits == ["validation"] and snapshots == [[prior]]
    if action in ("stable", "wrong_prompt"):
        assert receipt and receipt["id"] == card_id and receipt["occurrences"] == 2
        assert pending.peek_pending(NEW, card_id, "next").descriptor.detail == receipt["detail"]
    else:
        assert receipt is None
        if action in ("take", "expire", "clear"):
            assert not pending.pending_cards()
        elif action == "limit":
            assert [row["key"] for row in pending.pending_cards()] == ["other.safetensors"]
        elif action == "refresh":
            latest = pending.peek_pending(NEW, card_id)
            assert latest.occurrences == 2 and "newest" in latest.descriptor.detail
        else:
            assert pending.pending_cards() == [prior]
            assert pending.peek_pending(NEW, card_id).binding == old_binding


@pytest.mark.parametrize("action", ["take", "refresh", "clear", "evict"])
def test_a_visible_card_can_be_consumed_before_its_writer_returns(monkeypatch, store, action):
    snapshots = []
    monkeypatch.setattr(pending, "PENDING_LIMIT", 1)

    def read_then_act():
        card, = pending.pending_cards()
        snapshots.append(card)
        if action == "take":
            assert pending.take_pending(NEW, card["id"]).descriptor.detail == card["detail"]
        elif action == "refresh":
            _publish("next")
        elif action == "evict":
            _publish("other", key="other.safetensors")
        else:
            pending.clear_all()

    visits = _install_handoff(monkeypatch, "wait2", read_then_act)
    receipt = _publish("visible", current=lambda: True)
    assert visits == ["wait2"]
    assert receipt is None
    assert "visible" in snapshots[0]["detail"]
    if action == "refresh":
        latest, = pending.pending_cards()
        assert latest["id"] == snapshots[0]["id"] and latest["occurrences"] == 2
        assert "next" in latest["detail"]
    elif action == "evict":
        assert [card["key"] for card in pending.pending_cards()] == ["other.safetensors"]
    else:
        assert not pending.pending_cards()
