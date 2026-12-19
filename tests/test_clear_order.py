"""A completed registry read orders the next validation of a loader offer."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from dgx_monarch import capacity_agreement, delivery_faults, driver_footprint, driver_unload, old_model, swap_credit
from dgx_monarch import consent_pending as pending
from dgx_monarch import consent_publication as publication
from dgx_monarch.nodes import loader_preflight, old_model_clear, residency_record
from test_capacity_old_model import _LiveHandle, _loader_rig, _rig  # noqa: F401
from test_clear_publication import NEW, _publish, _worker, store  # noqa: F401


def _suspend(monkeypatch, side, pause):
    """Intercept one real signal after the writer has sampled its timestamp."""
    class Signal(deque):
        def append(self, stamp):
            if pending._PENDING_LOCK.locked():
                pytest.fail("validator signalled under the pending lock")
            if side == "before":
                pause(self)
            super().append(stamp)
            if side == "after":
                pause(self)

    monkeypatch.setattr(publication, "deque", Signal)


def _snapshot():
    return [(row, pending.peek_pending(row["key"], row["id"]).binding)
            for row in pending.pending_cards()]


@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize("initial", ["empty", "refresh", "full"])
@pytest.mark.parametrize("reader", ["list", "count", "lookup", "wrong_prompt", "auto"])
@pytest.mark.usefixtures("store")
def test_a_completed_read_orders_the_publication(monkeypatch, side, initial, reader):
    monkeypatch.setattr(pending, "PENDING_LIMIT", 2)
    if initial == "refresh":
        _publish("prior")
    if initial == "full":
        _publish("first", key="first")
        _publish("second", key="second")
    original = _snapshot()
    token = original[0][0]["id"] if original else "absent"
    monkeypatch.setattr(pending, "raising_prompt_id", lambda: "new")
    suspended, resume, expired = Event(), Event(), Event()
    checks = []

    def still_current():
        checks.append(expired.is_set())
        return not checks[-1]

    def pause(signal):
        suspended.set()
        if not resume.wait(10):
            pytest.fail("reader did not finish")

    _suspend(monkeypatch, side, pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(_publish, "proposed", current=still_current)
        try:
            assert suspended.wait(10)
            expired.set()
            if reader == "list":
                rows = pending.pending_cards()
                if side == "before":
                    assert rows == [card for card, _ in original]
            elif reader == "count":
                expected = 1 if not original and side == "after" else len(original)
                assert pending.pending_count() == expected
            elif reader == "lookup":
                match = pending.peek_pending(NEW, token, "original")
                assert bool(match) == (initial == "refresh" and side == "before")
            elif reader == "wrong_prompt":
                assert pending.take_pending(NEW, token, "wrong") is None
            else:
                assert pending.clear_auto_eligible() == 0
        finally:
            resume.set()
        result = task.result(timeout=10)

    final = _snapshot()
    assert not pending._CHECKING
    if side == "before":
        assert result is None and final == original and checks[-1]
    else:
        assert not any(checks)
        card, binding = final[-1]
        assert result == card and card["prompt_id"] == "new"
        assert binding[0] is binding[1].fleet and "proposed" in card["detail"]
        assert card["occurrences"] == (2 if initial == "refresh" else 1)
        if initial == "refresh":
            assert token == card["id"] and binding[0] is not original[0][1][0]
        if initial == "full":
            assert final[0] == original[1]


@pytest.mark.parametrize("arrival", ["independent", "replace", "read", "repeat"])
@pytest.mark.usefixtures("store")
def test_a_late_approval_must_revalidate_only_its_own_reservation(monkeypatch, arrival):
    monkeypatch.setattr(pending, "PENDING_LIMIT", 2)
    _publish("first", key="first")
    checks = []
    signals = []

    def current():
        if NEW in pending._CHECKING:
            checks.append(True)
        return True

    def pause(signal):
        if signals and arrival != "repeat":
            return
        signals.append(signal)
        if len(signals) > 8:
            pytest.fail("unbounded revalidation")
        if arrival == "independent":
            assert _publish("second", key="second", current=lambda: True)
        elif arrival == "replace":
            for i in range(40):
                assert _publish(f"owner{i}", current=lambda: True)
        else:
            assert pending.pending_count() == 1

    _suspend(monkeypatch, "before", pause)
    receipt = _publish("last", current=current)
    assert not pending._CHECKING
    assert all(len(queue) <= 1 and all(type(item) is float for item in queue) for queue in signals)
    rows = pending.pending_cards()
    if arrival == "repeat":
        assert 1 < len(checks) <= 8 and receipt is None
        assert [card["key"] for card in rows] == ["first"]
    elif arrival == "replace":
        assert receipt is None and len(checks) == 1
        assert rows[-1]["occurrences"] == 40 and "owner39" in rows[-1]["detail"]
    else:
        assert len(checks) == 2 and receipt == rows[-1]
        expected = "second" if arrival == "independent" else "first"
        assert [card["key"] for card in rows] == [expected, NEW]
        assert receipt["occurrences"] == 1


@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.usefixtures("store")
def test_cancellation_at_the_signal_respects_visibility(monkeypatch, side):
    original = _publish("prior")
    observed = []

    def pause(signal):
        observed.extend(_snapshot())
        raise KeyboardInterrupt

    _suspend(monkeypatch, side, pause)
    with pytest.raises(KeyboardInterrupt):
        _publish("next", current=lambda: True)
    assert not pending._CHECKING and _snapshot() == observed
    assert (observed[0][0] == original) == (side == "before")


@pytest.mark.parametrize("action", ["take", "expire", "replace", "clear", "evict", "reject"])
@pytest.mark.usefixtures("store")
def test_a_retry_cannot_undo_a_terminal_action(monkeypatch, action):
    monkeypatch.setattr(pending, "PENDING_LIMIT", 1)
    prior = _publish("prior")
    checks = []

    def current():
        if NEW not in pending._CHECKING:
            return True
        checks.append(True)
        if len(checks) == 1:
            assert pending.pending_cards() == [prior]
        elif action == "take":
            assert pending.take_pending(NEW, prior["id"]) is not None
        elif action == "expire":
            with monkeypatch.context() as expired:
                expired.setattr(pending, "PENDING_TTL_S", -1)
                assert not pending.pending_count()
        elif action == "clear":
            pending.clear_all()
        elif action == "replace":
            assert _publish("replacement")
        elif action == "evict":
            assert _publish("other", key="other")
        else:
            return False
        return True

    receipt = _publish("late", current=current)
    assert len(checks) == 2 and receipt is None and not pending._CHECKING
    rows = pending.pending_cards()
    if action == "reject":
        assert rows == [prior]
    elif action == "replace":
        assert len(rows) == 1 and "replacement" in rows[0]["detail"] and rows[0]["occurrences"] == 2
    elif action == "evict":
        assert [card["key"] for card in rows] == ["other"]
    else:
        assert not rows


@pytest.mark.parametrize("change", ["handle", "generation", "unload", "placement"])
@pytest.mark.parametrize("initial", ["empty", "refresh", "full"])
@pytest.mark.usefixtures("_rig", "store")
def test_loader_rechecks_after_a_completed_panel_read(monkeypatch, tmp_path, change, initial):
    residency_record.reset()
    collect = capacity_agreement.collect
    mesh = _loader_rig(monkeypatch, tmp_path, held_gib=4)
    monkeypatch.setattr(capacity_agreement, "collect", collect)
    monkeypatch.setattr(delivery_faults, "fleet_addresses", lambda _: [])
    monkeypatch.setenv(driver_unload.DRIVER_UNLOAD_DISABLE_ENV, "1")
    monkeypatch.delenv(swap_credit.DISABLE_ENV, raising=False)
    monkeypatch.setattr(loader_preflight, "_register_offer", lambda *_: None)
    monkeypatch.setattr(pending, "PENDING_LIMIT", 1)
    if initial != "empty":
        assert _publish("stable", key=NEW if initial == "refresh" else "other")
    before = _snapshot()
    owner = old_model_clear.bound_fleet(NEW)
    monkeypatch.setattr(pending, "raising_prompt_id", lambda: "new")
    backend = _worker(mesh.handle, 6)
    observations = []

    def pause(signal):
        if change == "handle":
            mesh.handle = _LiveHandle()
        elif change == "generation":
            mesh.handle.setup_generation += 1
        elif change == "unload":
            residency_record.note_unloaded()
        else:
            residency_record.placed({"cond": "other.safetensors"})
        observations.append(old_model_clear.bound_fleet(NEW))

    _suspend(monkeypatch, "before", pause)
    with pytest.raises(driver_footprint.DriverFootprintCapacityError) as error:
        loader_preflight.preflight_loader_footprint(mesh, NEW, {}, None, slot="cond")
    assert backend.events == [("send", 0), ("await", 0)]
    assert not isinstance(error.value, old_model.LoaderOldModelError)
    assert old_model.offer_of(error.value) is None and "resident6" not in str(error.value)
    assert observations == [owner] and old_model_clear.bound_fleet(NEW) is owner
    assert _snapshot() == before and not pending._CHECKING
