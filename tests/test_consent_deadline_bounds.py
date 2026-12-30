"""Event-driven deadline bounds for consent accept, standing toggles, and clear-retry."""
from __future__ import annotations

import asyncio
import os
import threading
import time
from types import SimpleNamespace

import pytest

from dgx_monarch import consent_memo_file, consent_pending, consent_store, old_model, runtime_provenance
from dgx_monarch.gate_ledger import LEDGER_NAME
from dgx_monarch.nodes import consent_routes, consent_standing, old_model_clear, recycle_drain
from test_consent_endpoints import _build_client, _checkpoint, _descriptor, _held_flock, _post


@pytest.fixture(autouse=True)
def _isolated_consent(tmp_path, monkeypatch):
    monkeypatch.setattr(consent_store, "MEMO_PATH", str(tmp_path / "consent_memo.json"))
    monkeypatch.setattr(consent_store, "_REPORTED", {"seen": None, "text": None})
    consent_pending.clear_all()
    consent_store.forget_headless()
    for spec in consent_pending.KIND_SPECS.values():
        monkeypatch.delenv(spec.env_var, raising=False)
    monkeypatch.delenv(consent_pending.AUTO_RESCUE_ENV, raising=False)
    monkeypatch.setattr(
        consent_routes, "_rate_limit_ok", lambda now=None: True,
    )
    monkeypatch.setattr(consent_routes.routes, "_RECYCLE_MIN_INTERVAL_S", 0.0)
    consent_routes.routes._RECYCLE_RATE.update(active=False, last_finished=float("-inf"))
    import sys

    monkeypatch.setitem(
        sys.modules,
        "folder_paths",
        SimpleNamespace(
            get_output_directory=lambda: str(tmp_path),
            get_full_path=lambda _kind, name: str(tmp_path / name),
        ),
    )
    yield
    consent_pending.clear_all()
    consent_store.forget_headless()


def _register_clear_card(tmp_path, fleet):
    from dgx_monarch import box_names

    ckpt = tmp_path / "new_model.safetensors"
    ckpt.write_bytes(b"weights")
    gib = 1 << 30
    offer = old_model.ClearOffer(
        "new_model.safetensors",
        (old_model.ShortBox(box_names.HEAD, ("old.safetensors",), 45 * gib, 27 * gib, 22 * gib),),
        2,
        False,
        fleet=fleet,
    )
    card = old_model_clear.register_card(offer, "loader_footprint_preflight", fleet=fleet)
    assert card is not None
    return card


def _hold_thread_lock():
    acquired = threading.Event()
    release = threading.Event()

    def worker():
        consent_store._LOCK.acquire()
        try:
            acquired.set()
            release.wait(10.0)
        finally:
            consent_store._LOCK.release()

    thread = threading.Thread(target=worker)
    thread.start()
    assert acquired.wait(5.0)

    def unlock():
        release.set()
        thread.join(5.0)

    return unlock


@pytest.mark.parametrize("lock_kind", ["ledger", "thread_lock", "memo_flock"])
def test_ordinary_accept_held_past_deadline_never_saves_grant(tmp_path, monkeypatch, lock_kind):
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    monkeypatch.setattr(consent_routes, "_ACTION_TIMEOUT_S", 0.3)

    if lock_kind == "ledger":
        release = _held_flock(os.path.join(str(tmp_path), LEDGER_NAME))
    elif lock_kind == "thread_lock":
        release = _hold_thread_lock()
    else:
        release = _held_flock(consent_store.MEMO_PATH + ".lock")

    seen: dict = {}

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})
            seen["status"] = resp.status
            seen["body"] = await resp.json()
        finally:
            release()
            await client.close()

    asyncio.run(scenario())
    assert seen["status"] == 503
    assert "timed out" in seen["body"]["detail"]
    assert consent_store.read()["consents"] == {}
    assert consent_pending.peek_pending(card["key"], card["id"]) is not None


@pytest.mark.parametrize("sync_fails", [False, True], ids=["slow_ok", "slow_error"])
def test_ordinary_accept_slow_parent_sync_after_commit_preserves_grant(tmp_path, monkeypatch, sync_fails):
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    monkeypatch.setattr(consent_routes, "_ACTION_TIMEOUT_S", 0.25)
    # The first accept of a process hashes the whole package, which would take from the 0.25 s.
    runtime_provenance.cached_dgx_source_manifest_sha256()

    entered = threading.Event()
    release = threading.Event()
    real_fsync = consent_memo_file.fsync_parent

    def slow_fsync(target):
        entered.set()
        release.wait(10.0)
        if sync_fails:
            raise OSError(5, "slow directory sync failed")
        real_fsync(target)

    monkeypatch.setattr(consent_memo_file, "fsync_parent", slow_fsync)
    seen: dict = {}

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})
            seen["status"] = resp.status
            seen["body"] = await resp.json()
        finally:
            release.set()
            await client.close()

    asyncio.run(scenario())
    assert entered.is_set()
    assert seen["status"] == 503
    assert card["key"] in consent_store.read()["consents"]
    assert consent_pending.peek_pending(card["key"], card["id"]) is None


@pytest.mark.parametrize("lock_kind", ["thread_lock", "memo_flock"])
def test_standing_auto_rescue_on_held_on_memo_lock_never_enables(tmp_path, monkeypatch, lock_kind):
    path = _checkpoint(tmp_path)
    consent_pending.register_pending(_descriptor(path))
    monkeypatch.setattr(consent_standing, "_DEADLINE_MARGIN_S", 0.05)
    monkeypatch.setattr(consent_routes, "_ACTION_TIMEOUT_S", 0.3)

    release = _hold_thread_lock() if lock_kind == "thread_lock" else _held_flock(consent_store.MEMO_PATH + ".lock")
    seen: dict = {}

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "auto_rescue", "value": True})
            seen["status"] = resp.status
            seen["body"] = await resp.json()
        finally:
            release()
            await client.close()

    asyncio.run(scenario())
    assert seen["status"] == 503
    assert consent_store.auto_rescue() is False
    assert consent_pending.pending_count() == 1


@pytest.mark.parametrize("lock_kind", ["thread_lock", "memo_flock"])
def test_auto_clear_on_held_on_memo_lock_never_enables_while_late_off_stands(tmp_path, monkeypatch, lock_kind):
    fleet = object()
    card = _register_clear_card(tmp_path, fleet)
    monkeypatch.setattr(consent_routes, "_ACTION_TIMEOUT_S", 0.3)

    release = _hold_thread_lock() if lock_kind == "thread_lock" else _held_flock(consent_store.MEMO_PATH + ".lock")
    seen: dict = {}

    async def scenario_on():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "auto_clear", "value": True})
            seen["on_status"] = resp.status
        finally:
            release()
            await client.close()

    asyncio.run(scenario_on())
    assert seen["on_status"] == 503
    assert consent_store.standing("auto_clear") is False
    assert consent_pending.peek_pending(card["key"], card["id"]) is not None

    # Turn auto_clear ON cleanly, then verify late OFF still turns it OFF.
    assert consent_routes.handle_action({"action": "auto_clear", "value": True})[0] == 200
    assert consent_store.standing("auto_clear") is True

    release_off = _held_flock(consent_store.MEMO_PATH + ".lock")

    async def scenario_off():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "auto_clear", "value": False})
            seen["off_status"] = resp.status
        finally:
            release_off()
            await client.close()

    asyncio.run(scenario_off())
    assert seen["off_status"] == 503
    assert consent_store.standing("auto_clear") is False


def test_clear_card_always_held_on_memo_lock_never_saves_or_tears_down(tmp_path, monkeypatch):
    fleet = object()
    card = _register_clear_card(tmp_path, fleet)
    monkeypatch.setattr(consent_routes.routes, "_RECYCLE_TIMEOUT_S", 0.3)
    recycles: list[object] = []
    monkeypatch.setattr(
        recycle_drain,
        "recycle_attached_mesh",
        lambda only=None: (recycles.append(only) or {"ok": True, "detail": "ok"}, 200),
    )

    release = _held_flock(consent_store.MEMO_PATH + ".lock")
    seen: dict = {}

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(
                client,
                {"action": "accept", "key": card["key"], "id": card["id"], "always": True},
            )
            seen["status"] = resp.status
        finally:
            release()
            await client.close()

    asyncio.run(scenario())
    assert seen["status"] == 503
    assert consent_store.standing("auto_clear") is False
    assert recycles == []
    assert consent_pending.peek_pending(card["key"], card["id"]) is not None


def test_clear_card_slow_sync_after_commit_preserves_always_without_late_teardown(tmp_path, monkeypatch):
    fleet = object()
    card = _register_clear_card(tmp_path, fleet)
    monkeypatch.setattr(consent_routes.routes, "_RECYCLE_TIMEOUT_S", 0.25)
    recycles: list[object] = []
    monkeypatch.setattr(
        recycle_drain,
        "recycle_attached_mesh",
        lambda only=None: (recycles.append(only) or {"ok": True, "detail": "ok"}, 200),
    )

    entered = threading.Event()
    release = threading.Event()
    real_fsync = consent_memo_file.fsync_parent

    def slow_fsync(target):
        entered.set()
        release.wait(10.0)
        real_fsync(target)

    monkeypatch.setattr(consent_memo_file, "fsync_parent", slow_fsync)
    seen: dict = {}

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(
                client,
                {"action": "accept", "key": card["key"], "id": card["id"], "always": True},
            )
            seen["status"] = resp.status
        finally:
            release.set()
            await client.close()

    asyncio.run(scenario())
    assert entered.is_set()
    assert seen["status"] == 503
    assert consent_store.standing("auto_clear") is True
    assert recycles == []


def test_clear_card_plain_expired_deadline_never_tears_down(tmp_path, monkeypatch):
    fleet = object()
    card = _register_clear_card(tmp_path, fleet)
    recycles: list[object] = []
    monkeypatch.setattr(
        recycle_drain,
        "recycle_attached_mesh",
        lambda only=None: (recycles.append(only) or {"ok": True, "detail": "ok"}, 200),
    )
    status, body = consent_routes.handle_action(
        {"action": "accept", "key": card["key"], "id": card["id"]},
        deadline=time.monotonic() - 0.1,
    )
    assert status == 503
    assert "ran out of time" in body["detail"]
    assert recycles == []


def test_studio_source_accept_receives_unsynced_notice(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    monkeypatch.setattr(
        consent_memo_file,
        "fsync_parent",
        lambda _p: (_ for _ in ()).throw(OSError(5, "parent sync failed")),
    )
    status, body = consent_routes.handle_action(
        {"action": "accept", "key": card["key"], "id": card["id"], "source": "studio"},
    )
    assert status == 200 and body["ok"] is True
    assert "may not survive a power cut" in body["notice"]
    assert body["consent"]["consent_source"] == "studio"


def test_delayed_temp_file_fsync_past_deadline_aborts_before_replace(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    real_fsync = os.fsync
    hit_memo_tmp: list[str] = []
    deadline_box: list[float] = []

    def slow_temp_fsync(fd):
        real_fsync(fd)
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            target = ""
        if target.endswith(".tmp"):
            hit_memo_tmp.append(target)
            # Cross the deadline specifically during the memo temp-file fsync, before os.replace.
            while time.monotonic() < deadline_box[0]:
                time.sleep(0.01)

    monkeypatch.setattr(consent_memo_file.os, "fsync", slow_temp_fsync)
    # The first accept of a process hashes the whole package for its quarantine check. That
    # is done here, so the deadline measures the accept alone.
    runtime_provenance.cached_dgx_source_manifest_sha256()
    deadline_box.append(time.monotonic() + 0.5)
    status, body = consent_routes.handle_action(
        {"action": "accept", "key": card["key"], "id": card["id"]},
        deadline=deadline_box[0],
    )
    assert hit_memo_tmp, "expected memo temporary-file fsync to run before deadline refusal"
    assert status == 503
    assert "timed out" in body["detail"]
    assert consent_store.read()["consents"] == {}
    assert not list(tmp_path.glob("*.tmp"))


def test_gate_fail_revocation_clears_grant_even_inside_expired_accept_deadline(tmp_path, monkeypatch):
    from dgx_monarch.nodes import consent_quarantine

    path = _checkpoint(tmp_path)
    desc = _descriptor(path)
    card = consent_pending.register_pending(desc)
    assert consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})[0] == 200
    assert card["key"] in consent_store.read()["consents"]

    # Re-register a card for the same key and simulate a slow quarantine check that crosses deadline.
    card2 = consent_pending.register_pending(desc)
    deadline = time.monotonic() + 0.05

    def failing_offer(_asks):
        time.sleep(0.1)
        return [SimpleNamespace(state="fail", reason="quarantined by gate fail")]

    monkeypatch.setattr(consent_quarantine, "offer_decisions", failing_offer)
    status, body = consent_routes.handle_action(
        {"action": "accept", "key": card2["key"], "id": card2["id"]},
        deadline=deadline,
    )
    assert status == 409
    assert "quarantined" in body["detail"]
    assert consent_store.read()["consents"] == {}


def test_lock_close_error_releases_thread_lock_and_preserves_memo_sync_outcome(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    assert consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})[0] == 200

    real_close = os.close

    def fail_sync(_p):
        raise OSError(5, "parent sync failed")

    def fail_close(fd):
        try:
            is_lock = os.readlink(f"/proc/self/fd/{fd}").endswith(".lock")
        except OSError:
            is_lock = False
        real_close(fd)
        if is_lock:
            raise OSError(9, "lock close failed")

    with monkeypatch.context() as broken:
        broken.setattr(consent_memo_file, "fsync_parent", fail_sync)
        broken.setattr(consent_store.os, "close", fail_close)
        with pytest.raises(consent_store.MemoSyncError) as exc_info:
            consent_store.remove_grant(card["key"])
    assert exc_info.value.outcome[0] is True
    assert consent_store._LOCK.acquire(blocking=False)
    consent_store._LOCK.release()

    # Standalone lock-close error (with no prior exception) must propagate AND release _LOCK.
    card2 = consent_pending.register_pending(_descriptor(path))
    assert consent_routes.handle_action({"action": "accept", "key": card2["key"], "id": card2["id"]})[0] == 200
    with monkeypatch.context() as broken:
        broken.setattr(consent_store.os, "close", fail_close)
        with pytest.raises(consent_store.ConsentStoreError, match="lock close failed"):
            consent_store.remove_grant(card2["key"])
    assert consent_store._LOCK.acquire(blocking=False)
    consent_store._LOCK.release()


def test_standing_toggle_pre_replace_error_never_conflates_existing_value_as_saved(tmp_path, monkeypatch):
    assert consent_store.auto_rescue() is False
    with monkeypatch.context() as broken:
        broken.setattr(
            consent_memo_file,
            "write_atomic",
            lambda *_a, **_k: (_ for _ in ()).throw(OSError(28, "disk full")),
        )
        status_on, body_on = consent_routes.handle_action({"action": "auto_rescue", "value": True})
    assert status_on == 503 and "did not change" in body_on["detail"]
    # Make auto_rescue True, then inject pre-replace failure on OFF for 503 with no spurious success.
    assert consent_routes.handle_action({"action": "auto_rescue", "value": True})[0] == 200
    with monkeypatch.context() as broken:
        broken.setattr(
            consent_store,
            "set_auto_rescue",
            lambda _v: (_ for _ in ()).throw(consent_store.ConsentStoreError("unreadable memo")),
        )
        status_same, body_same = consent_routes.handle_action({"action": "auto_rescue", "value": True})
    assert status_same == 503 and "did not change" in body_same["detail"]
    with monkeypatch.context() as broken:
        broken.setattr(
            consent_memo_file,
            "write_atomic",
            lambda *_a, **_k: (_ for _ in ()).throw(OSError(28, "disk full")),
        )
        status_off, body_off = consent_routes.handle_action({"action": "auto_rescue", "value": False})
    assert status_off == 503 and "did not change" in body_off["detail"]
    assert consent_store.auto_rescue() is True


def test_clear_card_recycle_checks_deadline_before_deliberate_teardown(monkeypatch):
    from dgx_monarch import mesh_liveness, mesh_recycle, mesh_safety, mesh_teardown

    teardown_started: list[int] = []
    monkeypatch.setattr(
        mesh_safety,
        "begin_deliberate_teardown",
        lambda hid: teardown_started.append(hid),
    )

    def slow_release(_handle):
        time.sleep(0.1)

    monkeypatch.setattr(mesh_liveness, "try_release", slow_release)
    handle = SimpleNamespace(
        lock=threading.RLock(),
        defunct=False,
        teardown_complete=False,
        setup_key=None,
        sample_leases={},
        abandoned_sample_leases={},
        config=None,
    )
    with mesh_recycle.recycle_deadline(time.monotonic() + 0.05):
        outcome = mesh_recycle.recycle_detailed_impl(handle, lambda: None, lambda: None)
    assert outcome.ok is False
    assert "ran out of time" in outcome.detail
    assert teardown_started == []

    # Also verify deadline expiry during prepare_stop_attempt right before begin_deliberate_teardown.
    monkeypatch.setattr(mesh_liveness, "try_release", lambda _h: None)
    prep_hit: list[bool] = []
    real_prepare = mesh_teardown.prepare_stop_attempt

    def slow_prepare(h, reason):
        prep_hit.append(True)
        result = real_prepare(h, reason)
        time.sleep(0.1)
        return result

    monkeypatch.setattr(mesh_teardown, "prepare_stop_attempt", slow_prepare)
    with mesh_recycle.recycle_deadline(time.monotonic() + 0.05):
        outcome2 = mesh_recycle.recycle_detailed_impl(handle, lambda: None, lambda: None)
    assert prep_hit == [True]
    assert outcome2.ok is False
    assert "ran out of time" in outcome2.detail
    assert teardown_started == []
