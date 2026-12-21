"""Prompt ownership through card publication, approval and dismissal."""

import sys
from types import SimpleNamespace as Obj

import pytest
from benchmark.sweep import driver

from dgx_monarch import consent_pending as pending
from dgx_monarch import consent_store as store
from dgx_monarch import old_model
from dgx_monarch.nodes import consent_routes, old_model_clear, routes


@pytest.fixture
def effects(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "MEMO_PATH", str(tmp_path / "memo.json"))
    for spec in pending.KIND_SPECS.values():
        monkeypatch.delenv(spec.env_var, raising=False)
    monkeypatch.delenv(pending.AUTO_RESCUE_ENV, raising=False)
    calls = []

    def audit(**kw):
        calls.append(("audit", kw["consent_source"]))
        return "synthetic"

    monkeypatch.setattr(consent_routes, "record_waiver", audit)
    monkeypatch.setattr(store, "grant", lambda record, key: calls.append(("grant", key)))
    monkeypatch.setattr(store, "set_standing", lambda flag, value: calls.append(("toggle", value)))
    pending.clear_all()
    yield calls
    pending.clear_all()


@pytest.mark.parametrize("running", [(), ("A", "B"), ("B",)])
@pytest.mark.parametrize("action", ["accept", "dismiss"])
def test_unattributed_repeat_before_list_remains_a_manual_question(
        tmp_path, monkeypatch, effects, running, action):
    path = tmp_path / "sample.safetensors"
    path.write_bytes(b"synthetic")
    name = "folder/" + path.name
    desc = pending.ConsentDescriptor(
        kind="waive-known-wrong:sol-attn", path=str(path), artifact=name,
        combo_key="a" * 24, artifacts="b" * 64,
        memo_context={"combo_key": "a" * 24, "topology": "fsdp", "world": 2,
                      "kernel": "pin:comfy_kitchen_sol:tau=0.7"})
    context = Obj(prompt_id="A")
    queue = Obj(get_current_queue_volatile=lambda: (list(enumerate(running)), []))
    server = Obj(last_prompt_id="A", prompt_queue=queue)
    monkeypatch.setitem(sys.modules, "server", Obj(PromptServer=Obj(instance=server)))
    monkeypatch.setitem(sys.modules, "comfy_execution", Obj())
    monkeypatch.setitem(sys.modules, "comfy_execution.utils", Obj(get_executing_context=lambda: context))
    first = pending.register_pending(desc)
    assert first["prompt_id"] == "A"
    context = None
    updated = pending.register_pending(desc)
    assert updated["id"] == first["id"] and updated["occurrences"] == 2
    assert updated["consent_id"] == first["consent_id"]
    monkeypatch.setattr(driver, "get", lambda url: consent_routes.consent_state())
    monkeypatch.setattr(driver, "_consent_action", lambda *a: pytest.fail("unexpected automatic POST"))
    cell = {"unets": {"4": name}, "waiver_guards": ["sol_attn:checkpoint_pin"]}
    if action == "accept":
        assert driver.grant_pending_consent("mock", cell, prompt_id="A")["granted"] is False
    else:
        assert driver.dismiss_pending_consent("mock", cell, prompt_id="A")["dismissed"] == []
    assert consent_routes.consent_state()["pending"] == [updated]
    assert "prompt_id" not in updated and not effects
    body = {"action": action, "key": first["key"], "id": first["id"]}
    status, reply = consent_routes.handle_action(dict(body, prompt_id="A"))
    assert status == 409 and reply["ok"] is False and "names no prompt" in reply["detail"]
    assert pending.pending_cards() == [updated] and not effects
    if action == "accept":
        body["source"] = "studio"
    status, reply = consent_routes.handle_action(body)
    assert status == 200 and reply["ok"] and not pending.pending_cards()
    if action == "accept":
        assert effects == [("audit", "studio"), ("grant", first["key"])]
    else:
        assert reply["dismissed"] is True and not effects


@pytest.fixture
def clear_card(tmp_path, monkeypatch, effects):
    path = tmp_path / "next.safetensors"
    path.write_bytes(b"synthetic")
    monkeypatch.setattr(old_model_clear, "_local_path", lambda name: str(path))
    monkeypatch.setattr(routes, "invalidate_telemetry_caches", lambda: None)
    monkeypatch.setattr(routes, "_finish_recycle_request", lambda: None)
    monkeypatch.setattr(routes, "_begin_recycle_request", lambda: True)
    box = old_model.ShortBox("rank", ("old",), 8 << 30, 5 << 30, 4 << 30)
    offer = old_model.ClearOffer(path.name, (box,), 1, True)

    def publish(owner, fleet):
        monkeypatch.setattr(pending, "raising_prompt_id", lambda: owner)
        card = old_model_clear.register_card(offer, old_model.FLEET_GUARD, fleet)
        assert card is not None
        return card

    def recycle(*, only):
        effects.append(("clear", only))
        return {"ok": True}, 200

    monkeypatch.setattr(old_model_clear.recycle_drain, "recycle_attached_mesh", recycle)
    return publish


@pytest.mark.parametrize("later", ["B", None, "A"])
@pytest.mark.parametrize("replace", [False, True])
def test_clear_rechecks_the_prompt_under_the_reset_gate(clear_card, monkeypatch, effects, later, replace):
    fleet = object()
    card = clear_card("A", fleet)
    replacement = object() if replace else fleet
    refresh = []

    def begin():
        refresh.append(clear_card(later, replacement))
        return True

    monkeypatch.setattr(routes, "_begin_recycle_request", begin)
    body = {"action": "accept", "key": card["key"], "id": card["id"], "prompt_id": "A"}
    status, reply = consent_routes.handle_action(body)
    assert len(refresh) == 1 and refresh[0]["id"] == card["id"]
    if later != "A":
        assert (status, reply["ok"], effects) == (409, False, [])
        assert pending.pending_cards() == refresh
        assert old_model_clear.bound_fleet(card["key"]) is replacement
    elif replace:
        assert not effects and not reply.get("cleared")
    else:
        assert status == 200 and reply["cleared"] and effects == [("clear", fleet)]
        assert not pending.pending_cards()


def test_clear_checks_owner_before_enabling_always(clear_card, monkeypatch, effects):
    fleet = object()
    card = clear_card("A", fleet)
    accept = old_model_clear.accept
    refresh = []

    def takeover(*args, **kwargs):
        refresh.append(clear_card("B", fleet))
        return accept(*args, **kwargs)

    monkeypatch.setattr(old_model_clear, "accept", takeover)
    body = {"action": "accept", "key": card["key"], "id": card["id"], "prompt_id": "A", "always": True}
    status, reply = consent_routes.handle_action(body)
    assert refresh and (status, reply["ok"], effects) == (409, False, [])
    assert pending.pending_cards() == refresh
    monkeypatch.setattr(old_model_clear, "accept", accept)
    del body["prompt_id"]
    status, reply = consent_routes.handle_action(body)
    assert status == 200 and reply["cleared"] and reply["always"]
    assert effects == [("toggle", True), ("clear", fleet)] and not pending.pending_cards()


@pytest.mark.parametrize("when", ["before_save", "after_save"])
def test_always_checks_the_prompt_on_each_side_of_the_save(clear_card, effects, monkeypatch, when):
    fleet = object()
    card = clear_card("A", fleet)
    newer = []

    def change(*args, **kwargs):
        if when == "after_save":
            effects.append(("toggle", True))
        newer.append(clear_card("B", fleet))
        return True

    if when == "before_save":
        monkeypatch.setattr(routes, "_begin_recycle_request", change)
    else:
        monkeypatch.setattr(store, "set_standing", change)
    status, reply = consent_routes.handle_action({
        "action": "accept", "key": card["key"], "id": card["id"], "prompt_id": "A", "always": True})
    assert status == 409 and reply["ok"] is False
    assert newer and pending.pending_cards() == newer
    if when == "after_save":
        assert reply["always"] is True and effects == [("toggle", True)]
    else:
        assert not effects


def test_refresh_during_clear_survives_the_original_completion(clear_card, monkeypatch, effects):
    fleet = object()
    card = clear_card("A", fleet)
    refresh = []

    def recycle(*, only):
        effects.append(("clear", only))
        refresh.append(clear_card("B", fleet))
        return {"ok": True}, 200

    monkeypatch.setattr(old_model_clear.recycle_drain, "recycle_attached_mesh", recycle)
    status, reply = consent_routes.handle_action({
        "action": "accept", "key": card["key"], "id": card["id"], "prompt_id": "A"})
    assert status == 200 and reply["cleared"] and effects == [("clear", fleet)]
    assert refresh and pending.pending_cards() == refresh


def test_clear_refresh_publishes_its_own_binding(clear_card, monkeypatch, effects):
    earlier, later = object(), object()
    register = pending.register_pending
    refresh = []

    def publish_then_refresh(*args, **kwargs):
        first = register(*args, **kwargs)
        monkeypatch.setattr(pending, "register_pending", register)
        refresh.append(clear_card("B", later))
        return first

    monkeypatch.setattr(pending, "register_pending", publish_then_refresh)
    first = clear_card("A", earlier)
    assert refresh and pending.pending_cards() == refresh
    assert first["id"] == refresh[0]["id"] and refresh[0]["prompt_id"] == "B"
    assert old_model_clear.bound_fleet(first["key"]) is later
    status, reply = consent_routes.handle_action({
        "action": "accept", "key": first["key"], "id": first["id"], "prompt_id": "B"})
    assert status == 200 and reply["cleared"] and effects == [("clear", later)]


@pytest.mark.parametrize("later", ["B", None])
def test_prompt_changes_just_before_dismissal(clear_card, monkeypatch, effects, later):
    fleet = object()
    first = clear_card("A", fleet)
    take = pending.take_pending
    refresh = []

    def takeover(*args, **kwargs):
        refresh.append(clear_card(later, fleet))
        return take(*args, **kwargs)

    monkeypatch.setattr(pending, "take_pending", takeover)
    status, reply = consent_routes.handle_action({
        "action": "dismiss", "key": first["key"], "id": first["id"], "prompt_id": "A"})
    assert refresh and pending.pending_cards() == refresh and not effects
    assert status == 409 and reply["ok"] is False


@pytest.fixture
def question(tmp_path, monkeypatch, effects):
    path = tmp_path / "sample.safetensors"
    path.write_bytes(b"synthetic")
    desc = pending.ConsentDescriptor(
        kind="waive-known-wrong:sol-attn", path=str(path), artifact=path.name,
        combo_key="a" * 24, artifacts="b" * 64,
        memo_context={"combo_key": "a" * 24, "topology": "fsdp", "world": 2,
                      "kernel": "pin:comfy_kitchen_sol:tau=0.7"})

    def publish(owner):
        monkeypatch.setattr(pending, "raising_prompt_id", lambda: owner)
        card = pending.register_pending(desc)
        assert card is not None
        return card

    return publish


@pytest.mark.parametrize("action", ["accept", "dismiss"])
@pytest.mark.parametrize("owner", ["A", "B", None, "gone", "reissued"])
@pytest.mark.parametrize("when", ["before_post", "final_lookup"])
def test_only_the_current_question_can_be_answered(question, effects, monkeypatch, action, owner, when):
    first = question("A")
    assert consent_routes.consent_state()["pending"] == [first]
    body = {"action": action, "key": first["key"], "id": first["id"], "prompt_id": "A"}
    refreshed = []
    take = pending.take_pending
    peek = pending.peek_pending

    def change():
        if owner in ("gone", "reissued"):
            assert take(first["key"], first["id"]) is not None
            if owner == "gone":
                return
            refreshed.append(question("B"))
            assert refreshed[0]["id"] != first["id"]
        else:
            refreshed.append(question(owner))
            assert refreshed[0]["id"] == first["id"]

    if when == "before_post":
        change()
    elif action == "dismiss":
        def before_take(*args, **kwargs):
            monkeypatch.setattr(pending, "take_pending", take)
            change()
            return take(*args, **kwargs)

        monkeypatch.setattr(pending, "take_pending", before_take)
    else:
        def before_accept(key, pending_id, prompt_id=None):
            if prompt_id == "A":
                monkeypatch.setattr(pending, "peek_pending", peek)
                change()
            return peek(key, pending_id, prompt_id)

        monkeypatch.setattr(pending, "peek_pending", before_accept)

    status, reply = consent_routes.handle_action(body)
    if owner == "A":
        assert refreshed and status == 200 and reply["ok"] and not pending.pending_cards()
        if action == "accept":
            assert effects == [("audit", "panel"), ("grant", first["key"])]
        else:
            assert reply["dismissed"] is True and not effects
        return
    assert not effects and pending.pending_cards() == refreshed
    if owner in ("gone", "reissued") and action == "dismiss":
        # The original invitation is gone. A reissued question has a different id.
        assert status == 200 and reply["ok"] and reply["dismissed"] is False
    else:
        assert status == 409 and reply["ok"] is False
    if owner is None:
        assert "prompt_id" not in refreshed[0]


@pytest.mark.parametrize("later", ["B", None])
def test_an_authorized_accept_leaves_a_new_owner_pending(question, monkeypatch, effects, later):
    first = question("A")
    newer = []

    def lookup(*args, **kwargs):
        newer.append(question(later))
        return None

    monkeypatch.setattr(store, "lookup", lookup)
    status, reply = consent_routes.handle_action({
        "action": "accept", "key": first["key"], "id": first["id"], "prompt_id": "A"})
    assert status == 200 and reply["ok"]
    assert effects == [("audit", "panel"), ("grant", first["key"])]
    assert len(newer) == 1 and newer[0].get("prompt_id") == later
    assert pending.pending_cards() == newer


@pytest.mark.parametrize("action", ["accept", "dismiss"])
def test_a_manual_answer_needs_no_prompt_after_refresh(question, effects, action):
    question("A")
    card = question("B")
    status, reply = consent_routes.handle_action({
        "action": action, "key": card["key"], "id": card["id"],
        "source": "studio" if action == "accept" else "panel"})
    assert status == 200 and reply["ok"] and not pending.pending_cards()
    if action == "accept":
        assert effects == [("audit", "studio"), ("grant", card["key"])]
    else:
        assert reply["dismissed"] and not effects
