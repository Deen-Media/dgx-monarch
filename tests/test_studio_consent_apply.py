"""consent.apply is driven from the driver's pending list, and driver refusals settle.

GET /dgxm/consents is the only source of the exact pending key and id an accept
needs, so the review reads it. A 4xx from POST /dgxm/consent or /dgxm/recycle
means the driver refused and changed nothing, so the receipt says failed and
keeps the driver's short reason; a 5xx or a lost response stays unknown.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy

import pytest

from dgx_monarch import consent_pending
from dgx_monarch.consent_kinds import KIND_SPECS
from dgx_monarch.consent_publication import card as driver_card
from dgx_monarch.studio.contracts import CUT, StudioError
from dgx_monarch.studio.management_consent import PENDING_LIMIT, SENTENCE_CHARS, consent_plan
from dgx_monarch.studio.operations import Operations
from dgx_monarch.studio.store import Store

CARD = {"id": "p-0a1b2c3d4e5f", "key": "capacity:3f2a", "consent_id": "c-1", "kind": "capacity", "class": "C",
        "title": "Run big_model.safetensors past the measured capacity", "artifact": "big_model.safetensors",
        "risk": "The render may run out of memory.", "occurrences": 2, "seen_at": 1760000000.0,
        "primary": {"label": "Accept", "action": "accept"}}
OTHER = {**CARD, "id": "p-ffeeddccbbaa", "key": "capacity:9c1d", "title": "Another pending request"}


def refused(status, detail=None):
    """The C1 contract: the transport carries the driver's status and a bounded reason."""
    error = StudioError("driver_rejected", f"Driver returned HTTP {status}; inspect its local diagnostics.", 502)
    error.upstream_status, error.upstream_detail = status, detail
    return error


class Driver:
    origin = "http://127.0.0.1:8188"

    def __init__(self, pending=(), failure=None, consents=None):
        self.calls = []
        self.pending = [deepcopy(card) for card in pending]
        self.failure = failure
        self.consents = consents

    async def request(self, method, path, data=None):
        self.calls.append((method, path, deepcopy(data)))
        if (method, path) == ("GET", "/dgxm/consents"):
            return self.consents if self.consents is not None else {"pending": self.pending, "active": []}
        if self.failure is not None:
            raise self.failure
        return {"ok": True}


@pytest.fixture
def store(tmp_path):
    value = Store(tmp_path / "state")
    yield value
    value.close()


def review(store, driver, parameters=None, *, allow=True):
    ops = Operations(store, driver, allow_management=allow)
    return ops, asyncio.run(ops.prepare({"action": "consent.apply", "parameters": parameters or {}}))


def apply(ops, plan, key="once"):
    async def scenario():
        record = ops.apply(plan["id"], {"digest": plan["digest"], "confirmed": True, "idempotency_key": key})
        await asyncio.gather(*ops.tasks)
        return ops.store.get("operations", record["id"])
    return asyncio.run(scenario())


def test_empty_fields_select_the_one_pending_request_and_accept_it_exactly(store):
    driver = Driver([CARD])
    ops, plan = review(store, driver, {"key": "", "id": ""})
    assert plan["available"] and plan["requires_confirmation"]
    assert plan["parameters"] == {"key": CARD["key"], "id": CARD["id"]}
    assert plan["adapter_plan"]["card"]["title"] == CARD["title"] and plan["adapter_plan"]["pending_count"] == 1
    result = apply(ops, plan)
    assert result["state"] == "succeeded"
    assert driver.calls == [("GET", "/dgxm/consents", None),
                            ("POST", "/dgxm/consent", {"key": CARD["key"], "id": CARD["id"], "action": "accept",
                                                       "source": "studio"})]


def test_typed_identity_must_match_a_pending_request(store):
    driver = Driver([CARD, OTHER])
    ops, plan = review(store, driver, {"key": OTHER["key"], "id": OTHER["id"]})
    assert plan["available"] and plan["adapter_plan"]["card"]["id"] == OTHER["id"]
    _, stale = review(store, driver, {"key": OTHER["key"], "id": CARD["id"]})
    assert stale["available"] is False and "not a pending consent request" in stale["reason"]
    assert {row["id"] for row in stale["adapter_plan"]["pending"]} == {CARD["id"], OTHER["id"]}
    with pytest.raises(StudioError) as caught:
        ops.apply(stale["id"], {"digest": stale["digest"], "confirmed": True, "idempotency_key": "stale"})
    assert caught.value.code == "operation_unavailable"
    assert [call for call in driver.calls if call[0] == "POST"] == []


@pytest.mark.parametrize(("pending", "phrase"), [([CARD, OTHER], "Several"), ([], "No consent request is pending")])
def test_empty_fields_list_pending_requests_when_none_or_several_wait(store, pending, phrase):
    _, plan = review(store, Driver(pending))
    assert plan["available"] is False and phrase in plan["reason"]
    assert [row["key"] for row in plan["adapter_plan"]["pending"]] == [card["key"] for card in pending]
    assert plan["parameters"] == {"key": "", "id": ""}


@pytest.mark.parametrize("parameters", [{"key": CARD["key"], "id": ""}, {"key": "", "id": CARD["id"]},
                                        {"key": "bad\nkey", "id": "p"}, {"key": 3, "id": "p"}])
def test_half_or_malformed_identity_is_refused(store, parameters):
    with pytest.raises(StudioError) as caught:
        review(store, Driver([CARD]), parameters)
    assert (caught.value.code, caught.value.status) == ("operation_fields", 400)


@pytest.mark.parametrize("consents", [{"pending": "not a list"}, ["pending"], {}])
def test_malformed_pending_list_is_a_driver_refusal(store, consents):
    with pytest.raises(StudioError) as caught:
        review(store, Driver(consents=consents))
    assert (caught.value.code, caught.value.status) == ("consent_state", 502)


def test_pending_cards_keep_exact_identities_and_bound_display_text():
    hostile = {**CARD, "title": "line\nbreak" + "x" * 400, "artifact": {"nested": True}}
    noise = [{"key": "", "id": "p"}, {"key": "k\x00", "id": "p"}, "not a card"]
    parameters, plan = consent_plan({"key": "", "id": ""}, {"pending": [*noise, hostile]})
    assert parameters == {"key": CARD["key"], "id": CARD["id"]}
    assert "\n" not in plan["card"]["title"] and len(plan["card"]["title"]) == 240
    assert plan["card"]["artifact"] is None and "primary" not in plan["card"]
    many = [{**CARD, "id": f"p-{index}"} for index in range(PENDING_LIMIT + 5)]
    _, listing = consent_plan({"key": "", "id": ""}, {"pending": many})
    assert len(listing["pending"]) == PENDING_LIMIT


# What the driver's card holds and a plan leaves out, each with its reason.
NOT_IN_THE_PLAN = {
    "prompt_id": "the driver's own bookkeeping; an accept names the card's key and id",
    "always": "the label of the panel's box; a Studio accept never sets it",
    "dismissible": "Studio has no Dismiss",
    "auto_eligible": "says nothing of this accept",
    "primary": "its label is accept_label",
}


def published(spec, guard=None, **texts):
    """The card the driver publishes for a refusal of this kind."""
    descriptor = consent_pending.describe({
        "kind": spec.kind, "path": "/models/m.safetensors", "artifact": "m.safetensors", "combo_key": "combo",
        "artifacts": "digest", "memo_context": dict.fromkeys(spec.context_fields, "x"),
        "target_guard": guard or spec.default_guard, "consent_id": "c-1",
        **{"numbers": "needs 90.0 GiB, 60.0 GiB available on spark-a", "detail": "The old model is in the way.", **texts}})
    return driver_card(consent_pending.PendingConsent(id="p-1", key="k-1", descriptor=descriptor, prompt_id="q-1",
                                                      binding=None))


@pytest.mark.parametrize(("kind", "guard"), [
    (spec.kind, guard) for spec in KIND_SPECS.values() for guard in (None, *(scoped for scoped, _ in spec.guard_measured))])
def test_the_plan_says_all_that_the_panels_card_says(kind, guard):
    """A field the driver adds to its card must reach the plan, or stand above with a reason."""
    card = published(KIND_SPECS[kind], guard)
    _, plan = consent_plan({"key": "", "id": ""}, {"pending": [card]})
    shown = plan["card"]
    assert set(card) - set(shown) == NOT_IN_THE_PLAN.keys() & card.keys()
    assert {name: shown[name] for name in card.keys() & shown.keys()} == {
        name: card[name] for name in card.keys() & shown.keys()}
    assert shown["accept_label"] == card["primary"]["label"]


def test_an_old_model_in_the_way_says_what_goes_and_that_the_mesh_is_reset():
    old = "The old model (old.safetensors) is still loaded on spark-a. Clear both Sparks and run again?"
    _, plan = consent_plan({"key": "", "id": ""}, {"pending": [published(KIND_SPECS["clear-retry"], detail=old)]})
    assert plan["card"]["detail"] == old and plan["card"]["runs"] == "recycle"
    assert "the same as Reset attached mesh" in plan["card"]["evidence"]


def test_a_sentence_over_its_bound_is_cut_where_the_reader_sees_it():
    whole = published(KIND_SPECS["clear-retry"], detail="x" * SENTENCE_CHARS)
    long = published(KIND_SPECS["clear-retry"], detail="line\nbreak " + "x" * SENTENCE_CHARS)
    for card, cut in ((whole, False), (long, True)):
        _, plan = consent_plan({"key": "", "id": ""}, {"pending": [card]})
        detail = plan["card"]["detail"]
        assert len(detail) == SENTENCE_CHARS and "\n" not in detail and detail.endswith(CUT) is cut


def test_the_review_shows_each_pending_request_with_its_consent_id(store):
    """A failed job's refusal carries the same consent id, so Studio can match the request it asked for."""
    _, ready = review(store, Driver([CARD]))
    assert ready["adapter_plan"]["card"]["consent_id"] == CARD["consent_id"]
    _, listing = review(store, Driver([CARD, {**OTHER, "consent_id": "c-2"}]))
    assert [row["consent_id"] for row in listing["adapter_plan"]["pending"]] == ["c-1", "c-2"]
    _, bounded = review(store, Driver([{**CARD, "consent_id": "c\n" + "9" * 400}]))
    shown = bounded["adapter_plan"]["card"]["consent_id"]
    assert "\n" not in shown and len(shown) == 240
    # The accept still names only the exact pending key and id.
    assert bounded["parameters"] == {"key": CARD["key"], "id": CARD["id"]}


def test_review_without_the_driver_list_is_refused(store):
    ops = Operations(store, Driver([CARD]), allow_management=True)
    with pytest.raises(StudioError) as caught:
        ops.preview({"action": "consent.apply", "parameters": {"key": CARD["key"], "id": CARD["id"]}})
    assert (caught.value.code, caught.value.status) == ("operation_plan", 409)


def test_without_management_authority_the_list_is_not_read(store):
    driver = Driver([CARD])
    _, plan = review(store, driver, allow=False)
    assert plan["available"] is False and "--allow-management" in plan["reason"]
    assert driver.calls == []


def test_consent_fields_are_optional_and_explained(store):
    row = next(row for row in Operations(store, Driver()).capabilities() if row["id"] == "consent.apply")
    assert row["parameters"] == [{"name": "key", "type": "STRING", "default": ""},
                                 {"name": "id", "type": "STRING", "default": ""}]
    assert "pending" in row["description"]


@pytest.mark.parametrize(("status", "detail"), [
    (409, "no pending consent for that request; queue the render again"), (400, "consent action needs the pending id"),
    (429, "too many consent actions; try again in a moment"),
])
def test_consent_refusal_settles_failed_with_the_driver_reason(store, status, detail):
    driver = Driver([CARD], failure=refused(status, detail))
    ops, plan = review(store, driver)
    result = apply(ops, plan)
    assert result["state"] == "failed"
    assert result["receipt"] == {"source": "driver", "error": "driver_rejected", "upstream_status": status, "detail": detail}


@pytest.mark.parametrize("failure", [refused(503, "consent action timed out server-side; see driver log"),
                                     refused(500), StudioError("driver_unknown", "lost response", 503)])
def test_consent_server_error_or_lost_response_stays_unknown(store, failure):
    ops, plan = review(store, Driver([CARD], failure=failure))
    result = apply(ops, plan)
    assert result["state"] == "unknown" and result["receipt"]["error"] == failure.code


def test_recycle_refusal_settles_failed_and_free_refusal_stays_unknown(store):
    for action, state in (("actors.recycle", "failed"), ("driver.free", "unknown")):
        ops = Operations(store, Driver(failure=refused(409, "a render is running")), allow_management=True)
        plan = ops.preview({"action": action})
        assert apply(ops, plan, key=action)["state"] == state


def test_driver_detail_is_bounded_and_never_raw_structure(store):
    for index, detail in enumerate(("bad\x07reason " + "y" * 400, {"node_errors": []})):
        ops, plan = review(store, Driver([CARD], failure=refused(409, detail)))
        receipt = apply(ops, plan, key=f"detail-{index}")["receipt"]
        if isinstance(detail, str):
            assert "\x07" not in receipt["detail"] and len(receipt["detail"]) == 300
        else:
            assert receipt["detail"] is None
