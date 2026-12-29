"""Consent endpoints, the kind registry, the card model, and the pending registry.

The server computes the whole card, so most of what a browser test would have
clicked is asserted here in Python.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import types

import pytest

pytest.importorskip("aiohttp")

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from dgx_monarch import consent_memo_file, consent_pending, consent_store
from dgx_monarch.nodes import consent_routes

CONTEXT = {"combo_key": "9a3f2c81d4e6f0a1b2c3d4e5", "weight_dtype": "default"}
COMBO = "9a3f2c81d4e6f0a1b2c3d4e5"
ARTIFACTS = "b" * 64
LEGACY_ARTIFACTS = "legacy-checkpoint-digest"
CAPABILITY_CONTEXT = {"worker_args": {"slab_weights": "auto"}, "world": 1}


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(consent_store, "MEMO_PATH",
                        str(tmp_path / "cache" / "dgx-monarch" / "consent_memo.json"))
    fake_folder = types.ModuleType("folder_paths")
    fake_folder.get_output_directory = lambda: str(tmp_path)
    monkeypatch.setitem(sys.modules, "folder_paths", fake_folder)
    monkeypatch.setattr(consent_routes, "_RATE",
                        {"tokens": float(consent_routes.RATE_LIMIT_N), "t": 0.0})
    for spec in consent_pending.KIND_SPECS.values():
        monkeypatch.delenv(spec.env_var, raising=False)
    monkeypatch.delenv(consent_pending.AUTO_RESCUE_ENV, raising=False)
    consent_pending.clear_all()
    yield
    consent_pending.clear_all()


def _checkpoint(tmp_path, name="minimax_h3_fl2va_bf16.safetensors"):
    path = tmp_path / name
    path.write_bytes(b"weights")
    return str(path)


def _descriptor(path, **overrides):
    fields = {
        "kind": "rescue-slab",
        "path": path,
        "memo_context": dict(CONTEXT),
        "combo_key": COMBO,
        "artifacts": ARTIFACTS,
        "artifacts_legacy": LEGACY_ARTIFACTS,
        "artifacts_legacy_complete": True,
        "capability_context": CAPABILITY_CONTEXT,
        "file_identity": consent_store.file_identity(path),
        "unet_name": os.path.basename(path),
        "loras": 0,
        "numbers": "needs 61.7 GiB, 44.2 GiB available",
    }
    fields.update(overrides)
    return consent_pending.ConsentDescriptor(**fields)


def _fake_recorder(recorded):
    def record(**kwargs):
        recorded.append(kwargs)
        return f"audit:waiver:{kwargs['kind']}:{kwargs['combo_key']}"

    return record


def _ledger(tmp_path, monkeypatch):
    from dgx_monarch.gate_ledger import GateLedger

    fake_folder = types.ModuleType("folder_paths")
    fake_folder.get_output_directory = lambda: str(tmp_path)
    monkeypatch.setitem(sys.modules, "folder_paths", fake_folder)
    return GateLedger(str(tmp_path))


def test_every_kind_is_completely_specified():
    from dgx_monarch.gate_audit_vocab import KIND_CLASS, WAIVER_KINDS, check_guard

    assert set(consent_pending.KIND_SPECS) == {
        "rescue-slab", "waive-unvouched-slab", "waive-first-load-stock",
        "waive-known-wrong:ring-pad", "waive-known-wrong:pixeldit-sp",
        "waive-known-wrong:sol-attn", "waive-known-wrong:shard-quant",
        "clear-retry",
    }
    # Every card kind that grants a bypass is a member of the protocol-bound
    # audit-row vocabulary (gate_audit_vocab), and its class and guard come
    # from there, so a card can never present a bypass as a class it is not.
    # An action kind grants none and writes no row, so it stays outside that
    # vocabulary, whose every new member moves the Gate protocol.
    actions = {kind for kind, spec in consent_pending.KIND_SPECS.items() if spec.action}
    assert actions == {"clear-retry"}
    assert set(consent_pending.KIND_SPECS) - actions <= WAIVER_KINDS
    assert not actions & WAIVER_KINDS
    for kind, spec in consent_pending.KIND_SPECS.items():
        assert spec.kind == kind
        assert spec.style in {"capacity", "accuracy"}
        assert spec.title and spec.risk and spec.primary_label and spec.env_var
        assert spec.context_fields
        assert (spec.measured is not None) == (spec.refusal_class == "K")
        if spec.action:
            assert spec.refusal_class == "C" and not spec.auto_eligible
            continue
        assert spec.refusal_class == KIND_CLASS[kind]
        assert check_guard(kind, spec.default_guard) == spec.default_guard


def test_known_wrong_math_is_never_auto_eligible():
    """Known-wrong math has no auto-rescue analog (DESIGN section 5.9, class K).
    A known-wrong kind that turns auto-eligible fails here."""
    for kind, spec in consent_pending.KIND_SPECS.items():
        if kind.startswith("waive-known-wrong:"):
            assert spec.auto_eligible is False
            assert spec.style == "accuracy"


def test_every_kind_can_build_the_shipped_refusal_sentence():
    """The contract is checked against the one sentence generator that ships.

    `refusal.refusal(..., panel_action=...)` is what every refusal site calls,
    so the panel button, the wording and the headless value are asserted there
    and nowhere else. A second generator in a test drifts from the shipped text.
    """
    from dgx_monarch import accuracy_waiver
    from dgx_monarch.refusal import GUARDS, PanelAction, RefusalClass, refusal

    for spec in consent_pending.KIND_SPECS.values():
        if not spec.wired:
            continue
        if spec.action:
            # An action kind's refusal waives no guard, so it names its button
            # and its headless setting in its own sentence (old_model.remedy,
            # tests/test_capacity_old_model.py).
            from dgx_monarch import old_model

            offer = old_model.ClearOffer("model.safetensors", (old_model.ShortBox(
                "head", ("old",), 2, 1, 5),), 2, False)
            assert f'"{spec.primary_label}"' in old_model.remedy(offer)
            assert f"{spec.env_var}=1" in old_model.remedy(offer)
            continue
        # A class-K kind's `default_guard` is the unscoped prefix the ledger
        # vocabulary validates and the headless value names. Most raise sites
        # add a family scope (`ring_pad:minimax_h3`), but `next` takes the first
        # GUARDS entry for the kind, which is the unscoped spelling.
        guard = spec.default_guard
        env_value = "1"
        if spec.refusal_class == "K":
            guard = next(name for name, entry in GUARDS.items()
                         if entry.consent_kind == spec.kind)
            env_value = accuracy_waiver.panel_action(guard).env_value
            assert env_value == spec.default_guard
        text = refusal(
            RefusalClass(spec.refusal_class),
            f"model.safetensors: {spec.risk} Measured: 61.7 GiB.",
            guard=guard, waivable=True,
            panel_action=PanelAction(spec.primary_label, spec.env_var, env_value))
        assert f'"{spec.primary_label}"' in text
        assert "DGX Monarch" in text and "panel" in text
        assert f"{spec.env_var}={env_value}" in text
        assert text.index("DGX Monarch") < text.index(spec.env_var)


def test_an_unknown_kind_has_no_context_and_no_card():
    with pytest.raises(ValueError):
        consent_pending.consent_context("no-such-kind")


def test_the_card_offers_exactly_one_primary_action(tmp_path):
    card = consent_pending.register_pending(_descriptor(_checkpoint(tmp_path)))
    assert card is not None
    assert card["primary"] == {"label": "Load with slab residency", "action": "accept"}
    assert "secondary" not in card and "actions" not in card
    serialized = json.dumps(card)
    assert serialized.count('"label"') == 1
    assert serialized.count('"action"') == 1
    assert card["class"] == "C" and card["style"] == "capacity"
    assert card["numbers"] == "needs 61.7 GiB, 44.2 GiB available"


def test_a_card_carries_no_absolute_path(tmp_path):
    consent_pending.register_pending(_descriptor(_checkpoint(tmp_path)))
    for card in consent_pending.pending_cards():
        for value in card.values():
            assert os.sep not in str(value)


def test_the_same_failing_graph_queued_five_times_is_one_card(tmp_path):
    descriptor = _descriptor(_checkpoint(tmp_path))
    for _ in range(5):
        consent_pending.register_pending(descriptor)
    cards = consent_pending.pending_cards()
    assert len(cards) == 1
    assert cards[0]["occurrences"] == 5


def test_a_re_ask_refreshes_the_numbers_and_keeps_the_id(tmp_path):
    """The id is the identity of the question, not of the measurement.

    The numbers carry a live MemAvailable reading and move between queues.
    Rotating the id on that would 409 a click on a freshly rendered card, so
    the same memo key keeps the same id and the numbers are refreshed in place.
    """
    path = _checkpoint(tmp_path)
    first = consent_pending.register_pending(_descriptor(path))
    second = consent_pending.register_pending(_descriptor(path, numbers="needs 61.7 GiB, 2 GiB available"))
    assert first is not None and second is not None
    assert first["id"] == second["id"]
    assert second["numbers"] == "needs 61.7 GiB, 2 GiB available"
    assert second["occurrences"] == 2
    # The id still has to answer a live question: an id from a question that
    # was taken, or any other id, answers nothing.
    assert consent_pending.take_pending(second["key"], "p-000000000000") is None
    assert consent_pending.take_pending(second["key"], str(first["id"])) is not None


def test_the_pending_registry_is_bounded_and_expires(tmp_path, monkeypatch):
    monkeypatch.setattr(consent_pending, "PENDING_LIMIT", 3)
    for index in range(5):
        consent_pending.register_pending(
            _descriptor(_checkpoint(tmp_path, name=f"m{index}.safetensors")))
    assert consent_pending.pending_count() == 3

    monkeypatch.setattr(consent_pending, "PENDING_TTL_S", -1.0)
    assert consent_pending.pending_count() == 0


def test_registration_never_masks_a_refusal(tmp_path, monkeypatch):
    """A bookkeeping failure returns None; it must not raise into the refusal
    the user needs to read."""
    monkeypatch.setattr(consent_store, "memo_key",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("no")))
    assert consent_pending.register_pending(_descriptor(_checkpoint(tmp_path))) is None
    assert consent_pending.register_pending({"kind": "nope"}) is None
    assert consent_pending.register_pending(_descriptor(_checkpoint(tmp_path), combo_key="")) is None


def test_kinds_that_are_not_wired_raise_no_card(tmp_path):
    """An explicit slab_weights=on loads slab for any family, and a rescue grant
    subsumes the first-load-stock bypass, so neither raises its own card."""
    path = _checkpoint(tmp_path)
    for kind in ("waive-unvouched-slab", "waive-first-load-stock"):
        assert consent_pending.register_pending(
            _descriptor(path, kind=kind, target_guard="",
                        memo_context=dict(CONTEXT))) is None
    assert consent_pending.pending_count() == 0


def test_a_descriptor_may_be_a_plain_mapping(tmp_path):
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending({
        "kind": "rescue-slab", "path": path, "memo_context": dict(CONTEXT),
        "combo_key": COMBO, "artifacts": ARTIFACTS, "numbers": "needs 61.7 GiB",
    })
    assert card is not None and card["artifact"] == os.path.basename(path)


def test_a_worker_side_refusal_becomes_a_card_with_the_driver_local_half(tmp_path):
    """The refusal descriptor crosses a process boundary and carries no host
    path; the driver holds the path, the combination and the trust context."""
    path = _checkpoint(tmp_path)
    refusal = {
        "version": 1,
        "kind": "rescue-slab",
        "consent_id": "f" * 32,
        "unet_name": os.path.basename(path),
        "file_identity": consent_store.file_identity(path),
        "measured": {"probe": "stock_load_preflight",
                     "checkpoint_bytes": 66266529792,
                     "mem_available_bytes": 47458156544},
    }
    desc = consent_pending.descriptor_from_refusal(
        refusal, path=path, combo_key=COMBO, artifacts=ARTIFACTS,
        memo_context=dict(CONTEXT), capability_context={"world": 2})
    assert desc.numbers == "needs 61.7 GiB, 44.2 GiB available"
    assert desc.target_guard == "stock_load_preflight"
    assert desc.artifact == os.path.basename(path)

    card = consent_pending.register_pending(desc)
    assert card is not None and card["consent_id"] == "f" * 32
    assert "61.7 GiB" in str(card["numbers"])


def test_an_id_the_permanent_row_would_refuse_is_not_carried(tmp_path):
    """A grant that fails row validation at click time is worse than two ids in
    a log, so an id of the wrong shape is replaced, never carried."""
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path, consent_id="c-3f9a12c4b7e0"))
    assert card is not None
    assert card["consent_id"] != "c-3f9a12c4b7e0"
    assert len(str(card["consent_id"])) == consent_pending.CONSENT_ID_HEX


def test_measured_numbers_are_derived_only_from_a_complete_block():
    assert consent_pending.numbers_from_measured(None) is None
    assert consent_pending.numbers_from_measured({"checkpoint_bytes": 1}) is None
    assert consent_pending.numbers_from_measured(
        {"checkpoint_bytes": 1 << 30, "mem_available_bytes": 2 << 30}
    ) == "needs 1.0 GiB, 2.0 GiB available"


def test_resolution_order_memo_then_toggle_then_environment(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    assert consent_pending.resolve(kind="rescue-slab", path=path, context=CONTEXT) is None

    monkeypatch.setenv("DGXM_ALLOW_SLAB_RESCUE", "1")
    grant = consent_pending.resolve(kind="rescue-slab", path=path, context=CONTEXT)
    assert grant is not None and grant.consent_source == "env"
    assert grant.key == ""
    assert consent_store.read()["consents"] == {}, "an env grant must never write a memo"

    consent_store.set_auto_rescue(True)
    grant = consent_pending.resolve(kind="rescue-slab", path=path, context=CONTEXT)
    assert grant is not None and grant.consent_source == "auto_rescue"

    key = _granted(tmp_path, os.path.basename(path))
    grant = consent_pending.resolve(kind="rescue-slab", path=path, context=CONTEXT)
    assert grant is not None and (grant.consent_source, grant.key) == ("panel", key)
    consent_store.revoke(key)

    consent_store.set_auto_rescue(False)
    monkeypatch.delenv("DGXM_ALLOW_SLAB_RESCUE")
    assert consent_pending.resolve(kind="rescue-slab", path=path, context=CONTEXT) is None


def test_the_standing_toggle_never_grants_a_known_wrong_waiver(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    consent_store.set_auto_rescue(True)
    monkeypatch.setenv(consent_pending.AUTO_RESCUE_ENV, "1")
    context = consent_pending.consent_context(
        "waive-known-wrong:ring-pad", combo_key=COMBO, topology="ring2", world=2)
    assert consent_pending.resolve(
        kind="waive-known-wrong:ring-pad", path=path, context=context) is None


def test_a_known_wrong_environment_grant_must_name_its_guard(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    context = consent_pending.consent_context(
        "waive-known-wrong:ring-pad", combo_key=COMBO, topology="ring2", world=2)
    monkeypatch.setenv("DGXM_WAIVE_KNOWN_WRONG", "1")
    assert consent_pending.resolve(
        kind="waive-known-wrong:ring-pad", path=path, context=context) is None

    monkeypatch.setenv("DGXM_WAIVE_KNOWN_WRONG", "ring_pad")
    grant = consent_pending.resolve(
        kind="waive-known-wrong:ring-pad", path=path, context=context)
    assert grant is not None and grant.consent_source == "env"


def test_resolution_degrades_to_ask_when_the_store_is_unreadable(tmp_path, monkeypatch):
    monkeypatch.setattr(consent_store, "lookup",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert consent_pending.resolve(
        kind="rescue-slab", path=_checkpoint(tmp_path), context=CONTEXT) is None
    assert consent_pending.resolve(kind="unknown-kind", path="x", context={}) is None


def test_a_grant_stamp_degrades_safely_in_both_skew_directions():
    grant = consent_pending.ConsentGrant(
        id="a" * 32, kind="rescue-slab", consent_source="panel", key="", reason="r")
    wire = consent_pending.grant_wire(grant)
    assert wire == {"id": "a" * 32, "kind": "rescue-slab", "consent_source": "panel"}

    read_back = consent_pending.grant_from_wire(wire)
    assert read_back is not None and read_back.kind == "rescue-slab"
    # a newer driver's extra fields stay readable by an older reader
    assert consent_pending.grant_from_wire({**wire, "future": 1}) is not None
    # and every degraded shape reads as "no grant", never as "the bypass happened"
    assert consent_pending.grant_from_wire({"kind": "rescue-slab"}) is None
    assert consent_pending.grant_from_wire({**wire, "kind": "kind-from-the-future"}) is None
    assert consent_pending.grant_from_wire(None) is None
    assert consent_pending.grant_from_wire("rescue-slab") is None


async def _build_client(monkeypatch):
    from dgx_monarch.nodes import routes as routes_mod

    fake_mesh = types.ModuleType("dgx_monarch.mesh")
    fake_mesh._MESHES = {}
    fake_mesh._MESH_LOCK = threading.Lock()
    monkeypatch.setitem(sys.modules, "dgx_monarch.mesh", fake_mesh)

    route_table = web.RouteTableDef()
    fake_app = types.SimpleNamespace(routes=route_table)
    fake_server = types.ModuleType("server")
    fake_server.PromptServer = types.SimpleNamespace(instance=fake_app)
    monkeypatch.setitem(sys.modules, "server", fake_server)

    routes_mod.register()
    application = web.Application()
    application.add_routes(route_table)
    client = TestClient(TestServer(application))
    await client.start_server()
    return client


def _headers(client, action="consent"):
    url = client.make_url("/")
    return {"X-DGXM-Action": action,
            "Origin": f"{url.scheme}://{url.host}:{url.port}",
            "Sec-Fetch-Site": "same-origin",
            "Content-Type": "application/json"}


def _post(client, body, action="consent"):
    return client.post("/dgxm/consent", headers=_headers(client, action),
                       data=json.dumps(body))


def test_both_consent_routes_answer_strict_json(monkeypatch):
    """A non-finite number reads as null, as on every other driver route, never as NaN."""
    monkeypatch.setattr(consent_routes, "consent_state",
                        lambda: {"t": float("nan"), "pending": [], "active": []})
    monkeypatch.setattr(consent_routes, "handle_action",
                        lambda _body, _deadline=None: (200, {"ok": True, "t": float("inf")}))

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            for resp in (await client.get("/dgxm/consents"),
                         await _post(client, {"action": "dismiss", "key": "k"})):
                text = await resp.text()
                assert resp.status == 200, text
                assert "NaN" not in text and "Infinity" not in text
                assert json.loads(text)["t"] is None
        finally:
            await client.close()

    asyncio.run(scenario())


def test_get_serves_cards_active_rows_and_the_toggle(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    consent_pending.register_pending(_descriptor(path))

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await client.get("/dgxm/consents")
            assert resp.status == 200
            payload = await resp.json()
            assert payload["schema"] == consent_store.SCHEMA
            assert payload["auto_rescue"] is False
            assert len(payload["pending"]) == 1
            assert payload["active"] == []
            assert payload["kinds"]["rescue-slab"]["auto_eligible"] is True
            assert payload["pending"][0]["style"] == "capacity"
            body = json.dumps(payload)
            assert str(tmp_path) not in body
            assert consent_store.file_identity(path) not in body
        finally:
            await client.close()

    asyncio.run(scenario())


def test_post_requires_the_action_header_and_a_same_site_origin(monkeypatch):
    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await client.post("/dgxm/consent", data="{}")
            assert resp.status == 403
            assert "X-DGXM-Action" in await resp.text()

            headers = {**_headers(client), "Sec-Fetch-Site": "cross-site"}
            resp = await client.post("/dgxm/consent", headers=headers, data="{}")
            assert resp.status == 403
            assert "cross-site consent" in await resp.text()

            headers = {**_headers(client), "Origin": "http://attacker.example"}
            resp = await client.post("/dgxm/consent", headers=headers, data="{}")
            assert resp.status == 403
            assert "consent Origin does not match" in await resp.text()
        finally:
            await client.close()

    asyncio.run(scenario())


def test_accept_without_a_live_pending_entry_is_refused(monkeypatch):
    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "accept", "key": "k" * 32, "id": "p-1"})
            assert resp.status == 409
            assert (await resp.json())["ok"] is False
        finally:
            await client.close()

    asyncio.run(scenario())


def test_accept_refuses_a_card_after_persisted_gate_fail(tmp_path, monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None
    _ledger(tmp_path, monkeypatch).record(
        COMBO, ARTIFACTS, "deadbeef", "FAIL",
        {"quarantine_levers": ["slab_weights", "lora_low_rss"]},
        CAPABILITY_CONTEXT)

    status, payload = consent_routes.handle_action(
        {"action": "accept", "key": card["key"], "id": card["id"]})

    assert status == 409
    assert payload["ok"] is False and "FAILED" in payload["detail"]
    assert recorded == []
    assert consent_pending.pending_count() == 0
    assert consent_store.read()["consents"] == {}


def test_consent_state_omits_quarantined_rows_without_mutating_them(
        tmp_path, monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    first = consent_pending.register_pending(_descriptor(path))
    assert first is not None
    assert consent_routes._accept(first["key"], first["id"])[0] == 200
    second = consent_pending.register_pending(_descriptor(path))
    assert second is not None
    _ledger(tmp_path, monkeypatch).record(
        COMBO, ARTIFACTS, "deadbeef", "FAIL",
        {"quarantine_levers": ["slab_weights", "lora_low_rss"]},
        CAPABILITY_CONTEXT)

    state = consent_routes.consent_state()

    assert state["pending"] == []
    assert state["active"] == []
    assert consent_pending.pending_count() == 1
    assert first["key"] in consent_store.read()["consents"]
    assert [row["action"] for row in recorded] == ["grant"]


def test_consent_state_uses_one_memo_snapshot_for_rows_and_quarantine(
        tmp_path, monkeypatch):
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder([]))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None and consent_routes._accept(card["key"], card["id"])[0] == 200
    first_snapshot = consent_store.read()
    second_snapshot = json.loads(json.dumps(first_snapshot))
    failed_context = {"worker_args": {"slab_weights": False}, "world": 2}
    second_snapshot["consents"][card["key"]]["capability_context"] = failed_context
    _ledger(tmp_path, monkeypatch).record(
        COMBO, ARTIFACTS, "deadbeef", "FAIL", context=failed_context)
    snapshots = iter((first_snapshot, second_snapshot, second_snapshot))
    reads: list[dict] = []

    def swapped_read():
        memo = next(snapshots)
        reads.append(memo)
        return memo

    monkeypatch.setattr(consent_store, "read", swapped_read)
    state = consent_routes.consent_state()

    assert len(reads) == 1
    assert [row["key"] for row in state["active"]] == [card["key"]]


def test_fail_then_pass_allows_the_fresh_consent(tmp_path, monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None
    ledger = _ledger(tmp_path, monkeypatch)
    context = CAPABILITY_CONTEXT
    ledger.record(
        COMBO, LEGACY_ARTIFACTS, "deadbeef", "FAIL",
        {"quarantine_levers": ["slab_weights", "lora_low_rss"]}, context)
    ledger.record(COMBO, ARTIFACTS, "deadbeef", "PASS", context=context)

    status, payload = consent_routes._accept(card["key"], card["id"])

    assert status == 200 and payload["ok"] is True
    assert [row["action"] for row in recorded] == ["grant"]
    assert consent_pending.resolve(
        kind="rescue-slab", path=path, context=CONTEXT) is not None


def test_pass_in_another_capability_context_does_not_clear_fail(tmp_path, monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    failed_context = {"worker_args": {"slab_weights": False}, "world": 2}
    card = consent_pending.register_pending(
        _descriptor(path, capability_context=failed_context))
    assert card is not None
    ledger = _ledger(tmp_path, monkeypatch)
    ledger.record(COMBO, ARTIFACTS, "deadbeef", "FAIL", context=failed_context)
    ledger.record(COMBO, ARTIFACTS, "deadbeef", "PASS", context=CAPABILITY_CONTEXT)

    status, payload = consent_routes._accept(card["key"], card["id"])

    assert status == 409 and "FAILED" in payload["detail"]
    assert recorded == []


@pytest.mark.parametrize("superseder", ["legacy", "wrong_source"])
def test_unscoped_pass_cannot_clear_unscoped_fail_for_contextual_consent(
        tmp_path, monkeypatch, superseder):
    from dgx_monarch import __version__
    from dgx_monarch.gate_ledger import GATE_PROTOCOL_VERSION

    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    first = consent_pending.register_pending(_descriptor(path))
    assert first is not None and consent_routes._accept(first["key"], first["id"])[0] == 200
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None
    ledger = _ledger(tmp_path, monkeypatch)
    ledger.record(COMBO, ARTIFACTS, "deadbeef", "FAIL")
    detail = ({} if superseder == "legacy" else {
        "gate_protocol": GATE_PROTOCOL_VERSION,
        "dgx_monarch": __version__,
        "dgx_source": "foreign-source",
    })
    ledger.record(COMBO, ARTIFACTS, "deadbeef", "PASS", detail=detail)

    state = consent_routes.consent_state()
    assert state["pending"] == [] and state["active"] == []
    assert consent_pending.pending_count() == 1
    assert first["key"] in consent_store.read()["consents"]
    status, payload = consent_routes._accept(card["key"], card["id"])

    assert status == 409 and "FAILED" in payload["detail"]
    assert consent_pending.pending_count() == 0
    assert first["key"] not in consent_store.read()["consents"]
    assert [row["action"] for row in recorded] == ["grant", "revoke"]


@pytest.mark.parametrize("stale_dimension", ["protocol", "package"])
def test_stale_contextual_pass_cannot_clear_compatible_historical_fail(
        tmp_path, monkeypatch, stale_dimension):
    from dgx_monarch import gate_ledger as ledger_mod

    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    first = consent_pending.register_pending(_descriptor(path))
    assert first is not None and consent_routes._accept(first["key"], first["id"])[0] == 200
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None
    ledger = _ledger(tmp_path, monkeypatch)
    # The FAIL comes from the running release, which is what makes the stale
    # PASS the subject. A scoped FAIL that is itself superseded retires for the
    # gate and for consent alike, covered in test_consent_wiring.py.
    ledger.record(COMBO, ARTIFACTS, "deadbeef", "FAIL", context=CAPABILITY_CONTEXT)
    with monkeypatch.context() as stale:
        if stale_dimension == "protocol":
            stale.setattr(ledger_mod, "GATE_PROTOCOL_VERSION",
                          ledger_mod.GATE_PROTOCOL_VERSION - 1)
        else:
            stale.setattr(ledger_mod, "__version__", "stale-package")
        ledger.record(COMBO, ARTIFACTS, "deadbeef", "PASS", context=CAPABILITY_CONTEXT)

    state = consent_routes.consent_state()
    assert state["pending"] == [] and state["active"] == []
    assert first["key"] in consent_store.read()["consents"]
    status, payload = consent_routes._accept(card["key"], card["id"])

    assert status == 409 and "FAILED" in payload["detail"]
    assert first["key"] not in consent_store.read()["consents"]
    assert [row["action"] for row in recorded] == ["grant", "revoke"]


def test_retesting_after_fail_preserves_quarantine_and_consumes_card(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None
    ledger = _ledger(tmp_path, monkeypatch)
    ledger.record(COMBO, ARTIFACTS, "deadbeef", "FAIL", context=CAPABILITY_CONTEXT)
    ledger.begin_retest_required(COMBO, ARTIFACTS, "deadbeef", [CAPABILITY_CONTEXT])

    state = consent_routes.consent_state()
    status, payload = consent_routes._accept(card["key"], card["id"])

    assert state["pending"] == []
    assert status == 409 and "FAILED" in payload["detail"]
    assert consent_pending.pending_count() == 0


def test_inconclusive_after_fail_preserves_quarantine_and_revokes(
        tmp_path, monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    first = consent_pending.register_pending(_descriptor(path))
    assert first is not None and consent_routes._accept(first["key"], first["id"])[0] == 200
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None
    ledger = _ledger(tmp_path, monkeypatch)
    ledger.record(COMBO, ARTIFACTS, "deadbeef", "FAIL", context=CAPABILITY_CONTEXT)
    ledger.record(COMBO, ARTIFACTS, "deadbeef", "INCONCLUSIVE",
                  context=CAPABILITY_CONTEXT)

    state = consent_routes.consent_state()
    status, payload = consent_routes._accept(card["key"], card["id"])

    assert state["pending"] == [] and state["active"] == []
    assert status == 409 and "FAILED" in payload["detail"]
    assert consent_pending.pending_count() == 0
    assert first["key"] not in consent_store.read()["consents"]
    assert [row["action"] for row in recorded] == ["grant", "revoke"]


@pytest.mark.parametrize(("kind", "listed"), [("no_material", True), ("unproven", False)])
def test_the_panel_lists_and_accepts_a_rescue_after_a_gate_that_compared_nothing(
        tmp_path, monkeypatch, kind, listed):
    """A card with no context of its own reads every scope; a no-material verdict
    in the gate's scopes holds nothing against it, an unproven one still denies."""
    from no_material_ledger_rows import write_ceremony_rows

    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path, capability_context=None))
    assert card is not None
    write_ceremony_rows(_ledger(tmp_path, monkeypatch), COMBO, ARTIFACTS, kind=kind)

    state = consent_routes.consent_state()
    status, payload = consent_routes._accept(card["key"], card["id"])

    assert ([row["key"] for row in state["pending"]] == [card["key"]]) is listed
    if listed:
        assert status == 200 and payload["ok"] is True
        assert [row["action"] for row in recorded] == ["grant"]
    else:
        assert status == 409 and "was INCONCLUSIVE" in payload["detail"]
        assert recorded == [] and consent_pending.pending_count() == 1


@pytest.mark.parametrize("terminal", ["INCONCLUSIVE", "RETESTING"])
def test_foreign_source_terminal_cannot_mask_older_fail(
        tmp_path, monkeypatch, terminal):
    from dgx_monarch import runtime_provenance

    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    first = consent_pending.register_pending(_descriptor(path))
    assert first is not None and consent_routes._accept(first["key"], first["id"])[0] == 200
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None
    ledger = _ledger(tmp_path, monkeypatch)
    ledger.record(COMBO, ARTIFACTS, "deadbeef", "FAIL", context=CAPABILITY_CONTEXT)
    if terminal == "RETESTING":
        ledger.begin_retest_required(COMBO, ARTIFACTS, "deadbeef", [CAPABILITY_CONTEXT])
    else:
        ledger.record(COMBO, ARTIFACTS, "deadbeef", terminal,
                      context=CAPABILITY_CONTEXT)
    monkeypatch.setattr(
        runtime_provenance, "cached_dgx_source_manifest_sha256",
        lambda: "foreign-runtime-source")

    state = consent_routes.consent_state()
    assert state["pending"] == [] and state["active"] == []
    assert first["key"] in consent_store.read()["consents"]
    status, payload = consent_routes._accept(card["key"], card["id"])

    assert status == 409 and "FAILED" in payload["detail"]
    assert first["key"] not in consent_store.read()["consents"]
    assert [row["action"] for row in recorded] == ["grant", "revoke"]


@pytest.mark.parametrize("failure", ["ledger_scan", "output_directory"])
def test_quarantine_read_failure_hides_and_refuses_without_mutation(
        tmp_path, monkeypatch, failure):
    from dgx_monarch.gate_ledger import GateLedger

    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    _ledger(tmp_path, monkeypatch)
    path = _checkpoint(tmp_path)
    first = consent_pending.register_pending(_descriptor(path))
    assert first is not None and consent_routes._accept(first["key"], first["id"])[0] == 200
    second = consent_pending.register_pending(_descriptor(path))
    assert second is not None

    def unreadable(*_args, **_kwargs):
        raise OSError("ledger unavailable")

    if failure == "ledger_scan":
        monkeypatch.setattr(GateLedger, "entries_with_integrity", unreadable)
    else:
        sys.modules["folder_paths"].get_output_directory = unreadable

    state = consent_routes.consent_state()
    status, payload = consent_routes._accept(second["key"], second["id"])

    assert state["pending"] == [] and state["active"] == []
    assert status == 409 and "could not be read" in payload["detail"]
    assert consent_pending.pending_count() == 1
    assert first["key"] in consent_store.read()["consents"]
    assert [row["action"] for row in recorded] == ["grant"]


def test_torn_row_after_fail_then_pass_hides_and_refuses_without_mutation(
        tmp_path, monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    first = consent_pending.register_pending(_descriptor(path))
    assert first is not None and consent_routes._accept(first["key"], first["id"])[0] == 200
    second = consent_pending.register_pending(_descriptor(path))
    assert second is not None
    ledger = _ledger(tmp_path, monkeypatch)
    ledger.record(COMBO, ARTIFACTS, "deadbeef", "FAIL", context=CAPABILITY_CONTEXT)
    ledger.record(COMBO, ARTIFACTS, "deadbeef", "PASS", context=CAPABILITY_CONTEXT)
    with open(ledger.path, "ab") as handle:
        handle.write(b'{"key":"concealed-newer-row"')

    state = consent_routes.consent_state()
    status, payload = consent_routes._accept(second["key"], second["id"])

    assert state["pending"] == [] and state["active"] == []
    assert status == 409 and "unambiguously" in payload["detail"]
    assert consent_pending.pending_count() == 1
    assert first["key"] in consent_store.read()["consents"]
    assert [row["action"] for row in recorded] == ["grant"]


@pytest.mark.parametrize("epoch", [10 ** 1000, float("inf")], ids=["overflow", "infinity"])
def test_hostile_grant_epoch_cannot_poison_active_list_or_state(
        tmp_path, monkeypatch, epoch):
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder([]))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None and consent_routes._accept(card["key"], card["id"])[0] == 200
    with open(consent_store.MEMO_PATH) as handle:
        memo = json.load(handle)
    memo["consents"][card["key"]]["granted_epoch"] = epoch
    with open(consent_store.MEMO_PATH, "w") as handle:
        json.dump(memo, handle)

    assert consent_store.list_active() == []
    assert consent_routes.consent_state()["active"] == []
    assert consent_store.lookup("rescue-slab", path, CONTEXT) is None


def test_one_click_writes_one_ledger_row_then_the_memo(tmp_path, monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})
            assert resp.status == 200
            body = await resp.json()
            assert body["ok"] is True
            assert body["ledger"] == {"recorded": True, "key": f"audit:waiver:rescue-slab:{COMBO}"}
            assert body["consent"]["consent_source"] == "panel"

            # a second click on a stale tab grants nothing new
            resp = await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})
            assert resp.status == 409
        finally:
            await client.close()

    asyncio.run(scenario())

    assert len(recorded) == 1
    row = recorded[0]
    assert row["action"] == "grant" and row["kind"] == "rescue-slab"
    assert row["target_guard"] == "stock_load_preflight"
    assert row["consent_source"] == "panel"
    assert row["artifacts"] == ARTIFACTS and row["combo_key"] == COMBO
    assert row["memo_context"] == CONTEXT, "the row fingerprints the NARROW memo context"
    assert row["capability_context"]["world"] == 1, "and records the full trust context"
    assert row["file_identity"] == consent_store.file_identity(path)
    assert row["consent_id"] == card["consent_id"]
    assert "61.7 GiB" in row["reason"] and len(row["reason"]) <= consent_routes.REASON_MAX_CHARS
    assert row["stamp"] is None, "a capacity rescue stamps no output"

    grant = consent_pending.resolve(kind="rescue-slab", path=path, context=CONTEXT)
    assert grant is not None and grant.consent_source == "panel"
    assert grant.id == row["consent_id"]
    assert consent_pending.pending_count() == 0


@pytest.mark.parametrize(("sent", "recorded_as"), [
    ({}, "panel"), ({"source": "panel"}, "panel"), ({"source": "studio"}, "studio"),
], ids=["absent", "panel", "studio"])
def test_an_accept_is_recorded_under_the_interface_that_sent_it(tmp_path, monkeypatch, sent, recorded_as):
    """Studio's accept names Studio in the row, the memo and the grant; no field is the panel."""
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "accept", "key": card["key"], "id": card["id"], **sent})
            assert resp.status == 200
            assert (await resp.json())["consent"]["consent_source"] == recorded_as
        finally:
            await client.close()

    asyncio.run(scenario())

    assert [row["consent_source"] for row in recorded] == [recorded_as]
    grant = consent_pending.resolve(kind="rescue-slab", path=path, context=CONTEXT)
    assert grant is not None and grant.consent_source == recorded_as
    assert consent_store.list_active()[0]["consent_source"] == recorded_as


@pytest.mark.parametrize("source", ["cli", "env", "auto_rescue", "Studio", "", None, ["studio"], {"studio": 1}, 1],
                         ids=["cli", "env", "auto-rescue", "capitalized", "empty", "null", "list", "object",
                              "number"])
def test_an_unknown_source_refuses_with_the_400_shape_and_writes_nothing(tmp_path, monkeypatch, source):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            for body in ({"action": "accept", "key": card["key"], "id": card["id"]},
                         {"action": "auto_rescue", "value": True}):
                resp = await _post(client, {**body, "source": source})
                assert resp.status == 400
                assert await resp.json() == {"ok": False, "detail": "consent source must be panel or studio"}
        finally:
            await client.close()

    asyncio.run(scenario())

    assert recorded == []
    assert consent_pending.pending_count() == 1
    assert consent_store.read()["consents"] == {} and consent_store.auto_rescue() is False


def test_the_standing_toggle_records_the_interface_that_set_it(monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    assert consent_routes.handle_action({"action": "auto_rescue", "value": True, "source": "studio"})[0] == 200
    assert consent_routes.handle_action({"action": "auto_rescue", "value": False})[0] == 200
    assert [(row["action"], row["consent_source"]) for row in recorded] == [("grant", "studio"), ("revoke", "panel")]


def test_a_checkpoint_that_changed_since_the_refusal_is_refused_not_laundered(
        tmp_path, monkeypatch):
    """The card was minted for the bytes that were on disk when the render
    refused. If the file changed in between, granting under the old key would
    file the memo where no lookup can find it while the permanent row named a
    different file: refuse, and ask again."""
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    assert card is not None
    with open(path, "ab") as handle:            # a re-stage, an rsync, a touch
        handle.write(b"more bytes")

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})
            assert resp.status == 409
            body = await resp.json()
            assert body["ok"] is False
            assert "missing, changed or on a disk mounted again" in body["detail"]
        finally:
            await client.close()

    asyncio.run(scenario())
    assert recorded == []
    assert consent_store.read()["consents"] == {}


def test_accepting_an_already_granted_consent_writes_no_second_row(tmp_path, monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            first = await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})
            assert first.status == 200
            again = consent_pending.register_pending(_descriptor(path))
            resp = await _post(client, {"action": "accept", "key": again["key"], "id": again["id"]})
            assert resp.status == 200
            assert (await resp.json())["already"] is True
        finally:
            await client.close()

    asyncio.run(scenario())
    assert len(recorded) == 1


def test_a_waiver_that_cannot_be_audited_is_not_granted(tmp_path, monkeypatch):
    """Ledger first, memo second, fail closed: an unrecorded bypass must not
    exist, and the card stays so the user can click again."""
    monkeypatch.setattr(consent_routes, "record_waiver", lambda **_kwargs: None)
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})
            assert resp.status == 503
            assert "could not be recorded" in (await resp.json())["detail"]
        finally:
            await client.close()

    asyncio.run(scenario())
    assert consent_store.read()["consents"] == {}
    assert consent_pending.pending_count() == 1


def test_a_memo_that_cannot_be_saved_is_a_503(tmp_path, monkeypatch):
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder([]))
    monkeypatch.setattr(consent_store, "grant", lambda *a, **k: (_ for _ in ()).throw(
        consent_store.ConsentStoreError("read-only file system")))
    card = consent_pending.register_pending(_descriptor(_checkpoint(tmp_path)))

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})
            assert resp.status == 503
            assert "could not be saved" in (await resp.json())["detail"]
        finally:
            await client.close()

    asyncio.run(scenario())


def test_dismiss_is_not_consent(tmp_path, monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    card = consent_pending.register_pending(_descriptor(_checkpoint(tmp_path)))

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "dismiss", "key": card["key"], "id": card["id"]})
            assert resp.status == 200
            assert (await resp.json())["dismissed"] is True
        finally:
            await client.close()

    asyncio.run(scenario())
    assert recorded == []
    assert consent_store.read()["consents"] == {}
    assert consent_pending.pending_count() == 0


def test_revoke_removes_the_authorization_and_audits_it(tmp_path, monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})
            listing = await (await client.get("/dgxm/consents")).json()
            assert [row["style"] for row in listing["active"]] == ["capacity"]
            assert listing["active"][0]["consent_source"] == "panel"

            resp = await _post(client, {"action": "revoke", "key": card["key"], "id": "c-x"})
            assert resp.status == 200
            assert (await resp.json()) == {"ok": True, "already": False}
            resp = await _post(client, {"action": "revoke", "key": card["key"], "id": "c-x"})
            assert (await resp.json())["already"] is True
        finally:
            await client.close()

    asyncio.run(scenario())
    assert [row["action"] for row in recorded] == ["grant", "revoke"]
    assert recorded[1]["consent_id"] == recorded[0]["consent_id"]
    assert consent_pending.resolve(kind="rescue-slab", path=path, context=CONTEXT) is None


def _unreadable_memo(patched):
    """Make the memo file raise an OS error on open, as an I/O fault or a lost permission does."""
    real_open = open

    def unreadable(file, *args, **kwargs):
        if str(file) == consent_store.MEMO_PATH:
            raise PermissionError(13, "Permission denied")
        return real_open(file, *args, **kwargs)

    patched.setattr("builtins.open", unreadable)


def _granted(tmp_path, name, kind="rescue-slab", weight_dtype="default"):
    # Writing the file again would give it a new identity, which drops its earlier grants.
    path = str(tmp_path / name) if (tmp_path / name).exists() else _checkpoint(tmp_path, name)
    context = {**CONTEXT, "weight_dtype": weight_dtype}
    key, spec = consent_store.memo_key(kind, path, context), consent_pending.KIND_SPECS[kind]
    consent_store.grant(consent_store.ConsentRecord(
        id=f"{len(consent_store.read()['consents']):032x}", kind=kind,
        target_guard=spec.default_guard, waiver_class=spec.refusal_class, artifact=name, path=path,
        file_identity=consent_store.file_identity(path), memo_context=context,
        granted_at="2026-12-01 00:00:00", granted_epoch=1.0e9 + 1.0e8, consent_source="panel",
        reason="needs slab", ledger_key="waiver:rescue-slab:" + COMBO, combo_key=COMBO,
        artifacts=ARTIFACTS, artifacts_legacy=LEGACY_ARTIFACTS, artifacts_legacy_complete=True,
        unet_name=name), key)
    return key


def test_a_gate_fail_revokes_every_class_c_consent_for_the_checkpoint_and_audits_each(
        tmp_path, monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    first = _granted(tmp_path, "failed.safetensors")
    _granted(tmp_path, "failed.safetensors", weight_dtype="fp8_e4m3fn")
    waiver = _granted(tmp_path, "failed.safetensors", kind="waive-known-wrong:ring-pad")
    other = _granted(tmp_path, "other.safetensors")

    assert consent_routes.revoke_for_gate_fail("failed.safetensors") == 2
    assert set(consent_store.read()["consents"]) == {waiver, other}
    assert [(row["action"], row["revoked_by"]) for row in recorded] == [("revoke", "gate_fail")] * 2
    assert consent_routes.revoke_memo_key(first) is False


def test_a_gate_fail_on_an_unreadable_memo_raises_and_its_caller_logs_at_error(tmp_path, monkeypatch):
    """A memo that cannot be read at the FAIL must not read as holding nothing: the
    disproved grant would come back live once the quarantine lifts."""
    from dgx_monarch.nodes import consent_rescue

    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder([]))
    _granted(tmp_path, "failed.safetensors")
    errors: list[str] = []
    monkeypatch.setattr(consent_rescue.log, "error", lambda message, *args: errors.append(message % args))
    model = types.SimpleNamespace(unet_name="failed.safetensors")
    with monkeypatch.context() as patched:
        _unreadable_memo(patched)
        with pytest.raises(consent_store.ConsentStoreError):
            consent_routes.revoke_for_gate_fail("failed.safetensors")
        with pytest.raises(consent_store.ConsentStoreError):
            consent_routes.revoke_memo_key("k" * 32)
        consent_rescue.revoke_consents_after_gate_fail(model, [consent_rescue.QUARANTINE_LEVER])
    assert len(errors) == 1, errors
    assert "failed.safetensors" in errors[0] and consent_store.MEMO_PATH in errors[0]
    assert [row["artifact"] for row in consent_store.list_active()] == ["failed.safetensors"]


def test_a_gate_fail_on_an_undecodable_memo_sets_it_aside_so_no_grant_survives(tmp_path, monkeypatch):
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder([]))
    _granted(tmp_path, "failed.safetensors")
    with open(consent_store.MEMO_PATH, "w") as handle:
        handle.write("{corrupt json")
    assert consent_routes.revoke_for_gate_fail("failed.safetensors") == 0
    assert not os.path.exists(consent_store.MEMO_PATH)
    assert os.path.exists(consent_store.MEMO_PATH + ".corrupt-1")
    assert consent_store.read()["consents"] == {}


def test_a_grant_on_an_unreadable_memo_is_a_503_naming_the_file_and_the_step(tmp_path, monkeypatch):
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder([]))
    card = consent_pending.register_pending(_descriptor(_checkpoint(tmp_path)))
    with monkeypatch.context() as patched:
        _unreadable_memo(patched)
        status, payload = consent_routes.handle_action(
            {"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 503 and payload["ok"] is False
    assert consent_store.MEMO_PATH in payload["detail"] and "move it aside" in payload["detail"]
    assert consent_pending.pending_count() == 1  # the card stays for a retry


def test_a_grant_on_an_undecodable_memo_lands_and_keeps_the_old_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder([]))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    os.makedirs(os.path.dirname(consent_store.MEMO_PATH), exist_ok=True)
    with open(consent_store.MEMO_PATH, "w") as handle:
        handle.write("{corrupt json")
    # The panel's read reports the memo and lists no grant from it.
    state = consent_routes.consent_state()
    assert consent_store.MEMO_PATH in state["memo_problem"] and state["active"] == []
    status, payload = consent_routes.handle_action({"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 200 and payload["ok"] is True
    assert consent_pending.resolve(kind="rescue-slab", path=path, context=CONTEXT) is not None
    with open(consent_store.MEMO_PATH + ".corrupt-1") as handle:
        assert handle.read() == "{corrupt json"
    assert consent_routes.consent_state()["memo_problem"] is None


def _card_for_prompt(tmp_path, prompt_id):
    """A live card held by ``prompt_id`` (None: raised outside any prompt), however the
    driver reads the prompt that raised it."""
    card = consent_pending.register_pending(_descriptor(_checkpoint(tmp_path)))
    assert card is not None
    with consent_pending._PENDING_LOCK:
        consent_pending._PENDING[card["key"]].prompt_id = prompt_id
    return card


@pytest.mark.parametrize("action", ["accept", "dismiss"])
def test_a_request_naming_another_prompt_is_refused_and_the_card_stays(tmp_path, monkeypatch, action):
    """An automatic client names the prompt it queued; a card another prompt has since
    taken over (same question, same key and id) is not its to answer."""
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    card = _card_for_prompt(tmp_path, "prompt-b")
    assert [listed.get("prompt_id") for listed in consent_pending.pending_cards()] == ["prompt-b"]

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": action, "key": card["key"], "id": card["id"],
                                        "prompt_id": "prompt-a"})
            assert resp.status == 409
            body = await resp.json()
            assert body["ok"] is False and "another prompt" in body["detail"]
            assert consent_pending.pending_count() == 1
            resp = await _post(client, {"action": action, "key": card["key"], "id": card["id"],
                                        "prompt_id": "prompt-b"})
            assert resp.status == 200 and (await resp.json())["ok"] is True
        finally:
            await client.close()

    asyncio.run(scenario())
    assert consent_pending.pending_count() == 0
    assert [row["action"] for row in recorded] == (["grant"] if action == "accept" else [])


def test_a_card_raised_outside_any_prompt_refuses_a_request_that_names_one(tmp_path, monkeypatch):
    card = _card_for_prompt(tmp_path, None)
    status, payload = consent_routes.handle_action(
        {"action": "dismiss", "key": card["key"], "id": card["id"], "prompt_id": "prompt-a"})
    assert status == 409 and consent_pending.pending_count() == 1
    assert "this consent card names no prompt" in payload["detail"]
    assert "the card stays for the panel" in payload["detail"] and "another prompt" not in payload["detail"]
    status, _payload = consent_routes.handle_action(
        {"action": "dismiss", "key": card["key"], "id": card["id"], "prompt_id": 7})
    assert status == 400 and consent_pending.pending_count() == 1
    status, payload = consent_routes.handle_action({"action": "dismiss", "key": card["key"], "id": card["id"]})
    assert status == 200 and payload["dismissed"] is True


def test_the_auto_rescue_toggle_clears_only_auto_eligible_cards(tmp_path, monkeypatch):
    recorded: list = []
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder(recorded))
    path = _checkpoint(tmp_path)
    consent_pending.register_pending(_descriptor(path))
    accuracy = consent_pending.ConsentDescriptor(
        kind="waive-known-wrong:ring-pad", path=path,
        memo_context=consent_pending.consent_context(
            "waive-known-wrong:ring-pad", combo_key=COMBO, topology="ring2", world=2),
        combo_key=COMBO, artifacts=ARTIFACTS)
    with consent_pending._PENDING_LOCK:
        consent_pending._PENDING["k-card"] = consent_pending.PendingConsent(
            id="p-accuracy", key="k-card", descriptor=consent_pending.describe(accuracy))

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "auto_rescue", "value": True})
            assert resp.status == 200
            body = await resp.json()
            assert body == {"ok": True, "auto_rescue": True, "cleared": 1}

            resp = await client.get("/dgxm/consents")
            payload = await resp.json()
            assert payload["auto_rescue"] is True
            assert [card["kind"] for card in payload["pending"]] == ["waive-known-wrong:ring-pad"]

            resp = await _post(client, {"action": "auto_rescue", "value": "yes"})
            assert resp.status == 400
        finally:
            await client.close()

    asyncio.run(scenario())
    assert consent_store.auto_rescue() is True
    # A standing authorization is itself a bypass decision, so it is audited
    # once; every rescue it later covers still writes its own row.
    assert [row["kind"] for row in recorded] == [consent_routes.STANDING_KIND]
    assert recorded[0]["action"] == "grant" and recorded[0]["target_guard"] is None


def test_disabling_the_toggle_keeps_existing_memos(tmp_path, monkeypatch):
    monkeypatch.setattr(consent_routes, "record_waiver", _fake_recorder([]))
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})
            await _post(client, {"action": "auto_rescue", "value": True})
            resp = await _post(client, {"action": "auto_rescue", "value": False})
            assert (await resp.json())["auto_rescue"] is False
        finally:
            await client.close()

    asyncio.run(scenario())
    assert consent_pending.resolve(kind="rescue-slab", path=path, context=CONTEXT) is not None


def test_malformed_oversized_and_flooding_requests_are_refused(monkeypatch):
    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await client.post("/dgxm/consent", headers=_headers(client), data="not json")
            assert resp.status == 400

            resp = await client.post("/dgxm/consent", headers=_headers(client), data="[1,2]")
            assert resp.status == 400

            resp = await _post(client, {"action": "fly-away", "key": "k", "id": "p"})
            assert resp.status == 400

            resp = await _post(client, {"action": "accept", "id": "p-1"})
            assert resp.status == 400

            big = "x" * (consent_routes.MAX_BODY_BYTES + 64)
            resp = await client.post("/dgxm/consent", headers=_headers(client),
                                     data=json.dumps({"action": "dismiss", "key": big, "id": "p"}))
            assert resp.status == 413

            statuses = []
            for _ in range(12):
                resp = await _post(client, {"action": "revoke", "key": "k" * 32})
                statuses.append(resp.status)
            assert 429 in statuses
            assert statuses.index(429) >= consent_routes.RATE_LIMIT_N - 5
        finally:
            await client.close()

    asyncio.run(scenario())


def test_the_recycle_boundary_is_unchanged_by_the_generalized_helper():
    from dgx_monarch.nodes.routes import _action_request_allowed, _recycle_request_allowed

    headers = {"Host": "127.0.0.1:8188", "Origin": "http://127.0.0.1:8188",
               "Sec-Fetch-Site": "same-origin", "X-DGXM-Action": "recycle"}
    assert _recycle_request_allowed(headers, "http") == (True, "")
    assert _action_request_allowed(headers, "http", "consent")[0] is False
    consent = {**headers, "X-DGXM-Action": "consent"}
    assert _recycle_request_allowed(consent, "http")[0] is False
    assert _action_request_allowed(consent, "http", "consent") == (True, "")


def test_the_panel_gate_chips_never_count_a_waiver_as_a_verdict(tmp_path, monkeypatch):
    """The summary feeds the panel chips and `dgxm top`. A waiver counted there
    reads as a lost gate."""
    from dgx_monarch.gate_ledger import GateLedger
    from dgx_monarch.nodes import routes as routes_mod

    fake_folder = types.ModuleType("folder_paths")
    fake_folder.get_output_directory = lambda: str(tmp_path)
    monkeypatch.setitem(sys.modules, "folder_paths", fake_folder)

    ledger = GateLedger(str(tmp_path))
    ledger.record(COMBO, "a" * 64, "commit0", "PASS", {"model": "m.safetensors"}, {"world": 1})
    assert consent_routes.record_waiver(**_seam_fields()) is not None

    summary = routes_mod._ledger_summary()
    assert summary["combinations"] == {"PASS": 1}
    assert summary["waivers"] == 1
    assert len(summary["latest"]) == 1


def test_status_node_projects_real_public_ledger_rows(tmp_path, monkeypatch):
    from dgx_monarch.gate_ledger import GateLedger
    from dgx_monarch.nodes import ops as ops_mod

    ledger = GateLedger(str(tmp_path))
    ledger.record(
        COMBO,
        "a" * 64,
        "commit0",
        "PASS",
        {"model": "m.safetensors"},
        {"world": 1},
    )

    class Handle:
        @staticmethod
        def call_all(endpoint, timeout_s):
            assert (endpoint, timeout_s) == ("status", 60)
            return [{"rank": 0, "healthy": True}]

    handle = Handle()
    monkeypatch.setattr(ops_mod, "ensure_live", lambda candidate: candidate)
    result = ops_mod.DGXMonarchStatus().status(
        types.SimpleNamespace(handle=handle)
    )
    payload = json.loads(result["result"][0])

    assert payload["workers"] == [{"rank": 0, "healthy": True}]
    assert payload["identity_gates"] == {
        "combinations": {"PASS": 1},
        "ledger": "output/dgxm_gate_ledger.jsonl",
    }


def _seam_fields(**overrides):
    fields = {
        "action": "grant", "kind": "rescue-slab", "target_guard": "stock_load_preflight",
        "consent_id": "a" * 32, "consent_source": "panel",
        "reason": "because it does not fit", "combo_key": COMBO, "artifacts": ARTIFACTS,
        "memo_context": dict(CONTEXT), "capability_context": {"world": 2},
        "unet_name": "m.safetensors", "file_identity": "1:2:3:4:5", "loras": 0,
    }
    fields.update(overrides)
    return fields


def test_the_ledger_seam_writes_a_real_v9_waiver_row(tmp_path, monkeypatch):
    """End to end against the ledger's own audit-row builder: a signature or
    vocabulary drift fails here rather than at a user's click."""
    fake_folder = types.ModuleType("folder_paths")
    fake_folder.get_output_directory = lambda: str(tmp_path)
    monkeypatch.setitem(sys.modules, "folder_paths", fake_folder)

    key = consent_routes.record_waiver(**_seam_fields())
    assert key == f"audit:waiver:rescue-slab:{COMBO}"

    rows = [json.loads(line) for line in
            open(os.path.join(str(tmp_path), "dgxm_gate_ledger.jsonl"))]
    assert len(rows) == 1
    row = rows[0]
    assert row["key"] == key and row["verdict"] == "WAIVER"
    assert row["artifacts"] == ARTIFACTS
    assert row["gate_protocol"] >= 9
    assert row["waiver_kind"] == "rescue-slab" and row["waiver_class"] == "C"
    assert row["action"] == "grant" and row["consent_source"] == "panel"
    assert row["consent_id"] == "a" * 32
    assert json.loads(row["capability_context"])["record"] == "waiver"

    # and the audit row is invisible to the verdict counters
    from dgx_monarch.gate_audit import trust_rows

    assert trust_rows(rows) == []


def test_the_ledger_seam_writes_a_studio_row(tmp_path):
    """The ledger's own builder takes the Studio source, so a Studio accept is never refused as a 503."""
    key = consent_routes.record_waiver(**_seam_fields(consent_source="studio"))
    assert key == f"audit:waiver:rescue-slab:{COMBO}"
    with open(os.path.join(str(tmp_path), "dgxm_gate_ledger.jsonl")) as handle:
        rows = [json.loads(line) for line in handle]
    assert [(row["action"], row["consent_source"]) for row in rows] == [("grant", "studio")]


def test_the_ledger_seam_fails_closed(tmp_path, monkeypatch):
    fake_folder = types.ModuleType("folder_paths")
    fake_folder.get_output_directory = lambda: str(tmp_path)
    monkeypatch.setitem(sys.modules, "folder_paths", fake_folder)

    # a malformed field (an unknown guard for this kind) records nothing
    assert consent_routes.record_waiver(**_seam_fields(target_guard="not_a_guard")) is None
    assert not os.path.exists(os.path.join(str(tmp_path), "dgxm_gate_ledger.jsonl"))

    # an unwritable ledger refuses the grant instead of granting it silently
    from dgx_monarch import gate_audit

    def refuse(*_a, **_k):
        from dgx_monarch.gate_audit_vocab import WaiverNotAuditedError

        raise WaiverNotAuditedError("output directory is not writable")

    monkeypatch.setattr(gate_audit, "record_waiver_grant", refuse)
    assert consent_routes.record_waiver(**_seam_fields()) is None

    monkeypatch.setattr(gate_audit, "record_waiver", lambda *a, **k: False)
    assert consent_routes.record_waiver(**_seam_fields(action="revoke", revoked_by="user")) is None

    # and a driver that cannot import a module the ledger write needs (folder_paths here) refuses too
    monkeypatch.setitem(sys.modules, "folder_paths", None)
    assert consent_routes.record_waiver(**_seam_fields()) is None


def _failing_directory_sync(_directory):
    raise OSError(5, "directory sync failed")


def _toggle(monkeypatch, value):
    """Set the standing toggle through the real route and the real ledger."""
    seen = {}

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "auto_rescue", "value": value})
            seen["status"], seen["body"] = resp.status, await resp.json()
        finally:
            await client.close()

    asyncio.run(scenario())
    return seen["status"], seen["body"]


def _standing_rows(tmp_path):
    from dgx_monarch.gate_ledger import GateLedger

    return [(row["waiver_kind"], row["action"]) for row in GateLedger(str(tmp_path)).entries()]


def test_the_toggle_turns_off_when_its_revoke_row_is_read_but_its_directory_did_not_sync(
        tmp_path, monkeypatch):
    """Revoking is the safe direction: the revoke row is in the ledger and every
    reader reads it, so the bypass goes off, and the answer says the row may not
    survive a power cut."""
    from dgx_monarch import gate_ledger_io

    assert _toggle(monkeypatch, True)[0] == 200
    monkeypatch.setattr(gate_ledger_io, "fsync_directory", _failing_directory_sync)
    status, body = _toggle(monkeypatch, False)
    assert status == 200, body
    assert (body["ok"], body["auto_rescue"]) == (True, False) and "detail" not in body
    assert body["notice"].startswith(
        "The toggle is off. Its revoke row is in the identity-gate ledger and readers read it")
    assert "may not survive a power cut" in body["notice"]
    assert consent_store.auto_rescue() is False
    kind = consent_routes.STANDING_KIND
    assert _standing_rows(tmp_path) == [(kind, "grant"), (kind, "revoke")]


def test_the_toggle_holds_when_its_grant_is_not_durable_or_not_written(tmp_path, monkeypatch):
    """A grant whose row is not durable is refused, as every consent is, and the
    answer says its row is in the ledger; a grant whose row was not written at
    all is refused with the words it had. Turning the toggle off is the
    revoke's case (the tests below)."""
    from dgx_monarch import gate_ledger_io

    kind = consent_routes.STANDING_KIND
    with monkeypatch.context() as unsynced:
        unsynced.setattr(gate_ledger_io, "fsync_directory", _failing_directory_sync)
        status, body = _toggle(monkeypatch, True)
    assert status == 503 and "the toggle did not change" in body["detail"]
    assert body["detail"].startswith(
        "the standing authorization's row is in the identity-gate ledger and readers read it")
    assert "check the disk that holds the ComfyUI output directory" in body["detail"]
    assert consent_store.auto_rescue() is False
    assert _standing_rows(tmp_path) == [(kind, "grant")]

    def no_space(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as full:
        full.setattr(gate_ledger_io, "_open_locked", no_space)
        status, body = _toggle(monkeypatch, True)
    assert status == 503 and body["detail"].startswith("the standing authorization could not be recorded")
    assert "the toggle did not change" in body["detail"]
    assert consent_store.auto_rescue() is False
    assert _standing_rows(tmp_path) == [(kind, "grant")]
    status, body = _toggle(monkeypatch, True)
    assert (status, body) == (200, {"ok": True, "auto_rescue": True, "cleared": 0})
    assert consent_store.auto_rescue() is True


NOT_RECORDED = ("The toggle is off. Its revoke could not be recorded in the identity-gate ledger, so the "
                "ledger may still show the standing authorization as granted. The ComfyUI log says why; check that "
                "the ComfyUI output directory is there and writable.")


def _ledger_fsync_fails(tmp_path, monkeypatch):
    """The ledger file's own fsync fails once; every other fsync (the memo's) runs."""
    real_fsync = os.fsync
    ledger = tmp_path / "dgxm_gate_ledger.jsonl"

    def fsync(fd):
        if ledger.exists() and os.fstat(fd).st_ino == ledger.stat().st_ino:
            raise OSError(5, "row fsync failed")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)


@pytest.mark.parametrize("fault", ["no_space", "row_fsync"])
def test_the_toggle_turns_off_when_its_revoke_row_is_not_written(tmp_path, monkeypatch, fault):
    """Revoking is the safe direction: the setting goes off first, and a revoke
    row not written (no space, or its own fsync failed, which may leave it read)
    leaves the toggle off, with a 200 that says the ledger may still show the
    standing authorization as granted."""
    from dgx_monarch import gate_ledger_io

    kind = consent_routes.STANDING_KIND
    assert _toggle(monkeypatch, True)[0] == 200

    def no_space(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as broken:
        if fault == "no_space":
            broken.setattr(gate_ledger_io, "_open_locked", no_space)
        else:
            _ledger_fsync_fails(tmp_path, broken)
        status, body = _toggle(monkeypatch, False)
    assert status == 200, body
    assert body == {"ok": True, "auto_rescue": False, "cleared": 0, "notice": NOT_RECORDED}
    assert consent_store.auto_rescue() is False
    written = [(kind, "grant")] + ([(kind, "revoke")] if fault == "row_fsync" else [])
    assert _standing_rows(tmp_path) == written
    status, body = _toggle(monkeypatch, False)
    assert (status, body) == (200, {"ok": True, "auto_rescue": False, "cleared": 0})


def test_the_toggle_turns_off_before_its_revoke_row_and_on_after_its_grant_row(monkeypatch):
    """A revoke changes the memo first, a grant writes its row first."""
    order: list = []

    def recorder(**kwargs):
        order.append(("row", kwargs["action"]))
        return f"audit:waiver:{kwargs['kind']}:{kwargs['combo_key']}"

    real_set = consent_store.set_auto_rescue
    monkeypatch.setattr(consent_routes, "record_waiver", recorder)
    monkeypatch.setattr(consent_store, "set_auto_rescue",
                        lambda value: (order.append(("memo", value)), real_set(value))[1])
    assert _toggle(monkeypatch, True)[0] == 200
    assert _toggle(monkeypatch, False)[0] == 200
    assert order == [("row", "grant"), ("memo", True), ("memo", False), ("row", "revoke")]


def _memo_not_replaced(_path, _memo):
    raise OSError(28, "No space left on device")


def _memo_directory_unsynced(_path):
    raise OSError(5, "memo directory sync failed")


def test_a_toggle_whose_memo_is_not_replaced_does_not_change_and_writes_no_revoke_row(tmp_path, monkeypatch):
    """The store failed before its replace, so the memo still reads as it was: a
    503 that says the toggle did not change, in either direction, and no revoke
    row for a toggle that did not change (an ON's grant row comes first, as ever)."""
    kind = consent_routes.STANDING_KIND
    for value, before in ((True, False), (False, True)):
        with monkeypatch.context() as full:
            full.setattr(consent_memo_file, "write_atomic", _memo_not_replaced)
            status, body = _toggle(monkeypatch, value)
        assert status == 503 and "notice" not in body
        assert body["detail"].startswith("the toggle could not be saved and did not change: consent memo")
        assert "No space left on device" in body["detail"]
        assert consent_store.auto_rescue() is before
        assert _toggle(monkeypatch, True)[0] == 200
    assert _standing_rows(tmp_path) == [(kind, "grant")] * 3


def test_the_toggle_follows_its_memo_when_only_the_memos_directory_did_not_sync(tmp_path, monkeypatch):
    """The memo is replaced and reads the new value, only its directory sync
    failed: the store's error alone would say "not saved", so the toggle reads
    the memo back. OFF is off, its revoke row follows, and the 200 says the
    setting may not survive a power cut (both rows' words when the ledger's
    directory fails too); ON is on and clears the cards a plain ON clears."""
    from dgx_monarch import gate_ledger_io

    kind = consent_routes.STANDING_KIND
    unsaved = "now, but its saved setting may not survive a power cut (consent memo"
    tail = "memo directory sync failed); check the disk that holds the consent memo."
    assert _toggle(monkeypatch, True)[0] == 200
    with monkeypatch.context() as broken:
        broken.setattr(consent_memo_file, "fsync_parent", _memo_directory_unsynced)
        status, body = _toggle(monkeypatch, False)
    assert status == 200, body
    assert (body["ok"], body["auto_rescue"], body["cleared"]) == (True, False, 0) and "detail" not in body
    assert body["notice"].startswith("The toggle is off " + unsaved) and body["notice"].endswith(tail)
    assert consent_store.auto_rescue() is False
    assert _standing_rows(tmp_path) == [(kind, "grant"), (kind, "revoke")]

    consent_pending.register_pending(_descriptor(_checkpoint(tmp_path)))
    with monkeypatch.context() as broken:
        broken.setattr(consent_memo_file, "fsync_parent", _memo_directory_unsynced)
        status, body = _toggle(monkeypatch, True)
    assert status == 200, body
    assert (body["auto_rescue"], body["cleared"]) == (True, 1) and consent_pending.pending_count() == 0
    assert body["notice"].startswith("The toggle is on " + unsaved) and body["notice"].endswith(tail)
    assert consent_store.auto_rescue() is True

    with monkeypatch.context() as broken:
        broken.setattr(consent_memo_file, "fsync_parent", _memo_directory_unsynced)
        broken.setattr(gate_ledger_io, "fsync_directory", _failing_directory_sync)
        status, body = _toggle(monkeypatch, False)
    assert status == 200 and body["notice"].startswith("The toggle is off " + unsaved)
    assert "check the disk that holds the consent memo. Its revoke row is in the identity-gate ledger" in (
        body["notice"])
    assert consent_store.auto_rescue() is False
    assert _standing_rows(tmp_path)[-1] == (kind, "revoke")


def test_a_memo_that_does_not_decode_after_a_store_error_reads_as_off(tmp_path, monkeypatch):
    """A memo whose bytes are not a memo holds no grant, and the next write sets
    it aside, so every reader holds the toggle off: OFF after a store error is
    off, with its revoke row and a 200; ON after a store error did not take, a 503."""
    kind = consent_routes.STANDING_KIND

    def torn(_path):
        with open(consent_store.MEMO_PATH, "w", encoding="utf-8") as handle:
            handle.write('{"schema": 2, "auto_res')
        raise OSError(5, "I/O error")

    path = _checkpoint(tmp_path)
    assert _toggle(monkeypatch, True)[0] == 200
    assert consent_pending.resolve(kind="rescue-slab", path=path, context=CONTEXT) is not None
    with monkeypatch.context() as broken:
        broken.setattr(consent_memo_file, "fsync_parent", torn)
        off = _toggle(monkeypatch, False)
        on = _toggle(monkeypatch, True)
    assert off[0] == 200 and off[1]["notice"].startswith("The toggle is off now, but its saved setting")
    assert on[0] == 503 and on[1]["detail"].startswith("the toggle could not be saved and did not change")
    assert consent_store.auto_rescue() is False
    # The render's own reader holds the same bytes off: no standing rescue is granted.
    assert consent_pending.resolve(kind="rescue-slab", path=path, context=CONTEXT) is None
    assert _standing_rows(tmp_path) == [(kind, "grant"), (kind, "revoke"), (kind, "grant")]


def test_an_off_on_a_memo_the_os_will_not_read_changes_nothing_and_writes_no_revoke_row(tmp_path, monkeypatch):
    """A memo the OS will not let the store read may still hold the toggle on, and
    it is on again once the file reads: the OFF is the store's 503, naming the file
    and the step, and writes no revoke row, so the ledger never calls it revoked."""
    kind = consent_routes.STANDING_KIND
    assert _toggle(monkeypatch, True)[0] == 200
    with monkeypatch.context() as patched:
        _unreadable_memo(patched)
        status, body = _toggle(monkeypatch, False)
    assert status == 503 and "notice" not in body, body
    assert body["detail"].startswith("the toggle could not be saved and did not change: consent memo")
    assert consent_store.MEMO_PATH in body["detail"] and "move it aside" in body["detail"]
    assert consent_store.auto_rescue() is True
    assert _standing_rows(tmp_path) == [(kind, "grant")]


def test_an_on_and_an_off_at_once_take_turns(tmp_path, monkeypatch):
    """Each post runs on its own executor thread. An OFF that arrives while an ON
    is between its row and its memo waits for it, here past its bound, and
    changes nothing: the bypass and the ledger's last standing row agree."""
    from dgx_monarch.nodes import consent_standing

    in_store, release = threading.Event(), threading.Event()
    real = consent_store.set_auto_rescue

    def held(value):
        if value:
            in_store.set()
            release.wait(10)
        real(value)

    monkeypatch.setattr(consent_store, "set_auto_rescue", held)
    monkeypatch.setattr(consent_standing, "_LOCK_WAIT_S", 0.2)
    answers = {}
    on = threading.Thread(target=lambda: answers.update(
        on=consent_routes.handle_action({"action": "auto_rescue", "value": True})))
    on.start()
    assert in_store.wait(10)
    answers["off"] = consent_routes.handle_action({"action": "auto_rescue", "value": False})
    release.set()
    on.join(10)
    assert answers["on"][0] == 200
    assert answers["off"] == (503, {"ok": False, "detail": (
        "another change to this setting is under way, so nothing was changed; try again in a moment")})
    assert consent_store.auto_rescue() is True
    assert _standing_rows(tmp_path) == [(consent_routes.STANDING_KIND, "grant")]


def test_a_change_whose_route_gave_up_does_nothing(tmp_path, monkeypatch):
    """A post that waits for the toggle's lock while another change holds it
    stops waiting inside its route's bound and answers that nothing changed, so
    its wait never outlives its route; and a change that would start too late
    does nothing. A change already past the lock when its route gives up is the
    case of the two tests below."""
    in_store, release = threading.Event(), threading.Event()
    real = consent_store.set_auto_rescue

    def held(value):
        if value:
            in_store.set()
            release.wait(10)
        real(value)

    monkeypatch.setattr(consent_store, "set_auto_rescue", held)
    monkeypatch.setattr(consent_routes, "_ACTION_TIMEOUT_S", 1.5)
    seen = {}

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            on = asyncio.ensure_future(_post(client, {"action": "auto_rescue", "value": True}))
            assert await asyncio.get_running_loop().run_in_executor(None, in_store.wait, 10)
            off = await _post(client, {"action": "auto_rescue", "value": False})
            seen["off"] = off.status, await off.json()
            release.set()
            seen["on"] = (await on).status
        finally:
            release.set()
            await client.close()

    asyncio.run(scenario())  # joins every executor thread, the waiting OFF's included
    assert seen["on"] == 200
    assert seen["off"] == (503, {"ok": False, "detail": (
        "another change to this setting is under way, so nothing was changed; try again in a moment")})
    assert consent_store.auto_rescue() is True
    assert _standing_rows(tmp_path) == [(consent_routes.STANDING_KIND, "grant")]

    monkeypatch.setattr(consent_routes, "_ACTION_TIMEOUT_S", 0.5)
    status, body = _toggle(monkeypatch, False)
    assert (status, body["detail"]) == (503, "the request ran out of time before it started, so nothing was changed")
    assert consent_store.auto_rescue() is True and len(_standing_rows(tmp_path)) == 1


def _held_flock(path):
    """Hold ``path``'s exclusive flock, as another writer would; returns its release."""
    import fcntl

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)

    def release():
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    return release


class _Said:
    """The toggle module's log, kept as lines."""

    def __init__(self):
        self.lines = []

    def _add(self, message, *args):
        self.lines.append(message % args)

    info = warning = error = _add


@pytest.mark.parametrize("later_off", [False, True], ids=["alone", "then_off"])
def test_an_on_whose_route_gave_up_does_not_turn_rescue_on_later(tmp_path, monkeypatch, later_off):
    """Another writer holds the ledger's lock past the route's bound, so the ON's
    grant row waits and its route answers that it timed out. The row lands once
    the ledger is free, but the ON is then past its deadline and does not save;
    an OFF posted meanwhile finds the change under way and is refused. Rescue
    stays off, as the user was told, behind a grant row nothing honours."""
    from dgx_monarch.gate_ledger import LEDGER_NAME
    from dgx_monarch.nodes import consent_standing

    said = _Said()
    monkeypatch.setattr(consent_standing, "log", said)
    monkeypatch.setattr(consent_routes, "_ACTION_TIMEOUT_S", 1.5)
    release = _held_flock(os.path.join(str(tmp_path), LEDGER_NAME))
    seen = {}

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            on = await _post(client, {"action": "auto_rescue", "value": True})
            seen["on"] = on.status, await on.json()
            if later_off:
                off = await _post(client, {"action": "auto_rescue", "value": False})
                seen["off"] = off.status, await off.json()
        finally:
            release()
            await client.close()

    asyncio.run(scenario())  # joins the stale ON's thread once the ledger is free
    assert seen["on"] == (503, {"ok": False, "detail": "consent action timed out server-side; see driver log"})
    if later_off:
        assert seen["off"] == (503, {"ok": False, "detail": (
            "another change to this setting is under way, so nothing was changed; try again in a moment")})
    assert consent_store.auto_rescue() is False
    assert _standing_rows(tmp_path) == [(consent_routes.STANDING_KIND, "grant")]
    assert said.lines == [  # one line, and none that says a change stands
        "auto-rescue on capacity was not turned on from the panel: its request ran out of time by the time its "
        "grant row was written, so the toggle did not change, and the ledger shows a standing grant that nothing "
        "honours, the safe direction"]


def test_an_off_whose_route_gave_up_still_turns_rescue_off_and_logs_it_once(tmp_path, monkeypatch):
    """Another writer holds the memo's lock past the route's bound, so the OFF's
    route answers that it timed out. Turning rescue off is the safe direction:
    once the memo is free the OFF stands, its revoke row follows, and the log
    says once that it landed after its request timed out."""
    from dgx_monarch.nodes import consent_standing

    assert _toggle(monkeypatch, True)[0] == 200
    said = _Said()
    monkeypatch.setattr(consent_standing, "log", said)
    monkeypatch.setattr(consent_routes, "_ACTION_TIMEOUT_S", 1.5)
    release = _held_flock(consent_store.MEMO_PATH + ".lock")
    seen = {}

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            off = await _post(client, {"action": "auto_rescue", "value": False})
            seen["off"] = off.status, await off.json()
        finally:
            release()
            await client.close()

    asyncio.run(scenario())  # joins the OFF's thread once the memo is free
    assert seen["off"] == (503, {"ok": False, "detail": "consent action timed out server-side; see driver log"})
    assert consent_store.auto_rescue() is False
    assert _standing_rows(tmp_path) == [(consent_routes.STANDING_KIND, "grant"), (consent_routes.STANDING_KIND,
                                                                                  "revoke")]
    assert [line for line in said.lines if "timed out" in line] == [
        "auto-rescue on capacity set to False from the panel after its request timed out; the change stands"]


def test_an_on_whose_grant_row_lands_inside_the_margin_does_not_save(tmp_path, monkeypatch):
    """The second check keeps the lock's 1 s margin, on the toggle's own clock:
    an ON that takes the lock with 1.2 s left and finishes its grant row with
    0.5 s left could not land its memo before the route gives up, so it answers
    503 and saves nothing."""
    from dgx_monarch.nodes import consent_standing

    deadline = 1000.0
    readings = iter([deadline - 1.2, deadline - 0.5])
    monkeypatch.setattr(consent_standing, "time", types.SimpleNamespace(monotonic=lambda: next(readings)))
    status, body = consent_standing.toggle(True, "panel", deadline)
    assert (status, body) == (503, {"ok": False, "detail": "the request ran out of time, so the toggle did not change"})
    assert consent_store.auto_rescue() is False
    assert _standing_rows(tmp_path) == [(consent_routes.STANDING_KIND, "grant")]


def test_a_toggle_answered_in_time_logs_no_late_line(tmp_path, monkeypatch):
    """Only a change that lands after its route gave up says so in the log: an
    ON and an OFF answered in time log their plain line and nothing else."""
    from dgx_monarch.nodes import consent_standing

    said = _Said()
    monkeypatch.setattr(consent_standing, "log", said)
    assert _toggle(monkeypatch, True)[0] == 200
    assert _toggle(monkeypatch, False)[0] == 200
    assert said.lines == [
        "auto-rescue on capacity set to True from the panel (0 card(s) cleared)",
        "auto-rescue on capacity set to False from the panel (0 card(s) cleared)"]


def _accept_then_revoke(tmp_path, monkeypatch, broken):
    """Accept one card through the real ledger, then revoke it with ``broken`` applied."""
    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    seen = {}

    async def scenario():
        client = await _build_client(monkeypatch)
        try:
            assert (await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})).status == 200
            with monkeypatch.context() as context:
                broken(context)
                resp = await _post(client, {"action": "revoke", "key": card["key"], "id": "c-x"})
            seen["status"], seen["body"] = resp.status, await resp.json()
        finally:
            await client.close()

    asyncio.run(scenario())
    assert consent_store.read()["consents"] == {}
    return seen["status"], seen["body"]


def test_a_revoke_whose_row_is_not_durable_or_not_written_is_revoked_and_says_so(tmp_path, monkeypatch):
    """The memo goes first and the revoke stands; the 200 carries a notice only
    when the user must know of its row."""
    from dgx_monarch import gate_ledger_io

    status, body = _accept_then_revoke(tmp_path, monkeypatch, lambda context: context.setattr(
        gate_ledger_io, "fsync_directory", _failing_directory_sync))
    assert status == 200 and (body["ok"], body["already"]) == (True, False) and "detail" not in body
    assert body["notice"].startswith(
        "The consent is revoked. Its revoke row is in the identity-gate ledger and readers read it")
    assert body["notice"].endswith("check the disk that holds the ComfyUI output directory.")
    assert _standing_rows(tmp_path) == [("rescue-slab", "grant"), ("rescue-slab", "revoke")]

    def no_space(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    status, body = _accept_then_revoke(tmp_path, monkeypatch, lambda context: context.setattr(
        gate_ledger_io, "_open_locked", no_space))
    assert (status, body) == (200, {"ok": True, "already": False, "notice": (
        "The consent is revoked. Its revoke could not be recorded in the identity-gate ledger, so the "
        "ledger may still show it as granted. The ComfyUI log says why; check that the ComfyUI output directory is there and writable.")})
    assert _standing_rows(tmp_path)[2:] == [("rescue-slab", "grant")]


def test_an_accept_whose_row_is_read_but_not_durable_is_refused_and_says_so(tmp_path, monkeypatch):
    """No consent outlives its audit row, so the grant is refused; the answer says
    the row is in the ledger and may not survive a power cut, never that it was
    not recorded. A row not written at all keeps the words it had."""
    from dgx_monarch import gate_ledger_io

    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    seen = []

    async def accept():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})
            seen.append((resp.status, (await resp.json())["detail"]))
        finally:
            await client.close()

    with monkeypatch.context() as unsynced:
        unsynced.setattr(gate_ledger_io, "fsync_directory", _failing_directory_sync)
        asyncio.run(accept())
    status, said = seen[0]
    assert status == 503
    assert said.startswith("the waiver's row is in the identity-gate ledger and readers read it")
    assert "may not survive a power cut and the consent was not saved" in said
    assert said.endswith("check the disk that holds the ComfyUI output directory, then click again")
    assert consent_store.read()["consents"] == {}
    assert _standing_rows(tmp_path) == [("rescue-slab", "grant")]

    def no_space(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as full:
        full.setattr(gate_ledger_io, "_open_locked", no_space)
        asyncio.run(accept())
    assert seen[1][0] == 503 and seen[1][1].startswith("the waiver could not be recorded")
    assert consent_store.read()["consents"] == {}
    assert consent_pending.pending_count() == 1


def test_chunked_consent_body_reads_through_eof_and_enforces_cap_and_nesting(
    tmp_path, monkeypatch,
):
    from types import SimpleNamespace

    from dgx_monarch.nodes import consent_routes

    handlers: dict = {}

    class _Routes:
        def get(self, path):
            return lambda fn: handlers.setdefault(("GET", path), fn)

        def post(self, path):
            return lambda fn: handlers.setdefault(("POST", path), fn)

    class _Web:
        class HTTPForbidden(Exception):
            def __init__(self, text=""):
                super().__init__(text)

        @staticmethod
        def json_response(payload, status=200):
            return status, payload

    consent_routes.register(SimpleNamespace(routes=_Routes()), _Web)
    post_handler = handlers[("POST", "/dgxm/consent")]
    monkeypatch.setattr(consent_routes.routes, "_action_request_allowed", lambda *_a: (True, ""))
    monkeypatch.setattr(consent_routes, "_rate_limit_ok", lambda: True)

    class _ChunkedStream:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = list(chunks)

        async def read(self, n: int = -1) -> bytes:
            if not self._chunks:
                return b""
            head = self._chunks.pop(0)
            if n >= 0 and len(head) > n:
                self._chunks.insert(0, head[n:])
                return head[:n]
            return head

    async def invoke(chunks: list[bytes], content_length: int | None = None):
        req = SimpleNamespace(
            headers={}, scheme="http", content_length=content_length,
            content=_ChunkedStream(chunks),
        )
        return await post_handler(req)

    async def exercise():
        # Split valid body across small chunks without Content-Length succeeds.
        payload = json.dumps({"action": "auto_clear", "value": True}).encode()
        mid = len(payload) // 2
        st, body = await invoke([payload[:mid], payload[mid:]], content_length=None)
        assert st == 200 and body["ok"] is True and body["auto_clear"] is True

        # Exact MAX_BODY_BYTES padded JSON succeeds; MAX_BODY_BYTES + 1 returns 413.
        base = b'{"action":"auto_clear","value":false}'
        exact = base + b" " * (consent_routes.MAX_BODY_BYTES - len(base))
        assert len(exact) == consent_routes.MAX_BODY_BYTES
        st_exact, body_exact = await invoke([exact[:100], exact[100:]], content_length=None)
        assert st_exact == 200 and body_exact["auto_clear"] is False

        over = exact + b" "
        st_over, _ = await invoke([over[:100], over[100:]], content_length=None)
        assert st_over == 413

        # Nesting too deep for the parser returns 400. How deep that is depends on the
        # Python version (3.12 reads all the cap allows), so the parser is made to give up.
        def too_deep(_raw):
            raise RecursionError("maximum recursion depth exceeded")

        with monkeypatch.context() as patch:
            patch.setattr(consent_routes.json, "loads", too_deep)
            st_deep, body_deep = await invoke([b"[]"], content_length=2)
        assert st_deep == 400 and body_deep["detail"] == "consent request body is not JSON"

    asyncio.run(exercise())


def test_post_replace_parent_sync_failure_retires_card_and_reports_unsynced_notice(
    tmp_path, monkeypatch,
):
    from dgx_monarch import consent_memo_file

    path = _checkpoint(tmp_path)
    card = consent_pending.register_pending(_descriptor(path))
    monkeypatch.setattr(consent_memo_file, "fsync_parent", _failing_directory_sync)

    async def exercise():
        client = await _build_client(monkeypatch)
        try:
            resp = await _post(client, {"action": "accept", "key": card["key"], "id": card["id"]})
            accept_status, accept_body = resp.status, await resp.json()
            assert accept_status == 200 and accept_body["ok"] is True
            assert "may not survive a power cut" in accept_body["notice"]
            assert consent_pending.pending_count() == 0
            assert len(_standing_rows(tmp_path)) == 1

            saved = accept_body["consent"]
            rev = await _post(client, {
                "action": "revoke", "key": card["key"],
                "id": saved["id"], "grant_revision": saved["grant_revision"],
            })
            rev_status, rev_body = rev.status, await rev.json()
            assert rev_status == 200 and rev_body["ok"] is True
            assert "may not survive a power cut" in rev_body["notice"]
            assert consent_store.read()["consents"] == {}
            assert [a for _, a in _standing_rows(tmp_path)] == ["grant", "revoke"]

            tog = await _post(client, {"action": "auto_clear", "value": True})
            tog_status, tog_body = tog.status, await tog.json()
            assert tog_status == 200 and tog_body["auto_clear"] is True
            assert "may not survive a power cut" in tog_body["notice"]
        finally:
            await client.close()

    asyncio.run(exercise())


def test_a_refused_consent_request_logs_the_sentence_its_reply_carries(monkeypatch):
    async def scenario():
        client = await _build_client(monkeypatch)
        logged: list[str] = []
        monkeypatch.setattr(consent_routes.log, "warning", lambda text, *args: logged.append(text % args))
        try:
            for change in ({"X-DGXM-Action": ""}, {"Sec-Fetch-Site": "cross-site"},
                           {"Origin": "http://attacker.example"}):
                resp = await client.post("/dgxm/consent", headers={**_headers(client), **change}, data="{}")
                assert resp.status == 403
                assert logged == [await resp.text()]
                logged.clear()
        finally:
            await client.close()

    asyncio.run(scenario())
