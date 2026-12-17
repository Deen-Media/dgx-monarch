"""Stock credit must still belong to this reader when the Worker returns its last row."""
from __future__ import annotations

import json
from contextvars import copy_context
from copy import copy, deepcopy
from types import SimpleNamespace as NS

import pytest

from dgx_monarch import (
    capacity_agreement as fleet,
)
from dgx_monarch import (
    capacity_classic_bake,
    capacity_fit,
    capacity_reply,
    dual_bake_prequote,
    gate_ledger,
    lora_file_sizes,
    mesh_safety,
    safetensors_header,
)
from dgx_monarch import (
    dual_bake_binding as wire,
)
from dgx_monarch.actor import (
    actor_footprint,
    dual_bake_use,
    model_store,
    resident_ledger,
    worker_capacity,
    worker_io,
)
from dgx_monarch.actor import (
    capacity_quote as cq,
)
from dgx_monarch.capacity_question import Load, Question
from dgx_monarch.gate_dual_identity import dual_artifact_signature, dual_combo_key
from dgx_monarch.mesh_safety import ArtifactBindingError
from dual_bake_examples import example
from test_dual_bake_round import _actor
from test_dual_open import A, B, X
from test_dual_open import files as files
from test_dual_open import stock as stock
from test_dual_open_lifetime import _adopt

_SIZE = 10 << 30
_FULL = (21 << 30) + capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
_BAKE = 8 << 30
_BACKUP = 1 << 30
_PRICED = capacity_classic_bake.priced


@pytest.fixture
def box(stock, files, monkeypatch):
    """The tiny virtual files identify readers. The placement and memory counters model a large load."""
    s = stock
    s.case = example(world=2)
    vars(s.worker).update(vars(_actor(0, s.case)))
    s.worker.store = s.store
    s.store.world = 2
    s.room = 1 << 40
    s.copy_free = False
    monkeypatch.setattr(gate_ledger, "comfy_commit", lambda: "a" * 12)
    s.artifacts = [model_store.request_artifact_identity(m["unet_name"], m["loras"]) for m in s.specs]
    path = NS(exists=lambda name: name in files.names,
              getsize=lambda name: _SIZE if name in (A, B) else files.names[name].st_size)
    for module in (cq, worker_capacity, lora_file_sizes):
        monkeypatch.setattr(module, "os", NS(path=path))
    # An uncovered patch cannot be recovered from a header in this synthetic store.
    def missing(path):
        raise OSError("no model header")

    monkeypatch.setattr(safetensors_header, "read_safetensors_header", missing)
    monkeypatch.setattr(fleet, "fleet_faults", lambda *args: ())  # No host-fault classifier or node imports.
    monkeypatch.setattr(model_store, "memoized_family", lambda path: None)
    monkeypatch.setattr(model_store, "_to_comfy_model_options", lambda options: {})
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: s.room)
    monkeypatch.setattr(mesh_safety, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(actor_footprint, "arena_bytes", lambda: 0)
    monkeypatch.setattr(worker_capacity, "_host", lambda: "local")
    monkeypatch.setattr(worker_capacity, "_pinned_staging", lambda: False)
    monkeypatch.setattr(resident_ledger, "drop_copies_nothing", lambda *args: s.copy_free)
    monkeypatch.setattr(cq.capacity_memory, "read_meminfo", lambda: {"Shmem": 0})
    monkeypatch.setattr(cq, "default_resolve_lora_path", lambda name: name)
    monkeypatch.setattr(cq, "compile_dit_active", lambda: False)
    monkeypatch.setattr(cq, "comfy_managed_active", lambda: False)
    monkeypatch.setattr(cq.slab_posture, "gpu_is_discrete", lambda: False)
    monkeypatch.setattr(capacity_classic_bake, "priced", _PRICED)
    monkeypatch.setattr(capacity_classic_bake, "classic_charge", lambda *a, **kw: _BAKE)
    monkeypatch.setattr(capacity_fit, "slab_load_fit",
                        lambda *a, **kw: capacity_fit.SlabFit(False, False, _SIZE, None))
    monkeypatch.setattr(capacity_fit, "stock_load_fit",
                        lambda path, options: capacity_fit.StockFit(s.room >= _FULL, True, _SIZE, s.room))

    async def read(actor, fn, worker, question, *, limit):
        assert actor is worker is s.worker and limit == worker_io.QUOTE
        return copy_context().run(fn, worker, question)

    monkeypatch.setattr(worker_io, "off_loop", read)
    return s


def _place(box, index=0):
    held = _adopt(box, index)
    held.resident_bytes = held.base_patcher.model.model_loaded_weight_memory = _SIZE
    held.active_patcher.backup = held.base_patcher.backup
    assert set(held.active_patcher.patches) == {"w"}
    weight = NS(device=NS(type="cpu"), numel=lambda: _BACKUP // 2, element_size=lambda: 2)
    held.base_patcher.backup["w"] = NS(weight=weight)
    return held


def _ask(box, *, pair=False, sealed=False, change=False):
    specs = deepcopy(box.specs)
    if change:
        specs[0]["loras"][0]["strength"] = 0.75
    offered = [dict(specs[0], slot="cond")]
    if pair or sealed:
        offered.append(dict(specs[1], slot="uncond"))
    request = capacity_reply.quote_request(offered)
    if sealed:
        data = json.loads(box.case.core)
        data.update(specs=specs, artifact_sets=box.artifacts)
        data["gate_token"][:3] = [dual_combo_key(*specs), dual_artifact_signature(box.artifacts).current,
                                  box.artifacts[0]["comfy"]]
        core = wire.canonical(data)
        row = dual_bake_use.prequote(box.worker, core)
        assert row is not None and not box.worker._dual_bake.current.quoted
        request[wire.BINDING] = wire.seal(core, rank_receipts=[row, box.case.receipts[1]])
        request["in_place_bake_proven"] = True
    return request


def _endpoint(box, request):
    # GPUWorker.capacity_quote delegates directly to this coroutine.
    call = worker_capacity.quote_off_loop(box.worker, request)
    with pytest.raises(StopIteration) as done:
        call.send(None)
    reply = done.value.value
    assert (reply["host"], reply["rank"], reply["world"], reply["setup"]) == ("local", 0, 2, True)
    return reply


def _answer(request, reply):
    loads = tuple(Load.requested(spec) for spec in request["specs"])
    asked = Question(loads, world=2, fsdp=False, managed=False, low_rss=False, slab=False,
                     in_place=wire.BINDING in request, consent=False, bake_digest=dual_bake_prequote.echo(request))
    return fleet._answer_from(0, reply, 0.01, slots=capacity_reply.requested_slots(request), world=2, question=asked)


def _rows(box, request):
    answer = _answer(request, _endpoint(box, request))
    assert not answer.silent and len(answer.quotes) == len(request["specs"])
    assert all(row.verdict == cq.VERDICT_FITS for row in answer.quotes)
    return answer.quotes


@pytest.mark.parametrize("scope", ["one", "pair", "sealed"])
def test_live_readers_charge_no_load(box, scope):
    _place(box)
    if scope != "one":
        _place(box, 1)
    rows = _rows(box, _ask(box, pair=scope != "one", sealed=scope == "sealed"))
    assert all(row.would_load == cq.WOULD_LOAD_REUSE and worker_capacity._charged_bytes(row) == 0 for row in rows)
    if scope == "sealed":
        assert box.worker._dual_bake.current.quoted


@pytest.mark.parametrize("covered", [True, False])
def test_strength_swap_credits_only_the_covered_backup_net_of_the_read(box, covered):
    held = _place(box)
    if not covered:
        held.active_patcher.backup.clear()
    row, = _rows(box, _ask(box, change=True))
    assert row.would_load == cq.WOULD_LOAD_SWAP
    extra = _BACKUP - 1 if covered else 0
    assert row.measured["credit_bytes"] == _SIZE + extra
    assert row.measured.get("backup_bytes", 0) == (_BACKUP if covered else 0)
    assert worker_capacity._charged_bytes(row) == _FULL - _SIZE - extra + (0 if covered else _BAKE)


@pytest.mark.parametrize("reason", ["revoked", "pt"])
@pytest.mark.parametrize("copy_free", [True, False])
def test_initial_reader_miss_preserves_only_an_actual_drop_credit(box, files, copy_free, reason):
    held = _place(box)
    _place(box, 1)
    box.copy_free = copy_free
    request = _ask(box, pair=True)
    if reason == "revoked":
        held.stock_pin.revoked = True
    else:
        files.names["other.pt"] = copy(files.names[X])
        request["specs"][0]["loras"][0]["name"] = "other.pt"
    first, peer = _rows(box, request)
    cost = _FULL + _BAKE - (_SIZE if copy_free else 0)
    assert first.measured.get("dropped") == (A if copy_free else None)
    assert "backup_bytes" not in first.measured and worker_capacity._charged_bytes(first) == cost
    assert peer.would_load == cq.WOULD_LOAD_REUSE and peer.measured["mem_available_bytes"] == box.room - cost


def test_an_ordinary_skipped_probe_still_makes_no_claim(box, monkeypatch):
    skipped = capacity_fit.StockFit(False, False, _SIZE, None)
    monkeypatch.setattr(capacity_fit, "stock_load_fit", lambda *args: skipped)
    request = _ask(box)
    answer = _answer(request, _endpoint(box, request))
    assert not answer.silent
    row, = answer.quotes
    assert row.verdict == cq.VERDICT_NO_CLAIM and not row.priced


def _after_price(monkeypatch, slot, change):
    real = worker_capacity._price
    seen = []

    def price(*args, **kwargs):
        row = real(*args, **kwargs)
        if row.slot == slot and not seen:
            seen.append(row)
            change()
        return row

    monkeypatch.setattr(worker_capacity, "_price", price)
    return seen


def _unavailable(box, request):
    reply = _endpoint(box, request)
    assert reply["quotes"] == []
    answer = _answer(request, reply)
    assert answer.silent and not answer.quotes


def test_the_driver_refuses_an_unavailable_rank_even_beside_a_real_fit(box, monkeypatch):
    held = _place(box)
    request = _ask(box)
    peer = fleet.RankAnswer(1, "peer", _rows(box, request))
    seen = _after_price(monkeypatch, "cond", lambda: setattr(held.stock_pin, "revoked", True))
    # Exercise the driver's decision independently of the endpoint's no-raise contract.
    try:
        reply = _endpoint(box, request)
    except ArtifactBindingError as exc:
        answer = fleet.RankAnswer(0, silent="failed to answer (ArtifactBindingError)", failure=exc)
    else:
        answer = _answer(request, reply)
    assert answer.silent and not answer.quotes and len(seen) == 1
    with pytest.raises(fleet.FleetQuoteUnavailableError):
        fleet.decide([answer, peer], 2, allow_clear=False, requested={"cond": 1})


def test_cost_cannot_spend_a_backup_lost_between_resident_accounting_and_snapshot(box, monkeypatch):
    held = _place(box)
    snapshot = box.store.snapshot
    cleared = []

    def read():
        cleared.append(worker_capacity._backup_bytes(box.worker, box.store, held, "cond"))
        held.active_patcher.backup.clear()
        return snapshot()

    monkeypatch.setattr(box.store, "snapshot", read)
    _unavailable(box, _ask(box, change=True))
    assert cleared == [_BACKUP] and not held.base_baked


@pytest.mark.parametrize("loss", ["backup", "coverage"])
@pytest.mark.parametrize("sealed", [False, True])
def test_unpublished_bake_cannot_spend_the_old_backup(box, monkeypatch, loss, sealed):
    held = _place(box)
    request = _ask(box, change=True, sealed=sealed)

    def lose():
        if loss == "backup":
            held.active_patcher.backup.clear()
        else:
            held.active_patcher.patches["another"] = [0.5]

    seen = _after_price(monkeypatch, "cond", lose)
    if sealed:
        with pytest.raises(ArtifactBindingError):
            _endpoint(box, request)
        assert box.worker._dual_bake.current is None
    else:
        _unavailable(box, request)
    assert not held.base_baked and seen[0].measured["backup_bytes"] == _BACKUP
    fresh, = _rows(box, _ask(box, change=True))
    assert worker_capacity._charged_bytes(fresh) == _FULL - _SIZE + _BAKE


@pytest.mark.parametrize("slot", ["cond", "uncond"])
@pytest.mark.parametrize("loss", ["alias", "revoke", "peer", "pin", "appearance"])
@pytest.mark.parametrize("sealed", [False, True])
def test_each_row_depends_on_the_same_readers_through_return(box, files, monkeypatch, slot, loss, sealed):
    held, peer = _place(box), _place(box, 1)
    if loss == "appearance":
        box.worker.store = model_store.ModelStore()
    request = _ask(box, pair=True, sealed=sealed)

    def lose():
        if loss == "alias":
            files.aliases[held.stock_pin.alias] = peer.stock_pin.fd
        elif loss == "revoke":
            held.stock_pin.revoked = True
        elif loss == "peer":
            box.store.uncond = copy(peer)
        elif loss == "pin":
            held.stock_pin = copy(held.stock_pin)
        else:
            box.worker.store = box.store

    seen = _after_price(monkeypatch, slot, lose)
    if sealed:
        with pytest.raises(ArtifactBindingError):
            _endpoint(box, request)
        assert box.worker._dual_bake.current is None
    else:
        _unavailable(box, request)
    assert len(seen) == 1 and seen[0].slot == slot


@pytest.mark.parametrize("sealed", [False, True])
def test_capacity_shortfall_arrives_as_a_price_and_is_refused_only_by_the_driver(box, sealed):
    _place(box)
    request = _ask(box, pair=True, sealed=sealed)
    box.room = _FULL - 1
    answer = _answer(request, _endpoint(box, request))
    assert not answer.silent
    first, second = answer.quotes
    assert first.would_load == cq.WOULD_LOAD_REUSE and second.verdict == cq.VERDICT_REFUSE
    assert second.measured["required_bytes"] == _FULL + _BAKE
    assert second.measured["mem_available_bytes"] == box.room
    if sealed:
        assert box.worker._dual_bake.current is None
    with pytest.raises(fleet.FleetCapacityError):
        fleet.decide([answer, fleet.RankAnswer(1, "peer", answer.quotes)], 2, allow_clear=False)
    box.room = _FULL + _BAKE
    _, fresh = _rows(box, _ask(box, pair=True))
    assert fresh.measured["headroom_bytes"] == 0


def _late_change(held, change):
    backup = held.active_patcher.backup
    assert not held.base_baked and backup is held.base_patcher.backup
    if change == "lost":
        backup.clear()
    elif change == "smaller":
        backup["w"].weight.element_size = lambda: 1
    elif change == "replaced":
        backup["w"] = deepcopy(backup["w"])
    else:
        assert change == "stable"


def _read(box, request, submitted):
    return _endpoint(box, request) if submitted else worker_capacity.quote(box.worker, request)


@pytest.mark.parametrize("submitted", [False, True], ids=["direct", "submitted"])
@pytest.mark.parametrize("change", ["stable", "lost", "smaller", "replaced"])
def test_finish_must_still_own_the_credit_before_publication(box, monkeypatch, submitted, change):
    from dgx_monarch.actor import dual_open

    held = _place(box)
    request = _ask(box, sealed=True, change=True)
    original = deepcopy(request)
    attempt = box.worker._dual_bake.current
    check = dual_open.check
    seen = []

    def verify(worker, pair):
        check(worker, pair)
        assert pair is attempt.pair and not attempt.quoted
        seen.append(pair)
        if len(seen) == 2:  # Final measurement validation follows both priced rows.
            _late_change(held, change)

    monkeypatch.setattr(dual_open, "check", verify)
    if change == "stable":
        reply = _read(box, request, submitted)
        assert reply[dual_bake_prequote.ECHO] == dual_bake_prequote.echo(original)
        assert reply["quotes"][0]["measured"]["backup_bytes"] == _BACKUP
        assert box.worker._dual_bake.current is attempt and attempt.quoted
    else:
        with pytest.raises(ArtifactBindingError):
            _read(box, request, submitted)
        assert not attempt.quoted and box.worker._dual_bake.current is None
    assert request == original and attempt.binding == original[wire.BINDING] and len(seen) == 2


@pytest.mark.parametrize("submitted", [False, True], ids=["direct", "submitted"])
@pytest.mark.parametrize("change", ["stable", "lost", "smaller", "replaced"])
def test_scheduler_role_must_not_sign_a_stale_price(box, monkeypatch, submitted, change):
    from dgx_monarch import sigma_price

    held = _place(box)
    request = _ask(box, change=True)
    worker = box.worker
    spec, = request["specs"]
    request["sigma"] = {"version": 1, "generation": 3, "operation": "e" * 32,
                            "setup": list(sigma_price._worker_setup(worker)),
                            "policy_digest": sigma_price._digest(worker._active_worker_args),
                            "model_digest": sigma_price._digest(spec), "spec_digest": sigma_price._digest(spec)}
    original = deepcopy(request)
    role = sigma_price._role
    calls = []

    def observe(actor, model, key):
        answer = role(actor, model, key)
        calls.append(model)
        _late_change(held, change)
        return answer

    monkeypatch.setattr(sigma_price, "_role", observe)
    reply = _read(box, request, submitted)
    assert calls == [spec] and request == original
    if change == "stable":
        assert reply["quotes"][0]["measured"]["backup_bytes"] == _BACKUP
        assert reply["sigma"]["rows"] == sigma_price._digest(reply["quotes"])
        assert reply["sigma"]["operation"] == original["sigma"]["operation"]
    else:
        assert reply == {"host": "local", "rank": 0, "world": 2, "setup": True, "quotes": []}
