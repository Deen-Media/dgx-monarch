"""Observe synthetic reader ownership while the quote is inside a provider call."""
from __future__ import annotations

import json
import weakref
from contextvars import copy_context
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dgx_monarch import dual_bake_binding as wire
from dgx_monarch import gate_ledger, safetensors_header
from dgx_monarch.actor import (
    dual_bake_use,
    dual_reader,
    model_store,
    quote_reader,
    stock_open,
    worker_capacity,
    worker_io,
)
from dgx_monarch.mesh_safety import ArtifactBindingError
from test_dual_open import A, B, X, Y
from test_dual_open import files as files
from test_dual_open import stock as stock
from test_stock_reader_price import _BACKUP, _answer, _ask, _endpoint, _place, _unavailable
from test_stock_reader_price import box as box


class _Payload(SimpleNamespace):
    """An acyclic, weak-referenceable stand-in. No collection call needed."""


class _Patches(list):
    pass


@pytest.fixture(autouse=True)
def _no_fallback_logging(monkeypatch):
    def unexpected(message, *args):
        pytest.fail(f"unexpected pricing or cleanup failure: {message}")

    monkeypatch.setattr(worker_capacity, "log", SimpleNamespace(warning=unexpected))
    monkeypatch.setattr(model_store, "log", SimpleNamespace(info=lambda *args: None, warning=unexpected))


def _watch(box, index):
    held = _place(box, index)
    base, active = held.base_patcher, held.active_patcher
    active.parent = base
    base.model = active.model = _Payload(**vars(base.model))
    weight = base.backup["w"].weight
    base.backup["w"].weight = _Payload(**vars(weight))
    active.patches["w"] = _Patches(active.patches["w"])
    values = {"record": held, "base": base, "active": active, "model": base.model,
                  "backup": base.backup["w"].weight, "patches": active.patches["w"]}
    return SimpleNamespace(refs={name: weakref.ref(item) for name, item in values.items()},
                           fd=held.stock_pin.fd, alias=held.stock_pin.alias)


def _alive(watch):
    return tuple(name for name, ref in watch.refs.items() if ref() is not None)


def _live(watch, files):
    assert _alive(watch) == tuple(watch.refs)
    assert files.aliases[watch.alias] == watch.fd and watch.fd in files.fds
    assert watch.refs["active"]().parent is watch.refs["base"]()


def _drop(box, files, index, watch, how):
    """Preserve only names and booleans from the interruption."""
    slot = ("cond", "uncond")[index]
    if how == "drop":
        box.store._drop(slot)
    else:
        # Deliberate substitution. Close the original virtual pin, then
        # replace the pointer without clearing the retired shell's fields.
        box.store._stored(slot).close()
        setattr(box.store, ("current", "uncond")[index], None)
        if how == "replace":
            _place(box, index)
    return watch.fd in files.fds, watch.alias in files.aliases, _alive(watch)


def _released(samples, watch):
    assert len(samples) == 1
    fd_live, alias_live, alive = samples[0]
    assert not fd_live and not alias_live
    assert _alive(watch) == ()
    # A record whose model references were stripped by the store is harmless.
    assert not set(alive) - {"record"}, alive


@pytest.mark.parametrize("moment", ["initial", "final"])
@pytest.mark.parametrize("target", ["quoted", "peer"])
@pytest.mark.parametrize("how", ["drop", "remove", "replace"])
def test_independent_open_does_not_pin_either_slot(box, files, monkeypatch, moment, target, how):
    owners = [_watch(box, i) for i in (0, 1)]
    index = int(target == "peer")
    watch, kept = owners[index], owners[1 - index]
    opening = dual_reader.open_regular_file
    observed = []
    count = 0

    def read(path):
        nonlocal count
        fd = opening(path)
        if path == A:
            count += 1
            if count == (1 if moment == "initial" else 2):
                observed.append(_drop(box, files, index, watch, how))
        return fd

    monkeypatch.setattr(dual_reader, "open_regular_file", read)
    _unavailable(box, _ask(box))
    _live(kept, files)
    assert set(files.fds) == set(files.aliases.values())
    if how == "replace":
        assert box.store._stored(("cond", "uncond")[index]).stock_pin.fd != watch.fd
    else:
        assert box.store._stored(("cond", "uncond")[index]) is None
    _released(observed, watch)


def test_live_parent_and_peer_survive_both_reads(box, files, monkeypatch):
    owners = [_watch(box, i) for i in (0, 1)]
    opening = dual_reader.open_regular_file
    reads = []

    def read(path):
        fd = opening(path)
        if path in (A, B):
            reads.append((path, tuple(_alive(w) for w in owners)))
        return fd

    monkeypatch.setattr(dual_reader, "open_regular_file", read)
    question = _ask(box, pair=True)
    answer = _answer(question, _endpoint(box, question))
    assert [row.would_load for row in answer.quotes] == ["reuse", "reuse"]
    assert reads == [(path, tuple(tuple(w.refs) for w in owners)) for path in (A, B, A, B)]
    for owner in owners:
        _live(owner, files)


def test_legacy_second_size_does_not_keep_the_first_model(box, files, monkeypatch):
    first, second = _watch(box, 0), _watch(box, 1)
    box.store.uncond.resident_bytes = None
    path = worker_capacity.os.path  # The box owns this synthetic provider.
    size = path.getsize
    observed = []

    def read(name):
        if name == B and not observed:
            observed.append(_drop(box, files, 0, first, "drop"))
        return size(name)

    monkeypatch.setattr(path, "getsize", read)
    _unavailable(box, _ask(box))
    _live(second, files)
    _released(observed, first)


@pytest.mark.parametrize("provider", ["signature", "header"])
def test_coverage_keeps_keys_only_across_file_reads(box, files, monkeypatch, provider):
    watch = _watch(box, 0)
    request = _ask(box, change=True)
    observed = []
    signature = gate_ledger.artifact_signature
    header = safetensors_header.read_safetensors_header
    calls = []

    def sign(path):
        if path == X:
            # The first signature belongs to request_artifact_identity.
            calls.append(path)
            if len(calls) == 2:
                observed.append(_drop(box, files, 0, watch, "drop"))
        return signature(path)

    def read(path):
        if path == A and not observed:
            observed.append(_drop(box, files, 0, watch, "drop"))
        return header(path)

    if provider == "signature":
        monkeypatch.setattr(gate_ledger, "artifact_signature", sign)
    else:
        request["specs"][0]["loras"][0]["name"] = Y
        monkeypatch.setattr(safetensors_header, "read_safetensors_header", read)
    _unavailable(box, request)
    _released(observed, watch)


@pytest.mark.parametrize("nested", ["direct", "copied"])
def test_inner_price_cannot_claim_the_outer_check(box, monkeypatch, nested):
    _place(box)
    original = worker_capacity._quote
    snapshots = []

    def outer(actor, request):
        # A nested direct read follows the outer claim. A copied context
        # attempts the same read even before the outer callback can claim.
        if nested == "copied":
            context = copy_context()
            snapshots.append(context)
            inner = context.run(original, actor, request)
        result = original(actor, request)
        if nested == "direct":
            inner = original(actor, request)
        assert inner["quotes"][0]["measured"]["backup_bytes"] == _BACKUP
        actor.store.current.base_patcher.backup.clear()
        return result

    monkeypatch.setattr(worker_capacity, "_quote", outer)
    _unavailable(box, _ask(box, change=True))
    assert quote_reader.take_confirmation() is None
    if snapshots:
        assert snapshots[0].run(quote_reader.take_confirmation) is None


class _FreshRequired(Exception):
    """Stop at the boundary before any placement or real load."""


def _baked(store):
    # The in-memory state left by the completed whole-model backup release.
    store.current.base_patcher.backup.clear()
    store.current.active_patcher.patches.clear()
    store.current.base_baked = True
    store.current.unbake = None


def _sample(box, binding):
    request = deepcopy(box.case.request)
    del request["_dgxm_dual_bake_candidate"]
    request[wire.BINDING] = binding
    request["model"], request["uncond_model"] = json.loads(binding)["specs"]
    request["_dgxm_artifact_sets"] = deepcopy(box.artifacts)
    return request


def _dispatch(box, request):
    with dual_bake_use.sample(box.worker, request, deepcopy(box.artifacts), dispatch=True) as use:
        for slot, field in (("cond", "model"), ("uncond", "uncond_model")):
            spec = request[field]
            with use.slot_load(slot):
                dual_bake_use.require_load(box.worker, request, slot=slot, unet_name=spec["unet_name"],
                                           options=spec["options"], loras=spec["loras"])
                with stock_open.permission(request):
                    box.store.ensure(spec["unet_name"], spec["options"], spec["loras"], slot=slot)


@pytest.mark.parametrize("sealed", [False, True], ids=["ordinary", "sealed"])
@pytest.mark.parametrize("timing", ["before", "after"])
def test_credit_ends_at_observation_and_a_later_bake_requires_current_placement(
        box, files, monkeypatch, sealed, timing):
    watch = _watch(box, 0)
    request = _ask(box, sealed=sealed, change=True)
    events = []
    price = worker_capacity._quote
    io = worker_io.off_loop

    def rows(actor, question):
        result = price(actor, question)
        events.append(result["quotes"][0]["measured"]["backup_bytes"])
        if timing == "before":
            _baked(actor.store)
        return result

    async def reader(actor, fn, worker, question, *, limit):
        reply = await io(actor, fn, worker, question, limit=limit)
        if timing == "after":
            if sealed:
                assert not actor._dual_bake.current.quoted
            events.append("returned")
            _baked(actor.store)
        return reply

    monkeypatch.setattr(worker_capacity, "_quote", rows)
    monkeypatch.setattr(worker_io, "off_loop", reader)
    if timing == "before":
        if sealed:
            with pytest.raises(ArtifactBindingError):
                _endpoint(box, request)
            assert box.worker._dual_bake.current is None
        else:
            _unavailable(box, request)
        assert events == [_BACKUP]
        return

    answer = _answer(request, _endpoint(box, request))
    assert events == [_BACKUP, "returned"]
    assert answer.quotes[0].measured["backup_bytes"] == _BACKUP
    assert _alive(watch) == ("record", "base", "active", "model")
    assert files.aliases[watch.alias] == watch.fd

    def stop(store, slot, name, options, stack, *args, **kwargs):
        assert store is box.store and slot == "cond" and name == A
        assert stack == request["specs"][0]["loras"]
        events.append("fresh")
        raise _FreshRequired

    def wrong(*args, **kwargs):
        pytest.fail("a baked base must not swap or load from this quote")

    monkeypatch.setattr(model_store.store_bake, "hot_swap_transition", wrong)
    monkeypatch.setattr(model_store.store_load, "fresh_load", stop)
    monkeypatch.setattr(model_store.store_bake, "lazy_swap_transition", wrong)
    if sealed:
        assert box.worker._dual_bake.current.quoted
        sample = _sample(box, request[wire.BINDING])
        with pytest.raises(_FreshRequired):
            _dispatch(box, sample)
        assert box.worker._dual_bake.current is None
    else:
        same = box.specs[0]
        assert box.store.ensure(same["unet_name"], same["options"], same["loras"])[1] == "reuse"
        spec = request["specs"][0]
        with pytest.raises(_FreshRequired):
            box.store.ensure(spec["unet_name"], spec["options"], spec["loras"])
    assert events[-1] == "fresh"
    assert box.loaded == [A, X]


@pytest.mark.parametrize("sealed", [False, True], ids=["ordinary", "sealed"])
def test_returned_answer_keeps_no_owner_and_cannot_resurrect_a_removed_reader(
        box, files, monkeypatch, sealed):
    watch = _watch(box, 0)
    question = _ask(box, sealed=sealed)
    io = worker_io.off_loop
    seen = []

    async def handoff(actor, fn, worker, request, *, limit):
        result = await io(actor, fn, worker, request, limit=limit)
        seen.append(_drop(box, files, 0, watch, "remove"))
        return result

    monkeypatch.setattr(worker_io, "off_loop", handoff)
    answer = _answer(question, _endpoint(box, question))
    assert answer.quotes[0].would_load == "reuse"
    assert seen == [(False, False, ())]
    assert box.store.current is None
    if sealed:
        sample = _sample(box, question[wire.BINDING])
        assert box.worker._dual_bake.current.quoted
        with pytest.raises(ArtifactBindingError):
            with dual_bake_use.sample(box.worker, sample, deepcopy(box.artifacts), dispatch=True):
                pytest.fail("the admitted reader is gone")
        assert box.worker._dual_bake.current is None
    else:
        def fresh(*args, **kwargs):
            raise _FreshRequired

        monkeypatch.setattr(model_store.store_load, "fresh_load", fresh)
        spec = question["specs"][0]
        with pytest.raises(_FreshRequired):
            box.store.ensure(spec["unet_name"], spec["options"], spec["loras"])
    assert box.loaded == [A, X]
