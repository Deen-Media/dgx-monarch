"""Receipt observers use independent opens. Only the owner checks the carried file directly."""
from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_fit, dual_bake_binding, dual_bake_prequote
from dgx_monarch.actor import capacity_quote, dual_bake_use, dual_open, quote_reader, worker_env
from dgx_monarch.capacity_classic_bake import IN_PLACE_BAKE_FIXED_BYTES
from dgx_monarch.gate_dual_identity import dual_artifact_signature, dual_combo_key
from dgx_monarch.mesh_safety import ArtifactBindingError
from dual_bake_examples import example
from test_dual_open import A, B, X, Y, _load_pair
from test_dual_open import dispatch as dispatch
from test_dual_open import files as files
from test_dual_open import stock as stock

_SLOTS = ("cond", "uncond")
_BINDING = dual_bake_binding.BINDING


def _issue(stock, render):
    """Rank zero owns the store. Rank one supplies only an inert wire receipt."""
    template = example(world=2)
    data = json.loads(template.core)
    data.update(render_id=render, specs=stock.specs, artifact_sets=stock.artifacts)
    data["gate_token"][:3] = [
        dual_combo_key(*stock.specs), dual_artifact_signature(stock.artifacts).current,
        stock.artifacts[0]["comfy"]]
    core = dual_bake_binding.canonical(data)
    local = dual_bake_use.prequote(stock.worker, core)
    if local is None:
        return None
    peer = dict(template.receipts[1], render_id=render, nonce="e" * 32)
    binding = dual_bake_binding.seal(core, rank_receipts=[local, peer])
    request = deepcopy(template.request)
    del request["_dgxm_dual_bake_candidate"]
    request.update(model=deepcopy(stock.specs[0]), uncond_model=deepcopy(stock.specs[1]),
                   _dgxm_artifact_sets=deepcopy(stock.artifacts), _dgxm_render_id=render)
    request[_BINDING] = binding
    specs = [dict(deepcopy(spec), slot=slot) for slot, spec in zip(_SLOTS, stock.specs, strict=True)]
    question = {"specs": specs, "in_place_bake_proven": True, "rescue_consent": None, _BINDING: binding}
    return SimpleNamespace(request=request, question=question, binding=binding, specs=specs)


def _measure(stock, operation, *, after_rows=None):
    """Exercise both real validation boundaries with synthetic, already priced rows."""
    def rows(worker, question):
        assert worker is stock.worker and question is operation.question
        prices = []
        room = 1 << 40
        for slot in _SLOTS:
            if worker.store._stored(slot) is None:
                fit = capacity_fit.StockFit(True, True, 1, room, in_place_bytes=1 + IN_PLACE_BAKE_FIXED_BYTES)
                price = capacity_quote.RankPrice(
                    "fits", "explicit_stock", slot=slot, would_load="fresh", priced=True,
                    checkpoint_bytes=1, measured=fit.measured())
                room -= fit.required_bytes
            else:
                price = capacity_quote.RankPrice(
                    "fits", "explicit_stock", slot=slot, would_load="reuse",
                    holds_resident=dict.fromkeys(_SLOTS, "stock"), resident_names={"cond": A, "uncond": B})
            prices.append(price.to_row())
        if after_rows is not None:
            after_rows()
        return {"host": "local", "rank": 0, "world": 2, "setup": True, "quotes": prices}

    answer = dual_bake_prequote.worker_quote(stock.worker, operation.question, rows)
    assert answer[dual_bake_prequote.ECHO] == dual_bake_prequote.echo(operation.question)
    assert stock.worker._dual_bake.current.quoted


@pytest.fixture
def occupied(stock, dispatch):
    # Reuse the inert loader, pending clock, nonce sequence and setup doubles.
    # Both loads start on the two-rank topology, so measurement is mandatory.
    worker = stock.worker
    worker.world = stock.store.world = 2
    worker.topology["ulysses"] = 2
    worker._setup_key = worker_env._setup_key({
        "setup_generation": 3, "rank": 0, "world": 2, "topology": worker.topology,
        "master_addr": "192.0.2.1", "master_port": 29500, "comfy_dir": "synthetic",
        "gpus_per_host": 2, "local_gpu_index": 0}, {})

    def load(origin):
        if origin == "ordinary":
            for slot, spec in zip(_SLOTS, stock.specs, strict=True):
                assert stock.store.ensure(spec["unet_name"], {}, spec["loras"], slot=slot)[1] == "load"
            assert not stock.written
        else:
            assert origin == "dual"
            cold = _issue(stock, "c" * 32)
            assert cold is not None
            _measure(stock, cold)
            assert _load_pair(stock, cold.request) == ["hot-swap", "hot-swap"]
            assert stock.written == ["w", "w"]
        assert stock.loaded == [A, X, B, Y, Y]
        assert worker._dual_bake.current is None
        assert all(stock.store._stored(slot).opened_proof is not None for slot in _SLOTS)

    return load


def _trace(files, monkeypatch):
    """An alias stat observes a directory entry, never a direct fstat by the caller."""
    originals = dict(files.aliases)
    assert len(originals) == len(files.fds) == 2
    direct, independent, aliases = [], [], []
    trace = SimpleNamespace(originals=originals, direct=direct, independent=independent, aliases=aliases, active=[],
                            after_stat=None, before_access=None, wrong_fd=None)
    fstat = files.fstat

    def descriptor(fd):
        if trace.before_access is not None:
            trace.before_access(fd)
        if fd in originals.values():
            direct.append(fd)
        else:
            independent.append(files.fds[fd][0])
        result = fstat(fd)
        scope = dual_open.current()
        if scope is not None and scope.active is not None and fd in originals.values():
            trace.active.append((scope.active, fd))
            if fd == trace.wrong_fd:
                result.st_ino += 100
        return result

    def metadata(path):
        if path in files.names:
            return deepcopy(files.names[path])
        if trace.before_access is not None:
            trace.before_access(originals.get(path))
        aliases.append(path)
        if path not in files.aliases:
            raise FileNotFoundError(path)
        result = deepcopy(files.fds[files.aliases[path]][1])
        if trace.after_stat is not None:
            trace.after_stat(path)
        return result

    monkeypatch.setattr(files, "fstat", descriptor)
    monkeypatch.setattr(files, "stat", metadata)
    return trace


@pytest.mark.parametrize("origin", ["ordinary", "dual"])
@pytest.mark.parametrize("phase", ["prequote", "verification", "measurement", "price"])
def test_observer_uses_both_aliases_and_independent_descriptors(
        stock, files, occupied, monkeypatch, origin, phase):
    occupied(origin)
    if phase != "prequote":
        operation = _issue(stock, "d" * 32)
        assert operation is not None
    trace = _trace(files, monkeypatch)
    if phase == "prequote":
        assert _issue(stock, "d" * 32) is not None
    elif phase == "verification":
        dual_bake_use.require_quote(stock.worker, operation.binding, operation.specs)
    elif phase == "measurement":
        _measure(stock, operation)
    else:
        readers = quote_reader.Readers(stock.store)
        for spec in operation.specs:
            assert not readers.requires_fresh(stock.store, spec["slot"], spec)
        readers.confirm(stock.worker)
    assert set(trace.originals) == set(trace.aliases)
    assert {A, B, X, Y} <= set(trace.independent)
    assert files.aliases == trace.originals and set(files.fds) == set(trace.originals.values())
    assert stock.loaded == [A, X, B, Y, Y]
    assert not trace.direct


@pytest.mark.parametrize("origin", ["ordinary", "dual"])
@pytest.mark.parametrize("damaged", [False, True])
def test_approved_use_still_checks_the_carried_files(stock, files, occupied, monkeypatch, origin, damaged):
    occupied(origin)
    operation = _issue(stock, "d" * 32)
    assert operation is not None
    _measure(stock, operation)
    trace = _trace(files, monkeypatch)
    if damaged:
        trace.wrong_fd = stock.store.current.stock_pin.fd
        with pytest.raises(ArtifactBindingError):
            _load_pair(stock, operation.request)
        assert ("cond", trace.wrong_fd) in trace.active
    else:
        assert _load_pair(stock, operation.request) == ["reuse", "reuse"]
        assert set(trace.direct) == set(trace.originals.values())
        for slot in _SLOTS:
            assert (slot, stock.store._stored(slot).stock_pin.fd) in trace.active
    assert stock.worker._dual_bake.current is None and dual_open.current() is None
    assert stock.loaded == [A, X, B, Y, Y]
    assert stock.written == (["w", "w"] if origin == "dual" else [])


@pytest.mark.parametrize("phase", ["prequote", "verification", "finish"])
@pytest.mark.parametrize("loss", ["missing", "substituted", "revoked", "recycled", "same-key"])
def test_receipt_cannot_survive_a_reader_change(stock, files, occupied, monkeypatch, phase, loss):
    occupied("ordinary")
    worker, store = stock.worker, stock.store
    if phase != "prequote":
        operation = _issue(stock, "d" * 32)
        assert operation is not None
    trace = _trace(files, monkeypatch)
    held = store.uncond
    pin = held.stock_pin
    alias, fd = pin.alias, pin.fd
    events = []

    def interrupt(path):
        # Deliver the old metadata even if its owner goes away during the lookup.
        if path != alias:
            return
        trace.after_stat = None
        events.append(loss)
        if loss == "revoked":
            pin.revoked = True
        elif loss == "recycled":
            pin.close()
            assert fd not in files.fds and alias not in files.aliases
            files.fds[fd] = (A, files.names[A])
            trace.direct.clear()
        else:
            assert loss == "same-key"
            store._drop("uncond")
            assert store.ensure(B, {}, stock.specs[1]["loras"], slot="uncond")[1] == "load"
            assert store.uncond is not held and store.uncond.request_key == held.request_key
            assert store.uncond.opened_proof is not held.opened_proof

    def arm():
        events.append("armed")
        if loss == "missing":
            files.unlink(alias)
        elif loss == "substituted":
            files.aliases[alias] = store.current.stock_pin.fd
        else:
            trace.after_stat = interrupt
        trace.aliases.clear()

    if phase == "prequote":
        arm()
        try:
            answer = _issue(stock, "d" * 32)
        except ArtifactBindingError:
            answer = None
        assert answer is None and worker._dual_bake.current is None
    elif phase == "verification":
        arm()
        with pytest.raises(ArtifactBindingError):
            dual_bake_use.require_quote(worker, operation.binding, operation.specs)
        pending = worker._dual_bake.current
        assert pending is None or not pending.quoted
    else:
        # The first check must have succeeded. Lose the reader at final validation.
        with pytest.raises(ArtifactBindingError):
            _measure(stock, operation, after_rows=arm)
        assert worker._dual_bake.current is None
    assert events[0] == "armed" and alias in trace.aliases
    if loss in ("revoked", "recycled", "same-key"):
        assert events == ["armed", loss]
    if loss == "recycled":
        assert files.fds[fd] == (A, files.names[A]) and fd not in trace.direct
    expected = [A, X, B, Y, Y] + ([B, Y, Y] if loss == "same-key" else [])
    assert stock.loaded == expected and not stock.written


def test_file_number_recycled_just_before_lookup_never_identifies_the_owner(
        stock, files, occupied, monkeypatch):
    occupied("dual")
    operation = _issue(stock, "d" * 32)
    assert operation is not None
    trace = _trace(files, monkeypatch)
    pin = stock.store.current.stock_pin
    fd, alias = pin.fd, pin.alias
    closed = []

    def recycle(number):
        if number == fd:
            trace.before_access = None
            pin.close()
            assert fd not in files.fds and alias not in files.aliases
            # An unrelated open takes the same integer and even the same inode.
            files.fds[fd] = (A, files.names[A])
            closed.append(fd)

    trace.before_access = recycle
    with pytest.raises(ArtifactBindingError):
        dual_bake_use.require_quote(stock.worker, operation.binding, operation.specs)
    assert closed == [fd] and files.fds[fd] == (A, files.names[A])
    assert fd not in trace.direct
    assert stock.loaded == [A, X, B, Y, Y] and stock.written == ["w", "w"]


@pytest.mark.parametrize("origin", ["ordinary", "dual"])
def test_second_reader_cannot_publish_a_replaced_first_reader(stock, files, occupied, monkeypatch, origin):
    occupied(origin)
    operation = _issue(stock, "d" * 32)
    assert operation is not None
    trace = _trace(files, monkeypatch)
    first, peer = stock.store.current, stock.store.uncond
    events = []

    def replace_first(path):
        if path != peer.stock_pin.alias:
            return
        trace.after_stat = None
        stock.store._drop("cond")
        assert stock.store.ensure(A, {}, stock.specs[0]["loras"])[1] == "load"
        assert stock.store.current is not first and stock.store.current.request_key == first.request_key
        assert stock.store.current.opened_proof is not first.opened_proof
        events.append("replaced")

    def after_rows():
        trace.after_stat = replace_first

    with pytest.raises(ArtifactBindingError):
        _measure(stock, operation, after_rows=after_rows)
    assert events == ["replaced"] and stock.store.uncond is peer
    assert stock.loaded == [A, X, B, Y, Y, A, X]
    assert stock.worker._dual_bake.current is None
