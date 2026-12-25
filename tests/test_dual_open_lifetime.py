"""Stock checkpoint ownership when an inner read, mutation or cleanup fails."""
from __future__ import annotations

import os
import sys
from contextlib import nullcontext
from copy import copy, deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_classic_bake, capacity_fit, lora_file_sizes, mesh_safety
from dgx_monarch.actor import (
    capacity_quote,
    dual_open,
    fsdp_checkpoint_pin,
    in_place_fallback,
    model_store,
    pread_backend,
    resident_ledger,
    slab_lifetime,
    stock_pin,
    worker_capacity,
)
from dgx_monarch.actor.store_detect import LivePrecisionEvidence
from dgx_monarch.actor.store_load_ownership import FreshLoadOwnership
from dgx_monarch.mesh_safety import ArtifactBindingError
from test_dual_open import A, B, X, Y, _load_pair
from test_dual_open import dispatch as dispatch
from test_dual_open import files as files
from test_dual_open import stock as stock


class _Interrupted(BaseException):
    pass


def _begin(stock, index):
    pair = stock.capture()
    assert pair is not None
    item = pair.slots[index]
    owner = FreshLoadOwnership()
    pin = dual_open.Pin(item.sources[0], pair.backend)
    pin.acquire(owner.pin_handoff)
    base = pin.load_base(sys.modules["comfy"].sd.load_diffusion_model, {})
    return owner, base, dual_open.Build(("cond", "uncond")[index], item.spec, item.sources, pin)


def _adopt(stock, index):
    """Reach adoption directly, independently of the cold store's choice of loader."""
    owner, base, build = _begin(stock, index)
    spec = stock.specs[index]
    active = base.clone()
    for entry in spec["loras"]:
        data = build.stack_file(entry["name"], sys.modules["comfy"].utils.load_torch_file)
        active, _ = sys.modules["comfy"].sd.load_lora_for_models(active, None, data, entry["strength"], 0)
    base_key, key = stock.store.make_keys(spec["unet_name"], {}, spec["loras"], "bf16")
    held = model_store.StoredModel(
        base_key, key, base, active, "bf16", LivePrecisionEvidence("bf16", "all_bf16"),
        "krea2", stock.artifacts[index], lora_sig=model_store.lora_signature(spec["loras"]),
        artifact_stat_keys=tuple(source.key for source in build.sources), loaded_at=1.0)
    held.stock_pin = build.pin
    build.publish(held)
    attr = ("current", "uncond")[index]
    owner.prepare_adoption(stock.store, attr, held)
    setattr(stock.store, attr, held)
    owner.disarm_and_confirm()
    assert stock.capture() is not None
    return held


def test_an_interrupted_inner_read_keeps_only_the_unreleased_child(stock, files, monkeypatch):
    owner, base, build = _begin(stock, 0)
    child = {}
    interrupt = _Interrupted()
    unlink = files.unlink

    def stop(name):
        assert name == X
        child.update({path: fd for path, fd in files.aliases.items() if files.consume(path) == X})
        raise interrupt

    def busy(path):
        if path in child:
            raise OSError("stack alias still linked")
        unlink(path)

    stock.mutate = stop
    monkeypatch.setattr(files, "unlink", busy)
    with pytest.raises(_Interrupted) as caught:
        build.stack_file(X, sys.modules["comfy"].utils.load_torch_file)
    assert caught.value is interrupt and len(child) == 1
    assert owner.cleanup(interrupt)
    assert files.aliases == child and set(files.fds) == set(child.values())
    assert slab_lifetime.retained_resource_count() == 1 and stock.capture() is None
    loader, args = base.cached_patcher_init
    with pytest.raises(ArtifactBindingError):
        loader(*args)
    monkeypatch.setattr(files, "unlink", unlink)
    stock.store.release_retained_cleanup()
    assert not files.aliases and not files.fds and not slab_lifetime.cleanup_pending()


def test_retained_factory_rejects_a_changed_stack_even_when_the_base_matches(stock, files):
    held = _adopt(stock, 1)
    loader, args = held.active_patcher.cached_patcher_init
    loader(*args)
    assert stock.loaded == [B, Y, Y, B]
    files.names[Y].st_ctime_ns += 1
    with pytest.raises(ArtifactBindingError):
        loader(*args)
    assert stock.loaded == [B, Y, Y, B]


def test_a_partial_swap_revokes_deferred_reads_before_a_failed_drop(stock, files, dispatch, monkeypatch):
    interrupt = _Interrupted()
    state = {}
    events = []

    def remember(name):
        scope = dual_open.current()
        assert scope.active == "cond" and in_place_fallback.permitted()
        if name == A:
            assert scope.bare
            return
        held = stock.store.current
        assert name == X and not scope.bare and held.lora_sig == ()
        assert scope.pair.slots[0].resident is held.opened_proof
        aliases = {p: fd for p, fd in files.aliases.items() if files.consume(p) == A}
        assert len(aliases) == 1
        state.update(held=held, before=scope.pair, aliases=aliases, factory=held.base_patcher.cached_patcher_init)

    def partial(active, key):
        held = state["held"]
        assert stock.store.current is held and held.base_key[0] == A
        assert active.model is held.base_patcher.model and active.patches == {"w": [0.5]}
        assert key == "w" and in_place_fallback.permitted()
        active.model.changed = True
        events.append("write")
        raise interrupt

    def busy(mm, resident, other, everything):
        assert resident is state["held"] and resident.base_patcher.model.changed
        events.append("detach")
        raise OSError("detach failed")

    stock.mutate = remember
    monkeypatch.setattr(stock.store, "_bake_key", partial)
    unload = resident_ledger.unload_dropped
    monkeypatch.setattr(resident_ledger, "unload_dropped", busy)
    with pytest.raises(_Interrupted) as caught:
        _load_pair(stock, dispatch())
    assert events == ["write", "detach"] and not in_place_fallback.permitted()
    held, before, aliases = state["held"], state["before"], state["aliases"]
    loader, args = state["factory"]
    assert caught.value is interrupt and held.base_patcher.model.changed
    assert stock.store.current is held and stock.store._drop_failed == {"cond"}
    assert files.aliases == aliases and set(files.fds) == set(aliases.values())
    assert stock.capture() is None
    with pytest.raises(ArtifactBindingError):
        dual_open.check(stock.worker, before)
    with pytest.raises(ArtifactBindingError):
        loader(*args)
    assert stock.loaded == [A, X]
    monkeypatch.setattr(resident_ledger, "unload_dropped", unload)
    stock.store._drop("cond")
    assert not files.aliases and not files.fds and not stock.store._drop_failed


def test_terminal_pin_cleanup_revokes_both_deferred_factories_without_unloading(stock, files):
    residents = [_adopt(stock, index) for index in (0, 1)]
    factories = [held.base_patcher.cached_patcher_init for held in residents]
    assert len(files.aliases) == len(files.fds) == 2
    fsdp_checkpoint_pin.close_store_pins(stock.store)
    assert stock.store.current is residents[0] and stock.store.uncond is residents[1]
    assert not files.aliases and not files.fds
    for loader, args in factories:
        with pytest.raises(ArtifactBindingError):
            loader(*args)
    assert stock.loaded == [A, X, B, Y, Y]


@pytest.mark.parametrize("fault", ["permission", "guard", "both", "foreign"])
def test_worker_cannot_consume_the_conditional_pin_without_the_original_guard(
        stock, files, dispatch, monkeypatch, fault):
    request = dispatch()
    aliases = []
    uses = []
    alias = files.alias

    def at_alias(fd, suffix):
        path = alias(fd, suffix)
        aliases.append(files.consume(path))
        if aliases == [A]:
            scope = dual_open.current()
            if fault == "guard":
                scope.guard = None
            if fault == "foreign":
                other = copy(uses[0])
                other.request = deepcopy(request)
                assert other.request == request and other.request is not request
                scope.guard = other.check
        return path

    def missing(original):
        assert original is request
        if fault == "both":
            dual_open.current().guard = None
        return nullcontext()

    monkeypatch.setattr(files, "alias", at_alias)
    if fault in ("permission", "both"):
        monkeypatch.setattr(in_place_fallback, "permission", missing)
    with pytest.raises(ArtifactBindingError):
        _load_pair(stock, request, on_use=uses.append)
    if fault in ("guard", "foreign"):
        assert aliases == [A]
    assert not stock.loaded and not stock.written
    assert not files.fds and not files.aliases and not in_place_fallback.permitted()


def test_raw_pair_on_a_worker_cannot_spend_its_pending_receipt(stock, files, dispatch):
    request = dispatch()
    pending = stock.worker._dual_bake.current
    assert pending is not None
    pair = stock.capture()
    assert pair is not None
    with pytest.raises(ArtifactBindingError), dual_open.use(stock.worker, pair) as scope:
        for slot, spec in zip(("cond", "uncond"), stock.specs, strict=True):
            with scope.ensure(slot):
                stock.store.ensure(spec["unet_name"], spec["options"], spec["loras"], slot=slot)
    assert not stock.written and not stock.loaded and not files.fds
    assert stock.worker._dual_bake.current is pending
    assert _load_pair(stock, request) == ["hot-swap", "hot-swap"]
    assert stock.loaded == [A, X, B, Y, Y] and stock.written == ["w", "w"]
    assert stock.worker._dual_bake.current is None and not in_place_fallback.permitted()


def test_deferred_factories_survive_dispatch_but_stop_after_unload(stock, files, dispatch):
    assert _load_pair(stock, dispatch()) == ["hot-swap", "hot-swap"]
    assert dual_open.current() is None and not in_place_fallback.permitted()
    factories = [held.active_patcher.cached_patcher_init for held in (stock.store.current, stock.store.uncond)]
    for loader, args in factories:
        loader(*args)
    assert stock.loaded == [A, X, B, Y, Y, A, B] and stock.written == ["w", "w"]
    stock.store._drop("uncond")
    stock.store._drop("cond")
    assert not files.fds and not files.aliases
    for loader, args in factories:
        with pytest.raises(ArtifactBindingError):
            loader(*args)
    assert stock.loaded == [A, X, B, Y, Y, A, B] and not in_place_fallback.permitted()


def test_permission_cannot_be_activated_by_an_equal_request(stock, files, dispatch, monkeypatch):
    request = dispatch()
    activate = in_place_fallback.permission
    attempts = []

    def foreign(original):
        assert original is request
        substitute = deepcopy(original)
        assert substitute == original and substitute is not original
        attempts.append(dual_open.current().active)
        return activate(substitute)

    monkeypatch.setattr(in_place_fallback, "permission", foreign)
    with pytest.raises(ArtifactBindingError):
        _load_pair(stock, request)
    assert attempts == ["cond"] and not stock.loaded and not stock.written
    assert not files.fds and not files.aliases and not in_place_fallback.permitted()


@pytest.mark.parametrize("covered", [False, True])
def test_accepted_stack_build_and_repeated_peer_occurrences_are_each_consumed_once(
        stock, files, dispatch, monkeypatch, covered):
    if covered:
        # A placed slot with a complete backup takes the classic hot swap without a declined build.
        stock.store.ensure(A, {}, stock.specs[0]["loras"])
        held = stock.store.current
        held.base_patcher.backup["w"] = object()
        held.base_patcher.model.model_loaded_weight_memory = 1
        stock.specs[0]["loras"][0]["strength"] = 0.25
        assert stock.store.uncond is None and stock.loaded == [A, X]
        stock.loaded.clear()
    applied = []
    sd = sys.modules["comfy"].sd
    apply_stack = sd.load_lora_for_models

    def record(active, clip, data, strength, clip_strength):
        applied.append((stock.loaded[-1], strength))
        return apply_stack(active, clip, data, strength, clip_strength)

    monkeypatch.setattr(sd, "load_lora_for_models", record)
    assert _load_pair(stock, dispatch()) == ["hot-swap", "hot-swap"]
    assert stock.loaded == ([X, B, Y, Y] if covered else [A, X, B, Y, Y])
    assert applied == [(X, 0.25 if covered else 0.5), (Y, 0.5), (Y, 0.5)]
    assert stock.written == (["w"] if covered else ["w", "w"])
    assert len(files.aliases) == len(files.fds) == 2
    assert stock.capture() is not None and not in_place_fallback.permitted()
    stock.store._drop("cond")
    stock.store._drop("uncond")
    assert not files.aliases and not files.fds


def _ordinary_reader(stock, files, monkeypatch, change, backend_stack):
    consume = files.consume

    def ordinary(path):
        return path if path in files.names else consume(path)

    monkeypatch.setattr(files, "consume", ordinary)
    if change == "suffix":
        name = "other.pt"
        files.names[name] = copy(files.names[Y])

        def read_stack(path, *, safe_load):
            assert path == name and safe_load is True
            stock.loaded.append(path)
            return {}

        monkeypatch.setattr(sys.modules["comfy"].utils, "load_torch_file", read_stack)
    else:
        name = backend_stack
        pread_backend._disable_pread_backend()
        monkeypatch.setattr(sys.modules["safetensors"], "safe_open", lambda path: stock.loaded.append(ordinary(path)))
    return name


@pytest.mark.parametrize("change", ["suffix", "backend"])
@pytest.mark.parametrize("patcher", ["base_patcher", "active_patcher"])
def test_switch_to_ordinary_stack_preserves_a_working_deferred_factory(stock, files, monkeypatch, change, patcher):
    stock.store.ensure(A, {}, stock.specs[0]["loras"])
    first = stock.store.current
    assert first.stock_pin is not None and first.opened_proof is not None
    assert stock.loaded == [A, X]
    name = _ordinary_reader(stock, files, monkeypatch, change, Y)
    active, transition = stock.store.ensure(A, {}, [{"name": name, "strength": 0.75}])
    held = stock.store.current
    assert active is held.active_patcher and active.patches == {"w": [0.75]}
    assert transition in ("load", "hot-swap") and stock.loaded.count(name) == 1
    assert held.opened_proof is None and stock.capture() is None
    loader, args = getattr(held, patcher).cached_patcher_init
    before = stock.loaded.copy()
    loader(*args)
    assert stock.loaded == [*before, A]
    stock.store._drop("cond")
    assert not files.fds and not files.aliases


@pytest.mark.parametrize("change", ["ctime", "backend", "suffix"])
def test_worker_prices_the_fresh_load_that_replaces_an_unusable_reader(stock, files, monkeypatch, change):
    store = stock.store
    stack = stock.specs[0]["loras"]
    store.ensure(A, {}, stack)
    store.ensure(B, {}, stock.specs[1]["loras"], slot="uncond")
    held, peer = store.current, store.uncond
    assert held.opened_proof is not None and peer.opened_proof is not None
    # Both slots are held. Their drop copies weights before it releases the old copy.
    path = SimpleNamespace(exists=lambda name: name in files.names, getsize=lambda name: files.names[name].st_size)
    for module in (capacity_quote, lora_file_sizes, worker_capacity):
        monkeypatch.setattr(module, "os", SimpleNamespace(path=path))
    monkeypatch.setattr(capacity_quote.capacity_memory, "read_meminfo", lambda: {"Shmem": 0})
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: 1 << 40)
    monkeypatch.setattr(resident_ledger, "drop_copies_nothing", lambda *a: False)
    monkeypatch.setattr(capacity_quote, "default_resolve_lora_path", lambda name: name)
    monkeypatch.setattr(capacity_quote, "compile_dit_active", lambda: False)
    monkeypatch.setattr(capacity_quote, "comfy_managed_active", lambda: False)
    monkeypatch.setattr(capacity_fit, "slab_load_fit", lambda *a, **kw: SimpleNamespace(applies=False))
    fit = capacity_fit.StockFit(True, True, 1, 1 << 40)
    monkeypatch.setattr(capacity_fit, "stock_load_fit", lambda *a, **kw: fit)
    monkeypatch.setattr(capacity_classic_bake, "priced", lambda fit, *a, **kw: replace(fit, bake_bytes=8))

    def quote(spec):
        snapshot = store.snapshot()
        facts = {"resident_names": {"cond": A, "uncond": B}, "resident_bytes": {"cond": 1, "uncond": 1}}
        keys = {"cond": repr(held.request_key), "uncond": repr(peer.request_key)}
        snapshot = worker_capacity._with_resident_bytes(snapshot, facts, keys)
        return worker_capacity._price(stock.worker, store, spec, snapshot=snapshot, pinned_staging=False,
                                      rescue_consent=None, charged=0)

    spec = {"slot": "cond", **stock.specs[0]}
    baseline = quote(spec)
    assert baseline.would_load == capacity_quote.WOULD_LOAD_REUSE
    assert worker_capacity._charged_bytes(baseline, spec) == 0
    if change == "ctime":
        files.names[A].st_ctime_ns += 1
        name = X
    else:
        name = _ordinary_reader(stock, files, monkeypatch, change, X)
    spec["loras"] = [{"name": name, "strength": 0.5}]
    if change != "suffix":
        assert model_store.request_artifact_identity(A, spec["loras"]) == held.artifact_identity
    row = quote(spec)
    assert stock.loaded == [A, X, B, Y, Y]
    _, transition = store.ensure(A, {}, spec["loras"])
    assert transition == "load" and stock.loaded == [A, X, B, Y, Y, A, name]
    assert store.current is not held and store.uncond is peer
    assert row.would_load != capacity_quote.WOULD_LOAD_REUSE and row.priced
    assert worker_capacity._charged_bytes(row, spec) == capacity_fit.stock_required_bytes(1) + 8


def test_check_detects_outgoing_stack_drift_even_when_the_new_stack_is_stable(stock, files):
    held = _adopt(stock, 0)
    stock.specs[0]["loras"] = [{"name": Y, "strength": 0.75}]
    stock.artifacts[0] = model_store.request_artifact_identity(A, stock.specs[0]["loras"])
    pair = stock.capture()
    assert pair is not None
    assert [s.name for s in pair.slots[0].sources] == [A, Y]
    assert [s.name for s in held.opened_proof.sources] == [A, X]
    dual_open.check(stock.worker, pair)
    files.names[X].st_ctime_ns += 1
    with pytest.raises(ArtifactBindingError):
        dual_open.check(stock.worker, pair)
    assert stock.loaded == [A, X] and not stock.written


@pytest.mark.parametrize("interrupted", ["directory", "close"])
def test_pin_cleanup_retries_only_before_the_file_close_starts(stock, files, interrupted):
    held = _adopt(stock, 0)
    pin = held.stock_pin
    fd = pin.fd
    events = []
    interrupt = _Interrupted()

    def cleanup():
        events.append("directory")
        if interrupted == "directory" and len(events) == 1:
            raise interrupt

    def close():
        events.append("close")
        files.close(fd)
        if interrupted == "close":
            raise interrupt

    # Exercise the real release order with two entirely in-memory owners.
    resources = stock_pin._NativeFiles()
    resources.unlink = files.unlink
    resources.close = files.close
    resources.directory = SimpleNamespace(cleanup=cleanup)
    resources.owner = SimpleNamespace(close=close)
    pin.files = resources
    with pytest.raises(_Interrupted) as caught:
        stock.store._drop("cond")
    assert caught.value is interrupt
    assert slab_lifetime.retained_resource_count() == 1 and slab_lifetime.cleanup_pending()
    assert not files.aliases and stock.store.current is None
    assert stock.store._drop_failed == {"cond"}
    if interrupted == "directory":
        assert events == ["directory"] and list(files.fds) == [fd]
        stock.store.release_retained_cleanup()
        assert events == ["directory", "directory", "close"]
        assert not files.fds and not slab_lifetime.cleanup_pending()
        assert stock.store._drop_failed == {"cond"}
        with pytest.raises(RuntimeError, match="previous unload failed"):
            stock.store.ensure(A, {}, None)
        assert stock.loaded == [A, X]
        stock.store.unload_all()
        assert not stock.store._drop_failed
        assert stock.store.ensure(A, {}, None)[1] == "load"
        assert stock.loaded == [A, X, A]
        stock.store._drop("cond")
        assert not files.fds and not files.aliases
    else:
        assert events == ["directory", "close"] and not files.fds
        with pytest.raises(RuntimeError):
            stock.store.release_retained_cleanup()
        assert events == ["directory", "close"] and slab_lifetime.cleanup_pending()
        with pytest.raises(RuntimeError):
            stock.store.unload_all()
        assert not stock.store._drop_failed and slab_lifetime.cleanup_pending()
        with pytest.raises(RuntimeError, match="could not be cleaned up"):
            stock.store.ensure(A, {}, None)
        assert stock.loaded == [A, X] and events == ["directory", "close"]


@pytest.mark.parametrize("name", ["my_style_lora.safetensors", "Model v1.5.SFT"])
def test_the_stock_alias_keeps_the_name_the_user_chose(tmp_path, name):
    """ComfyUI names the path it was given in a load error, and looks for "lora" in the file name."""
    source = tmp_path / name
    source.write_bytes(b"weights")
    real = stock_pin._NativeFiles()
    try:
        stem, suffix = os.path.splitext(name)
        alias = real.alias(real.open(str(source), os.O_RDONLY), suffix.lower())
        assert os.path.basename(alias) == stem + suffix.lower()
        assert os.path.dirname(alias) != str(tmp_path)
        assert open(alias, "rb").read() == b"weights"
    finally:
        real.release_directory()
        real.release()


@pytest.mark.parametrize("change", ["low_rss", "slab", "file"])
def test_a_held_copy_that_is_read_again_says_why(stock, files, monkeypatch, change):
    """The switches log that the copy is held, so the reload that follows gives its reason."""
    lines: list[str] = []
    monkeypatch.setattr(model_store.log, "info", lambda fmt, *a: lines.append(fmt % a))
    consume = files.consume
    # Under another residency setting the second read is an ordinary one, by the file's own path.
    monkeypatch.setattr(files, "consume", lambda path: path if path in files.names else consume(path))
    store = stock.store
    store.ensure(A, {}, [])
    held = store.current
    assert held.stock_pin is not None
    assert store.ensure(A, {}, [])[1] == "reuse"
    if change == "low_rss":
        store.set_lora_mode(True)
    elif change == "slab":
        store.set_slab_mode("auto")
    else:
        held.stock_pin.revoked = True
    assert store.current is held
    lines.clear()
    assert store.ensure(A, {}, [])[1] == "load"
    assert store.current is not held
    again = [line for line in lines if f"reading {A} again" in line]
    assert len(again) == 1, lines
    reason = ("serves no other residency setting" if change != "file"
              else "no longer matches this request")
    assert reason in again[0]
