"""The stock store must load from the same open files the rank priced."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dgx_monarch import (
    accuracy_waiver,
    capacity_classic_bake,
    capacity_fit,
    dual_bake_binding,
    fp8_compute,
    gate_artifacts,
    gate_ledger,
    mesh_safety,
    safetensors_header,
    telemetry,
)
from dgx_monarch.actor import (
    actor_footprint,
    comfy_bridge,
    dual_bake_use,
    in_place_fallback,
    load_fault,
    model_store,
    pread_backend,
    resident_ledger,
    slab_lifetime,
    stack_read,
    store_bake,
    store_detect,
    store_fsdp,
    store_hot_swap,
    store_load,
    store_residency,
    unbake,
    worker_env,
)
from dgx_monarch.gate_dual_identity import dual_artifact_signature, dual_combo_key
from dgx_monarch.mesh_safety import ArtifactBindingError
from dual_bake_examples import example
from slab_lifetime_helpers import reset_slab_lifetime

A, B, X, Y = "a.safetensors", "b.SFT", "x.sft", "y.safetensors"


def _spec(base, *names):
    return {"unet_name": base, "options": {},
            "loras": [{"name": name, "strength": 0.5} for name in names]}


class _Files:
    """Names may move independently of open descriptions. Never touch the host."""

    O_RDONLY = os.O_RDONLY
    O_NONBLOCK = os.O_NONBLOCK
    O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)

    def __init__(self):
        self.path = SimpleNamespace(realpath=lambda name: name)
        self.names = {name: SimpleNamespace(st_mode=stat.S_IFREG | 0o600, st_dev=5, st_ino=i,
                                            st_size=1, st_mtime_ns=10, st_ctime_ns=20)
                      for i, name in enumerate((A, B, X, Y), 1)}
        self.fds = {}
        self.aliases = {}
        self.reads = []
        self.opens = []
        self.unlink_error = False
        self.substitute = None
        self.serial = 0

    def open(self, name, flags):
        assert flags & self.O_NONBLOCK
        self.serial += 1
        self.opens.append(name)
        node = self.names[name]
        if name == self.substitute:
            node = SimpleNamespace(**{**vars(node), "st_ino": 999})
        self.fds[self.serial] = (name, node)
        return self.serial

    def fstat(self, fd):
        return deepcopy(self.fds[fd][1])

    def stat(self, name):
        if name in self.aliases:
            return self.fstat(self.aliases[name])
        return deepcopy(self.names[name])

    def pread(self, fd, size, offset):
        assert (size, offset) == (1, 0)
        self.reads.append(fd)
        return b"a"

    def close(self, fd):
        assert fd not in self.aliases.values()
        del self.fds[fd]

    def alias(self, fd, suffix):
        path = f"private/{fd}{suffix}"
        assert path not in self.aliases
        self.aliases[path] = fd
        return path

    def unlink(self, path):
        if self.unlink_error:
            raise OSError("alias still live")
        del self.aliases[path]

    def consume(self, path):
        name, node = self.fds[self.aliases[path]]
        assert node.st_ino == self.names[name].st_ino
        assert path.lower().endswith("." + name.split(".")[-1].lower())
        return name


@pytest.fixture
def files(monkeypatch):
    fs = _Files()
    monkeypatch.setattr(gate_artifacts, "_ARTIFACT_CACHE", {})
    for module in (gate_artifacts, safetensors_header):
        monkeypatch.setattr(module, "os", fs)
    return fs


def test_cached_signature_also_returns_the_key_of_the_validated_descriptor(files):
    expected = hashlib.sha256(b"1aaa").hexdigest()[:24]
    for _ in range(2):
        assert gate_artifacts.capture_signature(A) == (expected, (A, 5, 1, 1, 10, 20))
        assert not files.fds
    assert files.opens == [A, A] and files.reads == [1, 1, 1]
    files.substitute = A
    assert gate_artifacts.capture_signature(A) == ("unstable", None)
    assert not files.fds


@pytest.mark.parametrize("kind", [stat.S_IFIFO, stat.S_IFCHR, stat.S_IFDIR, stat.S_IFSOCK])
def test_non_regular_files_have_no_key_or_read(files, kind):
    files.names[B].st_mode = kind
    assert gate_artifacts.capture_signature(B) == ("unreadable", None)
    assert files.opens == [B] and not files.reads and not files.fds


def test_lost_binding_during_lazy_swap_is_terminal_even_after_a_clean_drop(monkeypatch):
    monkeypatch.setattr(model_store, "resolve_model_path", lambda kind, name: None)
    error = ArtifactBindingError("changed during stack read")
    events = []

    def fail(base, stack):
        raise error

    held = SimpleNamespace(base_patcher=object(), artifact_stat_keys=())
    store = SimpleNamespace(_stored=lambda slot: held, _drop_failed=set(), _build_active=fail,
                            _drop=events.append)
    with pytest.raises(ArtifactBindingError) as caught:
        store_bake.lazy_swap_transition(store, "cond", A, None, (A, ()), {},
                                        request_artifact_identity=None, logger=model_store.log)
    assert caught.value is error
    assert events == ["cond"] and not store._drop_failed


class _Patcher:
    def __init__(self, model):
        self.model = model
        self.patches = {}
        self.backup = {}

    def clone(self):
        clone = _Patcher(self.model)
        clone.cached_patcher_init = self.cached_patcher_init
        return clone

    def cleanup(self):
        pass


@pytest.fixture
def stock(monkeypatch, files):
    from dgx_monarch.actor import dual_open

    reset_slab_lifetime(monkeypatch)
    tokens = iter(f"{i:032x}" for i in range(1, 100))
    for module in (dual_open, pread_backend):
        monkeypatch.setattr(module, "secrets", SimpleNamespace(token_hex=lambda size: next(tokens)))
    monkeypatch.setattr(slab_lifetime, "gc", SimpleNamespace(collect=lambda: 0))
    monkeypatch.setattr(resident_ledger, "collect_dropped", lambda: None)
    for module in (store_bake, store_hot_swap):
        monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: 1.0))
    store = model_store.ModelStore()
    store.world = 1
    store.swap_verify = 0
    worker = SimpleNamespace(store=store, rank=0, world=1, _setup_generation=3,
                             topology={"cfg": 1, "ring": 1, "ulysses": 1, "dp": 1, "fsdp": False},
                             _active_worker_args={"slab_weights": False, "lora_low_rss": False,
                                                  "safetensors_backend": "pread"})
    state = SimpleNamespace(worker=worker, store=store, api=dual_open, loaded=[], written=[],
                            specs=[_spec(A, X), _spec(B, Y, Y)], mutate=None, bake=False)
    monkeypatch.setattr(dual_open, "_files", files)
    monkeypatch.setattr(gate_ledger, "comfy_commit", lambda: "a" * 40)
    monkeypatch.setattr(mesh_safety, "gpu_is_integrated", lambda: False)
    monkeypatch.setattr(actor_footprint, "note_first_load", lambda: None)
    monkeypatch.setattr(fp8_compute, "install", lambda label: None)
    monkeypatch.setattr(fp8_compute, "load_options", lambda opts: opts)
    monkeypatch.setattr(load_fault, "check", lambda: None)
    monkeypatch.setattr(telemetry, "emit", lambda *args, **kwargs: None)
    monkeypatch.setattr(model_store, "_file_identity", lambda path: path)
    monkeypatch.setattr(model_store, "memoize_family", lambda path, family: None)
    monkeypatch.setattr(model_store, "_detect_family", lambda base: "krea2")
    monkeypatch.setattr(model_store, "_detect_checkpoint_kind", lambda path, kind: None)
    monkeypatch.setattr(model_store, "_detect_live_precision",
                        lambda base, kind: store_detect.LivePrecisionEvidence("bf16", "all_bf16"))
    monkeypatch.setattr(store_load, "_copy_bytes", lambda *args: 1)
    monkeypatch.setattr(store_load.attention_pins, "scan_loaded", lambda base: None)
    monkeypatch.setattr(model_store.lora_shape_guard, "assert_patch_shapes_fit", lambda base: None)
    monkeypatch.setattr(model_store.fsdp_shard_build, "drop_sharded_weights_in_place",
                        lambda patchers, origin: (0, 0))
    monkeypatch.setattr(stack_read, "admit", lambda name, stack: None)
    monkeypatch.setattr(store_residency, "resolve", lambda **kwargs: store_residency.ResidencyDecision(
        False, store_residency.RUNG_EXPLICIT_STOCK, "", False))
    monkeypatch.setattr(store_residency, "preload_capacity_check", lambda *args, **kwargs: None)
    monkeypatch.setattr(resident_ledger, "declare", lambda active, mode: None)
    monkeypatch.setattr(resident_ledger, "flush_dropped", lambda *args: None)
    monkeypatch.setattr(resident_ledger, "unload_dropped", lambda *args: True)
    monkeypatch.setattr(store, "_bake_key", lambda active, key: state.written.append(key))
    monkeypatch.setattr(in_place_fallback, "worker_reserve", lambda: 0)
    monkeypatch.setattr(capacity_fit, "stock_load_fit", lambda path, opts: object())
    monkeypatch.setattr(capacity_classic_bake, "priced", lambda *args, **kwargs: SimpleNamespace(
        in_place_bytes=int(state.bake), size_bytes=1, cast_bytes=0, bake_bytes=8, avail_gib=1))
    monkeypatch.setattr(unbake, "capture_unbake_record",
                        lambda *args: pytest.fail("the bare fallback discards this record"))
    for module in (model_store, comfy_bridge):
        monkeypatch.setattr(module, "resolve_model_path", lambda kind, name: name)

    def read(path):
        name = files.consume(path)
        state.loaded.append(name)
        if state.mutate:
            state.mutate(name)

    def load(path, model_options):
        sys.modules["safetensors"].safe_open(path)
        base = _Patcher(SimpleNamespace())
        base.cached_patcher_init = (load, (path, model_options))
        return base

    def stack_file(path, safe_load):
        assert safe_load is True
        sys.modules["safetensors"].safe_open(path)
        return {}

    def patch(active, clip, data, strength, clip_strength):
        active.patches["w"] = [strength]
        return active, None

    comfy = SimpleNamespace(sd=SimpleNamespace(load_diffusion_model=load, load_lora_for_models=patch),
                            utils=SimpleNamespace(load_torch_file=stack_file),
                            memory_management=SimpleNamespace(aimdo_enabled=False),
                            model_management=SimpleNamespace(unload_all_models=lambda: None,
                                                             soft_empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    for part, module in vars(comfy).items():
        monkeypatch.setitem(sys.modules, "comfy." + part, module)
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_full_path=lambda kind, name: name))

    def original(path, *, backend):
        assert backend == "pread"
        read(path)

    monkeypatch.setitem(sys.modules, "safetensors", SimpleNamespace(safe_open=original))
    pread_backend._enable_pread_backend()
    state.artifacts = [model_store.request_artifact_identity(spec["unet_name"], spec["loras"])
                       for spec in state.specs]
    state.capture = lambda: dual_open.capture(worker, specs=state.specs, artifact_sets=state.artifacts)
    return state


@pytest.fixture
def dispatch(stock, monkeypatch):
    """Issue a real one-rank receipt against the in-memory stock files and their signatures."""
    worker = stock.worker
    template = example(world=1)
    ids = iter(f"{i:032x}" for i in range(1, 40))
    monkeypatch.setattr(store_fsdp, "_assert_artifact_runnable", lambda args, kwargs: None)
    monkeypatch.setattr(store_fsdp, "_assert_comfy_managed_supported", lambda *a: None)
    monkeypatch.setattr(accuracy_waiver, "bind_model", lambda *a, **kw: None)
    monkeypatch.setattr(gate_ledger, "comfy_commit", lambda: "a" * 12)
    stock.artifacts = [model_store.request_artifact_identity(s["unet_name"], s["loras"]) for s in stock.specs]
    worker._setup_key = worker_env._setup_key({
        "setup_generation": 3, "rank": 0, "world": 1, "topology": worker.topology,
        "master_addr": "192.0.2.1", "master_port": 29500, "comfy_dir": "synthetic"}, {})
    worker._active_worker_args = deepcopy(template.context["active_context"]["worker_args"])
    worker._dual_bake = dual_bake_use.Pending(lock=nullcontext(), clock=lambda: 1.0, nonce=lambda: next(ids))
    stock.bake = True

    def issue():
        data = json.loads(template.core)
        data.update(render_id=next(ids), specs=stock.specs, artifact_sets=stock.artifacts)
        data["gate_token"][:3] = [
            dual_combo_key(*stock.specs), dual_artifact_signature(stock.artifacts).current,
            stock.artifacts[0]["comfy"]]
        core = dual_bake_binding.canonical(data)
        row = dual_bake_use.prequote(worker, core)
        assert row is not None
        request = deepcopy(template.request)
        del request["_dgxm_dual_bake_candidate"]
        request.update(model=deepcopy(stock.specs[0]), uncond_model=deepcopy(stock.specs[1]),
                       _dgxm_artifact_sets=deepcopy(stock.artifacts), _dgxm_render_id=data["render_id"])
        request[dual_bake_binding.BINDING] = dual_bake_binding.seal(core, rank_receipts=[row])
        return request

    return issue


def _load_pair(stock, request, *, on_use=None):
    transitions = []
    with dual_bake_use.sample(stock.worker, request, deepcopy(stock.artifacts), dispatch=True) as use:
        if on_use is not None:
            on_use(use)
        for slot, field in (("cond", "model"), ("uncond", "uncond_model")):
            with use.slot_load(slot):
                spec = request[field]
                _, transition = store_fsdp.ensure(
                    stock.worker, spec["unet_name"], spec["options"], spec["loras"], slot=slot,
                    on_base_loaded=None, rescue_consent=None, sample_request=request)
                transitions.append(transition)
    return transitions


def _load(stock, scope, index):
    slot = ("cond", "uncond")[index]
    spec = stock.specs[index]
    with scope.ensure(slot):
        result = stock.store.ensure(spec["unet_name"], spec["options"], spec["loras"], slot=slot)
    scope.check()
    return result[1]


def _both(stock, pair):
    assert pair is not None
    with stock.api.use(stock.worker, pair) as scope:
        return [_load(stock, scope, i) for i in (0, 1)]


def test_local_digest_binds_the_opaque_core_nonce_files_and_resident_generation(stock, files):
    receipt = {"rank": 0, "world": 1, "render_id": "a" * 32, "setup_generation": 3,
               "slots": ["cond", "uncond"], "placement": "both", "backend": "pread", "nonce": "1" * 32}

    def digest(pair, core='{"version":1}', nonce="1" * 32):
        assert pair is not None
        value = stock.api.local_identity(pair, core=core, receipt={**receipt, "nonce": nonce})
        assert len(value) == 64 and bytes.fromhex(value).hex() == value
        return value

    pair = stock.capture()
    cold = digest(pair)
    assert digest(stock.capture()) == cold
    assert digest(pair, nonce="2" * 32) != cold
    assert digest(pair, core='{"version":2}') != cold
    files.names[Y].st_ino += 1
    other = stock.capture()
    assert digest(other) != cold and digest(pair) == cold
    _both(stock, other)
    warm = digest(stock.capture())
    assert warm != digest(other)
    stock.store._drop("cond")
    stock.store.ensure(A, {}, stock.specs[0]["loras"])
    assert digest(stock.capture()) != warm


def test_stock_loads_retain_only_the_checkpoint_aliases_through_reuse_and_deferred_reads(stock, files):
    cold = stock.capture()
    assert not files.fds
    assert _both(stock, cold) == ["load", "load"]
    assert stock.loaded == [A, X, B, Y, Y]
    assert len(files.aliases) == len(files.fds) == 2
    with pytest.raises(ArtifactBindingError):
        stock.api.check(stock.worker, cold)
    warm = stock.capture()
    assert _both(stock, warm) == ["reuse", "reuse"]
    assert stock.loaded == [A, X, B, Y, Y]
    for held in (stock.store.current, stock.store.uncond):
        assert held.fsdp_checkpoint_pin is None and held.opened_proof is not None
        loader, args = held.base_patcher.cached_patcher_init
        loader(*args)
    assert stock.loaded[-2:] == [A, B]
    stock.store._drop("cond")
    assert len(files.aliases) == len(files.fds) == 1
    with pytest.raises(ArtifactBindingError):
        stock.api.check(stock.worker, warm)
    stock.store._drop("uncond")
    assert not files.fds and not files.aliases


@pytest.mark.parametrize("bad", ["mmap", "aimdo", "unmarked", "slab", "fsdp", "unsupported"])
def test_unproved_backend_or_route_cannot_discount_the_quote(stock, files, bad):
    if bad == "mmap":
        pread_backend._disable_pread_backend()
    elif bad == "aimdo":
        sys.modules["comfy"].memory_management.aimdo_enabled = True
    elif bad == "unmarked":
        sys.modules["safetensors"].safe_open = lambda *args, **kwargs: None
    elif bad == "slab":
        stock.store.slab_weights = True
    elif bad == "fsdp":
        stock.worker.topology["fsdp"] = True
    else:
        files.names["other.pt"] = deepcopy(files.names[Y])
        stock.specs[1]["loras"][0]["name"] = "other.pt"
        stock.artifacts[1]["artifacts"][1]["name"] = "other.pt"
    assert stock.capture() is None
    assert not stock.loaded


@pytest.mark.parametrize("name", [A, X, B, Y])
@pytest.mark.parametrize("field", ["st_dev", "st_ino", "st_ctime_ns"])
def test_same_sample_and_mtime_cannot_replace_a_local_open_at_use(stock, files, name, field):
    pair = stock.capture()
    assert pair is not None
    setattr(files.names[name], field, 500)
    with pytest.raises(ArtifactBindingError):
        _both(stock, pair)
    assert not stock.loaded and not stock.written and not files.fds


def test_backend_lost_after_quote_is_not_a_classic_retry(stock):
    pair = stock.capture()
    assert pair is not None
    pread_backend._disable_pread_backend()
    with pytest.raises(ArtifactBindingError):
        _both(stock, pair)
    assert not stock.loaded


def test_a_copied_backend_marker_cannot_prove_a_loader(stock):
    pair = stock.capture()
    assert pair is not None
    current = sys.modules["safetensors"].safe_open

    def replacement(*args, **kwargs):
        pytest.fail("a foreign backend was called")

    vars(replacement).update(vars(current))
    sys.modules["safetensors"].safe_open = replacement
    with pytest.raises(ArtifactBindingError):
        _both(stock, pair)
    assert not stock.loaded


@pytest.mark.parametrize("name", [A, X])
def test_a_different_inode_at_the_actual_open_cannot_reach_comfy(stock, files, name):
    original = files.alias
    injected = []

    def alias(fd, suffix):
        path, node = files.fds[fd]
        if path == name:
            injected.append(path)
            files.fds[fd] = (path, SimpleNamespace(**{**vars(node), "st_ino": 998}))
        return original(fd, suffix)

    pair = stock.capture()
    assert pair is not None
    files.alias = alias
    with pytest.raises(ArtifactBindingError):
        _both(stock, pair)
    assert injected == [name] and name not in stock.loaded and not stock.written


def test_deferred_factory_must_check_the_pin_before_loading_again(stock, files):
    _both(stock, stock.capture())
    loader, args = stock.store.current.base_patcher.cached_patcher_init
    files.names[A].st_ctime_ns += 1
    with pytest.raises(ArtifactBindingError):
        loader(*args)
    assert stock.loaded == [A, X, B, Y, Y]


def test_a_resident_cannot_get_an_open_proof_from_its_old_stat_keys(stock):
    _both(stock, stock.capture())
    held = stock.store.current
    assert len(held.artifact_stat_keys) == 2
    held.opened_proof = None
    assert stock.capture() is None
    assert held.opened_proof is None


def test_reloading_identical_files_revokes_the_earlier_resident_generation(stock):
    _both(stock, stock.capture())
    pair = stock.capture()
    assert pair is not None
    stock.store._drop("cond")
    stock.store.ensure(A, {}, stock.specs[0]["loras"])
    assert stock.capture() is not None
    with pytest.raises(ArtifactBindingError):
        stock.api.check(stock.worker, pair)


def test_rounded_store_keys_cannot_make_two_exact_strengths_interchangeable(stock):
    _both(stock, stock.capture())
    pair = stock.capture()
    assert pair is not None
    stack = stock.specs[0]["loras"]
    stack[0]["strength"] += 0.0000001
    assert model_store.lora_signature(stack) == stock.store.current.lora_sig
    with pytest.raises(ArtifactBindingError):
        _both(stock, pair)
    assert stock.loaded == [A, X, B, Y, Y]


@pytest.mark.parametrize("fault", ["skip", "reverse", "substitute", "bare", "duplicate"])
def test_a_window_allows_only_its_requested_slot_and_projection(stock, fault):
    pair = stock.capture()
    assert pair is not None
    with pytest.raises(ArtifactBindingError), stock.api.use(stock.worker, pair) as scope:
        if fault == "reverse":
            _load(stock, scope, 1)
        elif fault == "duplicate":
            _load(stock, scope, 0)
            _load(stock, scope, 0)
        else:
            with scope.ensure("cond"):
                if fault == "substitute":
                    stock.store.ensure(B, {}, stock.specs[1]["loras"], slot="uncond")
                elif fault == "bare":
                    stock.store.ensure(A, {}, None)
    assert stock.loaded == ([A, X] if fault == "duplicate" else [])


def test_second_slot_checks_the_first_again_after_a_successful_adoption(stock, files):
    pair = stock.capture()
    assert pair is not None
    with pytest.raises(ArtifactBindingError), stock.api.use(stock.worker, pair) as scope:
        assert _load(stock, scope, 0) == "load"
        files.names[X].st_ctime_ns += 1
        _load(stock, scope, 1)
    assert stock.loaded == [A, X]


@pytest.mark.parametrize("change", [A, X])
def test_the_nested_bare_load_and_the_following_stack_are_checked_before_bake(stock, files, dispatch, change):
    def mutate(name):
        assert stock.api.current().bare is (name == A)
        assert in_place_fallback.permitted()
        if name == change:
            files.names[change].st_ctime_ns += 1

    stock.mutate = mutate
    with pytest.raises(ArtifactBindingError):
        _load_pair(stock, dispatch())
    assert stock.loaded == ([A] if change == A else [A, X])
    assert not stock.written and not in_place_fallback.permitted()
    assert stock.store.current is None and not files.fds


def test_a_standalone_pair_can_load_without_receiving_discounted_write_authority(stock):
    stock.bake = True
    assert _both(stock, stock.capture()) == ["load", "load"]
    assert stock.loaded == [A, X, B, Y, Y]
    assert not stock.written and not in_place_fallback.permitted()


def test_confirmed_bare_load_may_bake_once_without_a_second_checkpoint_read(stock, dispatch):
    assert _load_pair(stock, dispatch()) == ["hot-swap", "hot-swap"]
    assert stock.loaded == [A, X, B, Y, Y]
    assert stock.written == ["w", "w"]
    assert stock.store.current.baked_in_place and stock.store.uncond.baked_in_place
    assert _load_pair(stock, dispatch()) == ["reuse", "reuse"]
    assert stock.loaded == [A, X, B, Y, Y]
    assert stock.written == ["w", "w"] and not in_place_fallback.permitted()


def test_an_eager_bare_base_and_a_classic_stack_change_keep_only_proved_lineage(stock):
    stock.store.ensure(A, {}, None)
    assert stock.loaded == [A]
    assert _both(stock, stock.capture()) == ["hot-swap", "load"]
    assert stock.loaded == [A, X, B, Y, Y]
    assert _both(stock, stock.capture()) == ["reuse", "reuse"]


def test_a_cancelled_stack_read_does_not_leave_authority_or_an_alias(stock, files):
    class Cancelled(BaseException):
        pass

    def cancel(name):
        if name == X:
            raise Cancelled

    stock.mutate = cancel
    with pytest.raises(Cancelled):
        _both(stock, stock.capture())
    assert stock.loaded == [A, X]
    assert not files.aliases and not files.fds and not in_place_fallback.permitted()
    assert stock.store.current is None and not slab_lifetime.cleanup_pending()


def test_unlink_failure_keeps_the_exact_descriptor_until_explicit_cleanup(stock, files):
    _both(stock, stock.capture())
    before = files.aliases.copy()
    files.unlink_error = True
    with pytest.raises((OSError, RuntimeError)):
        stock.store._drop("cond")
    assert files.aliases == before and set(files.fds) == set(before.values())
    assert slab_lifetime.cleanup_pending()
    files.unlink_error = False
    stock.store.release_retained_cleanup()
    assert not slab_lifetime.cleanup_pending()
    assert [files.consume(path) for path in files.aliases] == [B]
