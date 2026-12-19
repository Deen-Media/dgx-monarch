"""Rank-local evidence for two stock model loads. No descriptor crosses the wire."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import stat
import sys
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from typing import Any

from .. import gate_artifacts, gate_ledger, refusal
from ..error_utils import raise_with_distinct_cause, reconcile_error
from ..mesh_safety import ArtifactBindingError
from . import dual_reader, pread_backend, slab_lifetime
from .stock_pin import _NativeFiles, bind_factories, close_pin, compatible_projection

_SLOTS = ("cond", "uncond")
_SUFFIXES = (".safetensors", ".sft")


def _require(condition: bool) -> None:
    if not condition:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "stock model load no longer matches the checked pair." + refusal.BINDING_ALTERNATIVE))


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class Source:
    kind: str
    name: str
    path: str
    signature: str
    key: tuple

    def verify(self, fd: int, alias: str | None = None) -> None:
        from .model_store import resolve_model_path

        _require(resolve_model_path(self.kind, self.name) == self.path)
        values = [_files.fstat(fd), _files.stat(self.path)]
        if alias is not None:
            values.append(_files.stat(alias))
        for value in values:
            _require(stat.S_ISREG(value.st_mode)
                     and gate_artifacts._artifact_stat_key(self.path, value) == self.key)


@dataclass(frozen=True, slots=True)
class Lineage:
    """An adoption records actual load evidence. It never grants a bake."""

    slot: str
    spec: str
    sources: tuple[Source, ...]
    backend: str
    generation: str


@dataclass(frozen=True, slots=True)
class _Slot:
    spec: str
    sources: tuple[Source, ...]
    resident: Lineage | None


@dataclass(frozen=True, slots=True)
class CheckedPair:
    rank: int
    world: int
    setup: int
    backend: str
    commit: str
    slots: tuple[_Slot, ...]


def _backend() -> str | None:
    import comfy.memory_management as memory

    if getattr(memory, "aimdo_enabled", None) is not False:
        return None
    return pread_backend.generation()


def _supported(worker: Any) -> bool:
    store = worker.store
    return (sys.platform == "linux" and worker.topology.get("fsdp") is False
            and type(worker.topology.get("cfg")) is int and worker.topology["cfg"] == 1
            and store.slab_weights is False and store.lora_low_rss is False
            and type(worker.rank) is int and type(worker.world) is int
            and 0 <= worker.rank < worker.world
            and type(worker._setup_generation) is int and worker._setup_generation > 0
            and not getattr(worker, "_setup_cleanup_failed", False))


def _load_spec(spec: dict) -> str:
    # Sampling settings stay in the core. Compare exactly the fields ModelStore receives.
    return _canonical([spec["unet_name"], spec["options"], spec["loras"]])


def _sources(spec: dict, artifacts: dict, commit: str) -> tuple[Source, ...] | None:
    from .model_store import resolve_model_path

    entries = [("diffusion_models", spec["unet_name"])]
    entries.extend(("loras", entry["name"]) for entry in spec.get("loras") or ())
    _require(artifacts["comfy"] == commit and len(artifacts["artifacts"]) == len(entries))
    result = []
    for (kind, name), item in zip(entries, artifacts["artifacts"], strict=True):
        _require(item["kind"] == kind and item["name"] == name)
        path = resolve_model_path(kind, name)
        if not path.lower().endswith(_SUFFIXES):
            return None
        signature, key = gate_artifacts.capture_signature(path)
        if key is None:
            return None
        _require(item["signature"] == signature)
        result.append(Source(kind, name, path, signature, key))
    digest = gate_ledger.artifact_set_signature(source.signature for source in result)
    _require(artifacts["digest"] == digest.current)
    return tuple(result)


def capture(worker: Any, *, specs: list[dict], artifact_sets: list[dict]) -> CheckedPair | None:
    """Snapshot checked signatures and resident generations before optional pricing."""
    _require(len(specs) == len(artifact_sets) == 2)
    if (not _supported(worker) or worker.store._drop_failed or slab_lifetime.cleanup_pending()
            or not getattr(_files, "available", True)):
        return None
    backend = _backend()
    if backend is None or not dual_reader.available(worker.store, backend):
        return None
    readers = dual_reader.Readers(worker.store, backend)
    commit = gate_ledger.comfy_commit()
    if not commit or commit == "unknown":
        return None
    slots = []
    start = (worker.rank, worker.world, worker._setup_generation)
    try:
        for published, spec, artifacts in zip(readers.slots, specs, artifact_sets, strict=True):
            sources = _sources(spec, artifacts, commit)
            if sources is None:
                return None
            resident = published.proof if published is not None else None
            if resident is not None and resident.sources[0].name == sources[0].name:
                if not compatible_projection(resident.spec, _load_spec(spec)):
                    return None
                _require(resident.sources[0] == sources[0])
                if resident.spec == _load_spec(spec):
                    _require(resident.sources == sources)
            slots.append(_Slot(_load_spec(spec), sources, resident))
    except OSError:
        return None
    pair = CheckedPair(*start, backend, commit, tuple(slots))
    _check(worker, pair, readers)
    return pair


def local_identity(pair: CheckedPair, *, core: str, receipt: dict) -> str:
    """Bind the canonical core and unsigned receipt to local facts only."""
    _require("local_identity" not in receipt and type(core) is str)
    payload = _canonical([core, receipt, asdict(pair)])
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def verify_sources(sources: tuple[Source, ...], *, alias: str | None = None) -> None:
    dual_reader.verify(sources, _files, alias)


def check(worker: Any, pair: CheckedPair) -> None:
    """An observer never borrows the load owner's descriptor, even in a copied context."""
    _check(worker, pair, dual_reader.Readers(worker.store, pair.backend))


def _check(worker: Any, pair: CheckedPair, readers: dual_reader.Readers, *, owner: Scope | None = None) -> None:
    setup = (pair.rank, pair.world, pair.setup)
    _require(_supported(worker) and pair.backend == _backend()
             and (worker.rank, worker.world, worker._setup_generation) == setup
             and gate_ledger.comfy_commit() == pair.commit)
    for item, published in zip(pair.slots, readers.slots, strict=True):
        resident = item.resident
        _require(resident is (published.proof if published is not None else None))
        if resident is None or published is None:
            verify_sources(item.sources)
            continue
        _require(isinstance(resident, Lineage) and isinstance(published.pin(), Pin))
        # Observe the outgoing alias against its own source, even on a change of base.
        alias = published.alias if owner is None else None
        if resident.sources[0] == item.sources[0]:
            verify_sources(item.sources, alias=alias)
            if resident.sources[1:] != item.sources[1:]:
                verify_sources(resident.sources[1:])
        else:
            verify_sources(item.sources)
            verify_sources(resident.sources, alias=alias)
        if owner is not None:
            _require(owner.valid and owner is current() and owner.worker is worker and owner.active == readers.active)
            readers.confirm(worker.store)
            pin = published.pin()
            if pin is None:
                raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "the stock reader was released." + refusal.BINDING_ALTERNATIVE))
            pin.verify()
    _require(pair.backend == _backend() and _supported(worker)
             and (worker.rank, worker.world, worker._setup_generation) == setup)
    if owner is None:
        _require(not slab_lifetime.cleanup_pending())
    readers.confirm(worker.store)


_files: Any = _NativeFiles()


class Pin:
    """The caller takes provisional ownership before opening or publishing an alias."""

    def __init__(self, source: Source, backend: str) -> None:
        self.source = source
        self.backend = backend
        self.fd = -1
        self.alias: str | None = None
        self.files = getattr(_files, "for_pin", lambda: _files)()
        self._held: dual_reader.Publication | None = None
        self._base: Any = None
        self._started = False
        self.uncertain = False
        self.loaded = False
        self.revoked = False

    def owns(self, held: Any, proof: Lineage) -> bool:
        state = self._held
        return state is not None and state.owns(held, self, proof)

    def acquire(self, handoff: list[Any]) -> None:
        _require(not self._started and not self.uncertain)
        self._started = True
        handoff.append(self)
        try:
            self.fd = self.files.open(self.source.path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
            self.source.verify(self.fd)
            suffix = os.path.splitext(self.source.path)[1].lower()
            _require(suffix in _SUFFIXES)
            self.alias = self.files.alias(self.fd, suffix)
            self.verify()
        except OSError as exc:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "cannot pin the checked model file." + refusal.BINDING_ALTERNATIVE)) from exc

    def verify(self) -> None:
        _require(self.fd >= 0 and self.alias is not None and not self.uncertain and self.backend == _backend())
        try:
            self.source.verify(self.fd, self.alias)
        except OSError as exc:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "checked model pin became unavailable." + refusal.BINDING_ALTERNATIVE)) from exc

    def read(self, loader: Any, *args: Any, **kwargs: Any) -> Any:
        from . import stock_open

        self.verify()
        path = self.alias
        if path is None:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "stock model alias is no longer owned." + refusal.BINDING_ALTERNATIVE))
        with pread_backend.observed(path, self.backend):
            stock_open.guard()
            result = loader(path, *args, **kwargs)
        self.verify()
        stock_open.guard()
        self.loaded = True
        return result

    def load_base(self, loader: Any, model_options: dict, **kwargs: Any) -> Any:
        """A deferred Comfy clone has to repeat the same checked open."""
        previous = self._held
        self.check_factory(previous)
        base = self.read(loader, model_options=model_options, **kwargs)
        self.check_factory(previous)
        factory, args = base.cached_patcher_init
        _require(factory is loader and args[0] == self.alias and args[1] is model_options)
        base.cached_patcher_init = (self.reopen, (loader, model_options, previous))
        if self._base is None:
            self._base = weakref.ref(base)
        return base

    def reopen(self, loader: Any, options: dict, generation: Any, **kwargs: Any) -> Any:
        _require(generation is self._held)
        return self.load_base(loader, options, **kwargs)

    def check_factory(self, previous: Any) -> None:
        _require(not self.revoked and self._held is previous)
        if previous:
            held = previous.resident()
            _require(held is not None and held.stock_pin is self and self.owns(held, held.opened_proof))
            verify_sources(previous.proof.sources[1:])

    def close(self) -> None:
        close_pin(self)


class Build:
    """One ordered set of actual reads. An abandoned stack build cannot be adopted."""

    def __init__(self, slot: str, spec: str, sources: tuple[Source, ...], pin: Pin):
        _require(slot in _SLOTS and pin.source == sources[0] and pin.loaded)
        pin.verify()
        self.slot = slot
        self.spec = spec
        self.sources = sources
        self.pin = pin
        self.next_index = 1
        self.finished = False

    def stack_file(self, name: str, loader: Any) -> Any:
        _require(not self.finished and self.next_index < len(self.sources))
        source = self.sources[self.next_index]
        _require(source.name == name and source.kind == "loras")
        child = Pin(source, self.pin.backend)
        error = None
        before = slab_lifetime.prepublish_resource(child)
        try:
            child.acquire([])
            result = child.read(loader, safe_load=True)
        except BaseException as exc:
            error = exc
            raise
        finally:
            try:
                child.close()
                slab_lifetime.confirm_prepublished_resource(child, before)
            except BaseException as cleanup:
                strongest, cause = reconcile_error(error, cleanup, "stack pin cleanup failed")
                raise_with_distinct_cause(strongest, cause)
        self.next_index += 1
        return result

    def publish(self, held: Any) -> Lineage:
        _require(not self.finished and self.next_index == len(self.sources)
                 and held.stock_pin is self.pin and held.fsdp_checkpoint_pin is None
                 and self.pin._base is not None and self.pin._base() is held.base_patcher)
        self.pin.verify()
        proof = Lineage(self.slot, self.spec, self.sources, self.pin.backend, secrets.token_hex(16))
        self.finished = True
        self.pin._held = dual_reader.Publication.bind(held, self.pin, proof)
        bind_factories(self.pin, held)
        held.opened_proof = proof
        return proof


class Scope:
    """Only a store-confirmed transition can advance a live slot."""

    def __init__(self, worker: Any, pair: CheckedPair):
        self.worker = worker
        self.managed = hasattr(worker, "_dual_bake")
        self.pair = pair
        self.index = 0
        self.active: str | None = None
        self.complete = False
        self.bare = False
        self.valid = True
        self.guard: Any = None
        self.projection: list[Any] | None = None

    def check(self, *, effect: bool = False) -> None:
        from . import stock_open

        _require(self.valid and _scope.get() is self)
        if self.projection is not None:
            expected = self._bare_spec() if self.bare else self.pair.slots[self.index].spec
            _require(expected == _canonical(self.projection))
        readers = dual_reader.Readers(self.worker.store, self.pair.backend, self.active)
        _check(self.worker, self.pair, readers, owner=self)
        stock_open.check_guard(self, effect=effect)
        readers.confirm(self.worker.store)

    @contextmanager
    def ensure(self, slot: str) -> Iterator[None]:
        _require(self.active is None and self.index < 2 and slot == _SLOTS[self.index])
        self.check()
        self.complete = False
        self.active = slot
        try:
            yield
            _require(self.complete)
            _require(not self.worker.store._drop_failed and not slab_lifetime.cleanup_pending())
            self.check()
            self.index += 1
        except BaseException:
            self.valid = False
            raise
        finally:
            self.projection = None
            self.active = None

    def match(self, store: Any, slot: str, name: str, options: dict | None, stack: list | None) -> _Slot:
        _require(store is self.worker.store and self.active == slot and not self.complete)
        self.check()
        expected = self.pair.slots[self.index]
        if self.bare:
            expected = replace(expected, sources=expected.sources[:1], spec=self._bare_spec())
        projection = [name, options, [] if stack is None else stack]
        _require(expected.spec == _canonical(projection))
        self.projection = projection
        return expected

    def _bare_spec(self) -> str:
        name, options, _ = json.loads(self.pair.slots[self.index].spec)
        return _canonical([name, options, []])

    @contextmanager
    def bare_load(self) -> Iterator[None]:
        """Only the nested fallback call may temporarily omit the stack."""
        _require(self.active is not None and not self.bare and not self.complete)
        self.check()
        _require(self.pair.slots[self.index].resident is None)
        projection, self.projection = self.projection, None
        self.bare = True
        try:
            yield
            _require(self.pair.slots[self.index].resident is not None)
            self.check()
        finally:
            self.bare = False
            self.projection = projection

    def dropped(self, slot: str) -> None:
        _require(self.active == slot and not self.complete and self.worker.store._stored(slot) is None)
        self._advance(None)

    def _advance(self, proof: Lineage | None) -> None:
        from . import stock_open

        self.check_active()
        slots = list(self.pair.slots)
        slots[self.index] = replace(slots[self.index], resident=proof)
        updated = replace(self.pair, slots=tuple(slots))
        readers = dual_reader.Readers(self.worker.store, updated.backend, self.active)
        _check(self.worker, updated, readers, owner=self)
        self.pair = updated
        stock_open.check_guard(self, effect=True)
        readers.confirm(self.worker.store)

    def check_active(self) -> None:
        _require(self.valid and self.active is not None and _scope.get() is self and not self.complete)

    def adopted(self, slot: str, proof: Lineage, *, reuse: bool = False) -> None:
        self.check_active()
        expected = self.pair.slots[self.index]
        _require(self.active == slot == proof.slot and proof.backend == self.pair.backend
                 and proof.sources == (expected.sources[:1] if self.bare else expected.sources)
                 and proof.spec == (self._bare_spec() if self.bare else expected.spec))
        if reuse:
            _require(not self.bare and proof is expected.resident)
        else:
            _require(proof is not expected.resident)
        self._advance(proof)
        self.complete = not self.bare


_scope: ContextVar[Scope | None] = ContextVar("stock_model_opens", default=None)


def current() -> Scope | None:
    return _scope.get()


@contextmanager
def use(worker: Any, pair: CheckedPair) -> Iterator[Scope]:
    _require(current() is None and not worker.store._drop_failed and not slab_lifetime.cleanup_pending())
    scope = Scope(worker, pair)
    token = _scope.set(scope)
    try:
        scope.check()
        yield scope
        _require(scope.index == 2 and scope.active is None)
        scope.check()
    finally:
        scope.valid = False
        scope.guard = None
        _scope.reset(token)
