"""Compare the store's base and deferred stock reader with a proposed load.

The I/O thread cannot borrow a file descriptor from a slot the GPU thread
can close. Verify independent opens and the alias metadata, then check that
the same readers still own the two slots after all the prices are known.
"""
from __future__ import annotations

import stat
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any

from .. import gate_artifacts
from ..mesh_safety import ArtifactBindingError
from . import in_place_fallback, store_identity


class ReaderArtifactBindingError(ArtifactBindingError):
    """The store changed after this price started observing its readers."""


_Checks = list[Callable[[], None]]
_Take = Callable[[], _Checks | None]
_pending: ContextVar[_Take | None] = ContextVar("quote_confirmation", default=None)


def take_confirmation() -> _Checks | None:
    take = _pending.get()
    return take() if take is not None else None


@contextmanager
def final_confirmation(quote: Callable) -> Iterator[tuple[Callable, Callable[[], None]]]:
    """Keep the two-argument price callback local to this synchronous I/O job.

    The scheduler asks for the rank role after pricing. A sealed quote checks
    the files again during measurement. Confirm the store after those calls,
    before a price or a completed measurement can escape.
    """
    checks: _Checks = []

    def price(worker: Any, question: Any) -> dict:
        token: Token[_Take | None] | None = None

        def take() -> _Checks | None:
            # Claim once, before any reads. Nested direct prices check inline.
            nonlocal token
            if token is None:
                return None
            try:
                _pending.reset(token)
            except ValueError:  # A copied context cannot claim the original call.
                return None
            token = None
            return checks

        token = _pending.set(take)
        try:
            return quote(worker, question)
        finally:
            if token is not None:
                _pending.reset(token)
                token = None

    def confirm() -> None:
        if checks:
            check = checks.pop()
            check()

    try:
        yield price, confirm
    finally:
        checks.clear()


def _held_base(stored: Any, spec: dict, unet_name: str, path: str) -> tuple[bool, bool]:
    """``(held, set_aside)``: the slot holds this spec's base for a swap, or ``ensure`` will set it aside.

    The comparison is the store's own (``in_place_fallback.holds_base``): the
    key is built as ``ModelStore.ensure`` builds it, from the file name and
    the loader options together, so a request that changes an option on a
    held file is read as the fresh load the store makes of it. Options the
    store's builder cannot take give no key, which reads as not held. A slot
    with this key whose checkpoint file has changed on disk is one ``ensure``
    sets aside: no swap is made on it and no in-place bake is offered.
    """
    from .model_store import ModelStore

    try:
        base_key = ModelStore.make_keys(unet_name, spec.get("options"), None, "")[0]
    except Exception:
        return False, False
    if not in_place_fallback.holds_base(stored, base_key):
        return False, False
    moved = in_place_fallback.checkpoint_moved(stored, path)
    return not moved, moved


def _resident(store: Any, slot: str) -> Any:
    return getattr(store, "current" if slot == "cond" else "uncond", None)


def _tracked(held: Any) -> bool:
    return (getattr(held, "stock_pin", None) is not None or getattr(held, "opened_proof", None) is not None
            or isinstance(getattr(getattr(held, "base_patcher", None), "backup", None), dict))


def _entries(mapping: Any) -> tuple:
    """Remember coverage and replacements without retaining tensors or patches."""
    if mapping is None:
        return (id(mapping),)
    if not isinstance(mapping, dict):
        raise ReaderArtifactBindingError("invalid stock coverage during the capacity quote")
    try:
        entries = tuple((key, id(value)) for key, value in dict.items(mapping))
    except RuntimeError as exc:  # The GPU thread changed the dictionary while it was read.
        raise ReaderArtifactBindingError("stock coverage changed during the capacity quote") from exc
    if any(type(key) is not str or not key for key, _ in entries):
        raise ReaderArtifactBindingError("invalid stock weight key during the capacity quote")
    return id(mapping), entries


def _owner(value: Any) -> Any:
    # The quote must not keep a dropped model or patcher alive through a load.
    try:
        return weakref.ref(value)
    except TypeError:
        return None


class _Slot:
    def __init__(self, held: Any) -> None:
        self.owner = _owner(held)
        self.pin = getattr(held, "stock_pin", None)
        self.proof = getattr(held, "opened_proof", None)
        self.state = self._state(held)
        self.coverage = self._coverage(held)

    @staticmethod
    def _coverage(held: Any) -> tuple:
        # A bake can clear the shared backup before it marks the base baked.
        base = getattr(held, "base_patcher", None)
        active = getattr(held, "active_patcher", None)
        return (_entries(getattr(base, "backup", None)), id(getattr(active, "backup", None)),
                _entries(getattr(active, "patches", None)))

    def _state(self, held: Any) -> tuple:
        base = getattr(held, "base_patcher", None)
        model = getattr(base, "model", None)
        return (id(held), id(getattr(held, "active_patcher", None)), id(base), id(model),
                getattr(model, "model_lowvram", False), getattr(model, "model_loaded_weight_memory", 0),
                getattr(held, "base_baked", False), getattr(held, "baked_in_place", False),
                getattr(held, "request_key", None), getattr(held, "resident_bytes", None),
                *(getattr(self.pin, field, None) for field in
                  ("backend", "source", "alias", "fd", "loaded", "uncertain", "revoked")))

    def unchanged(self, held: Any) -> bool:
        return ((self.owner is None or self.owner() is held)
                and self.pin is getattr(held, "stock_pin", None)
                and self.proof is getattr(held, "opened_proof", None)
                and self.state == self._state(held) and self.coverage == self._coverage(held))

    def evidence(self, store: Any, slot: str, spec: dict) -> tuple | None:
        """The same eligibility as stock_open.requires_fresh without using the live fd."""
        from . import dual_open, model_store, stock_open

        held = _resident(store, slot)
        pin, proof = self.pin, self.proof
        try:
            if (not isinstance(pin, dual_open.Pin) or not isinstance(proof, dual_open.Lineage)
                    or proof.slot != slot or not self.unchanged(held) or not pin.owns(held, proof)
                    or pin.revoked or pin.uncertain or not pin.loaded or type(pin.fd) is not int or pin.fd < 0
                    or not proof.sources or pin.source != proof.sources[0] or pin.backend != proof.backend):
                return None
            alias = pin.alias
            if alias is None:
                return None
            base_identity = store_identity.base_artifact_identity(held.artifact_identity)
            del held  # Independent opens can outlive the model.
            name, stack = spec["unet_name"], spec.get("loras")
            identity = model_store.request_artifact_identity(name, stack)
            if store_identity.base_artifact_identity(identity) != base_identity:
                return None
            facts = stock_open._ordinary(store, name, spec.get("options"), stack, identity)
            if facts is None or facts[0] != pin.backend or facts[2][0] != pin.source:
                return None
            # A changed stack may use the old base only if the outgoing files
            # still match. close_pin revokes and unlinks before releasing the fd.
            dual_open.verify_sources(proof.sources)
            value = dual_open._files.stat(alias)
            if (not stat.S_ISREG(value.st_mode)
                    or gate_artifacts._artifact_stat_key(pin.source.path, value) != pin.source.key
                    or dual_open._backend() != pin.backend):
                return None
            held = _resident(store, slot)
            if (not self.unchanged(held) or not pin.owns(held, proof)
                    or base_identity != store_identity.base_artifact_identity(held.artifact_identity)):
                return None
            return facts
        except ReaderArtifactBindingError:
            raise
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            return None


class Readers:
    """One bounded observation, from resident accounting through the last slot."""

    def __init__(self, store: Any) -> None:
        self.store_id = id(store)
        self.owner = _owner(store)
        residents = {slot: _resident(store, slot) for slot in ("cond", "uncond")}
        self.slots = ({slot: _Slot(held) for slot, held in residents.items()}
                      if any(map(_tracked, residents.values())) else {})
        self.checked: list[tuple[str, dict, tuple]] = []

    def reacquire(self, store: Any, slot: str) -> Any:
        """Only the observed resident can supply facts after an independent read."""
        held = _resident(store, slot)
        reader = self.slots.get(slot)
        if reader is None:
            if _tracked(held):
                raise ReaderArtifactBindingError("stock reader appeared during the capacity quote")
        elif (id(store) != self.store_id or (self.owner is not None and self.owner() is not store)
              or not reader.unchanged(held)):
            raise ReaderArtifactBindingError("resident changed during the stock capacity quote")
        return held

    @contextmanager
    def file_reader(self, store: Any, slot: str) -> Iterator[Any]:
        """Do not extend the slot's lifetime across signature, header or alias I/O."""
        reader = self.slots.get(slot)
        owner = reader.owner if reader is not None else None
        if owner is None:
            # Empty, untracked or a stand-in without weak reference support.
            yield self.reacquire(store, slot)
            return
        try:
            yield weakref.proxy(self.reacquire(store, slot))
        except ReferenceError as exc:
            if owner() is not None:
                raise
            raise ReaderArtifactBindingError("resident released during a stock file check") from exc

    def requires_fresh(self, store: Any, slot: str, spec: dict) -> bool:
        reader = self.slots.get(slot)
        if reader is None or (reader.pin is None and reader.proof is None):
            return False
        facts = reader.evidence(store, slot, spec)
        if facts is None:
            return True
        self.checked.append((slot, spec, facts))
        return False

    def finish(self, worker: Any, backups: dict[str, int], measure: Callable[..., int],
               checks: _Checks | None) -> None:
        """Defer only to the enclosing quote, or check immediately for a standalone price."""
        def check() -> None:
            self.confirm(worker, backups=backups, measure=measure)

        if checks is None:
            check()
        elif checks:
            raise ReaderArtifactBindingError("more than one store snapshot for the same capacity quote")
        else:
            checks.append(check)

    def confirm(self, worker: Any, *, backups: dict[str, int] | None = None,
                measure: Callable[..., int] | None = None) -> None:
        # A stale initial reader gets a fresh price. A change after taking
        # credit invalidates the whole answer, including earlier drop facts.
        store = getattr(worker, "store", self.owner() if self.owner is not None else None)
        if self.slots and (id(store) != self.store_id or (self.owner is not None and self.owner() is not store)):
            raise ReaderArtifactBindingError("store changed during the stock capacity quote")
        for slot, spec, facts in self.checked:
            if self.slots[slot].evidence(store, slot, spec) != facts:
                raise ReaderArtifactBindingError("stock reader evidence changed during the capacity quote")
        if measure is not None:
            # Count again after file checks. The same entry may now hold
            # fewer bytes. Finish all callbacks before comparing both owners.
            for slot, charge in (backups or {}).items():
                if charge and charge != measure(worker, store, _resident(store, slot), slot):
                    raise ReaderArtifactBindingError("stock backup changed during the capacity quote")
        store = getattr(worker, "store", store)
        if not self.slots:
            if any(_tracked(_resident(store, slot)) for slot in ("cond", "uncond")):
                raise ReaderArtifactBindingError("stock reader appeared during the capacity quote")
        elif id(store) != self.store_id or not all(
                reader.unchanged(_resident(store, slot)) for slot, reader in self.slots.items()):
            raise ReaderArtifactBindingError("resident changed during the stock capacity quote")
