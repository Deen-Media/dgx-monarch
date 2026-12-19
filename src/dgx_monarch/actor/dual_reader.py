"""Short-lived checks of both stock readers without extending model ownership."""
from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .. import refusal
from ..error_utils import raise_with_distinct_cause, reconcile_error
from ..mesh_safety import ArtifactBindingError
from ..safetensors_header import open_regular_file

if TYPE_CHECKING:
    from .dual_open import Lineage, Pin, Source


def verify(sources: tuple[Source, ...], files: Any, alias: str | None) -> None:
    """Own each open only for the comparison. Never reopen the retained alias."""
    try:
        for index, source in enumerate(sources):
            error = None
            fd = open_regular_file(source.path)
            try:
                source.verify(fd, alias if index == 0 else None)
            except BaseException as exc:
                error = exc
                raise
            finally:
                try:
                    files.close(fd)
                except BaseException as cleanup:
                    strongest, cause = reconcile_error(error, cleanup, "stock observation close failed")
                    raise_with_distinct_cause(strongest, cause)
    except OSError as exc:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "checked model file is unavailable." + refusal.BINDING_ALTERNATIVE)) from exc


@dataclass(frozen=True, slots=True, eq=False)
class Publication:
    """One adoption. A different pin cannot inherit the original's proof by copying it."""

    resident: weakref.ReferenceType[Any]
    base: weakref.ReferenceType[Any]
    active: weakref.ReferenceType[Any]
    pin: weakref.ReferenceType[Pin]
    alias: str
    proof: Lineage

    @classmethod
    def bind(cls, held: Any, pin: Pin, proof: Lineage) -> Publication:
        alias = pin.alias
        if alias is None:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "stock checkpoint lost its alias before adoption." + refusal.BINDING_ALTERNATIVE))
        return cls(weakref.ref(held), weakref.ref(held.base_patcher), weakref.ref(held.active_patcher),
                   weakref.ref(pin), alias, proof)

    def owns(self, held: Any, pin: Pin, proof: Lineage) -> bool:
        if held is None:
            return False
        base, active = held.base_patcher, held.active_patcher
        return (self.resident() is held and base is not None and active is not None
                and self.base() is base and self.active() is active and self.pin() is pin
                and self.alias == pin.alias and self.proof is proof)


def available(store: Any, backend: str) -> bool:
    """An ordinary load without adoption evidence cannot opt into a receipt."""
    return all(held is None or getattr(getattr(held, "opened_proof", None), "backend", None) == backend
               for held in (store.current, store.uncond))


def _published(held: Any, slot: str, backend: str, changing: bool) -> Publication | None:
    if held is None:
        return None
    pin, proof = held.stock_pin, held.opened_proof
    publication = getattr(pin, "_held", None)
    if (not isinstance(publication, Publication) or not publication.owns(held, pin, proof)
            or proof.slot != slot or proof.backend != backend or pin.backend != backend
            or pin.source != proof.sources[0] or not pin.loaded or pin.uncertain
            or (pin.revoked and not changing)
            or held.slab is not None or held.fsdp_checkpoint_pin is not None or held.slab_auto_retry):
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "stock checkpoint adoption is no longer current." + refusal.BINDING_ALTERNATIVE))
    return publication


class Readers:
    """Observe both slots before I/O and compare their exact publications after it."""

    def __init__(self, store: Any, backend: str, active: str | None = None) -> None:
        self.store = weakref.ref(store)
        self.backend = backend
        self.active = active
        self.slots = self._state(store)
        for publication in self.slots:
            if publication is not None and getattr(publication.base(), "_dgxm_fsdp", False):
                raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "a sharded checkpoint cannot carry a stock receipt." + refusal.BINDING_ALTERNATIVE))

    def _state(self, store: Any) -> tuple[Publication | None, Publication | None]:
        failed = store._drop_failed
        if failed and (self.active is None or failed != {self.active}):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "a stock model slot is unavailable." + refusal.BINDING_ALTERNATIVE))
        return (_published(store.current, "cond", self.backend, "cond" in failed),
                _published(store.uncond, "uncond", self.backend, "uncond" in failed))

    def confirm(self, store: Any) -> None:
        # No further alias, descriptor, path resolver or loader callbacks here.
        if self.store() is not store or self.slots != self._state(store):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "stock checkpoint owners changed during verification." + refusal.BINDING_ALTERNATIVE))
