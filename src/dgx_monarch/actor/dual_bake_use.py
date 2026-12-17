"""Consume exactly one completed Worker decision in the two stock load slots."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from .. import dual_bake_binding as wire
from .. import refusal
from ..capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from ..mesh_safety import ArtifactBindingError
from . import dual_open
from .dual_bake_receipts import (
    _SLOTS,
    Pending,
    _Attempt,
    _match,
    _registered,
    _require,
    _same,
    _verify,
    invalidate,
    measurement,
    prequote,
    prequote_off_loop,
    quote_submission,
    release,
    require_quote,
)

__all__ = [
    "Pending", "invalidate", "measurement", "prequote", "prequote_off_loop", "quote_submission",
    "release", "require_active", "require_load", "require_permission", "require_quote", "sample",
]

_CANDIDATE = "_dgxm_dual_bake_candidate"


def _requested(request: dict) -> bool:
    """Keep the historical single-model permission and unpriced loads separate."""
    _require(_CANDIDATE not in request)
    if wire.BINDING not in request:
        _require(request.get("uncond_model") is None or IN_PLACE_BAKE_PROVEN not in request)
        return False
    _require(type(request[wire.BINDING]) is str and request.get(IN_PLACE_BAKE_PROVEN) is True
             and "_dgxm_fleet_job" not in request and "_dgxm_fleet_residency_grant" not in request
             and request.get("_dgxm_normal_residency_grant") is None)
    return True


def _classic(worker: Any, request: dict, *, consume: bool) -> None:
    """A partial round may be abandoned at full price. A priced owner may not."""
    _require(not _requested(request))
    pending = getattr(worker, "_dual_bake", None)
    if pending is None:
        return
    render_id = request.get("_dgxm_render_id")
    with pending.lock:
        _require(pending.active is None)
        if type(render_id) is str:
            _require(render_id not in pending.sealed)
        current = pending.current
        if current is None:
            return
        if current.quoted and request.get("uncond_model") is not None:
            _require(type(render_id) is str and bool(render_id))
        if render_id is not None and _same(render_id, current.render_id):
            _require(not current.quoted and current.binding is None and current.owner is None)
            if consume:
                pending.current = None


class _Classic:
    @contextmanager
    def slot_load(self, slot: str) -> Iterator[None]:
        yield


_loading: ContextVar[_Use | None] = ContextVar("dual_bake_loading", default=None)


@dataclass
class _Use:
    worker: Any
    state: Pending
    attempt: _Attempt
    data: dict
    request: dict
    artifacts: list[dict]
    scope: Any = None
    cancel_event: Any = None
    index: int = 0
    slot: str | None = None
    dispatched: bool = False
    guard: Any = None

    def check(self) -> None:
        if self.cancel_event is not None:
            from .cancellation import raise_if_sample_cancelled

            raise_if_sample_cancelled(self.cancel_event)
        request = self.request
        if self.scope is not None:
            _require(self.scope.guard is self.guard)
        active = self.data["active_context"]
        _require(_requested(request) and request[wire.BINDING] == self.attempt.binding
                 and _same(request.get("_dgxm_render_id"), self.data["render_id"])
                 and _same(request.get("_dgxm_normal_residency_mode"), active["mode"])
                 and _same(request.get("sage_kernel"), active["resolved_attention"])
                 and _same(request.get("sync_ulysses"), active["sync_ulysses"])
                 and _same([request.get("model"), request.get("uncond_model")], self.data["specs"])
                 and _same(request.get("_dgxm_artifact_sets"), self.data["artifact_sets"])
                 and _same(self.artifacts, self.data["artifact_sets"]))
        _verify(self.worker, self.state, self.attempt, self.data, request[wire.BINDING])
        with self.state.lock:
            self.state.confirm(self.worker, self.attempt)
            _require(self.state.active is self.attempt and self.attempt.quoted)

    @contextmanager
    def slot_load(self, slot: str) -> Iterator[None]:
        """Bound each real ensure and its resident assertion in the original order."""
        _require(self.index < len(_SLOTS) and _same(slot, _SLOTS[self.index])
                 and self.slot is None and _loading.get() is None)
        try:
            self.check()
            with self.scope.ensure(slot):
                self.slot = slot
                self.dispatched = False
                token = _loading.set(self)
                try:
                    self.check()
                    yield
                finally:
                    _loading.reset(token)
                    self.slot = None
            self.check()
            self.index += 1
        except BaseException:
            self.state.retire(self.attempt)
            raise


def require_load(worker: Any, request: dict | None, *, slot: str, unet_name: str,
                 options: Any, loras: Any) -> None:
    """The store entry must match the active slot, even on a cache hit."""
    use = _loading.get()
    if use is None:
        if request is not None:
            _classic(worker, request, consume=False)
        return
    _require(worker is use.worker and request is use.request and _same(slot, use.slot)
             and not use.dispatched and use.attempt.quoted)
    spec = use.data["specs"][use.index]
    _require(_same(unet_name, spec["unet_name"]) and _same(options, spec.get("options"))
             and _same(loras, spec.get("loras")))
    use.dispatched = True
    use.scope.check()
    use.check()


def _active(use: _Use, scope: Any, request: Any, slot: str | None) -> None:
    _require(scope is use.scope and scope.guard is use.guard and request is use.request
             and use.dispatched and use.index < len(_SLOTS) and _same(slot, use.slot)
             and use.slot == _SLOTS[use.index])
    use.check()


def require_active(scope: Any, request: dict, slot: str) -> None:
    """Check the original activation without calling a possibly replaced callback."""
    use = _loading.get()
    current = dual_open.current()
    if use is None or scope is None or current is None or current is not scope:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "the stock load has no active Worker dispatch." + refusal.BINDING_ALTERNATIVE))
    _require(current.worker is use.worker and _same(current.active, slot))
    _active(use, current, request, slot)


def require_permission(request: Any) -> bool:
    """Only the exact store dispatch for the current slot may use the receipt."""
    use = _loading.get()
    if use is None:
        _require(not isinstance(request, dict) or wire.BINDING not in request)
        return False
    _active(use, use.scope, request, use.slot)
    use.scope.check()
    return True


@contextmanager
def sample(worker: Any, request: dict, artifact_sets: list[dict], *,
           cancel_event: Any = None, dispatch: bool = False) -> Iterator[_Use | _Classic]:
    """The direct and dispatched paths both require a completed decision before configuration."""
    _require(_loading.get() is None)
    registered = _registered.get()
    if wire.BINDING not in request:
        _require(registered is None or registered.binding is None)
        _classic(worker, request, consume=True)
        yield _Classic()
        return
    binding = request[wire.BINDING]
    if registered is not None:
        _require(registered.attempt is not None and type(binding) is str and binding == registered.binding)
    state, attempt, data = _match(worker, binding)
    claimed = False
    try:
        with state.lock:
            # Even an identical wire value cannot transfer a queued call to
            # another observation. Check before confirm can retire an owner.
            _require(registered is None or registered.attempt is attempt)
            state.confirm(worker, attempt)
            _require(state.active is None and attempt.binding == binding and attempt.quoted)
            claimed = True
            state.active = attempt
        _require(_requested(request))
        use = _Use(worker, state, attempt, data, request, artifact_sets, cancel_event=cancel_event)
        use.check()
        dual_open.check(worker, attempt.pair)
        use.check()
        with dual_open.use(worker, attempt.pair) as scope:
            use.scope = scope
            use.guard = scope.guard = use.check
            use.check()
            yield use
            _require(use.index == len(_SLOTS))
            scope.check()
            use.check()
    finally:
        if claimed:
            with state.lock:
                if state.active is attempt:
                    state.active = None
                if state.current is attempt:
                    state.current = None
