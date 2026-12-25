"""Local ownership of the evidence a Worker supplied before a dual bake quote.

Only immutable observations live between calls. The open scope owns the
actual load and verifies adoption. Neither the quote nor a slot can mint a
replacement receipt. No lock spans a file read, a load or an await.
"""
from __future__ import annotations

import math
import secrets
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .. import dual_bake_binding as wire
from .. import refusal, sigma_price
from ..mesh_safety import ArtifactBindingError
from . import dual_open, worker_io

_SLOTS = ("cond", "uncond")


def _require(ok: bool) -> None:
    if not ok:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "the dual bake receipt no longer matches this Worker and sample." + refusal.BINDING_ALTERNATIVE))


def _same(actual: Any, expected: Any) -> bool:
    """Compare against validated JSON, including signed zero and exact scalar types."""
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return (len(actual) == len(expected) and all(type(k) is str for k in actual)
                and all(k in actual and _same(actual[k], v) for k, v in expected.items()))
    if type(expected) is list:
        return len(actual) == len(expected) and all(_same(a, b) for a, b in zip(actual, expected, strict=True))
    if type(expected) is float:
        return actual.hex() == expected.hex()
    return actual == expected


@dataclass(eq=False)
class _Attempt:
    core: str
    start: float
    setup: tuple
    rank: int
    worker_id: int
    store_id: int
    render_id: str | None = None
    pair: Any = None
    receipt: dict | None = None
    binding: str | None = None
    quoted: bool = False
    owner: object | None = None


class Pending:
    """One actor, one pending observation or one active consumer.

    The monotonic limit only covers admission. A long load owns its scope
    until it unwinds, even if cancellation or teardown revokes its authority.
    """

    def __init__(self, *, lock: Any = None, clock: Callable[[], float] = time.monotonic,
                 nonce: Callable[[], str] | None = None) -> None:
        from ..capacity_agreement import CAPACITY_QUOTE_DEADLINE_S

        self.ttl = CAPACITY_QUOTE_DEADLINE_S
        self.lock = threading.Lock() if lock is None else lock
        self.clock = clock
        self.nonce = nonce if nonce is not None else lambda: secrets.token_hex(16)
        self.current: _Attempt | None = None
        self.active: _Attempt | None = None
        self.changes: set[object] = set()
        # Refuse a stripped sample even after revocation. These IDs do not
        # authorize any action. Only the current receipt can admit a load.
        self.sealed: dict[str, float] = {}

    @property
    def changing(self) -> int:
        return len(self.changes)

    def remember(self, attempt: _Attempt) -> None:
        """Called with the lock held, without extending the admission window."""
        if attempt.render_id is None:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "the dual bake receipt has no render identity." + refusal.BINDING_ALTERNATIVE))
        now = self.clock()
        _require(math.isfinite(now) and 0 <= now - attempt.start < self.ttl)
        self.sealed = {key: end for key, end in self.sealed.items() if end > now}
        _require(attempt.render_id in self.sealed or len(self.sealed) < 256)
        self.sealed[attempt.render_id] = attempt.start + self.ttl

    def reserve(self, worker: Any, core: str) -> _Attempt:
        attempt = None
        try:
            with self.lock:
                _require(self.active is None and not self.changing and not getattr(worker, "_setup_changing", False))
                _require(type(core) is str)
                now = self.clock()
                if self.current is not None and self.current.binding is not None:
                    # A late RPC cannot replace a measurement or its priced owner.
                    elapsed = now - self.current.start
                    _require(math.isfinite(elapsed) and elapsed >= self.ttl)
                attempt = _Attempt(core, now, worker._setup_key, worker.rank, id(worker), id(worker.store))
                self.current = attempt
            return attempt
        except BaseException:
            if attempt is not None:
                self.retire(attempt)
            raise

    def retire(self, attempt: _Attempt) -> None:
        with self.lock:
            if self.current is attempt:
                self.current = None

    def confirm(self, worker: Any, attempt: _Attempt) -> None:
        """Called with the lock held. Only the owner can publish or retire."""
        _require(self.current is attempt and worker._dual_bake is self and not self.changing
                 and id(worker) == attempt.worker_id and id(worker.store) == attempt.store_id
                 and worker._setup_key is attempt.setup and _same(worker.rank, attempt.rank)
                 and not getattr(worker, "_setup_changing", False)
                 and not getattr(worker, "_setup_cleanup_failed", False))
        if self.active is not attempt:
            elapsed = self.clock() - attempt.start
            if not (math.isfinite(elapsed) and 0 <= elapsed < self.ttl):
                self.current = None
                raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "the dual bake receipt expired before admission." + refusal.BINDING_ALTERNATIVE))


def _pending(worker: Any) -> Pending:
    state = getattr(worker, "_dual_bake", None)
    if not isinstance(state, Pending):
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "the Worker has no dual bake receipt state." + refusal.BINDING_ALTERNATIVE))
    return state


def invalidate(worker: Any, *, render_id: str | None = None) -> None:
    """Revoke an operation without closing a scope still owned by a load."""
    state = getattr(worker, "_dual_bake", None)
    if state is not None:
        with state.lock:
            if render_id is None or (state.current is not None and _same(render_id, state.current.render_id)):
                state.current = None


def release(worker: Any, core: str, receipt: dict) -> bool:
    """The driver knows it never sent this sample. Leave active and newer loads alone."""
    state = _pending(worker)
    with state.lock:
        attempt = state.current
        if (state.active is not None or attempt is None or attempt.receipt is None
                or id(worker) != attempt.worker_id
                or type(core) is not str or attempt.core != core or not _same(receipt, attempt.receipt)):
            return False
        state.current = None
        return True


@dataclass(frozen=True)
class _Registration:
    binding: str | None = None
    attempt: _Attempt | None = None

    @contextmanager
    def dispatch(self) -> Iterator[None]:
        """The GPU executor copies this context when the endpoint submits work."""
        token = _registered.set(self)
        try:
            yield
        finally:
            _registered.reset(token)


_registered: ContextVar[_Registration | None] = ContextVar("dual_bake_registration", default=None)


@contextmanager
def registration(worker: Any, request: object) -> Iterator[_Registration]:
    """Remember the exact pending owner before validation or a queue wait."""
    state = getattr(worker, "_dual_bake", None)
    # Leave malformed inputs to the loader validator. A mutable request
    # must never select a different receipt while unwinding a failed wait.
    if not isinstance(state, Pending) or not isinstance(request, Mapping):
        yield _Registration()
        return
    try:
        binding = request.get(wire.BINDING)
    except Exception:
        # A broken mapping supplies no reliable identity for cleanup.
        binding = None
    if type(binding) is not str:
        yield _Registration()
        return
    attempt = None
    try:
        with state.lock:
            current = state.current
            if (state.active is None and current is not None and current.worker_id == id(worker)
                    and current.binding == binding):
                attempt = current
            # A measurement finishing during the wait cannot authorize a
            # sample that arrived before the decision. Keep its cleanup owner.
            registered = _Registration(binding, attempt if attempt is not None and attempt.quoted else None)
            del current
        yield registered
    except BaseException:
        if attempt is not None:
            with state.lock:
                if state.active is None and state.current is attempt:
                    state.current = None
        raise


def _facts(worker: Any, data: dict) -> dict:
    from ..mesh import MeshHandle

    try:
        setup = sigma_price._worker_setup(worker)
        policy = worker._active_worker_args
        active = data["active_context"]
        _require(_same(policy, active["worker_args"]) and _same(worker.topology, active["resolved_topology"]))
        context = {"active_context": active, "setup_key": list(setup),
                   "worker_args_key": [list(row) for row in MeshHandle._worker_args_key(policy)]}
        return {"specs": data["specs"], "artifact_sets": data["artifact_sets"], "context": context,
                "render_id": data["render_id"], "setup_generation": worker._setup_generation}
    except ArtifactBindingError:
        raise
    except Exception as exc:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "the Worker could not verify its dual bake setup." + refusal.BINDING_ALTERNATIVE)) from exc


# worker_io copies the submitting context into the reader. Reserve before
# queueing so an abandoned read cannot arrive late and replace a new one.
_submission: ContextVar[_Attempt | None] = ContextVar("dual_bake_submission", default=None)


async def prequote_off_loop(worker: Any, core: str) -> dict | None:
    state = _pending(worker)
    attempt = state.reserve(worker, core)
    token = _submission.set(attempt)
    try:
        result = await worker_io.off_loop(worker, prequote, worker, core, limit=worker_io.QUOTE)
        if result is not None:
            with state.lock:
                state.confirm(worker, attempt)
        return result
    except BaseException:
        state.retire(attempt)
        raise
    finally:
        _submission.reset(token)


def prequote(worker: Any, core: str) -> dict | None:
    """Capture both slots once. Missing optional evidence gives no receipt."""
    state = _pending(worker)
    attempt = _submission.get() or state.reserve(worker, core)
    published = False
    try:
        data = wire.core_parts(core)
        wire.validate_core(core, **_facts(worker, data))
        with state.lock:
            state.confirm(worker, attempt)
            _require(attempt.core == core and attempt.render_id is None)
            attempt.render_id = data["render_id"]
        # A plain cancellation endpoint can run before this queued reader
        # learns the render ID. Later cancellations retire it by identity.
        cancel_lock = getattr(worker, "_cancel_lock", None)
        if cancel_lock is not None:
            with cancel_lock:
                _require(attempt.render_id not in worker._pending_cancels)
        pair = dual_open.capture(worker, specs=data["specs"], artifact_sets=data["artifact_sets"])
        if pair is None:
            return None
        row: dict[str, Any] = {
            "rank": attempt.rank, "world": worker.world, "render_id": attempt.render_id,
            "setup_generation": worker._setup_generation, "slots": list(_SLOTS),
            "placement": "both", "backend": "pread", "nonce": state.nonce(),
        }
        row["local_identity"] = dual_open.local_identity(pair, core=core, receipt=row)
        wire.validate_receipt(core, row, rank=attempt.rank)
        wire.validate_core(core, **_facts(worker, data))
        answer = deepcopy(row)
        single = wire.seal(core, rank_receipts=[row]) if row["world"] == 1 else None
        with state.lock:
            state.confirm(worker, attempt)
            attempt.pair, attempt.receipt = pair, row
            # A single rank has no capacity exchange. A successful receipt
            # on this rank alone completes that decision.
            if single is not None:
                state.remember(attempt)
                attempt.binding = single
                attempt.quoted = True
        published = True
        return answer
    finally:
        if not published:
            state.retire(attempt)


def _match(worker: Any, binding: str) -> tuple[Pending, _Attempt, dict]:
    """An old request must not invalidate the newer receipt it failed to match."""
    state = _pending(worker)
    with state.lock:
        attempt = state.current
        if attempt is None or attempt.receipt is None or state.active is not None:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "the Worker has no pending dual bake receipt for this operation." + refusal.BINDING_ALTERNATIVE))
    core, rows = wire.parts(binding)
    _require(core == attempt.core and 0 <= attempt.rank < len(rows)
             and _same(rows[attempt.rank], attempt.receipt))
    return state, attempt, wire.core_parts(core)


def _verify(worker: Any, state: Pending, attempt: _Attempt, data: dict, binding: str) -> None:
    with state.lock:
        state.confirm(worker, attempt)
        _require(attempt.binding is None or attempt.binding == binding)
    receipt = attempt.receipt
    if receipt is None:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "the local dual bake receipt is incomplete." + refusal.BINDING_ALTERNATIVE))
    facts = {k: v for k, v in receipt.items() if k != "local_identity"}
    identity = dual_open.local_identity(attempt.pair, core=attempt.core, receipt=facts)
    wire.validate(binding, **_facts(worker, data), rank=attempt.rank, local_identity=identity)


def _projection(data: dict) -> list[dict]:
    return [{"slot": slot, "unet_name": spec["unet_name"], "options": spec.get("options"),
             "loras": spec.get("loras")}
            for slot, spec in zip(_SLOTS, data["specs"], strict=True)]


def _validate(worker: Any, state: Pending, attempt: _Attempt, data: dict, binding: str,
              specs: list[dict]) -> None:
    projected = _projection(data)
    _require(_same(specs, projected))
    _verify(worker, state, attempt, data, binding)
    dual_open.check(worker, attempt.pair)
    _verify(worker, state, attempt, data, binding)
    _require(_same(specs, projected))
    with state.lock:
        state.confirm(worker, attempt)
        _require(state.active is None)


def require_quote(worker: Any, binding: str, specs: list[dict]) -> None:
    """An evidence check alone can never grant a load."""
    state, attempt, data = _match(worker, binding)
    _validate(worker, state, attempt, data, binding, specs)


class _Measurement:
    def __init__(self, worker: Any, binding: str, specs: list[dict]) -> None:
        self.worker, self.binding, self.specs = worker, binding, specs
        self.state, self.attempt, self.data = _match(worker, binding)
        self.token = object()
        self.admissible: bool | None = None
        self.finished = False

    def begin(self, submission: _Submission | None) -> None:
        state, attempt = self.state, self.attempt
        with state.lock:
            state.confirm(self.worker, attempt)
            _require(state.active is None and attempt.owner is None
                     and attempt.binding is None and not attempt.quoted)
            if submission is not None:
                _require(not submission.closed and submission.owner is None
                         and submission.attempt is attempt and submission.binding == self.binding)
                submission.owner = self
            attempt.owner = self.token
            attempt.binding = self.binding
            state.remember(attempt)
        _validate(self.worker, state, attempt, self.data, self.binding, self.specs)

    def finish(self, binding: str, specs: list[dict], *, admissible: bool) -> None:
        """Stage the measured verdict after the caller checks both returned rows."""
        _require(type(admissible) is bool and self.admissible is None and not self.finished
                 and type(binding) is str and binding == self.binding and specs is self.specs)
        _validate(self.worker, self.state, self.attempt, self.data, binding, specs)
        self.admissible = admissible

    def publish(self) -> None:
        """Publish only to the caller that actually received the measurement."""
        state, attempt = self.state, self.attempt
        active = self.data["active_context"]
        _require(_same(self.specs, _projection(self.data))
                 and _same(self.worker.world, active["world"])
                 and _same(self.worker._setup_generation, self.data["setup_generation"])
                 and _same(self.worker._active_worker_args, active["worker_args"])
                 and _same(self.worker.topology, active["resolved_topology"]))
        with state.lock:
            state.confirm(self.worker, attempt)
            _require(state.active is None and attempt.owner is self.token and not attempt.quoted
                     and attempt.binding == self.binding and self.finished and self.admissible is not None)
            if self.admissible:
                attempt.quoted = True
            else:
                state.current = None

    def abort(self) -> None:
        with self.state.lock:
            if (self.state.current is self.attempt and self.state.active is None
                    and self.attempt.owner is self.token):
                self.state.current = None


@dataclass
class _Submission:
    binding: str
    attempt: _Attempt
    owner: _Measurement | None = None
    closed: bool = False


_pricing: ContextVar[_Submission | None] = ContextVar("dual_bake_pricing", default=None)


@contextmanager
def quote_submission(worker: Any, binding: str) -> Iterator[None]:
    """The reader inherits this ticket. A cancelled await closes it even if the read runs late."""
    state = _pending(worker)
    with state.lock:
        attempt = state.current
        if attempt is None or attempt.receipt is None:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "the Worker has no pending receipt for the capacity quote." + refusal.BINDING_ALTERNATIVE))
        _require(_pricing.get() is None and type(binding) is str and state.active is None)
        state.confirm(worker, attempt)
        ticket = _Submission(binding, attempt)
    token = _pricing.set(ticket)
    try:
        yield
        with state.lock:
            ticket.closed = True
            owner = ticket.owner
        if owner is None:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "the Worker did not measure the bound stock pair." + refusal.BINDING_ALTERNATIVE))
        owner.publish()
    except BaseException:
        with state.lock:
            ticket.closed = True
            owner = ticket.owner
        if owner is not None:
            owner.abort()
        raise
    finally:
        _pricing.reset(token)


@contextmanager
def measurement(worker: Any, binding: str, specs: list[dict]) -> Iterator[_Measurement]:
    """Own both slots from the first price check until a complete verdict or unwind."""
    ticket = _pricing.get()
    owner = _Measurement(worker, binding, specs)
    try:
        owner.begin(ticket)
        yield owner
        _require(owner.admissible is not None)
        owner.finished = True
        if ticket is None:
            owner.publish()
    except BaseException:
        owner.abort()
        raise
