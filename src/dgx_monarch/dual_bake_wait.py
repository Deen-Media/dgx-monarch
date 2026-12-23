"""Keep one dual render's price, parity and enqueue on the same READY mesh."""
from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from typing import Any

from . import capacity_quote_errors, capacity_reply, driver_exit, dual_bake_lock, mesh_setup, quote_wait, refusal
from . import dual_bake_binding as binding
from .capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from .error_utils import safe_note
from .mesh_safety import ArtifactBindingError

# Importing the node package would register UI routes in a headless driver.
_CANDIDATE = "_dgxm_dual_bake_candidate"
_SETS = "_dgxm_artifact_sets"
_FIELDS = ("model", "uncond_model", "_dgxm_render_id", "sage_kernel", "sync_ulysses",
           "_dgxm_normal_residency_mode", "_dgxm_fleet_job")
_DECISION = (binding.BINDING, IN_PLACE_BAKE_PROVEN, _CANDIDATE)


def has_proof(request: dict) -> bool:
    return _CANDIDATE in request or binding.BINDING in request


def applies(request: dict) -> bool:
    return request.get("uncond_model") is not None or has_proof(request)


def remaining(deadline: float) -> float:
    if type(deadline) not in (float, int) or not math.isfinite(deadline):
        raise ValueError("dual render needs a finite deadline")
    return mesh_setup.remaining(deadline, "dual render preflight")


def _key(key: tuple) -> None:
    if (type(key) is not tuple or len(key) != 8
            or any(type(key[i]) is not int or key[i] < 1 for i in (0, 1, 2, 3, 5))
            or type(key[4]) is not bool or type(key[6]) is not str or not key[6]
            or type(key[7]) is not bool):
        raise mesh_setup.SetupVerdictError("expected a collective setup")


def _token(token: Any) -> None:
    if (type(token) is not mesh_setup.SetupToken or type(token.generation) is not int
            or token.generation < 1 or type(token.worker_args_key) is not tuple
            or any(type(row) is not tuple or len(row) != 2 or not all(type(v) is str for v in row)
                   for row in token.worker_args_key)):
        raise mesh_setup.SetupVerdictError("invalid dual setup authority")
    _key(token.key)


def _snapshot(handle: Any, token: Any) -> tuple:
    _token(token)
    if (type(handle.setup_generation) is not int or type(handle.setup_key) is not tuple
            or type(handle.worker_args_key) is not tuple or getattr(handle, "teardown_complete", False)
            or getattr(handle, "replacement_blocked", None)):
        raise mesh_setup.SetupVerdictError("dual setup is no longer ready")
    actual = mesh_setup.current_setup_token(handle)
    _token(actual)
    if actual != token:
        raise mesh_setup.StaleSetupGenerationError(token, actual.generation)
    topo = mesh_setup.nccl_setup_key(handle.topology, token.key[6], token.key[7])
    _key(topo)
    geometry = (handle.world, handle.n_hosts, handle.gpus_per_host)
    if (any(type(v) is not int or v < 1 for v in geometry)
            or handle.world != handle.n_hosts * handle.gpus_per_host
            or handle.world != token.key[5] or topo != token.key
            or getattr(handle, "attention", token.key[6]) != token.key[6]):
        raise mesh_setup.SetupVerdictError("dual mesh shape changed")
    stamp = capacity_reply.setup_stamp(handle)
    actors = stamp[4]
    if len(actors) != handle.world or any(
        not actor or not capacity_reply.actor_matches(handle, rank, actor[0], rank, handle.world)
        for rank, actor in enumerate(actors)
    ):
        raise mesh_setup.SetupVerdictError("dual mesh actors do not match setup")
    policy = handle.active_worker_args
    frozen = binding.canonical(policy)
    if type(policy) is not dict or token.worker_args_key != tuple(sorted(
        (key, value if type(value) is str else repr(value)) for key, value in policy.items()
    )):
        raise mesh_setup.SetupVerdictError("dual policy does not match setup")
    return geometry, stamp, frozen


def _freeze(request: dict, keys: tuple) -> tuple:
    return tuple((key, binding.canonical(request[key])) for key in keys if key in request)


class _Reservation:
    """One dispatch, extended by its lease until the last result reader retires."""

    def __init__(self, render_id: str | None, candidate: bool):
        if render_id is not None and type(render_id) is not str:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "invalid dual render identity." + refusal.BINDING_ALTERNATIVE))
        self.render_id = render_id
        self.candidate = candidate
        self.departed = False
        self.transferred = False
        self.retired = False

    def live(self) -> bool:
        return not self.departed or (self.transferred and not self.retired)

    def refuse_duplicate(self, handle: Any) -> None:
        # Reject a callback before it can open another budget or wait on a
        # lock. Other contexts may have no active context variable. A snapshot
        # can refuse early, but only enter_locked can authorize admission.
        current = _ACTIVE.get()
        if (current is not None and current.handle is handle and current.owner.live()
                and current.owner.render_id == self.render_id):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual render is already in flight." + refusal.BINDING_ALTERNATIVE))
        owners = getattr(handle, "_dual_render_owners", None)
        if owners and any(other.live() and other.render_id == self.render_id for other in owners.copy()):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual render is already in flight." + refusal.BINDING_ALTERNATIVE))

    def enter_locked(self, handle: Any) -> None:
        # One Worker has one pending receipt. Different contexts on the same
        # handle must agree which operation can request it. Publish before
        # checking peers so even reentry on the owning thread sees this claim.
        owners: set[_Reservation] = vars(handle).setdefault("_dual_render_owners", set())
        owners.add(self)
        duplicate = False
        for other in tuple(owners):
            if other is self:
                continue
            if not other.live():
                owners.discard(other)
            elif self.render_id == other.render_id:
                duplicate = True
            elif other.candidate:
                self.candidate = False
        # Finish pruning even when the same blocked request keeps returning.
        if duplicate:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual render is already in flight." + refusal.BINDING_ALTERNATIVE))

    def retire(self) -> None:
        # Completion runs outside the mesh lock. Never wait on that lock
        # or clear a successor. The next admission prunes this small record.
        self.retired = True


class _Guard:
    def __init__(self, handle: Any, setup_token: Any, deadline: float, owner: _Reservation):
        self.handle = handle
        self.owner = owner
        self.token = setup_token
        self.deadline = deadline
        self.request: dict | None = None
        self.started = False
        self.proof: str | None = None
        self.keys = _FIELDS
        self.frozen: tuple = ()
        self.issued = False
        self.lease: mesh_setup.SetupBoundFuture | None = None
        self.monitor: Any = None
        self.receipts: dict[int, tuple[Any, str, str]] = {}

    def left(self) -> float:
        return remaining(self.deadline)

    @contextmanager
    def admission(self) -> Iterator[None]:
        context = None
        failure: BaseException | None = None
        try:
            context = _ACTIVE.set(self)
            with self.hold(self.handle.lock):
                self.owner.enter_locked(self.handle)
                self.snapshot = _snapshot(self.handle, self.token)
                self.workers = self.handle.workers
                self.world, _, self.gpus = self.snapshot[0]
                self.check()
            yield
        except BaseException as primary:
            failure = primary
            try:
                if not self.issued:
                    self.release_unsent(primary)
            except BaseException:
                safe_note(primary, "interrupted dual receipt release")
            raise
        finally:
            self.lease = None
            self.owner.departed = True
            if context is not None:
                try:
                    _ACTIVE.reset(context)
                except BaseException:
                    if failure is None:
                        raise
                    safe_note(failure, "interrupted dual dispatch context restoration")

    def remember(self, core: str, actors: dict[int, Any], observed: dict[int, quote_wait.Observation]) -> None:
        # A missing or invalid peer need not orphan another rank's exact
        # receipt. Snapshot each answer before accepting the round as a whole.
        for rank, actor in actors.items():
            if driver_exit.exiting() or time.monotonic() >= self.deadline:
                return
            result = observed.get(rank)
            if result is None or result.failure is not None or result.reply is None:
                continue
            try:
                row = binding.canonical(result.reply)
            except ArtifactBindingError:
                continue  # collection still refuses malformed evidence
            self.receipts[rank] = actor, core, row

    def release_unsent(self, primary: BaseException) -> None:
        """Only the original addressed actors may retire these exact receipts."""
        for rank, (actor, core, encoded) in self.receipts.items():
            if driver_exit.exiting() or time.monotonic() >= self.deadline:
                return
            try:
                receipt = json.loads(encoded)
                binding.validate_receipt(core, receipt, rank=rank)
                release = actor.dual_bake_release.call_one
                if driver_exit.exiting() or time.monotonic() >= self.deadline:
                    return
                # Best effort only. Neither wait for a return nor repeat a
                # possibly delivered call. Local expiry covers a missed send.
                release(core, receipt)
            except BaseException:
                safe_note(primary, f"dual receipt release failed on rank {rank}")

    def require_live(self, lease: mesh_setup.SetupBoundFuture) -> None:
        request = lease._cancel_request
        if (self.owner.render_id or self.monitor is not None) and (
            request is None or request is not self.monitor or request.retired
            or type(request.render_id) is not str or request.render_id != self.owner.render_id
            or type(request.generation) is not int or request.generation != self.token.generation
            or request not in getattr(self.handle, "_cancel_admissions", ())
        ):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual cancellation admission changed." + refusal.BINDING_ALTERNATIVE))
        if not lease._registered or lease.generation != self.token.generation or lease._terminal_state() is not None:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual render lost its active sample lease." + refusal.BINDING_ALTERNATIVE))

    def handoff_locked(self, lease: mesh_setup.SetupBoundFuture) -> None:
        """Join registration to terminal retirement before enqueue is possible."""
        self.left()
        if self.owner.transferred or self.issued:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual render needs a fresh active sample lease." + refusal.BINDING_ALTERNATIVE))
        if self.monitor is None:
            self.monitor = lease._cancel_request
        self.require_live(lease)
        release = self.owner.retire
        lease.add_finalizer(release)
        if not lease.has_finalizer(release):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual render lost its sample lease during registration." + refusal.BINDING_ALTERNATIVE))
        self.require_live(lease)
        self.lease = lease
        self.owner.transferred = True
        self.check()
        self.require_live(lease)

    def hold(self, lock: Any, *, until: float | None = None):
        return dual_bake_lock.hold(lock, self.left, time.monotonic, until)

    def claim(self, state: Any, owner: object, timeout_s: float, publish: Any) -> bool:
        return dual_bake_lock.claim(self, state, owner, timeout_s, publish, time)

    def check(self) -> None:
        """Only local, immutable comparisons inside the enqueue lock."""
        self.left()
        mesh_setup.require_no_abandoned_samples(self.handle, "dispatch a dual render")
        if (self.owner.departed or self.owner.retired
                or self.owner not in getattr(self.handle, "_dual_render_owners", ())):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual render no longer owns its admission." + refusal.BINDING_ALTERNATIVE))
        if (self.workers is not self.handle.workers
                or self.snapshot != _snapshot(self.handle, self.token)):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual setup changed before dispatch." + refusal.BINDING_ALTERNATIVE))
        if self.request is not None and (
            self.frozen != _freeze(self.request, self.keys)
            or self.request.get("_dgxm_render_id") != self.owner.render_id
        ):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual request changed before dispatch." + refusal.BINDING_ALTERNATIVE))
        driver_exit.refuse_new_call()
        self.left()
        if self.lease is not None:
            self.require_live(self.lease)

    def current(self) -> bool:
        with self.hold(self.handle.lock):
            self.check()
        return True

    def pin(self, request: dict, keys: tuple) -> None:
        self.current()
        self.keys = keys
        self.request = request
        self.frozen = _freeze(request, keys)
        self.left()


# The parity API takes a deadline but no setup token. A nested invocation
# must not recapture authority from a replacement handle or a later setup.
_ACTIVE: ContextVar[_Guard | None] = ContextVar("dual_dispatch", default=None)


def active(handle: Any, deadline: float) -> _Guard:
    remaining(deadline)
    guard = _ACTIVE.get()
    if guard is None or guard.handle is not handle or guard.deadline != deadline:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual parity needs its dispatch authority." + refusal.BINDING_ALTERNATIVE))
    guard.current()
    return guard


def _round(guard: _Guard, endpoint: str, payload: Any) -> list:
    from . import mesh_helpers, reconcile_running, worker_box

    started = time.monotonic()
    guard.current()
    labels = list(guard.workers.extent.labels)
    if labels != ["gpus"] and labels != ["hosts", "gpus"]:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "unexpected actor mesh axes." + refusal.BINDING_ALTERNATIVE))
    if "hosts" not in labels and guard.world != guard.gpus:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual actor mesh lacks a host axis." + refusal.BINDING_ALTERNATIVE))
    futures: dict[int, Any] = quote_wait.ReceiptFutures() if endpoint == "dual_bake_prequote" else {}
    actors = {}
    try:
        for rank in range(guard.world):
            guard.current()
            coords = {"gpus": rank % guard.gpus}
            if "hosts" in labels:
                coords["hosts"] = rank // guard.gpus
            worker = actors[rank] = guard.workers.slice(**coords)
            send = getattr(worker, endpoint).call_one
            guard.current()
            futures[rank] = send(payload)
        guard.current()
        try:
            observed = quote_wait.observe(
                guard.handle, futures, [], started=started, cutoff=guard.deadline, current=guard.current)
        except BaseException as primary:
            if isinstance(futures, quote_wait.ReceiptFutures):
                try:
                    guard.remember(payload, actors, futures.partial)
                except BaseException:
                    safe_note(primary, "interrupted partial dual receipt capture")
            raise
        if isinstance(futures, quote_wait.ReceiptFutures):
            guard.remember(payload, actors, observed)
        capacity_quote_errors.refuse_silent_round(guard, endpoint, observed, started, time.monotonic())
        guard.current()
        for answer in observed.values():
            if answer.failure is not None:
                raise answer.failure
    except Exception as exc:
        if (not driver_exit.exiting() and time.monotonic() < guard.deadline
                and guard.workers is guard.handle.workers
                and capacity_reply.setup_stamp(guard.handle) == guard.snapshot[1]):
            worker_box.warn_in_wait(exc, guard.handle)
            with reconcile_running.caller_does_not_wait():
                mesh_helpers.mark_defunct_preserving_primary(guard.handle, exc)
        raise
    if observed.keys() != futures.keys():
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual render did not receive every rank's answer." + refusal.BINDING_ALTERNATIVE))
    return [observed[index].reply for index in futures]


def collect(handle: Any, core: str, *, setup_token: Any, deadline: float) -> tuple | None:
    """Decline before sending on overlap. Once started, require every answer."""
    remaining(deadline)
    facts = binding.core_parts(core)
    guard = _ACTIVE.get()
    if guard is None:
        guard = _Guard(handle, setup_token, deadline, _Reservation(facts["render_id"], True))
        with guard.admission():
            return _collect(guard, core, facts)
    guard = active(handle, deadline)
    if setup_token is not guard.token:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual collection replaced its setup token." + refusal.BINDING_ALTERNATIVE))
    return _collect(guard, core, facts)


def _collect(guard: _Guard, core: str, facts: dict) -> tuple | None:
    if guard.started:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual receipt collection has already started." + refusal.BINDING_ALTERNATIVE))
    guard.started = True
    setup_token = guard.token
    if (facts["render_id"] != guard.owner.render_id
            or facts["setup_generation"] != setup_token.generation
            or facts["setup_key"] != list(setup_token.key)
            or facts["worker_args_key"] != list(map(list, setup_token.worker_args_key))
            or binding.canonical(facts["active_context"]["worker_args"]) != guard.snapshot[2]):
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual candidate does not match setup." + refusal.BINDING_ALTERNATIVE))
    if not guard.owner.candidate:
        # The caller still checks both Gate observations, applies the full
        # price and runs fresh parity before a classic sample can be sent.
        guard.current()
        return None
    replies = _round(guard, "dual_bake_prequote", core)
    seen = set()
    for rank, receipt in enumerate(replies):
        guard.left()
        if receipt is None:
            if rank in guard.receipts:
                raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual receipt disappeared after observation." + refusal.BINDING_ALTERNATIVE))
            continue
        binding.validate_receipt(core, receipt, rank=rank)
        if rank not in guard.receipts or guard.receipts[rank][2] != binding.canonical(receipt):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual receipt changed after observation." + refusal.BINDING_ALTERNATIVE))
        if receipt["nonce"] in seen:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "duplicate dual receipt." + refusal.BINDING_ALTERNATIVE))
        seen.add(receipt["nonce"])
    guard.current()
    if len(seen) != guard.world:
        return None
    guard.proof = binding.seal(core, rank_receipts=replies)
    guard.left()
    return tuple(replies)


def parity(guard: _Guard, specs: list, expected: list) -> list:
    """Force a fresh, addressed answer for both slots, even on a marker hit."""
    request = guard.request
    if request is None or len(specs) != 2:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual parity is missing a model." + refusal.BINDING_ALTERNATIVE))
    identity = binding.canonical(expected)
    if _SETS in request and identity != binding.canonical(request[_SETS]):
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual artifacts changed since pricing." + refusal.BINDING_ALTERNATIVE))
    results = _round(guard, "artifact_identity", specs)
    for rank, reply in enumerate(results):
        guard.left()
        if (type(reply) is not dict or not capacity_reply.actor_matches(
                guard.handle, rank, reply.get("host"), reply.get("rank"), guard.world)
                or binding.canonical(reply.get("artifact_sets")) != identity):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, f"rank {rank} did not confirm both dual artifacts." + refusal.BINDING_ALTERNATIVE))
    guard.current()
    return results


def dispatch(handle: Any, request: dict, progress_port: Any, setup_token: Any, authority: Any) -> Any:
    """A fresh decision belongs only to this attempt. Never stamp the caller's request."""
    from . import capacity_agreement, dual_bake_prequote, mesh_rpc

    owner = _Reservation(request.get("_dgxm_render_id"), _CANDIDATE in request)
    owner.refuse_duplicate(handle)
    deadline = mesh_setup.deadline_after(capacity_agreement.CAPACITY_QUOTE_DEADLINE_S)
    if (type(request.get("model")) is not dict or type(request.get("uncond_model")) is not dict
            or request.get("_dgxm_fleet_job")):
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual bake requires a collective model pair." + refusal.BINDING_ALTERNATIVE))
    payload = dict(request)
    if payload.get("_dgxm_render_id") != owner.render_id:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual render identity changed before admission." + refusal.BINDING_ALTERNATIVE))
    guard = _Guard(handle, setup_token, deadline, owner)
    guard.monitor = getattr(authority, "_cancel_request", None)
    with guard.admission():
        if guard.monitor is not None and (
            guard.monitor.render_id != owner.render_id or guard.monitor.generation is not None
            or guard.monitor.retired
        ):
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual cancellation monitor does not match the prepared request." + refusal.BINDING_ALTERNATIVE))
        for key in ("model", "uncond_model", _SETS):
            if key in payload:
                payload[key] = deepcopy(payload[key])
        guard.pin(payload, _FIELDS + ((_SETS,) if _SETS in payload else ()))
        dual_bake_prequote.prepare(
            handle, payload, setup_token=setup_token, deadline=deadline, collect=collect)
        guard.current()
        decided: tuple[str, ...] = _FIELDS + _DECISION
        if guard.proof is not None:
            if payload.get(binding.BINDING) != guard.proof or payload.get(IN_PLACE_BAKE_PROVEN) is not True:
                raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual proof lost after collection." + refusal.BINDING_ALTERNATIVE))
            decided += tuple(sorted(dual_bake_prequote._OTHER_AUTHORITY))
        elif binding.BINDING in payload:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual proof has no matching collection." + refusal.BINDING_ALTERNATIVE))
        guard.pin(payload, decided + ((_SETS,) if _SETS in payload else ()))
        dual_bake_prequote.require_current(handle, payload, setup_token=setup_token, deadline=deadline)
        guard.current()
        capacity_agreement.agree_sample(handle, payload, setup_token=setup_token, deadline=deadline)
        guard.current()
        mesh_rpc.verify_request_artifacts(handle, payload, deadline=deadline)
        guard.current()
        dual_bake_prequote.require_current(handle, payload, setup_token=setup_token, deadline=deadline)
        guard.current()
        call = guard.workers.sample.call

        def send() -> Any:
            guard.check()
            lease = guard.lease
            if (lease is None or guard.issued or not lease._enqueue_started
                    or payload.get("_dgxm_render_id") != owner.render_id):
                raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual render lost its enqueue authority." + refusal.BINDING_ALTERNATIVE))
            guard.require_live(lease)
            # Once inside call even an interrupt or lost return cannot prove
            # the sample was never issued. Keep its permission with the lease.
            guard.issued = True
            return call(payload, progress_port=progress_port)

        return mesh_setup.dispatch_sample(
            handle, send, setup_token=setup_token, authority=authority, guard=guard,
            render_id=owner.render_id)
