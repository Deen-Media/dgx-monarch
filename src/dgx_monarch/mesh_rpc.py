"""Driver-side RPC dispatch, ambiguity, and artifact-preflight helpers.

:class:`MeshHandle` in ``mesh.py`` keeps the public, monkeypatchable method
seams. This module implements worker RPC dispatch and request artifact
verification, and never imports the handle class, which would make an import
cycle.
"""
from __future__ import annotations

import time
from typing import Any

from . import cancel_landing, driver_exit, mesh_safety, mesh_setup, refusal
from .log import get_logger
from .transfer_utils import (
    raise_with_distinct_cause,
    reconcile_error,
    safe_note,
)

log = get_logger(__name__)


def cancel_sample(handle: Any, render_id: str, timeout_s: float, wait: bool, logger: Any, *, owner: Any = ...) -> list:
    """Time cancellation dispatch without waiting for the GPU queue."""
    from .runtime_diagnostics import phase

    if driver_exit.exiting():  # Monarch's exit step stops the actors; no cancel is sent
        return []
    try:
        with phase("cancel"):
            target = str(render_id)
            attempt = cancel_landing.begin(handle, target, owner)
            if wait:
                replies = handle.call_all("cancel_sample", target, timeout_s=timeout_s)
            else:
                handle.workers.cancel_sample.broadcast(target)
                replies = []
            if attempt is not None:
                attempt.sent = True
            return replies
    except Exception as exc:
        logger.warning("distributed cancellation request failed for %s: %r", render_id, exc)
        return []


def call_all(
    handle: Any,
    endpoint_name: str,
    *args: Any,
    timeout_s: float = 900.0,
    setup_token: mesh_setup.SetupToken | None = None,
    watch_delivery: bool = False,
    **kwargs: Any,
) -> list[Any]:
    """Dispatch an all-rank endpoint under any required session capability."""
    driver_exit.refuse_new_call()  # before the session's lock
    extra = {"watch_delivery": True} if watch_delivery else {}
    if endpoint_name in mesh_setup.SESSION_SCOPED_ENDPOINTS:
        from .mesh_session import mutation_render_session

        with mutation_render_session(handle):
            return handle._call_all_bound(
                endpoint_name,
                *args,
                timeout_s=timeout_s,
                setup_token=setup_token,
                **extra,
                **kwargs,
            )
    return handle._call_all_bound(
        endpoint_name,
        *args,
        timeout_s=timeout_s,
        setup_token=setup_token,
        **extra,
        **kwargs,
    )


def read_values(value_mesh: Any, endpoint_name: str) -> list[Any]:
    """Each rank's reply, in rank order; a reply the driver cannot read names its rank.

    torchmonarch decodes a reply only when ``items()`` reaches it, on 0.7.0 and
    0.8.0 alike, so a reply whose bytes the driver cannot unpickle raises here,
    after the call itself returned. The rank mark lets ``worker_box`` put the
    box ahead of the words, as for any rank whose call failed.
    """
    from .refusal import mark_rank

    values: list[Any] = []
    replies = iter(value_mesh.items())
    while True:
        try:
            _point, value = next(replies)
        except StopIteration:
            return values
        except Exception as exc:
            raise RuntimeError(mark_rank(
                f"the {endpoint_name} reply could not be read on the driver "
                f"({type(exc).__name__}: {exc})", len(values))) from exc
        values.append(value)


# Delivery watching is restricted to explicitly read-only observational
# endpoints so mutating calls (including cancel_sample and ack_latent_handoff)
# never route through delivery-watch restart handling.
WATCHABLE_READ_ONLY_ENDPOINTS = frozenset({
    "artifact_identity",
    "provenance_baseline",
    "status",
})


def call_all_bound(
    handle: Any,
    endpoint_name: str,
    *args: Any,
    timeout_s: float = 900.0,
    setup_token: mesh_setup.SetupToken | None = None,
    watch_delivery: bool = False,
    **kwargs: Any,
) -> list[Any]:
    """Dispatch after any required session capability is active."""
    send_started = False
    mutation_pending = False
    future = None
    watched: list[str] = []
    mesh_uid: str | None = None
    started = 0.0
    if watch_delivery:
        if endpoint_name not in WATCHABLE_READ_ONLY_ENDPOINTS:
            raise ValueError(
                f"watch_delivery is only supported for approved read-only endpoints, not {endpoint_name!r}")
        from . import delivery_faults, restart_reattach

        watched = delivery_faults.fleet_addresses(handle)
        mesh_uid = restart_reattach.watched_mesh(handle) if watched else None
        started = time.monotonic()

    def send() -> Any:
        nonlocal mutation_pending, send_started
        # From this publication forward a raised/return-lost dispatch may
        # already be running remotely.
        if endpoint_name in mesh_setup.AMBIGUOUS_MUTATION_ENDPOINTS:
            # Setup-independent cleanup endpoints stay callable without a
            # READY setup, but must never overwrite a prior ambiguous-mutation
            # latch. This runs under handle.lock for every session-scoped
            # mutation, so refusal and publication share one linearization
            # point.
            mesh_setup.require_not_dirty(
                handle, f"dispatch {endpoint_name}")
            # Arm compensation before publishing the pessimistic latch.  An
            # async exception can land after ``__setattr__`` commits the state
            # but before the next instruction; the outer handler must already
            # know that it owns this pre-dispatch latch so it can retire it.
            mutation_pending = True
            handle.setup_cleanup_state = mesh_setup.cleanup_in_progress(
                int(getattr(handle, "setup_generation", 0)),
                f"{endpoint_name} RPC completion", float(timeout_s))
        send_started = True
        return getattr(handle.workers, endpoint_name).call(*args, **kwargs)

    try:
        future = mesh_setup.dispatch_endpoint(
            handle, endpoint_name, send, setup_token=setup_token)
        if watch_delivery and watched and mesh_uid:
            from . import delivery_faults, mesh_helpers, restart_reattach

            what = f"the {endpoint_name} call"
            try:
                value_mesh = delivery_faults.await_rank(
                    restart_reattach.PriceWait(handle, started, timeout_s, what=what),
                    future, timeout_s, watched=watched, mesh=mesh_uid, since=started,
                    on_failure=lambda failed: restart_reattach.refuse_undelivered(
                        handle, failed, time.monotonic() - started, timeout_s, what=what),
                )
            except TimeoutError as exc:
                mesh_helpers.mark_defunct_preserving_primary(handle, exc)
                raise
        else:
            value_mesh = handle._await_or_evict(future, timeout_s)
        # Read inside this handler: a reply is decoded only here (read_values).
        values = read_values(value_mesh, endpoint_name)
    except BaseException as exc:
        # The box the Worker's error came from, ahead of its own words, before
        # any reader below sees them (worker_box.py).
        from . import worker_box

        worker_box.name(exc, handle)
        # A worker-raised consent offer becomes a panel card here, on the one
        # driver frame that holds every load, gate-leg and sigma refusal.
        # Local import: only this exception branch reaches the observer.
        from .consent_observe import observe_refusal

        try:
            observe_refusal(exc, getattr(handle, "active_worker_args", None))
        except BaseException as observe_exc:
            safe_note(exc, "worker refusal observation failed", observe_exc)
        from .delivery_faults import WorkerDeliveryError

        ambiguous = (
            endpoint_name in mesh_setup.AMBIGUOUS_MUTATION_ENDPOINTS
            and send_started
            and (
                future is None
                or isinstance(exc, (TimeoutError, WorkerDeliveryError))
                or not isinstance(exc, Exception)
            )
        )
        if ambiguous:
            # Retry the latch once if it raises; ``exc`` stays the error
            # raised. Latching is idempotent and never clears an existing
            # DIRTY state, so the retry is safe.
            for attempt in range(2):
                try:
                    handle._latch_ambiguous_mutation(
                        endpoint_name, timeout_s, exc)
                except BaseException as latch_exc:
                    safe_note(
                        exc, f"ambiguous RPC DIRTY latch attempt {attempt + 1} failed",
                        latch_exc)
                else:
                    break
        elif mutation_pending:
            # Before ``send_started`` even a BaseException cannot have reached
            # the remote endpoint, so clear the latch armed before publication.
            # After a send, an ordinary failure is confirmed and clears it; a
            # timeout or an interruption is ambiguous and stays DIRTY (above).
            for attempt in range(2):
                try:
                    _clear_confirmed_mutation(handle, endpoint_name)
                except BaseException as clear_exc:
                    safe_note(
                        exc, f"confirmed RPC latch clear attempt {attempt + 1} failed",
                        clear_exc)
                else:
                    break
        raise
    if mutation_pending:
        first_clear_error: BaseException | None = None
        clear_cause: BaseException | None = None
        clear_succeeded = False
        for _attempt in range(2):
            try:
                _clear_confirmed_mutation(handle, endpoint_name)
            except BaseException as clear_exc:
                if first_clear_error is None:
                    first_clear_error = clear_exc
                else:
                    first_clear_error, clear_cause = reconcile_error(
                        first_clear_error,
                        clear_exc,
                        "confirmed RPC latch clear retry failed",
                    )
            else:
                clear_succeeded = True
                break
        if (
            first_clear_error is not None
            and not isinstance(first_clear_error, Exception)
        ):
            # Cancellation outranks an earlier ordinary clear failure once
            # the retry has made the completed RPC's latch terminal.
            raise_with_distinct_cause(first_clear_error, clear_cause)
        if not clear_succeeded and first_clear_error is not None:
            # Both attempts failed: raise the first ordinary failure.
            raise_with_distinct_cause(first_clear_error, clear_cause)
    if endpoint_name in ("load_model", "load_uncond_model"):
        from .actor.model_store import request_artifact_identity

        unet_name = args[0] if args else kwargs["unet_name"]
        lora_stack = args[2] if len(args) > 2 else kwargs.get("lora_stack")
        mesh_safety.assert_artifact_parity(
            values, [request_artifact_identity(unet_name, lora_stack)])
    elif endpoint_name == "artifact_identity":
        mesh_safety.assert_artifact_parity(values)
    return values


def latch_ambiguous_mutation(
    handle: Any,
    endpoint_name: str,
    timeout_s: float,
    exc: BaseException,
    *,
    logger: Any = log,
) -> None:
    """Fail closed when a mutation may still be executing remotely."""
    with handle.lock:
        state = handle.setup_cleanup_state
        if (state is None or (
                state.outcome is mesh_setup.SetupCleanupOutcome.IN_PROGRESS
                and state.phase == f"{endpoint_name} RPC completion")):
            handle.setup_cleanup_state = mesh_setup.cleanup_failure(
                int(getattr(handle, "setup_generation", 0)),
                f"{endpoint_name} RPC completion",
                float(timeout_s),
                exc,
            )
    try:
        logger.error(
            "%s RPC completion is ambiguous (%r); the mesh is DIRTY and must "
            "be recycled before any more render or residency work",
            endpoint_name,
            exc,
        )
    except BaseException as log_exc:
        # The state publication is the safety boundary; observability must not
        # replace the original RPC failure after DIRTY is durable.
        safe_note(exc, "ambiguous RPC logging also failed", log_exc)


def _clear_confirmed_mutation(handle: Any, endpoint_name: str) -> None:
    """Clear only this RPC's pessimistic latch after a confirmed outcome."""
    with handle.lock:
        state = handle.setup_cleanup_state
        if (state is not None
                and state.outcome is mesh_setup.SetupCleanupOutcome.IN_PROGRESS
                and state.phase == f"{endpoint_name} RPC completion"):
            handle.setup_cleanup_state = None


def verify_request_artifacts(
    handle: Any,
    request: dict,
    worker_index: int | None = None,
    *,
    deadline: float | None = None,
) -> None:
    """Verify request artifacts against the selected READY setup generation."""
    from . import accuracy_waiver, consent_stack_identity, dual_bake_wait

    guard = dual_bake_wait.active(handle, deadline) if deadline is not None else None
    if dual_bake_wait.has_proof(request) and guard is None:
        raise mesh_safety.ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual proof requires a bounded collective dispatch." + refusal.BINDING_ALTERNATIVE))
    if guard and (guard.request is not request or worker_index is not None):
        raise mesh_safety.ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual parity request changed." + refusal.BINDING_ALTERNATIVE))
    # Cache check before any disk I/O: a marker hit means this exact request
    # already proved parity in this setup generation. Worker sample() still
    # derives fresh local identity and refuses drift after marker publication.
    residency_grant = request.get("_dgxm_fleet_residency_grant")
    normal_grant = request.get("_dgxm_normal_residency_grant")
    artifact_binding = request.get("_dgxm_artifact_binding")
    has_waivers = (
        accuracy_waiver.REQUEST_KEY in request
        or accuracy_waiver.EXTRA_REQUEST_KEY in request
        or consent_stack_identity.has_dispatch_waivers(request.get("_dgxm_render_id"))
    )
    marker = request.get("_dgxm_artifact_preflight")
    # Read once: the marker names the generation this proof ran under, so a
    # setup that lands during the proof leaves the next dispatch to prove again.
    proved_generation = handle.setup_generation
    if (guard is None and residency_grant is None and normal_grant is None
            and artifact_binding is None and not has_waivers and marker == {
        "generation": proved_generation,
        "worker_index": worker_index,
    }):
        return
    specs = [request["model"]]
    if request.get("uncond_model"):
        specs.append(request["uncond_model"])
    from .actor.model_store import request_artifact_identity

    expected = []
    for spec in specs:
        if guard:
            guard.current()
        expected.append(request_artifact_identity(spec["unet_name"], spec.get("loras")))
        if guard:
            guard.current()
    mesh_safety.assert_request_artifact_binding(request, expected)
    consent_stack_identity.assert_dispatch_waivers(request, expected)
    active_worker_args = dict(getattr(handle, "active_worker_args", {}) or {})
    mesh_safety.assert_normal_render_residency_mode(
        request, active_worker_args)
    if request.get("_dgxm_fleet_job") or residency_grant is not None:
        # A stock job carries no grant, so it needs no Gate context: a pair on
        # two builds loses Gate authority, not stock residency (worker_runtime.py).
        expected_context = None if residency_grant is None else {
            "capability": mesh_safety.FLEET_RESIDENCY_CAPABILITY,
            "rank_world": 1,
            "worker_args": active_worker_args,
            **mesh_safety.physical_capability_context(handle),
        }
        # Authorization and parity are separate obligations. Bind the current
        # bytes/combo/policy to the grant, then prove selected-worker parity.
        mesh_safety.assert_fleet_residency_grant(
            request,
            expected,
            effective_worker_args=active_worker_args,
            expected_context=expected_context,
            rank_world=1,
        )
    if normal_grant is not None:
        policy = request.get("_dgxm_normal_policy")
        if not isinstance(policy, dict):
            raise RuntimeError("normal-render request has no pinned policy snapshot")
        setup_key = getattr(handle, "setup_key", None)
        if (not isinstance(setup_key, tuple) or len(setup_key) < 2
                or setup_key[-2] != policy.get("attention")
                or setup_key[-1] != policy.get("sync_ulysses")):
            raise RuntimeError(
                "normal-render Gate policy no longer matches the READY setup")
        physical = mesh_safety.physical_capability_context(handle)
        active_topology = getattr(handle, "topology", None)
        driver_topology = {
            name: getattr(active_topology, name)
            for name in ("ulysses", "ring", "cfg", "dp", "fsdp")
        }
        expected_context = {
            "worker_args": active_worker_args,
            "mesh_mode": physical["mesh_mode"],
            "config_source": physical["config_source"],
            "config_fingerprint": physical["config_fingerprint"],
            "world": physical["physical_world"],
            "hosts": physical["hosts"],
            "gpus_per_host": physical["gpus_per_host"],
            "runtime": physical["runtime"],
            "topology_preset": policy.get("topology_preset"),
            "attention": policy.get("attention"),
            "sync_ulysses": policy.get("sync_ulysses"),
            "resolved_topology": driver_topology,
            "resolved_attention": request.get("sage_kernel"),
        }
        from .fsdp_proof_scope import topology_requires_fsdp_proof

        if topology_requires_fsdp_proof(
            driver_topology,
            request["model"].get("loras"),
        ):
            from .fsdp_proof_scope import FSDP_PROOF_SCOPE

            expected_context["proof_scope"] = FSDP_PROOF_SCOPE
        mesh_safety.assert_normal_render_residency_grant(
            request,
            expected,
            effective_worker_args=active_worker_args,
            expected_context=expected_context,
            rank_world=int(getattr(handle, "world", 0) or 0),
            setup_generation=int(proved_generation),
            setup_key=tuple(setup_key),
            worker_args_key=tuple(getattr(handle, "worker_args_key", ()) or ()),
            worker_topology=driver_topology,
        )
    driver_exit.refuse_new_call()  # the per-actor proof below sends directly
    if guard:
        results = dual_bake_wait.parity(guard, specs, expected)
    elif worker_index is None:
        # Collective render: every participant proves parity before collectives.
        results = handle.call_all("artifact_identity", specs, timeout_s=120)
    else:
        # Fleet WORLD=1 jobs verify only the actor that executes this request.
        coords = {"gpus": worker_index % handle.gpus_per_host}
        if "hosts" in list(handle.workers.extent.labels):
            coords["hosts"] = worker_index // handle.gpus_per_host
        worker = handle.workers.slice(**coords)
        try:
            result = handle._await_or_evict(
                worker.artifact_identity.call_one(specs), timeout_s=120)
        except BaseException as exc:
            from . import worker_box

            worker_box.name(exc, handle, worker_index)
            raise
        results = [result]
    mesh_safety.assert_artifact_parity(results, expected)
    consent_stack_identity.assert_dispatch_waivers(request, expected)
    if guard:
        guard.current()
    request["_dgxm_artifact_sets"] = expected
    if guard and "_dgxm_artifact_sets" not in guard.keys:
        guard.pin(request, (*guard.keys, "_dgxm_artifact_sets"))
    request["_dgxm_artifact_preflight"] = {
        "generation": proved_generation,
        "worker_index": worker_index,
    }
