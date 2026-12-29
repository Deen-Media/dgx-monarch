"""The eager half of a render: assemble the request, then dispatch it.

One submission from the caller's model and latent to a published
``PendingRender``: adoption-context claim, packed-model binding, topology
resolution, the persisted quarantine, normal-render authorization, setup, the
wire request, progress, and the sample dispatch itself, all under the one
interruption-safe ownership guard in ``nodes/submit_guard``.

Every name this path needs from ``nodes/common`` is imported per call, not at
module scope. That keeps the module graph acyclic, and it keeps one seam per
name: the binder already defaults its liveness check to ``common.ensure_live``,
so resolving the direct calls anywhere else would let one render see two
different functions.
"""
from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import partial
from typing import TYPE_CHECKING, cast

from .. import cancel_landing, mesh_setup, reconcile_running, restart_reattach, runtime_observer, vae_decode_relief
from ..adoption_evidence import (
    CONTEXT_REQUEST_KEY as _ADOPTION_CONTEXT_REQUEST_KEY,
)
from ..adoption_evidence import (
    claim_active_context as _claim_adoption_context,
)
from ..adoption_evidence import (
    consume_context_claim as _consume_adoption_context_claim,
)
from ..adoption_evidence import (
    context_sha256 as _adoption_context_sha256,
)
from ..adoption_evidence import (
    render_id_sha256 as _adoption_render_id_sha256,
)
from ..adoption_evidence import (
    request_sha256 as _adoption_request_sha256,
)
from ..delivery_faults import WorkerDeliveryError
from ..log import get_logger
from ..mesh import MeshHandle, mark_defunct_on_supervision_failure
from ..old_model import OldModelRefusal
from ..progress import ProgressReceiver
from ..transfer import pack_latent
from . import (
    attention_waiver_preflight,
    cfg_pair_notice,
    consent_waiver,
    model_patch_preflight,
    old_model_clear,
    refusal_lead,
    render_preflight,
    render_rows,
    residency_record,
)
from .abandoned_heal import HealOutcome, heal_abandoned_wedge_once
from .gate_dual import forced_stock_state
from .gate_identity import (
    authorize_normal_render,
    model_for_request,
    model_with_worker_overrides,
)
from .in_place_bake_permission import IN_PLACE_BAKE_PROVEN
from .in_place_bake_permission import stamp as stamp_in_place_bake_permission
from .pending import PendingRender, PendingRenderHandoff
from .reattach_retry import _REATTACH_FACTS  # noqa: F401  (read inside a retry)
from .reattach_retry import NO_REATTACH as _NO_REATTACH  # noqa: F401  (the finish record's keys)
from .reattach_retry import attempt_after_restart as _attempt_after_restart
from .reattach_retry import reattach_facts as _reattach_facts
from .render_quarantine import _enforce_persisted_quarantine
from .render_result import _finish_render
from .render_session import (
    RetiredRenderHandleError,
    active_render_session,
    claim_render_session,
)
from .render_validation import validate_render_topology
from .resolved_topology import telemetry_facts
from .submit_guard import SubmitRenderGuard as _SubmitRenderGuard
from .submit_guard import raise_if_cancelled, run_guarded_submit

if TYPE_CHECKING:
    from ..topology import Topology
    from .common import MeshSpec, ModelSpec

log = get_logger(__name__)

_latent_without_topology_metadata = render_preflight.latent_without_topology_metadata
_UNCLAIMED_ADOPTION_CONTEXT = object()
_REF_PREFLIGHT = "_dgxm_krea2_ref_preflight"  # the driver's reference-image reading
# Render lifetime: set only while a RenderPipeline submit runs, and reset when
# that submit returns. It collects the pipeline's earlier results, whose sample
# leases would otherwise refuse this dispatch's setup change.
_COLLECT_BEFORE_SETUP_CHANGE: ContextVar[Callable[[], None] | None] = ContextVar(
    "dgxm_collect_before_setup_change", default=None)
@contextmanager
def collect_before_setup_change(collect: Callable[[], None]) -> Iterator[None]:
    """Let the submits inside this block collect the caller's earlier results
    when their dispatch needs a different setup from the live one."""
    token = _COLLECT_BEFORE_SETUP_CHANGE.set(collect)
    try:
        yield
    finally:
        _COLLECT_BEFORE_SETUP_CHANGE.reset(token)


def _setup_changes(handle: object, topo: Topology, spec: MeshSpec) -> bool:
    """Whether ``ensure_setup`` for this dispatch changes the live setup.

    The same two comparisons ``MeshHandle.ensure_setup`` makes: the process
    group shape, then the worker settings with the cluster base layer merged
    in. Either change refuses while any sample lease is live. A key that a
    failed policy push cleared reads as a change, as it does there.
    """
    if not isinstance(handle, MeshHandle):
        return False
    shape = mesh_setup.nccl_setup_key(topo, spec.attention, spec.sync_ulysses)
    wanted = handle._worker_args_key(handle.effective_worker_args(spec.worker_args))
    with handle.lock:
        return handle.setup_key != shape or handle.worker_args_key != wanted


def _collect_earlier_results_before_setup_change(
    handle: object, topo: Topology, spec: MeshSpec,
) -> None:
    """Collect a pipeline's in-flight results before this dispatch changes setup.

    A per-combination quarantine gives a failed checkpoint stock settings
    while another checkpoint on the same Init node keeps the risky ones, so
    two dispatches in one pipeline can need different worker settings. The
    earlier render's result lease would make the change refuse, so the
    pipeline collects it first, the way it does before a ceremony.
    """
    collect = _COLLECT_BEFORE_SETUP_CHANGE.get()
    if collect is not None and _setup_changes(handle, topo, spec):
        collect()


def submit_render(model: ModelSpec, request: dict, latent: dict, cfg_value: float | None,
                  steps_hint: int, seq: int = 0, depth: int = 1, progress_on_step=None,
                  handoff: PendingRenderHandoff | None = None, *,
                  _claimed_adoption_context: object = (
                      _UNCLAIMED_ADOPTION_CONTEXT)) -> PendingRender:
    """Eager half of a render under one interruption-safe ownership guard."""
    # Claims are one-shot: consume once, up front, so a healed retry reuses the
    # same evidence. A second claim of the active scope or a second consume of
    # a caller's claim raises ResidentAdoptionEvidenceError.
    adoption_context = _consume_adoption_context_claim(
        _claim_adoption_context()
        if _claimed_adoption_context is _UNCLAIMED_ADOPTION_CONTEXT
        else _claimed_adoption_context)

    guards: list[_SubmitRenderGuard] = []
    # A Pipeline or Gate session is pinned to the mesh it opened on, so only a submit that owns its
    # session may replace that mesh mid-render; the reset below ends a Pipeline's binding first.
    inherited = active_render_session() is not None
    # The sampler's equal-pair and reference-image readings, which each attempt's
    # body pops off the request so no Worker sees them; held here so a healed
    # retry still has them (nodes/cfg_pair_notice.py, render_preflight.py).
    held = {key: request.pop(key) for key in (cfg_pair_notice.REQUEST_KEY, _REF_PREFLIGHT)
            if request.get(key) is not None}

    def attempt() -> PendingRender:
        guard = _SubmitRenderGuard()
        guards.append(guard)
        request.update(held)

        def body() -> PendingRender:
            return _submit_render_guarded(
                model, request, latent, cfg_value, steps_hint, seq, depth,
                progress_on_step, handoff, guard,
                adoption_context=adoption_context)

        def on_failure(exc: BaseException) -> None:
            residency_record.failed(guard.residency)
            runtime_observer.submission_failed(guard, exc)
            # A first attempt's full restart goes unevicted to heal or refuse_pinned below.
            if (guard.dispatch_started and guard.handle is not None and isinstance(exc, Exception)
                    and not (restart_reattach.heals_unevicted(exc) and len(guards) == 1)):
                with reconcile_running.unless_quote_refused(exc):  # a refused quote never waits
                    mark_defunct_on_supervision_failure(guard.handle, exc)

        try:
            return run_guarded_submit(guard, body, on_failure)
        except Exception as exc:
            raise_if_cancelled(guard.handle, exc, inherited=inherited)
            raise

    with getattr(cfg_pair_notice, "submission_scope", nullcontext)():
        try:
            return attempt()
        except mesh_setup.LifecycleBusyError as exc:
            # Heal the fleet that refused, guard.handle. After a recycle the Init
            # node's cached handle stays retired with its abandoned count, while
            # ensure_live dispatches on a newer fleet. Every busy refusal here
            # follows the guard's publication of that fleet, so ``refused`` is
            # None only under test doubles. The retry starts from ``model`` again.
            refused = guards[-1].handle
            if not _heal_abandoned_wedge_once(
                    model if refused is None
                    else render_preflight._model_with_bound_handle(model, refused),
                    exc):
                raise
            return attempt()
        except WorkerDeliveryError as exc:
            if inherited:
                restart_reattach.refuse_pinned(guards[-1].handle, exc)
            return _attempt_after_restart(
                attempt, guards[-1].handle, exc, model, request, latent)
        except OldModelRefusal as exc:
            # Always clear and retry: one clear, then one attempt on a fresh fleet,
            # whose refusal is not caught here.
            refused = guards[-1].handle or getattr(getattr(model, "mesh", None), "handle", None)
            if not old_model_clear.clear_for_retry(refused, exc, inherited=inherited):
                raise
            return attempt()


def _heal_abandoned_wedge_once(model: ModelSpec, exc: BaseException) -> bool:
    """Reset and retry once when abandoned leases are the only dispatch blocker.

    ``model`` comes bound to the fleet whose dispatch refused. The heal itself
    lives in ``nodes/abandoned_heal``, which Fleet shares.
    Other busy states and unconfirmed stops still raise; active work is never
    interrupted (docs/TROUBLESHOOTING.md #87).
    """
    handle = getattr(getattr(model, "mesh", None), "handle", None)
    return heal_abandoned_wedge_once(
        handle, blocker=f"dispatch raises {type(exc).__name__}",
        then="retrying this submit on the new fleet") is HealOutcome.HEALED


def _submit_render_guarded(
    model: ModelSpec,
    request: dict,
    latent: dict,
    cfg_value: float | None,
    steps_hint: int,
    seq: int,
    depth: int,
    progress_on_step,
    handoff: PendingRenderHandoff | None,
    guard: _SubmitRenderGuard,
    *,
    adoption_context: dict | None = None,
) -> PendingRender:
    """Build and publish a PendingRender while ``guard`` owns every handoff."""
    from .common import (
        _AUTO_GATE_ACTIVE,
        _bind_packed_render_model,
        _process_gate_verdict,
        _resolve_topology_for_latent,
        ensure_live,
        resolve_sample_attention,
    )

    model, bound_handle = _bind_packed_render_model(
        model, latent, cfg_value)
    ref_summary = request.get("_dgxm_krea2_ref_preflight")
    equal_pair = bool(request.pop(cfg_pair_notice.REQUEST_KEY, False))
    for internal_key in (
        "_dgxm_normal_residency_grant",
        "_dgxm_normal_policy",
        "_dgxm_normal_residency_mode",
        "_dgxm_artifact_sets",
        "_dgxm_artifact_preflight",
        "_dgxm_krea2_ref_preflight",
        "_dgxm_cancel_reply",
        _ADOPTION_CONTEXT_REQUEST_KEY, IN_PLACE_BAKE_PROVEN,
    ):
        request.pop(internal_key, None)
    model = model_for_request(model, request)
    spec = model.mesh
    handle = (bound_handle if bound_handle is not None
              else ensure_live(spec.handle))
    guard.handle = handle
    vae_decode_relief.note_serving(handle)  # a decode priced above its reading asks this fleet for idle pools
    if isinstance(handle, MeshHandle) and handoff is None:
        raise ValueError(
            "real render submission requires a caller-owned "
            "PendingRenderHandoff before any session or sample side effect")

    try:
        session, owns_session = claim_render_session(handle, guard.candidate)
    except RetiredRenderHandleError:
        # Supervision may retire the handle after the first ensure_live()
        # result but before the session claim linearizes.  A direct submit's
        # still-unbound candidate can safely resolve exactly once more.  An
        # inherited pipeline session cannot span handles and its second claim
        # therefore fails closed with ConcurrentRenderSessionError.
        refreshed_model, refreshed_handle = _bind_packed_render_model(
            model, latent, cfg_value)
        if refreshed_handle is not None:
            model = refreshed_model
            spec = model.mesh
            handle = refreshed_handle
        else:
            handle = ensure_live(handle)
        guard.handle = handle
        session, owns_session = claim_render_session(handle, guard.candidate)
    session_close = session.close if owns_session else None
    with session.activate():
        world = int(getattr(handle, "world", getattr(spec, "world", 1)))
        resolved = _resolve_topology_for_latent(
            model, latent, cfg_value, world)
        topo, sage, reason = resolved
        cfg_pair_notice.announce(model, topo, equal_pair)
        render_preflight.preflight_krea2_reference_latents(model, ref_summary, topo)
        model_patch_preflight.preflight_moss_image_reference_images(model, ref_summary, topo)
        model_patch_preflight.preflight_moss_image_attention_bias(model, request, topo)
        model_patch_preflight.preflight_flux_views(model, request, topo)
        render_preflight.preflight_minimax_h3_topology(model, topo)
        model_patch_preflight.preflight_model_patches(model, topo, {**request, "latent": latent})
        model_patch_preflight.preflight_h3_sigma_shift(model, request, latent)
        sample_attention = resolve_sample_attention(spec.attention, sage)
        render_preflight.preflight_sol_attention(model, topo, sample_attention, handle)
        validate_render_topology(model, topo, latent["samples"], request, latent.get("batch_index"))
        attention_waiver_preflight.preflight_attention_waivers(model, request, topo, sample_attention, world)
        # A known FAIL quarantines this combination's dispatch only: the clone
        # carries its levers off, and the graph's shared policy dict keeps what
        # other checkpoints on the same Init node asked for.
        model = _enforce_persisted_quarantine(
            model,
            handle,
            resolved_topology=topo,
            resolved_attention=sample_attention,
            uncond=request.get("uncond_model"),
        ) or model
        authorization = authorize_normal_render(
            model, handle, uncond_model_request=request.get("uncond_model"),
            gate_active=bool(getattr(_AUTO_GATE_ACTIVE, "on", False)),
            session_verdict=_process_gate_verdict,
            resolved_topology=topo,
            resolved_attention=sample_attention,
        )
        refusal_lead.note_if_slab_dropped(
            model.mesh.worker_args, authorization.worker_args, state=forced_stock_state(request, topo, spec),
            handle=handle, attention=sample_attention, models=(authorization.model_request, request.get("uncond_model")))

        # Under comfy-managed residency a dual-model request runs no ceremony
        # (nodes/gate_dual.py), so a blocked ceremony is not what refuses it.
        # The generic refusal, which names the second model, answers it.
        if request.get("uncond_model") is None:
            consent_waiver.assert_ceremony_not_blocked(
                model, handle, authorization)
        # The permission reads the graph's own policy (after any FAIL quarantine), never the stock
        # fallback that authorization can take: that one turns both switches off for any graph.
        requested_model, model = model, model_with_worker_overrides(
            model, authorization.worker_args, handle=handle)
        stamp_in_place_bake_permission(  # only an exact gate PASS lets a Worker bake a classic stack in place
            request, requested_model, handle, resolved_topology=topo, resolved_attention=sample_attention)
        spec = model.mesh
        topology_label = topo.describe()
        log.info("render topology: %s (%s)", topology_label, reason)
        _collect_earlier_results_before_setup_change(handle, topo, spec)
        setup_token = mesh_setup.ensure_request_setup(
            handle, topo, spec.attention, spec.sync_ulysses, spec.worker_args)
        # The setup, or a heal before this attempt, may have dropped a DiT the price credited.
        render_preflight.price_again_after_drop(model, request, latent)
        expected_adoption_context_sha256 = None
        expected_adoption_setup_generation = None
        if adoption_context is not None:
            expected_adoption_context_sha256 = _adoption_context_sha256(
                adoption_context)
            expected_adoption_setup_generation = getattr(
                setup_token, "generation", None)
            if (
                type(expected_adoption_setup_generation) is not int
                or expected_adoption_setup_generation < 0
            ):
                raise RuntimeError(
                    "resident-adoption setup generation is unavailable")
        request["model"] = authorization.model_request
        request["latent"] = pack_latent(_latent_without_topology_metadata(latent))
        request["sage_kernel"] = sample_attention
        request["sync_ulysses"] = spec.sync_ulysses
        request["render_seq"] = int(seq)
        request["pipeline_depth"] = int(depth)
        request["_dgxm_render_id"] = render_id = uuid.uuid4().hex
        request["_dgxm_cancel_reply"] = True
        # Publish the retirement authority before the stamp can take an audit
        # slot (SubmitRenderGuard.__init__ says why). A healed retry mints a
        # fresh id and never returns to this one.
        guard.render_id = render_id
        consent_waiver.stamp_request(request, model, topo, world, render_id)
        request["_dgxm_normal_residency_mode"] = authorization.residency_mode
        if adoption_context is not None:
            request[_ADOPTION_CONTEXT_REQUEST_KEY] = adoption_context
        if authorization.residency_grant is not None:
            setup_token = cast(mesh_setup.SetupToken, setup_token)
            grant = dict(authorization.residency_grant)
            grant.update(
                setup_generation=setup_token.generation,
                setup_key=setup_token.key,
                worker_args_key=setup_token.worker_args_key,
                worker_topology={
                    "ulysses": topo.ulysses,
                    "ring": topo.ring,
                    "cfg": topo.cfg,
                    "dp": topo.dp,
                    "fsdp": topo.fsdp,
                },
            )
            request["_dgxm_normal_residency_grant"] = grant
            request["_dgxm_normal_policy"] = {
                "topology_preset": spec.topology_preset,
                "attention": spec.attention,
                "sync_ulysses": spec.sync_ulysses,
            }

    timeout = render_rows.sample_deadline_s(model, request, latent, topo, steps_hint, cfg_value)
    from ..telemetry import render_progress

    # What the finished render's summary records beside its wall time: the
    # topology it ran, the auto facts behind it and the kernel it used.
    progress_meta = {
        "model": model.unet_name, "topology": topology_label,
        "attention": sample_attention, **telemetry_facts(resolved),
        **_reattach_facts()}
    # Publish the cleanup intent before either helper can start background
    # work and then lose its return value to an asynchronous exception.
    guard.telemetry_started = True
    render_progress.start(
        steps_hint, progress_meta, token=guard.telemetry_token)
    monitor = cancel_landing.Monitor(handle, render_id)
    progress = ProgressReceiver(
        steps_hint, on_step=progress_on_step, step_token=guard.telemetry_token,
        on_cancel=monitor)
    guard.progress = progress
    progress.__enter__()

    execution_scope = runtime_observer.prepare(request)
    with session.activate():
        future = mesh_setup.prepare_sample(handle, setup_token)
        guard.future = future
        if future is not None:
            monitor.bind(future)
            session.track(future)
        guard.dispatch_started = True
        with residency_record.publication() as owner:
            guard.residency = residency_record.dispatched(
                residency_record.render_slots(request, topo, handle=handle), owner=owner, fleet=handle)
        from .. import consent_observe
        from .gate_identity import gate_capability_context, resolve_effective_worker_args

        try:
            eff_args = resolve_effective_worker_args(
                model, handle, requested_worker_args=authorization.worker_args)
            observe_cap_ctx: dict[str, object] | None = gate_capability_context(
                model, handle, effective_worker_args=eff_args,
                resolved_topology=topo, resolved_attention=sample_attention)
        except Exception:
            observe_cap_ctx = None
        with consent_observe.dispatch_capability_context(observe_cap_ctx):
            submitted = mesh_setup.submit_sample(handle, request, progress.port, setup_token, future)
        if future is None:
            future = submitted
            guard.future = future
            session.track(future)
        elif submitted is not future:
            raise RuntimeError("sample dispatch replaced its prepared authority")

    execution_scope = runtime_observer.dispatch(request, handle, topo, execution_scope)
    # The collector notes the sampler wall under this render's token, so a
    # pipelined render in flight beside it cannot publish the wall as its own.
    finish_render = partial(
        _finish_render,
        telemetry_token=guard.telemetry_token,
        expected_render_id=render_id,
    )
    if adoption_context is not None:
        if expected_adoption_context_sha256 is None or expected_adoption_setup_generation is None:
            raise RuntimeError("resident-adoption driver expectations are unavailable")
        finish_render = partial(
            finish_render,
            expected_adoption_context_sha256=expected_adoption_context_sha256,
            expected_adoption_request_sha256=_adoption_request_sha256(
                request, expected_context_sha256=expected_adoption_context_sha256),
            expected_adoption_render_id_sha256=_adoption_render_id_sha256(render_id),
            expected_adoption_setup_generation=expected_adoption_setup_generation,
        )
    finish_render = partial(runtime_observer.finish, execution_scope, finish_render)
    pending = PendingRender(
        handle, future, progress, topo, latent, timeout, render_id, finish_render,
        session_close=session_close, telemetry_token=guard.telemetry_token,
        execution_scope=execution_scope, residency_mode=authorization.residency_mode,
        capability_context=observe_cap_ctx)
    pending.residency = guard.residency
    guard.pending = pending
    guard.candidate.close()
    guard._candidate_cleaned = True
    if handoff is not None:
        handoff.publish(pending)
    guard.transferred = True
    return pending
