"""Fleet throughput: independent world-1 renders spread across every GPU.

Jobs come from prompt lines encoded by CLIP, CONDITIONING on ``positive``, or
both. Negatives broadcast when single or match the job count. Job i renders
with seed ``noise_seed + i``; results return in prompt order.
"""
from __future__ import annotations

import copy
import threading
import uuid

from .. import (
    box_names,
    cancel_landing,
    mesh_setup,
    native_return_latch,
    runtime_observer,
    sampling_contract,
    telemetry_fleet,
)
from ..constants import MODEL_TYPE, NODE_CATEGORY
from ..log import get_logger
from ..mesh import ensure_live, mark_defunct_on_supervision_failure
from ..progress import ProgressReceiver
from ..topology import Topology
from ..transfer import pack_latent, read_latent_result
from ..transfer_utils import (
    prefer_error,
    raise_with_distinct_cause,
    reconcile_error,
    safe_note,
)
from . import cogvideo_sampling, consent_waiver, fleet_price, model_patch_preflight, render_rows
from .abandoned_heal import HealOutcome, heal_abandoned_wedge_once
from .common import ModelSpec, conditioning_for_wire
from .fleet_cleanup import (
    _cancel_fleet_pending,
    _close_fleet_progress,
    _close_session_preserving_primary,
    _drain_fleet_collections,
    _FleetPending,
    _raise_if_cancelled,
    _retire_fleet_audit,
    _retire_fleet_future,
)
from .fleet_jobs import MAX_FLEET_JOBS as MAX_FLEET_JOBS
from .fleet_jobs import WaveResidency, build_jobs, step_bar
from .fleet_policy import _fleet_worker_policy as _fleet_worker_policy
from .fleet_policy import _FleetAuthorization as _FleetAuthorization
from .gate_quarantine_scope import restore_requested_levers
from .refusal_lead import lead_with_refusal
from .render_preflight import (
    latent_without_topology_metadata as _latent_without_topology_metadata,
)
from .render_preflight import (
    preflight_sol_sequence_parallel as _preflight_sol_sequence_parallel,
)
from .render_quarantine import _enforce_persisted_quarantine
from .render_session import RenderSession
from .samplers import _aggregate_render_outputs, _sampler_names, _scheduler_names

log = get_logger(__name__)


def _collect_fleet_wave(handle, pending: list, results: list, timeout_s: float,
                        job_count: int, *, job_outputs: list | None = None,
                        latent_template: dict | None = None,
                        source_latent: dict | None = None,
                        abort_event: threading.Event | None = None,
                        aborted: bool = False,
                        abort_timeout_s: float | None = None) -> None:
    """Drain every submitted job and close every progress receiver."""
    for index, item in enumerate(list(pending)):
        if not isinstance(item, _FleetPending):
            job_index, future, progress, *metadata = item
            pending[index] = _FleetPending(
                job_index, future, progress, metadata[0] if metadata else None)

    work_error: BaseException | None = None
    cleanup_error: BaseException | None = None
    surface_error: BaseException | None = None

    def record(current, candidate, label):
        nonlocal surface_error
        surface_error = prefer_error(surface_error, candidate, label)
        return prefer_error(current, candidate, label)

    def prepare(item, result):
        if result.get("latent") is None:
            raise RuntimeError(
                f"fleet job {item.job_index} returned no latent ({result})")
        guard = (item.future,) if isinstance(item.future, mesh_setup.SetupBoundFuture) else ()
        latent_out = runtime_observer.fleet_read(item, native_return_latch.typed_read,  # #115 on a latched fault
            read_latent_result, result["latent"], *guard)
        item.consumed = item.progress.rendered = True
        if job_outputs is not None:
            output = {**(latent_template or {}), "samples": latent_out}
            extra = result.get("latent_extra")
            if extra is not None and not isinstance(extra, dict):
                raise RuntimeError("fleet worker latent_extra must be a mapping")
            if isinstance(extra, dict) and "batch_index" in extra:
                output["batch_index"] = extra["batch_index"]
            stamps = consent_waiver.prepare_result_stamps(
                [result], source_latent, strict=True, expected_run_id=item.render_id)
        else:
            output, stamps = None, None
        return result, latent_out, output, stamps

    def publish(item, prepared):
        result, latent_out, output, stamps = prepared
        results[item.job_index] = latent_out
        if job_outputs is not None:
            job_outputs[item.job_index] = consent_waiver.publish_result_stamps(
                output, stamps, expected_run_id=item.render_id)
        # Recorded with the job's output: a rejected reply leaves its telemetry row open.
        telemetry_fleet.fleet_jobs.record_job(item.job_index, item.rank, result)
        if item.residency is not None:
            item.residency.confirm(item.rank, result)
        runtime_observer.fleet_result(item, result)
        log.info(
            "fleet job %d/%d done on %s rank %s in %.1fs", item.job_index + 1,
            job_count, result.get("host"), result.get("rank"),
            result.get("sample_s", -1))

    def classify(item, exc):
        from .pending import typed_worker_refusal

        try:
            item.refused = typed_worker_refusal(exc)
        except BaseException as refusal_exc:
            safe_note(exc, "fleet typed-refusal inspection failed", refusal_exc)
        runtime_observer.fleet_failed(item, exc)

    def settle(item):
        nonlocal cleanup_error

        for completed_attr, callback, label in (
            ("audit_retired", lambda: _retire_fleet_audit(item.render_id),
             "fleet render audit retirement failed"),
            ("retired", lambda: _retire_fleet_future(
                item.future, consumed=(item.consumed or item.refused) and not getattr(item, "timed_out", False)),
             "fleet lease retirement failed"),
            ("progress_closed", lambda: _close_fleet_progress(item.progress),
             "fleet progress cleanup failed"),
        ):
            if getattr(item, completed_attr):
                continue
            stage_error: BaseException | None = None
            for _attempt in range(2):
                try:
                    candidate = callback()
                    if candidate is None:
                        setattr(item, completed_attr, True)
                except BaseException as helper_exc:
                    candidate = helper_exc
                else:
                    if candidate is None:
                        break
                stage_error = prefer_error(stage_error, candidate, f"{label} retry failed")
            if stage_error is not None and (
                not getattr(item, completed_attr)
                or not isinstance(stage_error, Exception)
            ):
                cleanup_error = record(cleanup_error, stage_error, label)
        runtime_observer.fleet_settled(item)

    for _item, exc, label in _drain_fleet_collections(
        handle, list(pending), timeout_s, prepare, publish, classify, settle,
        abort_event=abort_event, aborted=aborted, abort_timeout_s=abort_timeout_s,
    ):
        work_error = record(work_error, exc, label)
    for item in list(pending):
        settle(item)

    pending[:] = [
        item for item in pending
        if not (item.retired and item.audit_retired and item.progress_closed)
    ]
    first_error = work_error
    if surface_error is not None and not isinstance(surface_error, Exception):
        first_error = surface_error
    elif cleanup_error is not None:
        first_error = prefer_error(
            first_error, cleanup_error, "fleet wave cleanup also failed")
    if first_error is not None:
        if isinstance(first_error, Exception):
            try:
                mark_defunct_on_supervision_failure(handle, first_error)
            except BaseException as supervision_exc:
                safe_note(
                    first_error, "fleet supervision publication failed",
                    supervision_exc)
        raise first_error


class DGXMonarchFleetKSampler:
    """One independent render per GPU: prompts in, ordered latent batch out."""

    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL_TYPE,),
                "clip": ("CLIP",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "prompts": ("STRING", {"multiline": True, "default": "",
                            "tooltip": "One prompt per line, each its own render. Jobs go to the "
                            "GPUs in turn, one per GPU per wave. Leave it empty if you wire a "
                            "conditioning list into `positive` instead."}),
                "noise_seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff,
                               "tooltip": "Job i renders with seed noise_seed+i."}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "sampler_name": (_sampler_names(),),
                "scheduler": (_scheduler_names(),),
            },
            "optional": {
                "positive": ("CONDITIONING", {"tooltip": "Optional per-job conditioning "
                             "list from a node that outputs a list. With `prompts` also set, "
                             "these jobs come first, then the prompt lines."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latents (prompt order)",)
    FUNCTION = "fleet"
    CATEGORY = NODE_CATEGORY

    @lead_with_refusal
    def fleet(self, model, clip, negative, latent_image, prompts, noise_seed,
              steps, cfg, sampler_name, scheduler, positive=None, unique_id=None):
        # INPUT_IS_LIST: every arg arrives as a list; widgets are 1-element.
        spec: ModelSpec = model[0]
        model_patch_preflight.preflight_shift_node(spec)  # before any dispatch (#128)
        cogvideo_sampling.preflight_unit_input(spec)  # and CogVideoX without its sampling (#160)
        model_patch_preflight.preflight_lora_quant(spec)  # and a refused LoRA pair (#129)
        clip0 = clip[0]
        # Private topology hints are input-only. Fleet bypasses common's
        # normal request/output path, so scrub once here and use this clean
        # LATENT for every job plus the returned batch.
        source_latent = dict(latent_image[0])
        consent_waiver.validate_inherited_stamps(source_latent)
        latent = _latent_without_topology_metadata(source_latent)
        model_patch_preflight.preflight_h3_sigma_shift(spec, {}, latent)  # and the H3 shift (#144)
        prompts_text = prompts[0]
        raw_seed, steps_n = noise_seed[0], int(steps[0])
        cfg_v = float(cfg[0])
        sampler, sched = sampler_name[0], scheduler[0]

        jobs = build_jobs(prompts_text, positive, negative, raw_seed)
        if not jobs:
            raise ValueError("fleet: no jobs; give prompt lines or a conditioning list")
        for job in jobs:
            if job["negative"] is None:
                raise ValueError("fleet: a negative conditioning input is required")
            if job["positive"] is None:
                tokens = clip0.tokenize(job["text"])
                job["positive"] = clip0.encode_from_tokens_scheduled(tokens)

        # Another combination's aborted ceremony proved nothing about this one,
        # so it starts from the levers the graph asked for, as a sampler does.
        restore_requested_levers(spec)
        mesh = spec.mesh
        handle = ensure_live(mesh.handle)
        # Abandoned leases alone would refuse the first dispatch, so heal them
        # once here (docs/TROUBLESHOOTING.md #87). Check the handle Fleet
        # dispatches on: the cached Init handle keeps its count after a
        # recycle. The recycle needs no bound session, and ensure_live then
        # returns the fresh fleet.
        heal = heal_abandoned_wedge_once(
            handle, blocker="Fleet dispatch would raise LifecycleBusyError",
            then="dispatching this Fleet queue on the new fleet")
        if heal is HealOutcome.HEALED:
            handle = ensure_live(handle)
        elif heal is HealOutcome.RECYCLE_FAILED:
            # A failed stop can retire this handle, and a bind would then
            # refuse with a retired-handle error. Raise the dispatch refusal.
            mesh_setup.require_no_abandoned_samples(
                handle, "dispatch another sample")
        session = RenderSession()
        primary: BaseException | None = None
        try:
            # Keep ownership across every wave, including zero-lease gaps.
            session.bind(handle)
            with session.activate():
                spec = _enforce_persisted_quarantine(spec, handle) or spec
                result = self._fleet_bound(
                    spec, latent, jobs, steps_n, cfg_v, sampler, sched, handle,
                    session, source_latent=source_latent)
        except BaseException as exc:
            primary = exc
            raise
        finally:
            cleanup_error: BaseException | None = None
            for _attempt in range(2):
                try:
                    _close_session_preserving_primary(session, primary)
                except BaseException as cleanup_exc:
                    cleanup_error = prefer_error(
                        cleanup_error, cleanup_exc,
                        "fleet session cleanup helper retry failed")
                else:
                    break
            if cleanup_error is not None:
                if primary is None:
                    raise cleanup_error
                winner, cause = reconcile_error(
                    primary, cleanup_error, "fleet session cleanup failed")
                if winner is not primary:
                    raise_with_distinct_cause(winner, cause)
        return result

    def _fleet_bound(self, spec: ModelSpec, latent: dict, jobs: list,
                     steps_n: int, cfg_v: float, sampler: str, sched: str,
                     handle, session: RenderSession, *,
                     source_latent: dict | None = None):
        """Run every fleet wave while one logical render session is bound."""
        mesh = spec.mesh
        from . import attention_waiver_preflight

        _preflight_sol_sequence_parallel(Topology(world=1), mesh.attention)
        attention_waiver_preflight.preflight_attention_waivers(spec, None, Topology(world=1), mesh.attention, 1)
        authorization = _fleet_worker_policy(spec, handle)
        setup_token = mesh_setup.ensure_request_setup(
            handle, Topology(world=1), mesh.attention, mesh.sync_ulysses,
            authorization.worker_args, fleet=True)
        world = handle.world
        telemetry_fleet.open_wave_for(jobs, handle)
        log.info("fleet: %d jobs across %d GPUs (world-1 each, stock single-GPU math)",
                 len(jobs), world)

        on_step = step_bar(steps_n, len(jobs))
        results: list = [None] * len(jobs)
        job_outputs: list = [None] * len(jobs)
        pending: list = []
        local = box_names.local_actor_indices(handle) if authorization.model_request else ()
        residency: WaveResidency
        wave_abort = threading.Event()
        wave_timeout_s = 0.0
        for i, job in enumerate(jobs):
            if i % world == 0:
                wave_abort = threading.Event()
                wave_timeout_s = 0.0
                width = min(world, len(jobs) - i)
                before_lease = fleet_price.preflight(
                    spec, handle, authorization, jobs[i:i + width], local, latent, cfg_v, sampler)
                residency = WaveResidency(local, width, authorization.model_request, handle)
            try:
                progress = None
                future = None
                entry = None
                published = False
                render_id = None
                # Build the request inside the same try as progress setup and
                # dispatch: a custom tensor wrapper or the grant deepcopy may
                # raise BaseException after an earlier job was submitted, and
                # that job's wave must still be drained.
                request = {
                    "kind": "ksampler_advanced",
                    "model": authorization.model_request,
                    "latent": pack_latent(latent),
                    "positive": conditioning_for_wire(job["positive"]),
                    "negative": conditioning_for_wire(job["negative"]),
                    "noise_seed": job["seed"],
                    "steps": steps_n, "cfg": cfg_v,
                    "sampler_name": sampler, "scheduler": sched, "denoise": 1.0,
                    "advanced": {"add_noise": True, "start_at_step": 0,
                                 "end_at_step": None,
                                 "return_with_leftover_noise": False},
                    "sage_kernel": mesh.attention,
                    "sync_ulysses": mesh.sync_ulysses,
                    "render_seq": i, "pipeline_depth": 1,
                    "_dgxm_fleet_job": True,
                    "_dgxm_render_id": uuid.uuid4().hex,
                }
                # The wave waits for every job, so its longest deadline covers all.
                wave_timeout_s = max(wave_timeout_s, render_rows.sample_deadline_s(
                    spec, request, latent, Topology(world=1), steps_n, cfg_v))
                if authorization.residency_grant is not None:
                    request["_dgxm_fleet_residency_grant"] = copy.deepcopy(
                        authorization.residency_grant)
                render_id = request["_dgxm_render_id"]
                consent_waiver.stamp_request(request, spec, Topology(world=1), 1, render_id)
                monitor = cancel_landing.Monitor(handle, render_id)
                def _on_cancel(m=monitor, ev=wave_abort):
                    ev.set()
                    return m()
                progress = ProgressReceiver(
                    steps_n, on_step=on_step(i), track_render=True, leaders=1,
                    on_cancel=_on_cancel)
                progress.__enter__()
                if before_lease is not None:
                    before_lease()
                future = mesh_setup.prepare_sample(handle, setup_token)
                submit_kwargs = mesh_setup.token_kwargs(setup_token)
                if future is not None:
                    monitor.bind(future)
                    session.track(future)
                    submit_kwargs["authority"] = future
                execution_scope = runtime_observer.prepare(request, i)
                residency.dispatch(i % world)
                submitted = handle.submit_sample_to(
                    i % world, request, progress_port=progress.port,
                    **submit_kwargs)
                if future is None:
                    future = submitted
                    session.track(future)
                elif submitted is not future:
                    raise RuntimeError(
                        "fleet sample dispatch replaced its prepared authority")
                entry = _FleetPending(i, future, progress, render_id, i % world, residency=residency)
                entry._execution_scope = runtime_observer.dispatch(request, handle, Topology(world=1), execution_scope)
                pending.append(entry)
                published = True
                telemetry_fleet.fleet_jobs.start_job(i, entry.rank)
                if len(pending) == world or i == len(jobs) - 1:
                    _collect_fleet_wave(
                        handle, pending, results, wave_timeout_s, len(jobs),
                        job_outputs=job_outputs,
                        latent_template=sampling_contract.latent_without_size_tags(latent),
                        source_latent=source_latent, abort_event=wave_abort,
                    )
                    residency.finish()
            except BaseException as exc:
                cleanup_error: BaseException | None = None
                interrupted_entry = locals().get("entry")
                was_published = bool(locals().get("published")) or (
                    interrupted_entry is not None
                    and any(item is interrupted_entry for item in pending)
                )
                interrupted_future = locals().get("future")
                interrupted_progress = locals().get("progress")
                interrupted_render_id = locals().get("render_id")
                for callback, label in (
                    (lambda rid=interrupted_render_id, future=interrupted_future:
                     _cancel_fleet_pending(handle, pending, extra_render_id=rid,
                                           extra_future=future),
                     "fleet cancellation before abort drain failed"),
                    (lambda future=interrupted_future, published=was_published:
                     _retire_fleet_future(future, consumed=False)
                     if not published and future is not None else None,
                     "fleet lease cleanup after submission failed"),
                    (lambda progress=interrupted_progress, published=was_published:
                     _close_fleet_progress(progress)
                     if not published and progress is not None else None,
                     "fleet progress cleanup after submission failed"),
                    (lambda _abort=wave_abort, _timeout_s=wave_timeout_s: _collect_fleet_wave(
                            handle, pending, results,
                            _timeout_s, len(jobs), job_outputs=job_outputs,
                            latent_template=sampling_contract.latent_without_size_tags(latent),
                            source_latent=source_latent, abort_event=_abort, aborted=True)
                     if pending else None,
                     "fleet drain after submission failed"),
                    (lambda render_id=interrupted_render_id, published=was_published,
                     entry=interrupted_entry:
                     _retire_fleet_audit(render_id)
                     if render_id is not None and (
                         not published or (entry is not None and not entry.audit_retired)
                     ) else None,
                     "fleet submission audit retirement failed"),
                ):
                    stage_error: BaseException | None = None
                    for _attempt in range(2):
                        try:
                            candidate = callback()
                            if candidate is None:
                                break
                        except BaseException as helper_exc:
                            candidate = helper_exc
                        stage_error = prefer_error(stage_error, candidate, f"{label} retry failed")
                    if stage_error is not None:
                        cleanup_error = prefer_error(
                            cleanup_error, stage_error, label)
                residency.finish()
                if isinstance(exc, Exception):
                    try:
                        mark_defunct_on_supervision_failure(handle, exc)
                    except BaseException as supervision_exc:
                        safe_note(exc, "fleet submission supervision publication failed", supervision_exc)
                if cleanup_error is not None:
                    winner, cause = reconcile_error(exc, cleanup_error, "fleet submission cleanup failed")
                    if winner is not exc:
                        raise_with_distinct_cause(winner, cause)
                _raise_if_cancelled(wave_abort, exc)
                raise

        return (_aggregate_render_outputs(job_outputs, "Fleet results"),)
