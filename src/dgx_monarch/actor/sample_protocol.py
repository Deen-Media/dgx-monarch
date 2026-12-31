"""The GPUWorker sample body: authorize, load, equalize, denoise, report.

Runs on the actor's GPU thread under worker.py's `_sample_impl`, which passes
in the six sampler and identity seams (its comment says why). `worker` is the
live GPUWorker.
"""
from __future__ import annotations

import socket
import time
from types import ModuleType
from typing import Any

from .. import adoption_evidence, render_models
from ..model_sampling import normalize_model_sampling
from . import (
    cancel_agreement,
    context_windows_render,
    dm_cfg2_residency,
    dual_bake_use,
    dual_model_cfg,
    effective_sampling,
    guidance_render,
    latent_outputs,
    model_sampling_render,
    rank_readiness,
    sample_adoption,
    store_fsdp,
    worker_compile,
    worker_env,
)
from .cancellation import raise_if_sample_cancelled


def _sniff_request_family(worker, spec) -> str | None:
    """The checkpoint family a request model spec names, from its header alone.

    Header-only, so both ranks read the same two files and reach the same
    dm-cfg2 decision without loading either checkpoint. Returns None on a
    missing path or unreadable header (the load path surfaces those).
    """
    if not spec or not spec.get("unet_name"):
        return None
    try:
        import folder_paths

        from ..adapters.detect import CheckpointSniffError, sniff_checkpoint
        from ..family_select import effective_family, override_for_worker

        path = folder_paths.get_full_path("diffusion_models", spec["unet_name"])
        if path is None:
            return None
        try:
            sniffed = sniff_checkpoint(str(path))[0]
        except CheckpointSniffError:
            return None
        return effective_family(sniffed, override_for_worker(worker))
    except Exception:
        return None


def _dual_model_cfg2_topology(worker) -> bool:
    """The raise-free, rank-identical predicate that admits the dm-cfg2 path.

    World 2, cfg 2, no sequence or data parallelism, no FSDP. Both ranks read the
    same driver-pushed topology, so both take the ready exchange in ``run_sample``
    or neither does; that exchange can never deadlock on a rank that branched
    away. dual_model_cfg2_slot gates on the same predicate.
    """
    topo = getattr(worker, "topology", {})
    sp = int(topo.get("ulysses", 1)) * int(topo.get("ring", 1))
    # Never under fsdp: slotting one checkpoint per rank would have each rank
    # fully_shard a different model, and the world-group all-gather would
    # exchange shards of two checkpoints.
    return (int(topo.get("cfg", 1)) == 2 and sp == 1 and int(topo.get("dp", 1)) == 1
            and int(getattr(worker, "world", 0) or 0) == 2
            and not bool(topo.get("fsdp")))


def _post_load_readiness(worker, request: dict) -> ModuleType | None:
    """The module carrying this render's post-load readiness exchange, or None.

    Both candidates expose ``ready_or_raise()`` and ``not_ready(exc)``. The
    module is returned, not its two functions, so tests can swap the exchange at
    the module attribute to pin which one ran; a caller holding the functions
    would keep the ones bound at import.

    Raise-free and rank-identical, so every rank of a fleet takes the exchange
    or none does. dm-cfg2 is asked first and keeps its own refusal, whose text
    names the two-checkpoint split; cfg2 with one checkpoint, which every rank
    holds whole, and every other multi-rank, non-FSDP render takes the generic
    one. Both modules issue the same exchange.
    """
    if _dual_model_cfg2_topology(worker) and request.get("uncond_model"):
        return dm_cfg2_residency
    if rank_readiness.whole_model_topology(worker):
        return rank_readiness
    return None


def _cfg_parallel_with_fsdp(worker) -> bool:
    topo = getattr(worker, "topology", {})
    return int(topo.get("cfg", 1)) > 1 and bool(topo.get("fsdp"))


def dual_model_cfg2_slot(worker, request: dict) -> str | None:
    """The one checkpoint slot this cfg rank keeps resident under dm-cfg2.

    "cond" for cfg rank 0, "uncond" for cfg rank 1, or None when the render is
    not dm-cfg2 (a dual-model render then keeps both checkpoints resident). The
    refusals below read only the topology, the request and the two checkpoint
    headers, identical on every rank, so a bad wiring refuses on both ranks
    together. Where two boxes hold different bytes under one name the reads can
    diverge; outside FSDP, run_sample's ready exchange still turns that into a
    symmetric refusal.
    """
    from ..adapters import family_supports_dual_model_cfg
    from ..adapters.base import UnsupportedModelError, cfg_rank
    from ..refusal import RefusalClass, refusal

    if _cfg_parallel_with_fsdp(worker):
        cond_family = _sniff_request_family(worker, request.get("model"))
        if cond_family is not None and family_supports_dual_model_cfg(cond_family):
            # Request-decided and rank-symmetric, so class P: the driver retires
            # the sample lease consumed and the next queue reuses the same fleet.
            raise UnsupportedModelError(refusal(
                RefusalClass.PHYSICS,
                f"{cond_family} runs dual-model guidance, which cfg-parallel under FSDP "
                "cannot carry: each rank would shard a different checkpoint and the "
                "sharded all-gather would exchange halves of two models. Use topology "
                "cfg2 (dm-cfg2, one checkpoint per rank, resident) or uly2+fsdp "
                "(both checkpoints sharded on both ranks) for this family."))
        return None
    if not _dual_model_cfg2_topology(worker):
        return None
    cond_family = _sniff_request_family(worker, request.get("model"))
    uncond = request.get("uncond_model")
    if cond_family is None or not family_supports_dual_model_cfg(cond_family):
        # cfg2 for a batched-cfg family such as krea2 is the ordinary
        # combined path; only a dm-cfg2 family reaches the split guider. A
        # dual-model guider fed a non-dm-cfg2 family under cfg2 is a wiring
        # mistake that would trip the batched wrapper on the uncond rank.
        if uncond is not None and cond_family is not None:
            raise UnsupportedModelError(refusal(
                RefusalClass.PHYSICS,
                f"{cond_family} does not run dual-model cfg-parallel (cfg2); its guidance "
                "is not a two-checkpoint split. Use topology uly2 for this family, or wire "
                "a family that supports dm-cfg2 (Ideogram4)."))
        return None
    if uncond is None:
        raise UnsupportedModelError(refusal(
            RefusalClass.PHYSICS,
            f"{cond_family} under cfg2 runs dual-model guidance and needs the unconditional "
            "model resident on the second rank. Connect DGXMonarchUncondUNETLoader to "
            "DGXMonarchDualModelGuider's model_negative input, or use topology uly2 instead. "
            "Ideogram 4.6 runs one model without CFG, so cfg2 has nothing to split there: use "
            "topology auto or uly2."))
    uncond_family = _sniff_request_family(worker, uncond)
    if uncond_family != cond_family:
        raise UnsupportedModelError(refusal(
            RefusalClass.PHYSICS,
            "dual-model cfg2 needs both checkpoints from the same family: the conditional "
            f"model is {cond_family} and the unconditional model is "
            f"{uncond_family or 'unreadable'}. Wire both loaders to checkpoints of the same "
            "dm-cfg2 family (Ideogram4), or use topology uly2 instead."))
    return "cond" if cfg_rank() == 0 else "uncond"


def refuse_moss_image_attention_bias(worker, request: dict, family: str | None) -> None:
    """Refuse a MOSS-Image text attention bias under sequence parallelism on every rank (#135).

    The driver refuses it before dispatch only when it can read the checkpoint
    header (nodes/model_patch_preflight.py). Here each rank reads both prompts
    of the whole request with the driver's own scan, and decides on the loaded
    model's family and its own topology. Every rank holds the same request,
    family and topology, and the scan issues no collective, so on uly2+cfg2 a
    bias on one prompt refuses every rank alike, where the sharded forward
    would refuse in one cfg group while the other waited at the cfg gather.
    single, cfg2 and dp2 run stock's forward with the bias, so they pass.
    """
    topo = getattr(worker, "topology", {}) or {}
    if int(topo.get("ulysses", 1)) * int(topo.get("ring", 1)) <= 1 or family != "moss_image":
        return
    from ..adapters.base import UnsupportedModelError
    from ..adapters.moss_image_seams import CONTEXT_ATTENTION_BIAS_REFUSAL, carries_context_attention_bias

    if carries_context_attention_bias(request, cfg_split=int(topo.get("cfg", 1)) > 1):
        raise UnsupportedModelError(CONTEXT_ATTENTION_BIAS_REFUSAL)


def run_sample(
    worker,
    request: dict,
    progress_port,
    cancel_event,
    *,
    equalize_cond_lengths,
    model_sampling_render_clone,
    request_artifact_identity,
    run_ksampler,
    run_custom,
    latent_signature,
) -> dict:
    # A rank that sees the cancel stops where its peers stop too: inside the load
    # guard below, by crossing it, and on a fleet at the first step boundary after
    # the readiness exchange (actor/cancel_agreement.py).
    alone = int(getattr(worker, "world", 0) or 0) < 2
    requested = adoption_evidence.CONTEXT_REQUEST_KEY in request

    from .sampling import RenderCancelledError

    # dm-cfg2 residency: cfg rank 0 keeps only the conditional checkpoint and cfg
    # rank 1 only the unconditional one, so each box holds a single ig4
    # checkpoint. The split guider runs one forward per rank against that
    # resident primary; the other checkpoint never loads on this rank.
    #
    # A load or identity failure can strike one rank alone: under dm-cfg2 because
    # the two ranks open different files, and on every other multi-rank topology
    # because the boxes reach the load with different memory, so a wall can fire
    # on one of them after the fleet agreed.
    # The slot decision and the per-rank load therefore run inside a guard: where
    # _post_load_readiness names an exchange (never under FSDP), a failure on
    # this rank still joins it, so a healthy peer refuses instead of waiting at
    # the first collective until the group timeout; under FSDP it votes in the
    # guard's exchange. A cancel never crosses the not-ready flag (the peer would
    # refuse): it crosses its own CANCELLED, which the peer reads as its cancel.
    readiness = _post_load_readiness(worker, request)
    from .. import accuracy_waiver, attention_pins, custom_guidance
    from ..adapters import quant_activation_scale
    pins = None
    try:
        # A rank refusing here still joins the readiness exchange so its peers
        # refuse before the first collective, even for a host-specific fault.
        if worker._setup_key is None:
            raise RuntimeError("sample before setup(): the Init node must run first")
        model_spec = request["model"]
        primary_sampling = normalize_model_sampling(model_spec.get("model_sampling"))
        uncond_sampling = None
        if request.get("uncond_model"):
            uncond_sampling = normalize_model_sampling(request["uncond_model"].get("model_sampling"))
        expected_artifacts = worker_env.verify_sample_artifact_authorization(
            worker, request, request_artifact_identity)
        worker_env.activate_accuracy_waivers(request)  # before any load or injection
        context_windows_render.assert_sequential_supported(request)
        raise_if_sample_cancelled(cancel_event)
        custom_guidance.check_dual_schedule(request, int((getattr(worker, "topology", {}) or {}).get("cfg", 1)))
        with dual_bake_use.sample(worker, request, expected_artifacts, cancel_event=cancel_event) as use:
            if request.get("sage_kernel"):
                # Resolve the per-render kernel (sage or sol; the request field is
                # named sage_kernel for wire compatibility) before a fresh model
                # injects its family attention. A Sage render must not construct the
                # Wan TORCH_FLASH treatment because setup's default was flash. Inside
                # the guard: a kernel this rank cannot build refuses on every rank
                # before any collective (a missing Sage package is checked after the load).
                worker._attn.configure(
                    request["sage_kernel"],
                    bool(request.get("sync_ulysses", True)),
                    topology=worker.topology,
                    world=worker.world,
                    setup_generation=worker._setup_generation,
                )
                raise_if_sample_cancelled(cancel_event)
            dm2_slot = dual_model_cfg2_slot(worker, request)
            dual_model_cfg.preflight_worker_dual_ulysses_headers(worker, request)
            if dm2_slot == "uncond":
                uspec = request["uncond_model"]
                patcher, transition = store_fsdp.ensure(
                    worker, uspec["unet_name"], uspec.get("options"),
                    uspec.get("loras"), slot="uncond", on_base_loaded=worker._inject_for_topology,
                    rescue_consent=worker_env.sample_rescue_consent(request), sample_request=request)
                worker_env.assert_resident_artifact_identity(
                    worker, "uncond", expected_artifacts[1])
                # Non-pin accuracy cards on the uncond rank still bind the conditional stack.
                accuracy_waiver.bind_model(
                    model_spec["unet_name"], model_spec.get("options"), model_spec.get("loras"),
                    getattr(worker, "topology", {}), getattr(worker, "world", 0), dispatch=True)
                primary_sampling = uncond_sampling
                raise_if_sample_cancelled(cancel_event)
                worker._check_uma_reserve()
                uncond_patcher = None
            else:
                dual_both = dm2_slot is None and bool(request.get("uncond_model"))
                with use.slot_load("cond"), dual_model_cfg.dual_load_context(slot="cond" if dual_both else "single", active=True):
                    patcher, transition = store_fsdp.ensure(
                        worker, model_spec["unet_name"], model_spec.get("options"),
                        model_spec.get("loras"), slot="cond", on_base_loaded=worker._inject_for_topology,
                        rescue_consent=worker_env.sample_rescue_consent(request), sample_request=request)
                    worker_env.assert_resident_artifact_identity(
                        worker, "cond", expected_artifacts[0])
                raise_if_sample_cancelled(cancel_event)

                worker._check_uma_reserve()
                uncond_patcher = None
                if dual_both:
                    raise_if_sample_cancelled(cancel_event)
                    uspec = request["uncond_model"]
                    with use.slot_load("uncond"), dual_model_cfg.dual_load_context(slot="uncond", active=True):
                        uncond_patcher, _uncond_transition = store_fsdp.ensure(
                            worker, uspec["unet_name"], uspec.get("options"),
                            uspec.get("loras"), slot="uncond", on_base_loaded=worker._inject_for_topology,
                            sample_request=request)
                        worker_env.assert_resident_artifact_identity(
                            worker, "uncond", expected_artifacts[1])
        if request.get("sage_kernel") and int(worker.topology.get("ulysses", 1)) * int(
                worker.topology.get("ring", 1)) > 1:
            from ..adapters.attention_capability import raise_if_unbuilt

            raise_if_unbuilt(getattr(worker._attn, "effective_kernel", None) or request["sage_kernel"], None)
        if quant_activation_scale.plan_for_topology(
                worker.topology, dual_model_cfg=dm2_slot is not None):
            for loaded in (patcher, uncond_patcher):
                if loaded is not None:
                    quant_activation_scale.assert_shard_quant_scale_covered(
                        loaded.model.diffusion_model)
        # Class K: the block pins of each model that runs require a waiver bound to that slot's identity.
        world_size = int(getattr(worker, "world", 0) or 0)
        alone = world_size < 2
        resident = getattr(worker.store, "uncond" if dm2_slot == "uncond" else "current", None)
        pin_checks: list[tuple[Any, Any, str | None, str | None, dict[str, Any] | None]]
        if dm2_slot != "uncond":
            cond_slot = "cond" if (dm2_slot == "cond" or uncond_patcher is not None) else None
            pin_checks = [(patcher, resident, None, cond_slot, None)]
            if uncond_patcher is not None and render_models.second_model_runs(request):
                uspec = request["uncond_model"]
                pin_checks.append((uncond_patcher, getattr(worker.store, "uncond", None),
                                   uspec["unet_name"], "uncond", uspec))
        else:
            uspec = request["uncond_model"]
            pin_checks = [(patcher, resident, uspec["unet_name"], "uncond", uspec)]
        for slot_patcher, slot_res, pinned_by, slot_name, card_model in pin_checks:
            render_models.mark(slot_patcher, render_models.RunsAs(slot_name, card_model, worker.topology, world_size))
            attention_pins.assert_waived(
                attention_pins.render_summary(worker, (slot_patcher,)), worker.topology,
                family=getattr(slot_res, "family", None), alone=alone, pinned_by=pinned_by,
                slot=slot_name, card_model=card_model, world=world_size)
        pins = attention_pins.render_summary(worker, [check[0] for check in pin_checks])
        # Class P, inside the guard: ComfyUI nodes, sampling, and Ulysses head divisibility.
        context_windows_render.assert_supported(request, getattr(resident, "family", None))
        model_sampling_render.assert_resident_supported(request, resident, worker.store)
        dual_model_cfg.assert_loaded_ulysses_heads(worker.topology, request, patcher, uncond_patcher)
        if worker.topology.get("ring", 1) > 1:
            worker._attn.prepare_native_attention()
        if dm2_slot is not None:  # one model a rank, which must step alike
            effective_sampling.note(model_sampling_render_clone, patcher, primary_sampling)
        if readiness is not None:
            rank_readiness.note_shared_scale(
                quant_activation_scale.wrapped_plan(patcher, uncond_patcher))
    except RenderCancelledError as exc:
        if readiness is not None:  # crossed in the readiness slot, which the peers read as their cancel
            cancel_agreement.cross_cancel(worker, exc)
        raise  # FSDP: sample_fleet.run_sample_in_fleet votes for it
    except Exception as exc:
        if readiness is None:
            raise  # FSDP or one rank: sample_fleet.run_sample_in_fleet votes where a fleet needs it
        # NoReturn: exchange this rank's not-ready flag, then re-raise the cause.
        readiness.not_ready(exc)
    except BaseException:
        if readiness is not None:
            rank_readiness.cross_not_ready()
        raise
    if readiness is not None:
        # This rank loaded and matched; release the fleet or refuse if a peer did
        # not. Outside the try so its own refusal is never re-caught above. The
        # same exchange crosses each rank's count of shared-scale Linears.
        readiness.ready_or_raise()
    # Every rank that loaded reaches this point, FSDP included, so with
    # compile_dit on the ranks agree here to run one path (worker_compile).
    worker_compile.agree_on_compile(patcher, uncond_patcher, getattr(worker, "world", None))
    if alone:  # on a fleet the next step boundary stops every rank together
        raise_if_sample_cancelled(cancel_event)
    with sample_adoption.agreement(requested and not alone):
        refuse_moss_image_attention_bias(worker, request, getattr(resident, "family", None))
        from ..adapters.flux_views import refuse_unproven_views
        refuse_unproven_views(getattr(resident, "family", None), getattr(worker, "topology", {}) or {}, request)
        from ..adapters.flux_shared import refuse_unshardable_render
        refuse_unshardable_render(worker, getattr(resident, "family", None), request, patcher)

        # Read full identities only after adoption and before any render-local
        # patching. Split guidance holds just one slot and cannot attest both.
        from .comfy_bridge import resolve_model_path

        resident_adoption_evidence = (
            None if not requested or dm2_slot is not None
            else adoption_evidence.build_worker_evidence(
                worker,
                request,
                expected_artifacts,
                resolver=resolve_model_path,
                identity_fn=request_artifact_identity,
            )
        )

    # cfg-parallel asymmetric-prompt equalization (per-family rule). Pure cfg
    # topologies only: the mask-honoring paths (chroma's cond mask, krea2's
    # pad-aware forward) run native attention, which sp > 1 replaces with
    # maskless USP kernels. Padding there would silently attend to zero rows,
    # so combined uly*+cfg* topologies skip it. Their asymmetric prompts fold
    # under comfy's own repeat rule where it allows; otherwise they take the
    # per-cond dispatch (adapters/cfg_dispatch.py), and they reach the cfg
    # wrapper's typed error only where that dispatch also declines.
    from ..adapters import adapter_for, cfg_pad_rows, cfg_scale_calls
    from ..adapters.cfg_parallel import cfg_dispatches_per_cond
    from ..family_select import override_for_worker

    # No stamp is this render's default; equalize_cond_lengths notes a pair it stamped.
    cfg_pad_rows.record_render(None)
    family_override = override_for_worker(worker)
    sp_degree = int(worker.topology.get("ulysses", 1)) * int(worker.topology.get("ring", 1))
    adapter = (adapter_for(patcher.model, family_override)
               if int(worker.topology.get("cfg", 1)) > 1 and sp_degree == 1 else None)
    # A family that dispatches per cond is never padded: the pad could
    # never make its constant fold, and it would hand one rank a padded cond
    # whose forward can refuse where the other's returns, stranding its peer in
    # an all-gather. The skip reads a static attribute, so every rank takes it.
    if adapter is not None and not cfg_dispatches_per_cond(adapter):
        latent_samples = request["latent"]["samples"]
        if getattr(adapter, "cfg_cond_padding", None) == "pad+mask":
            # The one rule that reads the image grid gets the grid the sampler
            # will run, size tags applied, by shape arithmetic: no second fixed
            # latent beside the sampler's own, and no second fix.
            latent_samples = latent_outputs.fixed_latent_grid(patcher, request["latent"])
        sides: dict | None = request
        if request.get("positive") is None:
            # SamplerCustom path: conds live inside the guider spec.
            guider_spec = request.get("guider") or {}
            sides = guider_spec if guider_spec.get("kind") == "cfg" else None
        if sides is not None and not cfg_scale_calls.keeps_own_calls(
                patcher.model, sides["positive"], sides["negative"]):
            sides["positive"], sides["negative"] = equalize_cond_lengths(
                adapter, sides["positive"], sides["negative"], latent_samples)

    from .comfy_bridge import gpu_load_seconds_reset
    from .comfy_ephemeral import ephemeral_models_released

    render_patcher = model_sampling_render_clone(patcher, primary_sampling)
    render_patcher = guidance_render.apply_skip_layer_guidance(render_patcher, request, worker)
    render_patcher = context_windows_render.apply(render_patcher, request)
    render_uncond_patcher = (
        model_sampling_render_clone(uncond_patcher, uncond_sampling)
        if uncond_patcher is not None else None
    )
    gpu_load_seconds_reset()  # zero the accumulator for this request
    t0 = time.perf_counter()

    from .sampling import _dp_info

    # A non-dp render never consumes this (split_conditioning_for_dp and
    # split_guider_for_dp both short-circuit at dp_world <= 1).
    dp_cond_exempt_keys: frozenset[str] = frozenset()
    if _dp_info()[1] > 1:
        dp_cond_exempt_keys = adapter_for(
            patcher.model, family_override).dp_cond_exempt_keys

    if alone:
        raise_if_sample_cancelled(cancel_event)
    cancel_agreement.bind(cancel_event, worker)  # a step-locked fleet crosses the flag at every step
    with ephemeral_models_released():  # as ComfyUI's executor does after each node
        if request["kind"] in ("ksampler", "ksampler_advanced"):
            samples, out = run_ksampler(render_patcher, request, progress_port, cancel_event=cancel_event,
                                        dp_cond_exempt_keys=dp_cond_exempt_keys)
        elif request["kind"] == "custom":
            samples, out = run_custom(render_patcher, request, render_uncond_patcher, progress_port,
                                      cancel_event=cancel_event, dp_cond_exempt_keys=dp_cond_exempt_keys)
        else:
            raise ValueError(f"unknown sample kind {request['kind']!r}")
    elapsed = time.perf_counter() - t0
    gpu_load_s = gpu_load_seconds_reset()
    from ..transfer import is_nested_tensor

    stats_tensors = list(samples.unbind()) if is_nested_tensor(samples) else None
    dp_rank, _dp_world = _dp_info()
    result: dict[str, Any] = {
        "host": socket.gethostname(),
        "rank": worker.rank,
        # This rank's dp slice index; nodes/render_result.py orders leaders by
        # it, so the field must always be present.
        "dp_rank": dp_rank,
        "sample_s": round(elapsed, 2),
        "gpu_load_s": round(gpu_load_s, 2),
        "transition": transition,
        "latent": None,
        # Every rank reports an exact full-byte digest plus full-content,
        # noise-comparable projections, so the cross-rank identity gate
        # (DESIGN.md §5.3) tells bit identity from bounded numerical drift
        # without shipping each rank's tensor. Every packed modality counts:
        # a matching video part must not hide diverging LTX-AV audio.
        "latent_stats": ([latent_signature(part) for part in stats_tensors]
                         if stats_tensors is not None else latent_signature(samples)),
        # One entry per class-K guard that proceeded under a granted waiver
        # (empty unless one was spent); the driver writes the WAIVER `use` row
        # at the ledger's current protocol (gate_ledger.GATE_PROTOCOL_VERSION).
        worker_env.ACCURACY_WAIVER_RESULT_KEY: worker_env.accuracy_waiver_stamps(),
    }
    from ..runtime_observer import worker_identity
    worker_identity(request, worker, result)
    if resident_adoption_evidence is not None:
        result["resident_adoption_evidence"] = resident_adoption_evidence
    if pins is not None:
        # Under dm-cfg2 the row names this rank's slot (attention_pins.merge).
        result[attention_pins.RESULT_KEY] = pins.public(model=dm2_slot)
    return worker._pack_latent_result(result, out, request) if out is not None else result
