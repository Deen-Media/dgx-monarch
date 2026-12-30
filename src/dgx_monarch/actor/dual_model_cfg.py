"""Dual-model asymmetric CFG split across the cfg group ("dm-cfg2").

At cfg world 2 each rank runs one of the two Ideogram4 checkpoints: cfg rank 0
the conditional (positive) model, cfg rank 1 the unconditional (negative)
model. Each denoise step both ranks run their own single forward, then one
all_gather over the cfg group exchanges the two noise predictions so both ranks
hold the same (cond, uncond) pair and combine them with the stock fp32 CFG
formula. The combined prediction is identical on both ranks, and so are the
steps the sampler takes from it, as long as both models sample with the same
settings: it reads them from the model of its own rank. Two models that differ
there are refused before the first step (``effective_sampling``). That single forward
per rank, in place of the both-resident guider's two, lets each rank keep only
its own checkpoint resident (the residency halving).

At cfg world 1 (topology single or dp) there is no split: guidance falls back
to the both-resident staged guider (``dual_model_guider.make_both_resident_guider``),
which runs both models on the one rank.

Selection is symmetric across ranks: cfg comes from the guider spec, equal on
both ranks, and the cfg group and cfg rank come from xfuser. No rank-local
branch raises or returns between guider build and the all_gather, so one rank
can never skip the collective while its peer blocks. The only build-time
refusal, cfg close to 1.0, reads the spec cfg, so it fires on both ranks or
neither.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from ..adapters.base import UnsupportedModelError, cfg_rank, cfg_world
from ..adapters.ring_refusals import refuse_indivisible_ulysses_heads, ulysses_head_counts
from ..refusal import RefusalClass, refusal

# The guider subclass, built once and held for the proc lifetime so its comfy
# base binds a single time. comfy.samplers is not importable at module import
# (the driver process has no comfy), so the class body waits for the first
# worker-side build and is never evicted after.
_SPLIT_GUIDER_CLASS: type | None = None
# Thread-local active dual-model slot for one load call (ceremony lifetime),
# restored to its previous value when dual_load_context exits.
_DUAL_LOAD_STATE = threading.local()


@contextmanager
def dual_load_context(*, slot: str, active: bool) -> Iterator[None]:
    """Track dual-model slot loading on this thread so adapter refusal knows peer state."""
    previous = getattr(_DUAL_LOAD_STATE, "slot", None)
    _DUAL_LOAD_STATE.slot = slot if active else None
    try:
        yield
    finally:
        _DUAL_LOAD_STATE.slot = previous


def _patcher_heads(patcher: Any) -> tuple[int, ...]:
    model = getattr(patcher, "model", None)
    diffusion = getattr(model, "diffusion_model", None)
    return ulysses_head_counts(diffusion if diffusion is not None else model)


def _worker_model_path(unet_name: Any) -> str | None:
    if not isinstance(unet_name, str) or not unet_name:
        return None
    try:
        from .comfy_bridge import resolve_model_path

        resolved = resolve_model_path("diffusion_models", unet_name)
        if resolved:
            return str(resolved)
    except Exception:
        pass
    try:
        import folder_paths

        found = folder_paths.get_full_path("diffusion_models", unet_name)
        return str(found) if found else None
    except Exception:
        return None


def preflight_worker_dual_ulysses_headers(worker: Any, request: Mapping[str, Any]) -> None:
    """Refuse dual-model uly4/uly8 on the Worker before either load when headers prove mismatch."""
    uncond = request.get("uncond_model")
    degree = int((getattr(worker, "topology", None) or {}).get("ulysses", 1))
    if degree < 4 or not isinstance(uncond, Mapping):
        return
    from ..nodes.auto_streams import header_ulysses_heads

    cond_spec = request.get("model")
    cond_name = cond_spec.get("unet_name") if isinstance(cond_spec, Mapping) else None
    uncond_name = uncond.get("unet_name")
    cond_path = _worker_model_path(cond_name)
    uncond_path = _worker_model_path(uncond_name)
    cond_heads = header_ulysses_heads(cond_path) if cond_path else ()
    uncond_heads = header_ulysses_heads(uncond_path) if uncond_path else ()
    cond_label = f"the conditional model {cond_name!r}" if cond_name else "the conditional model"
    uncond_label = f"the unconditional model {uncond_name!r}" if uncond_name else "the unconditional model"
    refuse_indivisible_ulysses_heads(
        degree,
        ((cond_label, cond_heads), (uncond_label, uncond_heads)),
    )


def _stored_peer(stored: Any, default_label: str) -> tuple[str, tuple[int, ...]]:
    """Read a resident StoredModel's query heads and checkpoint label."""
    patcher = getattr(stored, "base_patcher", None)
    counts = _patcher_heads(patcher) if patcher is not None else ()
    base_key = getattr(stored, "base_key", None)
    name = (
        base_key[0]
        if isinstance(base_key, tuple) and base_key and isinstance(base_key[0], str) and base_key[0]
        else None
    )
    label = f"{default_label} {name!r}" if name else default_label
    return label, counts


def assert_ulysses_adapter_heads(worker: Any, base_patcher: Any, adapter: Any = None) -> None:
    """Refuse indivisible dual-model query heads at Worker adapter admission before USP injection."""
    degree = int((getattr(worker, "topology", None) or {}).get("ulysses", 1))
    if degree < 4:
        return
    slot = getattr(_DUAL_LOAD_STATE, "slot", None)
    if slot == "single":
        return
    counts = _patcher_heads(base_patcher)
    if slot == "cond":
        named: tuple[tuple[str, tuple[int, ...]], ...] = (
            ("the conditional model", counts),
            ("the unconditional model", ()),
        )
    elif slot == "uncond":
        cond_stored = getattr(getattr(worker, "store", None), "current", None)
        named = (_stored_peer(cond_stored, "the conditional model"), ("the unconditional model", counts))
    elif slot == "uncond_eager":
        named = (("the conditional model", ()), ("the unconditional model", counts))
    else:
        if not getattr(adapter, "dual_model_cfg_supported", False):
            return
        named = (("the conditional model", counts), ("the unconditional model", ()))
    refuse_indivisible_ulysses_heads(degree, named)


def assert_loaded_ulysses_heads(
    topology: Mapping[str, Any] | None,
    request: Mapping[str, Any],
    patcher: Any,
    uncond_patcher: Any,
) -> None:
    """Refuse indivisible dual-model query heads on loaded models inside readiness before attention."""
    degree = int((topology or {}).get("ulysses", 1))
    uncond = request.get("uncond_model")
    if degree < 4 or not isinstance(uncond, Mapping):
        return
    cond_spec = request.get("model")
    cond_name = cond_spec.get("unet_name") if isinstance(cond_spec, Mapping) else None
    cond_label = f"the conditional model {cond_name!r}" if cond_name else "the conditional model"
    uncond_name = uncond.get("unet_name")
    uncond_label = f"the unconditional model {uncond_name!r}" if uncond_name else "the unconditional model"
    named: tuple[tuple[str, tuple[int, ...]], ...] = (
        (cond_label, _patcher_heads(patcher)),
        (uncond_label, _patcher_heads(uncond_patcher)),
    )
    refuse_indivisible_ulysses_heads(degree, named)


def _cfg_world_or_one() -> int:
    """Return CFG world size, or one when xFuser is not initialized.

    Use the sampling path's xFuser accessor. The fallback lets isolated unit
    contexts use the both-resident guider without requiring distributed setup.
    """
    try:
        return int(cfg_world())
    except Exception:
        return 1


def _split_guider_class() -> type:
    """Build (once) the per-rank split guider bound to comfy's CFGGuider."""
    global _SPLIT_GUIDER_CLASS
    if _SPLIT_GUIDER_CLASS is not None:
        return _SPLIT_GUIDER_CLASS
    import comfy.samplers

    class _CfgSplitGuider(comfy.samplers.CFGGuider):
        """One-model-per-rank CFG guider whose predict_noise exchanges the two
        predictions across the cfg group and combines them with stock cfg math.

        Stock outer_sample / inner_sample are unchanged: they prepare the one
        resident model, process the conditioning it is given, and run
        process_latent_in/out. predict_noise runs the entries under
        ``local_key`` alone and holds the render's one cross-rank point.
        """

        def __init__(self, model_patcher, local_key: str, conds, cfg: float):
            super().__init__(model_patcher)
            self._local_key = local_key
            self.set_cfg(cfg)
            # Single-key conds are stock-exercised: the both-resident dual-model
            # guider processes a {"negative": ...} dict the same way.
            self.inner_set_conds({local_key: conds})

        def outer_sample(self, *args, **kwargs):
            if self._local_key == "negative":
                # Stock registers a prompt's hook LoRA on the conditional model only, so the
                # negative's has no effect on one GPU. Take it off this rank's model.
                self.model_patcher.restore_hook_patches()
            return super().outer_sample(*args, **kwargs)

        def predict_noise(self, x, timestep, model_options={}, seed=None):
            import comfy.samplers
            from xfuser.core.distributed import get_cfg_group

            local = comfy.samplers.calc_cond_batch(
                self.inner_model, [self.conds.get(self._local_key)],
                x, timestep, model_options)[0]
            # NCCL rejects non-contiguous inputs, and a family forward can end in
            # a crop view; make the local slice contiguous before the gather.
            gathered = get_cfg_group().all_gather(local.contiguous(), dim=0)
            n = local.shape[0]
            # all_gather concatenates in cfg-rank order: rank 0 (cond) first,
            # rank 1 (uncond) second.
            cond_pred, uncond_pred = gathered[:n], gathered[n:2 * n]
            # fp32 default combine uncond + (cond - uncond) * cfg. The model
            # argument is unused with no cfg hook (hooks cannot ride the wire),
            # so the two ranks' different inner models never enter the result.
            return comfy.samplers.cfg_function(
                self.inner_model, cond_pred, uncond_pred, self.cfg,
                x, timestep, model_options=model_options)

    _SPLIT_GUIDER_CLASS = _CfgSplitGuider
    return _CfgSplitGuider


def build_dual_model_guider(model_patcher, spec: dict, uncond_patcher=None):
    """Materialize a dual-model guider spec, per cfg world.

    world 1: the staged both-resident guider (both models on this rank).
    world 2: the split guider that runs this rank's own model and exchanges the
    prediction across the cfg group. On rank 1 the resident primary is the
    unconditional model, passed either as ``uncond_patcher`` (both-resident) or,
    under per-rank residency, as ``model_patcher`` with ``uncond_patcher`` None.
    """
    world = _cfg_world_or_one()
    negative = spec.get("negative")
    if negative is None:
        # No negative wired: the unconditional model runs image-only.
        negative = [[None, {}]]

    if world <= 1:
        if uncond_patcher is None:
            raise RuntimeError(
                "dual-model guidance needs the unconditional model resident on the workers. "
                "Connect DGXMonarchUncondUNETLoader to DGXMonarchDualModelGuider's model_negative input."
            )
        from .dual_model_guider import make_both_resident_guider

        guider = make_both_resident_guider(model_patcher, uncond_patcher)
        guider.set_conds(spec["positive"], negative)
        guider.set_cfg(float(spec["cfg"]))
        return guider

    cfg = float(spec["cfg"])
    if math.isclose(cfg, 1.0):
        raise UnsupportedModelError(refusal(
            RefusalClass.PHYSICS,
            "dual-model cfg-parallel (cfg2) needs a guider cfg above 1: at cfg 1.0 the "
            "unconditional rank has no guidance work and would skip the per-step exchange, "
            "hanging its peer. Raise the guider cfg above 1, or run this render at cfg 1.0 "
            "on topology uly2 instead.",
        ))

    if cfg_rank() == 0:
        patcher, key, conds = model_patcher, "positive", spec["positive"]
    else:
        # The resident primary carries the unconditional model on rank 1.
        patcher = uncond_patcher if uncond_patcher is not None else model_patcher
        key, conds = "negative", negative
    guider = _split_guider_class()(patcher, key, conds, cfg)
    if key == "positive":
        # Stock's two-model guider processes both prompts for the conditional model, which
        # gives the positive an entry over each area that only the negative has. It processes
        # the negative alone for the unconditional model, so rank 1 is given nothing more.
        guider.inner_set_conds({"negative": negative})
    return guider
