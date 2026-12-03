"""Opt-in DiT block compilation for worker model loads."""
from __future__ import annotations

import os
import types

from ..log import get_logger
from ..transfer_utils import failure_summary, safe_call

log = get_logger(__name__)


def compile_dit_allowed(base_patcher) -> bool:
    """A slab-backed fresh load must never reach the block compiler."""
    return not bool(getattr(base_patcher, "_dgxm_slab_resident", False))


def _block_lists(diffusion_model) -> str:
    """Name the model's own block lists for the eager warning; empty if unreadable.

    A child counts when it is a ModuleList, or a ModuleDict of ModuleLists
    (FLUX.3's content_mode_blocks), whose name ends in blocks, layers or
    refiner. It only words a log line and decides nothing.
    """
    try:
        from torch import nn

        names = [
            name for name, child in diffusion_model.named_children()
            if name.endswith(("blocks", "layers", "refiner")) and (
                isinstance(child, nn.ModuleList) or (
                    isinstance(child, nn.ModuleDict) and len(child) > 0
                    and all(isinstance(value, nn.ModuleList) for value in child.values())))
        ]
    except Exception:
        return ""
    return ", ".join(names)


def maybe_compile_dit(diffusion_model) -> None:
    """Compile DiT blocks with the GB10-safe max-autotune configuration."""
    if os.environ.get("DGXM_COMPILE_DIT") != "1":
        return
    blocks = getattr(diffusion_model, "blocks", None)
    if blocks is None:
        # Only a ``blocks`` list compiles; compile_policy.py lists the families
        # that have one. The others stay eager: compiling their lists would put
        # unmeasured code under the compiler, such as the dual-stream adapters'
        # per-call text projection swap inside each block under pure Ulysses.
        lists = _block_lists(diffusion_model)
        safe_call(
            log.warning,
            "compile_dit: %s has no blocks list%s, so nothing was compiled; running eager "
            "(docs/TROUBLESHOOTING.md #14)",
            type(diffusion_model).__name__,
            f" (its blocks are in {lists})" if lists else "",
        )
        return
    os.environ.setdefault("TRITON_PTXAS_PATH", "/usr/local/cuda/bin/ptxas")
    try:
        import torch._inductor.config as inductor_config

        # CUTLASS fp8 kernels do not dispatch on sm_121.
        inductor_config.max_autotune_gemm_backends = "ATEN,TRITON"
    except Exception as exc:
        safe_call(
            log.warning,
            "inductor config unavailable: %s",
            failure_summary(exc),
        )

    import torch.nn.functional as functional

    def _swiglu_out_of_place(self, value):
        return self.down(functional.silu(self.gate(value)) * self.up(value))

    # This guard covers wrapping only. block.compile() is lazy: dynamo traces
    # each block on its first forward, inside the render, where a trace failure
    # raises instead of falling back to eager. A wrap that fails part-way undoes
    # every wrap this call made, so the model runs wholly eager, never mixed.
    done: list = getattr(diffusion_model, _DONE_ATTR, None) or []
    try:
        compiled = 0
        for block in blocks:
            mlp = getattr(block, "mlp", None)
            if mlp is not None and all(
                hasattr(mlp, attribute) for attribute in ("gate", "up", "down")
            ):
                done.append((mlp, "forward", vars(mlp).get("forward", _ABSENT)))
                mlp.forward = types.MethodType(_swiglu_out_of_place, mlp)
            if getattr(block, "_compiled_call_impl", None) is not None:
                continue
            done.append((block, "_compiled_call_impl", None))
            block.compile(mode="max-autotune-no-cudagraphs", dynamic=False)
            compiled += 1
        _remember(diffusion_model, _DONE_ATTR, done)
        if compiled:
            log.info(
                "DiT: %d blocks compiled (max-autotune-no-cudagraphs)",
                compiled,
            )
    except Exception as exc:
        _undo(done)
        _remember(diffusion_model, _DONE_ATTR, [])
        _remember(diffusion_model, _FAILED_ATTR, True)
        safe_call(
            log.warning,
            "DiT block compile failed (%s); every block of this model runs eager on this rank",
            failure_summary(exc),
        )


_DONE_ATTR = "_dgxm_compile_done"      # what this compiler changed on the model, to undo it
_FAILED_ATTR = "_dgxm_compile_failed"  # a wrap failed on this rank: the model runs eager
_ABSENT = object()


def _remember(diffusion_model, attr: str, value) -> None:
    try:
        setattr(diffusion_model, attr, value)
    except Exception:
        pass


def _undo(done: list) -> None:
    """Put back every attribute ``maybe_compile_dit`` set, newest first."""
    for owner, attr, prior in reversed(done):
        try:
            if prior is _ABSENT:
                vars(owner).pop(attr, None)
            else:
                setattr(owner, attr, prior)
        except Exception:
            pass
    done.clear()


def compile_failed(diffusion_model) -> bool:
    """Whether a block wrap failed on this rank, leaving this model eager."""
    return bool(getattr(diffusion_model, _FAILED_ATTR, False))


def agree_on_compile(patcher, uncond_patcher, world: int | None) -> None:
    """Make every rank run the models eager when any rank could not compile them.

    A wrap can fail on one rank alone, and two ranks that run one model
    compiled and eager compute the same render on two different paths. With
    ``compile_dit`` on (the driver sends every rank the same setting) and more
    than one rank, each rank crosses whether its compile held, after its load
    and before the sampler's first collective; where one did not, every rank
    unwraps its models and says why. Off the lever or on one rank it crosses nothing.
    """
    if os.environ.get("DGXM_COMPILE_DIT") != "1" or not world or int(world) < 2:
        return
    from . import partial_load_guard

    models = [getattr(getattr(p, "model", None), "diffusion_model", None) for p in (patcher, uncond_patcher)]
    models = [model for model in models if model is not None]
    held = not any(compile_failed(model) for model in models)
    verdict = partial_load_guard.all_ranks_verdict(held)
    if verdict == partial_load_guard.PREPARE_FAILED:
        partial_load_guard.raise_peer_failed()  # under FSDP a peer that failed its load votes here first
    if verdict == partial_load_guard.CANCELLED:
        partial_load_guard.raise_cancelled()  # and one cancelled before sampling
    if verdict == 1:
        return
    unwrapped = False
    for model in models:
        done = getattr(model, _DONE_ATTR, None) or []
        if done:
            _undo(done)
            unwrapped = True
        _remember(model, _FAILED_ATTR, True)
    if held or unwrapped:
        safe_call(log.warning, "DiT compile: a peer rank could not compile its DiT blocks, so this rank "
                  "runs every block eager too; the ranks must run one path (that rank's journal names the cause)")
