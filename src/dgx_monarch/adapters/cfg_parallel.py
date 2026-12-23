"""Split a batched CFG model call across ranks and gather its predictions.

ComfyUI batches concatenable conditionings when its memory check admits them.
The keyed wrapper gives each CFG rank a contiguous ``batch // world`` slice,
runs the inner forward, and all-gathers the result. The slice unit supports
latent batches larger than one.

Each family declares the wrapper interface its forward actually invokes.
Boogu, Ernie, and OmniGen2 do not construct a DIFFUSION_MODEL executor, so
they declare ``cfg_split_seam = "apply_model"`` and use the executor in
``BaseModel.apply_model`` instead.

When conditionings require separate calls, ``cfg_dispatch`` distributes them
at CALC_COND_BATCH. Cases it cannot classify retain this wrapper's typed
refusal. ``actor.sampling`` can also pad opted-in families to make their
conditionings concatenate. See DESIGN.md §5.4.
"""
from __future__ import annotations

import inspect
from typing import Any

import torch

from ..log import get_logger
from ..refusal import RefusalClass, refusal
from .attention_patches import assert_cfg_attention_output_patches_safe
from .base import Adapter, UnsupportedModelError, cfg_rank, cfg_world

log = get_logger(__name__)

# Shared metadata: execution structure or patch callables, never sliced, even
# when one holds a tensor whose leading size happens to equal the model batch
# (a four-step sigma schedule at batch four). Every other entry may hold
# per-sample tensor trees and is localized recursively below.
_STATIC_TRANSFORMER_OPTIONS = frozenset({
    "activations_shape",
    "block",
    "block_index",
    "block_type",
    "callbacks",
    "grid_sizes",
    "img_slice",
    "optimized_attention_override",
    "original_shape",
    "patches",
    "patches_replace",
    "prefetch_dynamic_vbars",
    "rope_options",
    "sample_sigmas",
    "sigmas",
    "total_blocks",
    "transformer_index",
    "wrappers",
})


def _leading_batch(value) -> int | None:
    """Batch size of the first tensor found inside a forward argument."""
    queue = [value]
    while queue:
        item = queue.pop(0)
        if torch.is_tensor(item):
            return int(item.shape[0]) if item.ndim > 0 else None
        if isinstance(item, dict):
            queue.extend(item.values())
        elif isinstance(item, (list, tuple)):
            queue.extend(item)
    return None


def _take_slice(value, batch: int, world: int, rank: int):
    """This rank's contiguous rows of every tensor whose dim 0 equals the full
    call batch. Broadcast tensors (dim 0 of 1 or the per-rank size) and
    non-tensor leaves pass through untouched; containers recurse (controlnet
    ships its per-block tensors inside dicts/lists).
    """
    if torch.is_tensor(value):
        if value.ndim > 0 and value.shape[0] == batch:
            rows = batch // world
            return value.narrow(0, rank * rows, rows)
        return value
    if isinstance(value, dict):
        return {key: _take_slice(item, batch, world, rank) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        sliced = [_take_slice(item, batch, world, rank) for item in value]
        return tuple(sliced) if isinstance(value, tuple) else sliced
    return value


def _condition_count(transformer_options) -> int:
    """How many conditionings comfy joined in this call: it labels each once.
    Zero for a call without labels."""
    labels = (transformer_options.get("cond_or_uncond")
              if isinstance(transformer_options, dict) else None)
    return len(labels) if isinstance(labels, (list, tuple)) else 0


def _condition_chunk_slice(batch: int, world: int, rank: int, chunks: int) -> slice:
    """Map this rank's tensor-row interval to whole condition chunks."""
    if batch % chunks != 0:
        raise RuntimeError(
            f"cfg-parallel got {chunks} condition chunks for batch {batch}; "
            "the model-call batch must divide evenly into condition chunks"
        )
    rows_per_rank = batch // world
    rows_per_chunk = batch // chunks
    row_start = rank * rows_per_rank
    row_end = row_start + rows_per_rank
    if row_start % rows_per_chunk or row_end % rows_per_chunk:
        raise RuntimeError(
            "cfg-parallel rank slicing would split a cond_or_uncond chunk; "
            f"batch={batch}, chunks={chunks}, world={world}"
        )
    return slice(row_start // rows_per_chunk, row_end // rows_per_chunk)


def _local_condition_metadata(value: dict, batch: int, world: int, rank: int) -> dict:
    """Slice Comfy's parallel condition labels and UUIDs with one boundary.

    Both entries hold one item per condition chunk, and a chunk can span
    several tensor rows. Deriving one slice for both also makes a mismatched
    pair fail instead of pairing a local branch with the wrong cache UUID.
    """
    metadata = {
        key: value[key]
        for key in ("cond_or_uncond", "uuids")
        if isinstance(value.get(key), (list, tuple)) and value[key]
    }
    if not metadata:
        return {}

    chunk_counts = {len(item) for item in metadata.values()}
    if len(chunk_counts) != 1:
        raise RuntimeError(
            "cfg-parallel requires cond_or_uncond and uuids to describe the "
            f"same condition chunks; lengths={sorted(chunk_counts)}"
        )

    chunk_slice = _condition_chunk_slice(batch, world, rank, chunk_counts.pop())
    return {key: item[chunk_slice] for key, item in metadata.items()}


def _slice_transformer_options(value, batch: int, world: int, rank: int):
    """Copy transformer metadata and localize its per-batch leaves.

    Tensor trees (custom per-sample patch metadata included) follow the batch
    slicing rule of ordinary forward arguments; callable patch hooks, strings,
    scalars and other static leaves keep their identity. ``cond_or_uncond`` and
    ``uuids`` hold one entry per condition chunk, not per tensor row
    (`_local_condition_metadata`).
    """
    if not isinstance(value, dict):
        return _take_slice(value, batch, world, rank)
    localized = {
        key: (
            item if key in _STATIC_TRANSFORMER_OPTIONS
            else _take_slice(item, batch, world, rank)
        )
        for key, item in value.items()
    }
    localized.update(_local_condition_metadata(value, batch, world, rank))
    return localized


def _slice_prefix_cache(value: dict, batch: int, world: int, rank: int) -> dict:
    """This rank's slots of ComfyUI's writable prefix cache (Qwen Image 2.1).

    For each device it lists one slot per condition chunk, in row order. A slot
    is a module sized for its chunk's whole latent batch, so the slots follow
    the chunks, as ``cond_or_uncond`` does, and not the tensor rows.
    """
    return {
        device: slots[_condition_chunk_slice(batch, world, rank, len(slots))]
        for device, slots in value.items()
    }


def _slice_forward_argument(name: str, value, batch: int, world: int, rank: int):
    if name == "transformer_options":
        return _slice_transformer_options(value, batch, world, rank)
    if name == "prefix_cache" and isinstance(value, dict):
        return _slice_prefix_cache(value, batch, world, rank)
    return _take_slice(value, batch, world, rank)


def assert_cfg_parallel_supported(
    adapter: Adapter, cfg_degree: int, dual_model_cfg: bool = False
) -> None:
    """Refuse a family without a combined cond/uncond call before mutation.

    A family may carry its own ``cfg_parallel_refusal_reason`` when the
    exclusion is a hardware measurement rather than the separate-models
    architecture (PixelDiT: cfg2 measured over the fidelity floor).

    ``dual_model_cfg`` grants the split-guider route (dm-cfg2): a family that
    runs cond and uncond as separate models has no batched call to split, but
    the split guider runs one model per rank and exchanges the predictions, so
    the batched-call requirement does not apply.
    """
    if dual_model_cfg:
        return
    if cfg_degree <= 1 or getattr(adapter, "cfg_parallel_supported", True):
        return
    family = getattr(adapter, "family", "model")
    reason = getattr(adapter, "cfg_parallel_refusal_reason", None) or (
        f"{family} guidance runs the conditional and unconditional models "
        "as separate calls, so cfg-parallel has no combined batch to split. "
        "Choose topology 'auto', or an explicit ring topology whose product "
        "matches the worker world."
    )
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"{reason} Use mode=local with gpus_per_host=1 for a stock one-GPU path.",
        troubleshooting=getattr(adapter, "cfg_parallel_troubleshooting", None),
    ))


def pixel_space_pad_refused(cfg_cond_padding: str, shape: Any) -> bool:
    """Whether cfg-parallel refuses to pad an unequal prompt pair on this latent grid.

    A family that pads with a joint attention mask ("pad+mask") maps the mask
    onto the latent grid, and a pixel-space grid (three channels: Chroma
    Radiance's) has none. ``shape`` is the grid after stock's empty-latent fix
    on the model's latent format, the one the sampler reads: the Worker passes
    ``latent_outputs.fixed_latent_grid``'s shape before it pads
    (actor/sampling.equalize_cond_lengths), and auto
    ``latent_scale.rendered_latent_shape`` before it picks a cfg row
    (nodes/common.resolve_topology), the same arithmetic on the format comfy's
    detection names for the header. Where the driver cannot name a format it
    falls back to the latent as built, and the two can then differ; the
    Worker's refusal still stands there.
    """
    return (cfg_cond_padding == "pad+mask" and shape is not None and len(shape) > 1
            and int(shape[1]) == 3)


def refuse_pixel_space_pad_mask(family: str) -> None:
    """Pixel-space Chroma cannot map the joint pad mask onto a latent grid.

    Stock mask upscaling factorizes the joint [text, image] bias onto a latent
    grid; a pixel-space token layout has none, so the forward dies inside
    einops instead of rendering. Refuse on the Worker, before its first model
    call, with the remedy. ``auto`` sends no pair it reads as unequal to a cfg
    row, and the sampler's tag lets it read every entry (two entries, a
    ControlNet, a timestep range or an area included; nodes/called_rows.py).
    Only a conditioning the tag cannot read at all keeps cfg2 where the row
    keeps an equal pair, and meets this refusal where its rows differ.
    """
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"{family} pixel-space cfg-parallel cannot equalize unequal prompt "
        "lengths: the joint attention mask's spatial factorization assumes a "
        "latent grid this pixel-space model does not have, and the render "
        "dies inside stock mask upscaling (measured 2026-08-21). Use "
        "equal-length prompts, a Conditioning Zero Out negative (the shipped "
        "template's wiring), or a non-cfg topology.",
    ))


def assert_sp_quant_supported(adapter: Adapter, sp: int, quant_kind: str, *,
                              cfg: int = 1, dual_model_cfg: bool = False,
                              read_from: str = "the loaded file", kind_note: str = "") -> None:
    """Refuse a quantization a family has measured wrong under sharding.

    ``sp_validated_quants`` is opt-in: families without it keep the default
    (quantization orthogonal to topology, docs/MODELS.md), and a declaring
    family carries its basis in ``sp_quant_refusal_reason``.

    cfg-parallel shards the batch rather than the token axis, which splits an
    activation statistic as sequence parallelism does (nvfp4,
    docs/VALIDATION.md), so a declaring family is asked about cfg2
    too. dm-cfg2 is not sharded: each rank runs a full batch call for its own
    checkpoint.
    """
    validated = getattr(adapter, "sp_validated_quants", None)
    sharded = sp > 1 or (cfg > 1 and not dual_model_cfg)
    if not sharded or validated is None or quant_kind in validated:
        return
    family = getattr(adapter, "family", "model")
    reason = getattr(adapter, "sp_quant_refusal_reason", None) or (
        f"{family} has no sharded-fidelity evidence for quant={quant_kind}.")
    # The kind that was read comes first, whatever the family's reason says,
    # with where it was read: a Worker reads the loaded file, and the driver,
    # which refuses before dispatch where it can (nodes/model_patch_preflight.py),
    # reads the header or the file's layer records. The two can differ: a
    # block-scaled file's header reads fp8. ``kind_note`` is the driver's
    # word, after the kind, that the reading covers more than one kind.
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"{family}: {read_from} reads as quant={quant_kind}{kind_note}, and on a layout that shards "
        f"the tokens or the cfg batch this family admits only {', '.join(sorted(validated))}. "
        f"{reason} Use dp2 with an even batch, or mode=local with gpus_per_host=1, where "
        "ComfyUI's own forward runs.",
    ))


# The two seams a family may declare. Comfy applies both itself; only the
# DIFFUSION_MODEL one depends on the family's own forward building an executor.
CFG_SPLIT_SEAMS = ("diffusion_model", "apply_model")


def cfg_split_seam_type(adapter: Adapter) -> str:
    """The comfy wrapper type this family's cfg-parallel split installs on.

    Each member is read by name so the touchpoint manifest carries it.
    """
    import comfy.patcher_extension as pe

    seam = getattr(adapter, "cfg_split_seam", "diffusion_model")
    if seam == "diffusion_model":
        return pe.WrappersMP.DIFFUSION_MODEL
    if seam == "apply_model":
        return pe.WrappersMP.APPLY_MODEL
    raise RuntimeError(
        f"{getattr(adapter, 'family', 'model')} declares cfg_split_seam={seam!r}, "
        f"which is not one of {list(CFG_SPLIT_SEAMS)}"
    )


def install_cfg_parallel_wrapper(adapter: Adapter, model_options: dict) -> str:
    """Install the split once, on the seam this family's forward reaches.

    Read before write: ``add_wrapper_with_key`` appends under one key, so a
    reload that ran this twice would slice twice.
    """
    import comfy.patcher_extension as pe

    from ..constants import CFG_WRAPPER_KEY

    wrapper_type = cfg_split_seam_type(adapter)
    if not pe.get_wrappers_with_key(
            wrapper_type, CFG_WRAPPER_KEY, model_options, is_model_options=True):
        pe.add_wrapper_with_key(
            wrapper_type, CFG_WRAPPER_KEY, make_cfg_parallel_wrapper(adapter),
            model_options, is_model_options=True)
    return wrapper_type


def cfg_dispatches_per_cond(adapter: Adapter) -> bool:
    """Whether two prompts of different length always take the per-cond
    dispatch. A declared ``cfg_batch_constant`` is a real caption length comfy
    compares by value, so a differing pair never folds; for other families
    comfy's concat rule decides."""
    return (getattr(adapter, "cfg_batch_constant", None) is not None
            and getattr(adapter, "cfg_parallel_supported", True))


def _all_gather_cfg(local):
    """Reassemble the full call from every cfg rank's slice.

    NCCL rejects non-contiguous inputs and several family forwards end in a
    crop view, so the slice is made contiguous before all_gather_into_tensor.
    """
    from xfuser.core.distributed import get_cfg_group

    return get_cfg_group().all_gather(local.contiguous(), dim=0)


def _prefix_cache_sets_the_reductions(model, transformer_options) -> bool:
    """Whether a rank's writable prefix cache can decide how many all-reduces its
    forward runs: the cache device is auto, the only one ComfyUI admits that
    cache for, and Linears of the model share an activation scale over the cfg
    ranks (NVFP4 without a static input scale, quant_activation_scale.py)."""
    from .quant_activation_scale import coverage_of

    policy = (transformer_options or {}).get("qwen_image21_cache") or {}
    coverage = coverage_of(model)
    return (policy.get("device", "auto") == "auto" and coverage is not None
            and coverage.wrapped > 0 and "cfg" in coverage.reducers)


def _agree_on_prefix_cache(arguments: dict, world: int) -> None:
    """Have every cfg rank reuse, fill or go without its writable prefix cache alike.

    A fill calls each block twice and a reuse once, so ranks that differ would
    issue different numbers of all-reduces and wait until the stall budget. They
    differ when one box admits no cache (ComfyUI checks local memory), and when
    one side of a scheduled prompt changes, since a rank reads its own slots
    alone. ComfyUI on one GPU refills every slot of a call when one is unfilled
    and recomputes the prefix when it holds no cache; the ranks do the same, for
    one small all-gather a call. The older cache of ``select_prefix_cache`` is not
    covered: ComfyUI picks it inside the forward for the devices cpu and gpu, and
    for auto under a static patcher (``comfy_managed`` off).
    """
    from comfy.ldm.qwen_image21.model import prefix_cache_key

    x = arguments["x"]
    slots = (arguments.get("prefix_cache") or {}).get(x.device) or []
    filled = False
    if slots:
        key = prefix_cache_key(x, arguments["context"], list(arguments.get("ref_latents") or []),
                               list(arguments.get("image_slots") or []))
        rows = key.split([slot.cache_shape[0] for slot in slots])
        filled = all(slot.key is not None and torch.equal(slot.key, own)
                     for slot, own in zip(slots, rows, strict=True))
    states = _all_gather_cfg(torch.tensor([bool(slots), filled], device=x.device))
    every_held, every_filled = states.reshape(world, 2).all(dim=0).tolist()
    if not every_held:
        arguments["prefix_cache"] = None
    elif not every_filled:
        for slot in slots:
            slot.key = None


def make_cfg_parallel_wrapper(adapter: Adapter):
    """Build the keyed cfg-split wrapper for `adapter`'s family."""
    family = getattr(adapter, "family", "model")
    assert_cfg_parallel_supported(adapter, 2)

    def cfg_parallel_wrapper(executor, *args, **kwargs):
        from . import cfg_pad_rows
        from .cfg_dispatch import dispatch_in_progress

        if cfg_pad_rows.TEXT_ROWS in kwargs:
            # Every stamped call, sliced or dispatched, meets a forward that reads it.
            cfg_pad_rows.assert_read(executor.class_obj, family)
        else:
            # And no call of a stamped render arrives with text but without its count.
            given = inspect.signature(executor.original).bind_partial(*args, **kwargs).arguments
            cfg_pad_rows.assert_not_lost(given.get("context", given.get("c_crossattn")), family)
        world = cfg_world()
        # A rank inside its own per-cond call owns every row of it.
        if world <= 1 or dispatch_in_progress():
            return executor(*args, **kwargs)
        rank = cfg_rank()

        # executor.original is the bound comfy forward; binding the call to
        # its signature lets the slice rule see every argument by name no
        # matter how comfy passed it.
        signature = inspect.signature(executor.original)
        bound = signature.bind_partial(*args, **kwargs)
        # The variadic keyword parameter by its kind, whatever the forward calls it.
        variadic = next((p.name for p in signature.parameters.values()
                         if p.kind is inspect.Parameter.VAR_KEYWORD), None)

        transformer_options = bound.arguments.get("transformer_options")
        variadic_kwargs = bound.arguments.get(variadic) if variadic else None
        if transformer_options is None and isinstance(variadic_kwargs, dict):
            transformer_options = variadic_kwargs.get("transformer_options")

        batch = _leading_batch(bound.arguments.get("x"))
        # A rank runs whole conditionings, so their number must divide as well:
        # one conditioning of two latents is two rows and still one rank's work.
        count = _condition_count(transformer_options)
        if batch is None or batch < world or batch % world != 0 or count % world != 0:
            # Class P, so the driver retires the sample lease CONSUMED: the
            # check reads x's leading batch, comfy's labels and cfg_world() ahead
            # of this call's slice and all-gather, every earlier call's all-gather
            # has returned, and no rank packs a latent until the sampler returns.
            # Batch and labels match across ranks: comfy's free-memory check reads the
            # leanest rank's figure on all of them (actor/cond_batch_agreement.py).
            #
            # A call that does not split comes from a CFG 1.0 sampler that drops
            # the unconditional pass, or from a step cfg_dispatch leaves on this
            # path: three conditionings in one call, a cond it does not read (a
            # default cond, a gligen patch), sides that differ in their hook groups
            # or control objects, or under fsdp a list that would give the ranks
            # different numbers of calls. A plain pair comfy runs as two calls,
            # for low memory among other reasons, never gets here.
            whole = f" of whole conditionings: it holds {count}" if batch and batch % world == 0 else ""
            raise UnsupportedModelError(refusal(
                RefusalClass.PHYSICS,
                f"cfg-parallel got a model call of batch={batch}, which does not split into "
                f"{world} equal slices{whole}. ComfyUI batches cond+uncond into one call only when it "
                "runs both passes, the two conditionings share a cross-attention shape and "
                "free memory holds the pair. "
                "At CFG 1.0 plain Euler skips the unconditional pass. A stock cfg_pp sampler "
                "or alternative Euler can keep it. Prompts that ComfyUI runs as separate calls "
                "render with each rank running its own. That path does not take a default "
                "conditioning, a gligen patch, or two sides that differ in their hooks or "
                "ControlNets, nor under fsdp a list that would give the ranks different numbers "
                "of model calls. "
                "Raise CFG above 1.0 or pick a cfg_pp sampler. For a list like these, or three "
                "conditionings in one call, use a ulysses or ring topology.",
            ))

        if isinstance(transformer_options, dict):
            assert_cfg_attention_output_patches_safe(transformer_options, family)

        for name, value in list(bound.arguments.items()):
            if name == variadic and isinstance(value, dict):
                bound.arguments[name] = {
                    key: _slice_forward_argument(key, item, batch, world, rank)
                    for key, item in value.items()
                }
            else:
                bound.arguments[name] = _slice_forward_argument(
                    name, value, batch, world, rank)

        # Read from facts every rank shares, so all of them exchange or none does.
        if "prefix_cache" in signature.parameters and _prefix_cache_sets_the_reductions(
                executor.class_obj, transformer_options):
            _agree_on_prefix_cache(bound.arguments, world)
        return _all_gather_cfg(executor(*bound.args, **bound.kwargs))

    return cfg_parallel_wrapper
