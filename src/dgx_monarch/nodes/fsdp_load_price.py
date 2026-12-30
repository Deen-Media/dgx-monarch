"""What a load costs the driver's box where the Init node's preset declares FSDP.

A full-precision file takes the streaming build, which commits one rank's
share of the file (``driver_footprint.fsdp_shard_build_bytes``). An fp8 or int8
file takes FSDP2's direct wrap, where each block moves at full size
(adapters/fsdp.py), and costs the Worker's own bound for it
(``capacity_fit.fsdp_required_bytes``). Neither runs from a slab, whatever
``slab_weights`` says: ``worker_env.slab_mode_effective`` is False under FSDP.
So where neither is proven, with two ranks on this box or a kind that cannot be
read, the price is the stock load's and never the smaller one of a slab.
Two 61.7 GiB bf16 H3 legs at uly2+fsdp built shards with slab_weights on.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar

from .. import box_names, driver_footprint, residency_mode
from ..topology import declares_fsdp

_Residency = TypeVar("_Residency", bool | str, bool | str | None)


def _preset(mesh: Any) -> str:
    return getattr(mesh, "topology_preset", "auto")


def slab_blocker(mesh: Any) -> str:
    """Why no consent brings slab residency to this mesh's preset, or ``""``."""
    preset = _preset(mesh)
    if not declares_fsdp(preset):
        return ""
    return (f"the topology {preset} shards the weights over the Workers with FSDP, "
            "and a sharded load uses no slab")


def _world_with_one_rank_here(mesh: Any, worker_args: Mapping[str, Any] | None) -> int:
    """The world of an FSDP load that puts exactly one rank on this box, or 0."""
    if not declares_fsdp(_preset(mesh)):
        return 0
    if residency_mode.requested(worker_args):
        return 0  # comfy-managed owns the weights, and refuses FSDP on its own
    world = getattr(mesh, "world", None)
    if isinstance(world, bool) or not isinstance(world, int) or world < 2:
        return 0
    # The documented streaming discount requires exactly one local shard
    # on the first host. A later local Worker still incurs the full price.
    handle = box_names.pricing_handle(mesh)
    per_host = getattr(handle, "gpus_per_host", None)
    if type(per_host) is not int or per_host != 1 or not driver_footprint.rank0_co_resident(mesh):
        return 0
    if hasattr(handle, "world") and (handle.world != world or box_names.local_actor_indices(handle) != (0,)):
        return 0
    return world


def fsdp_shard_world(mesh: Any, worker_args: Mapping[str, Any] | None,
                     quant_kind: str) -> int:
    """The world of the streaming shard build this load will run, or 0.

    0 is the whole-file price, so every unknown keeps the refusing number. Only
    the price moves: a refusal still reaches the same quarantine and consent
    arms. The render site's checks ask this same rule for the same load.
    """
    try:
        from ..adapters.fsdp import FSDP_ADMITTED_CHECKPOINT_KINDS, FSDP_ADMITTED_QUANT_KINDS

        # The block-scaled kinds shard nothing at all (adapters/fsdp.py).
        if quant_kind not in FSDP_ADMITTED_CHECKPOINT_KINDS - FSDP_ADMITTED_QUANT_KINDS:
            return 0
        return _world_with_one_rank_here(mesh, worker_args)
    except Exception:  # every unknown keeps the whole-file price
        return 0


def placed_as(mesh: Any, worker_args: Mapping[str, Any] | None, quant_kind: str,
              residency: _Residency) -> _Residency:
    """The residency this load is priced at: ``residency``, or under FSDP the direct wrap or stock."""
    if not declares_fsdp(_preset(mesh)) or residency == residency_mode.MODE_COMFY_MANAGED:
        return residency
    try:
        from ..adapters.fsdp import FSDP_ADMITTED_QUANT_KINDS

        if quant_kind in FSDP_ADMITTED_QUANT_KINDS and _world_with_one_rank_here(mesh, worker_args):
            return residency_mode.MODE_FSDP_WRAP
    except Exception:  # an unknown keeps the stock price
        pass
    return False
