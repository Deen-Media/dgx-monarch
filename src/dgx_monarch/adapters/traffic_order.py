"""Keep the sequence group's traffic apart from FSDP's on more than two Sparks.

FSDP gathers every block's weights over all ranks. With more than two ranks Ulysses
exchanges tokens inside a smaller group, between those gathers. NCCL's launch-order
guard (actor/worker_env.py) fixes the order in which the two start. From CUDA 12.3 on
it lets them overlap on the GPU, as NCCL documents NCCL_LAUNCH_ORDER_IMPLICIT.
A community report on four Sparks saw 7 of 22 ``uly2+fsdp`` renders stop for good,
and none of 27 with a wait on both sides of the gather (docs/TROUBLESHOOTING.md #13).

``settle`` is that wait. It runs around every exchange inside the sequence group, and
only where ``needed`` says so. Everywhere else it reads one flag and returns.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from ..log import get_logger

log = get_logger(__name__)

_apart = False


def needed(topology: Mapping[str, Any], world: int) -> bool:
    """Whether FSDP and a sequence split share more than two ranks."""
    sequence = int(topology.get("ulysses", 1)) * int(topology.get("ring", 1))
    return bool(topology.get("fsdp")) and sequence > 1 and int(world) > 2


def bind(topology: Mapping[str, Any], world: int) -> None:
    """Set the wait for this setup. Every setup calls it, so none inherits the last one's."""
    global _apart
    _apart = needed(topology, world)
    if _apart:
        log.info("FSDP beside a sequence split on %d ranks: each exchange waits for the traffic before it",
                 int(world))


def settle() -> None:
    """Wait until the GPU has finished everything issued so far, where this setup needs it."""
    if _apart:
        torch.cuda.synchronize()
