"""The fabric environment a Worker setup writes into its actor process.

A setup puts its profile's NCCL, Gloo and UCX variables into ``os.environ``
before CUDA or ComfyUI is imported (``worker_env.setup_impl``). A later setup
in the same process writes its own profile, and a variable the new profile
no longer names must not live on from the old one: each setup first puts back
what the setup before it replaced, then writes its own, and remembers what it
replaced. A variable the process had before any setup (from the Worker
loop's environment) comes back with its own value; one it did not have goes.
"""
from __future__ import annotations

import os
from typing import Any

from ..log import get_logger

log = get_logger(__name__)

_WRITTEN = "_fabric_replaced"  # on the worker: {variable: the value it had before this setup, or None}


def repair(fabric: dict[str, str]) -> dict[str, str]:
    """This host's rails in place of a socket selector that selects nothing up (``fabric_rails``)."""
    from ..config import fixup_fabric_ifaces

    fabric, rail_note = fixup_fabric_ifaces(fabric)
    if rail_note:
        log.warning("%s", rail_note)
    return fabric


def restore(worker: Any) -> None:
    """Put back every variable the last ``apply`` replaced, as it was before."""
    replaced = getattr(worker, _WRITTEN, None) or {}
    for key, value in replaced.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    setattr(worker, _WRITTEN, {})


def apply(worker: Any, fabric: dict[str, str]) -> None:
    """Write this setup's fabric variables, after putting back the previous setup's."""
    restore(worker)
    setattr(worker, _WRITTEN, {key: os.environ.get(key) for key in fabric})
    os.environ.update(fabric)
