"""Invalidate pending stock loads across GPU-thread setup and cache changes."""
from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from functools import wraps
from typing import Any, TypeVar, cast

_F = TypeVar("_F", bound=Callable[..., Any])


def setup_key(env: dict, fabric: dict[str, str]) -> tuple:
    """Identity for persistent setup state. Live worker policy is separate."""
    return (
        env["setup_generation"], env["rank"], env["world"], env["master_addr"],
        env["master_port"], tuple(sorted(env["topology"].items())), tuple(sorted(fabric.items())),
        os.path.expanduser(env["comfy_dir"]), env.get("gpus_per_host", 1),
        env.get("local_gpu_index", 0), env.get("attention", "TORCH_FLASH"),
        bool(env.get("sync_ulysses", True)),
        bool(env.get("rdma_latent_return", False)), env.get("rdma_min_bytes"),
        int(env.get("pipeline_depth", 1) or 1),
    )


@contextmanager
def _changing(worker: Any) -> Iterator[None]:
    """A replacement setup may itself invoke teardown and reapply policy."""
    state = getattr(worker, "_dual_bake", None)
    if state is None:
        yield
        return
    token = object()
    try:
        with state.lock:
            state.current = None
            state.changes.add(token)
        yield
    finally:
        with state.lock:
            state.changes.discard(token)


def changes_state(fn: _F) -> _F:
    """Keep queued readers from publishing across a change, even on interruption."""
    @wraps(fn)
    def wrapped(worker: Any, *args: Any, **kwargs: Any) -> Any:
        with _changing(worker):
            return fn(worker, *args, **kwargs)

    return cast(_F, wrapped)


def clear_cache(worker: Any, level: str, drop_resident: Callable) -> dict:
    with _changing(worker) if level == "hard" else nullcontext():
        return _clear(worker, level, drop_resident)


def _clear(worker: Any, level: str, drop_resident: Callable) -> dict:
    if level != "pool":  # The decode relief asks for the device pool alone.
        drop_resident(worker)
    if worker._setup_key is None:
        # Touching CUDA before setup would bind the wrong device.
        return worker.status_snapshot()
    import comfy.model_management as mm

    if level == "hard":
        worker.store.unload_all()
        # RDMA ownership is left alone, as in _unload_impl.
    import gc

    gc.collect()  # first: memory that only the collection frees must leave the pool too
    mm.soft_empty_cache()
    return worker.status_snapshot()
