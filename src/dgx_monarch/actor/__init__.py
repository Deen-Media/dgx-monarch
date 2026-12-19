"""Actor-side runtime: the GPUWorker actor and its comfy bridge.

The worker code runs inside Monarch worker procs, one per GPU. The driver (the
ComfyUI process) imports parts of this package too, such as the actor class,
capacity quote rows, artifact identity helpers and typed errors, but must not
import comfy state or load Monarch native bindings before driver startup runs.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .worker import GPUWorker as GPUWorker

__all__ = ["GPUWorker"]


def __getattr__(name: str) -> Any:
    if name == "GPUWorker":
        from .worker import GPUWorker

        globals()["GPUWorker"] = GPUWorker
        return GPUWorker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
