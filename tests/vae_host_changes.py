"""What code outside this pack can change on one host with a CUDA GPU, for the driver's or the Worker's process.

``make`` puts one of these changes on and ``undo`` takes all of them back.
"""
from __future__ import annotations

import pytest
import torch

_CHANGES = pytest.MonkeyPatch()


def make(name):
    globals()[f"_{name}"]()


def undo():
    _CHANGES.undo()


def _kernel_order():
    """A node's own list, with which torch takes its reference kernel for every large input."""
    import comfy.ops
    from torch.nn.attention import SDPBackend

    _CHANGES.setattr(comfy.ops, "SDPA_BACKEND_PRIORITY", [SDPBackend.MATH])


def _eager_in_this_thread():
    """What ``comfy_kitchen.use_backend("eager")`` sets for the length of its block."""
    from comfy_kitchen.registry import registry

    _CHANGES.setattr(registry._thread_local, "backend_override", "eager", raising=False)


def _eager_first():
    from comfy_kitchen.registry import registry

    order = registry._priority
    _CHANGES.setattr(registry, "_priority", ["eager", *(name for name in order if name != "eager")])


def _own_rope():
    """A node's function over the one of comfy-kitchen that MiniMax H3's attention ends in."""
    from comfy_kitchen.backends import eager

    stock = eager.rms_rope_split_half_

    def rope(q, k, *args, **kwargs):
        a, b = stock(q, k, *args, **kwargs)
        return a.mul_(1.01), b

    _CHANGES.setattr(eager, "rms_rope_split_half_", rope)


def _no_memory_for_attention():
    """The first attention of each unit ends in torch's out-of-memory error."""
    from torch.overrides import TorchFunctionMode

    from dgx_monarch.actor import vae_decode

    run = vae_decode._run_unit

    class Scarce(TorchFunctionMode):
        met = False

        def __torch_function__(self, function, types, args=(), kwargs=None):
            if not self.met and function is torch.nn.functional.scaled_dot_product_attention:
                self.met = True
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")
            return function(*args, **(kwargs or {}))

    def scarce(*args):
        with Scarce():
            return run(*args)

    _CHANGES.setattr(vae_decode, "_run_unit", scarce)
