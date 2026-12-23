"""ComfyUI's real dynamic loader on the CPU. Only comfy_aimdo's native memory is a stand-in.

``ModelPatcherDynamic`` gives a CPU model to the classic patcher, so the
patcher is built for ``cuda:0`` and then pointed at ``cpu:0``. That device
differs from the plain ``cpu`` its host weights report, so the loader makes
its address range and every per layer record as it does for a GPU.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

DEVICE = torch.device("cpu", 0)


class HostBuffer:
    """No pinned memory, which ComfyUI's own settings can ask for too."""

    def __init__(self, *_sizes):
        self.size = 0


class Vbar:
    """The address range of one model, with one copy per layer that ``evict`` takes away."""

    made: list[Vbar] = []

    def __init__(self, size, device, pageout_callback=None):
        assert pageout_callback is None
        self.offset, self.base_addr, self.copies, self.pinned = 0, 4096, {}, []
        self.made.append(self)

    def alloc(self, size):
        address, self.offset = self.base_addr + self.offset, (self.offset + size + 511) & ~511
        return self, address, size

    def fault(self, address, size):
        generation, copy = self.copies.get(address, (0, None))
        if copy is None:
            generation, copy = generation + 1, torch.full((size,), 0xA5, dtype=torch.uint8)
            self.copies[address] = generation, copy
        self.pinned.append(address)
        return bytes([generation])

    def unpin(self, address, _size):
        self.pinned.remove(address)

    def evict(self):
        self.copies = {address: (generation, None) for address, (generation, _copy) in self.copies.items()}

    def loaded_size(self):
        return 0

    def prioritize(self, *_args):
        pass

    def close(self):
        pass


def native(monkeypatch):
    import comfy_aimdo.host_buffer
    import comfy_aimdo.model_vbar
    import comfy_aimdo.torch

    monkeypatch.setattr(comfy_aimdo.host_buffer, "HostBuffer", HostBuffer)
    monkeypatch.setattr(comfy_aimdo.model_vbar, "ModelVBAR", Vbar)
    monkeypatch.setattr(comfy_aimdo.torch, "aimdo_to_tensor", lambda alloc, _device: alloc[0].copies[alloc[1]][1])


def dynamic_patcher(model, load_device, offload_device, **options):
    """``CoreModelPatcher`` as DynamicVRAM sets it, for a decode on the CPU."""
    from comfy.model_patcher import ModelPatcherDynamic

    patcher = ModelPatcherDynamic(model, torch.device("cuda", 0), offload_device, **options)
    assert type(patcher) is ModelPatcherDynamic
    patcher.load_device = DEVICE
    patcher.register_load_device(DEVICE)
    return patcher


@contextmanager
def dynamic_vram():
    """ComfyUI builds its models with the dynamic loader inside this block."""
    import comfy.model_patcher as patchers

    saved = patchers.CoreModelPatcher
    patchers.CoreModelPatcher = dynamic_patcher
    try:
        yield
    finally:
        patchers.CoreModelPatcher = saved
