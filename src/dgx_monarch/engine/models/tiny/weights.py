"""Tiny's weights: random numbers, each tensor from its own seed. A ``WeightSource`` without a disk."""
from __future__ import annotations

import hashlib

import torch

from ...loop.contract import ExpertHead
from .sheet import TinyConfig


def seeded_generator(seed: int, name: str) -> torch.Generator:
    """Return a generator for ``name`` alone, so no tensor depends on the order of making them."""
    digest = hashlib.sha256(f"{seed}|{name}".encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:7], "big"))


class TinyWeights:
    """Makes a tensor when it is first asked for. A process never makes the expert heads of another."""

    def __init__(self, sheet: TinyConfig, seed: int) -> None:
        self._table = sheet.tensors()
        self._seed = seed
        self._made: dict[str, torch.Tensor] = {}

    @property
    def identity(self) -> str:
        """The seed says which weights these are."""
        return f"random numbers from seed {self._seed}"

    def __getitem__(self, name: str) -> torch.Tensor:
        """Return a tensor that is not part of an expert bank."""
        if self._table[name].per_head:
            raise KeyError(f"{name} is an expert bank; ask for one head of it")
        return self._get(name, name)

    def expert_head(self, layer: int, head: int) -> ExpertHead:
        """Return the expert weights of one head of one layer."""
        names = [f"layer{layer}.experts.{part}" for part in ExpertHead._fields]
        return ExpertHead(*(self._get(name, f"{name}.head{head}") for name in names))

    def _get(self, name: str, seed_name: str) -> torch.Tensor:
        if seed_name not in self._made:
            self._made[seed_name] = self._make(name, seed_name)
        return self._made[seed_name]

    def _make(self, name: str, seed_name: str) -> torch.Tensor:
        """Products are stored in BF16, norms and stream weights in FP32."""
        shape, start, _ = self._table[name]
        noise = torch.randn(shape, generator=seeded_generator(self._seed, seed_name), dtype=torch.float32)
        if start == "normal":
            return (noise * shape[-1] ** -0.5).to(torch.bfloat16)
        if start == "ones":
            return 1.0 + 0.1 * noise
        return torch.eye(*shape) + 0.05 * noise
