"""A small copy of MAGI-2 with random weights: the same kinds of layer, class, stream and expert head, tiny sizes.

It shows nothing. It runs the whole forward pass on a CPU in seconds.
"""
from __future__ import annotations

import hashlib

import torch

from ...loop.contract import FusedExpertHead
from .sheet import Magi2Sheet
from .tensors import BANK, TensorFacts, layer_name, tensor_table
from .unpacked import UnpackedBank

# As in the real model: 3 classes, 4 streams, 8 query heads per key head, 16 expert heads, 8 chosen experts.
SMALL = Magi2Sheet(
    layers=4, dense_layers=(0, 3), width=72, picture_channels=10, sound_channels=14, text_channels=20,
    query_heads=16, key_heads=2, head_width=32, turned_pairs=12, dense_hidden=40,
    experts=12, expert_width=12, expert_hidden=16, shared_hidden=24, class_hidden=20, piece_heads=2,
)


class RandomWeights:
    """Makes a tensor when it is first asked for, each from its own seed. A ``BankSource`` without a disk."""

    def __init__(self, sheet: Magi2Sheet, seed: int) -> None:
        self._sheet = sheet
        self._table = tensor_table(sheet)
        self._seed = seed
        self._made: dict[str, torch.Tensor] = {}

    @property
    def identity(self) -> str:
        """The seed says which weights these are."""
        return f"random numbers from seed {self._seed}"

    def __getitem__(self, name: str) -> torch.Tensor:
        """Return a tensor that is not part of an expert bank."""
        facts = self._table[name]
        if facts.part == BANK:
            raise KeyError(f"{name} is an expert bank; ask for some heads of it with bank()")
        return self._get(name, facts, facts.shape).view(facts.asked)

    def bank(self, layer: int, heads: range) -> UnpackedBank:
        """Lend the expert weights of some heads of one layer."""
        return UnpackedBank(layer, heads, self.fused_expert_head)

    def fused_expert_head(self, layer: int, head: int) -> FusedExpertHead:
        """Return the expert weights of one head of one layer."""
        found = []
        for part in ("W_gate_up", "W_down"):
            name = layer_name(layer, f"mlp.moe_mlp.{part}")
            facts = self._table[name]
            found.append(self._get(f"{name}.head{head}", facts, (self._sheet.experts, *facts.shape[1:])))
        return FusedExpertHead(*found)

    def _get(self, key: str, facts: TensorFacts, shape: tuple[int, ...]) -> torch.Tensor:
        if key not in self._made:
            digest = hashlib.sha256(f"{self._seed}|{key}".encode()).digest()
            generator = torch.Generator().manual_seed(int.from_bytes(digest[:7], "big"))
            noise = torch.randn(shape, generator=generator, dtype=torch.float32)
            # Matrices keep the size of a row; norms lie near 1; biases and sinks are small numbers.
            made = noise * (shape[-1] ** -0.5 if len(shape) > 1 else 0.1) + key.endswith("norm.weight")
            self._made[key] = made.to(torch.bfloat16 if facts.stored == "BF16" else torch.float32)
        return self._made[key]
