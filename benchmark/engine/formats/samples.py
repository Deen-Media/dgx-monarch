#!/usr/bin/env python3
"""The sample experts that every format is proven on, and their original weights.

    samples.py            fetch the originals that are missing and print their sizes

Six experts: numbers 17 and 2504 (routing head 0, expert 17, and head 9,
expert 200) of the expert layers 2, 20 and 36. One dense matrix of layer 2.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from fetch import Store  # noqa: E402

from dgx_monarch.engine.formats import bf16  # noqa: E402

LAYERS = (2, 20, 36)
PER_HEAD = 256
HEAD_EXPERTS = ((0, 17), (9, 200))
EXPERTS = tuple(PER_HEAD * head + expert for head, expert in HEAD_EXPERTS)
# Rows of the joined bank. Gate rows come first.
ROWS = {"gate": slice(0, 2048), "up": slice(2048, 4096)}
DENSE = "block.layers.2.mlp.shared_down_proj"  # [6144, 2048]


def bank(layer: int, which: str) -> str:
    """The name of an expert bank: ``gate_up`` [4096, 4096, 512] or ``down`` [4096, 512, 2048]."""
    return f"block.layers.{layer}.mlp.moe_mlp.W_{which}"


def original_file(layer: int) -> str:
    """The file of the original set that holds a layer."""
    return f"model-{layer + 2:05d}-of-00041.safetensors"


def original(store: Store, layer: int, expert: int) -> dict[str, torch.Tensor]:
    """Gate [2048, 512], up [2048, 512] and down [512, 2048] of one expert, in BF16."""
    read = {which: bf16.slow({"weight": store.tensor("ORIG", original_file(layer), bank(layer, which), expert)}, [0])
            .bf16()[0] for which in ("gate_up", "down")}
    return {**{name: read["gate_up"][rows] for name, rows in ROWS.items()}, "down": read["down"]}


def original_dense(store: Store) -> torch.Tensor:
    """The dense sample matrix [6144, 2048] in BF16."""
    return store.tensor("ORIG", original_file(2), f"{DENSE}.weight")


def main() -> int:
    """Fetch what is missing and print sizes, spread and the megabytes used."""
    store = Store()
    before = store.ledger.total()
    for layer in LAYERS:
        for expert in EXPERTS:
            parts = original(store, layer, expert)
            print(f"layer {layer:2} expert {expert:4}", *(
                f"{name} {list(w.shape)} spread {w.float().std():.5f} largest {w.float().abs().max():.4f}"
                for name, w in parts.items()), sep="  ")
    dense = original_dense(store).float()
    print(f"{DENSE} {list(dense.shape)} spread {dense.std():.5f} largest {dense.abs().max():.4f}")
    total = store.ledger.total()
    print(f"all users since this start {(total - before) / 1e6:.2f} MB, in all {total / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
