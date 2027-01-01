"""What a walk needs, from arithmetic alone. Every number here is an estimate; the record holds what was measured."""
from __future__ import annotations

from math import ceil
from typing import NamedTuple

from dgx_monarch.engine.models.magi2.sheet import Magi2Sheet
from dgx_monarch.engine.models.magi2.tensors import BANK, LAYER, tensor_table
from dgx_monarch.engine.rows import BLOCK_ROWS

from ..machine import GIB

# The three speeds come from two records with the published weights: seven runs of 7,959 rows, one run of 30,807 rows.
SOURCE_BYTES_PER_S = 0.58e9  # packed bytes, read and unpacked on the GPU
OPERATIONS_PER_S = 4.4e12  # FP32 products in calls of BLOCK_ROWS rows
SECONDS_PER_EXPERT = 0.32e-3  # finding its rows and starting its calls
OVERHEAD = 4 * GIB  # CUDA, torch and Python
READER = 11 * GIB  # the peak of a process that unpacked the largest matrix on the CPU, as the reader's tests saw it


class Estimate(NamedTuple):
    """One walk with some runs side by side."""

    memory: int  # bytes at the fullest moment
    operations: float  # multiplications and additions of all runs
    reading_s: float
    running_s: float

    def say(self) -> str:
        """Return one line for the screen."""
        return (f"estimate: {self.memory / GIB:.0f} GiB, {self.operations / 1e12:,.0f} TFLOP, reading "
                f"{self.reading_s / 60:.0f} min, running {self.running_s / 60:.0f} min")


def estimate(sheet: Magi2Sheet, rows: int, runs: int, packed_bytes: int) -> Estimate:
    """Count for ``runs`` variants of ``rows`` rows each, over weight files of ``packed_bytes``."""
    dense = len(sheet.dense_layers)
    routed = sheet.layers - dense
    operations = runs * (sheet.layers * _attention(sheet, rows) + dense * _dense(sheet, rows) + routed * _experts(sheet, rows))
    experts = runs * routed * sheet.expert_heads * sheet.experts
    return Estimate(
        _weights(sheet) + runs * _waiting(sheet, rows) + _running(sheet, rows) + READER + OVERHEAD, operations,
        packed_bytes / SOURCE_BYTES_PER_S, operations / OPERATIONS_PER_S + experts * SECONDS_PER_EXPERT)


def _attention(sheet: Magi2Sheet, rows: int) -> float:
    """The matrices around the attention, both hyper-connections, and every query against every key and value."""
    matrices = sheet.width * (2 * sheet.query_width + 2 * sheet.key_width + sheet.query_heads)
    connections = 2 * sheet.state_width * sheet.coefficients
    return 2.0 * rows * (matrices + connections + 2 * rows * sheet.query_width)


def _dense(sheet: Magi2Sheet, rows: int) -> float:
    return 2.0 * rows * 3 * sheet.width * sheet.dense_hidden


def _experts(sheet: Magi2Sheet, rows: int) -> float:
    """Split, merge, shared and class expert, and the routed ones. Each expert's last block is filled up with zeros."""
    beside = sheet.width * (2 * sheet.split_width + 3 * sheet.shared_hidden + 3 * sheet.class_hidden)
    blocks = ceil(rows * sheet.chosen / sheet.experts / BLOCK_ROWS)  # as if the load were even
    banks = sheet.expert_heads * sheet.experts
    return 2.0 * (rows * beside + banks * blocks * BLOCK_ROWS * 3 * sheet.expert_width * sheet.expert_hidden)


def _weights(sheet: Magi2Sheet) -> int:
    """The tensors of the fullest layer, one widened to FP32, and one expert head three times: held, stacked, in reading."""
    table = tensor_table(sheet)
    layers = [sum(facts.bytes for name, facts in table.items()
                  if facts.part == LAYER and name.startswith(f"block.layers.{layer}.")) for layer in range(sheet.layers)]
    widest = max(facts.count * 4 for facts in table.values() if facts.part == LAYER)
    bank = max((sum(facts.bytes for name, facts in table.items() if facts.part == BANK and f".{layer}." in name)
                for layer in range(sheet.layers)), default=0)
    return max(layers) + widest + 3 * bank // sheet.expert_heads


def _waiting(sheet: Magi2Sheet, rows: int) -> int:
    """What a run holds while it waits in front of an expert head, in BF16: its state, three rows and two splits."""
    return 2 * rows * (sheet.state_width + 3 * sheet.width + 2 * sheet.split_width)


def _running(sheet: Magi2Sheet, rows: int) -> int:
    """What the one run at work holds besides: a new state, twice while its blocks are joined, and FP32 products."""
    return rows * (2 * 2 * sheet.state_width + 2 * 4 * (sheet.query_width + 2 * sheet.key_width))
