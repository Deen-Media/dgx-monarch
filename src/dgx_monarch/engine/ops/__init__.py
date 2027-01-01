"""Plain operations: slow, easy to check, and the reference for every fast kernel.

Each one is a pure function of its tensors. None knows a rank, a cable or a
disk. Row work runs in calls of one fixed row count (ops/blocks.py), so a row
gives the same bytes however the rows are shared out. Five of them do not:
``unit_rms``, ``unit_deviation``, ``half_speeds``, ``rotate_halves`` and
``written_attention`` work on what they are given in one call. They serve the
parts around a network, which one machine computes alone.
"""

from .attention import attention, written_attention
from .blocks import BLOCK_ROWS, in_blocks
from .dense import clamped_silu, gated_dense, linear
from .experts import GroupedRows, grouped_experts
from .norms import rms_norm, unit_deviation, unit_rms
from .rotary import RotaryAxis, half_speeds, rotary_angles, rotate, rotate_halves
from .routing import route, share_weights, top_k_experts
from .streams import read_streams, write_streams

__all__ = [
    "BLOCK_ROWS",
    "GroupedRows",
    "RotaryAxis",
    "attention",
    "clamped_silu",
    "gated_dense",
    "grouped_experts",
    "half_speeds",
    "in_blocks",
    "linear",
    "read_streams",
    "rms_norm",
    "rotary_angles",
    "rotate",
    "rotate_halves",
    "route",
    "share_weights",
    "top_k_experts",
    "unit_deviation",
    "unit_rms",
    "write_streams",
    "written_attention",
]
