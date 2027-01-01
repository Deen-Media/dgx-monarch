"""Plain operations: slow, easy to check, and the reference for every fast kernel.

Each one is a pure function of its tensors. None knows a rank, a cable or a
disk. Row work runs in calls of one fixed row count (ops/blocks.py), so a row
gives the same bytes however the rows are shared out.
"""

from .attention import attention
from .blocks import BLOCK_ROWS, in_blocks
from .dense import clamped_silu, gated_dense, linear
from .experts import GroupedRows, grouped_experts
from .norms import rms_norm
from .rotary import RotaryAxis, rotary_angles, rotate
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
    "in_blocks",
    "linear",
    "read_streams",
    "rms_norm",
    "rotary_angles",
    "rotate",
    "route",
    "share_weights",
    "top_k_experts",
    "write_streams",
]
