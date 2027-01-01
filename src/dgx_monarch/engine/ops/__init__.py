"""Plain operations: slow, easy to check, and the reference for every fast kernel.

Each one is a pure function of its tensors. None knows a rank, a cable or a
disk. Row work runs in calls of one fixed row count (ops/blocks.py), so a row
gives the same bytes however the rows are shared out.
"""

from .attention import attention, gate_heads, scored_sink_attention
from .blocks import BLOCK_ROWS, in_blocks
from .by_class import affine, in_blocks_by_class, linear_by_class, rms_linear_by_class, rms_norm_by_class
from .dense import clamped_silu, gated_dense, linear
from .experts import GroupedRows, grouped_experts, grouped_fused_experts
from .fused import Activation, clamped_gate, fused_dense_by_class, fused_product, split_fused
from .norms import rms_norm
from .resample import cubic, lanczos, linear_falloff, resample
from .rotary import RotaryAxis, band_angles, rotary_angles, rotate, rotate_pairs
from .routing import route, route_by_logistic, share_weights, top_k_experts
from .streams import (
    balanced,
    logistic,
    read_streams,
    read_streams_by_row,
    row_logs,
    row_shares,
    write_streams,
    write_streams_by_row,
)
from .waves import waves

__all__ = [
    "BLOCK_ROWS",
    "Activation",
    "GroupedRows",
    "RotaryAxis",
    "affine",
    "attention",
    "balanced",
    "band_angles",
    "clamped_gate",
    "clamped_silu",
    "cubic",
    "fused_dense_by_class",
    "fused_product",
    "gate_heads",
    "gated_dense",
    "grouped_experts",
    "grouped_fused_experts",
    "in_blocks",
    "in_blocks_by_class",
    "lanczos",
    "linear",
    "linear_by_class",
    "linear_falloff",
    "logistic",
    "read_streams",
    "read_streams_by_row",
    "resample",
    "rms_linear_by_class",
    "rms_norm",
    "rms_norm_by_class",
    "rotary_angles",
    "rotate",
    "rotate_pairs",
    "route",
    "route_by_logistic",
    "row_logs",
    "row_shares",
    "scored_sink_attention",
    "share_weights",
    "split_fused",
    "top_k_experts",
    "waves",
    "write_streams",
    "write_streams_by_row",
]
