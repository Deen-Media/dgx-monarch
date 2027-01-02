"""The table of MAGI-2's tensors: name, shape, stored type, part and role of each. It loads no torch."""
from __future__ import annotations

from dataclasses import dataclass

from .sheet import Magi2Sheet

ADAPTER = "adapter"  # the input projections and output heads
LAYER = "layer"  # everything in a layer that every process holds whole
BANK = "bank"  # the expert weights of a layer, held by expert head
STORED_BYTES = {"FP32": 4, "BF16": 2}


@dataclass(frozen=True)
class TensorFacts:
    """One tensor. ``blocks`` is the number of classes when it is a class block (1.3), else 1.

    ``by_class`` marks the matrices and norms of a layer that a forward pass
    takes with the classes in front, also where all classes share one.
    """

    shape: tuple[int, ...]
    stored: str  # the type in the original files: FP32 or BF16
    part: str
    role: str
    rule: str
    blocks: int = 1
    by_class: bool = False

    @property
    def asked(self) -> tuple[int, ...]:
        """The shape in which a source hands it to a forward pass, S-NORM-3 and S-LIN-1."""
        first, *rest = self.shape
        return (self.blocks, first // self.blocks, *rest) if self.by_class else self.shape

    @property
    def count(self) -> int:
        """How many numbers it holds."""
        found = 1
        for size in self.shape:
            found *= size
        return found

    @property
    def bytes(self) -> int:
        """Its size in the original files."""
        return self.count * STORED_BYTES[self.stored]


def layer_name(layer: int, name: str) -> str:
    """Return the full name of a layer's tensor."""
    return f"block.layers.{layer}.{name}"


def tensor_table(sheet: Magi2Sheet) -> dict[str, TensorFacts]:
    """Return every tensor of the model by name, in the order of chapter 26 of the specification."""
    table = _adapters(sheet)
    for layer in range(sheet.layers):
        dense = sheet.is_dense(layer)
        rows = _every_layer(sheet, sheet.classes if dense else 1) | (_dense(sheet) if dense else _experts(sheet))
        table |= {layer_name(layer, name): facts for name, facts in rows.items()}
    return table


def _adapters(sheet: Magi2Sheet) -> dict[str, TensorFacts]:
    """Chapter 26.1."""
    table = {}
    for kind, channels, what in (
        ("video", sheet.picture_channels, "picture latent"),
        ("audio", sheet.sound_channels, "sound latent"),
        ("text", sheet.text_channels, "text feature"),
    ):
        name = f"pre_adapter.{kind}_embedder"
        table[f"{name}.weight"] = TensorFacts(
            (sheet.state_width, channels), "FP32", ADAPTER, f"{what} to state", "S-IN-1")
        table[f"{name}.bias"] = TensorFacts(
            (sheet.state_width,), "FP32", ADAPTER, f"{what} to state, constant part", "S-IN-1")
    for kind, channels, what in (
        ("video", sheet.picture_channels, "picture velocity"), ("audio", sheet.sound_channels, "sound velocity"),
    ):
        table[f"post_adapter.final_linear_{kind}.weight"] = TensorFacts(
            (channels, sheet.state_width), "FP32", ADAPTER, f"state to {what}", "S-OUT-2")
    return table


def _every_layer(sheet: Magi2Sheet, blocks: int) -> dict[str, TensorFacts]:
    """Chapter 26.2. ``blocks`` counts the class blocks of all but the last norm, which always has one per class."""

    def row(size: int, *rest: int, stored: str = "FP32", role: str, rule: str) -> TensorFacts:
        return TensorFacts((blocks * size, *rest), stored, LAYER, role, rule, blocks, True)

    table = {}
    for part, what in (("mhc_attn", "attention"), ("mhc_mlp", "the feed-forward")):
        table[f"{part}.proj.weight"] = row(
            sheet.coefficients, sheet.state_width, role=f"state to the coefficients around {what}", rule="S-HC-1")
        table[f"{part}.bias"] = TensorFacts(
            (sheet.coefficients,), "FP32", LAYER, f"constant part of the coefficients around {what}", "S-HC-1")
    fused = sheet.query_width + 2 * sheet.key_width
    return table | {
        "attention.pre_norm.weight": row(sheet.width, role="norm before attention", rule="S-ATT-1"),
        "attention.linear_qkv.weight": row(
            fused, sheet.width, stored="BF16", role="queries, keys and values", rule="S-ATT-2"),
        "attention.q_norm.weight": row(sheet.head_width, role="norm of each query head", rule="S-ATT-3"),
        "attention.k_norm.weight": row(sheet.head_width, role="norm of each key head", rule="S-ATT-3"),
        "attention.sinks": TensorFacts(
            (sheet.query_heads,), "FP32", LAYER, "learned score of the empty key", "S-ATT-7"),
        "attention.linear_g.weight": row(
            sheet.query_heads, sheet.width, role="gate of each query head", rule="S-ATT-8"),
        "attention.linear_proj.weight": row(
            sheet.width, sheet.query_width, stored="BF16", role="joined heads to stream width", rule="S-ATT-10"),
        "mlp.pre_norm.weight": TensorFacts(
            (sheet.classes * sheet.width,), "FP32", LAYER, "norm before the feed-forward", "S-NORM-3", sheet.classes, True),
    }


def _dense(sheet: Magi2Sheet) -> dict[str, TensorFacts]:
    """Chapter 26.3."""
    return {
        "mlp.gate_up_proj.weight": _matrix(
            2 * sheet.dense_hidden, sheet.width, "gate and up, per class", "S-DENSE-1", sheet.classes),
        "mlp.down_proj.weight": _matrix(
            sheet.width, sheet.dense_hidden, "back to stream width, per class", "S-DENSE-1", sheet.classes),
    }


def _experts(sheet: Magi2Sheet) -> dict[str, TensorFacts]:
    """Chapter 26.4. An expert bank names its experts by 'experts per head' times head plus expert."""
    banks = sheet.expert_heads * sheet.experts
    return {
        "mlp.split_linear.weight": _matrix(sheet.split_width, sheet.width, "stream to expert heads", "S-EXP-2"),
        "mlp.moe_mlp.router.weight": TensorFacts(
            (banks, sheet.expert_width), "FP32", LAYER, "score of each expert, one row each", "S-ROUTE-1"),
        "mlp.moe_mlp.router.expert_bias": TensorFacts(
            (banks,), "FP32", LAYER, "steers the choice of experts only", "S-ROUTE-2"),
        "mlp.moe_mlp.W_gate_up": TensorFacts(
            (banks, 2 * sheet.expert_hidden, sheet.expert_width), "BF16", BANK, "gate and up of each expert",
            "S-EXP-3"),
        "mlp.moe_mlp.W_down": TensorFacts(
            (banks, sheet.expert_width, sheet.expert_hidden), "BF16", BANK, "output of each expert", "S-EXP-3"),
        "mlp.merge_linear.weight": _matrix(sheet.width, sheet.split_width, "expert heads to stream", "S-EXP-5"),
        "mlp.shared_gate_up_proj.weight": _matrix(
            2 * sheet.shared_hidden, sheet.width, "shared expert, gate and up", "S-EXP-6"),
        "mlp.shared_down_proj.weight": _matrix(
            sheet.width, sheet.shared_hidden, "shared expert, output", "S-EXP-6"),
        "mlp.modality_gate_up_proj.weight": _matrix(
            2 * sheet.class_hidden, sheet.width, "class expert, gate and up", "S-EXP-7", sheet.classes),
        "mlp.modality_down_proj.weight": _matrix(
            sheet.width, sheet.class_hidden, "class expert, output", "S-EXP-7", sheet.classes),
    }


def _matrix(out: int, into: int, role: str, rule: str, blocks: int = 1) -> TensorFacts:
    """A BF16 matrix [out, in], once or once per class."""
    return TensorFacts((blocks * out, into), "BF16", LAYER, role, rule, blocks, True)
