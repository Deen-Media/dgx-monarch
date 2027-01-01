"""Tiny's sheet: its sizes, the job it can do, and the table of its tensors. It loads no torch."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

DENSE = "dense"
EXPERTS = "experts"


class TensorFacts(NamedTuple):
    """One tensor of the table. ``start`` names how its random values are made."""

    shape: tuple[int, ...]
    start: str = "normal"  # normal, ones, or near_identity
    per_head: bool = False  # part of an expert bank, made and loaded one head at a time


@dataclass(frozen=True)
class TinyConfig:
    """The sizes."""

    layers: tuple[str, ...] = (DENSE, EXPERTS, EXPERTS, DENSE)
    width: int = 128
    query_heads: int = 8
    key_heads: int = 4
    dense_hidden: int = 160
    expert_heads: int = 8
    piece_heads: int = 2
    experts: int = 12
    chosen: int = 3
    expert_hidden: int = 24
    limit: float = 2.0
    picture_channels: int = 10
    sound_channels: int = 6
    vocabulary: int = 256
    streams: int = 4
    eps: float = 1e-6
    axes: tuple[tuple[int, float], ...] = ((8, 100.0), (4, 50.0), (4, 50.0))  # channels and frequency base
    steps: int = 16
    shift: float = 3.0

    def __post_init__(self) -> None:
        """Refuse sizes that do not fit together."""
        if self.width % self.query_heads or self.width % self.expert_heads:
            raise ValueError(f"the width {self.width} does not divide into the heads")
        if sum(width for width, _ in self.axes) > self.head_width:
            raise ValueError(f"the position axes need more than the head width {self.head_width}")
        if not set(self.layers) <= {DENSE, EXPERTS}:
            raise ValueError(f"unknown kind of layer in {self.layers}")

    @property
    def head_width(self) -> int:
        """Channels of one attention head."""
        return self.width // self.query_heads

    @property
    def expert_width(self) -> int:
        """Channels of one expert head."""
        return self.width // self.expert_heads

    def tensors(self) -> dict[str, TensorFacts]:
        """Return every tensor by name. Shapes of expert banks are those of one head."""
        width = self.width
        table = {
            "in.picture": TensorFacts((width, self.picture_channels)),
            "in.sound": TensorFacts((width, self.sound_channels)),
            "in.text": TensorFacts((self.vocabulary, width)),
            "in.time": TensorFacts((width, width)),
            "out.streams": TensorFacts((self.streams,), "ones"),
            "out.norm": TensorFacts((width,), "ones"),
            "out.picture": TensorFacts((self.picture_channels, width)),
            "out.sound": TensorFacts((self.sound_channels, width)),
        }
        for index, kind in enumerate(self.layers):
            table |= {f"layer{index}.{name}": facts for name, facts in self._layer(kind).items()}
        return table

    def _layer(self, kind: str) -> dict[str, TensorFacts]:
        """The tensors of one layer: an attention part, then a dense or an expert part."""
        width, keys = self.width, self.key_heads * self.head_width
        table = {
            "attention.query": TensorFacts((width, width)),
            "attention.key": TensorFacts((keys, width)),
            "attention.value": TensorFacts((keys, width)),
            "attention.out": TensorFacts((width, width)),
            "attention.sink_key": TensorFacts((self.key_heads, self.head_width)),
            "attention.sink_value": TensorFacts((self.key_heads, self.head_width)),
        }
        for part in ("attention", kind):
            table |= {
                f"{part}.norm": TensorFacts((width,), "ones"),
                f"{part}.read": TensorFacts((self.streams,), "ones"),
                f"{part}.mix": TensorFacts((self.streams, self.streams), "near_identity"),
                f"{part}.write": TensorFacts((self.streams,), "ones"),
            }
        if kind == DENSE:
            hidden = self.dense_hidden
            return table | {
                "dense.gate": TensorFacts((hidden, width)),
                "dense.up": TensorFacts((hidden, width)),
                "dense.down": TensorFacts((width, hidden)),
            }
        count, hidden, narrow = self.experts, self.expert_hidden, self.expert_width
        return table | {
            "experts.router": TensorFacts((count, narrow), per_head=True),
            "experts.gate": TensorFacts((count, hidden, narrow), per_head=True),
            "experts.up": TensorFacts((count, hidden, narrow), per_head=True),
            "experts.down": TensorFacts((count, narrow, hidden), per_head=True),
        }


@dataclass(frozen=True)
class TinyJob:
    """What to make. The defaults give 641 rows: five full blocks and one row more."""

    picture: tuple[int, int, int] = (3, 12, 14)  # frames, height, width
    sound: int = 100
    text: str = "a small red kite over the quiet water"
    seed: int = 7
    weight_seed: int = 1

    @property
    def rows(self) -> int:
        """Picture, sound and text rows together; a text row is one UTF-8 byte."""
        frames, height, width = self.picture
        return frames * height * width + self.sound + len(self.text.encode())
