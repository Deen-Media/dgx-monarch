"""MAGI-2's sheets: every size and every settled number of the network and of its sampler, as data. It loads no torch.

The values written here are those of the published model. A test builds a small
copy of the same structure by giving other sizes. What the specification leaves
open is not here but in choices.py.
"""
from __future__ import annotations

from dataclasses import dataclass

AXES = ("time", "height", "width", "word")  # the columns of a row's position, S-ROPE-1


@dataclass(frozen=True)
class Magi2Sheet:
    """The sizes, and the numbers of the formulas."""

    # Layers, S-LAYER-1. All layers but the dense ones route through experts.
    layers: int = 40
    dense_layers: tuple[int, ...] = (0, 1, 38, 39)

    # The state of a row, S-HC-0, and what goes in and out, S-IN-1 and S-OUT-2.
    width: int = 6144
    streams: int = 4
    classes: int = 3
    picture_channels: int = 48
    sound_channels: int = 64
    text_channels: int = 5120

    # Attention, S-ATT-2.
    query_heads: int = 64
    key_heads: int = 8
    head_width: int = 128

    # Feed-forward, S-DENSE-1 and S-EXP-1 to S-EXP-7.
    dense_hidden: int = 16384
    expert_heads: int = 16
    experts: int = 256
    chosen: int = 8
    expert_width: int = 512
    expert_hidden: int = 2048
    shared_hidden: int = 2048
    class_hidden: int = 2048
    piece_heads: int = 1  # expert heads in one call; no rule of the model

    # Numbers of the formulas.
    time_channels: int = 64  # S-TIME-3
    turned_pairs: int = 48  # S-ROPE-1: channel pairs of a head that the positions turn
    limit: float = 7.0  # S-ACT-1
    slope: float = 1.702  # S-ACT-1
    shift: float = 1.0  # S-ACT-1
    write_gain: float = 2.0  # S-HC-2
    mixing_rounds: int = 20  # S-HC-4
    expert_factor: float = 5.16  # S-ROUTE-3
    share_floor: float = 1e-12  # S-ROUTE-3

    # The clock that picture and sound share, S-ROPE-7, S-ROPE-8 and S-REF-5.
    ticks_per_second: float = 5.0
    sound_samples_per_second: int = 44100
    samples_per_sound_row: int = 1024
    frames_per_slice: int = 4  # slice 0 holds one frame
    reference_frames_per_second: float = 12.5

    def __post_init__(self) -> None:
        """Refuse sizes that do not fit together."""
        if self.query_heads % self.key_heads:
            raise ValueError(f"{self.query_heads} query heads do not group over {self.key_heads} key heads")
        if 2 * self.turned_pairs > self.head_width:
            raise ValueError(f"{self.turned_pairs} turned pairs need more than the head width {self.head_width}")
        if self.turned_pairs % len(AXES):
            raise ValueError(f"{self.turned_pairs} turned pairs do not divide over {len(AXES)} axes")
        if self.time_channels % 2 or self.time_channels > self.width:
            raise ValueError(f"{self.time_channels} time channels do not fit the width {self.width}")
        if not 1 <= self.chosen <= self.experts:
            raise ValueError(f"cannot choose {self.chosen} of {self.experts} experts")
        if self.piece_heads < 1 or self.expert_heads % self.piece_heads:
            raise ValueError(f"{self.expert_heads} expert heads do not divide into pieces of {self.piece_heads}")
        if any(not 0 <= layer < self.layers for layer in self.dense_layers):
            raise ValueError(f"a dense layer of {self.dense_layers} is beyond the {self.layers} layers")

    @property
    def state_width(self) -> int:
        """Channels of a whole row: all streams."""
        return self.streams * self.width

    @property
    def coefficients(self) -> int:
        """Numbers that steer one hyper-connection: read, write and mixing, S-HC-2."""
        return self.streams * (2 + self.streams)

    @property
    def query_width(self) -> int:
        """Channels of all query heads together."""
        return self.query_heads * self.head_width

    @property
    def key_width(self) -> int:
        """Channels of all key heads together; the values have as many."""
        return self.key_heads * self.head_width

    @property
    def split_width(self) -> int:
        """Channels of all expert heads together."""
        return self.expert_heads * self.expert_width

    def is_dense(self, layer: int) -> bool:
        """Whether the feed-forward of a layer is dense. Such a layer also has one attention per class."""
        return layer in self.dense_layers


@dataclass(frozen=True)
class SamplerSheet:
    """S-SAMP-1 and S-SAMP-2: one network run in each of 16 steps, and each stream with its own shift."""

    steps: int = 16
    picture_shift: int = 7
    sound_shift: int = 3
