"""The sizes the Layer Rig runs with, what they need in memory, and how its result is judged.

The sizes come from the arithmetic of the engine plan. Where the plan gives only
a sum, the rig uses equal work of a simpler kind: the dense part of a step is 240
products of 6,144 by 8,192, which is 876 TFLOP for one Spark at 720p and 6 s
(the plan has 9.7 s at 90 TFLOPS, 873 TFLOP).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Any

GIB = 1 << 30
LIMIT = 111 * GIB  # for the whole machine, other programs included
OVERHEAD = round(6.6 * GIB)  # CUDA, NCCL, the allocator and what nobody thought of
FORMATS = ("int8", "fp4")
SCALE_GROUP = 16  # 4-bit values that share one scale byte
CUT = 128  # rows are cut between two Sparks at a multiple of this
WAITING = "waiting for reads"  # the part of a step in which the GPU has nothing to do but wait for the drive


def half_of(tokens: int) -> int:
    """Return the first Spark's rows: the multiple of 128 nearest to half of the tokens."""
    return round(tokens / 2 / CUT) * CUT


@dataclass(frozen=True)
class RigShape:
    """One clip size and weight format on two Sparks. Rows are tokens; the first Spark has ``first_rows``."""

    name: str
    tokens: int
    first_rows: int
    weights: str
    slots: int
    resident: int
    layers: int = 40
    expert_layers: int = 36
    streams: int = 4
    width: int = 6144
    query_heads: int = 64
    key_heads: int = 8
    head_size: int = 128
    expert_heads: int = 16
    expert_width: int = 512
    expert_hidden: int = 2048
    experts_per_head: int = 256
    chosen: int = 8
    products_per_layer: int = 6
    dense_bytes: int = round(34.8 * GIB)

    def __post_init__(self) -> None:
        if self.weights not in FORMATS:
            raise ValueError(f"weights are one of {', '.join(FORMATS)}, not {self.weights!r}")
        if not 0 <= self.resident < self.expert_layers <= self.layers or self.slots < 1:
            raise ValueError("there must be at least one streamed layer and one slot")
        if self.query_heads * self.head_size != self.expert_heads * self.expert_width:
            raise ValueError("queries and expert inputs must be equally wide, because one product makes either")
        if not 0 < self.first_rows < self.tokens or self.expert_heads % 2:
            raise ValueError("both Sparks need rows and the same number of expert heads")

    @property
    def rows(self) -> tuple[int, int]:
        """Rows of each Spark."""
        return self.first_rows, self.tokens - self.first_rows

    @property
    def heads_each(self) -> int:
        """Expert heads of one Spark."""
        return self.expert_heads // 2

    @property
    def experts(self) -> int:
        """Experts of one layer on one Spark."""
        return self.heads_each * self.experts_per_head

    @property
    def inner(self) -> int:
        """Width of queries and of expert inputs."""
        return self.query_heads * self.head_size

    @property
    def weight_parts(self) -> dict[str, int]:
        """Bytes of each part of one layer's experts on one Spark, in file order."""
        gate_up = self.experts * 2 * self.expert_hidden * self.expert_width
        down = self.experts * self.expert_width * self.expert_hidden
        if self.weights == "int8":
            return {"gate_up": gate_up, "down": down, "gate_up_scale": self.experts * 2 * self.expert_hidden * 4,
                    "down_scale": self.experts * self.expert_width * 4}
        return {"gate_up": gate_up // 2, "down": down // 2, "gate_up_scale": gate_up // SCALE_GROUP,
                "down_scale": down // SCALE_GROUP}

    @property
    def layer_bytes(self) -> int:
        """Bytes that one streamed layer reads from the drive."""
        return sum(self.weight_parts.values())

    @property
    def streamed(self) -> int:
        """Expert layers that are read in every step."""
        return self.expert_layers - self.resident

    def working_memory(self, heads_per_piece: int = 1) -> dict[str, int]:
        """Bytes of each working buffer on the Spark with more rows."""
        own, half = max(self.rows), 2  # BF16 values have two bytes
        routed = self.tokens * self.chosen * heads_per_piece
        return {
            "residual streams": self.streams * own * self.width * 4,
            "keys, values, queries, attention result":
                (self.tokens * 2 * self.key_heads * self.head_size + 2 * own * self.inner) * half,
            "expert inputs and results": self.tokens * self.heads_each * self.expert_width * (half + 4),
            "one expert piece": routed * ((self.expert_width + self.expert_hidden) * half + 8),  # 8 for a row number
            "middle of the dense layers": own * 4 * self.inner * half,
        }

    def planned_memory(self, heads_per_piece: int = 1) -> int:
        """Bytes the rig needs on one Spark, without what other programs already hold."""
        return (self.dense_bytes + (self.slots + self.resident) * self.layer_bytes
                + sum(self.working_memory(heads_per_piece).values()) + OVERHEAD)

    def expert_plan(self) -> dict[int, int | None]:
        """Map each expert layer to its place in the file, or to None if it stays in memory.

        The layers that stay are spread evenly, so that the drive works at an even pace.
        """
        first = self.layers - self.expert_layers
        stay = {first + (2 * i + 1) * self.expert_layers // (2 * self.resident) for i in range(self.resident)}
        plan: dict[int, int | None] = {}
        place = 0
        for layer in range(first, self.layers):
            plan[layer] = None if layer in stay else place
            place += layer not in stay
        return plan

    def dense_flop(self, rank: int) -> int:
        """Operations of the dense products of one step on one Spark."""
        return 2 * self.rows[rank] * self.width * self.inner * self.products_per_layer * self.layers

    def cable_bytes(self, rank: int) -> int:
        """Bytes one Spark receives in one step."""
        other = self.rows[1 - rank]
        keys_values = other * 2 * self.key_heads * self.head_size * 2
        to_experts = other * self.heads_each * self.expert_width * 2
        back = self.rows[rank] * self.heads_each * self.expert_width * 2
        return self.layers * keys_values + self.expert_layers * (to_experts + back)

    def with_changes(self, **changes: Any) -> RigShape:
        """Return a copy with other values for fields that were given and are not None."""
        known = {field.name for field in fields(self)}
        return replace(self, **{key: value for key, value in changes.items() if key in known and value is not None})


# The two sizes at 25 frames a second, 126 frames, come first; the other two are for comparison with others. At 720p
# and 25 frames only three layers can stay in memory. That streams 33, more than the test file holds.
SHAPES = {shape.name: shape for shape in (
    RigShape("540p-25fps", tokens=57_617, first_rows=28_800, weights="fp4", slots=3, resident=10),
    RigShape("720p-25fps", tokens=115_473, first_rows=57_728, weights="int8", slots=2, resident=3),
    RigShape("720p6s-high", tokens=72_547, first_rows=36_352, weights="int8", slots=2, resident=5),
    RigShape("540p-standard", tokens=30_737, first_rows=15_360, weights="fp4", slots=3, resident=12),
)}


def file_facts(file_bytes: int, layer_bytes: int) -> dict[str, int]:
    """Return what a record says about the test file."""
    return {"file_bytes": file_bytes, "distinct_layers": file_bytes // layer_bytes}


def trial_file(file_bytes: int, shape: RigShape, memory_total: int) -> str | None:
    """Return why a test file is too small for a judgement, or None.

    A small file is read over and over, and then a cache in the drive may answer.
    """
    layers = file_bytes // shape.layer_bytes
    if file_bytes <= memory_total:
        return f"trial file: {file_bytes / GIB:.1f} GiB, and only one larger than the memory is judged"
    if layers < shape.streamed:
        return f"trial file: it holds {layers} layers and {shape.streamed} are read in each step"
    return None


# For 720p6s-high only: seconds per step up to which each sentence holds.
STEPS, DECODE_S = 16, 14.0
TABLE = (
    (96.0, "The promised time stands."),
    (104.0, "The range stands. The public time becomes the measured one."),
    (115.0, "The promised range is broken. The owner is told the new time and says whether to go on."),
    (math.inf, "Stop. The lead brings the owner a written choice before more is built."),
)


def clip_seconds(step_s: float) -> float:
    """Return the time of a whole clip on the bench clock."""
    return STEPS * step_s + DECODE_S


def verdict(step_s: float) -> str:
    """Return the sentence of the stage 1 table for a step time."""
    return next(text for limit, text in TABLE if step_s <= limit)


def result_table(step_s: float) -> str:
    """Return the stage 1 table with the measured row marked."""
    lines, lower = [f"{'':2}{'seconds per step':<20}{'clip':<16}what happens"], 0.0
    for limit, text in TABLE:
        mark = "> " if lower < step_s <= limit or (lower == 0.0 and step_s <= limit) else "  "
        span = f"{limit:.0f} or less" if lower == 0 else f"{lower:.0f} to {limit:.0f}"
        clip = f"up to {_clock(clip_seconds(limit))}" if limit < math.inf else f"over {_clock(clip_seconds(lower))}"
        if limit == math.inf:
            span = f"over {lower:.0f}"
        lines.append(f"{mark}{span:<20}{clip:<16}{text}")
        lower = limit
    lines.append(f"  measured: {step_s:.1f} s per step, a clip in {_clock(clip_seconds(step_s))}")
    return "\n".join(lines)


def _clock(seconds: float) -> str:
    whole = round(seconds)
    return f"{whole // 60}:{whole % 60:02d}"
