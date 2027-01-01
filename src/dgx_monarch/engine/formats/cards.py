"""The record of a weight format: how one matrix is stored, and how far our reading is proven.

A format belongs to a tensor and not to a file: a set may mix several. The
cards are data that ships with the release, and a weight file never brings its
own. Who published which files is knowledge of a model and lives in its folder
under ``engine/models/``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum


class Proof(StrEnum):
    """How far the reading of a format is proven."""

    NONE = "none"
    ARITHMETIC = "arithmetic only"
    REAL_BYTES = "real bytes"


class Form(StrEnum):
    """The common forms that every format is unpacked to."""

    INT8_ROW = "L1"
    INT8_GROUP = "L2"
    BF16_ROW = "L3"


@dataclass(frozen=True, slots=True)
class Plane:
    """One stored tensor of a matrix: its type, its shape in words, and its order."""

    dtype: str
    shape: str
    order: str = "row order"

    @property
    def by_expert(self) -> bool:
        """Whether the first axis of a bank counts its experts. A table for the whole bank has no such axis."""
        return ".." in self.shape or "experts" in self.shape.lower()


@dataclass(frozen=True, slots=True)
class FormatCard:
    """One way to store a matrix, and how we read it."""

    name: str
    version: int
    signs_in_file: str
    planes: Mapping[str, Plane]
    levels: str
    scales: str
    landing: Form
    landing_exact: bool
    grain: str
    bytes_per_expert: str
    rules: tuple[str, ...]
    sources: tuple[str, ...]
    rounding: str = "none"
    turn_in: str = "none"
    turn_out: str = "none"
    input_scale: str = "none"
    golden: str = "none"
    proof: Proof = Proof.NONE
    # The date and the numbers of the run that proved the reading.
    proof_record: str = ""
    # What is still open, in one sentence, when the proof is not on real bytes.
    open_point: str = ""

    def __post_init__(self) -> None:
        """A claim of proof must come with its record."""
        if self.version < 1 or not self.name or not self.planes or not self.rules:
            raise ValueError(f"format card {self.name!r} needs a name, a version, planes and rules")
        if (self.proof is Proof.REAL_BYTES) != bool(self.proof_record):
            raise ValueError(f"format card {self.name!r}: a proof on real bytes and its record go together")
