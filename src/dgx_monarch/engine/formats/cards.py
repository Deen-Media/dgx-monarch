"""The two records of a weight format: how it is stored, and who published it.

A ``FormatCard`` describes one way to store a matrix. A ``WeightSetCard``
describes one published set of files. A format belongs to a tensor and not to a
file: a set may mix several. Both are data that ships with the release. A
weight file never brings its own card.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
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


@dataclass(frozen=True, slots=True)
class WeightSetCard:
    """One published set of files. The repository name is its identity."""

    key: str
    repository: str
    revision: str
    experts: str
    dense: str
    expert_bits: str
    licence: str
    gib: float
    hub: str = "huggingface"
    # The folder or file name part that separates sets in one repository.
    part: str = ""
    calibrated: str = "not stated"
    neurons: str = "as the original"
    expert_order: str = "as the original"
    experts_per_head: int | None = 256
    # Files beside the weights that change the result.
    companions: tuple[str, ...] = ()
    extra_factors: str = "none"
    missing_from: str = ""
    same_as: str = ""
    # Why the set can not be read, for a closed payload.
    closed: str = ""
    may_fetch: bool = True
    note: str = ""
    # SHA-256 of whole files. Needed where two versions have equal headers.
    hashes: Mapping[str, str] = field(default_factory=dict)
    # Our own errors in percent: the largest of all sample experts, by what was measured. Never the maker's.
    measured: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Only a full revision pins a set."""
        if len(self.revision) != 40 or set(self.revision) - set("0123456789abcdef"):
            raise ValueError(f"weight set {self.key!r} needs a full revision, not {self.revision!r}")
        if self.hub not in ("huggingface", "modelscope"):
            raise ValueError(f"weight set {self.key!r} names an unknown hub {self.hub!r}")
