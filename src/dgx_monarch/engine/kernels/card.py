"""The kernel card: what a kernel computes, what proved it, and how fast it was.

The planner picks kernels from a fixed table of cards that ships with a
release. Nothing is chosen by timing at run time, because another choice could
give other bytes. A card without a record is not proven and may not be picked.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from ..weights.buffers import pinned_refusal
from .packing import TURNS

# Version 2 names the sign table of turned weights, version 3 says whether a kernel reads packed weights repeatedly.
CARD_VERSION = 3
# What a kernel computes. The last five are the small passes between the large products. An operation of a plan can take
# more than one: ``route`` is a product and then ``choose``, and ``attend`` is ``attention`` and then ``gate_heads``.
PARTS = ("attention", "experts", "streams", "unpack", "turned", "gated", "add_up", "choose", "gate_heads")


@dataclass(frozen=True)
class Speed:
    """One measured speed, with the case it belongs to."""

    case: str
    role: str
    median_ms: float
    worst_ms: float


@dataclass(frozen=True)
class KernelCard:
    """Everything the planner and a reader need to know about one kernel.

    ``settings`` holds every value that can change the bytes: tile sizes, rows
    per call, heads per piece. ``row_multiple`` is the grid on which rows may be
    cut between two Sparks; 0 means that rows may not be cut. ``turn`` names the
    sign table the kernel undoes when its weights are turned, or ``none``.
    ``rereads_weights`` says that the kernel reads the packed weights again for every
    tile of rows, so that they may not lie in pinned slots.
    """

    name: str
    part: str
    shapes: str
    formats: tuple[str, ...]
    arithmetic: str
    twin: str
    row_multiple: int
    settings: Mapping[str, int | float | str | bool]
    versions: Mapping[str, str] = field(default_factory=dict)
    record: str | None = None
    turn: str = "none"
    speeds: tuple[Speed, ...] = ()
    rereads_weights: bool = False

    def __post_init__(self) -> None:
        if self.part not in PARTS:
            raise ValueError(f"part must be one of {PARTS}, got {self.part!r}")
        if not self.name or not self.twin:
            raise ValueError("a card needs a name and a plain twin")
        if self.turn not in TURNS:
            raise ValueError(f"turn must be one of {tuple(TURNS)}, got {self.turn!r}")
        if self.row_multiple < 0:
            raise ValueError("row_multiple must be 0 or more")
        if self.record is not None and not self.versions:
            raise ValueError("a proven card names the versions it was proven on")

    @property
    def proven(self) -> bool:
        """Whether a record stands behind this card."""
        return self.record is not None

    def runs_on(self, versions: Mapping[str, str]) -> bool:
        """Whether ``versions`` are exactly those the card was proven on."""
        return self.proven and all(versions.get(name) == value for name, value in self.versions.items())

    def check_slots(self, memory: str) -> None:
        """Refuse drive slots in a kind of memory that this kernel reads too slowly. Ask before they are made."""
        if self.rereads_weights and memory == "pinned":
            raise pinned_refusal(self.name)

    def to_json(self) -> str:
        """The card as JSON text with sorted keys, equal for equal cards."""
        return json.dumps({"card_version": CARD_VERSION, **asdict(self)}, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> KernelCard:
        """Read a card that ``to_json`` wrote."""
        data: dict[str, Any] = json.loads(text)
        version = data.pop("card_version", None)
        if version != CARD_VERSION:
            raise ValueError(f"card version {version!r} is not {CARD_VERSION}")
        data["formats"] = tuple(data["formats"])
        data["speeds"] = tuple(Speed(**speed) for speed in data["speeds"])
        return cls(**data)


def card_table(cards: Iterable[KernelCard]) -> dict[str, KernelCard]:
    """The cards by name; two cards of one name are an error."""
    table: dict[str, KernelCard] = {}
    for card in cards:
        if card.name in table:
            raise ValueError(f"two cards are named {card.name!r}")
        table[card.name] = card
    return table
