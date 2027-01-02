"""The tables of everything that nobody has settled yet: ``Choices`` for the network, ``Around`` for what stands around it.

Each field is one open convention of chapter 28 of the specification, or one
part of it. Its first option is the specification's first candidate and the
default. The other options are the ones that the specification names, less those
that the weights disprove. A convention that the weights prove is no line here:
it is the one rule in the code. One field is different: for ``mixing_form`` the
specification names only the rounds and the softmax. Tests with the real weights
chose both, one after the other (2027-01-01), so that stands first.

Only tests and a later measuring tool may pass another choice. It is never a
setting for a user, and no command, page or job names it. The measurements
decide, and the losers then go from here, together with the code behind them.

It loads no torch.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from itertools import permutations
from typing import Any, NamedTuple, Self

Option = str | float

# In this order the first candidate comes first, and the one to try next, with the width before the height, second.
_AXIS_ORDERS = tuple(" ".join(order) for order in permutations(("word", "time", "height", "width")))
_ACTIVATIONS = ("clamped", "plain")


class OpenChoice(NamedTuple):
    """One line of the table."""

    line: str  # the number in chapter 28
    rule: str
    options: tuple[Option, ...]


def _open(line: str, rule: str, *options: Option) -> Any:
    """A field whose default is the first option."""
    return field(default=options[0], metadata={"choice": OpenChoice(line, rule, options)})


class _Table:
    """What both tables do."""

    def __post_init__(self) -> None:
        """Refuse a value that the table does not have."""
        for name, choice in open_choices(type(self)).items():
            if getattr(self, name) not in choice.options:
                raise ValueError(f"{name} is {getattr(self, name)!r}, the options are {choice.options}")

    def text(self, *, whole: bool = False) -> str:
        """Return "name=value,name=value" in the order of the table, for a command line or a record.

        Only what differs from the first options is named, so those alone give "". A record that must keep its
        meaning when a first option changes asks for the ``whole`` table. ``read`` takes both.
        """
        found = {name: (getattr(self, name), choice.options[0]) for name, choice in open_choices(type(self)).items()}
        return ",".join(f"{name}={value}" for name, (value, first) in found.items() if whole or value != first)

    @classmethod
    def read(cls, text: str) -> Self:
        """Return the table that ``text`` describes. What it does not name keeps its first option."""
        parts: list[str] = []
        for piece in text.split(",") if text.strip() else ():
            if "=" in piece or not parts:
                parts.append(piece)
            else:  # an option may hold a comma
                parts[-1] += f",{piece}"
        table, found = open_choices(cls), dict[str, Option]()
        for part in parts:
            name, _, value = (each.strip() for each in part.partition("="))
            if name not in table or name in found:
                raise ValueError(f"{part!r} names no open choice, or one a second time; the choices are {[*table]}")
            found[name] = _option(name, value, table)
        return cls(**found)


def _option(name: str, value: str, table: Mapping[str, OpenChoice]) -> Option:
    """Return the option that ``value`` writes. A number may have any form, as in 1e-6 and 0.000001."""
    for option in table[name].options:
        if value == str(option):
            return option
        try:
            if not isinstance(option, str) and float(value) == option:
                return option
        except ValueError:
            break
    raise ValueError(f"{name} is {value!r}, the options are {table[name].options}")


@dataclass(frozen=True)
class Choices(_Table):
    """One value for every open convention of the network."""

    norm_small: float = _open("O55", "S-NORM-1", 1e-6, 1e-5, 1e-8)
    reference_class: str = _open("O40", "S-IN-5", "own kind", "text")

    # Gate and up in the fused matrices, turned in all four groups at once, and the activation between them.
    gate_up_layout: str = _open("O3", "S-ACT-3", "gate half first", "up half first")
    dense_activation: str = _open("O11", "S-ACT-2", *_ACTIVATIONS)
    shared_activation: str = _open("O11", "S-ACT-2", *_ACTIVATIONS)  # shared and class experts are one group

    # Hyper-connections. Write before read makes sense only together with "column is output".
    coefficient_order: str = _open("O7", "S-HC-2", "read write mix", "write read mix")
    mixing_direction: str = _open("O24", "S-HC-5", "row is output", "column is output")
    # The names of ``ops.MIXINGS``: the softmax of each row and then the rounds, the rounds alone, the softmax alone.
    mixing_form: str = _open("O60", "S-HC-4", "softmax-rounds", "rounds", "softmax")
    mixing_small: float = _open("O55", "S-HC-4", 1e-12, 0.0, 1e-8)  # this and the next line are for the rounds only
    mixing_first: str = _open("O55", "S-HC-4", "columns", "rows")
    coefficient_type: str = _open("O56", "S-HC-6", "FP32", "BF16")

    # Time feature.
    time_first: str = _open("O14", "S-TIME-2", "cosine", "sine")
    time_spread: str = _open("O14", "S-TIME-2", "two halves", "alternating")
    time_scale: float = _open("O14", "S-TIME-2", 1000.0, 1.0)
    time_base: float = _open("O14", "S-TIME-2", 10000.0, 100.0)
    locked_time: str = _open("O37", "S-FIRST-3", "zero", "picture")

    # Experts.
    bias_place: str = _open("O6", "S-ROUTE-2", "on the score", "on the logit")
    factor_reach: str = _open("O25", "S-EXP-8", "routed part", "whole sum", "shared and class averaged")

    # Attention.
    gate_input: str = _open("O23", "S-ATT-1", "after the norm", "before the norm")

    # Output.
    output_norm: str = _open("O12", "S-OUT-1", "present", "absent")
    velocity: str = _open("O13", "S-OUT-3", "noise minus clean", "clean minus noise")

    # Turning queries and keys.
    axis_order: str = _open("O18", "S-ROPE-3", *_AXIS_ORDERS)
    turn: str = _open("O17", "S-ROPE-4", "forward", "backward")
    frequencies: str = _open(
        "O19", "S-ROPE-2",
        "10000 by count", "1000 by count", "256 by count", "100 by count", "1000000 by count",
        "10000 to the end", "1000 to the end", "256 to the end", "100 to the end", "1000000 to the end",
        "scaled up to 112", "scaled octaves")

    # Positions.
    cell_scale: str = _open("O20", "S-ROPE-6", "none", "to 32 per axis", "to a fixed area", "from -1 to 1")
    cell_origin: str = _open("O21", "S-ROPE-6", "centre", "first cell")
    picture_time: str = _open("O26", "S-ROPE-7", "VT1", "VT2", "VT3", "VT4", "VT5", "VT6", "VT7", "VT8")
    sound_time: str = _open(
        "O27", "S-ROPE-8", "middle of the row", "middle, over the asked length", "end, over the picture",
        "start of the row", "first to last, over the asked length")
    text_time: str = _open(
        "O28", "S-ROPE-9", "zero", "by word before the clip", "one second before", "by word from the start",
        "end of the clip")
    word_start: str = _open("O29", "S-ROPE-9", "0", "1", "minus the length", "all zero")
    clip_word: str = _open("O30", "S-ROPE-9", "0", "after the text")

    # Positions of references: the five choices A to E of S-REF-5, and two further points.
    reference_clip_end: str = _open("O41", "S-REF-5", "written frames", "decoded frames")
    reference_distance: str = _open("O41", "S-REF-5", "one second", "own length and one second")
    reference_count: str = _open("O41", "S-REF-5", "order of the prompt", "by class")
    reference_video_sound: str = _open("O41", "S-REF-5", "with its video", "an item of its own")
    reference_cells: str = _open("O41", "S-REF-5", "own grid", "stretched to the clip")
    reference_word: str = _open("O42", "S-REF-5", "0", "after the text")
    reference_marker: str = _open("O43", "S-REF-5", "none", "one text row")


@dataclass(frozen=True)
class Around(_Table):
    """One value for every open convention of the sampler, the noise, the prompt rows and the given pictures.

    Not here, because it is decided where a text, picture or sound model runs: O33, O35, O38 and O45. Their
    results reach the clip as inputs, and its key holds their digests.
    """

    # Latents.
    picture_space: str = _open("O22", "S-LAT-1", "normalized", "raw")
    picture_undo: str = _open("O46", "S-LAT-2", "before the decoder", "left out")

    # The rows of the prompt: V1 to V4 of S-TEXT-4, in this order.
    prompt_form: str = _open("O31", "S-TEXT-4", "bare, closed", "user turn", "user turn, opened", "bare")
    closing_rows: float = _open("O32", "S-TEXT-5", 2, 1, 0)
    split_characters: str = _open("O34", "S-TEXT-6", "on", "off")

    # Given pictures.
    picture_filter: str = _open("O39", "S-FIRST-1", "lanczos", "bicubic", "bilinear")
    reference_padding: str = _open("O44", "S-REF-2", "edge copy", "black", "grey")

    # Sampler.
    level_start: float = _open("O53", "S-SAMP-2", 1.0, 0.999)
    network_time: str = _open("O54", "S-SAMP-5", "exact", "whole thousandths")

    # Noise. The first options together are our own rule, S-NOISE-3. The others are for recorded runs of other programs.
    noise_device: str = _open("O57", "S-NOISE-2", "cpu", "cuda")
    noise_first: str = _open("O57", "S-NOISE-2", "picture", "sound")
    noise_sound: str = _open("O57", "S-NOISE-2", "channels first", "rows first")
    noise_generators: str = _open("O57", "S-NOISE-2", "one", "two")


def open_choices(table: type[Any] = Choices) -> dict[str, OpenChoice]:
    """Return a table: every open convention by the name of its field."""
    return {each.name: each.metadata["choice"] for each in fields(table)}


FIRST = Choices()
AROUND_FIRST = Around()
