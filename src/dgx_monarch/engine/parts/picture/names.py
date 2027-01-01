"""The second set of names under which the coder that looks back is published. No torch here.

The part asks by the makers' own names. The makers' FP32 file carries the
names of a library instead.
"""
from __future__ import annotations

import re

from ..shapes import Shapes, check_shapes
from .chain import CONVS, GAMMAS, SIDE, coder_tensors
from .sizes import CoderSizes

_BLOCK = {GAMMAS[0]: "norm1", CONVS[0]: "conv1", GAMMAS[1]: "norm2", CONVS[1]: "conv2", SIDE: "conv_shortcut"}
_ALONE = {"encoder.conv1": "encoder.conv_in", "decoder.conv1": "decoder.conv_in", "conv1": "quant_conv",
          "conv2": "post_quant_conv", "encoder.head.0": "encoder.norm_out", "decoder.head.0": "decoder.norm_out",
          "encoder.head.2": "encoder.conv_out", "decoder.head.2": "decoder.conv_out"}
_MIDDLE = {"0": "resnets.0", "1": "attentions.0", "2": "resnets.1"}
_STAGE = re.compile(r"(encoder|decoder)\.(down|up)samples\.(\d+)\.\2samples\.(\d+)\.(.+)")


def library_name(name: str) -> str:
    """Return the library's name for one of the makers' names."""
    module, _, leaf = name.rpartition(".")
    if module in _ALONE:
        return f"{_ALONE[module]}.{leaf}"
    if found := _STAGE.fullmatch(module):
        half, way, stage, place, inner = found.groups()
        where = f"resnets.{place}.{_BLOCK[inner]}" if inner in _BLOCK else f"{way}sampler.{inner}"
        return f"{half}.{way}_blocks.{stage}.{where}.{leaf}"
    half, middle, place, inner = module.split(".", 3)
    if middle != "middle":
        raise KeyError(name)
    return f"{half}.mid_block.{_MIDDLE[place]}.{_BLOCK.get(inner, inner)}.{leaf}"


def name_table(sizes: CoderSizes, stored: Shapes) -> dict[str, str]:
    """Map each name that the part asks for to the one that a file uses, from the names and shapes of that file.

    A file that fits neither set of names is refused, and so is one with another shape.
    """
    asked = coder_tensors(sizes)
    library = {name: library_name(name) for name in asked}
    for table in ({name: name for name in asked}, library):
        if set(table.values()) <= set(stored):
            check_shapes({name: stored[there] for name, there in table.items()}, asked, "picture coder")
            return table
    missing = sorted(set(asked) - set(stored))
    raise ValueError(f"the file has neither set of names; of the makers' own it lacks {len(missing)}, "
                     f"the first is {missing[0]}")
