"""The operations that both coders share, on one slice at a time.

A slice is [channels, height, width]. A convolution over time gets its two or
three slices side by side as channels, so it is always the same call for the
same slice, however a clip was cut. That is why a cut in time changes no bit.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.nn import functional

from ..weights import NamedTensors
from .chain import Layer

Slices = list[torch.Tensor]
# Called with a layer and its slices when the layer is done, for progress, a stop, or a test.
Watch = Callable[[Layer, Sequence[torch.Tensor]], None]


@dataclass(frozen=True)
class Manner:
    """How to calculate. None of it has a usual value here; the model decides."""

    kind: torch.dtype  # of weights and sums; norms and attention scores are FP32 always
    device: torch.device
    at_once: int | None  # latent slices in one pass of the coder that looks back; None takes the whole clip


class Kernel(NamedTuple):
    """A convolution. Its time places lie side by side in the second axis, the oldest slice first."""

    weight: torch.Tensor
    bias: torch.Tensor
    places: int  # on the time axis


def kernel(weights: NamedTensors, name: str, how: Manner) -> Kernel:
    """Fetch a convolution and lay its time places side by side."""
    weight = weights[f"{name}.weight"].to(how.device, how.kind)
    places = weight.shape[2] if weight.dim() == 5 else 1
    if weight.dim() == 5:
        weight = weight.movedim(2, 1).reshape(weight.shape[0], -1, *weight.shape[3:])
    return Kernel(weight, weights[f"{name}.bias"].to(how.device, how.kind), places)


def convolve(slices: Sequence[torch.Tensor], part: Kernel, stride: int = 1) -> torch.Tensor:
    """One slice of a convolution's result. Slices that are missing at the front count as zeros.

    Height and width are padded with zeros so that the size stays; with a
    stride the caller pads, because that padding is not the same on all sides.
    """
    weight, channels = part.weight, slices[0].shape[0]
    if weight.shape[1] != part.places * channels:  # the cut below would hide it
        raise ValueError(f"a weight for {weight.shape[1] // part.places} channels met a slice of {channels}")
    rows = slices[0] if len(slices) == 1 else torch.cat(tuple(slices))
    if len(slices) < part.places:
        weight = weight[:, weight.shape[1] - rows.shape[0]:]
    return functional.conv2d(rows, weight, part.bias, stride=stride, padding=weight.shape[-1] // 2 if stride == 1 else 0)


def double(rows: torch.Tensor) -> torch.Tensor:
    """Copy each pixel to a 2 x 2 square."""
    return rows.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)


def halves(rows: torch.Tensor) -> Iterator[torch.Tensor]:
    """The two slices that a doubling of time puts side by side."""
    yield from rows.chunk(2)


def drain(slices: Slices) -> Iterator[torch.Tensor]:
    """Hand out slices and let go of each, so that a layer need not hold all of its input and its output."""
    while slices:
        yield slices.pop(0)


def fold(pixels: torch.Tensor, patch: int) -> torch.Tensor:
    """Put each square of pixels into the channels: [colours, ..., height, width] to [colours x patch^2, ...].

    Inside a square the column counts more than the row.
    """
    colours, *between, height, width = pixels.shape
    if height % patch or width % patch:
        raise ValueError(f"{height} x {width} pixels do not divide into squares of {patch}")
    cells = pixels.reshape(colours, -1, height // patch, patch, width // patch, patch)
    return cells.permute(0, 5, 3, 1, 2, 4).reshape(colours * patch**2, *between, height // patch, width // patch)


def spread(channels: torch.Tensor, patch: int) -> torch.Tensor:
    """Undo ``fold``."""
    count, *between, height, width = channels.shape
    cells = channels.reshape(count // patch**2, patch, patch, -1, height, width)
    return cells.permute(0, 3, 4, 2, 5, 1).reshape(count // patch**2, *between, height * patch, width * patch)
