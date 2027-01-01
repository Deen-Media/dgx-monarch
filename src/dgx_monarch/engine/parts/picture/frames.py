"""From a user's picture to the encoder's input, and from decoded values to 8 bits.

Pictures are 8-bit [colours, height, width]; a fourth channel is transparency.
"""
from __future__ import annotations

from collections.abc import Sequence
from math import ceil

import torch
from torch.nn import functional

from .geometry import Placing, Size, cover, filled_up, inside, nearest

REACH = 3  # the filter has three lobes on each side
FRACTION_BITS = 22  # the filter's weights are whole numbers of 1 / 2^22, so every machine gives the same pixels


def first_picture(pixels: torch.Tensor, size: Size, colour: Sequence[int]) -> torch.Tensor:
    """Bring a picture to the size of the clip: scale it until it covers, then cut the middle out (S-FIRST-1)."""
    return placed(on_colour(pixels, colour), cover((pixels.shape[1], pixels.shape[2]), size), size)


def reference_picture(pixels: torch.Tensor, offered: Sequence[Size], grain: int, colour: Sequence[int]) -> torch.Tensor:
    """Fit a picture into the nearest offered size and fill it up to multiples of ``grain`` (S-REF-2).

    The strip is at the bottom and on the right and repeats the edge. The rule
    leaves its place and its colour open.
    """
    old = (pixels.shape[1], pixels.shape[2])
    small = scale(on_colour(pixels, colour), *inside(old, nearest(old, offered)))
    height, width = filled_up((small.shape[1], small.shape[2]), grain)
    edge = (0, width - small.shape[2], 0, height - small.shape[1])
    return functional.pad(small[None].float(), edge, mode="replicate")[0].to(torch.uint8)


def placed(pixels: torch.Tensor, place: Placing, size: Size) -> torch.Tensor:
    """Scale and cut. Every frame of a reference clip gets the same ``place``."""
    return scale(pixels, place.height, place.width)[
        :, place.top:place.top + size[0], place.left:place.left + size[1]]


def on_colour(pixels: torch.Tensor, colour: Sequence[int]) -> torch.Tensor:
    """Lay a picture with transparency on a plain colour. Three colours pass as they are."""
    _check(pixels)
    if pixels.shape[0] == len(colour):
        return pixels
    share = pixels[-1:].int()
    plain = torch.tensor(colour, dtype=torch.int32, device=pixels.device)[:, None, None]
    return ((pixels[:-1].int() * share + plain * (255 - share) + 127) // 255).to(torch.uint8)


def scale(pixels: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Scale with the Lanczos filter, along the width first. The filter widens when the picture gets smaller.

    Whole numbers only: both passes give 8-bit values, as the rule wants.
    """
    _check(pixels)
    return _scale_last(_scale_last(pixels, width).mT, height).mT.contiguous()


def _check(pixels: torch.Tensor) -> None:
    if pixels.dtype != torch.uint8 or pixels.dim() != 3 or pixels.shape[0] not in (3, 4):
        raise ValueError(f"expected 8-bit [3 or 4, height, width], got {pixels.dtype} {tuple(pixels.shape)}")


def _scale_last(pixels: torch.Tensor, new: int) -> torch.Tensor:
    old = pixels.shape[-1]
    if new == old:
        return pixels
    numbers, shares = (part.to(pixels.device) for part in _filter(old, new))
    total = torch.full((*pixels.shape[:-1], new), 1 << (FRACTION_BITS - 1), dtype=torch.int32, device=pixels.device)
    for number, share in zip(numbers, shares, strict=True):
        total += pixels[..., number].int() * share
    return (total >> FRACTION_BITS).clamp_(0, 255).to(torch.uint8)


def _filter(old: int, new: int) -> tuple[torch.Tensor, torch.Tensor]:
    """For each place of the filter: which old pixel every new one takes there, and its share in 1 / 2^22."""
    step = old / new
    wide = max(step, 1.0)
    middle = (torch.arange(new, dtype=torch.float64) + 0.5) * step
    start = (middle - REACH * wide + 0.5).floor().clamp_(min=0)
    stop = (middle + REACH * wide + 0.5).floor().clamp_(max=old)
    numbers = start + torch.arange(2 * ceil(REACH * wide) + 1, dtype=torch.float64)[:, None]
    away = (numbers + 0.5 - middle) / wide
    share = torch.where((numbers < stop) & (away.abs() < REACH), torch.sinc(away) * torch.sinc(away / REACH), 0.0)
    share = share / share.sum(dim=0) * (1 << FRACTION_BITS)
    whole = (share.abs() + 0.5).floor() * share.sign()
    return numbers.clamp_(max=old - 1).long(), whole.int()


def values(pixels: torch.Tensor) -> torch.Tensor:
    """8-bit pixels to FP32 from -1 to 1 (S-FIRST-2)."""
    return pixels.float() / 127.5 - 1


def levels(pixels: torch.Tensor, nearest_level: bool) -> torch.Tensor:
    """Decoded values to 8 bits (S-PIC-10). The makers cut the fraction off; the other choice rounds.

    A value that is not a number would become black without a word, so it is refused.
    """
    if not bool(torch.isfinite(pixels).all()):
        raise ValueError("decoded pixels hold values that are not finite")
    wide = (0.5 * pixels.float() + 0.5).clamp_(0, 1).mul_(255)
    return (wide.round_() if nearest_level else wide).to(torch.uint8)
