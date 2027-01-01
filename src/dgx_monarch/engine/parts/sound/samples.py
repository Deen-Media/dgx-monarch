"""Between a sound as it is heard and as it is computed: 16-bit samples, sample rate, channels, and the fill at the end."""
from __future__ import annotations

from math import ceil, gcd, pi
from typing import NamedTuple

import torch

FULL_16 = 32_767
WEIGHTS_AT_ONCE = 1 << 20  # of the resampling filter; it bounds the memory and nothing else


class WholeSamples(NamedTuple):
    """16-bit samples [sides, samples], and how many of them were above the limit and are cut."""

    samples: torch.Tensor
    limited: int


class Filter(NamedTuple):
    """The resampling filter: zero crossings on each side, and its edge as a share of the lower half rate."""

    crossings: int
    rolloff: float


class Reference(NamedTuple):
    """A sound made ready for the encoder, and what was done to it, for the clip's record."""

    sound: torch.Tensor  # [1, sides, samples], FP32
    was_rate: int
    was_sides: int
    filled: int  # zeros added at the end, per side


def to_16_bit(sound: torch.Tensor) -> WholeSamples:
    """Limit to -1 to 1, multiply by 32,767, round to the nearest, ties to even. No dither.

    Nothing before this step limits the level. FP64 keeps the product exact, so
    a tie is a tie.
    """
    if not sound.isfinite().all():
        raise ValueError("the sound has samples that are not finite numbers, so there is nothing to write")
    limited = int((sound.abs() > 1).sum())
    return WholeSamples((sound.double().clamp(-1, 1) * FULL_16).round().to(torch.int16), limited)


def resample(sound: torch.Tensor, old: int, new: int, by: Filter) -> torch.Tensor:
    """Bring [..., samples] from ``old`` to ``new`` samples per second with a sine filter under a Hann window.

    Each new sample is a weighted sum of the old ones around its moment. The
    sound is silent before its start and behind its end. The result has
    ceil(samples x new / old) samples.
    """
    if old < 1 or new < 1 or by.crossings < 1 or not 0 < by.rolloff <= 1:
        raise ValueError(f"no resampling from {old} to {new} samples per second with {by}")
    if old == new:
        return sound.float()
    shared = gcd(old, new)
    old, new = old // shared, new // shared
    edge = min(1.0, new / old) * by.rolloff  # of the filter, as a share of the old half rate
    wide = ceil(by.crossings / edge)
    near = torch.arange(-wide, wide + 1, device=sound.device)
    padded = torch.nn.functional.pad(sound.double(), (wide, wide))
    count = -(-sound.shape[-1] * new // old)
    at_once = max(1, WEIGHTS_AT_ONCE // len(near))
    pieces = []
    for first in range(0, count, at_once):
        moments = torch.arange(first, min(count, first + at_once), device=sound.device) * old
        places = (moments // new)[:, None] + near
        phase = ((moments % new).double() / new)[:, None] - near  # from each old sample to the new one
        far = (phase * edge).clamp(-by.crossings, by.crossings)
        weights = torch.sinc(far) * torch.cos(far * pi / (2 * by.crossings)).square() * edge
        pieces.append((padded[..., places + wide] * weights).sum(dim=-1).float())
    return torch.cat(pieces, dim=-1)


def fill_up(sound: torch.Tensor, hop: int) -> torch.Tensor:
    """Add zeros at the end until the samples are a whole number of latents, so that no sound is lost."""
    return torch.nn.functional.pad(sound, (0, -sound.shape[-1] % hop))


def ready_reference(sound: torch.Tensor, rate: int, wanted_rate: int, hop: int, by: Filter) -> Reference:
    """Make [sides, samples] ready for a stereo encoder: another rate, one channel to both sides, whole latents.

    The level stays as it is. More than two channels are refused: which of
    them belong to which side is not for this part to guess.
    """
    if sound.ndim != 2 or sound.shape[1] < 1 or sound.shape[0] not in (1, 2):
        raise ValueError(f"a reference sound needs one or two channels and some samples, not {tuple(sound.shape)}. "
                         "Mix it down to stereo first")
    if not sound.isfinite().all():
        raise ValueError("the reference sound has samples that are not finite numbers")
    stereo = resample(sound, rate, wanted_rate, by).expand(2, -1)
    filled = fill_up(stereo, hop)
    return Reference(filled[None].contiguous(), rate, sound.shape[0], filled.shape[1] - stereo.shape[1])
