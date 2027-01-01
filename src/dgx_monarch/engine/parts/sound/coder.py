"""The sound coder: latents to stereo samples, stereo samples to latents, and the published scale between."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.nn import functional

from ..weights import NamedTensors
from .rows import run_layers
from .sizes import SoundSizes, decoder_groups, encoder_groups
from .waves import run_groups


@dataclass(frozen=True)
class Manner:
    """How a pass is run: weights held at once, in numbers, and latents per piece. Neither changes what is computed."""

    held: int
    piece: int


class Encoded(NamedTuple):
    """What the encoder says of a sound: its latent, and how sure it is, as a raw number."""

    mean: torch.Tensor
    raw_spread: torch.Tensor


class LatentScale(NamedTuple):
    """The published mean and deviation of each latent channel, both [channels]."""

    mean: torch.Tensor
    std: torch.Tensor

    def normalized(self, latent: torch.Tensor) -> torch.Tensor:
        """From the encoder's numbers to those the network works with."""
        mean, std = self._columns(latent)
        return (latent.float() - mean) / std

    def undone(self, normalized: torch.Tensor) -> torch.Tensor:
        """From the network's numbers to those the decoder takes. Once, before its first layer."""
        mean, std = self._columns(normalized)
        return normalized.float() * std + mean

    def _columns(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if latent.ndim != 3 or self.mean.shape != (latent.shape[1],) or self.std.shape != self.mean.shape:
            raise ValueError(f"a scale of {tuple(self.mean.shape)} and {tuple(self.std.shape)} does not fit "
                             f"a latent of {tuple(latent.shape)}")
        return (self.mean.to(latent.device, torch.float32)[:, None], self.std.to(latent.device, torch.float32)[:, None])


def read_scale(weights: NamedTensors) -> LatentScale:
    """Take the scale from its own small file and refuse one that cannot be divided by."""
    scale = LatentScale(weights["mean"].float(), weights["std"].float())
    if scale.mean.ndim != 1 or scale.mean.shape != scale.std.shape:
        raise ValueError(f"the scale has the shapes {tuple(scale.mean.shape)} and {tuple(scale.std.shape)}")
    if not (scale.mean.isfinite().all() and scale.std.isfinite().all() and (scale.std > 0).all()):
        raise ValueError("the scale needs finite means and deviations above zero")
    return scale


@torch.no_grad()
def decode(weights: NamedTensors, latent: torch.Tensor, sizes: SoundSizes, how: Manner) -> torch.Tensor:
    """Turn [clips, channels, latents] into [clips, sides, samples], in FP32 and without a limit to the level.

    The latent is the encoder's own, so ``LatentScale.undone`` comes first.
    """
    if latent.ndim != 3 or latent.shape[1] != sizes.latent or latent.shape[2] < 1:
        raise ValueError(f"the sound decoder takes [clips, {sizes.latent}, latents], not {tuple(latent.shape)}")
    rows = run_layers(latent.float().transpose(1, 2), weights, sizes)
    return run_groups(rows.transpose(1, 2), decoder_groups(sizes, how.held), weights, how.piece, sizes.snake_eps)


@torch.no_grad()
def encode_raw(weights: NamedTensors, sound: torch.Tensor, sizes: SoundSizes, how: Manner) -> torch.Tensor:
    """Turn [clips, sides, samples] into [clips, 2 x channels, latents], mean first, then the raw spread.

    Samples behind the last whole latent get no latent of their own, but the
    last few latents see them. ``samples.fill_up`` avoids that.
    """
    if sound.ndim != 3 or sound.shape[1] != sizes.sides or sound.shape[2] < sizes.hop:
        raise ValueError(f"the sound encoder takes [clips, {sizes.sides}, {sizes.hop} samples or more], "
                         f"not {tuple(sound.shape)}")
    return run_groups(sound.float(), encoder_groups(sizes, how.held), weights, how.piece, sizes.snake_eps)


def encode(weights: NamedTensors, sound: torch.Tensor, sizes: SoundSizes, how: Manner) -> Encoded:
    """Encode a sound. The mean is the latent to use; ``drawn`` gives the other choice."""
    return Encoded(*encode_raw(weights, sound, sizes, how).chunk(2, dim=1))


def drawn(encoded: Encoded, noise: torch.Tensor) -> torch.Tensor:
    """A sample in place of the mean, from standard normal ``noise`` of the same shape."""
    return encoded.mean + functional.softplus(encoded.raw_spread) * noise
