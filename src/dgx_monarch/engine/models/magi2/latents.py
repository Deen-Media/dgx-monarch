"""The published statistics of both latent spaces, and the way into the normalized space and back. Chapter 19.

Both files are given as their content. Whoever calls knows where they lie.
"""
from __future__ import annotations

import hashlib
import json
from typing import NamedTuple

import torch
from safetensors.torch import load

SOUND_FILE_SHA256 = "5a8b278f115f7dc8e4ef2a3a6b3e49037e380383d6c8f2d9e715eaa44098ff2d"  # S-LAT-3
PICTURE_CHANNELS = 48
# The first and last mean and deviation that S-LAT-1 prints. They tell this encoder's file from another one's.
_PICTURE_MARKS = ((-0.2289, -0.0667), (0.4765, 0.7744))


class ChannelStatistics(NamedTuple):
    """One mean and one deviation for each latent channel, in FP32."""

    mean: torch.Tensor
    deviation: torch.Tensor

    def normalize(self, latent: torch.Tensor) -> torch.Tensor:
        """Return (latent - mean) / deviation in FP32; the channels are the first dimension."""
        mean, deviation = self._like(latent)
        return (latent.float() - mean) / deviation

    def undo(self, latent: torch.Tensor) -> torch.Tensor:
        """Return latent x deviation + mean in FP32."""
        mean, deviation = self._like(latent)
        return latent.float() * deviation + mean

    def _like(self, latent: torch.Tensor) -> list[torch.Tensor]:
        if latent.shape[0] != len(self.mean):
            raise ValueError(f"a latent of {latent.shape[0]} channels does not fit statistics of {len(self.mean)}")
        return [part.to(latent.device).view(-1, *[1] * (latent.dim() - 1)) for part in self]


def statistics(mean: torch.Tensor, deviation: torch.Tensor) -> ChannelStatistics:
    """Check the numbers and hold them in FP32."""
    found = ChannelStatistics(mean.float(), deviation.float())
    if mean.dim() != 1 or mean.shape != deviation.shape:
        raise ValueError(f"means {tuple(mean.shape)} and deviations {tuple(deviation.shape)} are not one per channel")
    if not bool(torch.isfinite(torch.cat(found)).all()) or bool((found.deviation <= 0).any()):
        raise ValueError("a mean is not finite or a deviation is not above 0")
    return found


def picture_statistics(file: bytes) -> ChannelStatistics:
    """Read the 48 means and deviations from the picture encoder's own ``config.json``, S-LAT-1."""
    facts = json.loads(file)
    try:
        lists = [facts["latents_mean"], facts["latents_std"]]
    except KeyError as error:
        raise ValueError(f"the picture encoder's configuration has no {error}") from error
    if any(len(row) != PICTURE_CHANNELS for row in lists) or any(
            (round(row[0], 4), round(row[-1], 4)) != marks for row, marks in zip(lists, _PICTURE_MARKS, strict=True)):
        raise ValueError("these are not the latent statistics of the Wan2.2 picture encoder with 48 channels")
    return statistics(*(torch.tensor(row, dtype=torch.float64) for row in lists))


def sound_statistics(file: bytes, sha256: str = SOUND_FILE_SHA256) -> ChannelStatistics:
    """Read the model's own sound statistics, S-LAT-3. Only the file with this digest is taken."""
    if (found := hashlib.sha256(file).hexdigest()) != sha256:
        raise ValueError(f"the sound statistics have the digest {found[:12]}, and not {sha256[:12]}")
    tensors = load(file)
    return statistics(tensors["mean"], tensors["std"])
