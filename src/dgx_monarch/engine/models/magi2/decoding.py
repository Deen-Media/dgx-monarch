"""From the finished latents to frames and samples, with the picture and the sound decoder of engine/parts."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import torch

from ...unbuilt import NotBuiltYet

_TASK = "Output and decoding"
_UNTIL = "the parts under engine/parts can be called one by one"


def decode_picture(
    latent: torch.Tensor, folder: Path, device: torch.device, rank: int, world: int
) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield my windows of the picture in rising order: the first frame, and UINT8 [frames, height, width, 3].

    ``latent`` is ``for_decoders(...)["picture"]``, ``folder`` holds the decoder's weights.
    """
    raise NotBuiltYet("decoding the picture of a clip", _TASK, _UNTIL)


def decode_sound(latent: torch.Tensor, file: Path, device: torch.device) -> torch.Tensor:
    """Return INT16 [2, samples]. ``latent`` is ``for_decoders(...)["sound"]``, ``file`` the decoder's weights."""
    raise NotBuiltYet("decoding the sound of a clip", _TASK, _UNTIL)
