"""Given pictures and sounds as tensors, ready for an encoder. Chapters 17 and 18 of the specification."""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch

from ... import ops
from .choices import AROUND_FIRST, Around
from .given import cover, fit_picture
from .sheet import Magi2Sheet

Kernel = Callable[[torch.Tensor], torch.Tensor]
# Each filter with its radius. The specification gives names only; three lobes and a slope of -0.5 are the common forms.
_FILTERS: dict[str, tuple[Kernel, float]] = {
    "lanczos": (partial(ops.lanczos, lobes=3), 3.0),
    "bicubic": (partial(ops.cubic, slope=-0.5), 2.0),
    "bilinear": (ops.linear_falloff, 1.0),
}
_COLOURS = {"black": 0.0, "grey": 127.5}


def first_picture(pixels: torch.Tensor, width: int, height: int, choices: Around = AROUND_FIRST) -> torch.Tensor:
    """Turn [3, rows, columns] with values 0 to 255 into the encoder's [3, 1, height, width], S-FIRST-1 and 2."""
    _need_colours(pixels)
    plan = cover(pixels.shape[2], pixels.shape[1], width, height)
    scaled = _scale(pixels, plan.height, plan.width, choices)
    return values(scaled[:, plan.top : plan.top + height, plan.left : plan.left + width])[:, None]


def reference_picture(pixels: torch.Tensor, choices: Around = AROUND_FIRST) -> torch.Tensor:
    """Fit [3, rows, columns] to the nearest listed size and fill up to whole cells, S-REF-2: [3, 1, rows, columns]."""
    _need_colours(pixels)
    plan = fit_picture(pixels.shape[2], pixels.shape[1])
    scaled = _scale(pixels, plan.height, plan.width, choices)
    missing = (0, plan.padded_width - plan.width, 0, plan.padded_height - plan.height)
    if choices.reference_padding == "edge copy":
        filled = torch.nn.functional.pad(scaled[None], missing, mode="replicate")[0]
    else:
        filled = torch.nn.functional.pad(scaled, missing, value=_COLOURS[choices.reference_padding])
    return values(filled)[:, None]


def values(pixels: torch.Tensor) -> torch.Tensor:
    """Map 0 to 255 onto -1 to 1, S-FIRST-2."""
    return pixels.float() / 127.5 - 1


def whole_blocks(sheet: Magi2Sheet, sound: torch.Tensor) -> torch.Tensor:
    """Turn [1 or 2, samples] at 44.1 kHz into stereo with silence up to a whole number of latents, S-REF-4."""
    if sound.dim() != 2 or sound.shape[0] not in (1, 2):
        raise ValueError(f"a sound must be [1 or 2 channels, samples], and not {tuple(sound.shape)}")
    missing = -sound.shape[1] % sheet.samples_per_sound_row
    return torch.nn.functional.pad(sound.float().expand(2, -1), (0, missing))


def _scale(pixels: torch.Tensor, height: int, width: int, choices: Around) -> torch.Tensor:
    """Scale and keep the range that pixels have; two of the filters overshoot at edges."""
    kernel, radius = _FILTERS[choices.picture_filter]
    return ops.resample(pixels, height, width, kernel, radius).clamp(0, 255)


def _need_colours(pixels: torch.Tensor) -> None:
    if pixels.dim() != 3 or pixels.shape[0] != 3:
        raise ValueError(f"a picture must be [3 colours, rows, columns], and not {tuple(pixels.shape)}")
