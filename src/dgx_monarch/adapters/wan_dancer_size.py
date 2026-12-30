"""The picture sizes that WanDancer's audio takes, and those that Wan-Animate 2 splits.

The driver asks before the first step and every rank asks again in its forward.
"""
from __future__ import annotations

import math

from ..refusal import RefusalClass, refusal
from .base import UnsupportedModelError

# WanDancer's stock forward makes this many audio groups for each latent frame,
# whatever the length of the audio (comfy/ldm/wan/model_wandancer.py).
_AUDIO_GROUPS_A_FRAME = 8
_PATCH_PIXELS = 16  # two latent rows or columns, each of eight pixels


def _nearest(side: int, other: int, multiple: int) -> str:
    """The next smaller and larger side, in pixels, that make ``side * other`` patches a multiple."""
    step = multiple // math.gcd(other, multiple)
    below = side // step * step
    return " or ".join(str(n * _PATCH_PIXELS) for n in (below, below + step) if n)


def refuse_undivided_audio_groups(rows: int, columns: int) -> None:
    """Refuse a WanDancer picture size whose patches the audio groups do not divide.

    Stock's audio injector reshapes the image tokens into equal groups, eight a latent
    frame (``rearrange(x, "b (t n) c -> (b t) n c", t=num_frames)``), and raises on a
    remainder. The number of frames cancels out, so the picture size alone decides. The
    sharded forward indexes each token's group instead, so without this check it would
    render a size stock stops on, with the remainder folded into the last group.
    """
    if rows * columns % _AUDIO_GROUPS_A_FRAME == 0:
        return

    width, height = columns * _PATCH_PIXELS, rows * _PATCH_PIXELS
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"wan_dancer: a picture {width} wide and {height} high has {rows * columns} patches, "
        f"and with audio WanDancer needs a multiple of {_AUDIO_GROUPS_A_FRAME}. Stock ComfyUI "
        "stops on this size too, whatever the audio and the video's length. Set the width to "
        f"{_nearest(columns, rows, _AUDIO_GROUPS_A_FRAME)}, or keep the width and set the height to "
        f"{_nearest(rows, columns, _AUDIO_GROUPS_A_FRAME)}.",
    ))


def refuse_undivided_animate2_frame(rows: int, columns: int, degree: int) -> None:
    """Refuse a Wan-Animate 2 picture size whose frames the GPUs cannot share evenly.

    The sharded forward gives each rank the same number of patches of every frame
    (adapters/wan_animate2.py). Padding inside a frame would need a mask that no
    test has proven. The number of frames does not matter.
    """
    if rows * columns % degree == 0:
        return
    width, height = columns * _PATCH_PIXELS, rows * _PATCH_PIXELS
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"wan_animate2: a picture {width} wide and {height} high has {rows * columns} patches a "
        f"frame, and a sequence-parallel degree of {degree} needs a multiple of {degree}. Set the "
        f"width to {_nearest(columns, rows, degree)}, or keep the width and set the height to "
        f"{_nearest(rows, columns, degree)}. One GPU renders every size: topology 'single' with "
        "mode=local and gpus_per_host=1.",
        troubleshooting=77,
    ))
