"""From pixels to cells: new size, scaling, choice of frames, order of the numbers."""
from __future__ import annotations

from math import ceil, floor, sqrt

import torch
from torch.nn import functional

from .sizes import FrameRule, PictureRule
from .vision import Grid, cell_order


def on_white(pixels: torch.Tensor) -> torch.Tensor:
    """Lay [4, height, width] with transparency on white; three colours pass as they are."""
    if pixels.dtype != torch.uint8 or pixels.dim() != 3 or pixels.shape[0] not in (3, 4):
        raise ValueError(f"expected 8-bit [3 or 4, height, width], got {pixels.dtype} {tuple(pixels.shape)}")
    if pixels.shape[0] == 3:
        return pixels
    share = pixels[3:].float() / 255
    return (pixels[:3].float() * share + 255 * (1 - share)).add(0.5).floor().to(torch.uint8)


def picture_size(height: int, width: int, rule: PictureRule) -> tuple[int, int]:
    """Return the size a picture is scaled to. Python's ``round`` goes to the even number, as the rule wants."""
    _shape(height, width, rule)
    return _fit(height, width, 1, 1, rule)


def clip_size(frames: int, height: int, width: int, rule: PictureRule) -> tuple[int, int]:
    """Return the size the chosen frames of a clip are scaled to. The limits are for all of them together.

    The published rule (S-QPIC-6) compares the limits with the frame count
    rounded to whole time steps, a half to the even number, and scales by the
    true count. ``cells_of`` fills an odd clip up instead. So the limits choose
    a size and do not bound the cells: 5 frames are compared as 4 and become 6.
    One frame is compared as none and gets the least area. What a clip costs
    follows from its grid (``costs.vision_peak``).
    """
    if min(height, width) < rule.grain:
        larger = max(rule.grain / height, rule.grain / width)
        height, width = int(height * larger), int(width * larger)
    _shape(height, width, rule)
    return _fit(height, width, frames, round(frames / rule.frames) * rule.frames, rule)


def _shape(height: int, width: int, rule: PictureRule) -> None:
    if min(height, width) < 1:
        raise ValueError(f"a picture of {height} x {width} pixels")
    if max(height, width) / min(height, width) > rule.longest_shape:
        raise ValueError(f"{height} x {width} pixels is longer than {rule.longest_shape} to 1")


def _fit(height: int, width: int, frames: int, even_frames: int, rule: PictureRule) -> tuple[int, int]:
    grain = rule.grain
    lines, columns = round(height / grain) * grain, round(width / grain) * grain
    if even_frames * lines * columns > rule.most_area:
        shrink = sqrt(frames * height * width / rule.most_area)
        return (max(grain, floor(height / shrink / grain) * grain), max(grain, floor(width / shrink / grain) * grain))
    if even_frames * lines * columns < rule.least_area:
        grow = sqrt(rule.least_area / (frames * height * width))
        return ceil(height * grow / grain) * grain, ceil(width * grow / grain) * grain
    return lines, columns


def scale(pixels: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Scale 8-bit pixels [colours, old height, old width] with torch's own kernel for 8-bit numbers.

    That kernel works on the CPU with whole-number weights, as the usual
    library does, and gave its pixels without exception where it was compared.
    """
    scaled = functional.interpolate(
        pixels.cpu()[None], (height, width), mode="bicubic", antialias=True, align_corners=False)
    return scaled[0].to(pixels.device)


def scale_plainly(pixels: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """The same from the written rule, to check ``scale``: along the width, then along the height.

    A few pixels differ from ``scale`` by 1 or 2, because these weights are not rounded.
    """
    wide = _scale_last(pixels.float(), width)
    return _scale_last(wide.mT, height).mT.contiguous().to(torch.uint8)


def _scale_last(pixels: torch.Tensor, new: int) -> torch.Tensor:
    """Bicubic with a filter that widens when it shrinks; whole numbers from 0 to 255 come out."""
    old = pixels.shape[-1]
    step = old / new
    wide = max(step, 1.0)
    middle = (torch.arange(new, dtype=torch.float64) + 0.5) * step
    away = ((torch.arange(old, dtype=torch.float64) + 0.5)[None] - middle[:, None]).abs() / wide
    near = ((1.5 * away - 2.5) * away) * away + 1
    far = ((-0.5 * away + 2.5) * away - 4) * away + 2
    weight = torch.where(away < 1, near, torch.where(away < 2, far, 0.0))
    weight = (weight / weight.sum(dim=1, keepdim=True)).float().to(pixels.device)
    return (pixels @ weight.T).add(0.5).floor().clamp(0, 255)


def choose_frames(total: int, per_second: float, rule: FrameRule) -> list[int]:
    """Return the numbers of the frames that are looked at, spread evenly, first and last included."""
    if total < 1 or not per_second > 0:
        raise ValueError(f"a clip of {total} frames at {per_second} per second")
    wanted = min(max(floor(total / per_second * rule.per_second), rule.fewest), rule.most, total)
    if wanted == 1:
        return [0]
    return [round(number * (total - 1) / (wanted - 1)) for number in range(wanted)]


def step_times(frames: list[int], per_second: float, frames_a_step: int) -> list[float]:
    """Return the time in seconds of each time step: the middle between its first and last source frame."""
    full = frames + [frames[-1]] * (-len(frames) % frames_a_step)
    return [(full[at] + full[at + frames_a_step - 1]) / 2 / per_second for at in range(0, len(full), frames_a_step)]


def cells_of(frames: torch.Tensor, rule: PictureRule) -> tuple[torch.Tensor, Grid]:
    """Turn scaled 8-bit frames [frames, colours, height, width] into FP32 cells [cells, numbers] and their grid.

    A missing last frame is the one before it again, so a single picture fills a time step alone.
    """
    count, colours, height, width = frames.shape
    missing = -count % rule.frames
    if missing:
        frames = torch.cat([frames, frames[-1:].expand(missing, -1, -1, -1)])
    grid = (frames.shape[0] // rule.frames, height // rule.patch, width // rule.patch)
    if (grid[1] * rule.patch, grid[2] * rule.patch) != (height, width):
        raise ValueError(f"{height} x {width} pixels do not divide into cells of {rule.patch}")
    mean, spread = (torch.tensor(part, device=frames.device)[:, None, None] for part in (rule.mean, rule.spread))
    values = (frames.float() / 255 - mean) / spread
    blocks = values.view(grid[0], rule.frames, colours, grid[1], rule.patch, grid[2], rule.patch)
    # [time, line, column, colour, frame, line in the cell, column in the cell]
    blocks = blocks.permute(0, 3, 5, 2, 1, 4, 6)
    order = cell_order(grid[1], grid[2], rule.merge).to(frames.device)
    return blocks[:, order[:, 0], order[:, 1]].reshape(-1, colours * rule.frames * rule.patch**2), grid
