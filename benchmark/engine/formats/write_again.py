"""Write the original weights again with the rule of a format and count the equal codes.

This is a second test beside the error. If nearest rounding of the original,
with the scales that are in the file, gives the codes that are in the file,
then bit order, scale order, turn and levels are all right. It needs no band.
Calibrated files choose other codes on purpose, so a low share says nothing there.
"""

from __future__ import annotations

import torch

from dgx_monarch.engine.formats import level_codes
from dgx_monarch.engine.formats.number_types import E2M1_SIZES, e4m3, e8m0
from dgx_monarch.engine.formats.reader import Landing, Planes, turn

# From this share on the reading counts as proven. Chance gives 1 of 8 to 1 of 64. Ours.
SAME = 0.999


def level_share(planes: Planes, bits: int, original: torch.Tensor, rounded: bool = True,
                limited: bool = True) -> float:
    """Share of equal codes for W3A8 to W6A8: the level whose INT8 number is nearest to the turned weight.

    Without ``rounded`` or ``limited``, the maker would have left that step out.
    """
    stored = level_codes.codes(planes["weight"], bits)
    column = torch.arange(stored.shape[-1])
    relative = e4m3(planes["weight_s_rel"])[..., column // level_codes.GROUP]
    wanted = turn(original[None].to(torch.float32), "regular", 256) / planes["weight_s_channel"][..., None]
    nearest = torch.full_like(wanted, float("inf"))
    chosen = torch.zeros_like(stored)
    for code in range(1 if bits >= 5 else 0, 2**bits):
        level = level_codes.levels(torch.tensor([code]), bits, planes.get("weight_codebook"))
        number = (level * relative).round() if rounded else level * relative
        distance = ((number.clamp(-127, 127) if limited else number) - wanted).abs()
        better = distance < nearest
        nearest, chosen = torch.where(better, distance, nearest), torch.where(better, code, chosen)
    return float((chosen == stored).float().mean())


def mxfp4_share(planes: Planes, original: torch.Tensor) -> tuple[float, float]:
    """Share of equal codes and equal scales for MXFP4 in words.

    The scale is the smallest power of two that keeps the largest of 32
    weights at 6 or below. Numbers in the middle go to the even code.
    """
    words = planes["weight"][0].to(torch.int64)
    column = torch.arange(8 * words.shape[-1])
    stored = words[..., column // 8] // 16 ** (column % 8) % 16
    groups = original.to(torch.float32).unflatten(-1, (-1, 32))
    power = torch.ceil(torch.log2(groups.abs().amax(-1) / 6))
    scale = torch.exp2(power)
    sizes = torch.tensor(E2M1_SIZES)
    middle = (sizes[1:] + sizes[:-1]) / 2
    number = groups / scale[..., None]
    code = torch.bucketize(number.abs(), middle)
    tie = (number.abs()[..., None] == middle).any(-1)
    code = code + (tie & (code % 2 == 1)) + 8 * torch.signbit(number)
    same_scale = scale == e8m0(planes["scales"])[0]
    return float((code.flatten(1) == stored).float().mean()), float(same_scale.float().mean())


def nearest_e2m1(number: torch.Tensor) -> torch.Tensor:
    """The E2M1 value nearest to each number."""
    sizes = torch.tensor(E2M1_SIZES)
    values = torch.cat([-sizes.flip(0)[:-1], sizes])
    return values[torch.bucketize(number, (values[1:] + values[:-1]) / 2)]


def turn32_share(landing: Landing, original: torch.Tensor) -> dict[str, float]:
    """Share of equal codes for the two E2M1 formats with a turn of 32, with the factor after the turn back or before."""
    wanted, factor = original[None].to(torch.float32), landing.input_factor
    sides = {"no factor": turn(wanted, "sylvester", 32)} if factor is None else {
        "factor after the turn": turn(wanted / factor[:, None], "sylvester", 32),
        "factor before the turn": turn(wanted, "sylvester", 32) / factor[:, None]}
    wide = 2 * landing.scale.repeat_interleave(wanted.shape[2] // landing.scale.shape[2], dim=2)
    return {name: float((nearest_e2m1(side / wide) == landing.numbers / 2).float().mean()) for name, side in sides.items()}


def int4_share(landing: Landing, original: torch.Tensor, zero: torch.Tensor | None = None) -> float:
    """Share of equal codes for INT4 in groups of 64. ``zero`` holds the zero point of each weight."""
    wanted = original[None].to(torch.float32)
    if landing.input_factor is not None:
        wanted = wanted / landing.input_factor[:, None]
    number = (wanted / landing.scale.repeat_interleave(64, dim=2)).round()
    chosen = number.clamp(-8, 7) if zero is None else number.clamp(-zero, 15 - zero)
    return float((chosen == landing.numbers).float().mean())


def e8p_share(planes: Planes, original: torch.Tensor, rows: int = 512) -> float:
    """The smaller share of equal signs and of equal table rows, in the first ``rows`` rows."""
    turned = turn(original[None, :rows].to(torch.float32), "regular", 256)[0]
    bit = planes["weight_signs"][0, :rows, :, None] // 2 ** torch.arange(8) % 2
    scale = planes["weight_s_channel"][0, :rows, None] * e4m3(planes["weight_s_rel"])[0, :rows].repeat_interleave(64, 1)
    point = (turned / scale).abs().reshape(-1, 8)
    row = torch.cdist(point, planes["weight_codebook_e8p"]).argmin(1)
    return min(float(((turned < 0) == (bit.flatten(-2) == 1)).float().mean()),
               float((row == planes["weight_idx"][0, :rows].flatten().long()).float().mean()))


def share(name: str, planes: Planes, original: torch.Tensor) -> float | None:
    """The smallest share of equal stored values, or None when the format has no such test here."""
    if name == "mxfp4_words":
        return min(mxfp4_share(planes, original))
    if name in ("w3a8", "w4a8", "w5a8", "w6a8"):
        return level_share(planes, int(name[1]), original)
    return None
