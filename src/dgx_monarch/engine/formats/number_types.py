"""Small number types that several formats share, as plain functions.

FP8 E4M3 (S-NV-5), the 4-bit E2M1 (S-NV-3) and the power of two scale E8M0
(S-FMT-25). Each returns FP32, in which all their values are exact.

``to_bf16`` and ``to_int8`` are the only ways from FP32 to a narrower landing.
A number that does not fit is damage: none is cut to the largest one in silence.
"""

from __future__ import annotations

import torch

from .refusals import refuse_damaged

E2M1_SIZES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1 = (*E2M1_SIZES, *(-size for size in E2M1_SIZES))
# Powers of two from tables: a GPU may compute them with an error, and a table is exact everywhere.
_E4M3_POWERS = tuple(2.0 ** (exponent - 7) for exponent in range(16))
_E8M0_POWERS = tuple(2.0 ** (byte - 127) for byte in range(256))


def _bytes(raw: torch.Tensor, tensor: str) -> torch.Tensor:
    if raw.dtype not in (torch.uint8, torch.int8):
        refuse_damaged(tensor, "bytes", f"{raw.dtype}")
    return raw.to(torch.int32) & 255


def _look_up(table: tuple[float, ...], places: torch.Tensor) -> torch.Tensor:
    """The FP32 number at each place, on the device of the places. Places stay INT32: a matrix can be large."""
    numbers = torch.tensor(table, dtype=torch.float32, device=places.device)
    return numbers.index_select(0, places.flatten()).reshape(places.shape)


def e4m3(raw: torch.Tensor, tensor: str = "FP8 scale") -> torch.Tensor:
    """FP8 E4M3, finite form. Bytes 7F and FF are not numbers and are refused."""
    byte = _bytes(raw, tensor)
    bad = int((byte & 127 == 127).sum())
    if bad:
        refuse_damaged(tensor, "no FP8 byte 7F or FF", f"{bad} of them")
    exponent, fraction = byte >> 3 & 15, (byte & 7).to(torch.float32)
    normal = (1 + fraction / 8) * _look_up(_E4M3_POWERS, exponent)
    size = torch.where(exponent > 0, normal, fraction / 8 * 2.0**-6)
    return torch.where(byte >= 128, -size, size)


def e2m1(codes: torch.Tensor, tensor: str = "4-bit codes") -> torch.Tensor:
    """The 4-bit floating number: bit 3 is the sign, bits 2 to 0 choose the size."""
    code = _bytes(codes, tensor)
    if int((code > 15).sum()):
        refuse_damaged(tensor, "codes from 0 to 15", f"{int(code.max())}")
    return _look_up(_E2M1, code)


def e8m0(raw: torch.Tensor, tensor: str = "power of two scale") -> torch.Tensor:
    """A power of two from 2^-127 to 2^127. Byte 255 is not a number and is refused."""
    byte = _bytes(raw, tensor)
    bad = int((byte == 255).sum())
    if bad:
        refuse_damaged(tensor, "no scale byte 255", f"{bad} of them")
    return _look_up(_E8M0_POWERS, byte)


def nibbles(raw: torch.Tensor, first: str, tensor: str = "4-bit codes") -> torch.Tensor:
    """Two 4-bit codes a byte on the last axis. ``first`` is where the even column lies: low or high."""
    byte = _bytes(raw, tensor)
    low, high = byte & 15, byte >> 4
    pair = {"low": (low, high), "high": (high, low)}[first]
    return torch.stack(pair, dim=-1).flatten(-2).to(torch.uint8)


# Largest share of the numbers of one expert that the limit may cut. Good files: 0.3 percent at most. The bad one: 7 or more. Ours.
BEYOND = 0.02


def to_bf16(values: torch.Tensor, tensor: str = "weights") -> torch.Tensor:
    """Rounded once to BF16, nearest, ties to even. The largest FP32 numbers would round to infinity."""
    out = values.to(torch.bfloat16)
    bad = int((~torch.isfinite(out)).sum())
    if bad:
        refuse_damaged(tensor, "numbers that BF16 can hold", f"{bad} that are too large or no number")
    return out


def to_int8(whole: torch.Tensor, tensor: str = "weight") -> torch.Tensor:
    """Whole numbers [experts, out, in] limited to -127 to 127, for the formats whose rule has that limit.

    The limit is meant for a few numbers that are a little too large. A product
    that is no number at all, or a limit that cuts many, means that the file
    was not made for it. Each expert is asked alone, so the answer does not
    depend on which experts a rank reads together.
    """
    bad = int((~torch.isfinite(whole)).sum())
    if bad:
        refuse_damaged(tensor, "products that FP32 can hold", f"{bad} that are too large")
    share = (whole.abs() > 127).float().mean(dim=(1, 2))
    if bool((share > BEYOND).any()):
        refuse_damaged(tensor, f"at most {BEYOND:.0%} of the numbers beyond 127", f"{float(share.max()):.1%}, so the "
                       "file was not made for INT8 numbers")
    return whole.clamp(-127, 127).to(torch.int8)
