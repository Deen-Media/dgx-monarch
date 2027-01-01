"""Small number types that several formats share, as plain functions.

FP8 E4M3 (S-NV-5), the 4-bit E2M1 (S-NV-3) and the power of two scale E8M0
(S-FMT-25). Each returns FP32, in which all their values are exact.
"""

from __future__ import annotations

import torch

from .refusals import refuse_damaged

E2M1_SIZES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1 = (*E2M1_SIZES, *(-size for size in E2M1_SIZES))
# Powers of two from tables: a GPU may compute them with an error, and a table is exact everywhere.
_E4M3_POWERS = tuple(2.0 ** (exponent - 7) for exponent in range(16))
_E8M0_POWERS = tuple(2.0 ** (byte - 127) for byte in range(256))


def _bytes(raw: torch.Tensor) -> torch.Tensor:
    if raw.dtype not in (torch.uint8, torch.int8):
        raise TypeError(f"expected bytes, got {raw.dtype}")
    return raw.to(torch.int32) & 255


def _look_up(table: tuple[float, ...], places: torch.Tensor) -> torch.Tensor:
    """The FP32 number at each place, on the device of the places. Places stay INT32: a matrix can be large."""
    numbers = torch.tensor(table, dtype=torch.float32, device=places.device)
    return numbers.index_select(0, places.flatten()).reshape(places.shape)


def e4m3(raw: torch.Tensor, tensor: str = "FP8 scale") -> torch.Tensor:
    """FP8 E4M3, finite form. Bytes 7F and FF are not numbers and are refused."""
    byte = _bytes(raw)
    bad = int((byte & 127 == 127).sum())
    if bad:
        refuse_damaged(tensor, "no FP8 byte 7F or FF", f"{bad} of them")
    exponent, fraction = byte >> 3 & 15, (byte & 7).to(torch.float32)
    normal = (1 + fraction / 8) * _look_up(_E4M3_POWERS, exponent)
    size = torch.where(exponent > 0, normal, fraction / 8 * 2.0**-6)
    return torch.where(byte >= 128, -size, size)


def e2m1(codes: torch.Tensor, tensor: str = "4-bit codes") -> torch.Tensor:
    """The 4-bit floating number: bit 3 is the sign, bits 2 to 0 choose the size."""
    code = _bytes(codes)
    if int((code > 15).sum()):
        refuse_damaged(tensor, "codes from 0 to 15", f"{int(code.max())}")
    return _look_up(_E2M1, code)


def e8m0(raw: torch.Tensor, tensor: str = "power of two scale") -> torch.Tensor:
    """A power of two from 2^-127 to 2^127. Byte 255 is not a number and is refused."""
    byte = _bytes(raw)
    bad = int((byte == 255).sum())
    if bad:
        refuse_damaged(tensor, "no scale byte 255", f"{bad} of them")
    return _look_up(_E8M0_POWERS, byte)


def nibbles(raw: torch.Tensor, first: str) -> torch.Tensor:
    """Two 4-bit codes a byte on the last axis. ``first`` is where the even column lies: low or high."""
    byte = _bytes(raw)
    low, high = byte & 15, byte >> 4
    pair = {"low": (low, high), "high": (high, low)}[first]
    return torch.stack(pair, dim=-1).flatten(-2).to(torch.uint8)
