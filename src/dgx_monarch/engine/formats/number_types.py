"""Small number types that several formats share, as plain functions.

FP8 E4M3 (S-NV-5), the 4-bit E2M1 (S-NV-3) and the power of two scale E8M0
(S-FMT-25). Each returns FP32, in which all their values are exact.
"""

from __future__ import annotations

import torch

from .refusals import refuse_damaged

E2M1_SIZES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _bytes(raw: torch.Tensor) -> torch.Tensor:
    if raw.dtype not in (torch.uint8, torch.int8):
        raise TypeError(f"expected bytes, got {raw.dtype}")
    return raw.to(torch.int32) & 255


def e4m3(raw: torch.Tensor, tensor: str = "FP8 scale") -> torch.Tensor:
    """FP8 E4M3, finite form. Bytes 7F and FF are not numbers and are refused."""
    byte = _bytes(raw)
    bad = int((byte & 127 == 127).sum())
    if bad:
        refuse_damaged(tensor, "no FP8 byte 7F or FF", f"{bad} of them")
    exponent, fraction = byte >> 3 & 15, (byte & 7).to(torch.float32)
    normal = torch.ldexp(1 + fraction / 8, exponent - 7)
    size = torch.where(exponent > 0, normal, fraction / 8 * 2.0**-6)
    return torch.where(byte >= 128, -size, size)


def e2m1(codes: torch.Tensor, tensor: str = "4-bit codes") -> torch.Tensor:
    """The 4-bit floating number: bit 3 is the sign, bits 2 to 0 choose the size."""
    code = _bytes(codes)
    if int((code > 15).sum()):
        refuse_damaged(tensor, "codes from 0 to 15", f"{int(code.max())}")
    size = torch.tensor(E2M1_SIZES)[(code & 7).long()]
    return torch.where(code >= 8, -size, size)


def e8m0(raw: torch.Tensor, tensor: str = "power of two scale") -> torch.Tensor:
    """A power of two from 2^-127 to 2^127. Byte 255 is not a number and is refused."""
    byte = _bytes(raw)
    bad = int((byte == 255).sum())
    if bad:
        refuse_damaged(tensor, "no scale byte 255", f"{bad} of them")
    return torch.ldexp(torch.ones(byte.shape), byte - 127)


def nibbles(raw: torch.Tensor, first: str) -> torch.Tensor:
    """Two 4-bit codes a byte on the last axis. ``first`` is where the even column lies: low or high."""
    byte = _bytes(raw)
    low, high = byte & 15, byte >> 4
    pair = {"low": (low, high), "high": (high, low)}[first]
    return torch.stack(pair, dim=-1).flatten(-2).to(torch.uint8)
