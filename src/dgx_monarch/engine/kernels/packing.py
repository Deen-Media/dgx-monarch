"""Packed weight formats in plain torch: 4-bit with block scales, and turned INT8.

4-bit: each value is an FP4 number (E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and the
negatives), two to a byte with the first value in the low half. Every 16 values
along an output row share one FP8 scale (E4M3, unsigned here), and each expert
has one FP32 factor. FP4 times FP8 has at most 6 significant bits, so the
product is exact in BF16. The FP32 factor is therefore kept out of the weight
and applied to the result, where it costs one rounding in FP32.

Turned INT8: each group of 256 input columns was multiplied by a Hadamard
matrix of 256 x 256 signs, divided by 16, and then rounded to INT8 with one
FP32 scale per output row. The matrix is its own inverse. Whether the file's
maker divides by 16 must be read from the file before a real weight is used.
A factor there only changes the output scale, not this code.
"""
from __future__ import annotations

import torch
from torch import Tensor

FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
SCALE_GROUP = 16
TURN_GROUP = 256
TURN_FACTOR = 1.0 / 16.0
INT8_LIMIT = 127.0


def fp4_from_bits(codes: Tensor) -> Tensor:
    """FP32 values of FP4 codes by bit placement, as the kernels compute them.

    The three magnitude bits land at the lowest exponent bits of an FP32, which
    makes a number 2**126 times too small; 1 and 9 are subnormal there.
    """
    codes = codes.to(torch.int32)
    bits = (codes & 7) << 22
    value = bits.view(torch.float32) * 2.0**126
    return torch.where((codes & 8) != 0, -value, value)


def fp8_from_bits(raw: Tensor) -> Tensor:
    """FP32 values of unsigned E4M3 scales by bit placement, as the kernels compute them."""
    return ((raw.to(torch.int32) & 127) << 20).view(torch.float32) * 2.0**120


def fp4_from_table(codes: Tensor) -> Tensor:
    """FP32 values of FP4 codes from the table: the truth for ``fp4_from_bits``."""
    table = torch.tensor([*FP4_MAGNITUDES, *(-m for m in FP4_MAGNITUDES)], dtype=torch.float32, device=codes.device)
    return table[codes.long()]


def fp8_from_formula(raw: Tensor) -> Tensor:
    """FP32 values of unsigned E4M3 scales from the format's definition."""
    raw = raw.to(torch.int64) & 127
    exponent, mantissa = raw >> 3, (raw & 7).to(torch.float64)
    normal = (1.0 + mantissa / 8.0) * torch.pow(2.0, (exponent - 7).to(torch.float64))
    return torch.where(exponent == 0, mantissa * 2.0**-9, normal).to(torch.float32)


def join_codes(codes: Tensor) -> Tensor:
    """Pack FP4 codes ``[..., K]`` into bytes ``[..., K / 2]``, first value in the low half."""
    codes = codes.to(torch.uint8)
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def split_codes(packed: Tensor) -> Tensor:
    """FP4 codes ``[..., K]`` from bytes ``[..., K / 2]``."""
    return torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)


def widen_fp4(packed: Tensor, block_scales: Tensor) -> Tensor:
    """BF16 weights from 4-bit codes and their FP8 block scales; exact."""
    scales = fp8_from_formula(block_scales).repeat_interleave(SCALE_GROUP, dim=-1)
    return (fp4_from_table(split_codes(packed)) * scales).to(torch.bfloat16)


def turn(values: Tensor, factor: float = TURN_FACTOR) -> Tensor:
    """Multiply each group of 256 along the last axis by the Hadamard signs, in FP32 additions.

    With the default factor the map is its own inverse. With factor 1 and whole
    numbers as input every addition is exact.
    """
    if values.shape[-1] % TURN_GROUP:
        raise ValueError(f"the last axis must be a multiple of {TURN_GROUP}, got {values.shape[-1]}")
    shape = values.shape
    work = values.to(torch.float32).reshape(-1, TURN_GROUP)
    half = 1
    while half < TURN_GROUP:
        pairs = work.reshape(-1, TURN_GROUP // (2 * half), 2, half)
        first, second = pairs[:, :, 0], pairs[:, :, 1]
        work = torch.stack((first + second, first - second), dim=2).reshape(-1, TURN_GROUP)
        half *= 2
    return (work * factor).reshape(shape)


def turn_fp16(values: Tensor) -> Tensor:
    """``turn`` with the kernel's steps: two products with 16 x 16 signs, each fed in FP16.

    Against ``turn`` this costs an error 50 to 54 dB down, well under that of the INT8 weights.
    """
    signs = turn_signs(16, values.device)
    work = values.to(torch.float16).to(torch.float32).reshape(-1, 16, 16)
    low = (work @ signs).to(torch.float16).to(torch.float32)
    return ((signs @ low) * TURN_FACTOR).reshape(values.shape)


def turn_signs(size: int, device: torch.device) -> Tensor:
    """The Hadamard signs [size, size] in FP32; ``size`` is a power of two."""
    signs = torch.ones(1, 1, dtype=torch.float32, device=device)
    while signs.shape[0] < size:
        signs = torch.cat((torch.cat((signs, signs), 1), torch.cat((signs, -signs), 1)))
    return signs


def to_int8_rows(values: Tensor) -> tuple[Tensor, Tensor]:
    """INT8 values and one FP32 scale per row (last axis), from the row's largest magnitude."""
    values = values.to(torch.float32)
    peak = values.abs().amax(dim=-1)
    # Tensor by tensor: with a plain number torch may multiply by the reciprocal, which rounds twice.
    most = torch.full_like(peak, INT8_LIMIT)
    inverse = torch.where(peak > 0, most / peak, torch.zeros_like(peak))
    whole = torch.round(values * inverse[..., None]).clamp(-INT8_LIMIT, INT8_LIMIT)
    return whole.to(torch.int8), peak / most


def turned_int8(weights: Tensor) -> tuple[Tensor, Tensor]:
    """A turned INT8 file's two tensors, made from dense weights ``[..., N, K]``."""
    return to_int8_rows(turn(weights))


def turn_back(weights: Tensor, scales: Tensor) -> tuple[Tensor, Tensor]:
    """BF16 weights and output scales from turned INT8.

    The sum over 256 signs is a whole number under 2**15 and therefore exact in
    FP32, so BF16 rounds once. The file's scale and the 1/16 stay in the output
    scale.
    """
    return turn(weights, factor=1.0).to(torch.bfloat16), scales * TURN_FACTOR
