"""Packed weight formats in plain torch: FP4 with block scales, turned INT8, and 4-bit codes with a level table.

4-bit: each value is an FP4 number (E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and the
negatives), two to a byte with the first value in the low half. Every 16
values along an output row share one FP8 scale (E4M3, unsigned here: the top bit
is ignored), and each expert has one FP32 factor. FP4 times FP8 has at most 6 significant bits, so the
product is exact in BF16. The FP32 factor is therefore kept out of the weight
and applied to the result, where it costs one rounding in FP32.

That is the form ``fp4``, in which made-up weights come. Published NVFP4 files hold
the same numbers in other byte orders, and the kernels read those as they lie
(``BYTE_ORDERS``). A file that is read in another order than its own gives noise
without any error, so the order is a part of the form's name.

Turned INT8: each group of 256 input columns was multiplied by a Hadamard
matrix of 256 x 256 signs, divided by 16, and then rounded to INT8 with one
FP32 scale per output row. The matrix is its own inverse. Whether the file's
maker divides by 16 must be read from the file before a real weight is used.
A factor there only changes the output scale, not this code.

Two sign tables are in use, and a file is readable only with its own. With the
wrong one the weights are noise, without any error:

* ``regular``: write row and column with four digits in base 4. The sign is minus
  when an odd number of digit places add up to 3. Each row sums to 16.
* ``sylvester``: the sign is minus when row and column share an odd number of 1 bits.

Both are symmetric and a product of two 16 x 16 tables of their own kind.
``none`` stands for weights that are not turned.

Level table ("w4a8"): 4-bit codes, two to a byte with the even column in the low
half, pick one of 16 FP32 levels. Level times the FP8 scale of its 16 columns,
rounded to a whole number (ties to even) and limited to 127 either way, is the
INT8 weight of a file turned with the regular table, with one FP32 scale per
output row. The rounding belongs to the format: it happens once, here or in the
kernel, and never again.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
SCALE_GROUP = 16
TURN_GROUP = 256
TURN_FACTOR = 1.0 / 16.0
TURNS = {"none": 0, "regular": 1, "sylvester": 2}  # the numbers are compile-time values in Triton
FILE_TURN = "regular"  # the table of the turned INT8 files and of the level table form
LEVELS = 16
INT8_LIMIT = 127.0
WORD = 4  # bytes that a kernel loads at a time from a published file
# The published 4-bit files, by the names of their format cards: the half of a byte that holds the first value, and
# whether the block scales lie in tiles of 128 rows and 64 columns or in the order of the rows.
BYTE_ORDERS = {"nvfp4_tiled": ("high", "tiled"), "nvfp4_plain": ("low", "rows"), "nvfp4_parts": ("low", "tiled")}
SCALED_CODES = ("fp4", *BYTE_ORDERS)  # every form of 4-bit codes times block scales
TILE_ROWS, TILE_COLUMNS = 128, 64  # of one tile of block scales


class ByteOrder(NamedTuple):
    """How a published 4-bit plane lies in memory: what its tile function is built for.

    ``shift`` and ``scale_shift`` say how many bytes after a multiple of 4 the codes and the block scales start.
    """

    half_first: str
    scale_place: str
    shift: int
    scale_shift: int


def words_around(plane: Tensor) -> tuple[Tensor, int]:
    """The 4-byte words that hold a plane of bytes, and how many bytes of the first one lie before the plane.

    A published file starts a plane at any byte, and a direct read keeps that start. Words begin at multiples of 4,
    so the first and the last one may reach up to 3 bytes over the ends of the plane. Each of them holds at least one
    byte of it, and a word that is not inside the memory the plane was cut from is refused.
    """
    if plane.element_size() != 1 or not plane.is_contiguous() or plane.numel() % WORD:
        raise ValueError("a published plane is one run of bytes, a multiple of 4 of them")
    memory, shift = plane.untyped_storage(), plane.data_ptr() % WORD
    first, count = plane.storage_offset() - shift, -(-(shift + plane.numel()) // WORD)
    if first % WORD or first + count * WORD > memory.nbytes():
        raise ValueError("the kernels load whole words of 4 bytes, and one at the end of this plane is not inside its "
                         "memory. Cut the plane from a slot of whole blocks, or copy it to an aligned buffer")
    return torch.empty(0, dtype=torch.uint32, device=plane.device).set_(memory, first // WORD, (count,), (1,)), shift


def check_tiles(form: str, codes: Tensor, width: int) -> None:
    """Refuse published codes ``[.., rows, bytes]`` whose block scales have no place of their own.

    Every expert is tiled alone, so the rows of one must fill whole tiles. Two experts of half a tile would fill one
    together, and the second would then get the scales of the first without an error.
    """
    rows = codes.shape[-2] if codes.ndim > 1 else 0
    if 2 * codes.shape[-1] != width or width % TILE_COLUMNS or (BYTE_ORDERS[form][1] == "tiled" and (
            not rows or rows % TILE_ROWS)):
        raise ValueError(f"an expert in the form {form} comes in whole tiles of {TILE_ROWS} rows and {TILE_COLUMNS} "
                         f"columns, two columns to a byte, and {tuple(codes.shape)} bytes for {width} columns do not fit. "
                         "Give every expert whole, with its own scales")


def for_kernel(form: str, codes: Tensor, blocks: Tensor | None) -> tuple[str | ByteOrder, Tensor, Tensor | None]:
    """What the kernels take for weights of this form: the key of their tile function, and the two tensors it reads."""
    if form not in BYTE_ORDERS:
        return form, codes, blocks
    if blocks is None:
        raise ValueError(f"{form} weights need block scales")
    (words, shift), (scale_words, scale_shift) = words_around(codes), words_around(blocks)
    return ByteOrder(*BYTE_ORDERS[form], shift, scale_shift), words, scale_words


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
    return torch.stack((packed & 15, (packed >> 4) & 15), dim=-1).flatten(-2)


def widen_fp4(packed: Tensor, block_scales: Tensor) -> Tensor:
    """BF16 weights from 4-bit codes and their FP8 block scales; exact."""
    scales = fp8_from_formula(block_scales).repeat_interleave(SCALE_GROUP, dim=-1)
    return (fp4_from_table(split_codes(packed)) * scales).to(torch.bfloat16)


def whole_from_levels(packed: Tensor, block_scales: Tensor, levels: Tensor) -> Tensor:
    """INT8 weights ``[..., N, K]`` from 4-bit codes, block scales and level tables ``[tables, 16]``.

    The output rows are shared out evenly among the tables, in order.
    """
    codes, tables = split_codes(packed).long(), levels.reshape(-1, LEVELS)
    rows = codes.shape[:-1].numel()
    if rows % tables.shape[0]:
        raise ValueError(f"{rows} output rows cannot share {tables.shape[0]} level tables evenly")
    table = torch.arange(rows, device=codes.device) // (rows // tables.shape[0])
    level = tables[table[:, None], codes.reshape(rows, -1)].reshape(codes.shape)
    scaled = level * fp8_from_formula(block_scales).repeat_interleave(SCALE_GROUP, dim=-1)
    return torch.round(scaled).clamp(-INT8_LIMIT, INT8_LIMIT).to(torch.int8)


def turn(values: Tensor, factor: float = TURN_FACTOR, table: str = FILE_TURN) -> Tensor:
    """Multiply each group of 256 along the last axis by a sign table, in FP32 additions.

    With the default factor the map is its own inverse. With factor 1 and whole
    numbers as input every addition is exact. The table ``none`` changes nothing.
    """
    if TURNS[table] == 0:
        return values.to(torch.float32)
    if values.shape[-1] % TURN_GROUP:
        raise ValueError(f"the last axis must be a multiple of {TURN_GROUP}, got {values.shape[-1]}")
    work = values.to(torch.float32).reshape(-1, TURN_GROUP)
    for step in (1, 4, 16, 64):  # one round for each base 4 digit
        a, b, c, d = work.reshape(-1, 4, step).unbind(1)
        s, t, u, v = a + b, a - b, c + d, c - d
        mixed = (s + v, s - v, u + t, u - t) if table == "regular" else (s + u, t + v, s - u, t - v)
        work = torch.stack(mixed, dim=1)
    return (work * factor).reshape(values.shape)


def turn_fp16(values: Tensor, table: str = FILE_TURN) -> Tensor:
    """``turn`` with the kernel's steps: two products with 16 x 16 signs, each fed in FP16.

    Against ``turn`` this costs an error 50 to 54 dB down, well under that of the INT8 weights.
    """
    if TURNS[table] == 0:
        return values.to(torch.float32)
    signs = turn_signs(16, table, values.device)
    work = values.to(torch.float16).to(torch.float32).reshape(-1, 16, 16)
    low = (work @ signs).to(torch.float16).to(torch.float32)
    return ((signs @ low) * TURN_FACTOR).reshape(values.shape)


def turn_signs(size: int, table: str, device: torch.device) -> Tensor:
    """The signs ``[size, size]`` of a table in FP32, for 4, 16 or 256, by the bit rule the kernels use."""
    line = torch.arange(size, device=device)
    if table == "regular":  # two base 4 digits add up to 3 when they differ in both bits
        odd = line[:, None] ^ line[None, :]
        odd = odd & (odd >> 1) & 0x55
    elif table == "sylvester":
        odd = line[:, None] & line[None, :]
    else:
        raise ValueError(f"{table!r} is no sign table")
    for shift in (4, 2, 1):
        odd = odd ^ (odd >> shift)
    return (1 - 2 * (odd & 1)).to(torch.float32)


def to_int8_rows(values: Tensor) -> tuple[Tensor, Tensor]:
    """INT8 values and one FP32 scale per row (last axis), from the row's largest magnitude."""
    values = values.to(torch.float32)
    peak = values.abs().amax(dim=-1)
    # Tensor by tensor: with a plain number torch may multiply by the reciprocal, which rounds twice.
    most = torch.full_like(peak, INT8_LIMIT)
    inverse = torch.where(peak > 0, most / peak, torch.zeros_like(peak))
    whole = torch.round(values * inverse[..., None]).clamp(-INT8_LIMIT, INT8_LIMIT)
    return whole.to(torch.int8), peak / most


def turned_int8(weights: Tensor, table: str = FILE_TURN) -> tuple[Tensor, Tensor]:
    """A turned INT8 file's two tensors, made from dense weights ``[..., N, K]``."""
    return to_int8_rows(turn(weights, table=table))


def turn_back(weights: Tensor, scales: Tensor, table: str = FILE_TURN) -> tuple[Tensor, Tensor]:
    """BF16 weights and output scales from turned INT8.

    The sum over 256 signs is a whole number under 2**15 and therefore exact in
    FP32, so BF16 rounds once. The file's scale and the 1/16 stay in the output
    scale.
    """
    if TURNS[table] == 0:
        raise ValueError("weights that are not turned have nothing to turn back")
    return turn(weights, 1.0, table).to(torch.bfloat16), scales * TURN_FACTOR
