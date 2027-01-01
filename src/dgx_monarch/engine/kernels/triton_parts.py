"""Triton pieces that several kernels share, built at first use.

``parts()`` returns the compiled-on-demand helper functions. They follow the
plain versions in ``packing.py`` and ``plain.py`` line by line.
"""
from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import Any

from .packing import BYTE_ORDERS, ByteOrder

# How a weight tensor may be stored. ``packing.for_kernel`` makes the key in ``parts().tiles`` of a published form.
FORMS = ("bf16", "int8", "fp4", "w4a8", *BYTE_ORDERS)
# Whether a product and a sum may share one rounding. Said aloud, because the next
# Triton changes its default, and with it the bytes.
FUSE_ROUNDING = True


@functools.lru_cache(maxsize=1)
def parts() -> Any:
    """The shared Triton functions, and in ``tiles`` the one that loads weights, by the name of their form.

    A tile function takes the packed weights, block scales and level table, the
    output rows and the first input column, and gives weights [BN, BK] in BF16 or
    INT8. A form without block scales or levels gets any pointer there. A new form
    needs a function here and nothing in the kernels. Published 4-bit files have one
    for each ``ByteOrder``, built when it is first asked for.
    """
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def load_codes(weights, row, k, WIDTH: tl.constexpr, BK: tl.constexpr):
        """4-bit codes [BN, BK], the first of two in the low half of a byte, unlike in an NVFP4 file."""
        byte = tl.arange(0, BK // 2)
        packed = tl.load(weights + row[:, None] * (WIDTH // 2) + k // 2 + byte[None, :]).to(tl.int32) & 255
        return tl.interleave(packed & 15, packed >> 4)

    @triton.jit
    def load_scales(block_scales, row, k, WIDTH: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """FP32 values [BN, BK] of the FP8 scales that 16 columns share."""
        group = tl.arange(0, BK // 16)
        raw = tl.load(block_scales + row[:, None] * (WIDTH // 16) + k // 16 + group[None, :]).to(tl.int32)
        scale = ((raw & 127) << 20).to(tl.float32, bitcast=True) * 1329227995784915872903807060280344576.0
        return tl.reshape(tl.broadcast_to(scale[:, :, None], (BN, BK // 16, 16)), (BN, BK))

    @triton.jit
    def fp4_tile(weights, block_scales, levels, row, k, WIDTH: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """BF16 weights [BN, BK] from 4-bit codes times their FP8 block scales; exact."""
        codes = load_codes(weights, row, k, WIDTH, BK)
        # The magnitude bits become the exponent of an FP32, 2**126 times too small.
        bits = ((codes & 7) << 22) | ((codes & 8) << 28)
        value = bits.to(tl.float32, bitcast=True) * 85070591730234615865843651857942052864.0
        return (value * load_scales(block_scales, row, k, WIDTH, BN, BK)).to(tl.bfloat16)

    @triton.jit
    def level_tile(weights, block_scales, levels, row, k, WIDTH: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """INT8 weights [BN, BK]: the twin of ``packing.whole_from_levels`` for rows that share one table."""
        codes = load_codes(weights, row, k, WIDTH, BK)
        # Looked up in shared memory. Loading ``levels + codes`` instead makes the compiler read the levels of
        # every weight ahead, and most tiles then need more shared memory than a block has.
        level = tl.reshape(tl.gather(tl.load(levels + tl.arange(0, 16)), tl.reshape(codes, (BN * BK,)), 0), (BN, BK))
        whole = libdevice.rint(level * load_scales(block_scales, row, k, WIDTH, BN, BK))
        return tl.minimum(tl.maximum(whole, -127.0), 127.0).to(tl.int8)

    @triton.jit
    def dense_tile(weights, block_scales, levels, row, k, WIDTH: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """Weights [BN, BK] in the type they are stored in."""
        return tl.load(weights + row[:, None] * WIDTH + k + tl.arange(0, BK)[None, :])

    @triton.jit
    def turn_tile(value, TURN: tl.constexpr, BM: tl.constexpr):
        """Sums of value [BM, 256] over the 256 x 256 signs of table ``TURN``, without the factor 1/16.

        The sign of row i and column j is a parity: of i & j for the Sylvester table
        (2), and for the regular one (1) of x & (x >> 1) & 0x55 with x = i ^ j. Both
        split into the high and the low four bits, so two products with 16 x 16 signs
        do the work of one with 256 x 256. Whole INT8 numbers stay exact: the first
        sums are at most 16 x 127 = 2,032, which FP16 holds.
        """
        line = tl.arange(0, 16)
        if TURN == 1:
            both = line[:, None] ^ line[None, :]
            both = both & (both >> 1) & 5
        else:
            both = line[:, None] & line[None, :]
        both = both ^ (both >> 2)
        both = (both ^ (both >> 1)) & 1
        signs = (1 - 2 * both).to(tl.float16)
        low = tl.dot(tl.reshape(value.to(tl.float16), (BM * 16, 16)), signs)
        mixed = tl.permute(tl.reshape(low, (BM, 16, 16)), (0, 2, 1))
        high = tl.dot(tl.reshape(mixed, (BM * 16, 16)).to(tl.float16), signs)
        back = tl.permute(tl.reshape(high, (BM, 16, 16)), (0, 2, 1))
        return tl.reshape(back, (BM, 256))

    @triton.jit
    def clamped_gate(gate, up, slope, limit):
        """gate * sigmoid(slope * gate) * (up + 1) with the clamps of ``plain.clamped_gate``."""
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
        return gate * tl.sigmoid(slope * gate) * (up + 1.0)

    @triton.jit
    def round_rows(value):
        """INT8 values of each row and the row's FP32 scale; the twin of ``packing.to_int8_rows``.

        ``rint`` takes the rounded product. Adding a half and cutting off would let
        the compiler join product and sum, and a tie would then fall the other way.
        """
        peak = tl.max(tl.abs(value), axis=1)
        most = tl.full(peak.shape, 127.0, tl.float32)
        inverse = tl.where(peak > 0, tl.div_rn(most, peak), 0.0)
        whole = libdevice.rint(value * inverse[:, None])
        return tl.minimum(tl.maximum(whole, -127.0), 127.0).to(tl.int8), tl.div_rn(peak, most)

    # Published 4-bit files as they lie, from here to ``Tiles``.
    @triton.jit
    def load_words(words, place, SHIFT: tl.constexpr):
        """The 4 bytes that start ``SHIFT`` bytes into each of these words, as one number."""
        found = tl.load(words + place)
        if SHIFT != 0:
            found = (found >> (8 * SHIFT)) | (tl.load(words + place + 1) << (32 - 8 * SHIFT))
        return found

    @triton.jit
    def published_tile(words, scale_words, row, k, HALF_FIRST: tl.constexpr, SCALE_PLACE: tl.constexpr,
                       SHIFT: tl.constexpr, SCALE_SHIFT: tl.constexpr, WIDTH: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr):
        """FP32 values [BN, BK], all exact in BF16, with the sign of a scale. A scale byte that is no number gives none.

        In gate and up the clamps behind the product turn that into a finite number, so it can go unseen there."""
        word = load_words(words, row[:, None] * (WIDTH // 8) + k // 8 + tl.arange(0, BK // 8)[None, :], SHIFT)
        # Eight codes a word. With the high half first the two codes of a byte change places.
        column = tl.arange(0, 8)
        if HALF_FIRST == "high":
            column = column ^ 1
        code = ((word[:, :, None] >> (4 * column)[None, None, :]) & 15).to(tl.int32)
        bits = ((code & 7) << 22) | ((code & 8) << 28)
        value = bits.to(tl.float32, bitcast=True) * 85070591730234615865843651857942052864.0
        # Four scales a word, one for each 16 of 64 columns.
        part = k // 64 + tl.arange(0, (BK + 63) // 64)
        if SCALE_PLACE == "tiled":
            place = 128 * ((row >> 7)[:, None] * (WIDTH // 64) + part[None, :]) + (4 * (row & 31) + ((row >> 5) & 3))[:, None]
        else:
            place = row[:, None] * (WIDTH // 64) + part[None, :]
        four = load_words(scale_words, place, SCALE_SHIFT)
        if BK < 64:
            group = (k // 16) % 4 + tl.arange(0, BK // 16)
        else:
            group = tl.arange(0, 4)
        raw = ((four[:, :, None] >> (8 * group)[None, None, :]) & 255).to(tl.int32)
        scale = (((raw & 127) << 20) | ((raw & 128) << 24)).to(tl.float32, bitcast=True)
        scale = tl.where((raw & 127) == 127, float("nan"), scale * 1329227995784915872903807060280344576.0)
        scale = tl.reshape(scale, (BN, BK // 16))
        wide = tl.reshape(tl.broadcast_to(scale[:, :, None], (BN, BK // 16, 16)), (BN, BK))
        return tl.reshape(value, (BN, BK)) * wide

    class Tiles(dict[Any, Any]):
        """The tile functions by form. Those of published files are made at first use."""

        def __missing__(self, order: ByteOrder) -> Any:
            if not isinstance(order, ByteOrder):
                raise KeyError(order)
            # Triton's cache key sees a constant from outside a function only if it is a ``constexpr``.
            half_first, scale_place, shift, scale_shift = (tl.constexpr(value) for value in order)

            @triton.jit
            def tile(weights, block_scales, levels, row, k, WIDTH: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
                return published_tile(weights, block_scales, row, k, half_first, scale_place, shift, scale_shift,
                                      WIDTH, BN, BK).to(tl.bfloat16)

            self[order] = tile
            return tile

    tiles = Tiles(bf16=dense_tile, int8=dense_tile, fp4=fp4_tile, w4a8=level_tile)
    return SimpleNamespace(tiles=tiles, turn_tile=turn_tile, clamped_gate=clamped_gate, round_rows=round_rows)


def launch(kernel: Any, blocks: int, *args: Any, fused: bool = FUSE_ROUNDING, **options: Any) -> None:
    """Start ``blocks`` blocks of a Triton kernel on the current stream."""
    if blocks > 0:
        kernel[(blocks,)](*args, enable_fp_fusion=fused, **options)


class Bound:
    """A kernel with all its arguments but a few whole numbers, for thousands of starts.

    At an ordinary start Triton looks at the type and alignment of every argument, looks for the
    compiled kernel and asks each tensor for its address. All that is done once here, and a start hands
    the addresses and the new numbers to the compiled kernel. The kernel must be made with
    ``do_not_specialize`` for the changing numbers, or the code compiled for one may not fit another.
    The tensors are held, so their memory stays as long as this object does.
    """

    def __init__(self, kernel: Any, changing: tuple[str, ...], arguments: dict[str, Any], **options: Any) -> None:
        if set(changing) - set(kernel.arg_names) or set(changing) & set(arguments):
            raise ValueError(f"{changing} are not the free arguments of this kernel")
        self._kernel, self._changing, self._arguments = kernel, changing, arguments
        self._options = {"enable_fp_fusion": FUSE_ROUNDING, **options}
        # Compiles only what was not compiled before. Triton's interpreter has no compiled kernel and gives None.
        self._compiled = kernel.warmup(grid=(1,), **arguments, **dict.fromkeys(changing, 0), **self._options)
        self._values = [value.data_ptr() if hasattr(value, "data_ptr") else value
                        for value in (arguments.get(name, 0) for name in kernel.arg_names)]
        self._places = [kernel.arg_names.index(name) for name in changing]

    def __call__(self, blocks: int, *numbers: int, stream: Any = None) -> None:
        """Start ``blocks`` blocks with these numbers, in the order of ``changing``, on a torch stream."""
        if len(numbers) != len(self._places) or not all(0 <= number < 1 << 31 for number in numbers):
            raise ValueError(f"{self._changing} need one number each that INT32 holds")
        if self._compiled is None:
            given: dict[str, Any] = {**self._arguments, **self._options, **dict(zip(self._changing, numbers, strict=True))}
            launch(self._kernel, blocks, fused=given.pop("enable_fp_fusion"), **given)
            return
        for place, number in zip(self._places, numbers, strict=True):
            self._values[place] = number
        self._compiled[(blocks, 1, 1)](*self._values, stream=None if stream is None else stream.cuda_stream)
