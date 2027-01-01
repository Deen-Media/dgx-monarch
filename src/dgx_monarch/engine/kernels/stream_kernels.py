"""The stream pass: write the streams after one sublayer and read them before the next, in one go.

What is computed stands in ``streams_plain.py``, the plain twin. Here are three
designs of one pass. All of them work in place. ``again`` was the quickest at
every size on the chip; the times stand in the README of the benchmark.

* ``held``: a block takes one or two rows and holds their new values in registers. Sums, products, read sum and
  norm all use those. Every byte of the state moves once in each direction, but each block reads the whole matrix
  of its class for its one or two rows, from the shared cache.
* ``again``: a block takes some more rows and goes through them in steps of a few channels. It forms the sums and
  the products on the way and then reads its own rows a second time, for the read sum and the norm. The second
  reading comes from the shared cache as long as all open rows fit there, else from memory.
* ``two``: the same, but the second reading is a pass of its own, and it comes from memory. The first one can take
  more rows then, and no row count decides what the cache holds.

Classes: every row takes the matrix and the scale of its own class, and rows stay
where they are. A block goes through its rows once for each class that it holds,
and a row keeps the product with its own. Only the first of these rounds writes.

Order of sums, the same for a row wherever it lies:

* write and read: stream 0 upwards, then the answer, each product and each sum rounded to FP32, as in the plain
  twin. So the same coefficients give the same bytes as there.
* sums of squares: first over streams and column pieces in rising order, then over the channels of a piece as a
  tree. The plain twin leaves the order to torch.
* products with the matrix, ``held``: as the squares, with product and sum rounded once.
* products with the matrix, ``again`` and ``two``: by the tensor cores. The new values are BF16 already. Each FP32
  weight is cut into three BF16 numbers whose sum it is, exactly for weights above 2**-109. The tensor cores add up
  the products of one tile of one stream, from zero and the smallest part first, and FP32 adds the tiles.

The tiles must not share one sum in the tensor cores. PTX leaves the rounding of
that sum open, and on the chip it leans one way: with positive products only,
every sum of a whole row came out too small. Over the 1,536 additions of a row this
error grows. Measured on the chip with numbers of size 1 to 6, one sum for the
whole row lay up to 1.8e-4 from FP64, and a sum for each tile up to 6e-6 with 64
channels and 7.4e-6 with 32, few very large channels among the rows included. The
error follows the size of the terms: numbers of size 117 were up to 1.9e-4 and
3.5e-4 away, and those of the plain twin 5e-5. The read weights come from these
numbers, so the old sum also turned 2.7 in 1,000 normed values to a neighbour. With
a sum for each tile 1 in 10,000 differs from FP64, as many as in the plain twin.

The product is taken with the row as it is and then divided by the row's root
mean square. The plain twin divides first. The numbers differ in the last bits
of FP32 only, except that a product over 3.4e38 is not a number here.
"""
# Triton builds a longer tuple by adding only, and its tuples change their length.
# ruff: noqa: RUF005
# mypy: disable-error-code="assignment"
from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import Any

# The write and the read round each product by itself, as torch does, so that they equal the plain twin.
FUSE_ROUNDING = False


@functools.cache
def kernels() -> Any:
    """The Triton kernels ``held``, ``swept``, ``gather`` and ``balance``."""
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def old_streams(state, start, k, WIDTH: tl.constexpr, STREAMS: tl.constexpr, PIECE: tl.constexpr):
        """One FP32 tile [rows, PIECE] of each stream."""
        place = start[:, None] + k + tl.arange(0, PIECE)[None, :]
        found = ()
        for stream in tl.static_range(STREAMS):
            found = found + (tl.load(state + place + stream * WIDTH).to(tl.float32),)
        return found

    @triton.jit
    def new_stream(state, mix, gains, old, added, row, start, inside, k, out, WIDTH: tl.constexpr,
                   STREAMS: tl.constexpr, PIECE: tl.constexpr):
        """Mix the old tiles into stream ``out``, add the answer, store in BF16, and return the stored values."""
        factor = mix + row * (STREAMS * STREAMS) + out * STREAMS
        total = tl.load(factor)[:, None] * old[0]
        for stream in tl.static_range(1, STREAMS):
            total = total + tl.load(factor + stream)[:, None] * old[stream]
        total = total + tl.load(gains + row * STREAMS + out)[:, None] * added
        rounded = total.to(tl.bfloat16)
        channel = k + tl.arange(0, PIECE)[None, :]
        tl.store(state + start[:, None] + out * WIDTH + channel, rounded, mask=inside[:, None])
        return rounded.to(tl.float32)

    @triton.jit
    def finish_numbers(numbers, bias, total, squares, row, inside, factor, small, WIDTH: tl.constexpr,
                       STREAMS: tl.constexpr, NUMBERS: tl.constexpr, SLOTS: tl.constexpr):
        """Divide the products [rows, SLOTS] by the root mean square, add the bias and store the numbers."""
        number = tl.arange(0, SLOTS)
        used = number < NUMBERS
        over = tl.rsqrt(tl.div_rn(squares, 1.0 * (WIDTH * STREAMS)) + small)
        value = total * over[:, None] * factor + tl.load(bias + number, mask=used, other=0.0)[None, :]
        tl.store(numbers + row[:, None] * NUMBERS + number[None, :], value, mask=inside[:, None] & used[None, :])
        return value

    @triton.jit
    def read_weight(value, ROUNDED: tl.constexpr):
        """The logistic of a read number, by the library's exponential, which torch uses too."""
        weight = tl.div_rn(1.0, 1.0 + libdevice.exp(-value))
        if ROUNDED:
            weight = weight.to(tl.bfloat16).to(tl.float32)
        return weight

    @triton.jit
    def store_read(source, normed, scales, read, row, inside, block, small, WIDTH: tl.constexpr,
                   PIECES: tl.constexpr, PIECE: tl.constexpr, KEEP: tl.constexpr):
        """Norm the read rows, a tuple of tiles [rows, PIECE] in FP32, and store them."""
        squares = read[0] * read[0]
        for piece in tl.static_range(1, PIECES):
            squares = squares + read[piece] * read[piece]
        over = tl.rsqrt(tl.div_rn(tl.sum(squares, axis=1), 1.0 * WIDTH) + small)[:, None]
        for piece in tl.static_range(PIECES):
            channel = piece * PIECE + tl.arange(0, PIECE)[None, :]
            scale = tl.load(scales + block[:, None] * WIDTH + channel)
            place = row[:, None] * WIDTH + channel
            tl.store(normed + place, (read[piece] * over * scale).to(tl.bfloat16), mask=inside[:, None])
            if KEEP:
                tl.store(source + place, read[piece].to(tl.bfloat16), mask=inside[:, None])

    @triton.jit
    def gather_rows(state, numbers, classes, scales, source, normed, row, rows, small, WIDTH: tl.constexpr,
                    STREAMS: tl.constexpr, NUMBERS: tl.constexpr, READ_AT: tl.constexpr, SCALES: tl.constexpr,
                    ROUNDED: tl.constexpr, KEEP: tl.constexpr, PIECES: tl.constexpr, PIECE: tl.constexpr):
        """Load new rows from memory, and their numbers, and store the read sum with its norm."""
        block = tl.load(classes + row).to(tl.int64) if SCALES > 1 else row * 0
        start = row * (STREAMS * WIDTH)
        read = ()
        for piece in tl.static_range(PIECES):
            new = old_streams(state, start, piece * PIECE, WIDTH, STREAMS, PIECE)
            total = read_weight(tl.load(numbers + row * NUMBERS + READ_AT), ROUNDED)[:, None] * new[0]
            for stream in tl.static_range(1, STREAMS):
                weight = read_weight(tl.load(numbers + row * NUMBERS + READ_AT + stream), ROUNDED)
                total = total + weight[:, None] * new[stream]
            read = read + (total.to(tl.bfloat16).to(tl.float32),)
        store_read(source, normed, scales, read, row, row < rows, block, small, WIDTH, PIECES, PIECE, KEEP)

    @triton.jit
    def held(state, answer, mix, gains, classes, matrices, bias, scales, numbers, source, normed, rows, answer_step,
             factor, small, WIDTH: tl.constexpr, STREAMS: tl.constexpr, NUMBERS: tl.constexpr,
             READ_AT: tl.constexpr, MATRICES: tl.constexpr, SCALES: tl.constexpr, ROUNDED: tl.constexpr,
             KEEP: tl.constexpr, WRITE: tl.constexpr, READ: tl.constexpr, PIECES: tl.constexpr,
             PIECE: tl.constexpr, BM: tl.constexpr, GROUP: tl.constexpr):
        wished = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        inside = wished < rows
        row = tl.minimum(wished, rows - 1)  # a row past the end is the last one again, and is not stored
        start = row * (STREAMS * WIDTH)
        new = ()
        for piece in tl.static_range(PIECES):
            k = piece * PIECE
            tiles = old_streams(state, start, k, WIDTH, STREAMS, PIECE)
            if WRITE:
                added = tl.load(answer + row[:, None] * answer_step + k + tl.arange(0, PIECE)[None, :]).to(tl.float32)
                old, tiles = tiles, ()
                for out in tl.static_range(STREAMS):
                    tiles = tiles + (new_stream(state, mix, gains, old, added, row, start, inside, k, out, WIDTH,
                                                STREAMS, PIECE),)
            new = new + (tiles,)
        if READ:
            squares = tl.zeros((BM, PIECE), dtype=tl.float32)
            for piece in tl.static_range(PIECES):
                for stream in tl.static_range(STREAMS):
                    squares = tl.fma(new[piece][stream], new[piece][stream], squares)
            squares = tl.sum(squares, axis=1)
            kind = tl.load(classes + row) if MATRICES > 1 else (row * 0).to(tl.int32)
            weight = tl.zeros((BM, STREAMS), dtype=tl.float32)
            line = tl.arange(0, GROUP)
            for first in range(0, NUMBERS, GROUP):
                total = tl.zeros((BM, GROUP), dtype=tl.float32)
                for block in range(0, MATRICES):
                    mine = kind == block
                    if tl.max(mine.to(tl.int32), axis=0) > 0:
                        place = matrices + (block * NUMBERS + first + line[:, None]) * (STREAMS * WIDTH)
                        place = place + tl.arange(0, PIECE)[None, :]
                        parts = tl.zeros((BM, GROUP, PIECE), dtype=tl.float32)
                        for piece in tl.static_range(PIECES):
                            for stream in tl.static_range(STREAMS):
                                values = tl.load(place + piece * PIECE + stream * WIDTH)
                                parts = tl.fma(new[piece][stream][:, None, :], values[None, :, :], parts)
                        total = tl.where(mine[:, None], tl.sum(parts, axis=2), total)
                value = finish_numbers(numbers + first, bias + first, total, squares, row, inside, factor, small,
                                       WIDTH, STREAMS, NUMBERS, GROUP)
                # The read numbers lie in one group or in several: take those that are here.
                wanted = READ_AT + tl.arange(0, STREAMS)[:, None] == first + line[None, :]
                weight += tl.sum(tl.where(wanted[None, :, :], value[:, None, :], 0.0), axis=2)
            weight = read_weight(weight, ROUNDED)
            read = ()
            for piece in tl.static_range(PIECES):
                total = tl.zeros((BM, PIECE), dtype=tl.float32)
                for stream in tl.static_range(STREAMS):
                    one = tl.sum(tl.where(tl.arange(0, STREAMS)[None, :] == stream, weight, 0.0), axis=1)
                    if stream == 0:
                        total = one[:, None] * new[piece][stream]
                    else:
                        total = total + one[:, None] * new[piece][stream]
                read = read + (total.to(tl.bfloat16).to(tl.float32),)
            block = tl.load(classes + row).to(tl.int64) if SCALES > 1 else row * 0
            store_read(source, normed, scales, read, row, inside, block, small, WIDTH, PIECES, PIECE, KEEP)

    @triton.jit
    def sweep_class(state, answer, mix, gains, matrix, row, start, inside, mine, answer_step, WIDTH: tl.constexpr,
                    STREAMS: tl.constexpr, NUMBERS: tl.constexpr, ALL: tl.constexpr, WRITE: tl.constexpr,
                    BM: tl.constexpr, BK: tl.constexpr, SLOTS: tl.constexpr):
        """Go through the rows once: write them if asked, and give their products with one matrix and their squares.

        The products are right for the rows in ``mine`` only, or for every row with ``ALL``. The squares are right for
        every row. The loop has no branch, because Triton loads nothing ahead in a loop that has one.
        """
        number = tl.arange(0, SLOTS)[:, None]
        squares = tl.zeros((BM, BK), dtype=tl.float32)
        total = tl.zeros((BM, SLOTS), dtype=tl.float32)
        for k in range(0, WIDTH, BK):
            old = old_streams(state, start, k, WIDTH, STREAMS, BK)
            if WRITE:
                added = tl.load(answer + row[:, None] * answer_step + k + tl.arange(0, BK)[None, :]).to(tl.float32)
            for stream in tl.static_range(STREAMS):
                new = old[stream]
                if WRITE:
                    new = new_stream(state, mix, gains, old, added, row, start, inside, k, stream, WIDTH, STREAMS, BK)
                squares = tl.fma(new, new, squares)
                place = number * (STREAMS * WIDTH) + stream * WIDTH + k + tl.arange(0, BK)[None, :]
                left = tl.load(matrix + place, mask=number < NUMBERS, other=0.0)
                # Rows of another class stand as zeros here, so nothing in them can reach the others.
                value = (new if ALL else tl.where(mine[:, None], new, 0.0)).to(tl.bfloat16)
                large = left.to(tl.bfloat16)
                left = left - large.to(tl.float32)
                middle = left.to(tl.bfloat16)
                least = (left - middle.to(tl.float32)).to(tl.bfloat16)
                # Each tile starts its sum at zero, with the smallest products, and FP32 adds it to the row's.
                # One sum through all tiles would take the one-sided rounding of the tensor cores 1,536 times.
                part = tl.dot(value, tl.trans(least))
                part = tl.dot(value, tl.trans(middle), part)
                part = tl.dot(value, tl.trans(large), part)
                total = total + part
        return total, tl.sum(squares, axis=1)

    @triton.jit
    def swept(state, answer, mix, gains, classes, matrices, bias, scales, numbers, source, normed, rows, answer_step,
              factor, small, WIDTH: tl.constexpr, STREAMS: tl.constexpr, NUMBERS: tl.constexpr,
              READ_AT: tl.constexpr, MATRICES: tl.constexpr, SCALES: tl.constexpr, ROUNDED: tl.constexpr,
              KEEP: tl.constexpr, WRITE: tl.constexpr, AGAIN: tl.constexpr, PIECES: tl.constexpr,
              PIECE: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, SLOTS: tl.constexpr):
        first = tl.program_id(0).to(tl.int64) * BM
        wished = first + tl.arange(0, BM)
        inside = wished < rows
        row = tl.minimum(wished, rows - 1)
        start = row * (STREAMS * WIDTH)
        size = NUMBERS * STREAMS * WIDTH
        if MATRICES > 1:
            kind = tl.load(classes + row)
            lowest = tl.min(kind, axis=0)
            total, squares = sweep_class(state, answer, mix, gains, matrices + lowest * size, row, start, inside,
                                         kind == lowest, answer_step, WIDTH, STREAMS, NUMBERS, False, WRITE, BM,
                                         BK, SLOTS)
            if tl.max(kind, axis=0) > lowest:
                tl.debug_barrier()  # the state is read once more for each other class
                for block in range(1, MATRICES):
                    mine = kind == block
                    if (block > lowest) & (tl.max(mine.to(tl.int32), axis=0) > 0):
                        more, _ = sweep_class(state, answer, mix, gains, matrices + block * size, row, start,
                                              inside, mine, answer_step, WIDTH, STREAMS, NUMBERS, False, False, BM,
                                              BK, SLOTS)
                        total = tl.where(mine[:, None], more, total)
        else:
            total, squares = sweep_class(state, answer, mix, gains, matrices, row, start, inside, inside, answer_step,
                                         WIDTH, STREAMS, NUMBERS, True, WRITE, BM, BK, SLOTS)
        finish_numbers(numbers, bias, total, squares, row, inside, factor, small, WIDTH, STREAMS, NUMBERS, SLOTS)
        if AGAIN:
            tl.debug_barrier()  # from here on every thread sees what the others have stored
            for line in range(0, BM):
                if first + line < rows:
                    gather_rows(state, numbers, classes, scales, source, normed, first + line + tl.arange(0, 1), rows,
                                small, WIDTH, STREAMS, NUMBERS, READ_AT, SCALES, ROUNDED, KEEP, PIECES, PIECE)

    @triton.jit
    def gather(state, classes, scales, numbers, source, normed, rows, small, WIDTH: tl.constexpr,
               STREAMS: tl.constexpr, NUMBERS: tl.constexpr, READ_AT: tl.constexpr, SCALES: tl.constexpr,
               ROUNDED: tl.constexpr, KEEP: tl.constexpr, PIECES: tl.constexpr, PIECE: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) + tl.arange(0, 1)
        gather_rows(state, numbers, classes, scales, source, normed, row, rows, small, WIDTH, STREAMS, NUMBERS,
                    READ_AT, SCALES, ROUNDED, KEEP, PIECES, PIECE)

    @triton.jit
    def balance(raw, tables, rows, rounds, small, STREAMS: tl.constexpr, FIRST: tl.constexpr, SHARES: tl.constexpr,
                LARGEST: tl.constexpr, BM: tl.constexpr):
        wished = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        row = tl.minimum(wished, rows - 1)
        cell = tl.arange(0, STREAMS)[:, None] * STREAMS + tl.arange(0, STREAMS)[None, :]
        place = row[:, None, None] * (STREAMS * STREAMS) + cell[None, :, :]
        value = tl.load(raw + place)
        most = tl.max(value, axis=2, keep_dims=True)
        if SHARES:  # the softmax of each row, before any round
            value = libdevice.exp(value - most)
            value = tl.div_rn(value, tl.sum(value, axis=2, keep_dims=True))
            if LARGEST:  # rounds follow, and they begin with a largest entry of 1, as they do without the softmax
                value = tl.div_rn(value, tl.max(tl.max(value, axis=2, keep_dims=True), axis=1, keep_dims=True))
        else:
            value = libdevice.exp(value - tl.max(most, axis=1, keep_dims=True))
        for _ in range(0, rounds):
            value = tl.div_rn(value, tl.sum(value, axis=FIRST, keep_dims=True) + small)
            value = tl.div_rn(value, tl.sum(value, axis=3 - FIRST, keep_dims=True) + small)
        tl.store(tables + place, value, mask=(wished < rows)[:, None, None])

    return SimpleNamespace(held=held, swept=swept, gather=gather, balance=balance)
