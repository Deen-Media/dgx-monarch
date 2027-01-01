"""The stream pass once more, in FP64 and one row at a time, written from the formulas and not from the engine's code.

With X the four streams of a row, Y the sublayer's answer and K the row's 24 numbers:

* new X_i = the sum over n of M_(i, n) X_n, plus g_i Y;
* K = P (x / sqrt(mean of x squared + small)) + b, where x is the whole new row and P the matrix of its class;
* read weight s = logistic(K_s), gain s = 2 logistic(K_(4 + s)), and M comes from the softmax of each row of
  the other 16 numbers, by 20 rounds that divide the columns and then the rows by their sums;
* read row = the sum over s of read weight s times new X_s, normed like x and multiplied by the scale of its class.

The state, the read row and the normed row are BF16, so each is rounded where it is stored.
"""
from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray

Row = NDArray[np.float64]


def stored(values: Row) -> Row:
    """The values as BF16 holds them."""
    return torch.from_numpy(values).float().bfloat16().double().numpy()


def logistic(values: Row) -> Row:
    return 1.0 / (1.0 + np.exp(-values))


def parts(numbers: Row) -> tuple[Row, Row, Row]:
    """Read weights, gains and the table [new stream, old stream]."""
    raw = numbers[8:].reshape(4, 4)
    table = np.exp(raw - raw.max(1, keepdims=True))
    table = table / table.sum(1, keepdims=True)
    for _ in range(20):
        table = table / (table.sum(0, keepdims=True) + 1e-12)
        table = table / (table.sum(1, keepdims=True) + 1e-12)
    return logistic(numbers[:4]), 2.0 * logistic(numbers[4:8]), table


def normed(row: Row) -> Row:
    return row / np.sqrt(np.mean(row * row) + 1e-6)


def write(row: Row, answer: Row, before: Row) -> tuple[Row, Row]:
    """The new row, and the size of what each of its sums adds up, for a fair distance where a sum cancels.

    ``before`` are the 24 numbers that the read before the sublayer made.
    """
    _, gains, table = parts(before)
    old = row.reshape(4, -1)
    new = np.concatenate([sum(table[i, n] * old[n] for n in range(4)) + gains[i] * answer for i in range(4)])
    return stored(new), np.concatenate([sum(table[i, n] * abs(old[n]) for n in range(4)) + gains[i] * abs(answer)
                                        for i in range(4)])


def read(new: Row, matrix: Row, bias: Row, scale: Row) -> tuple[Row, Row, Row]:
    """The numbers of a stored row, its read row, and that one normed."""
    numbers = matrix @ normed(new) + bias
    weights, streams = parts(numbers)[0], new.reshape(4, -1)
    source = stored(sum(weights[s] * streams[s] for s in range(4)))
    return numbers, source, stored(normed(source) * scale)
