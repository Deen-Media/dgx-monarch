"""Stock's pieces of a long stream, placed on each rank's rows (scale_rows.stock_pieces).

Above a row count some of ComfyUI's models run a layer over pieces of the whole
stream, and an NVFP4 layer with no static scale takes one a piece. Here a plain
recording layer stands for that Linear: for every row count, degree and cut, the
rows the ranks count for piece i must be exactly the rows of stock's piece i,
every rank must run every piece, and the results must cover the rank's rows in
order. The real models run in test_kandinsky5_pad_exclusion.py and
test_scale_rows_families.py.
"""
from __future__ import annotations

import pytest
import torch

from dgx_monarch.adapters import base, scale_rows
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.adapters.quant_activation_scale import WRAPPED_ATTR

LIMIT = 8


def _role(path):
    return {"mlp": "rows", "text": "words"}.get(path)


def _chunk_four(rows):
    return rows.chunk(4) if rows.shape[0] > LIMIT else (rows,)


def _halves(rows):
    return rows.tensor_split(2) if rows.shape[0] > LIMIT else (rows,)


class _Layer(torch.nn.Module):
    """A layer the shared scale wraps, noting which rows each call counts."""

    def __init__(self, marked=("sp",)):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        if marked is not None:
            setattr(self.linear, WRAPPED_ATTR, marked)
        self.counted: list[list[float]] = []

    def forward(self, x):
        self.counted.append([v for part in scale_rows.spans("mlp", x)
                             for v in part.flatten().tolist()])
        return x * 10


def _shard(total, world, rank):
    """This rank's rows, numbered from 1, the pad rows negative."""
    local = -(-total // world)
    rows = torch.arange(1.0, local * world + 1)
    rows[total:] *= -1
    return rows[rank * local:(rank + 1) * local], local


@pytest.mark.parametrize("cut", [_chunk_four, _halves])
@pytest.mark.parametrize("world", [2, 3, 4])
def test_the_ranks_count_stocks_pieces_and_cover_their_rows(cut, world):
    for total in range(1, 34):
        whole = torch.arange(1.0, total + 1)
        stock = [piece.tolist() for piece in cut(whole)]
        counted: list[list[float]] = [[] for _ in stock]
        for rank in range(world):
            rows, local = _shard(total, world, rank)
            x = rows.view(1, -1, 1)
            before = x.clone()
            layer = _Layer()
            streams = {"rows": scale_rows.stream((total, local), rank=rank, world=world)}
            with scale_rows.real_rows(_role, streams):
                pieces = scale_rows.stock_pieces(layer, "rows", x, cut)
                if len(stock) == 1:
                    assert pieces is None, (total, world, rank)
                    out = layer(x)
                else:
                    assert pieces is not None, (total, world, rank)
                    out = torch.cat(pieces.run(layer, x), dim=1)
            assert torch.equal(out, before * 10), (total, world, rank)
            assert torch.equal(x, before), (total, world, rank)
            assert len(layer.counted) == len(stock), (total, world, rank)
            for index, values in enumerate(layer.counted):
                counted[index] += values
        assert counted == stock, (total, world)


def test_a_rank_without_a_row_of_a_piece_joins_on_a_copy():
    """An in-place layer on a rank that holds none of a piece leaves its rows alone."""
    x = torch.arange(1.0, 9.0).view(8, 1)
    before = x.clone()
    seen = []

    def in_place(rows):
        seen.append(rows.shape[0])
        return rows.mul_(-1)

    with scale_rows.real_rows(_role, {"rows": scale_rows.stream((16, 8), rank=0, world=2,
                                                               axis=0)}):
        pieces = scale_rows.stock_pieces(_Layer(), "rows", x, _halves)
        assert pieces is not None
        results = pieces.run(in_place, x)
    assert seen == [8, 1]
    assert len(results) == 1 and torch.equal(results[0], -before)
    assert torch.equal(x, -before)


def test_every_input_is_cut_at_the_same_rows():
    x, freqs = torch.arange(12.0).view(1, 12, 1), torch.arange(12.0).view(1, 12, 1) + 100
    with scale_rows.real_rows(_role, {"rows": scale_rows.stream((12, 12), rank=0, world=1)}):
        pieces = scale_rows.stock_pieces(_Layer(), "rows", x, _chunk_four)
        assert pieces is not None
        results = pieces.run(lambda a, b: torch.cat([a, b], dim=-1), x, freqs)
    assert [part.shape[1] for part in results] == [3, 3, 3, 3]
    assert torch.equal(torch.cat(results, dim=1), torch.cat([x, freqs], dim=-1))


def test_only_the_cut_stream_changes_and_the_scope_comes_back():
    x = torch.zeros(1, 12, 1)
    words = torch.ones(1, 5, 1)
    streams = {"rows": scale_rows.stream((12, 12), rank=0, world=1),
               "words": scale_rows.stream((3, 5), rank=0, world=1)}
    seen = []

    def call(rows):
        seen.append((sum(part.shape[1] for part in scale_rows.spans("mlp", rows)),
                     sum(part.shape[1] for part in scale_rows.spans("text", words))))
        if len(seen) == 3:
            raise RuntimeError("stop")
        return rows

    with scale_rows.real_rows(_role, streams):
        pieces = scale_rows.stock_pieces(_Layer(), "rows", x, _chunk_four)
        assert pieces is not None
        with pytest.raises(RuntimeError, match="stop"):
            pieces.run(call, x)
        assert seen == [(3, 3)] * 3
        assert [part.shape[1] for part in scale_rows.spans("mlp", x)] == [12]


def test_the_group_rank_places_the_rows_when_the_stream_names_none(monkeypatch):
    monkeypatch.setattr(base, "sp_rank", lambda: 1)
    monkeypatch.setattr(base, "sp_world", lambda: 2)
    layer = _Layer()
    x = torch.arange(9.0, 17.0).view(1, 8, 1)
    with scale_rows.real_rows(_role, {"rows": scale_rows.stream((16, 8))}):
        pieces = scale_rows.stock_pieces(layer, "rows", x, _halves)
        assert pieces is not None
        pieces.run(layer, x)
    assert layer.counted == [[], x.flatten().tolist()]


@pytest.mark.parametrize("marked", [None, ()])
def test_a_layer_without_the_shared_scale_keeps_stocks_path(marked):
    """bf16, fp8, or the scale switched off: nothing reduces, so nothing is cut."""
    x = torch.zeros(1, 12, 1)
    with scale_rows.real_rows(_role, {"rows": scale_rows.stream((12, 12), rank=0, world=1)}):
        assert scale_rows.stock_pieces(_Layer(marked), "rows", x, _chunk_four) is None


def test_no_scope_or_another_stream_keeps_stocks_path():
    x = torch.zeros(1, 12, 1)
    assert scale_rows.stock_pieces(_Layer(), "rows", x, _chunk_four) is None
    with scale_rows.real_rows(_role, {"words": scale_rows.stream((12, 12), rank=0, world=1)}):
        assert scale_rows.stock_pieces(_Layer(), "rows", x, _chunk_four) is None


def test_a_row_count_the_stream_does_not_have_still_refuses():
    """stock_pieces leaves a foreign input to the layer's own scale, which refuses it."""
    x = torch.zeros(1, 11, 1)
    layer = _Layer()
    with scale_rows.real_rows(_role, {"rows": scale_rows.stream((12, 12), rank=0, world=1)}):
        assert scale_rows.stock_pieces(layer, "rows", x, _chunk_four) is None
        with pytest.raises(UnsupportedModelError, match=r"^\[dgxm:P\].*11 rows on axis 1"):
            layer(x)


def test_a_stream_of_several_segments_refuses():
    x = torch.zeros(1, 12, 1)
    streams = {"rows": scale_rows.stream((6, 6), (6, 6), rank=0, world=1)}
    with scale_rows.real_rows(_role, streams), \
            pytest.raises(UnsupportedModelError, match=r"^\[dgxm:P\].*several segments"):
        scale_rows.stock_pieces(_Layer(), "rows", x, _chunk_four)


@pytest.mark.parametrize("marked", [("sp",), None])
def test_a_block_that_runs_more_than_the_layer_is_told_each_pieces_rows(marked):
    """``any_layer`` places the pieces for a plain layer too, whose block still
    wants stock's calls. Only the shared scale needs a rank at a piece it holds no
    row of: there every rank must reduce."""
    def visits(rank):
        rows, local = _shard(15, 2, rank)
        x, seen = rows.view(1, -1, 1), []

        def step(piece):
            counted = sum(part.shape[1] for part in scale_rows.spans("mlp", x[:, :piece.rows or 1]))
            seen.append((piece.first, piece.rows, piece.real, piece.size, counted))

        with scale_rows.real_rows(_role, {"rows": scale_rows.stream((15, local), rank=rank, world=2)}):
            pieces = scale_rows.stock_pieces(_Layer(marked), "rows", x, lambda whole: whole.split(6),
                                             any_layer=True)
            assert pieces is not None and pieces.shared is (marked is not None)
            pieces.visit(step)
        return seen

    # 15 rows are stock's calls of 6, 6 and 3. Rank 1 holds the last seven and one pad row.
    first = [(0, 6, 6, 6, 6), (6, 2, 2, 6, 2), (8, 0, 0, 3, 0)]
    last = [(0, 0, 0, 6, 0), (0, 4, 4, 6, 4), (4, 4, 3, 3, 3)]
    for rank, held in enumerate((first, last)):
        assert visits(rank) == [piece for piece in held if marked is not None or piece[1]]
