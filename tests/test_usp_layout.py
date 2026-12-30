"""Sequence-parallel layout invariants on CPU, without distributed init.

Embedding each rank's local ID shards must match its [txt_local, img_local]
token layout. A contiguous chunk of the embedded full [txt, img] sequence does
not preserve that alignment (docs/ADAPTERS.md, "RoPE alignment under sharding").
Every expected layout is written out as positions, so none of them comes from
the function under test.
"""
import pytest
import torch

from dgx_monarch.adapters import base


def _ids(start, length):
    # Distinct per-position values stand in for positional embeddings: an
    # identity "embedder" makes alignment directly comparable.
    return torch.arange(start, start + length).view(1, length, 1).float()


PAD = 0   # what a pad row holds; the positions below start at 1

# (rows, ranks): the positions each rank holds, written out.
SHARDS = {
    (4, 2): [[1, 2], [3, 4]],
    (7, 2): [[1, 2, 3, 4], [5, 6, 7, PAD]],
    (5, 3): [[1, 2], [3, 4], [5, PAD]],
    (8, 4): [[1, 2], [3, 4], [5, 6], [7, 8]],
    (7, 4): [[1, 2], [3, 4], [5, 6], [7, PAD]],
    (5, 4): [[1, 2], [3, 4], [5, PAD], [PAD, PAD]],
}


@pytest.mark.parametrize("rows,world", sorted(SHARDS))
def test_each_rank_holds_its_own_run_of_rows(sp, rows, world):
    for rank, positions in enumerate(SHARDS[rows, world]):
        sp(world, rank)
        local, length = base.shard_seq(_ids(1, rows))
        assert (local.flatten().tolist(), length) == (positions, rows), rank
        # Rotary rows come with the sequence in front; they take the same run.
        local, length = base.shard_seq(_ids(1, rows).squeeze(0), dim=0)
        assert (local.flatten().tolist(), length) == (positions, rows), rank


@pytest.mark.parametrize("rows,multiple,positions", [
    (3, 2, [1, 2, 3, PAD]),
    (5, 8, [1, 2, 3, 4, 5, PAD, PAD, PAD]),
    (8, 4, [1, 2, 3, 4, 5, 6, 7, 8]),
])
def test_the_pad_stands_behind_the_rows(rows, multiple, positions):
    padded, length = base.pad_seq_to_multiple(_ids(1, rows), multiple)
    assert (padded.flatten().tolist(), length) == (positions, rows)


# The positions of a rank's [text, image] block, from 100 for text and from 200
# for image, by the text's length. The image has eight rows.
BLOCK_LAYOUT = {
    3: [[100, 101, 200, 201, 202, 203], [102, PAD, 204, 205, 206, 207]],
    4: [[100, 101, 200, 201, 202, 203], [102, 103, 204, 205, 206, 207]],
}


@pytest.mark.parametrize("txt_len", sorted(BLOCK_LAYOUT))  # odd and even text lengths
def test_local_id_shards_match_the_block_layout(sp, txt_len):
    txt_ids, img_ids = _ids(100, txt_len), _ids(200, 8)
    for rank, positions in enumerate(BLOCK_LAYOUT[txt_len]):
        sp(2, rank)
        # Embed this rank's own id shards, in block order.
        local = torch.cat((base.shard_seq(txt_ids)[0], base.shard_seq(img_ids)[0]), dim=1)
        assert local.flatten().tolist() == positions

        # A contiguous chunk of the embedded full sequence hands the rank a run
        # of the wrong positions, at either text length.
        txt_p, _ = base.pad_seq_to_multiple(txt_ids, 2)
        img_p, _ = base.pad_seq_to_multiple(img_ids, 2)
        contiguous = torch.chunk(torch.cat((txt_p, img_p), dim=1), 2, dim=1)[rank]
        assert contiguous.flatten().tolist() != positions


def test_the_joint_stream_is_cut_as_one_run(sp):
    """The single blocks' path: text and image are one stream there, so a rank's
    run crosses from one to the other where the lengths put it, and the pad
    stands behind the image."""
    joint = torch.cat((_ids(100, 3), _ids(200, 8)), dim=1)
    for rank, positions in enumerate([[100, 101, 102, 200, 201, 202],
                                      [203, 204, 205, 206, 207, PAD]]):
        sp(2, rank)
        assert base.shard_seq(joint)[0].flatten().tolist() == positions


def test_shard_then_gather_round_trips(sp):
    t = torch.randn(1, 7, 4)
    chunks = []
    for rank in (0, 1):
        sp(2, rank)
        chunk, orig = base.shard_seq(t)
        chunks.append(chunk)
    assert orig == 7
    padded = torch.cat(chunks, dim=1)
    assert padded.shape[1] == 8
    assert torch.equal(padded[:, :orig], t)
    assert torch.equal(padded[:, orig:], torch.zeros_like(padded[:, orig:]))


def test_strict_adapter_can_reject_nondivisible_sequence(sp):
    sp(2, 0)
    with pytest.raises(base.UnsupportedModelError, match="requires exact divisibility"):
        base.shard_seq(torch.randn(1, 7, 4), allow_padding=False)
