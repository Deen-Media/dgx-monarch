from __future__ import annotations

import sys

import pytest
import torch

from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.adapters.usp_sequence_order import RankMajorFrameOrder, RankMajorJointOrder


def test_rank_major_joint_order_round_trips_unequal_segments_and_pad_rows():
    order = RankMajorJointOrder(3, 5)
    q = torch.arange(16, dtype=torch.float32).reshape(1, 16, 1, 1)
    canonical_q, _canonical_k, _canonical_v, drop, kv_drop, permutation = order.canonicalize(
        q, q, q, [7, 15], [2, 11], None)
    assert torch.equal(
        canonical_q[:, :, 0, 0],
        torch.tensor([[0, 1, 2, 8, 9, 10, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15]], dtype=torch.float32),
    )
    assert drop == [10, 15] and kv_drop == [2, 11]
    assert torch.equal(order.restore(canonical_q, permutation), q)


def test_permutation_lists_every_rank_text_then_every_rank_image():
    """The index build is tensor arithmetic; this pins it to the definition."""
    for text_rows, image_rows, world in ((1, 1, 2), (3, 5, 2), (128, 2048, 2), (7, 2, 4)):
        local = text_rows + image_rows
        want = ([rank * local + row for rank in range(world) for row in range(text_rows)]
                + [rank * local + text_rows + row for rank in range(world) for row in range(image_rows)])
        got = RankMajorJointOrder(text_rows, image_rows).permutation(world * local, torch.device("cpu"))
        assert got.dtype == torch.long and got.tolist() == want


@pytest.mark.parametrize(("frames", "height", "width", "world"), [(3, 5, 4, 2), (2, 8, 3, 4), (4, 3, 2, 2)])
def test_frame_order_puts_every_frame_whole_and_remaps_its_pad_rows(frames, height, width, world):
    """A grid cut on its height comes back frame by frame, each frame's pad rows at its end."""
    local = -(-height // world)
    token = {(rank, t, row, col): (t, rank * local + row, col) for rank in range(world)
             for t in range(frames) for row in range(local) for col in range(width)}
    gathered = [token[key] for key in sorted(token)]
    pads = [index for index, (_t, row, _col) in enumerate(gathered) if row >= height]
    q = torch.arange(len(gathered), dtype=torch.float32).reshape(1, -1, 1, 1)
    order = RankMajorFrameOrder(frames, local * width)
    canonical, _k, _v, drop, kv_drop, permutation = order.canonicalize(q, q, q, pads, pads, None)
    assert [gathered[int(index)] for index in canonical.flatten()] == sorted(gathered)
    assert drop == kv_drop == [index for index, (_t, row, _col) in enumerate(sorted(gathered)) if row >= height]
    assert torch.equal(order.restore(canonical, permutation), q)


def test_frame_order_refuses_a_sequence_that_its_frames_do_not_tile():
    q = torch.zeros(1, 13, 1, 1)
    with pytest.raises(UnsupportedModelError, match="does not tile its local frames"):
        RankMajorFrameOrder(2, 3).canonicalize(q, q, q, None, None, None)


def test_rank_major_joint_order_remaps_independent_equal_self_attention_pads():
    order = RankMajorJointOrder(2, 4)
    q = torch.zeros(1, 12, 1, 1)
    _q, _k, _v, drop, kv_drop, _permutation = order.canonicalize(
        q, q, q, [1, 11], [2, 10], None)
    assert drop == [1, 11] and kv_drop == [4, 10]


def test_rank_major_joint_order_refuses_groups_and_invalid_shapes():
    order = RankMajorJointOrder(2, 4)
    q = torch.zeros(1, 12, 1, 1)
    with pytest.raises(UnsupportedModelError, match="query-bias"):
        order.canonicalize(q, q, q, None, None, [(0, 2)])
    with pytest.raises(UnsupportedModelError, match="equal"):
        order.canonicalize(q, q[:, :-1], q, None, None, None)


@pytest.mark.parametrize("cfg", [1, 2])
@pytest.mark.parametrize("ring", [1, 2])
def test_the_descriptor_follows_the_ring_and_never_the_cfg_degree(monkeypatch, cfg, ring):
    """CFG is a process-group dimension of its own, so it takes no descriptor away; a ring does, twice:
    injection hands none out, and the attention callable drops one that reaches it."""
    from types import ModuleType

    from dgx_monarch.actor.attention_context import injection_context
    from dgx_monarch.adapters import usp_full_axis
    from dgx_monarch.adapters.base import _make_usp_attention_callable
    from dgx_monarch.adapters.usp_sequence_order import joint_sequence_order

    order = RankMajorJointOrder(2, 4)
    context = injection_context({"ulysses": 2, "ring": ring, "cfg": cfg}, 2 * ring, None)
    assert joint_sequence_order(context, 2, 4) == (order if ring == 1 else None)

    distributed = ModuleType("xfuser.core.distributed")
    distributed.get_ring_parallel_world_size = lambda: ring
    for name in ("xfuser", "xfuser.core"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "xfuser.core.distributed", distributed)
    taken = []
    monkeypatch.setattr(usp_full_axis, "run_full_axis",
                        lambda _attn, q, _k, _v, _drop, _kv_drop, _groups, sequence, *_rest: taken.append(sequence) or q)
    attention = _make_usp_attention_callable(lambda _dit, q, _k, _v: taken.append(None) or q)
    q = torch.zeros(1, 6, 8)
    assert attention(q, q, q, 2, sequence_order=order).shape == q.shape
    assert taken == [order if ring == 1 else None]


def test_joint_sequence_order_is_a_descriptor_for_pure_ulysses_only():
    from types import SimpleNamespace

    from dgx_monarch.adapters.usp_sequence_order import joint_sequence_order

    order = joint_sequence_order(SimpleNamespace(pure_ulysses=True), 3, 5)
    assert order == RankMajorJointOrder(3, 5)
    assert joint_sequence_order(SimpleNamespace(pure_ulysses=False), 3, 5) is None
