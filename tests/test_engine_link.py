"""The engine's exchange: parts, the single-process link, and real gloo processes."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dgx_monarch.engine.link import CpuLink, LinkError, NoLink, WorldSizeError, any_rank, check_parts, part_range
from engine_rank_helpers import run_ranks

UNEVEN = {2: ([128, 513], [6, 2]), 4: ([256, 0, 128, 257], [2, 4, 0, 2])}


def test_parts_off_an_edge_or_off_the_total_are_refused() -> None:
    check_parts((0, 128, 0, 5), 133, 128)
    with pytest.raises(ValueError, match="not a multiple"):
        check_parts((100, 541), 641, 128)
    with pytest.raises(ValueError, match="do not add up"):
        check_parts((128, 128), 641, 128)
    with pytest.raises(ValueError, match="do not add up"):
        check_parts((-128, 769), 641, 128)
    assert part_range((3, 4, 5), 2) == slice(7, 12)


def test_one_process_gives_back_what_it_got() -> None:
    rows = torch.randn(5, 3, 2)
    with NoLink() as link:
        assert link.gather_rows(rows, (5,)) is rows
        assert link.swap_heads(rows, (5,), (3,)) is rows
        assert link.swap_heads(rows, (5,), (3,), back=True) is rows
        assert link.gather_notes(b"a note") == [b"a note"]
        assert link.received_bytes == 0


def test_a_wrong_world_size_is_refused() -> None:
    rows = torch.randn(5, 3)
    with pytest.raises(WorldSizeError, match="laid out for 2 ranks, but 1 are running"):
        NoLink().gather_rows(rows, (3, 2))
    with pytest.raises(WorldSizeError):
        NoLink().swap_heads(rows, (5,), (2, 1))
    with pytest.raises(WorldSizeError):
        CpuLink(rank=2, world=2, meeting_point="file:///dev/null/never-opened")


def test_wrong_row_counts_are_refused() -> None:
    with pytest.raises(LinkError, match="holds 5 rows"):
        NoLink().gather_rows(torch.randn(5, 3), (4,))
    with pytest.raises(LinkError, match="rows and heads"):
        NoLink().swap_heads(torch.randn(5, 3), (5,), (4,))


def test_a_rank_that_failed_says_so_also_when_the_others_are_gone() -> None:
    class Alone(NoLink):
        def gather_notes(self, mine: bytes) -> list[bytes]:
            raise LinkError("lost the exchange")

    with pytest.raises(OSError, match="the disk is full") as caught:
        any_rank(Alone(), False, OSError("the disk is full"), "failed to save")
    assert isinstance(caught.value.__context__, LinkError)
    with pytest.raises(LinkError, match="lost the exchange"):
        any_rank(Alone(), False, None, "failed to save")


def test_a_missing_rank_ends_in_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    with pytest.raises(LinkError, match="2 ranks did not meet"):
        CpuLink(rank=0, world=2, meeting_point=f"file://{tmp_path / 'meeting'}", timeout_s=2)
    assert not torch.distributed.is_initialized()


@pytest.mark.parametrize("world", [2, 4])
def test_unequal_parts_and_notes_arrive_and_a_lost_rank_is_named(tmp_path: Path, world: int) -> None:
    rows, heads = UNEVEN[world]
    jobs = [
        {"kind": "exchange", "rows": rows, "heads": heads, "dtype": dtype}
        for dtype in ("float32", "bfloat16", "int64")
    ]
    short = {"kind": "exchange", "rows": [*rows, 128], "heads": heads, "dtype": "float32"}
    ranks = run_ranks(tmp_path / "ranks", world, [*jobs, short, {"kind": "notes"}, {"kind": "leaves"}])
    for number, rank in enumerate(ranks):
        for done in rank[:3]:
            assert (done["gathered"], done["swapped"], done["back"], done["started"]) == (True, True, True, True)
        assert rank[3]["error"] == "WorldSizeError"
        assert rank[4]["notes"] is True
        if number == 1:
            assert rank[5]["left"] is True
        else:  # rank 1 went home in the middle, which shows as the engine's own error and long before the timeout
            assert rank[5]["error"] == "LinkError", rank[5]
            assert "lost the exchange" in rank[5]["text"] and rank[5]["seconds"] < 60
