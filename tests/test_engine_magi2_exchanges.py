"""The exchanges inside MAGI-2's layers: when they begin, who waits when, and the same calls on every rank."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from dgx_monarch.engine.link import LinkError, NoLink
from dgx_monarch.engine.loop import Cancelled, Work, run_steps, saved_steps
from dgx_monarch.engine.maths.contract import MathsSizes
from dgx_monarch.engine.maths.plain import PlainMaths
from dgx_monarch.engine.models.magi2 import Magi2Clip
from dgx_monarch.engine.models.magi2.small import SMALL
from dgx_monarch.engine.models.tiny import TinyClip, TinyJob
from engine_magi2_clip_helpers import small_clip
from engine_thread_link import ThreadLink, on_threads

NAMES = ("linear", "turned", "attend", "gated", "route", "experts", "add_up")
ATTENTION = ["linear", "turned", "start rows", "turned", "linear", "wait rows", "attend", "linear"]
Change = Callable[[Magi2Clip, ThreadLink], None]


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class NotedMaths(PlainMaths):
    """Plain maths that writes the name of each operation between the exchanges."""

    def __init__(self, sizes: MathsSizes, events: list[str]) -> None:
        super().__init__(sizes)
        self._events = events

    def __getattribute__(self, name: str) -> Any:
        if name in NAMES:
            self._events.append(name)
        return super().__getattribute__(name)


def run(folder: Path, rows: list[int], heads: list[int], change: Change = lambda clip, link: None,
        cancelled: Callable[[ThreadLink], bool] = lambda link: False, **more: int) -> tuple[list[Any], list[ThreadLink]]:
    """Run two steps of a clip of 641 rows with one thread for each rank."""
    def one(link: ThreadLink) -> list[str]:
        clip = small_clip("full", steps=2)
        clip._make_maths = lambda sizes: NotedMaths(sizes, link.events)
        change(clip, link)
        return [done.sha256 for done in run_steps(
            clip, link, rows=rows, heads=heads, folder=folder, cancelled=lambda: cancelled(link), **more)]

    return on_threads(len(rows), one)


def test_work_runs_beside_every_exchange_and_nobody_waits_earlier_than_needed(tmp_path: Path) -> None:
    (steps,), (link,) = run(tmp_path, [641], [16], heads_per_fill=8)
    dense = [*ATTENTION, "gated"]
    experts = [*ATTENTION, "linear", "start to heads", "gated", "wait to heads", "route", "experts", "route", "experts",
               "start from heads", "gated", "wait from heads", "linear", "add_up"]
    assert len(steps) == 2 and link.events == 2 * [*dense, *experts, *experts, *dense]


@pytest.mark.parametrize(("rows", "heads", "more"), [
    ([384, 257], [0, 16], {}), ([0, 641], [14, 2], {"heads_per_fill": 4}),
    ([512, 129], [6, 10], {"rows_per_call": 256, "heads_per_fill": 8}),
    ([512, 0, 129], [16, 0, 0], {"rows_per_call": 512, "heads_per_fill": 16}),
], ids=["no head", "no row", "larger calls and fills", "three ranks"])
def test_every_rank_makes_the_same_calls_and_has_the_bytes_of_one(
    rows: list[int], heads: list[int], more: dict[str, int], tmp_path: Path
) -> None:
    (alone,), (single,) = run(tmp_path / "one", [641], [16])
    given: dict[int, MathsSizes] = {}

    def noted(clip: Magi2Clip, link: ThreadLink) -> None:
        make = clip._make_maths
        clip._make_maths = lambda sizes: (given.update({link.rank: sizes}), make(sizes))[1]

    found, links = run(tmp_path / "some", rows, heads, noted, **more)
    assert found == [alone] * len(rows)
    call = more.get("rows_per_call", 128)
    assert given == {rank: MathsSizes(mine, 641, sum(rows[:rank]), call, 16, SMALL.experts, SMALL.expert_width, SMALL.expert_hidden)
                     for rank, mine in enumerate(rows)}
    kinds = [[call.split(" torch")[0] for call in link.calls] for link in [single, *links]]
    assert all(each == kinds[0] for each in kinds) and all(link.calls == links[0].calls for link in links)
    assert not any(link.on_their_way for link in links)


def test_a_clip_makes_its_maths_once_for_each_cut_of_its_rows() -> None:
    clip, made = small_clip("bare"), []
    clip._make_maths = lambda sizes: (made.append(sizes.rows_per_call), PlainMaths(sizes))[1]
    for call in (128, 128, 256):
        work = Work(NoLink(), (clip.rows,), (clip.heads,), clip.piece_heads, lambda: False, rows_per_call=call)
        with torch.inference_mode():
            clip.predict(work, clip.first_latent(), 0)
    assert made == [128, 256]


@pytest.mark.parametrize("other", ["rows per call", "borders"])
def test_ranks_that_cut_their_calls_in_another_way_are_refused_before_the_first_step(other: str, tmp_path: Path) -> None:
    class Cut(TinyClip):
        borders = (128,)  # type: ignore[assignment]

    def one(link: ThreadLink) -> None:
        odd = link.rank == 1
        clip = (Cut if odd and other == "borders" else TinyClip)(TinyJob())
        run_steps(clip, link, rows=[256, 385], heads=[4, 4], folder=tmp_path,
                  rows_per_call=256 if odd and other == "rows per call" else 128)

    found, links = on_threads(2, one)
    assert all(isinstance(each, LinkError) and str(each).endswith(f"they differ in: {other}") for each in found), found
    assert [link.calls for link in links] == [["note"]] * 2


def test_a_cancel_leaves_no_exchange_open(tmp_path: Path) -> None:
    """Rank 1 asks in front of layer 2 of the second step."""
    asked = []
    found, links = run(tmp_path, [384, 257], [8, 8],
                       cancelled=lambda link: link.rank == 1 and (asked.append(1), len(asked) == 4 + 3)[1])
    assert all(isinstance(each, Cancelled) and (each.finished_steps, each.layer) == (1, 2) for each in found), found
    assert links[0].calls == links[1].calls and not any(link.on_their_way for link in links)
    assert saved_steps(tmp_path) == [1]


class NoBank:
    """Weights whose drive fails at the experts of layer 2."""

    def __init__(self, source: Any) -> None:
        self._source, self.identity = source, source.identity

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._source[name]

    def bank(self, layer: int, heads: range) -> Any:
        if layer == 2:
            raise OSError("the drive is gone")
        return self._source.bank(layer, heads)


def test_a_fault_in_the_middle_of_a_layer_ends_both_ranks_and_saves_nothing(tmp_path: Path) -> None:
    def change(clip: Magi2Clip, link: ThreadLink) -> None:
        if link.rank == 1:
            clip._weights = NoBank(clip._weights)

    found, links = run(tmp_path, [384, 257], [8, 8], change)
    assert isinstance(found[0], LinkError) and isinstance(found[1], OSError)
    short, long = links[1].calls, links[0].calls
    assert long[:-1] == short and long[-1].startswith("from heads")  # rank 0 waits for answers that never come
    assert saved_steps(tmp_path) == []
