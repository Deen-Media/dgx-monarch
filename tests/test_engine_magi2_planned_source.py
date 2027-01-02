"""The streamed banks under plans that the planner made, for a network whose plans count pairs of expert heads."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from dgx_monarch.engine.link import NoLink
from dgx_monarch.engine.loop import run_steps
from dgx_monarch.engine.models.magi2.published import PublishedWeights
from dgx_monarch.engine.models.magi2.source import AskedBanks, StreamedBanks
from dgx_monarch.engine.weights.reader import DirectFile, ReadError
from engine_rank_helpers import run_ranks
from engine_source_helpers import IN_PAIRS, JOB, LAYERS, ROWS, clip_on, made_plan, make_files, save

# The heads of every fill of a layer, by the number of machines: first those of one, then those of two uneven ones.
FILLS = {1: [[range(0, 8), range(8, 16)]], 2: [[range(0, 4)], [range(4, 10), range(10, 16)]]}


@pytest.fixture(scope="module", name="folder")
def small_set(tmp_path_factory: pytest.TempPathFactory) -> Path:
    made = save(tmp_path_factory.mktemp("set"), make_files())
    try:
        DirectFile(made / "layer-1.safetensors").close()
    except ReadError:
        pytest.skip("this file system has no direct reads")
    return made


@pytest.fixture(scope="module", name="plain_steps")
def steps_of_the_plain_source(folder: Path, tmp_path_factory: pytest.TempPathFactory) -> list[Any]:
    with PublishedWeights(folder, IN_PAIRS) as plain:
        return run_steps(clip_on(plain, IN_PAIRS), NoLink(), rows=(ROWS,), heads=(16,),
                         folder=tmp_path_factory.mktemp("plain"))


@pytest.mark.parametrize("tight", [False, True])
@pytest.mark.parametrize("world", [1, 2])
def test_every_head_of_a_planned_share_comes_with_the_bytes_of_an_ordinary_read(
        folder: Path, world: int, tight: bool) -> None:
    asked, seen = AskedBanks(folder, IN_PAIRS), []
    for plan, fills in zip(made_plan(world, tight).machines, FILLS[world], strict=True):
        assert bool(plan.streamed_layers) == (tight and len(fills) > 1) and plan.reads_per_layer == len(fills)
        source = StreamedBanks(folder, IN_PAIRS, "cpu", plan)
        source.start(1)
        for layer in LAYERS:
            for heads in fills:
                with source.bank(layer, heads) as bank, asked.bank(layer, heads) as plain:
                    assert list(bank.planes) == list(plain.planes) and bank.planes
                    assert all(torch.equal(plane, plain.planes[name]) for name, plane in bank.planes.items())
                    seen += [(layer, head) for head in heads]
        assert source.counts.fills_read == len(LAYERS) * len(fills)
        source.close()
    asked.close()
    assert sorted(seen) == [(layer, head) for layer in LAYERS for head in range(16)]


@pytest.mark.parametrize("tight", [False, True])
def test_a_clip_as_the_planner_gives_it_to_one_machine_equals_the_plain_source(
        folder: Path, plain_steps: list[Any], tmp_path: Path, tight: bool) -> None:
    (plan,) = made_plan(1, tight).machines
    source = StreamedBanks(folder, IN_PAIRS, "cpu", plan)
    source.start(JOB.steps)
    assert run_steps(clip_on(source, IN_PAIRS), NoLink(), rows=(plan.rows,), heads=(16,), folder=tmp_path,
                     heads_per_fill=8) == plain_steps
    source.close()


def test_a_clip_as_the_planner_gives_it_to_two_uneven_machines_equals_it_too(
        folder: Path, plain_steps: list[Any], tmp_path: Path) -> None:
    rows = [row.rows for row in made_plan(2, tight=True).machines]
    assert rows == [128, ROWS - 128]
    job = {"kind": "clip", "planned": str(folder), "rows": rows, "heads": [4, 12], "fill": 6}
    given = run_ranks(tmp_path / "ranks", 2, [
        {**job, "tight": tight, "folder": str(tmp_path / str(tight))} for tight in (False, True)])
    wanted = [[step.step, step.sha256, step.routed_rows] for step in plain_steps]
    for rank in given:
        for found in rank:
            assert "error" not in found, found
            assert found["steps"] == wanted
