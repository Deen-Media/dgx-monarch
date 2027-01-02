"""A19 on a CPU with a small set: its plan, its figures, and that it sees a byte that is not the one of the file."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from benchmark.engine import a19_weight_source as a19
from benchmark.engine import guard
from benchmark.engine import kernel_bench as kb

from dgx_monarch.engine.models.magi2.source import AskedBanks, StreamedBanks
from dgx_monarch.engine.weights.reader import DirectFile, ReadError
from engine_source_helpers import IN_PAIRS, SHEET, make_files, save


def test_the_plan_names_the_heads_of_this_machine_and_the_layers_that_stay() -> None:
    plan = a19.plan_of(SHEET, 7, 9, 8, 3, 1)
    assert (plan.resident_layers, plan.streamed_layers, plan.reads_per_layer) == ((1,), (2, 3), 2)
    assert a19.fills_of(plan)[:3] == [(1, range(7, 15)), (1, range(15, 16)), (2, range(7, 15))]
    with pytest.raises(ValueError, match="in single heads, and a part of this model's plans has 2"):
        a19.plan_of(IN_PAIRS, 0, 8, 4, 3, 1)


def test_it_times_steps_and_finds_equal_and_wrong_bytes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = save(tmp_path / "set", make_files())
    try:
        DirectFile(folder / "layer-1.safetensors").close()
    except ReadError:
        pytest.skip("this file system has no direct reads")
    out, temp = tmp_path / "out", tmp_path / "temp"
    out.mkdir()
    temp.mkdir()
    args = SimpleNamespace(experiment="a19", steps=3)
    bench = kb.Bench(guard.Run(args, "worker", out, temp, temp / "watch.jsonl"), device="cpu")
    plan = a19.plan_of(SHEET, 0, 16, 8, 2, 1)
    source, plain = StreamedBanks(folder, SHEET, "cpu", plan), AskedBanks(folder, SHEET)
    a19.time_steps(bench, source, plan, 3, 0.002)
    a19.compare(bench, source, plain, plan)
    assert bench.missed == []
    down = plain._layers[3].found["down"].parts["weight"]  # the plain side now reads other bytes than the slots hold
    plain._layers[3].found["down"].parts["weight"] = replace(down, entry=SimpleNamespace(
        start=down.entry.start + 1, nbytes=down.entry.nbytes, shape=down.entry.shape))
    a19.compare(bench, source, plain, plan)
    assert bench.missed == ["bytes"]
    source.close()
    plain.close()
    said = capsys.readouterr().out.splitlines()
    assert said[0].startswith("INFO times at a pace of 2 ms") and said[1].startswith("PASS bytes") and said[2].startswith("MISS")
    assert "6 banks, 2 with other bytes, 4 read from the drive" in said[2]  # the layer that stays was there
    times = json.loads(next(out.glob("*times*.json")).read_text(encoding="utf-8"))
    assert times["samples"][0]["fills_read"] >= 4
    assert sum(step["fills_read"] for step in times["samples"]) == 2 + 3 * 4
