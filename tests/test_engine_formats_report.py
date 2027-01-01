"""The shared report of the proof scripts on made up data: close rivals, bands, verdicts."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
import torch

from dgx_monarch.engine.formats.cards import Form
from dgx_monarch.engine.formats.reader import Landing, turn

TOOLS = Path(__file__).resolve().parents[1] / "benchmark" / "engine" / "formats"


@pytest.fixture()
def report(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    monkeypatch.syspath_prepend(str(TOOLS))
    yield importlib.import_module("report")
    sys.modules.pop("report", None)


def stored(rows: int = 64) -> tuple[torch.Tensor, Landing]:
    """An original, and its 4-bit form with one scale per row behind a turn and an input factor."""
    original = torch.randn(rows, 512, generator=torch.Generator().manual_seed(1)) * torch.linspace(1, 3, rows)[:, None]
    factor = torch.linspace(0.5, 2, 512)[None]
    turned = turn(original[None] / factor[:, None], "regular", 256)
    scale = turned.abs().amax(2, keepdim=True) / 7
    numbers = (turned / scale).round().to(torch.int8)
    return original, Landing(Form.INT8_ROW, numbers, scale, turn_in=("regular", 256), input_factor=factor)


def test_the_original_is_taken_back_to_the_turned_form(report: ModuleType) -> None:
    original, landing = stored()
    back = report.turned_original(landing, original)
    assert torch.equal((back / landing.scale).round().to(torch.int8), landing.numbers)


def test_close_rivals_stay_inside_their_part(report: ModuleType) -> None:
    _, landing = stored()
    rivals = report.close_rivals(landing, parts=2)
    assert set(rivals) == {"scales of the next row", "numbers one higher"}
    moved = rivals["scales of the next row"].scale[0, :, 0]
    assert moved[31] == landing.scale[0, 0, 0] and moved[63] == landing.scale[0, 32, 0]
    step = rivals["numbers one higher"].turned() - landing.turned()
    assert torch.allclose(step, landing.scale.expand_as(step), rtol=1e-4)


def test_bands_between_two_rates(report: ModuleType) -> None:
    assert report.band_for(2.0) == "2" and report.band_for(0.8) == "1" and report.band_for(9.0) == "int8"
    low, high = report.band_for(2.5)
    assert low == pytest.approx((25 * 13) ** 0.5) and high == pytest.approx((40 * 22) ** 0.5)


def test_a_right_reading_passes_and_a_wrong_rule_does_not(report: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    original, landing = stored()
    rivals = {name: other.weight()[0] for name, other in report.close_rivals(landing).items()}
    good = report.Report("X")
    good.add("made up", "all", "4 by row", {"rule": landing.weight()[0], **rivals}, original, landing)
    assert good.end() and "1 of 1 proven" in capsys.readouterr().out
    bad = report.Report("X")
    wrong = report.close_rivals(landing)["scales of the next row"]
    bad.add("made up", "all", "4 by row", {"rule": wrong.weight()[0], "other": landing.weight()[0]}, original, wrong)
    assert not bad.end() and "other is better than the rule" in capsys.readouterr().out
    assert not report.Report("empty").verdicts
