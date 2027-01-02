"""The Layer Rig gives no verdict where the GPU was busy and got too little power."""
from __future__ import annotations

from typing import Any

import pytest
from benchmark.engine import a08_layer_rig, records


def _watts(*pairs: tuple[float | None, float | None]) -> dict[str, Any]:
    return records.power_while_busy([{"gpu_load": load, "gpu_w": watts} for load, watts in pairs])


def test_a_busy_gpu_with_little_power_is_held_back() -> None:
    assert _watts((96, 40), (95, 50), (90, 90)) == {
        "busy_samples": 3, "median_busy_w": 50, "samples_under_the_limit": 2, "held_back": True}
    assert _watts((96, 60), (95, 70))["held_back"] is False
    assert _watts((89, 20), (0, 15), (None, 10), (97, 80))["held_back"] is False  # an idle GPU may take little
    for rows in ((), ((50, 30),), ((99, None), (98, None))):
        assert _watts(*rows)["held_back"] is None and a08_layer_rig.held_back(_watts(*rows)) is None
    assert "times do not count" in str(a08_layer_rig.held_back(_watts((96, 41))))


def _shown(power: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> str:
    summary = {"power": power, "step_s": 90.0, "most_memory_used": None, "gpu_waited_for_reads_s": 0.0}
    a08_layer_rig._show(summary, a08_layer_rig.held_back(power), True)
    return capsys.readouterr().out


def test_a_run_that_was_held_back_in_part_says_so_and_is_judged(capsys: pytest.CaptureFixture[str]) -> None:
    """The samples of a real trial: power fell after two thirds of it. Its median step was still one at full power."""
    full, low = [(96, 82)] * 16, [(96, 43)] * 8
    power = _watts(*full, *low)
    assert power["held_back"] is False and power["samples_under_the_limit"] == 8
    shown = _shown(power, capsys)
    assert "power while busy: 82 W, but under 60 W in 8 of 24 busy samples" in shown and "96 or less" in shown
    assert "but under" not in _shown(_watts(*full), capsys)
    assert _watts(*full, *low * 2, (96, 43))["held_back"] is True  # more than half of the time


@pytest.mark.parametrize(("watts", "words", "table"), ((41.0, "HELD BACK: 41 W while busy", False),
                                                       (88.0, "power while busy: 88 W", True),
                                                       (None, "power while busy: unknown", True)))
def test_the_summary_says_what_the_power_means(watts: float | None, words: str, table: bool,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    shown = _shown(_watts((96, watts)), capsys)
    assert words in shown and ("96 or less" in shown) is table
    assert ("times of this run do not count" in shown) is not table and ("No verdict" in shown) is not table
