"""EXL3 on made up data: windows, the three formulas, places in a tile, turns, refusals."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
import torch

from dgx_monarch.engine.formats import exl3, judge, registry
from dgx_monarch.engine.formats.reader import Part, Stored, turn
from dgx_monarch.engine.formats.refusals import FormatRefusalError

MCG = torch.tensor(exl3.MCG - exl3.WORD, dtype=torch.int32)


def noise(*shape: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def stored(k: int = 3, **more: Part) -> Stored:
    parts = {"trellis": Part("I16", (4, 8, 16, 16 * k)), "suh": Part("F16", (4, 128)), "svh": Part("F16", (4, 256))}
    return Stored("moe.W_down", {**parts, **more}, file="part.safetensors")


def planes(k: int = 3) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(k)
    return {"trellis": torch.randint(-32768, 32768, (2, 8, 16, 16 * k), dtype=torch.int16, generator=generator),
            "suh": noise(2, 128).half(), "svh": noise(2, 256, seed=2).half()}


@pytest.mark.parametrize(("kind", "golden", "spread"), [
    ("default", (0.768066, -0.919312, 0.931396, -0.158203), 1.24371),
    ("mcg", (1.843750, 0.134521, -0.759277, 0.850098), 1.24411),
    ("mul1", (-3.453125, 0.641075, -0.448456, -0.651474), 1.00032),
])
def test_golden_values_of_the_formulas(kind: str, golden: tuple[float, ...], spread: float) -> None:
    every = exl3.value(torch.arange(65536), kind)
    assert every[[0, 1, 2, 65535]].tolist() == pytest.approx(golden, abs=1e-6)
    assert float(every.double().std()) == pytest.approx(spread, abs=2e-5)


def test_one_bit_shows_up_in_the_windows_that_hold_it() -> None:
    """K = 2, so a circle of 512 bits. Window n ends with bit 2 n + 1."""
    for bit, word, number in ((0, 1, 0x8000), (15, 1, 0x0001), (16, 0, 0x8000), (31, 0, 0x0001), (32, 3, 0x8000)):
        trellis = torch.zeros(32, dtype=torch.int32)
        trellis[word] = number
        found = exl3.windows(trellis.to(torch.int16))
        for weight in range(256):
            back = (2 * weight + 1 - bit) % 512
            assert int(found[weight]) == (1 << back if back < 16 else 0)


def test_places_cover_a_tile_once() -> None:
    assert [exl3.place(n) for n in (0, 1, 2, 3, 4, 7, 8, 24, 32, 255)] == [
        (0, 0), (1, 0), (8, 0), (9, 0), (0, 8), (9, 8), (2, 0), (6, 0), (0, 1), (15, 15)]
    assert len({exl3.place(n) for n in range(256)}) == 256


@pytest.mark.parametrize("k", [2, 3, 6, 7])
def test_slow_reads_each_expert_alone_and_turns_back(k: int) -> None:
    given = planes(k)
    landing = exl3.slow(given, [1, 0])
    assert landing.numbers.shape == (2, 256, 128)
    assert torch.equal(landing.numbers[1:], exl3.slow(given, [0]).numbers)
    # Weight 33 of the tile for inputs 32 to 47 and outputs 48 to 63 of expert 1.
    row, column = exl3.place(33)
    number = exl3.value(exl3.windows(given["trellis"][1, 2, 3])[33], "default").half().float()
    assert landing.numbers[0, 48 + column, 32 + row] == number
    inside = turn(landing.numbers, "sylvester", 128) * given["suh"][[1, 0]].float()[:, None, :]
    whole = turn(inside.mT, "sylvester", 128).mT * given["svh"][[1, 0]].float()[:, :, None]
    assert judge.relative_error(landing.weight(), whole) < 1e-4


def test_marker_chooses_the_formula_and_must_be_the_known_number() -> None:
    given = planes()
    assert not torch.equal(exl3.slow({**given, "mcg": MCG}, [0]).numbers, exl3.slow(given, [0]).numbers)
    with pytest.raises(FormatRefusalError, match="0xcbac1fed"):
        exl3.slow({**given, "mcg": MCG + 1}, [0])


def test_matches_and_refusals() -> None:
    assert registry.identify(stored()).card is exl3.CARD
    assert exl3.matches(stored(mcg=Part("I32", ())))
    assert not exl3.matches(Stored("x", {"weight": Part("BF16", (2, 2))}))
    good = {"W_down_K": "3", "W_down_mcg": "False", "W_down_mul1": "False", "W_gate_up_K": "6"}
    assert exl3.matches(dataclasses.replace(stored(), metadata=good))
    for metadata in ({"W_down_K": "4"}, {"W_down_mcg": "True"}, {"W_down_mul1": "True"},
                     {"tela_exl3_codebook": "mcg"}):
        with pytest.raises(FormatRefusalError, match="as the metadata says"):
            exl3.matches(dataclasses.replace(stored(), metadata=metadata))
    changes: tuple[dict[str, Any], ...] = ({"suh": Part("F16", (4, 64))}, {"svh": Part("F32", (4, 256))}, {"su": Part("I16", (4, 8))},
                                           {"trellis": Part("I16", (4, 8, 16, 40))})
    for more in changes:
        with pytest.raises(FormatRefusalError) as caught:
            exl3.matches(stored(**more))
        assert caught.value.code == "damaged_weight_file"
    with pytest.raises(FormatRefusalError) as caught:
        exl3.matches(stored(mul1=Part("I32", ())))
    assert caught.value.code == "format_not_proven"


def test_factors_must_be_finite() -> None:
    given = planes()
    given["suh"][0, 5] = torch.inf
    with pytest.raises(FormatRefusalError, match="finite"):
        exl3.slow(given, [0])
