"""MAGI-2's noise levels, its step and its noise, against the printed numbers. Chapters 13 and 14."""
from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from dgx_monarch.engine.models.magi2.choices import AROUND_FIRST, Around
from dgx_monarch.engine.models.magi2.noise import OUR_RULE, rule_name, start_noise
from dgx_monarch.engine.models.magi2.planning import description
from dgx_monarch.engine.models.magi2.sampling import euler_step, stream_levels
from dgx_monarch.engine.models.magi2.sheet import SamplerSheet

# S-SAMP-3: picture and sound at the 17 grid points.
PRINTED = (
    (1.0000, 1.0000), (0.9906, 0.9783), (0.9800, 0.9545), (0.9681, 0.9286), (0.9545, 0.9000), (0.9390, 0.8684),
    (0.9211, 0.8333), (0.9000, 0.7941), (0.8750, 0.7500), (0.8448, 0.7000), (0.8077, 0.6429), (0.7609, 0.5769),
    (0.7000, 0.5000), (0.6176, 0.4091), (0.5000, 0.3000), (0.3182, 0.1667), (0.0000, 0.0000),
)
SHEET = SamplerSheet()
SHIFTS = (SHEET.picture_shift, SHEET.sound_shift)


def test_the_levels_of_16_steps_are_the_printed_ones() -> None:
    """S-SAMP-1, S-SAMP-2 and S-SAMP-3."""
    assert SHEET == SamplerSheet(16, 7, 3)
    for stream, shift in enumerate(SHIFTS):
        levels = stream_levels(16, shift).levels
        assert len(levels) == 17 and (levels[0], levels[-1]) == (1.0, 0.0)
        assert [round(level, 4) for level in levels] == [row[stream] for row in PRINTED]
        assert list(levels) == sorted(levels, reverse=True)


def test_levels_are_stored_in_fp32() -> None:
    """S-SAMP-2: worked out finer, then rounded once."""
    for shift in SHIFTS:
        even = 1 - torch.arange(17, dtype=torch.float64) / 16
        wanted = (shift * even / (1 + (shift - 1) * even)).float()
        assert torch.equal(torch.tensor(stream_levels(16, shift).levels, dtype=torch.float64), wanted.double())


def test_the_other_start_gives_the_second_values_that_the_rule_prints() -> None:
    """S-SAMP-2, O53: at 6 steps 0.9722 and 0.9375, or 0.9721 and 0.9371 from 0.999."""
    for start, wanted in ((1.0, (0.9722, 0.9375)), (0.999, (0.9721, 0.9371))):
        found = [stream_levels(6, shift, Around(level_start=start)).levels for shift in SHIFTS]
        assert tuple(round(levels[1], 4) for levels in found) == wanted
        assert all(levels[-1] == 0 for levels in found)
    assert stream_levels(16, 7, Around(level_start=0.999)).levels[0] < 1


def test_the_network_hears_the_exact_level_or_whole_thousandths() -> None:
    """S-SAMP-5, O54. Levels such as 0.7 and 0.3 are whole thousandths and stay what they are."""
    for stream, shift in enumerate(SHIFTS):
        exact, cut = stream_levels(16, shift), stream_levels(16, shift, Around(network_time="whole thousandths"))
        assert exact.times == exact.levels[:-1] and cut.levels == exact.levels
        for point, (time, level) in enumerate(zip(cut.times, exact.levels, strict=False)):
            assert time == pytest.approx(round(time, 3), abs=1e-7) and -1e-7 < level - time < 0.001
            if PRINTED[point][stream] * 1000 % 100 == 0 and point not in (1, 6):
                assert time == level


def test_a_step_by_hand() -> None:
    """S-SAMP-4: the velocity points from clean to noise, so a step down goes against it. Nothing is limited."""
    latent, velocity = torch.tensor([2.0, -1.0, 1e6]), torch.tensor([4.0, 8.0, -4e6])
    moved = euler_step(latent, velocity, 1.0, 0.75)
    assert moved.tolist() == [1.0, -3.0, 2e6] and moved.dtype == torch.float32


def test_a_perfect_velocity_leads_from_noise_to_the_clean_latent() -> None:
    """S-SAMP-4 with S-OUT-3: on the straight line between them every step is exact but for rounding."""
    clean, noise = torch.randn(2, 50, generator=torch.Generator().manual_seed(3))
    for shift in SHIFTS:
        levels, latent = stream_levels(16, shift).levels, noise
        for step in range(16):
            latent = euler_step(latent, noise - clean, levels[step], levels[step + 1])
            on_the_line = (1 - levels[step + 1]) * clean + levels[step + 1] * noise
            assert torch.allclose(latent, on_the_line, atol=2e-6)


def test_nothing_of_the_smaller_model_came_along() -> None:
    """S-SAMP-7: no 100 steps, no second run, no negative prompt, and not one shift for both streams."""
    offer = description()
    assert {(size.least_steps, size.steps, size.most_steps) for size in offer.sizes} == {(16, 16, 16)}
    assert [row.name for row in offer.inputs] == ["text", "first picture"]
    assert SHEET.picture_shift != SHEET.sound_shift


PICTURE, SOUND = (48, 3, 4, 5), (64, 18)


def test_the_noise_comes_from_one_generator_picture_first() -> None:
    """S-NOISE-3, and the name of the rule for the record."""
    generator = torch.Generator("cpu").manual_seed(7)
    wanted = [torch.randn(shape, generator=generator, dtype=torch.float32) for shape in (PICTURE, SOUND)]
    for found, tensor in zip(start_noise(7, PICTURE, SOUND), wanted, strict=True):
        assert torch.equal(found, tensor) and found.dtype == torch.float32
    assert not torch.equal(start_noise(8, PICTURE, SOUND)[0], wanted[0])
    assert rule_name() == OUR_RULE


def test_the_noise_is_standard_normal_and_its_streams_are_apart() -> None:
    """S-NOISE-1."""
    picture, sound = start_noise(1, (48, 5, 20, 20), (64, 1500))
    for noise in (picture, sound):
        assert abs(float(noise.mean())) < 0.02 and abs(float(noise.std()) - 1) < 0.02
        assert abs(float(noise.pow(4).mean()) - 3) < 0.15
    assert abs(float((picture.flatten()[:96_000] * sound.flatten()).mean())) < 0.02


def test_the_orders_of_other_programs() -> None:
    """S-NOISE-2, O57: each one by its own draws, and the record names it."""
    def draws(*shapes: tuple[int, ...]) -> list[torch.Tensor]:
        generator = torch.Generator().manual_seed(7)
        return [torch.randn(shape, generator=generator) for shape in shapes]

    sound, picture = draws(SOUND, PICTURE)
    found = start_noise(7, PICTURE, SOUND, Around(noise_first="sound"))
    assert torch.equal(found[0], picture) and torch.equal(found[1], sound)
    picture, turned = draws(PICTURE, SOUND[::-1])
    found = start_noise(7, PICTURE, SOUND, Around(noise_sound="rows first"))
    assert torch.equal(found[0], picture) and torch.equal(found[1], turned.T)
    found = start_noise(7, PICTURE, SOUND, Around(noise_generators="two"))
    assert torch.equal(found[0], draws(PICTURE)[0]) and torch.equal(found[1], draws(SOUND)[0])
    names = {rule_name(Around(**{name: value})) for name, value in (
        ("noise_first", "sound"), ("noise_sound", "rows first"), ("noise_generators", "two"), ("noise_device", "cuda"))}
    assert len(names) == 4 and OUR_RULE not in names


@pytest.mark.skipif(torch.cuda.is_available(), reason="asks for a generator that only a machine without a GPU lacks")
def test_a_gpu_generator_is_never_replaced_in_silence() -> None:
    """S-NOISE-2: without that device there is an error and not another noise."""
    with pytest.raises((RuntimeError, AssertionError)):
        start_noise(7, PICTURE, SOUND, Around(noise_device="cuda"))


def test_a_level_is_an_exact_fraction_before_it_is_rounded() -> None:
    """S-SAMP-2: grid point 12 of the picture is 7/10, the nearest FP32 number to it."""
    even = 1 - Fraction(12, 16)
    assert 7 * even / (1 + 6 * even) == Fraction(7, 10)
    assert stream_levels(16, 7, AROUND_FIRST).levels[12] == float(torch.tensor(0.7, dtype=torch.float32))
