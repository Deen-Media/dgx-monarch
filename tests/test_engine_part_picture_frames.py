"""From a user's picture to the encoder and from decoded values to 8 bits."""
from __future__ import annotations

import math

import pytest
import torch

from dgx_monarch.engine.parts.picture import frames, geometry
from dgx_monarch.engine.parts.picture.geometry import Placing

WHITE = (255, 255, 255)


def _picture(height: int, width: int, seed: int, colours: int = 3) -> torch.Tensor:
    return torch.randint(0, 256, (colours, height, width), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))


def _lanczos(line: list[float], new: int) -> list[int]:
    """One line by the written rule: weights over three lobes, wider when it shrinks, then 8 bits."""
    step = len(line) / new
    wide = max(step, 1.0)

    def share(away: float) -> float:
        if away == 0:
            return 1.0
        if abs(away) >= 3:
            return 0.0
        turn = math.pi * away
        return 3 * math.sin(turn) * math.sin(turn / 3) / turn**2

    found = []
    for place in range(new):
        shares = [share((at + 0.5 - (place + 0.5) * step) / wide) for at in range(len(line))]
        value = sum(part * number for part, number in zip(shares, line, strict=True)) / sum(shares)
        found.append(min(max(math.floor(value + 0.5), 0), 255))
    return found


@pytest.mark.parametrize(("old", "new"), [((9, 31), (9, 12)), ((7, 8), (7, 29)), ((1, 40), (1, 3))])
def test_scaling_follows_the_written_filter(old, new):
    picture = _picture(*old, seed=1)
    wanted = [[_lanczos(line, new[1]) for line in colour] for colour in picture.tolist()]
    assert frames.scale(picture, *new).tolist() == wanted
    assert frames.scale(picture.mT.contiguous(), new[1], new[0]).mT.tolist() == wanted


@pytest.mark.parametrize(("old", "new"), [((61, 47), (32, 80)), ((40, 200), (64, 48)), ((33, 33), (33, 20))])
def test_scaling_gives_the_pixels_of_the_usual_library(old, new):
    """Our rule scales along the width first. The library is asked for one direction
    at a time, since from its version 13 on it begins with the cheaper one."""
    pytest.importorskip("PIL")
    from PIL import Image
    picture = _picture(*old, seed=2)
    usual = Image.frombytes("RGB", (old[1], old[0]), bytes(picture.permute(1, 2, 0).flatten().tolist()))
    for size in ((new[1], old[0]), (new[1], new[0])):
        usual = usual.resize(size, Image.Resampling.LANCZOS)
    found = frames.scale(picture, *new)
    assert bytes(found.permute(1, 2, 0).flatten().tolist()) == usual.tobytes()


@pytest.mark.parametrize(("old", "wanted", "place"), [
    ((1000, 1500), (512, 896), Placing(597, 896, 42, 0)), ((1500, 1000), (512, 896), Placing(1344, 896, 416, 0)),
    ((512, 896), (512, 896), Placing(512, 896, 0, 0)), ((3, 1000), (16, 16), Placing(16, 5333, 0, 2658)),
    ((4, 2), (5, 2), Placing(5, 2, 0, 0))])
def test_a_picture_covers_the_clip_and_loses_its_edges(old, wanted, place):
    assert geometry.cover(old, wanted) == place


def test_the_first_picture_keeps_its_middle():
    picture = torch.zeros(3, 32, 96, dtype=torch.uint8)
    picture[0, :, 32:64] = 200
    found = frames.first_picture(picture, (32, 32), WHITE)
    assert found.shape == (3, 32, 32) and bool((found[0] == 200).all()) and not found[1:].any()


def test_transparency_shows_the_colour_behind():
    picture = torch.zeros(4, 16, 16, dtype=torch.uint8)
    picture[0], picture[3, :8] = 100, 255
    picture[3, 8] = 51
    found = frames.on_colour(picture, (10, 20, 30))
    assert found[:, 0, 0].tolist() == [100, 0, 0]
    assert found[:, 15, 0].tolist() == [10, 20, 30]
    assert found[:, 8, 0].tolist() == [28, 16, 24]
    assert frames.on_colour(picture[:3], WHITE) is not None
    with pytest.raises(ValueError, match="8-bit"):
        frames.on_colour(picture.float(), WHITE)


def test_a_reference_fits_the_nearest_size_and_repeats_its_edge():
    offered = [(720, 1280), (1280, 720), (512, 896), (960, 960)]
    assert geometry.nearest((500, 900), offered) == (512, 896)
    assert geometry.nearest((3000, 2900), offered) == (960, 960)
    assert geometry.nearest((9000, 16000), [*offered, (640, 1472)]) == (720, 1280)
    assert geometry.inside((500, 900), (512, 896)) == (498, 896)
    picture = _picture(50, 90, seed=3)
    found = frames.reference_picture(picture, [(48, 80), (80, 48)], 16, WHITE)
    small = frames.scale(picture, 44, 80)
    assert found.shape == (3, 48, 80)
    assert torch.equal(found[:, :44], small)
    assert torch.equal(found[:, 44:], small[:, -1:].expand(-1, 4, -1))


@pytest.mark.parametrize(("old", "size"), [((1080, 1920), (512, 896)), ((480, 480), (672, 672)), ((1920, 1080), (896, 512))])
def test_a_reference_clip_gets_about_the_wanted_area(old, size):
    assert geometry.near_area(old, 896 * 512, 16) == size


def test_a_reference_clip_is_read_at_its_own_rate_and_cut():
    assert geometry.frames_at(25, 25.0, 12.5, 4) == list(range(0, 25, 2))
    assert geometry.frames_at(30, 30.0, 12.5, 4) == [0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24, 26, 28]
    assert geometry.frames_at(29, 25.0, 12.5, 4)[-1] == 24
    assert geometry.frames_at(1, 25.0, 12.5, 4) == [0]
    with pytest.raises(ValueError, match="0 frames"):
        geometry.frames_at(0, 25.0, 12.5, 4)


def test_values_and_levels():
    every = torch.arange(256, dtype=torch.uint8).reshape(1, 16, 16)
    numbers = frames.values(every)
    assert (numbers.min(), numbers.max(), numbers.dtype) == (-1, 1, torch.float32)
    assert torch.equal(frames.levels(numbers, nearest_level=True), every)
    between = torch.tensor([-7.0, -1.0, 2 * 100.75 / 255 - 1, 1.0, 1.5])
    assert frames.levels(between, nearest_level=False).tolist() == [0, 0, 100, 255, 255]
    assert frames.levels(between, nearest_level=True).tolist() == [0, 0, 101, 255, 255]
