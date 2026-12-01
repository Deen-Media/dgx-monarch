"""The sweep's pixel compare scores what a frame shows, in every mode it reads.

A palette PNG stores indices, so two frames with the same indices and
different palettes show different colours; a 16-bit PNG stores values past
the int16 range. Each is read as what it shows, and a mode the compare cannot
read, or two frames of different bit depth, is an unproven compare (an error,
which reads CHECK), never a number.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.sweep import compare  # noqa: E402

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from PIL import Image  # noqa: E402


def _indexed(path: Path, colour: tuple[int, int, int]) -> Path:
    image = Image.new("P", (4, 4), 1)  # every pixel is palette index 1
    image.putpalette([0, 0, 0, *colour] + [0] * (768 - 6))
    image.save(path)
    return path


def _gray16(path: Path, value: int) -> Path:
    Image.fromarray(np.full((4, 4), value, dtype=np.uint16)).save(path)
    return path


def test_indexed_frames_with_different_palettes_are_not_identical(tmp_path):
    red = _indexed(tmp_path / "a_00001_.png", (255, 0, 0))
    blue = _indexed(tmp_path / "b_00001_.png", (0, 0, 255))
    result = compare.compare_frames([red], [blue])
    assert result.get("identical") is False, result
    assert result["max_abs"] == 255


def test_indexed_frames_with_the_same_colours_are_identical(tmp_path):
    first = _indexed(tmp_path / "a_00001_.png", (10, 20, 30))
    second = _indexed(tmp_path / "b_00001_.png", (10, 20, 30))
    assert compare.compare_frames([first], [second])["identical"] is True


def test_sixteen_bit_extremes_do_not_wrap(tmp_path):
    white = _gray16(tmp_path / "a_00001_.png", 65535)
    black = _gray16(tmp_path / "b_00001_.png", 0)
    result = compare.compare_frames([white], [black])
    assert result["max_abs"] == 65535, result
    assert result["identical"] is False


def test_an_eight_bit_frame_against_a_sixteen_bit_one_is_not_scored(tmp_path):
    wide = _gray16(tmp_path / "a_00001_.png", 200)
    narrow = tmp_path / "b_00001_.png"
    Image.fromarray(np.full((4, 4), 200, dtype=np.uint8)).save(narrow)
    result = compare.compare_frames([wide], [narrow])
    assert "error" in result and "bit depth" in result["error"], result


def test_a_mode_the_compare_cannot_read_is_an_error(tmp_path):
    first, second = tmp_path / "a_00001_.tif", tmp_path / "b_00001_.tif"
    for path in (first, second):
        Image.new("F", (4, 4), 0.5).save(path)
    result = compare.compare_frames([first], [second])
    assert "error" in result and "mode F" in result["error"], result


def test_a_frame_cut_short_is_an_error_not_a_crash(tmp_path):
    whole = tmp_path / "a_00001_.png"
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(whole)
    cut = tmp_path / "b_00001_.png"
    cut.write_bytes(whole.read_bytes()[:40])
    result = compare.compare_frames([whole], [cut])
    assert "error" in result, result


def test_eight_bit_rgb_scores_as_before(tmp_path):
    first, second = tmp_path / "a_00001_.png", tmp_path / "b_00001_.png"
    Image.fromarray(np.full((4, 4, 3), 10, dtype=np.uint8)).save(first)
    Image.fromarray(np.full((4, 4, 3), 13, dtype=np.uint8)).save(second)
    result = compare.compare_frames([first], [second])
    assert result["max_abs"] == 3 and result["identical"] is False
    assert result["nrms"] == round(3 / 13, 6)
