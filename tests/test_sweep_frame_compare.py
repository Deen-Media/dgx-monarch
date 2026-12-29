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


def _png16(path: Path, channels: int, sample: int, size: int = 4) -> Path:
    """A 16-bit PNG built byte by byte: Pillow cannot write one in colour."""
    import struct
    import zlib

    color_type = {3: 2, 4: 6}[channels]  # RGB or RGBA
    row = b"\x00" + struct.pack(">H", sample) * (channels * size)  # filter 0, big endian

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    path.write_bytes(b"\x89PNG\r\n\x1a\n"
                     + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 16, color_type, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(row * size)) + chunk(b"IEND", b""))
    return path


@pytest.mark.parametrize("channels, kind", [(3, "RGB"), (4, "RGBA")])
def test_sixteen_bit_colour_frames_that_differ_in_the_low_byte_are_not_called_identical(
        tmp_path, channels, kind):
    # Pillow opens a 16-bit colour PNG as 8-bit and drops the low byte, so the
    # compare refuses to score one rather than call two different frames equal.
    first = _png16(tmp_path / "a_00001_.png", channels, 0x1200)
    second = _png16(tmp_path / "b_00001_.png", channels, 0x12FF)
    result = compare.compare_frames([first], [second])
    assert result.get("identical") is not True
    assert "error" in result and f"16-bit {kind}" in result["error"], result


def test_a_sixteen_bit_colour_frame_against_an_eight_bit_one_is_not_scored(tmp_path):
    wide = _png16(tmp_path / "a_00001_.png", 3, 0x1200)
    narrow = tmp_path / "b_00001_.png"
    Image.fromarray(np.full((4, 4, 3), 0x12, dtype=np.uint8)).save(narrow)
    result = compare.compare_frames([wide], [narrow])
    assert "error" in result and "identical" not in result, result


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


@pytest.mark.parametrize("damage", ["inside the header", "in the name of a later image chunk", "zeros from there on"])
def test_a_damaged_frame_is_an_error_not_a_crash(tmp_path, damage):
    """Pillow raises SyntaxError, not OSError, for a later chunk whose name it cannot read."""
    whole = tmp_path / "a_00001_.png"
    noise = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    Image.fromarray(noise).save(whole)
    data = whole.read_bytes()
    later = data.index(b"IDAT", data.index(b"IDAT") + 4)
    broken = {"inside the header": data[:40], "in the name of a later image chunk": data[:later + 2],
              "zeros from there on": data[:later] + bytes(len(data) - later)}[damage]
    cut = tmp_path / "b_00001_.png"
    cut.write_bytes(broken)
    result = compare.compare_frames([whole], [cut])
    assert "frame not scored" in result.get("error", ""), result


def test_eight_bit_rgb_scores_as_before(tmp_path):
    first, second = tmp_path / "a_00001_.png", tmp_path / "b_00001_.png"
    Image.fromarray(np.full((4, 4, 3), 10, dtype=np.uint8)).save(first)
    Image.fromarray(np.full((4, 4, 3), 13, dtype=np.uint8)).save(second)
    result = compare.compare_frames([first], [second])
    assert result["max_abs"] == 3 and result["identical"] is False
    assert result["nrms"] == round(3 / 13, 6)


@pytest.mark.parametrize("recorded", [True, False], ids=["checked", "by path"])
def test_a_compare_holds_one_pair_of_frames_at_a_time(tmp_path, recorded):
    """Keeping every frame's bytes made a long clip's compare grow with its length."""
    import hashlib
    import tracemalloc

    size, pairs = 1 << 20, 12
    sides: dict[str, list[Path]] = {"a": [], "b": []}
    for side, paths in sides.items():
        for index in range(pairs):
            path = _keyed(tmp_path / f"{side}_{index:05d}_.png", 8, 2, index, None)
            path.write_bytes(path.read_bytes().ljust(size, b"\0"))  # past IEND, where no decoder reads
            paths.append(path)
    digests = {side: [{"file": path.name, "bytes": size,
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in paths]
               if recorded else None for side, paths in sides.items()}
    compare.compare_frames(sides["a"][:1], sides["b"][:1])  # the imports are not this compare's memory
    tracemalloc.start()
    try:
        result = compare.compare_frames(sides["a"], sides["b"], candidate_digests=digests["a"],
                                        reference_digests=digests["b"])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result["identical"] is True and result["frames"] == pairs
    assert peak < 6 * size, f"{peak / size:.1f} frame files held for {2 * pairs} frames"


# A gray or RGB PNG can mark one colour transparent (a tRNS chunk) with no alpha
# plane. Two frames with equal samples and different keys show different pictures.


def _keyed(path: Path, bits: int, colour_type: int, sample: int, key: tuple[int, ...] | None,
           size: int = 8) -> Path:
    """A PNG of one flat sample value, built byte by byte, with an optional tRNS colour key."""
    import struct
    import zlib

    channels = {0: 1, 2: 3}[colour_type]  # gray or RGB
    if bits == 16:
        row = struct.pack(">H", sample) * (channels * size)
    elif bits == 8:
        row = bytes([sample]) * (channels * size)
    else:  # packed gray samples, most significant bits first; size * bits is a whole byte count
        packed = 0
        for _ in range(8 // bits):
            packed = (packed << bits) | sample
        row = bytes([packed]) * (size * bits // 8)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    trns = chunk(b"tRNS", struct.pack(f">{len(key)}H", *key)) if key is not None else b""
    path.write_bytes(b"\x89PNG\r\n\x1a\n"
                     + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, bits, colour_type, 0, 0, 0))
                     + trns + chunk(b"IDAT", zlib.compress((b"\x00" + row) * size))
                     + chunk(b"IEND", b""))
    return path


@pytest.mark.parametrize("bits, colour_type, sample, key, other_key", [
    (8, 2, 100, (100, 100, 100), (200, 200, 200)),  # RGB
    (8, 0, 100, (100,), (200,)),                    # gray
    (4, 0, 9, (9,), (3,)),                          # gray, 4 bits: the key is in the file's units
    (2, 0, 2, (2,), (1,)),
    (1, 0, 1, (1,), (0,)),
    (1, 0, 0, (0,), (1,)),
])
def test_equal_samples_under_different_transparent_colours_are_not_identical(
        tmp_path, bits, colour_type, sample, key, other_key):
    shown = _keyed(tmp_path / "a_00001_.png", bits, colour_type, sample, other_key)
    hidden = _keyed(tmp_path / "b_00001_.png", bits, colour_type, sample, key)
    result = compare.compare_frames([shown], [hidden])
    assert result.get("identical") is False and result["max_abs"] == 255, result
    plain = _keyed(tmp_path / "c_00001_.png", bits, colour_type, sample, None)
    against_plain = compare.compare_frames([plain], [hidden])
    assert against_plain.get("error") or against_plain.get("identical") is False, against_plain


@pytest.mark.parametrize("bits, colour_type, sample, key", [
    (8, 2, 100, (100, 100, 100)), (8, 0, 100, (100,)), (4, 0, 9, (9,)), (1, 0, 1, (1,)),
    (8, 0, 100, (7,)),
])
def test_the_same_frame_with_the_same_transparent_colour_is_identical(
        tmp_path, bits, colour_type, sample, key):
    first = _keyed(tmp_path / "a_00001_.png", bits, colour_type, sample, key)
    second = _keyed(tmp_path / "b_00001_.png", bits, colour_type, sample, key)
    assert compare.compare_frames([first], [second])["identical"] is True


def test_a_sixteen_bit_gray_frame_with_a_transparent_colour_is_not_scored(tmp_path):
    first = _keyed(tmp_path / "a_00001_.png", 16, 0, 1000, (1000,))
    second = _keyed(tmp_path / "b_00001_.png", 16, 0, 1000, (2000,))
    result = compare.compare_frames([first], [second])
    assert "identical" not in result and "transparent colour" in result["error"], result
    # Without a key the same two frames score as before.
    plain = [_keyed(tmp_path / f"{name}_00001_.png", 16, 0, 1000, None) for name in "cd"]
    assert compare.compare_frames(plain[:1], plain[1:])["identical"] is True
