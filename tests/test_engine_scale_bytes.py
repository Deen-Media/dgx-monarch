"""The look at block scales: it finds the two bytes that are no numbers, in the scales alone, and once for each cut."""
from __future__ import annotations

import ctypes
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from dgx_monarch.engine.weights import scale_bytes
from dgx_monarch.engine.weights.fills import Cut, Fill, fill_of
from dgx_monarch.engine.weights.reader import ReadError
from dgx_monarch.engine.weights.scale_bytes import ScaleBytes, first_bad

PIECE = scale_bytes._PIECE
FILE = Path("layer.safetensors")
GOOD = bytes(byte for byte in range(256) if byte not in (0x7F, 0xFF))


def slot_of(data: bytes) -> ctypes.Array:
    return (ctypes.c_ubyte * len(data)).from_buffer_copy(data)


@given(st.integers(1, 3 * PIECE), st.lists(st.tuples(st.integers(0, 3 * PIECE), st.sampled_from([0x7F, 0xFF])), max_size=3),
       st.integers(0, 5))
def test_the_first_bad_byte_is_found_wherever_it_lies(nbytes: int, bad: list[tuple[int, int]], odd: int) -> None:
    data = bytearray(odd) + bytearray(GOOD * (nbytes // len(GOOD) + 1))[:nbytes]
    places = {place % nbytes: byte for place, byte in bad}
    for place, byte in places.items():
        data[odd + place] = byte
    slot = slot_of(bytes(data) + b"\xff")  # what lies behind the cut is not looked at
    assert first_bad(ctypes.addressof(slot) + odd, nbytes) == min(places, default=None)


@pytest.mark.parametrize("place", [0, PIECE - 1, PIECE, PIECE + 1, 2 * PIECE + 6])
def test_both_ends_of_a_piece_are_looked_at(place: int) -> None:
    data = bytearray(2 * PIECE + 7)
    data[place] = 0x7F
    slot = slot_of(bytes(data))
    assert first_bad(ctypes.addressof(slot), len(data)) == place
    assert first_bad(ctypes.addressof(slot), place) is None


@pytest.mark.parametrize("byte", [0x7F, 0xFF])
def test_only_scales_are_looked_at_and_the_error_names_the_place(byte: int) -> None:
    """Codes may hold every byte. The widened blocks of a scale plane belong to its neighbours and may too."""
    fill = fill_of(5, 1, [(FILE, 100, 50), (FILE, 5000, 60)], frozenset({1}))
    codes, scales = fill.cuts
    assert (codes.scales, scales.scales) == (False, True)
    data = bytearray(fill.slot_bytes)
    data[:scales.at] = bytes([byte]) * scales.at
    data[scales.at + scales.nbytes:] = bytes([byte]) * (len(data) - scales.at - scales.nbytes)
    slot = slot_of(bytes(data))
    ScaleBytes().look(fill, ctypes.addressof(slot))
    slot[scales.at + 7] = byte
    with pytest.raises(ReadError, match=rf"layer 5 part 1 .* byte 5007 of layer.safetensors .* holds {byte:02X}, which is no"):
        ScaleBytes().look(fill, ctypes.addressof(slot))


def test_a_cut_is_looked_at_once_and_another_cut_of_the_same_scales_again(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []
    monkeypatch.setattr(scale_bytes, "first_bad", lambda address, nbytes: seen.append(nbytes))
    look = ScaleBytes()
    for count in (60, 60, 50, 60):
        look.look(fill_of(5, 1, [(FILE, 5000, count)], frozenset({0})), 0)
    look.look(Fill(5, 1, (Cut(FILE, 5000, 60, 3 * 4096 + 904, True),)), 0)  # elsewhere in a slot, and the same bytes
    assert seen == [60, 50]


def test_a_bad_cut_is_not_remembered_as_good() -> None:
    fill, look = fill_of(0, 0, [(FILE, 0, 9)], frozenset({0})), ScaleBytes()
    slot = slot_of(b"\xff" * 9)
    for _ in range(2):
        with pytest.raises(ReadError, match="no number"):
            look.look(fill, ctypes.addressof(slot))
