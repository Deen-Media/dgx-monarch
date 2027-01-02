"""The look at FP8 block scales before a kernel may read them.

The bytes 7F and FF are no numbers. The slow reader of a format refuses them. A
kernel cannot: it would make no number of them, and the clamp behind it a limit,
so the clip would be wrong without an error. So whoever fills a slot looks.

The thread that reads does it, right after the bytes have arrived. The bytes of a
file do not change while it is open, so each cut is looked at once and not again
in every step.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

from .fills import Cut, Fill
from .reader import ReadError

BAD = (0x7F, 0xFF)
_PIECE = 64 << 10  # fits the first cache of a core, so the second search does not go out to memory again

# The search of the C library. It allocates nothing and lets other threads run.
_memchr = ctypes.CDLL(None).memchr
_memchr.restype, _memchr.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]


def first_bad(address: int, nbytes: int) -> int | None:
    """How many bytes after ``address`` the first byte is that is no number, or None."""
    for start in range(0, nbytes, _PIECE):
        length = min(_PIECE, nbytes - start)
        found = [place for byte in BAD if (place := _memchr(address + start, byte, length)) is not None]
        if found:
            return min(found) - address
    return None


class ScaleBytes:
    """Remembers which cuts were good. It belongs to one stream, which also sees to it that no file changes."""

    def __init__(self) -> None:
        self._good: set[tuple[Path, int, int]] = set()

    def look(self, fill: Fill, slot: int) -> None:
        """Refuse a fill with a scale that is no number. Its bytes lie in the slot that starts at address ``slot``."""
        for cut in fill.cuts:
            if cut.scales and (cut.file, cut.start, cut.nbytes) not in self._good:
                self._look(fill, cut, slot)
                self._good.add((cut.file, cut.start, cut.nbytes))

    def _look(self, fill: Fill, cut: Cut, slot: int) -> None:
        bad = first_bad(slot + cut.at, cut.nbytes)
        if bad is not None:
            byte = ctypes.c_ubyte.from_address(slot + cut.at + bad).value
            raise ReadError(
                f"layer {fill.layer} part {fill.part} cannot be used: byte {cut.start + bad} of {cut.file.name} is a "
                f"block scale and holds {byte:02X}, which is no number. The file is damaged; get it again")
