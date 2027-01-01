"""EntroPack: points of the E8 lattice behind an entropy coder (S-FMT-49 to S-FMT-53).

A matrix is cut into vectors of eight weights. Each vector is one point of the
E8 lattice: one bit ``h`` and eight whole numbers. 32 range coders per tile
store these fields with frequencies from a table. There is no turn.

A ``Slab`` reads only the bytes that the wanted rows need, through a function
``read(first, end)``. So the same code serves a slab in memory and a few ranges
of a published file.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, NoReturn

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import as_stored, check_experts, is_whole, need, only_parts, same
from .number_types import to_bf16
from .packing import json_entries
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_damaged, refuse_unknown

LANES = 32
VECTOR = 8
STREAMS = 1 + 2 * VECTOR
LOWEST_STATE = 1 << 15
BUFFERS = {"payload": torch.uint16, "offsets": torch.uint32, "states": torch.uint32, "stream_meta": torch.int32,
           "freq_tables": torch.uint16, "scales": torch.float32, "layout": torch.int64}
METHOD = "lattice_rans"
KINDS = ("moe_entropack", "linear_entropack")
SLAB_NAME = re.compile(r"(?:.*\.)?ep_slab_(\d+)")
# The largest doubled number that FP32 holds exactly, with every one below it. Good tables stay below 1,000.
MOST = 1 << 24
# More than any preamble seen (about 360 bytes), so one read is enough.
FRONT = 4096

CARD = FormatCard(
    name="entropack",
    version=1,
    signs_in_file="metadata entry entropack_meta with the kind moe_entropack or linear_entropack; tensors X.ep_slab_NNN",
    planes={
        "ep_slab": Plane("U8", "[bytes of one slab]", "8 bytes length, JSON, seven buffers, each at a multiple of 16"),
        "orig_shape": Plane("I64", "[3]", "experts in this slab, OUT, IN; from the metadata, not a tensor of the file"),
    },
    levels="a whole number, or a whole number plus one half for all eight weights of a vector (the E8 lattice)",
    scales="FP32, one for each row of each expert",
    landing=Form.INT8_ROW,
    landing_exact=True,
    grain="1 x 8, in tiles of some hundred vectors that decode alone",
    bytes_per_expert="by entropy, from 0.8 to 8 bits a weight, plus 4 x OUT",
    rules=("S-FMT-49", "S-FMT-50", "S-FMT-51", "S-FMT-52", "S-FMT-53"),
    sources=("EntroPack documents and source, Apache-2.0", "file headers"),
    rounding="once to BF16. A slab whose table allows a doubled number above 127 lands as BF16 instead of INT8. The "
             "public library limits a weight to the BF16 range. A file that needs that limit is refused here",
    golden="fields 1 0 0 0 0 0 0 and m = 1 with h = 1 are 1.5 0.5 0.5 0.5 0.5 0.5 0.5 3.5",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36 and a part of one dense matrix in each of eleven "
                 "weight sets. Every word is used and all 32 lanes end at the lowest state. With the lowest lane "
                 "first the coder breaks in every tile tried. Error in percent of what the reader returns, so with "
                 "the rounding to BF16 where the tables need it: at 8 bits 0.52 to 0.55, 6 bits 1.9, 3.4 bits "
                 "10.4 to 11.5, 3 bits 13.8 to 15.2, 2 bits 27.7 to 30.4, 0.8 bits 63 to 72. A reading without the parity is 1.08 to 1.4 times worse, without the half 1.15 to 1.6, with the "
                 "scales of the next row 1.001 or more. The pull rules them out (0.10 at most). Four down parts "
                 "at 1.4 to 1.7 bits are NOT accepted (bend 0.11 to 0.14): the coder prefers small numbers there. "
                 "The other 205 parts are.",
)


@dataclass(frozen=True)
class Stream:
    """The symbols of one field: the smallest one and how often each occurs."""

    length: int
    smallest: int
    counts: tuple[int, ...]

    def limits(self) -> tuple[int, int]:
        """Smallest and largest symbol that the table can produce at all."""
        used = [place for place, count in enumerate(self.counts) if count]
        return self.smallest + used[0], self.smallest + used[-1]

    def ranges(self) -> list[tuple[int, int, int]]:
        """For each slot of the coder: symbol, count, and start of the symbol's range."""
        out: list[tuple[int, int, int]] = []
        for place, count in enumerate(self.counts):
            out += [(self.smallest + place, count, len(out))] * count
        return out


def decode_tile(words: Sequence[int], states: Sequence[int], vectors: int,
                ranges: Sequence[Sequence[tuple[int, int, int]]], bits: int, tile: str = "a tile") -> list[list[int]]:
    """The fields ``[h, z0, .., z6, m]`` of every vector of one tile (S-FMT-51).

    Groups of 32 vectors, one for each lane, come from the last to the first.
    The words are used up from the end to the start, and for each field the
    highest lane takes first. At the end every word is used and every lane is
    back at the lowest state.
    """
    state, left, mask = list(states), len(words), (1 << bits) - 1
    fields: list[list[int]] = [[] for _ in range(vectors)]
    if len(state) != LANES or min(state) < LOWEST_STATE:
        refuse_damaged(tile, f"{LANES} start states of at least {LOWEST_STATE}", f"{len(state)}, least {min(state)}")
    for group in reversed(range(math.ceil(vectors / LANES))):
        lanes = range(min(LANES, vectors - group * LANES) - 1, -1, -1)
        for step in range(1 + VECTOR):
            for lane in lanes:
                vector = fields[group * LANES + lane]
                stream = 0 if step == 0 else 2 * step - 1 + vector[0]
                now = state[lane]
                slot = now & mask
                symbol, count, start = ranges[stream][slot]
                now = count * (now >> bits) + slot - start
                if now < LOWEST_STATE:
                    left -= 1
                    if left < 0:
                        refuse_damaged(tile, f"{len(words)} words", "the coder asks for more")
                    now = now << 16 | words[left]
                state[lane] = now
                vector.append(symbol)
    if left:
        refuse_damaged(tile, "every word is used", f"{left} of {len(words)} are left")
    if set(state) != {LOWEST_STATE}:
        refuse_damaged(tile, f"every lane ends at {LOWEST_STATE}", f"states up to {max(state)}")
    return fields


def doubled(fields: torch.Tensor) -> torch.Tensor:
    """Twice the eight numbers of each vector, so they are whole (S-FMT-52). ``MOST`` keeps them far inside INT32."""
    h, z, m = fields[:, :1], fields[:, 1:VECTOR], fields[:, VECTOR:]
    last = 2 * m + z.sum(1, keepdim=True) % 2
    return 2 * torch.cat((z, last), dim=1) + h


class Slab:
    """One slab: its tables, and the rows that are asked for."""

    def __init__(self, read: Callable[[int, int], bytes], size: int, name: str = "ep_slab") -> None:
        self.read, self.size, self.name = read, size, name
        front = read(0, min(size, FRONT))
        length = int.from_bytes(front[:8], "little")
        if not 2 <= length <= size - 8:
            refuse_damaged(name, "a preamble inside the slab", f"a length of {length} in {size} bytes")
        if 8 + length > len(front):
            front = read(0, 8 + length)
        said = json_entries(front[8:8 + length], name)
        try:
            shapes = dict(zip(said["buffer_names"], said["buffer_shapes"], strict=True))
            types = dict(zip(said["buffer_names"], said["buffer_dtypes"], strict=True))
            self.method, self.dtype = said["compress_method"], said["dtype"]
            self.rows, self.columns = said["shape"]
        except (ValueError, KeyError, TypeError) as error:
            refuse_damaged(name, "a JSON preamble with the seven buffers", str(error))
        if self.method != METHOD:
            refuse_unknown(name, [CARD.name], named=f"entropack {self.method}")
        wanted = {key: str(kind).removeprefix("torch.") for key, kind in BUFFERS.items()}
        if said["buffer_names"] != list(BUFFERS) or types != wanted or self.dtype != "bfloat16":
            refuse_damaged(name, f"the buffers {wanted} for bfloat16", f"{types} for {self.dtype}")
        sizes = [*(size if isinstance(size, list) else [] for size in shapes.values()), [self.rows, self.columns]]
        if ([len(size) for size in sizes] != [1, 1, 2, 2, 1, 1, 1, 2] or shapes["layout"] != [3]
                or any(type(number) is not int or number < 0 for size in sizes for number in size)
                or not self.rows or not self.columns):
            refuse_damaged(name, "a shape of whole numbers for each buffer and the slab", f"{sizes}")
        self.places: dict[str, tuple[int, list[int]]] = {}
        at = 8 + length
        for key, shape in shapes.items():
            at = math.ceil(at / 16) * 16
            self.places[key] = (at, shape)
            at += math.prod(shape) * BUFFERS[key].itemsize
        if not 0 <= size - at < 16:
            refuse_damaged(name, f"buffers that fill {size} bytes", f"they end at {at}")
        self._tables()

    def _buffer(self, key: str, first: int = 0, end: int | None = None) -> torch.Tensor:
        """Items ``first`` to ``end`` of a buffer, counted along its first axis."""
        at, shape = self.places[key]
        end = shape[0] if end is None else end
        step = math.prod(shape[1:]) * BUFFERS[key].itemsize
        if not 0 <= first <= end <= shape[0]:
            refuse_damaged(self.name, f"places inside {key} {shape}", f"{first} to {end}")
        if first == end:
            return torch.empty(0, *shape[1:], dtype=BUFFERS[key])
        raw = self.read(at + first * step, at + end * step)
        return torch.frombuffer(bytearray(raw), dtype=BUFFERS[key]).reshape(end - first, *shape[1:])

    def _tables(self) -> None:
        columns, self.bits, tile_size = (int(x) for x in self._buffer("layout"))
        self.vectors = self.rows * self.columns // VECTOR
        self.tile = max(LANES, tile_size // (1 + VECTOR))
        tiles = math.ceil(self.vectors / self.tile)
        shapes = {key: shape for key, (_, shape) in self.places.items()}
        if (columns != self.columns or self.columns % VECTOR or not 1 <= self.bits <= 15 or tile_size < 1
                or shapes["offsets"] != [tiles + 1] or shapes["states"] != [tiles, LANES]
                or shapes["stream_meta"] != [STREAMS, 4] or shapes["scales"] != [self.rows]):
            refuse_damaged(self.name, f"buffers for [{self.rows}, {self.columns}] in {tiles} tiles",
                           f"{shapes} with layout {columns}, {self.bits}, {tile_size}")
        self.offsets = [int(x) for x in self._buffer("offsets")]
        if self.offsets[0] != 0 or self.offsets[-1] != shapes["payload"][0] or self.offsets != sorted(self.offsets):
            refuse_damaged(self.name, "tile offsets that rise from 0 to the end of the payload", "others")
        counts = [int(x) for x in self._buffer("freq_tables")]
        self.streams: list[Stream] = []
        place = 0
        for length, smallest, start, symbols in self._buffer("stream_meta").tolist():
            stream = Stream(length, smallest, tuple(counts[start:start + symbols]))
            if start != place or len(stream.counts) != symbols or sum(stream.counts) != 1 << self.bits:
                refuse_damaged(self.name, f"frequencies that add up to {1 << self.bits} in each stream",
                               f"{sum(stream.counts)} in stream {len(self.streams)}")
            self.streams.append(stream)
            place += symbols
        pairs = {self.streams[1 + 2 * d].length + self.streams[2 + 2 * d].length for d in range(VECTOR)}
        if (place != len(counts) or pairs != {self.vectors} or self.streams[0].length != self.vectors
                or len({stream.length for stream in self.streams[1::2]}) != 1
                or min(stream.length for stream in self.streams) < 0
                or self.streams[0].smallest < 0 or self.streams[0].limits()[1] > 1):
            refuse_damaged(self.name, f"streams for {self.vectors} vectors", f"{[s.length for s in self.streams]}")
        if self.largest_doubled() > MOST:
            refuse_damaged(self.name, f"symbols that make doubled numbers up to {MOST}", f"{self.largest_doubled()}")

    def symbols(self) -> tuple[int, int]:
        """Smallest and largest symbol in the tables of the eight fields."""
        ends = [stream.limits() for stream in self.streams[1:]]
        return min(low for low, _ in ends), max(high for _, high in ends)

    def largest_doubled(self) -> int:
        """Largest size of a doubled number that the tables allow. Up to 127 it fits INT8."""
        most = 0
        for place, stream in enumerate(self.streams[1:]):
            field, h = divmod(place, 2)
            low, high = stream.limits()
            if field == VECTOR - 1:  # z7 = 2 m, or 2 m + 1
                low, high = 2 * low, 2 * high + 1
            most = max(most, abs(2 * low + h), abs(2 * high + h))
        return most

    def fields(self, first: int, end: int) -> torch.Tensor:
        """The nine fields of vectors ``first`` to ``end``, as INT32 [vectors, 9]."""
        tiles = range(first // self.tile, math.ceil(end / self.tile))
        words = self._buffer("payload", self.offsets[tiles[0]], self.offsets[tiles[-1] + 1]).tolist()
        states = self._buffer("states", tiles[0], tiles[-1] + 1).tolist()
        ranges = [stream.ranges() for stream in self.streams]
        begin, out = self.offsets[tiles[0]], []
        for number, tile in enumerate(tiles):
            own = words[self.offsets[tile] - begin:self.offsets[tile + 1] - begin]
            vectors = min(self.tile, self.vectors - tile * self.tile)
            out += decode_tile(own, states[number], vectors, ranges, self.bits, f"{self.name} tile {tile}")
        skip = first - tiles[0] * self.tile
        return torch.tensor(out[skip:skip + end - first], dtype=torch.int32)

    def decode(self, first: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Doubled numbers INT32 [rows, IN] and scales FP32 [rows] of rows ``first`` to ``end``."""
        if not 0 <= first < end <= self.rows:
            refuse_damaged(self.name, f"the rows that are asked for, among the {self.rows} of the slab", f"{first} to {end}")
        a_row = self.columns // VECTOR
        scales = self._buffer("scales", first, end)
        if not bool(torch.isfinite(scales).all()):
            refuse_damaged(self.name, "finite row scales", "others")
        return doubled(self.fields(first * a_row, end * a_row)).reshape(end - first, self.columns), scales

    def landing(self, out: int, experts: Sequence[int]) -> Landing:
        """Some experts of ``out`` rows each, as INT8 if the tables allow it, else as BF16.

        A weight that BF16 cannot hold is refused and never limited to the largest one.
        """
        read = [self.decode(expert * out, (expert + 1) * out) for expert in experts]
        twice, scale = (torch.stack(part) for part in zip(*read, strict=True))
        if self.largest_doubled() <= 127:
            return Landing(Form.INT8_ROW, twice.to(torch.int8), scale[:, :, None] / 2)
        weight = to_bf16(twice.to(torch.float32) / 2 * scale[:, :, None], self.name)
        return Landing(Form.BF16_ROW, weight, torch.ones(*scale.shape, 1))


@lru_cache(maxsize=4)
def _meta(text: str, file: str) -> Mapping[str, Any]:
    return json_entries(text, "entropack_meta", file)


def matches(stored: Stored) -> bool:
    """Slabs as tensors, and an entry in the file's metadata that fits them."""
    numbers = [SLAB_NAME.fullmatch(name) for name in stored.parts]
    if not any(numbers):
        return False

    def refuse(expected: str, found: str) -> NoReturn:
        refuse_damaged(stored.name, expected, found, file=stored.file)

    meta = _meta(stored.metadata.get("entropack_meta", "{}"), stored.file)
    entries = [meta[name] for name in (stored.name, f"{stored.name}.weight") if name in meta]
    if len(entries) != 1 or not isinstance(entries[0], dict):
        refuse("one entry in the metadata entropack_meta", f"{len(entries)}")
    entry = entries[0]
    if entry.get("kind") not in KINDS:
        return False
    chunks, shape, place = entry.get("chunks"), entry.get("orig_shape"), 0
    if not isinstance(chunks, list) or not chunks or not all(isinstance(chunk, dict) for chunk in chunks):
        refuse("a list of chunks", f"{chunks!r}")
    if not isinstance(shape, list) or len(shape) not in (2, 3) or not all(is_whole(size) for size in shape):
        refuse("orig_shape as two or three whole numbers", f"{shape!r}")
    parts = dict(sorted((int(number[1]), part) for number, part
                        in zip(numbers, stored.parts.values(), strict=True) if number))
    if not all(numbers) or len(numbers) != len(chunks) or list(parts) != list(range(len(chunks))):
        refuse(f"slabs 0 to {len(chunks) - 1} and nothing else", f"{sorted(stored.parts)[:4]} and so on")
    for number, chunk in enumerate(chunks):
        if parts[number].dtype != "U8" or not same([chunk.get("bytes")], parts[number].shape):
            refuse(f"slab {number} as U8 [{chunk.get('bytes')}]", f"{parts[number]}")
        span = chunk.get("experts", [0, 1])
        if not isinstance(span, list) or len(span) != 2 or not is_whole(span[0], 0) or not is_whole(span[1], span[0] + 1):
            refuse(f"the experts of slab {number} as first and end", f"{span!r}")
        first, end = span
        rows = [(end - first) * shape[1], shape[2]] if len(shape) == 3 else shape
        if first != place or not same(chunk.get("shape"), rows) or chunk.get("dtype") != "bfloat16":
            refuse(f"slab {number} to go on at expert {place} with shape {rows}", f"{first} and {chunk.get('shape')}")
        place = end
    if stored.marker is not None:
        refuse("no marker, because this format has none", f"{stored.marker!r}")
    if place != (shape[0] if len(shape) == 3 else 1):
        refuse(f"slabs for the whole shape {shape}", f"{place} experts")
    return True


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """Experts of one slab. ``experts`` counts from the first expert of that slab."""
    stored = as_stored(planes)
    only_parts(stored, ("ep_slab", "orig_shape"), marked=False)
    if len(need(stored, "ep_slab", ("U8",)).shape) != 1:
        refuse_damaged("ep_slab", "one row of bytes", f"{list(stored.parts['ep_slab'].shape)}")
    need(stored, "orig_shape", ("I64",), (3,))
    raw = bytes(planes["ep_slab"].numpy().tobytes())
    count, out, columns = planes["orig_shape"].tolist()
    if min(count, out, columns) < 1:
        refuse_damaged("orig_shape", "three numbers from 1 up", f"{[count, out, columns]}")
    check_experts(experts, count)
    slab = Slab(lambda first, end: raw[first:end], len(raw))
    if (slab.rows, slab.columns) != (count * out, columns):
        refuse_damaged("ep_slab", f"shape {[count * out, columns]}", f"{[slab.rows, slab.columns]}")
    return slab.landing(out, experts)


READERS = (Reader(CARD, matches, slow),)
