"""EntroPack on made up data: a small writer, hand worked numbers, partial reads, refusals."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
import torch

from dgx_monarch.engine.formats import entropack, registry
from dgx_monarch.engine.formats.cards import Form
from dgx_monarch.engine.formats.entropack import LANES, LOWEST_STATE, Slab, decode_tile, doubled
from dgx_monarch.engine.formats.reader import Part, Stored
from dgx_monarch.engine.formats.refusals import FormatRefusalError

BITS = 10


def table(symbols: list[int]) -> tuple[int, list[int]]:
    """Smallest symbol, and a count of at least 1 for each symbol up to the largest."""
    low, high = (min(symbols), max(symbols)) if symbols else (0, 0)
    counts = [1 + symbols.count(s) * ((1 << BITS) - (high - low + 1)) // max(1, len(symbols))
              for s in range(low, high + 1)]
    counts[counts.index(max(counts))] += (1 << BITS) - sum(counts)
    return low, counts


def encode(fields: list[list[int]], tables: list[tuple[int, list[int]]]) -> tuple[list[int], list[int]]:
    """The rule of the decoder run backwards: words and start states of one tile."""
    state, words = [LOWEST_STATE] * LANES, []
    for first in range(0, len(fields), LANES):
        group = fields[first:first + LANES]
        for step in reversed(range(9)):
            for lane, vector in enumerate(group):
                low, counts = tables[0 if step == 0 else 2 * step - 1 + vector[0]]
                place = vector[step] - low
                count, start = counts[place], sum(counts[:place])
                if state[lane] >= count << (31 - BITS):
                    words.append(state[lane] & 0xFFFF)
                    state[lane] >>= 16
                state[lane] = (state[lane] // count << BITS) + start + state[lane] % count
    return words, state


def write(fields: list[list[int]], columns: int, tile: int, scales: torch.Tensor, **change: Any) -> bytes:
    """One slab, as S-FMT-49 describes it."""
    streams = [[v[0] for v in fields]] + [[v[1 + d] for v in fields if v[0] == h] for d in range(8) for h in (0, 1)]
    tables = [table(s) for s in streams]
    words, offsets, states, step = [], [0], [], max(32, tile // 9)
    for first in range(0, len(fields), step):
        more, state = encode(fields[first:first + step], tables)
        words += more
        offsets.append(len(words))
        states.append(state)
    meta: list[list[int]] = []
    counts: list[int] = []
    for stream, (low, own) in zip(streams, tables, strict=True):
        meta.append([len(stream), low, len(counts), len(own)])
        counts += own
    buffers = {"payload": words, "offsets": offsets, "states": states, "stream_meta": meta, "freq_tables": counts,
               "scales": scales.tolist(), "layout": [columns, BITS, tile]}
    tensors = {k: torch.tensor(v, dtype=entropack.BUFFERS[k]) for k, v in {**buffers, **change}.items()}
    said = {"buffer_names": list(tensors), "buffer_shapes": [list(t.shape) for t in tensors.values()],
            "buffer_dtypes": [str(t.dtype).removeprefix("torch.") for t in tensors.values()],
            "compress_method": change.get("method", "lattice_rans"), "dtype": "bfloat16",
            "shape": [len(scales), columns]}
    text = json.dumps(said).encode()
    out = len(text).to_bytes(8, "little") + text
    for tensor in tensors.values():
        out += bytes(-len(out) % 16) + tensor.numpy().tobytes()
    return out + bytes(-len(out) % 16)


def made(rows: int, columns: int, spread: float = 3.0) -> tuple[list[list[int]], torch.Tensor]:
    """Fields of random vectors and a scale for each row."""
    generator = torch.Generator().manual_seed(rows)
    count = rows * columns // 8
    z = (torch.randn(count, 8, generator=generator) * spread).round().int()
    h = torch.randint(0, 2, (count, 1), generator=generator)
    return torch.cat((h, z), 1).tolist(), torch.rand(rows, generator=generator) + 0.5


def reader_of(raw: bytes) -> Slab:
    return Slab(lambda first, end: raw[first:end], len(raw))


def test_golden_points_of_the_lattice() -> None:
    fields = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0, 1], [0, 1, 1, 0, 0, 0, 0, 0, -1], [1, -1, 0, 0, 0, 0, 0, 0, -1]])
    assert (doubled(fields) / 2).tolist() == [
        [1.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 3.5], [1, 1, 0, 0, 0, 0, 0, -2], [-0.5, *[0.5] * 6, -0.5]]


def test_one_step_of_the_coder_by_hand() -> None:
    """One vector, 2 bits. Lane 0 starts at 32768 x 4 + 1 and only ``h`` has two symbols.

    Slot 1 lies in the range of h = 1, which starts at 1 and has 3 places. The
    state becomes 3 x 32768 + 1 - 1 = 98304. Each other field has one symbol
    that fills the whole range, so the state stays. 98304 is not the end state.
    """
    ranges = [entropack.Stream(1, 0, (1, 3)).ranges()] + [entropack.Stream(1, 5 + n, (4,)).ranges() for n in range(16)]
    with pytest.raises(FormatRefusalError, match="98304"):
        decode_tile([], [131073] + [32768] * 31, 1, ranges, 2)
    # 43691 = 4 x 10922 + 3: state 3 x 10922 + 3 - 1 = 32768, no word needed. Streams 2, 4, .. 16 are read.
    assert decode_tile([], [43691] + [32768] * 31, 1, ranges, 2) == [[1, 6, 8, 10, 12, 14, 16, 18, 20]]
    # 32769 = 4 x 8192 + 1: state 24576 is too small, so the one word comes in: 24576 x 65536 + 7.
    with pytest.raises(FormatRefusalError, match=str(24576 * 65536 + 7)):
        decode_tile([7], [32769] + [32768] * 31, 1, ranges, 2)


@pytest.mark.parametrize("tile", [100, 1000, 100000])
def test_rows_come_back_from_any_tile(tile: int) -> None:
    fields, scales = made(12, 64)
    slab = reader_of(write(fields, 64, tile, scales))
    whole = doubled(torch.tensor(fields)).reshape(12, 64)
    for first, end in ((0, 12), (3, 4), (5, 11)):
        twice, scale = slab.decode(first, end)
        assert torch.equal(twice, whole[first:end]) and torch.equal(scale, scales[first:end])


def test_only_the_needed_bytes_are_read() -> None:
    fields, scales = made(64, 64)
    raw = write(fields, 64, 288, scales)
    asked: list[int] = []

    def read(first: int, end: int) -> bytes:
        asked.append(end - first)
        return raw[first:end]

    slab = Slab(read, len(raw))
    asked.clear()
    slab.decode(8, 9)
    assert sum(asked) < len(raw) / 20


def test_landing_is_int8_when_the_table_allows_it() -> None:
    fields, scales = made(4, 64)
    raw = torch.frombuffer(bytearray(write(fields, 64, 288, scales)), dtype=torch.uint8)
    planes = {"ep_slab": raw, "orig_shape": torch.tensor([2, 2, 64])}
    landing = entropack.slow(planes, [1])
    whole = doubled(torch.tensor(fields)).reshape(4, 64).float() / 2 * scales[:, None]
    assert landing.form is Form.INT8_ROW and torch.equal(landing.weight()[0], whole[2:])
    with pytest.raises(FormatRefusalError, match="shape"):
        entropack.slow({**planes, "orig_shape": torch.tensor([2, 4, 64])}, [0])


def test_landing_is_bf16_when_a_doubled_number_is_too_large() -> None:
    fields, scales = made(4, 64, spread=40)
    slab = reader_of(write(fields, 64, 288, scales))
    assert slab.largest_doubled() > 127
    landing = slab.landing(2, [0, 1])
    whole = doubled(torch.tensor(fields)).reshape(2, 2, 64).float() / 2 * scales.reshape(2, 2, 1)
    assert landing.form is Form.BF16_ROW and torch.equal(landing.bf16(), whole.to(torch.bfloat16))


def test_limits_come_from_the_tables() -> None:
    fields = [[0, -5, 0, 0, 0, 0, 0, 0, 4], [1, 7, 0, 0, 0, 0, 0, 0, -3]] * 16
    slab = reader_of(write(fields, 64, 288, torch.ones(4)))
    assert slab.symbols() == (-5, 7)
    assert slab.largest_doubled() == 2 * (2 * 4 + 1)  # the parity may add one to twice m


def test_damaged_slabs_are_refused() -> None:
    fields, scales = made(4, 64)
    good = write(fields, 64, 288, scales)
    place = reader_of(good).places["payload"][0]
    for raw, word in (
        (good[:place] + b"\x01\x02" + good[place + 2:], "ends at|words"),
        (good[:-32], "buffers that fill"),
        (write(fields, 64, 288, scales, layout=[64, 9, 288]), "add up to 512"),
        (write(fields, 64, 288, scales, layout=[32, 10, 288]), "layout"),
        (write(fields, 64, 288, scales * math.nan), "finite"),
        (good[:8] + b"[" + good[9:], "JSON"),
    ):
        with pytest.raises(FormatRefusalError, match=word):
            reader_of(raw).decode(0, 4)
    with pytest.raises(FormatRefusalError) as caught:
        reader_of(good.replace(b"lattice_rans", b"lattice_rons"))
    assert caught.value.code == "unknown_weight_format"


@pytest.mark.parametrize("change", [
    {"shape": [4, "64"]}, {"shape": [0, 64]}, {"shape": [-4, 64]}, {"layout": [2]}, {"payload": ["x"]},
    {"states": [32]}, {"payload": 7}, {"stream_meta": [17, 4.0]},
])
def test_a_preamble_with_impossible_sizes_is_refused(change: dict[str, Any]) -> None:
    """Sizes come from the file, so each is checked before anything is read by it."""
    good = write(*made(4, 64)[:1], 64, 288, made(4, 64)[1])
    length = int.from_bytes(good[:8], "little")
    said = json.loads(good[8:8 + length])
    for key, size in change.items():
        if key == "shape":
            said["shape"] = size
        else:
            said["buffer_shapes"][said["buffer_names"].index(key)] = size
    text = json.dumps(said).encode()
    with pytest.raises(FormatRefusalError) as caught:
        reader_of(len(text).to_bytes(8, "little") + text + good[8 + length:])
    assert caught.value.code == "damaged_weight_file" and "whole numbers" in str(caught.value)


def bank(**change: Any) -> Stored:
    chunks = [{"shape": [128, 64], "dtype": "bfloat16", "bytes": 500 + n, "experts": [2 * n, 2 * n + 2]}
              for n in range(3)]
    entry = {"kind": "moe_entropack", "orig_shape": [6, 64, 64], "chunks": chunks, **change}
    parts = {f"ep_slab_{n:03d}": Part("U8", (500 + n,)) for n in range(3)}
    return Stored("moe.W_down", parts, metadata={"entropack_meta": json.dumps({"moe.W_down": entry})}, file="a")


def test_matches_a_bank_and_a_dense_matrix() -> None:
    assert registry.identify(bank()).card is entropack.CARD
    chunk = {"shape": [128, 64], "dtype": "bfloat16", "bytes": 500}
    entry = {"kind": "linear_entropack", "orig_shape": [128, 64], "chunks": [chunk]}
    for name, part in (("a.proj", "weight.ep_slab_000"), ("a.proj.weight", "ep_slab_000")):
        meta = {"entropack_meta": json.dumps({"a.proj.weight": entry})}
        assert entropack.matches(Stored(name, {part: Part("U8", (500,))}, metadata=meta))
    assert not entropack.matches(Stored("x", {"weight": Part("BF16", (2, 2))}))
    assert not entropack.matches(bank(kind="new_kind"))


def test_matches_refuses_what_the_metadata_contradicts() -> None:
    good = bank()
    chunks = json.loads(good.metadata["entropack_meta"])["moe.W_down"]["chunks"]
    for bad in (Stored(good.name, good.parts), bank(orig_shape=[8, 64, 64]), bank(orig_shape=[6, 32, 64]),
                bank(chunks=chunks[:2]), bank(chunks=[chunks[0], chunks[2], chunks[1]]),
                Stored(good.name, {**good.parts, "weight": Part("U8", (4,))}, metadata=good.metadata)):
        with pytest.raises(FormatRefusalError) as caught:
            entropack.matches(bad)
        assert caught.value.code == "damaged_weight_file"
