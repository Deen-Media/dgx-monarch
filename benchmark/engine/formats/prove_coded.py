#!/usr/bin/env python3
"""Prove the two coded families on the sample experts: EntroPack and EXL3.

    prove_coded.py KEY [KEY ..]       Q10d-1.7 .. Q10d-3.4 Q10e-1.8 .. Q10e-3.4 Q10g Q10h Q18 Q28 Q29

EntroPack readings differ in a part of the weights or only in their scales, so
their errors are never twice each other. ``judge.pull`` decides there. Some
sets also sort their experts and store no table: the router rows of the same
file, compared bit by bit with the original, tell which row is which expert.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from unittest import mock

import torch

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import samples  # noqa: E402
from fetch import Store  # noqa: E402
from report import Report, band_for, close_rivals  # noqa: E402

from dgx_monarch.engine.formats import entropack, exl3, registry  # noqa: E402
from dgx_monarch.engine.formats.cards import Form  # noqa: E402
from dgx_monarch.engine.formats.reader import Landing, Stored  # noqa: E402
from dgx_monarch.engine.formats.refusals import FormatRefusalError  # noqa: E402

PARTS = {"gate_up": ("gate", "up"), "down": ("down",), "dense": ("dense",)}
# Where the order of a whole head was fetched. The other sorted sets are checked against it row by row.
ORDER_FROM = "Q10e-3"
DENSE_ROWS = 768


def original_of(store: Store, layer: int, expert: int, bank: str) -> torch.Tensor:
    """The original of a bank, gate rows first, or the first rows of the dense matrix."""
    if bank == "dense":
        return samples.original_dense(store)[:DENSE_ROWS]
    parts = samples.original(store, layer, expert)
    return torch.cat([parts[name] for name in PARTS[bank]])


# EntroPack

def folder(store: Store, key: str) -> str:
    """The folder of a set that is cut by layer."""
    return f"{store.card(key).part}_sharded"


def row_of(store: Store, key: str, layer: int, expert: int) -> int:
    """The row of an expert, found by its router row."""
    if "sorted" not in store.card(key).expert_order:
        return expert
    file, name = samples.original_file(layer), f"block.layers.{layer}.mlp.moe_mlp.router.weight"
    first = expert // samples.PER_HEAD * samples.PER_HEAD
    head = (first, first + samples.PER_HEAD)
    right = store.tensor("ORIG", file, name, head)[expert - first]
    rows = store.tensor(ORDER_FROM, f"{folder(store, ORDER_FROM)}/{file}", name, head)
    found = (rows == right).all(1).nonzero()[:, 0].tolist()
    if len(found) != 1:
        raise ValueError(f"expert {expert} of layer {layer} has {len(found)} router rows in {ORDER_FROM}")
    row = first + int(found[0])
    if not torch.equal(store.tensor(key, f"{folder(store, key)}/{file}", name, row)[0], right):
        raise ValueError(f"{key} does not sort its experts as {ORDER_FROM} does")
    return row


def lattice_rivals(fields: torch.Tensor, scales: torch.Tensor, rule: Landing, parts: int) -> dict[str, Landing]:
    """Other readings of the same nine fields, made here in FP32.

    ``rule`` is what the reader returned. Its weights must be the ones that the
    fields give here, rounded as the reader rounds them, or the rivals would
    start from other numbers.
    """
    half, z, m = fields[:, :1], fields[:, 1:8], fields[:, 8:]
    odd = z.sum(1, keepdim=True) % 2

    def read(last: torch.Tensor, half: torch.Tensor) -> Landing:
        twice = (2 * torch.cat((z, last), 1) + half).reshape(1, len(scales), -1)
        return Landing(Form.BF16_ROW, twice.to(torch.float32), scales[None, :, None] / 2)
    base = read(2 * m + odd, half)
    own = base.weight() if rule.form is Form.INT8_ROW else base.bf16().to(torch.float32)
    if not torch.equal(rule.weight(), own):
        raise ValueError("the rivals start from other numbers than the reader")
    across = base.numbers.unflatten(2, (8, -1)).transpose(2, 3).flatten(2)
    return {"parity left out": read(2 * m, half), "parity turned round": read(2 * m + 1 - odd, half),
            "half left out": read(2 * m + odd, 0 * half), "half taken off": read(2 * m + odd, -half),
            "m not doubled": read(m, half), "eighth number first": replace(base, numbers=base.numbers.unflatten(
                2, (-1, 8)).roll(1, -1).flatten(2)), "columns of a vector apart": replace(base, numbers=across),
            "numbers one higher": replace(base, numbers=base.numbers + 2), **close_rivals(base, parts)}


def other_lane_order(slab: entropack.Slab, tile: int) -> bool:
    """True if the coder breaks when the lowest lane takes its word first."""
    words = slab._buffer("payload", slab.offsets[tile], slab.offsets[tile + 1]).tolist()
    states = slab._buffer("states", tile, tile + 1)[0].tolist()
    vectors = min(slab.tile, slab.vectors - tile * slab.tile)

    def upward(*place: int) -> range:
        # The reader counts downward for its lanes only.
        return range(*place)[::-1] if len(place) == 3 else range(*place)
    try:
        with mock.patch.object(entropack, "range", upward, create=True):
            entropack.decode_tile(words, states, vectors, [s.ranges() for s in slab.streams], slab.bits)
    except FormatRefusalError:
        return True
    return False


def prove_entropack(store: Store, key: str) -> bool:
    """Six experts and the first rows of a dense matrix."""
    most, landed = dict[str, tuple[int, int]](), dict[str, int]()
    report, broken, tried = Report(key), 0, 0
    for layer in samples.LAYERS:
        file = f"{folder(store, key)}/{samples.original_file(layer)}"
        header = store.header(key, file)
        meta = json.loads(header.metadata["entropack_meta"])
        jobs = [(expert, bank) for expert in samples.EXPERTS for bank in ("gate_up", "down")]
        for expert, bank in [*jobs, *([(0, "dense")] if layer == 2 else [])]:
            name = f"{samples.DENSE}.weight" if bank == "dense" else samples.bank(layer, bank)
            if registry.identify(Stored.collect(name, header.tensors, metadata=header.metadata, file=file),
                                 unproven=True).card.name != "entropack":
                raise ValueError(f"{name} went to another reader")
            chunks, number, first, rows = meta[name]["chunks"], 0, 0, DENSE_ROWS
            if bank != "dense":
                row, rows = row_of(store, key, layer, expert), meta[name]["orig_shape"][1]
                number = next(n for n, c in enumerate(chunks) if c["experts"][0] <= row < c["experts"][1])
                first = (row - chunks[number]["experts"][0]) * rows
            entry = header.tensors[f"{name}.ep_slab_{number:03d}"]

            def read(a: int, b: int, file: str = file, start: int = entry.start, what: str = name) -> bytes:
                return store.piece(key, file, start + a, start + b, what)
            slab = entropack.Slab(read, entry.end - entry.start, f"{name} slab {number}")
            vectors = slab.columns // entropack.VECTOR
            fields = slab.fields(first * vectors, (first + rows) * vectors)
            rule, parts = slab.landing(rows, [first // rows]), PARTS[bank]
            readings = {"rule": rule, **lattice_rivals(fields, slab._buffer("scales", first, first + rows), rule, len(parts))}
            tile = first * vectors // slab.tile
            broken, tried = broken + other_lane_order(slab, tile), tried + 1
            weight = {reading: landing.weight()[0] for reading, landing in readings.items()}
            bits = chunks[number]["actual_bpp"]
            for n, part in enumerate(parts):
                report.add(f"layer {layer:2} expert {expert:4} {bits:.2f} bit", part, band_for(bits), weight,
                           original_of(store, layer, expert, bank), rule,
                           lambda w, n=n, count=len(parts): w.chunk(count)[n])
            allowed, seen = most.get(bank, (0, 0))
            landed[rule.form.value] = landed.get(rule.form.value, 0) + 1
            most[bank] = (max(allowed, slab.largest_doubled()), max(seen, int(entropack.doubled(fields).abs().max())))
    print(f"{key}: lowest lane first breaks the coder in {broken} of {tried} tiles. Largest doubled number, allowed "
          f"by the tables and seen: {most}. Landings of the reader by form: {landed}")
    return report.end() and broken == tried


# EXL3

def first_bit_at_weight(trellis: torch.Tensor) -> torch.Tensor:
    """Windows that start at the bits of their weight instead of ending there."""
    bits = trellis.shape[-1] // exl3.SIDE
    words = trellis.to(torch.int64) & 0xFFFF
    numbers = words[..., 0::2] + (words[..., 1::2] << 16)
    x = torch.arange(exl3.TILE * bits)
    circle = numbers[..., x // 32] >> (31 - x % 32) & 1
    out = torch.zeros(*trellis.shape[:-1], exl3.TILE, dtype=torch.int64)
    for step in range(16):
        out += circle[..., (torch.arange(exl3.TILE) * bits + step) % len(x)] << 15 - step
    return out


def exl3_readings(planes: dict[str, torch.Tensor]) -> dict[str, Landing]:
    """The rule, and readings with one thing changed."""
    plain = exl3.slow(planes, [0])
    windows, place = exl3.windows, exl3.place
    formula = {k: v for k, v in planes.items() if k != "mcg"}
    if "mcg" not in planes:
        formula["mcg"] = torch.tensor(exl3.MCG - exl3.WORD, dtype=torch.int32)
    swapped = {**planes, "trellis": planes["trellis"].unflatten(-1, (-1, 2)).flip(-1).flatten(-2)}

    def patched(name: str, other: Callable[..., object]) -> Landing:
        with mock.patch.object(exl3, name, other):
            return exl3.slow(planes, [0])
    starts = first_bit_at_weight(planes["trellis"])
    into, out = plain.input_factor, plain.output_factor
    if into is None or out is None:
        raise ValueError("the reader gave no scale vectors")
    return {
        "rule": plain,
        "other formula": exl3.slow(formula, [0]),
        "halves of a word swapped": exl3.slow(swapped, [0]),
        "window one weight later": patched("windows", lambda raw: windows(raw).roll(-1, -1)),
        "window starts at its weight": patched("windows", lambda _: starts),
        "tile turned round": patched("place", lambda weight: place(weight)[::-1]),
        "tile in row order": patched("place", lambda weight: divmod(weight, exl3.SIDE)),
        "no turn": replace(plain, turn_in=None, turn_out=None),
        "no turn over outputs": replace(plain, turn_out=None),
        "suh before the turn": replace(plain, numbers=plain.numbers * into[:, None, :], input_factor=None),
        "svh before the turn": replace(plain, numbers=plain.numbers * out[:, :, None], output_factor=None),
        "suh of the next input": replace(plain, input_factor=into.roll(-1, 1)),
        "svh of the next output": replace(plain, output_factor=out.roll(-1, 1)),
    }


def prove_exl3(store: Store, key: str) -> bool:
    """Six experts. Two sets hold the experts of a layer in two or four files of whole heads."""
    report, cut = Report(key), {"Q28": 1024, "Q29": 2048}.get(key)
    for layer in samples.LAYERS:
        for expert in samples.EXPERTS:
            for bank in ("gate_up", "down"):
                file, name, row = samples.original_file(layer), samples.bank(layer, bank), expert
                if cut:
                    file, name, row = f"moe_layer_{layer:02d}_rank{expert // cut}.safetensors", f"W_{bank}", expert % cut
                header = store.header(key, file)
                stored = Stored.collect(name, header.tensors, metadata=header.metadata, file=file)
                if registry.identify(stored, unproven=True).card.name != "exl3":
                    raise ValueError(f"{name} went to another reader")
                planes = {part: store.tensor(key, file, f"{name}.{part}", row) for part in ("trellis", "suh", "svh")}
                if "mcg" in stored.parts:
                    planes["mcg"] = store.tensor(key, file, f"{name}.mcg")
                bits = planes["trellis"].shape[-1] // exl3.SIDE
                readings = exl3_readings(planes)
                weight = {reading: landing.weight()[0] for reading, landing in readings.items()}
                for n, part in enumerate(PARTS[bank]):
                    report.add(f"layer {layer:2} expert {expert:4}", f"{part} {bits} bit", band_for(bits), weight,
                               original_of(store, layer, expert, bank), readings["rule"],
                               lambda w, n=n, count=len(PARTS[bank]): w.chunk(count)[n])
    return report.end()


def main() -> int:
    """Prove the sets that are named, and say what it cost."""
    store = Store()
    before, good = store.ledger.total(), True
    for key in sys.argv[1:]:
        good &= (prove_exl3 if store.card(key).experts == "exl3" else prove_entropack)(store, key)
    print(f"all users since this start {(store.ledger.total() - before) / 1e6:.2f} MB")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
