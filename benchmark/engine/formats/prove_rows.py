#!/usr/bin/env python3
"""Prove the trellis that runs along a whole row, 2 and 1.5 bits, in every set that uses it.

    prove_rows.py KEY [KEY ..]        Q10b Q10c Q30 Q30-first Q33 Q33-first M3 Q32

No public document gives the bit order, so each open choice is a rival: which
end of a byte comes first, where a new symbol enters the window, and what
happens at a group of 64 and at the start of a row. Readings that differ only
at such an edge are equal nearly everywhere. ``report.Report`` compares them
where it counts, since ``judge.pull`` looks only at the weights that differ.

Three sets hold fewer experts than the original. Their router rows, compared
bit by bit, tell which. Two of them and Q32 are copies of other sets, and for
those the stored bytes are compared as well.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from functools import cache, partial
from pathlib import Path

import torch

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import samples  # noqa: E402
from fetch import DTYPES, Store, runs  # noqa: E402
from report import Report, band_for, close_rivals  # noqa: E402

from dgx_monarch.engine.formats import qtip_rows, registry  # noqa: E402
from dgx_monarch.engine.formats.number_types import e4m3  # noqa: E402
from dgx_monarch.engine.formats.packing import marker_of  # noqa: E402
from dgx_monarch.engine.formats.reader import Landing, Planes, Stored  # noqa: E402

PARTS = {"gate_up": ("gate", "up"), "down": ("down",)}
FOLDER = {"Q10b": "qtip_2bit_sharded/", "Q10c": "qtip_15_mix_sharded/", "Q33": "diffusion_models/magi2_lite25/",
          "Q33-first": "diffusion_models/magi2_lite25/", "M3": "diffusion_models/qtip_2bit_prune25/",
          "Q30": "", "Q30-first": ""}
COPY_OF = {"M3": "Q10b", "Q33": "Q10c", "Q33-first": "Q10c", "Q32": "Q10b"}
# One file of Q32, cut into parts of this size. The header is in the first one.
CUT_FILE, CUT = "qtip-2/magi2_qtip_2bit_layers5-34.safetensors.part-{:02d}", 14_999_879_680
# Steps from one edge to the next, where a reading might start again.
EDGES = {"every 64 inputs": 64, "every 256 inputs": 256}


@cache
def index(store: Store, key: str) -> dict[str, str]:
    """The file of each tensor."""
    return json.loads(store.text(key, f"{FOLDER[key]}model.safetensors.index.json"))["weight_map"]


def places(store: Store, key: str, layer: int) -> list[tuple[int, int]]:
    """The sample experts as (number in the original, row in this set), or the next kept ones of their heads."""
    if key not in ("M3", "Q33", "Q33-first"):
        return [(expert, expert) for expert in samples.EXPERTS]
    name = f"block.layers.{layer}.mlp.moe_mlp.router.weight"
    right = store.tensor("ORIG", samples.original_file(layer), name)
    mine = store.tensor(key, FOLDER[key] + index(store, key)[name], name)
    numbers = {row.view(torch.uint8).numpy().tobytes(): number for number, row in enumerate(right)}
    kept = [numbers[row.view(torch.uint8).numpy().tobytes()] for row in mine]
    if len(numbers) != len(right) or kept != sorted(kept):
        raise ValueError(f"{key} layer {layer}: the router rows do not rise, or two of the original are equal")
    out = []
    for expert in samples.EXPERTS:
        head = expert // samples.PER_HEAD
        number = next(n for n in kept if n >= expert and n // samples.PER_HEAD == head)
        out.append((number, kept.index(number)))
    return out


def cut_tensor(store: Store, name: str, *at: int) -> torch.Tensor:
    """A tensor of the file that is cut into parts. Its offsets run on from part to part."""
    entry = store.header("Q32", CUT_FILE.format(1)).tensors[name]
    data = b""
    for start, end in runs(entry, at):
        while start < end:
            part = start // CUT
            stop = min(end, (part + 1) * CUT)
            data += store.piece("Q32", CUT_FILE.format(part + 1), start - part * CUT, stop - part * CUT, name)
            start = stop
    return torch.frombuffer(bytearray(data), dtype=DTYPES[entry.dtype]).reshape([1] * len(at) + list(entry.shape[len(at):]))


def load(store: Store, key: str, layer: int, bank: str, row: int) -> tuple[Stored, Planes]:
    """The record of a bank and the planes of one expert."""
    name = samples.bank(layer, bank)
    if key == "Q32":
        file, get = CUT_FILE.format(1), partial(cut_tensor, store)
        marker = marker_of({"comfy_quant": get(f"{name}.comfy_quant")})
    else:
        file = FOLDER[key] + index(store, key)[f"{name}.weight"]
        get, marker = partial(store.tensor, key, file), store.marker(key, file, f"{name}.comfy_quant")
    header = store.header(key, file)
    stored = Stored.collect(name, header.tensors, metadata=header.metadata, marker=marker, file=file)
    return stored, {part: get(f"{name}.{part}", *(() if "codebook" in part else (row,)))
                    for part in stored.parts if part != "comfy_quant"}


def other_symbols(raw: torch.Tensor, bits: int) -> dict[str, torch.Tensor]:
    """The symbols with one choice of the bit order changed."""
    rule = qtip_rows.symbols(raw, bits)
    turned = sum(rule // 2**n % 2 * 2 ** (bits - 1 - n) for n in range(bits))
    byte = raw.to(torch.int64)
    flipped = sum(byte // 2**n % 2 * 2 ** (7 - n) for n in range(8)).to(torch.uint8)
    other = qtip_rows.symbols(flipped, bits)
    return {"symbols turned round": turned, "bytes turned round": other,
            "both turned round": sum(other // 2**n % 2 * 2 ** (bits - 1 - n) for n in range(bits))}


def started_again(symbol: torch.Tensor, bits: int, steps: int, circle: bool) -> torch.Tensor:
    """Windows that start again after so many steps: from 0, or from the last symbols of the same stretch."""
    part = symbol.unflatten(-1, (-1, steps))
    out = torch.zeros_like(part)
    for back in range(-(-10 // bits)):
        earlier = part.roll(back, -1)
        if back and not circle:
            earlier[..., :back] = 0
        out += earlier << bits * back
    return (out % qtip_rows.WINDOW).flatten(-2)


def new_on_top(symbol: torch.Tensor, bits: int) -> torch.Tensor:
    """Windows where a new symbol enters at the high end and the old ones move down."""
    window, out = torch.zeros(symbol.shape[:-1], dtype=torch.int64), []
    for step in range(symbol.shape[-1]):
        window = (window >> bits) + (symbol[..., step] << 10 - bits)
        out.append(window)
    return torch.stack(out, dim=-1)


def readings(planes: Planes, bits: int, rule: Landing) -> dict[str, Landing]:
    """The same table and scales with other windows, and the same windows with other scales."""
    raw, table = planes["weight"], planes["weight_codebook_qtip"]
    small = e4m3(planes["weight_s_rel"]).repeat_interleave(qtip_rows.GROUP, dim=2)
    symbol = qtip_rows.symbols(raw, bits)
    step = {"rule": qtip_rows.windows(symbol, bits), "new symbol at the high end": new_on_top(symbol, bits),
            "circle over the row": started_again(symbol, bits, symbol.shape[-1], circle=True)}
    step |= {name: qtip_rows.windows(other, bits) for name, other in other_symbols(raw, bits).items()}
    for name, inputs in EDGES.items():
        step[f"from 0 {name}"] = started_again(symbol, bits, inputs // 2, circle=False)
        step[f"circle {name}"] = started_again(symbol, bits, inputs // 2, circle=True)
    step["window one step later"] = step["rule"].roll(-1, -1)
    out = {name: replace(rule, numbers=table[window].flatten(-2) * small) for name, window in step.items()}
    if not torch.equal(out["rule"].numbers, rule.numbers):
        raise ValueError("the rivals start from other numbers than the reader")
    value = table[step["rule"]].flatten(-2)
    out["pairs exchanged"] = replace(rule, numbers=value.unflatten(-1, (-1, 2)).flip(-1).flatten(-2) * small)
    out["small scales of the next group"] = replace(rule, numbers=value * small.roll(-qtip_rows.GROUP, 2))
    out["rounded to whole numbers"] = replace(rule, numbers=rule.numbers.round())
    out["no turn"] = replace(rule, turn_in=None)
    out["sylvester turn"] = replace(rule, turn_in=("sylvester", 256))
    return out


def prove(store: Store, key: str) -> bool:
    """Six experts of one set, and its bytes against the set it was made from."""
    report, equal, compared = Report(key), 0, 0
    for layer in samples.LAYERS if key != "Q32" else (20,):
        for expert, row in places(store, key, layer):
            parts = samples.original(store, layer, expert)
            for bank, names in PARTS.items():
                stored, planes = load(store, key, layer, bank, row)
                reader = registry.identify(stored, unproven=True)
                bits, rule = qtip_rows.SYMBOL[reader.card.name], reader.slow(planes, [0])
                if key in COPY_OF:
                    source = load(store, COPY_OF[key], layer, bank, expert)[1]
                    compared += 1
                    equal += all(torch.equal(planes[part], source[part]) for part in planes)
                read = readings(planes, bits, rule) | close_rivals(rule, len(names))
                weights = {name: landing.weight()[0] for name, landing in read.items()}
                for n, part in enumerate(names):
                    report.add(f"layer {layer:2} expert {expert:4} row {row:4}", f"{part} {bits / 2:g} bit",
                               band_for(bits / 2), weights, torch.cat([parts[name] for name in names]), rule,
                               lambda w, n=n, count=len(names): w.chunk(count)[n])
    if compared:
        print(f"{key}: {equal} of {compared} banks have every stored byte of {COPY_OF[key]}")
    return report.end() and equal == compared


def main() -> int:
    """Prove the sets that are named, and say what it cost."""
    store = Store()
    before = store.ledger.total()
    verdicts = [prove(store, key) for key in sys.argv[1:]]  # all of them, also after a bad one
    print(f"all users since this start {(store.ledger.total() - before) / 1e6:.2f} MB")
    return 0 if all(verdicts) else 1


if __name__ == "__main__":
    raise SystemExit(main())
