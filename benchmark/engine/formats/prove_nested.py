#!/usr/bin/env python3
"""Prove the nested trellis (1, 2 and 2 + 2 bits) on the sample experts.

Wrong readings are made by rearranging the stored planes before the plain
reader sees them. One differs only at the edge: a window that runs on instead
of starting empty every 512 rows. The error by position cannot judge that one:
the first rows after a start have few windows to choose from, so they are worse
in the right reading too. Its pull can.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import torch

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import samples  # noqa: E402
from fetch import Store  # noqa: E402
from report import Report, close_rivals  # noqa: E402

from dgx_monarch.engine.formats import nested_trellis  # noqa: E402
from dgx_monarch.engine.formats.reader import Landing, Stored  # noqa: E402

KEY, FILE = "Q24", "magi2_1-2-4bit.safetensors"
Planes = dict[str, torch.Tensor]
# 2 + 2 bits is listed with 4 bits and one scale per row.
BAND = {"1": "1", "2": "2", "4": "4 by row"}
RUNS_ON = "window runs on over 512 rows"


def planes_of(store: Store, layer: int, which: str, level: str, expert: int) -> Planes:
    """The planes of one level of one expert."""
    header, name = store.header(KEY, FILE), samples.bank(layer, which)
    if not nested_trellis.matches(Stored.collect(name, header.tensors, metadata=header.metadata, file=FILE)):
        raise ValueError(f"the reader does not know {name}")
    codes = ["2", "4"] if level == "4" else [level]
    names = {f"codes_{c}bit": f"{name.rpartition('.')[0]}.experts.codes_{c}bit" for c in codes}
    names |= {part: f"{name}.{part}" for part in (f"scale_{level}bit", *(["mix_4bit"] if level == "4" else []))}
    out = {part: store.tensor(KEY, FILE, full, expert) for part, full in names.items()}
    return {**out, f"table_{level}bit": store.tensor(KEY, FILE, f"table_{level}bit")}


def rearranged(planes: Planes, change: str) -> Planes:
    """Another reading of the code words."""
    out = dict(planes)
    for name, raw in planes.items():
        if name.startswith("codes_"):
            words = raw.unflatten(-1, (-1, 2))  # low byte, high byte
            if change == "high byte first":
                words = words.flip(-1)
            elif change == "last row on top":
                index = torch.arange(256)
                mirror = torch.stack([(index >> n & 1) << 7 - n for n in range(8)]).sum(0).to(torch.uint8)
                words = mirror[words.long()].flip(-1)
            elif change == "first word below":
                words = words.unflatten(-2, (-1, 2)).flip(-2).flatten(-3, -2)
            out[name] = words.flatten(-2)
    if change == "streams exchanged":
        out["codes_2bit"], out["codes_4bit"] = planes["codes_4bit"], planes["codes_2bit"]
    if change == "second stream left out":
        out["mix_4bit"] = torch.zeros_like(planes["mix_4bit"])
    return out


def readings(planes: Planes, level: str, rows: int) -> dict[str, Landing]:
    """The rule and its rivals."""
    changes = ["high byte first", "last row on top"]
    changes += ["first word below"] if level != "1" else []
    changes += ["streams exchanged", "second stream left out"] if level == "4" else []
    out = {"rule": nested_trellis.slow(planes, [0])}
    out |= {change: nested_trellis.slow(rearranged(planes, change), [0]) for change in changes}
    if rows > nested_trellis.RESTART:
        with mock.patch.object(nested_trellis, "RESTART", rows):
            out[RUNS_ON] = nested_trellis.slow(planes, [0])
    return out


def main() -> int:
    """All levels of the six sample experts."""
    store, report = Store(), Report(KEY)
    before = store.ledger.total()
    for layer in samples.LAYERS:
        for expert in samples.EXPERTS:
            original = samples.original(store, layer, expert)
            for level in ("1", "2", "4"):
                for which, parts in (("gate_up", ("gate", "up")), ("down", ("down",))):
                    planes = planes_of(store, layer, which, level, expert)
                    read = readings(planes, level, 4096 if which == "gate_up" else 512)
                    read |= close_rivals(read["rule"], len(parts))
                    if level == "4":
                        read["mix of the next row"] = nested_trellis.slow(
                            {**planes, "mix_4bit": planes["mix_4bit"].roll(-1, 1)}, [0])
                    weight = {name: landing.weight()[0] for name, landing in read.items()}
                    weight["not turned"] = read["rule"].turned()[0]
                    for n, part in enumerate(parts):
                        report.add(f"layer {layer:2} expert {expert:4}", f"{part} {level} bit", BAND[level], weight,
                                   torch.cat([original[p] for p in parts]), read["rule"],
                                   lambda w, n=n, count=len(parts): w.chunk(count)[n])
    good = report.end()
    print(f"all users since this start {(store.ledger.total() - before) / 1e6:.2f} MB")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
