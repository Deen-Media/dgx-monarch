#!/usr/bin/env python3
"""Prove SwiGLU 5-3-5, SN-LM and SN-QTIP on the sample experts.

    prove_sn.py [Q6] [Q3] [Q4] [Q5]

Wrong readings are made by rearranging the stored bytes before the plain reader
sees them, so the reader itself has one reading only.

The last three sets sort the hidden neurons. The cards of Q3 and Q4 state the
order, so it is computed from the original weights. The order of Q5 depends on
inputs that nobody published. There each restored neuron is paired with the
original neuron that its gate, up and down weights resemble most.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import torch

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import samples  # noqa: E402
from fetch import Store  # noqa: E402
from report import Report, band_for, close_rivals  # noqa: E402

from dgx_monarch.engine.formats import packing, sn_lm, sn_qtip, swiglu_535  # noqa: E402
from dgx_monarch.engine.formats.reader import Stored  # noqa: E402

Planes = dict[str, torch.Tensor]
READERS = {"Q3": sn_lm, "Q4": sn_qtip, "Q5": sn_qtip, "Q6": swiglu_535}


def planes_of(store: Store, key: str, layer: int, which: str, expert: int) -> Planes:
    """The planes of one expert, after the reader has accepted the whole bank."""
    file, name = samples.original_file(layer), samples.bank(layer, which)
    header, marker = store.header(key, file), store.marker(key, file, f"{name}.comfy_quant")
    stored = Stored.collect(name, header.tensors, marker=marker, metadata=header.metadata, file=file)
    if not READERS[key].matches(stored):
        raise ValueError(f"{key}: the reader does not know {name}")
    return {part: store.tensor(key, file, f"{name}.{part}", *([expert] if entry.shape[0] == 4096 and
            not part.startswith("weight_lut") else [])) for part, entry in stored.parts.items()}


def reverse(raw: torch.Tensor, width: int) -> torch.Tensor:
    """The same bytes with their fields of ``width`` bits in the other order."""
    parts = packing.fields(raw, width).unflatten(-1, (-1, 8 // width))
    moved = [parts[..., n].int() << 8 - width * (n + 1) for n in range(8 // width)]
    return torch.stack(moved).sum(0).to(torch.uint8)


def with_(planes: Planes, **other: torch.Tensor) -> Planes:
    """The planes with some of them replaced."""
    return {**planes, **other}


def swapped_halves(scale: torch.Tensor) -> torch.Tensor:
    """Scales of gate and up exchanged."""
    return torch.cat(scale.chunk(2, dim=-1)[::-1], dim=-1)


def rivals_535(planes: Planes, which: str) -> dict[str, Planes]:
    """Readings of S-FMT-36."""
    raw = planes["weight"]
    if which == "gate_up":
        high = with_(planes, weight=raw >> 3 | (raw & 7) << 5)
        late = swapped_halves(planes["weight_scale"])
        return {"rule": planes, "gate in the high five bits": high, "up scales first": with_(planes, weight_scale=late),
                "both": with_(high, weight_scale=late)}
    other, top = reverse(raw, 4), reverse(planes["weight_hi"], 1)
    return {"rule": planes, "even column high": with_(planes, weight=other), "top bits reversed": with_(
        planes, weight_hi=top), "both": with_(planes, weight=other, weight_hi=top)}


def rivals_lm(planes: Planes, which: str) -> dict[str, Planes]:
    """Readings of S-FMT-35: in each kind of plane the first value low, or high."""
    marker, raw, regions, at = packing.marker_of(planes), planes["weight"], [], 0
    rows = marker["k_dim" if which == "gate_up" else "n_dim"]
    layout = {(5, 4): ((4, 8), (1, 1)), (4, 3): ((4, 4), (2, 2), (1, 1)), (3, 2): ((4, 4), (1, 1)), (5, 3): ((0, 8),),
              5: ((4, 4), (1, 1)), 4: ((4, 4),), 3: ((2, 2), (1, 1))}
    for width, bits in zip(marker["tier_widths"], marker["tier_bits"], strict=True):
        for field, per_value in layout[tuple(bits) if which == "gate_up" else bits]:
            size = width * rows * per_value // 8
            regions.append((field, at, at + size))
            at += size

    def other(*kinds: int) -> Planes:
        new = raw.clone()
        for field, start, end in regions:
            if field in kinds:
                part = raw[:, start:end]
                new[:, start:end] = reverse(part, field) if field else part >> 3 | (part & 7) << 5
        return with_(planes, weight=new)

    return {"rule": planes, "4-bit parts reversed": other(4), "2-bit parts reversed": other(2),
            "1-bit parts reversed": other(1), "all reversed": other(4, 2, 1), "gate in the high five bits": other(0)}


def rivals_qtip(planes: Planes, which: str) -> dict[str, Planes]:
    """Readings of S-FMT-30: bit order, order inside the window, codebook scale, pair order."""
    marker = packing.marker_of(planes)
    index = torch.arange(4096)
    mirrored = torch.stack([(index >> n & 1) << 11 - n for n in range(12)]).sum(0)
    v1, v2 = planes["weight_lut_v1"], planes["weight_lut_v2"]
    mirror = {"weight_lut_v1": v1[mirrored], "weight_lut_v2": v2[mirrored]}
    top = reverse(planes["weight"], 1)
    return {"rule": planes, "highest bit first": with_(planes, weight=top),
            "first bit of a window high": with_(planes, **mirror),
            "both": with_(planes, weight=top, **mirror),
            "codebook scale not yet inside": with_(
                planes, weight_scale=planes["weight_scale"] * marker["codebook_scale_v1"]),
            "pairs exchanged": with_(planes, weight_lut_v2=v2.flip(1))}


RIVALS: Mapping[str, Callable[[Planes, str], dict[str, Planes]]] = {
    "Q3": rivals_lm, "Q4": rivals_qtip, "Q5": rivals_qtip, "Q6": rivals_535}


def stated_order(original: Planes, widths: list[int]) -> torch.Tensor:
    """Neurons by length of gate row times length of down column, each tier spread over its groups of 256."""
    weight = original["gate"].float().norm(dim=1) * original["down"].float().norm(dim=0)
    ranked, out = weight.argsort(descending=True, stable=True), []
    for width in widths:
        out.append(ranked[:width].reshape(256, width // 256).T.reshape(-1))
        ranked = ranked[width:]
    return torch.cat(out)


def found_order(restored: Planes, original: Planes) -> tuple[torch.Tensor, float]:
    """For each restored neuron the original one it resembles most, and the smallest lead over the next."""
    def rows(parts: Planes) -> torch.Tensor:
        wide = [torch.nn.functional.normalize(part.float(), dim=1)
                for part in (parts["gate"], parts["up"], parts["down"].T)]
        return torch.cat(wide, dim=1) / math.sqrt(3)
    best = (rows(restored) @ rows(original).T).topk(2, dim=1)
    return best.indices[:, 0], float((best.values[:, 0] - best.values[:, 1]).min())


def split(gate_up: torch.Tensor, down: torch.Tensor) -> Planes:
    """One expert as gate, up and down."""
    gate, up = gate_up.chunk(2)
    return {"gate": gate, "up": up, "down": down}


def tiers(marker: dict, key: str, part: str) -> list[tuple[int, int, float]]:
    """First neuron, end and bits of each tier."""
    if key == "Q6":
        return [(0, 2048, 3 if part == "up" else 5)]
    out, at = [], 0
    for n, width in enumerate(marker["tier_widths"]):
        bits = (marker[f"tier_rates_{part}"][n] if key != "Q3" else
                marker["tier_bits"][n] if part == "down" else marker["tier_bits"][n][part == "up"])
        out.append((at, at + width, bits))
        at += width
    return out


def prove(store: Store, key: str, layer: int, expert: int, report: Report) -> None:
    """Judge every part and tier of one expert."""
    original = {name: w.float() for name, w in samples.original(store, layer, expert).items()}
    planes = {which: planes_of(store, key, layer, which, expert) for which in ("gate_up", "down")}
    read = {which: {name: READERS[key].slow(p, [0]) for name, p in RIVALS[key](planes[which], which).items()}
            for which in planes}
    restored = {which: {name: landing.weight()[0] for name, landing in read[which].items()} for which in read}
    right = split(restored["gate_up"]["rule"], restored["down"]["rule"])
    markers = {w: packing.marker_of(p) for w, p in planes.items()}
    order, note = torch.arange(2048), ""
    if key != "Q6":
        order, lead = found_order(right, original)
        stated = stated_order(original, markers["down"]["tier_widths"])
        note = (f"each original neuron used once: {len(set(order.tolist())) == len(order)}, smallest lead {lead:.3f}, "
                f"equal to the stated order: {int((order == stated).sum())} of {len(order)}")
        if key != "Q5":
            order = stated
    print(f"{key} layer {layer} expert {expert}  {note}")
    for part in ("gate", "up", "down"):
        which = "down" if part == "down" else "gate_up"
        weights = dict(restored[which])
        weights["not turned"] = read[which]["rule"].turned()[0]
        for name, landing in close_rivals(read[which]["rule"], 1 if part == "down" else 2).items():
            weights[name] = landing.weight()[0]
        want = {"gate_up": torch.cat([original["gate"][order], original["up"][order]]),
                "down": original["down"][:, order]}[which]
        for first, end, bits in tiers(markers[which], key, part):
            def cut(whole: torch.Tensor, first: int = first, end: int = end, part: str = part) -> torch.Tensor:
                if part == "down":
                    return whole[:, first:end]
                return whole.chunk(2)[part == "up"][first:end]
            kind = part if key == "Q6" else f"{part} {bits:g} bit" if key == "Q5" else f"{bits:g} bit"
            report.add(f"layer {layer:2} expert {expert:4} {part} {first}:{end}", kind, band_for(bits), weights, want,
                       read[which]["rule"], cut)


def main() -> int:
    """Run the chosen sets on all sample experts."""
    store = Store()
    before = store.ledger.total()
    good = True
    for key in sys.argv[1:] or ["Q6", "Q3", "Q4", "Q5"]:
        report = Report(key)
        for layer in samples.LAYERS:
            for expert in samples.EXPERTS:
                prove(store, key, layer, expert, report)
        good &= report.end()
    print(f"all users since this start {(store.ledger.total() - before) / 1e6:.2f} MB")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
