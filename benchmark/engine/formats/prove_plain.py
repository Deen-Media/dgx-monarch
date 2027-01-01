#!/usr/bin/env python3
"""Compare every reading of the plain formats with the original weights.

    prove_plain.py KEY [KEY ..]       A B C Q1 Q2 Q7 Q8 Q10a Q10f Q11 Q12 Q14 Q15 Q16 Q17 Q20 Q24 M1

Six experts (gate, up and down on their own) and one dense matrix for each
weight set. The reader comes from the registry, so the file must also be
recognised by its own signs. The other readings are made from the same bytes:
the planes are changed before the reader, or the turn after it. A reading that
the reader itself refuses is out.

The number in brackets behind a rival is its ``judge.pull``. "Same codes" is the
test of ``write_again.py``, a second proof that needs no band.
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import torch

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import samples  # noqa: E402
import write_again  # noqa: E402
from fetch import Store  # noqa: E402
from report import Report, close_rivals, grouped  # noqa: E402

from dgx_monarch.engine.formats import int8_smooth, judge, level_codes, registry  # noqa: E402
from dgx_monarch.engine.formats.cards import Form  # noqa: E402
from dgx_monarch.engine.formats.number_types import e2m1, e4m3, e8m0, nibbles  # noqa: E402
from dgx_monarch.engine.formats.nvfp4 import place  # noqa: E402
from dgx_monarch.engine.formats.reader import Landing, Planes, Stored, turn_table  # noqa: E402
from dgx_monarch.engine.formats.refusals import FormatRefusalError  # noqa: E402

BANDS = {"int8_row": "int8", "int8_smooth": "int8", "fp8_row": "fp8", "int4_row": "4 by row",
         "w3a8": "3", "w4a8": "4", "w5a8": "5-6", "w6a8": "5-6"}
# Files that hold no dense matrix of their own, or none of these formats.
NO_DENSE = ("B", "Q14", "Q16", "Q20")
ONLY_DENSE = ("Q10f", "Q24")
Change = Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]


def file_of(key: str, layer: int) -> str:
    """The file of a weight set that holds a layer."""
    usual = samples.original_file(layer)
    return {
        "Q10a": f"w4a8_sharded/{usual}", "Q15": f"base/{usual}",
        "Q10f": "lf_progressive/magi2_lf_non_moe_w6a8.safetensors", "Q24": "magi2_trunk_int8.safetensors",
        "Q16": f"model-{layer:05d}-of-00037.safetensors", "Q20": f"layer_{layer:02d}_experts.safetensors",
    }.get(key, usual)


@dataclass(frozen=True)
class Matrix:
    """One expert bank row or dense matrix: what the file says, its planes, and its original."""

    label: str
    stored: Stored
    planes: dict[str, torch.Tensor]
    original: torch.Tensor  # [OUT, IN]
    rows: Mapping[str, slice]  # by what is measured: gate, up, down or dense


def describe(store: Store, key: str, file: str, name: str, which: str = "") -> tuple[Stored, dict[str, str]]:
    """The record of a matrix, and the full tensor name of each part."""
    header = store.header(key, file)
    if which:
        stored = int8_smooth.gather(name, header.tensors, which, metadata=header.metadata, file=file)
        names = dict(zip(int8_smooth.NAMES, (f"{name}.{rest}" for rest in int8_smooth.BANKS[which]), strict=True))
        return stored, names
    found = Stored.collect(name, header.tensors, metadata=header.metadata, file=file)
    names = {part: f"{name}.{part}" if f"{name}.{part}" in header.tensors else f"{name}{part.removeprefix('weight')}"
             for part in found.parts}
    marker = store.marker(key, file, names["comfy_quant"]) if "comfy_quant" in names else None
    return replace(found, marker=marker), {part: full for part, full in names.items() if part != "comfy_quant"}


def matrices(store: Store, key: str) -> Iterator[Matrix]:
    """Every sample matrix of a weight set."""
    for layer in () if key in ONLY_DENSE else samples.LAYERS:
        file = file_of(key, layer)
        for expert in samples.EXPERTS:
            original = samples.original(store, layer, expert)
            banks = ({which: (f"block.layers.{layer}.mlp.moe_mlp", which) for which in ("gate", "up", "down")}
                     if key == "M1" else {which: (samples.bank(layer, which), "") for which in ("gate_up", "down")})
            for bank, (name, which) in banks.items():
                at = expert
                if key == "Q16":
                    name, at = f"{name}.part_{expert // 512}", expert % 512
                stored, names = describe(store, key, file, name, which)
                planes = {part: store.tensor(key, file, full) if part == "weight_codebook"
                          else store.tensor(key, file, full, at) for part, full in names.items()}
                both = bank == "gate_up"
                yield Matrix(f"layer {layer:2} expert {expert:4}", stored, planes,
                             torch.cat([original["gate"], original["up"]]) if both else original[bank],
                             samples.ROWS if both else {bank: slice(None)})
    if key not in NO_DENSE:
        file = file_of(key, 2)
        stored, names = describe(store, key, file, samples.DENSE)
        planes = {part: store.tensor(key, file, full) for part, full in names.items()}
        if key != "M1":
            planes = {part: plane if part == "weight_codebook" else plane[None] for part, plane in planes.items()}
        yield Matrix("dense layer 2", stored, planes, samples.original_dense(store), {"dense": slice(None)})


# Other readings of the same bytes

def reverse_bits(plane: torch.Tensor, width: int) -> torch.Tensor:
    """The codes of each byte in the opposite order."""
    byte, out = plane.to(torch.int32) & 255, 0
    for step in range(8 // width):
        out = out + byte // 2 ** (width * step) % 2**width * 2 ** (8 - width * (step + 1))
    return torch.as_tensor(out).to(torch.uint8)


def on_plane(name: str, change: Callable[[torch.Tensor], torch.Tensor]) -> Change:
    """Change one plane and leave the others."""
    return lambda planes: {**planes, name: change(planes[name])}


def both(*changes: Change) -> Change:
    """One change after the other."""
    def run(planes: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        for change in changes:
            planes = change(planes)
        return planes
    return run


def retile(scales: torch.Tensor, undo: bool) -> torch.Tensor:
    """Scales moved so that a reader of the other order sees row order as tiles, or tiles as row order."""
    flat, order = scales.flatten(1), place(*scales.shape[1:]).flatten()
    return (flat[:, order] if undo else torch.empty_like(flat).index_copy(1, order, flat)).reshape(scales.shape)


def other_planes(name: str, planes: Planes) -> dict[str, Change]:
    """Readings with another order of bits, columns or scales."""
    swap = {width: (lambda plane, width=width: reverse_bits(plane, width)) for width in (1, 2, 4)}
    if name.startswith("nvfp4"):
        code, scale = ("qweight", "scales_swizzled") if name == "nvfp4_parts" else ("weight", "weight_scale")
        half = on_plane(code, swap[4])
        blocks = planes[code].shape[-1] // 8

        def other(scales: torch.Tensor) -> torch.Tensor:
            shaped = scales.reshape(len(scales), -1, blocks)
            return retile(shaped, undo=name == "nvfp4_plain").reshape(scales.shape)
        order = on_plane(scale, other)
        return {"other half first": half, "other scale order": order, "both": both(half, order)}
    if name == "int4_row":
        return {"other half first": on_plane("weight", swap[4])}
    if name in ("w3a8", "w4a8", "w6a8"):
        bits = int(name[1])
        size = planes["weight"].shape[-1] * 8 // bits
        cut = size // 4 if bits == 3 else size // 2

        def split(low: bool, high: bool) -> Change:
            widths = {3: (2, 1), 4: (4, 4), 6: (4, 2)}[bits]

            def change(plane: torch.Tensor) -> torch.Tensor:
                first, second = plane[..., :cut], plane[..., cut:]
                first = swap[widths[0]](first) if low else first
                second = swap[widths[1]](second) if high else second
                return torch.cat([first.to(torch.uint8), second.to(torch.uint8)], dim=-1)
            return on_plane("weight", change)
        tiles = {"scales in tiles": on_plane("weight_s_rel", lambda scales: retile(scales, undo=True))}
        if bits == 4:
            return {"other half first": split(True, False), **tiles}
        return {"low bits from the top": split(True, False), "high bits from the top": split(False, True),
                "both from the top": split(True, True), **tiles}
    if name == "mxfp4_words":
        def turn_words(words: torch.Tensor) -> torch.Tensor:
            code = [words.to(torch.int64) // 16**step % 16 for step in range(8)]
            return torch.stack([c * 16 ** (7 - step) for step, c in enumerate(code)]).sum(0).to(torch.uint32)

        def swap_halves(words: torch.Tensor) -> torch.Tensor:
            code = [words.to(torch.int64) // 16**step % 16 for step in range(8)]
            return torch.stack([c * 16 ** (step ^ 1) for step, c in enumerate(code)]).sum(0).to(torch.uint32)
        return {"first column on top": on_plane("weight", turn_words),
                "other half first": on_plane("weight", swap_halves),
                "scales by column": on_plane("scales", lambda s: s.mT.reshape(s.shape))}
    if name == "fp8_row":
        def as_e5m2(raw: torch.Tensor) -> torch.Tensor:
            return raw.view(torch.float8_e5m2).to(torch.float32).nan_to_num(0, 0, 0)
        return {"divided by the scale": on_plane("weight_scale", lambda scale: 1 / scale),
                "exponents one lower": on_plane("weight_scale", lambda scale: scale / 2),
                "E5M2": on_plane("weight", as_e5m2)}
    if name == "int8_smooth":
        def other_axis(codes: torch.Tensor) -> torch.Tensor:
            return codes.reshape(len(codes), codes.shape[2], codes.shape[1]).mT
        return {"divided by the factor": on_plane("inverse_smooth", lambda smooth: 1 / smooth),
                "factor left out": on_plane("inverse_smooth", torch.ones_like),
                "factors of the next input": on_plane("inverse_smooth", lambda smooth: smooth.roll(-1, -1)),
                "other axis first": on_plane("qweight", other_axis)}
    return {}


def by_sign_changes(size: int) -> torch.Tensor:
    """The Sylvester table with its rows in the order of their sign changes."""
    table = turn_table("sylvester", size)
    return table[(table[:, 1:] != table[:, :-1]).sum(1).argsort()]


def other_turns(landing: Landing) -> dict[str, torch.Tensor]:
    """The same numbers with another table for the turn, or none."""
    if landing.turn_in is None:
        return {}
    turned = landing.turned()
    kind, size = landing.turn_in
    groups, root = turned.unflatten(-1, (-1, size)), math.sqrt(size)
    return {"no turn": turned, "sylvester turn": (groups @ turn_table("sylvester", size) / root).flatten(-2),
            f"{kind} turn by sign changes": (groups @ by_sign_changes(size) / root).flatten(-2)}


def group_rivals(name: str, planes: Planes, landing: Landing, parts: int) -> dict[str, Landing]:
    """The small scales one group or one row further, and every group edge one column off."""
    if name.startswith("nvfp4"):
        code, scale = ("qweight", "scales_swizzled") if name == "nvfp4_parts" else ("weight", "weight_scale")
        values, size = e2m1(nibbles(planes[code], "high" if name == "nvfp4_tiled" else "low")), 16
        flat = e4m3(planes[scale]).flatten(1)
        small = flat.reshape(1, values.shape[1], -1)
        if name != "nvfp4_plain":
            small = flat[:, place(*small.shape[1:])]
    elif name == "mxfp4_words":
        words, column = planes["weight"].to(torch.int64), torch.arange(8 * planes["weight"].shape[-1])
        values = e2m1((words[..., column // 8] // 16 ** (column % 8) % 16).to(torch.uint8))
        small, size = e8m0(planes["scales"]), 32
    elif name in BANDS and name.endswith("a8"):
        bits = int(name[1])
        values = level_codes.levels(level_codes.codes(planes["weight"], bits), bits, planes.get("weight_codebook"))
        small, size = e4m3(planes["weight_s_rel"]), level_codes.GROUP
    else:
        return {}

    def read(scales: torch.Tensor, moved: int = 0) -> Landing:
        exact = grouped(values, scales, size, moved)
        if landing.numbers.dtype == torch.int8:
            exact = exact.round().clamp(-127, 127).to(torch.int8)
        return replace(landing, numbers=exact)
    if not torch.equal(read(small).turned(), landing.turned()):
        raise ValueError(f"{name}: the rivals start from other numbers than the reader")
    out = {"small scales of the next group": read(small.roll(-1, -1)), "group edge one column off": read(small, 1)}
    if not name.endswith("a8"):
        out["small scales of the next row"] = read(torch.cat([p.roll(-1, 1) for p in small.chunk(parts, 1)], dim=1))
    return out


def without_int8(planes: Planes, landing: Landing, bits: int) -> dict[str, Landing]:
    """W3A8 to W6A8 with a step to INT8 left out. Another landing of the same bits, not another reading."""
    exact = level_codes.products(planes, [0], bits)
    bare = replace(landing, numbers=exact, form=Form.BF16_ROW)
    return {"no limit at 127": replace(bare, numbers=exact.round()),
            "not rounded": replace(bare, numbers=exact.clamp(-127, 127)), "neither": bare}


def step_states(bits: int, matrix: Matrix, landing: Landing) -> dict[str, str]:
    """What shows that the maker limited and rounded the numbers: the codes, the pull, or nothing.

    Leaving a step out moves few weights, and may even come nearer to the
    original. But the maker chose each code for the number it becomes. So if
    the rule gives (nearly) every stored code, and fewer without the step, the
    maker had the step. Calibrated files choose other codes. There the pull is asked.
    """
    def share(**step: bool) -> float:
        return write_again.level_share(matrix.planes, bits, matrix.original, **step)
    rule, others = share(), {"no limit at 127": share(limited=False), "not rounded": share(rounded=False)}
    weight, out = landing.weight()[0], {}
    for step, other in without_int8(matrix.planes, landing, bits).items():
        if step not in others:
            continue
        less = other.weight()[0]
        if torch.equal(less, weight):
            out[step] = "no such number"
        elif rule >= write_again.SAME and others[step] < rule:
            out[step] = "no, by the codes"
        elif (judge.relative_error(weight, matrix.original) < judge.relative_error(less, matrix.original)
              and judge.pull(weight, less, matrix.original) <= judge.PULL):
            out[step] = "no, by pull"
        else:
            out[step] = "open"
    return out


def prove(store: Store, key: str) -> bool:
    """All sample matrices of one weight set, each part judged on its own."""
    report, steps = Report(key), Counter[str]()
    for matrix in matrices(store, key):
        reader, accepted = registry.identify(matrix.stored, unproven=True), True
        name, parts, refused = reader.card.name, len(matrix.rows), []
        rule, other_landings = name, dict[str, Landing]()
        try:
            landing = reader.slow(matrix.planes, [0])
            if name in BANDS and name.endswith("a8"):
                found = step_states(int(name[1]), matrix, landing)
                steps.update(f"{step}: {state}" for step, state in found.items())
        except FormatRefusalError as error:
            if not (name.startswith("w") and name.endswith("a8")):
                raise
            print(f"{key:9} {matrix.label}: the reader {name} refuses it. {error}")
            scale = matrix.planes["weight_s_channel"][..., None]
            empty = Landing(Form.BF16_ROW, torch.zeros(*scale.shape[:2], level_codes.TURN[1]), scale, turn_in=level_codes.TURN)
            other_landings = without_int8(matrix.planes, empty, int(name[1]))
            rule, landing, accepted = "neither rounded nor limited", other_landings.pop("neither"), False
            whole = other_landings["no limit at 127"]
            other_landings["the rule"] = replace(whole, numbers=whole.numbers.clamp(-127, 127))
        same = write_again.share(name, matrix.planes, matrix.original)
        read = {rule: landing.weight()[0], **{k: w[0] for k, w in other_turns(landing).items()}}
        other_landings |= close_rivals(landing, parts) | group_rivals(name, matrix.planes, landing, parts)
        for reading, other in other_landings.items():
            read[reading] = other.weight()[0]
        for reading, change in other_planes(name, matrix.planes).items() if accepted else ():
            changed = change(dict(matrix.planes))
            if reading == "E5M2":  # numbers already, and no reader takes them
                read[reading] = (changed["weight"] * changed["weight_scale"])[0]
                continue
            try:
                read[reading] = reader.slow(changed, [0]).weight()[0]
            except FormatRefusalError:
                refused.append(reading)
        note = " ".join([*(f"{reading} refused." for reading in refused),
                         *([] if same is None else [f"Same codes {100 * same:.3f} percent."])])
        for part, rows in matrix.rows.items():
            report.add(matrix.label, part, BANDS.get(name, "4"), read, matrix.original, landing,
                       lambda weight, rows=rows: weight[rows], note)
    if steps:
        print(f"{key}: is a step to INT8 left out? {dict(steps)}")
    return report.end()


def main() -> int:
    """Prove the sets that are named, and say what it cost."""
    store = Store()
    before = store.ledger.total()
    verdicts = [prove(store, key) for key in sys.argv[1:]]  # all of them, also after a bad one
    print(f"all users since this start {(store.ledger.total() - before) / 1e6:.2f} MB")
    return 0 if all(verdicts) else 1


if __name__ == "__main__":
    raise SystemExit(main())
