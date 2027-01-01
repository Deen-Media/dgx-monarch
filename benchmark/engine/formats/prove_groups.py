#!/usr/bin/env python3
"""Prove the 4-bit formats that no public document explains, and the table of eight (E8P).

    prove_groups.py KEY [KEY ..]      Q21 Q19a Q19a-first Q19b Q19c Q13

Every open question of the rule is a rival here: which half of a byte comes
first, the order of scales and rows, the zero point, and on which side of the
turn the factor of an input stands. ``write_again`` gives a second answer.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import samples  # noqa: E402
import write_again  # noqa: E402
from fetch import Store  # noqa: E402
from report import Report, close_rivals  # noqa: E402

from dgx_monarch.engine.formats import int4_groups, registry  # noqa: E402
from dgx_monarch.engine.formats.number_types import e4m3  # noqa: E402
from dgx_monarch.engine.formats.nvfp4 import place  # noqa: E402
from dgx_monarch.engine.formats.reader import Landing, Part, Planes, Stored, turn, turn_table  # noqa: E402
from dgx_monarch.engine.models.magi2.weight_sets import FORMAT_WORD  # noqa: E402

PARTS = {"gate_up": ("gate", "up"), "down": ("down",)}
# Folder and manifest of each set of the two writers with a manifest, and the experts in a file.
MANIFEST = {"Q19a": ("INT4-G64/", "magi2_int4.json", 256), "Q19a-first": ("", "magi2_int4.json", 64),
            "Q19b": ("MXFP4/", "mxfp4_manifest.json", 256), "Q19c": ("NVFP4/", "nvfp4_manifest.json", 256)}


def with_manifest(store: Store, key: str, layer: int, bank: str, expert: int) -> tuple[Stored, Planes]:
    """A bank in files of a few heads each, with the manifest beside them."""
    folder, name, count = MANIFEST[key]
    manifest = json.loads(store.text(key, folder + name))
    full, first = samples.bank(layer, bank), expert // count * count
    file = folder + next(part[2] for part in manifest["banks"][full]["parts"] if part[0] == first)
    header = store.header(key, file)
    stored = Stored(full, {part: Part(t.dtype, t.shape) for part, t in header.tensors.items()},
                    metadata=header.metadata, manifest=manifest, file=file, model=FORMAT_WORD)
    return stored, {part: store.tensor(key, file, part, expert - first) if t.shape[0] == count
                    else store.tensor(key, file, part) for part, t in header.tensors.items()}


def load(store: Store, key: str, layer: int, bank: str, expert: int) -> tuple[Stored, Planes]:
    """The record of a bank and the planes of one expert."""
    if key in MANIFEST:
        return with_manifest(store, key, layer, bank, expert)
    if key == "Q21":
        file = f"v1/MAGI-2-int4/base/experts-{layer:02}.safetensors"
        name = f"block.layers.{layer}.mlp.moe_mlp.experts.{'w13' if bank == 'gate_up' else 'w2'}"
        header = store.header(key, file)
        out, groups = (4096, 8) if bank == "gate_up" else (512, 32)
        head, own = divmod(expert, samples.PER_HEAD)
        rows = (own * out, (own + 1) * out)
        planes = {"weight_q": store.tensor(key, file, f"{name}_q", head, rows),
                  **{part: store.tensor(key, file, name + part.removeprefix("weight"), head, (0, groups), rows)
                     for part in ("weight_s", "weight_z")}}
        return Stored.collect(name, header.tensors, metadata=header.metadata, file=file), planes
    file, name = "magi2_e8p_2bit.safetensors", samples.bank(layer, bank)
    header = store.header(key, file)
    stored = Stored.collect(name, header.tensors, metadata=header.metadata, file=file,
                            marker=store.marker(key, file, f"{name}.comfy_quant"))
    return stored, {part: store.tensor(key, file, f"{name}.{part}", *(() if "codebook" in part else (expert,)))
                    for part in stored.parts if part != "comfy_quant"}


def halves(plane: torch.Tensor) -> torch.Tensor:
    """Each byte with its two halves exchanged."""
    return plane % 16 * 16 + plane // 16


def by_sign_changes(values: torch.Tensor, size: int = 32) -> torch.Tensor:
    """A turn back with the Sylvester table sorted by sign changes."""
    table = turn_table("sylvester", size)
    table = table[(table[:, 1:] != table[:, :-1]).sum(1).argsort()] / size**0.5
    return (values.unflatten(-1, (-1, size)) @ table).flatten(-2)


def other_readings(key: str, planes: Planes, rule: Landing, slow: registry.Reader) -> dict[str, torch.Tensor]:
    """Weights [OUT, IN] of the readings of this format that are not the rule."""
    def again(**planes_changed: torch.Tensor) -> torch.Tensor:
        return slow.slow({**planes, **planes_changed}, [0]).weight()[0]
    out: dict[str, torch.Tensor] = {}
    if key == "Q21":
        out["high bits first"] = again(weight_q=halves(planes["weight_q"]))
        out["8 in place of the zero point"] = again(weight_z=torch.full_like(planes["weight_z"], 8))
        out["zero points of the next group"] = again(weight_z=planes["weight_z"].roll(-1, 1))
        weight = rule.weight()[0]
        if len(weight) == 4096:
            out["gate rows first in the file"] = torch.stack(weight.chunk(2), dim=1).flatten(0, 1)
        return out
    if key.startswith("Q19a"):
        out["high bits first"] = again(q=halves(planes["q"]))
        out["code minus 8"] = replace(rule, numbers=(rule.numbers % 16) - 8).weight()[0]
    elif key == "Q19b":
        out["high bits first"] = again(qw=halves(planes["qw"]))
        out["halves of sw exchanged"] = again(sw=planes["sw"].flip(-1))
    elif key == "Q19c":
        out["high bits first"] = again(q=halves(planes["q"]))
        scale = planes["scale"]
        out["scales in tiles"] = again(scale=scale.flatten(1)[:, place(*scale.shape[1:])])
    if rule.input_factor is not None:
        factor = rule.input_factor
        out["factor left out"] = replace(rule, input_factor=None).weight()[0]
        out["divided by the factor"] = replace(rule, input_factor=1 / factor).weight()[0]
        out["factors of the next input"] = replace(rule, input_factor=factor.roll(-1, 1)).weight()[0]
    if rule.turn_in:
        turned = rule.turned()
        out["no turn"] = replace(rule, turn_in=None).weight()[0]
        sorted_turn = by_sign_changes(turned)
        if rule.input_factor is not None:
            sorted_turn = sorted_turn * rule.input_factor[:, None]
            out["factor before the turn"] = turn(turned * rule.input_factor[:, None], *rule.turn_in)[0]
        out["turn by sign changes"] = sorted_turn[0]
    return out


def e8p_readings(planes: Planes, rule: Landing, reader: registry.Reader) -> dict[str, torch.Tensor]:
    """The open questions of E8P: order and sense of the signs, eight signs or seven and a shift, rounding."""
    sign = planes["weight_signs"]
    bit = torch.stack([sign // 2**n % 2 for n in range(8)], dim=-1)
    top = (bit * 2 ** torch.arange(7, -1, -1)).sum(-1).to(torch.uint8)
    parity = bit.clone()
    parity[..., 7] = bit[..., :7].sum(-1) % 2
    size = planes["weight_codebook_e8p"][planes["weight_idx"].long()]
    small = e4m3(planes["weight_s_rel"]).repeat_interleave(8, dim=2)[..., None]  # one for each table row
    signed = size * (1 - 2.0 * bit)
    shifted = ((size * (1 - 2.0 * parity) + bit[..., 7:] / 4) * small).flatten(-2)
    return {"signs from the highest bit": reader.slow({**planes, "weight_signs": top}, [0]).weight()[0],
            "0 is minus": -rule.weight()[0],
            "seven signs, parity and a shift": replace(rule, numbers=shifted).weight()[0],
            "rounded to whole numbers": replace(rule, numbers=rule.numbers.round()).weight()[0],
            "no turn": rule.turned()[0],
            "small scales of the next group": replace(rule, numbers=(signed * small.roll(-8, 2)).flatten(-2)).weight()[0]}


def same_codes(key: str, planes: Planes, rule: Landing, original: torch.Tensor) -> dict[str, float]:
    """The original written again with the stored scales: the share of stored values that come out."""
    if key == "Q13":
        return {"signs and rows": write_again.e8p_share(planes, original)}
    if rule.turn_in:
        return write_again.turn32_share(rule, original)
    zero = None
    if key == "Q21":
        zero = planes["weight_z"].transpose(1, 2).to(torch.float32).repeat_interleave(int4_groups.GROUP, dim=2)
        if zero.shape[1] == 4096:
            zero = torch.cat([zero[:, 0::2], zero[:, 1::2]], dim=1)
    return {"codes": write_again.int4_share(rule, original, zero)}


def prove(store: Store, key: str) -> bool:
    """Six experts of one set."""
    report, least = Report(key), dict[str, float]()
    for layer in samples.LAYERS:
        for expert in samples.EXPERTS:
            parts = samples.original(store, layer, expert)
            for bank, names in PARTS.items():
                stored, planes = load(store, key, layer, bank, expert)
                reader, original = registry.identify(stored, unproven=True), torch.cat([parts[name] for name in names])
                rule = reader.slow(planes, [0])
                weights = {"rule": rule.weight()[0]}
                weights |= e8p_readings(planes, rule, reader) if key == "Q13" else other_readings(key, planes, rule, reader)
                weights |= {name: other.weight()[0] for name, other in close_rivals(rule, len(names)).items()}
                same = same_codes(key, planes, rule, original)
                for name, share in same.items():
                    least[f"{bank} {name}"] = min(least.get(f"{bank} {name}", 1.0), share)
                for n, part in enumerate(names):
                    report.add(f"layer {layer:2} expert {expert:4}", part, "2" if key == "Q13" else "4", weights, original,
                               rule, lambda w, n=n, count=len(names): w.chunk(count)[n],
                               ", ".join(f"same {name} {100 * share:.2f}" for name, share in same.items()))
    print(f"{key}: least share of equal stored values in percent: "
          f"{ {name: round(100 * share, 2) for name, share in least.items()} }")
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
