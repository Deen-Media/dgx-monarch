#!/usr/bin/env python3
"""Prove FITQ 2.0 on the sample experts, and every code that the files use.

    prove_fitq.py [Q26a] [Q26b] [Q27] [dense] [codes]

``codes`` takes one more expert or matrix for each code that the six sample
experts do not meet. Wrong readings are made by rearranging the stored words.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import torch

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import samples  # noqa: E402
from fetch import Store  # noqa: E402
from report import Report, band_for, close_rivals  # noqa: E402

from dgx_monarch.engine.formats import fitq  # noqa: E402
from dgx_monarch.engine.formats.reader import Landing, Stored  # noqa: E402
from dgx_monarch.engine.models.magi2.weight_sets import FORMAT_WORD  # noqa: E402

FOLDER = {"Q26a": "2.25bpw", "Q26b": "1.35bpw"}
PER_HEAD = samples.PER_HEAD
LOCAL = {"w13": "gate_up", "w2": "down"}


class Case:
    """The stored parts of one matrix, and its name in the report."""

    def __init__(self, title: str, code: str, unit: float, streams: torch.Tensor, s_row: torch.Tensor,
                 sign: torch.Tensor) -> None:
        self.title, self.code, self.unit = title, code, unit
        self.streams, self.s_row, self.sign = streams, s_row, sign.reshape(1, -1)

    def landing(self, streams: torch.Tensor | None = None, sign: torch.Tensor | None = None) -> Landing:
        """The plain reader, perhaps on rearranged words."""
        return fitq.land(self.streams if streams is None else streams, self.code, self.unit, self.s_row,
                         self.sign if sign is None else sign)

    def readings(self) -> dict[str, Landing]:
        """The rule and its rivals (S-FMT-47 and the marks that the text leaves to the container)."""
        words, (count, out, last) = fitq.CODES[self.code].words, self.streams.shape
        tiles = self.streams.unflatten(2, (-1, words))
        wide = self.sign.to(torch.int64) & 0xFFFFFFFF
        mirrored = torch.stack([(wide >> n & 1) << 31 - n for n in range(32)]).sum(0)
        return {
            "rule": self.landing(),
            "word number before tile": self.landing(
                self.streams.unflatten(2, (words, -1)).transpose(2, 3).flatten(2)),
            "input blocks before output blocks": self.landing(
                self.streams.reshape(count, last // words, out, words).transpose(1, 2).flatten(2)),
            "words of a tile from the end": self.landing(tiles.flip(-1).flatten(2)),
            "signs highest bit first": self.landing(sign=mirrored),
        }


def judge_case(report: Report, case: Case, parts: dict[str, torch.Tensor], kind: str = "") -> None:
    """Judge each part of a matrix on its own. ``parts`` are originals stacked along the outputs."""
    read = case.readings()
    read |= close_rivals(read["rule"], len(parts))
    if case.code in ("fq5", "fq5p5"):  # whole numbers, but too large for INT8
        plain = read["rule"]
        read["numbers one higher"] = replace(plain, numbers=plain.numbers + 1)
    weight = {name: landing.weight()[0] for name, landing in read.items()}
    weight["not turned"] = read["rule"].turned()[0]
    for n, part in enumerate(parts):
        report.add(f"{case.title} {case.code}", f"{kind or part} {case.code}", band_for(float(case.code[2:].replace("p", "."))), weight,
                   torch.cat(list(parts.values())), read["rule"], lambda w, n=n: w.chunk(len(parts))[n])


def parts_of(original: dict[str, torch.Tensor], which: str) -> dict[str, torch.Tensor]:
    """The originals of one matrix by part."""
    names = ("gate", "up") if which == "w13" else ("down",)
    return {name: original[name].float() for name in names}


def one_bank(store: Store, key: str, layer: int, expert: int, which: str) -> Case:
    """An expert of a set with one code for a bank."""
    file, head = f"{FOLDER[key]}/moe_layer_{layer:02d}.safetensors", expert // PER_HEAD
    name, local = f"block.layers.{layer}.mlp.heads.{head}.{which}", expert % PER_HEAD
    header, marker = store.header(key, file), store.marker(key, file, f"{name}.comfy_quant")
    if not fitq.matches(Stored.collect(name, header.tensors, marker=marker, metadata=header.metadata, file=file)):
        raise ValueError(f"the reader does not know {name}")
    return Case(f"{key} layer {layer} expert {expert}", marker["code"], marker["unit"],
                store.tensor(key, file, f"{name}.streams", local), store.tensor(key, file, f"{name}.s_row", local),
                store.tensor(key, file, f"{name}.sign_in"))


def one_slot(store: Store, layer: int, expert: int, which: str) -> Case:
    """An expert of the set that chooses the code for each expert."""
    key, file = "Q27", f"experts/layer_{layer:02d}.safetensors"
    header = store.header(key, file)
    if not fitq.matches_per_expert(
            Stored.collect(which, header.tensors, metadata=header.metadata, file=file, model=FORMAT_WORD)):
        raise ValueError(f"the reader does not know {which}")
    code, slot = fitq.slot_of(store.tensor(key, file, f"{which}.code"), expert)
    return Case(f"{key} layer {layer} expert {expert} slot {slot}", code, fitq.CODES[code].unit,
                store.tensor(key, file, f"{which}.{code}", slot), store.tensor(key, file, f"{which}.s_row", expert),
                store.tensor(key, file, f"{which}.sign_in", expert // PER_HEAD))


def dense(store: Store, key: str, name: str, rows: int) -> tuple[Case, torch.Tensor]:
    """The first ``rows`` outputs of a dense matrix, and their original."""
    file, layer = f"{FOLDER[key]}/core.safetensors", int(name.split(".")[2])
    header, marker = store.header(key, file), store.marker(key, file, f"{name}.comfy_quant")
    if not fitq.matches(Stored.collect(name, header.tensors, marker=marker, metadata=header.metadata, file=file)):
        raise ValueError(f"the reader does not know {name}")
    case = Case(f"{key} {name} first {rows}", marker["code"], marker["unit"],
                store.tensor(key, file, f"{name}.weight", (0, rows // 16))[None],
                store.tensor(key, file, f"{name}.weight_scale", (0, rows))[None],
                store.tensor(key, file, f"{name}.weight_sign_in"))
    return case, store.tensor("ORIG", samples.original_file(layer), f"{name}.weight", (0, rows)).float()


def expert_part(store: Store, layer: int, expert: int, which: str) -> dict[str, torch.Tensor]:
    """The original of only one matrix of an expert."""
    bank = store.tensor("ORIG", samples.original_file(layer), samples.bank(layer, LOCAL[which]), expert)[0].float()
    return dict(zip(("gate", "up"), bank.chunk(2), strict=True)) if which == "w13" else {"down": bank}


def missing_codes(store: Store, report: Report) -> None:
    """One expert of Q27 for each code and matrix in layer 20, and the 1.5 bit bank of Q26b."""
    file = "experts/layer_20.safetensors"
    for which in ("w13", "w2"):
        code = store.tensor("Q27", file, f"{which}.code")
        for number in sorted(set(code.tolist())):
            # The middle one, so that the count of experts before it is put to the test.
            places = (code == number).nonzero()[:, 0]
            expert = int(places[len(places) // 2])
            judge_case(report, one_slot(store, 20, expert, which), expert_part(store, 20, expert, which))
    judge_case(report, one_bank(store, "Q26b", 12, 2504, "w2"), expert_part(store, 12, 2504, "w2"))


def dense_codes(store: Store, report: Report) -> None:
    """One dense matrix for each code of both sets."""
    for key, folder in FOLDER.items():
        file, seen = f"{folder}/core.safetensors", set()
        header = store.header(key, file)
        names = [n.removesuffix(".comfy_quant") for n in header.tensors if n.endswith(".comfy_quant")]
        for name in sorted(names, key=lambda n: (n != samples.DENSE, int(n.split(".")[2]), n)):
            entry, inputs = header.tensors[f"{name}.weight"], header.tensors[f"{name}.weight_sign_in"].shape[0] * 32
            words = entry.shape[1] * 16 // inputs
            if words in seen:
                continue
            seen.add(words)
            case, original = dense(store, key, name, 6144 if name == samples.DENSE else 256)
            judge_case(report, case, {"dense": original}, f"{key} dense")


def main() -> int:
    """Run the chosen parts."""
    store, chosen = Store(), sys.argv[1:] or ["Q26a", "Q26b", "Q27", "dense", "codes"]
    before, good = store.ledger.total(), True
    for key in chosen:
        report = Report(key)
        if key in ("dense", "codes"):
            (dense_codes if key == "dense" else missing_codes)(store, report)
        else:
            for layer in samples.LAYERS:
                for expert in samples.EXPERTS:
                    original = samples.original(store, layer, expert)
                    for which in LOCAL:
                        case = (one_slot(store, layer, expert, which) if key == "Q27" else
                                one_bank(store, key, layer, expert, which))
                        judge_case(report, case, parts_of(original, which))
        good &= report.end()
    print(f"all users since this start {(store.ledger.total() - before) / 1e6:.2f} MB")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
