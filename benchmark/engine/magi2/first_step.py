"""Scores variants of MAGI-2's network on one step of a real clip, in one walk over the weights.

    python -m benchmark.engine.magi2.first_step --help

It mixes a clip's last latents with known noise at a known level, runs the network once for every variant, and compares
each answer with noise minus clean. README.md in this folder explains the marks and the controls.
"""
from __future__ import annotations

import argparse
import resource
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from math import isfinite
from pathlib import Path
from typing import Any, NamedTuple

import torch

from dgx_monarch.engine.loop import FusedWeightSource
from dgx_monarch.engine.models.magi2.latents import picture_statistics, sound_statistics
from dgx_monarch.engine.models.magi2.published import PublishedWeights
from dgx_monarch.engine.models.magi2.sheet import Magi2Sheet, SamplerSheet
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights

from .. import guard, machine, records
from .estimate import Estimate, estimate
from .inputs import Given, Ready, TextFile, cut, prepare, read_clip
from .lockstep import Outcome, Walker, walk
from .scores import plain_controls, spread_of_rows, stream_marks
from .variants import read_variants

MODULE = "benchmark.engine.magi2.first_step"
USUAL_POINT = 10  # the screening level of chapter 1.4
MOST_HOURS = 8.0
A_VARIANT_FAILED = 1


class Prepared(NamedTuple):
    """Everything but the weights."""

    sheet: Magi2Sheet
    given: Given
    runs: list[Ready]
    expert_layers: list[int]


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry. Inputs are checked before anything is started."""
    parser = _parser()
    args = parser.parse_args(argv)
    if (args.weights is None) == (args.small_copy is None):
        parser.error("give either --weights or --small-copy")
    try:
        prepared = prepare_all(args)
        need = plan(args, prepared)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    def measure(run: guard.Run) -> None:
        if not _measure(run, prepared):
            raise SystemExit(A_VARIANT_FAILED)

    if args.device == "cpu":  # no GPU, so nothing to guard
        if args.check_only:
            return guard.OK
        args.out.mkdir(parents=True, exist_ok=True)
        measure(guard.Run(args, args.role, args.out, args.out, args.out / "no-watch.jsonl"))
        return guard.OK
    if not args.under_watch:
        print(need.say(), flush=True)
    return guard.run(MODULE, args, argv, guard.Need(need.memory, 3600 * MOST_HOURS), measure)


def _parser() -> argparse.ArgumentParser:
    parser = guard.parser(__doc__)
    parser.add_argument("--clips", type=Path, required=True, help="folder with clips.json and the latents")
    parser.add_argument("--clip", required=True, help="name of the clip")
    parser.add_argument("--text", type=Path, required=True, help="text features of the clip's caption")
    parser.add_argument("--other-text", type=Path, help="text features of another caption, for caption=other")
    parser.add_argument("--other-clip", help="name of another clip, for sound=other")
    parser.add_argument("--picture-statistics", type=Path, help="config.json of the picture encoder, for raw latents")
    parser.add_argument("--sound-statistics", type=Path, help="the model's sound statistics, for stored_latents=raw")
    parser.add_argument("--weights", type=Path, help="folder of the published weights")
    parser.add_argument("--small-copy", type=int, metavar="SEED", help="a control: the small copy with random weights")
    parser.add_argument("--variants", type=Path, help="file with one variant a line")
    parser.add_argument("--variant", action="append", default=[], help="one more variant: 'name: field=value,field=value'")
    parser.add_argument("--base", default="", help="fields that stand under every variant")
    parser.add_argument("--points", type=int, nargs="+", default=[USUAL_POINT], help="grid points of the 16 steps")
    parser.add_argument("--seed", type=int, default=1, help="seed of the noise")
    parser.add_argument("--cells", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), help="cut a piece of this size out")
    parser.add_argument("--slices", type=int, help="take only the first slices")
    parser.add_argument("--cut-from", choices=("centre", "corner"), default="centre", help="where --cells lies")
    parser.add_argument("--expert-layers", type=int, nargs="+", help="layers whose expert loads go into the record")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser


def prepare_all(args: argparse.Namespace) -> Prepared:
    """Read and check every input, and mix the noise in for each variant at each level."""
    lines = [*(args.variants.read_text(encoding="utf-8").splitlines() if args.variants else ()), *args.variant]
    variants = read_variants(lines, args.base)
    if len(set(args.points)) != len(args.points) or not set(args.points) <= set(range(SamplerSheet().steps)):
        raise ValueError(f"the grid points are different numbers from 0 to {SamplerSheet().steps - 1}")
    text, whole = TextFile(args.text), read_clip(args.clips, args.clip)
    sheet = Magi2Sheet()
    if args.small_copy is not None:
        sheet = replace(SMALL, picture_channels=len(whole.picture), sound_channels=len(whole.sound),
                        text_channels=text.channels)
    piece = (sheet, tuple(args.cells) if args.cells else None, args.slices, args.cut_from)
    given = Given(
        sheet, cut(whole, *piece), text,
        TextFile(args.other_text) if args.other_text else None,
        picture_statistics(args.picture_statistics.read_bytes()) if args.picture_statistics else None,
        sound_statistics(args.sound_statistics.read_bytes()) if args.sound_statistics else None, args.seed,
        cut(read_clip(args.clips, args.other_clip), *piece).sound if args.other_clip else None)
    given.check()
    routed = [layer for layer in range(sheet.layers) if not sheet.is_dense(layer)]
    layers = args.expert_layers or sorted({routed[0], routed[len(routed) // 2], routed[-1]})
    if not set(layers) <= set(routed):
        raise ValueError(f"the layers with experts are {routed[0]} to {routed[-1]}")
    return Prepared(sheet, given, [prepare(given, variant, point) for point in args.points for variant in variants], layers)


def plan(args: argparse.Namespace, prepared: Prepared) -> Estimate:
    """Estimate the walk from the sizes alone."""
    packed = sum(path.stat().st_size for path in args.weights.glob("*.safetensors")) if args.weights else 0
    return estimate(prepared.sheet, max(len(run.features) for run in prepared.runs), len(prepared.runs), packed)


def _measure(run: guard.Run, prepared: Prepared) -> bool:
    """Walk, score and write the record. Returns whether every variant gave an answer."""
    args, started = run.args, time.time()
    device = torch.device(args.device)
    if args.weights is None:
        return _walk_and_write(run, prepared, RandomWeights(prepared.sheet, args.small_copy), device, started)
    with PublishedWeights(args.weights, prepared.sheet, device) as weights:
        return _walk_and_write(run, prepared, weights, device, started)


def _walk_and_write(
    run: guard.Run, prepared: Prepared, source: FusedWeightSource, device: torch.device, started: float
) -> bool:
    args, runs = run.args, prepared.runs
    log = LayerLog(prepared.sheet.layers)
    outcomes, weights = walk(runs, prepared.sheet, source, device, log)
    samples = [_result(ready, outcome, prepared) for ready, outcome in zip(runs, outcomes, strict=True)]
    for sample in samples:
        print(_line(sample), flush=True)
    clip = prepared.given.clip
    summary = {
        "weights": weights.identity, "sheet": asdict(prepared.sheet),
        "clip": {"name": clip.name, "file_sha256": clip.file_sha256, "caption_sha256": clip.caption_sha256,
                 "picture": list(clip.picture.shape), "sound": list(clip.sound.shape), "frames": clip.frames,
                 "seconds": clip.seconds},
        "text_notes": prepared.given.text.notes,
        "scores": [{"name": each["name"], "point": each["point"], "failed": each["failed"],
                    **{stream: each[stream] and each[stream]["score"] for stream in ("picture", "sound")}}
                   for each in samples],
        "seconds_reading": weights.seconds, "tensors_read": weights.reads,
        "seconds_running": sum(outcome.seconds for outcome in outcomes), "layers": log.rows,
        "most_memory_of_process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "most_memory_of_torch": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
    }
    path = run.record("magi2-first-step", records.settings_of(args), samples, summary, started)
    print(f"record: {path.name}", flush=True)
    return all(outcome.failed is None for outcome in outcomes)


class LayerLog:
    """Prints and keeps a few numbers after each layer, so that a state that explodes is seen at once."""

    def __init__(self, layers: int) -> None:
        self.rows: list[dict[str, Any]] = []
        self._layers, self._ran = layers, 0.0

    def __call__(self, layer: int, walkers: Sequence[Walker], reading_s: float) -> None:
        """Note the times, the free memory, and the size of every stream of every variant."""
        ran = sum(walker.outcome.seconds for walker in walkers)
        free = machine.memory().get("MemAvailable", 0)
        self.rows.append({"layer": layer, "seconds_reading": reading_s, "seconds_running": ran - self._ran,
                          "memory_available": free})
        print(f"layer {layer} of 0 to {self._layers - 1}: read {reading_s:.1f} s, ran {ran - self._ran:.1f} s, "
              f"{free / machine.GIB:.0f} GiB free", flush=True)
        self._ran = ran
        for walker in walkers:
            sizes = walker.outcome.sizes
            said = walker.outcome.failed or "  ".join(f"{size:10.4g}" for size in sizes[layer])
            print(f"    {_title(walker.ready):<44} {said}", flush=True)


def _title(ready: Ready) -> str:
    return f"{ready.variant.name}, point {ready.point}"


def _result(ready: Ready, outcome: Outcome, prepared: Prepared) -> dict[str, Any]:
    """Everything that the record says about one variant at one level."""
    variant, answer = ready.variant, outcome.answer
    found: dict[str, Any] = {
        "name": variant.name, "point": ready.point, "fields": variant.facts(),
        "choices": variant.choices.text(whole=True), "around": variant.around.text(whole=True),
        "caption": variant.caption, "sound_of": variant.sound, "picture_rows": variant.picture_rows, "stored_latents": variant.stored_latents,
        **ready.facts, "failed": outcome.failed, "seconds": outcome.seconds,
        "stream_sizes_by_layer": [[size if isfinite(size) else None for size in sizes] for sizes in outcome.sizes],
        "expert_loads": {str(layer): spread_of_rows(outcome.loads[layer])
                         for layer in prepared.expert_layers if layer in outcome.loads},
    }
    parts = prepared.given.clip.picture.shape[1]
    first = 0
    for name, truth in (("picture", ready.picture), ("sound", ready.sound)):
        count, channels = truth.clean.shape
        found[name] = None if answer is None else stream_marks(
            answer[first : first + count, :channels], truth.clean, truth.noise, parts)
        found[f"{name}_without_a_network"] = plain_controls(truth.given, truth.clean, truth.noise)
        first += count
    return found


def _line(sample: dict[str, Any]) -> str:
    """One line of the table at the end."""
    title = f"{sample['name']}, point {sample['point']}"
    if sample["failed"]:
        return f"{title:<48} failed: {sample['failed']}"
    told = []
    for stream in ("picture", "sound"):
        marks, plain = sample[stream], sample[f"{stream}_without_a_network"]
        told.append(f"{stream} score {_number(marks['score'])} cosine {_number(marks['cosine'])} size "
                    f"{_number(marks['size'])} best {_number(marks['score_at_best_factor'])} "
                    f"(input alone {_number(plain['input_at_best_factor'])})")
    return f"{title:<48} {'; '.join(told)}"


def _number(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


if __name__ == "__main__":
    sys.exit(main())
