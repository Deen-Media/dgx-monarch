"""A17: how long the text stage takes, how much memory, and how near it comes to features made elsewhere.

It reads the real text encoder, layer by layer from its published files, for each
text of a folder of test clips. That folder holds clips.json with a caption for
each name, and text-NAME.safetensors with the features of that caption.

    python -m benchmark.engine.a17_text --role head --encoder FOLDER --clips FOLDER --out DIR

The bounds were set on 1 January 2027, before any BF16 features of this stage
were compared with the stored ones. The stored features were calculated in BF16
on a CPU. The distance between them and an FP32 calculation of this stage on a
CPU is the size of BF16's rounding in this encoder:

    text      over all rows   largest of a single row
    motion         0.0109            0.0275
    speech         0.0106            0.0413
    music          0.0115            0.0503
    pottery        0.0107            0.0248

Another BF16 calculation is expected to have another rounding of the same size. If
each is that far from FP32, the two are at most twice as far from each other:
0.023 over all rows and 0.10 for a single row. A distance is the norm of the
difference over the norm of the stored rows. A result outside is a fault to be
found, and no reason for a wider bound. The bounds are narrow enough to find a
wrong choice: for the text "speech" the output of the layer before the right one
lies 0.24 from the stored rows, and that of the layer behind it 0.37.

Measured later: the GPU's rows lie 0.0096 to 0.0122 from FP32 over all rows, as
expected, and at most 0.0605 for a single row, which is more than the table has.
The largest errors are often in the first row or in a row with a small norm.

The stored features come from the same layer code as this stage, so they say
nothing about that code. That was compared with the public library apart from
this script, on small random weights only.
"""
from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import guard, records

OVERALL, ONE_ROW = 0.023, 0.10
TEXTS = ("motion", "speech", "music", "pottery")


def distances(found: Any, stored: Any) -> tuple[float, float]:
    """Return the relative distance over all rows, and the largest of a single row."""
    apart, whole = (found.double() - stored.double()).norm(dim=1), stored.double().norm(dim=1)
    return float(apart.norm() / whole.norm()), float((apart / whole).max())


def measure(run: guard.Run) -> None:
    """Make the features of each text once, and write one record for each."""
    import torch

    from dgx_monarch.engine.models.magi2.encoder_files import EncoderFiles
    from dgx_monarch.engine.models.magi2.text_features import TextAsk, read_text, stored_features

    args, device = run.args, torch.device("cuda")
    begin = time.perf_counter()
    encoder = EncoderFiles(args.encoder)
    opened = time.perf_counter()
    torch.ones(1, device=device).add_(1)
    torch.cuda.synchronize()
    warm_up = {"opening_s": opened - begin, "first_kernel_s": time.perf_counter() - opened}
    captions = json.loads((args.clips / "clips.json").read_text(encoding="utf-8"))
    outside = []
    for name in args.texts:
        ask, started = TextAsk(captions[name]["caption"]), time.time()
        stored = stored_features(args.clips / f"text-{name}.safetensors", ask, encoder)
        torch.cuda.reset_peak_memory_stats()
        found, counts = read_text(ask, encoder, device, args.allow_gib * guard.GIB)
        overall, one_row = distances(found.rows, stored.rows)
        passed = overall <= OVERALL and one_row <= ONE_ROW
        reading, slots = counts.reading, counts.slots * encoder.slot_bytes
        summary = {
            "rows": len(found.kept), "digest": found.digest, "overall": overall, "one_row": one_row, "passed": passed,
            "whole_s": counts.whole_s, "read_s": reading.read_s, "work_s": counts.work_s, "waited_s": reading.waited_s,
            "buffers_s": reading.buffers_s, "gb_per_s": reading.bytes / reading.read_s / 1e9, "bytes_read": reading.bytes,
            "slot_bytes": slots, "gpu_bytes": torch.cuda.max_memory_allocated(),
            "peak_bytes": slots + torch.cuda.max_memory_allocated()}
        run.record(f"a17-{name}", {**records.settings_of(args), "text": name, "slots": counts.slots, **found.record},
                   [counts.whole_s], summary, started, warm_up)
        print(f"{name:<8} {len(found.kept):>4} rows  {counts.whole_s:6.2f} s: reading {reading.read_s:5.2f} at "
              f"{summary['gb_per_s']:.2f} GB/s, work {counts.work_s:5.2f}, waited {reading.waited_s:5.2f}   "
              f"{summary['peak_bytes'] / guard.GIB:.2f} GiB   distance {overall:.4f}, one row {one_row:.4f}   "
              f"{'PASS' if passed else 'MISS'}", flush=True)
        if not passed:
            outside.append(name)
    if outside:
        raise SystemExit(f"outside of {OVERALL} over all rows or {ONE_ROW} for one: {', '.join(outside)}")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments and run under the guard."""
    parser = guard.parser(__doc__)
    parser.add_argument("--encoder", type=Path, required=True, help="folder of the published text encoder")
    parser.add_argument("--clips", type=Path, required=True, help="folder with clips.json and the stored features")
    parser.add_argument("--texts", nargs="+", default=list(TEXTS), help="which texts of clips.json")
    parser.add_argument("--allow-gib", type=int, default=8, help="memory that the text stage may take")
    args = parser.parse_args(argv)
    return guard.run("benchmark.engine.a17_text", args, argv,
                     guard.Need(args.allow_gib * guard.GIB, 120 + 60 * len(args.texts)), measure)


if __name__ == "__main__":
    raise SystemExit(main())
