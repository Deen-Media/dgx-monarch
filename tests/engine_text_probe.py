"""One rank of the text stage on the CPU. engine_rank_helpers.run_ranks starts it as a script; nothing imports it."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from dgx_monarch.engine.link import CpuLink
from dgx_monarch.engine.models.magi2.encoder_files import EncoderFiles
from dgx_monarch.engine.models.magi2.text_features import TextAsk, read_text
from rank_exit_helpers import leave

folder, rank, world = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(1)
results = []
with CpuLink(rank, world, f"file://{folder / 'meeting'}") as link:
    for job in json.loads((folder / "jobs.json").read_text()):
        encoder = EncoderFiles(Path(job["encoder"]), job["layers"])
        features, counts = read_text(TextAsk(job["prompt"]), encoder, torch.device("cpu"), 8 << 30, link=link)
        results.append({"digest": features.digest, "layers": list(counts.layers), "bytes": counts.reading.bytes,
                        "received": link.received_bytes, "type": str(features.rows.dtype)})
(folder / f"rank{rank}.json").write_text(json.dumps(results))
leave()
