"""Start engine ranks as CPU processes, and build expert choices with awkward loads."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import dgx_monarch

PROBE = Path(__file__).with_name("engine_rank_probe.py")
LIMIT_S = 240

# Rows per expert for 640 rows and 32 experts.
AWKWARD = [0, 1, 127, 128, 129, 255] + [0] * 26
CROWDED = [620] + [1] * 20 + [0] * 11  # the mean is 20 rows, the first expert has 31 times that


def run_ranks(folder: Path, world: int, jobs: list[dict]) -> list[list[dict]]:
    """Run the jobs on ``world`` processes and return the results as [rank][job]."""
    folder.mkdir(parents=True)
    (folder / "jobs.json").write_text(json.dumps(jobs))
    env = os.environ | {
        "PYTHONPATH": str(Path(dgx_monarch.__file__).resolve().parents[1]),
        "CUDA_VISIBLE_DEVICES": "",
        "GLOO_SOCKET_IFNAME": "lo",
        "OMP_NUM_THREADS": "1",
    }
    ranks = [
        subprocess.Popen(
            [sys.executable, str(PROBE), str(folder), str(rank), str(world)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        for rank in range(world)
    ]
    try:
        logs = [rank.communicate(timeout=LIMIT_S)[0] for rank in ranks]
    finally:
        for rank in ranks:
            if rank.poll() is None:
                rank.kill()
                rank.wait()
    assert [rank.returncode for rank in ranks] == [0] * world, "\n".join(logs)
    return [json.loads((folder / f"rank{rank}.json").read_text()) for rank in range(world)]


def seeded(seed: int, *shape: int):
    """Return random numbers that are the same in every process."""
    import torch

    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def forced_rows():
    """Return rows [640, 4 heads, 32] and a router that force AWKWARD and CROWDED loads.

    The router copies the row, so a row's largest channel names its expert.
    Heads 0 and 1 have the two loads; heads 2 and 3 have them in reverse.
    """
    import torch

    generator = torch.Generator().manual_seed(5)
    heads = []
    for loads in (AWKWARD, CROWDED, AWKWARD[::-1], CROWDED[::-1]):
        choice = torch.repeat_interleave(torch.arange(32), torch.tensor(loads))
        choice = choice[torch.randperm(len(choice), generator=generator)]
        noise = torch.randn((len(choice), 32), generator=generator)
        heads.append(noise.clamp(-3, 3) + 9.0 * torch.nn.functional.one_hot(choice, 32))
    return torch.stack(heads, dim=1), torch.eye(32).expand(4, 32, 32)


def forced_bank(hidden: int = 24):
    """Return gate, up and down for 4 heads of 32 experts of width 32, in BF16."""
    import torch

    generator = torch.Generator().manual_seed(6)
    shapes = ((4, 32, hidden, 32), (4, 32, hidden, 32), (4, 32, 32, hidden))
    return tuple((torch.randn(shape, generator=generator) * 0.2).to(torch.bfloat16) for shape in shapes)
