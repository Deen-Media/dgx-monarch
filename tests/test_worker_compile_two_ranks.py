"""One rank of two that cannot compile its DiT blocks (actor/worker_compile.py), over a real Gloo group.

``compile_dit`` wraps a model's blocks after the load, and a wrap can fail
part-way on one rank alone. The ranks then cross one flag before the sampler,
and both run every block of every model eager: the same path on both boxes, and
no rank waits for the other. tests/test_worker_compile.py covers one rank's own
undo and the agreement with its exchange replaced; here two processes make the
exchange, then run the models with a collective inside each block, as a sharded
render does. A rank left waiting fails the run: the group's timeout raises
there and the child records it.

This covers the wrap. torch traces a block on its first forward, inside the
render, and a failure there ends that render (docs/TROUBLESHOOTING.md #14).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rank_exit_helpers import ENDING

SRC = Path(__file__).resolve().parents[1] / "src"

_CHILD = '''
import copy, datetime, json, logging, os, pathlib, sys, types
rank, store, case, out, src = int(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3]), sys.argv[4], sys.argv[5]
sys.path.insert(0, src)
os.environ["DGXM_COMPILE_DIT"] = "1"
import torch
import torch.distributed as dist
from dgx_monarch.actor import worker_compile

lines = []
class Keep(logging.Handler):
    def emit(self, record):
        lines.append(record.getMessage())
worker_compile.log.addHandler(Keep())

class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Module()
        for name in ("gate", "up", "down"):
            setattr(self.mlp, name, torch.nn.Linear(4, 4))
    def forward(self, x):
        mlp = self.mlp
        x = x + mlp.down(torch.nn.functional.silu(mlp.gate(x)) * mlp.up(x))
        dist.all_reduce(x)  # the block's own collective, as a sharded attention makes
        return x / 2

def model(seed):
    torch.manual_seed(seed)
    dit = torch.nn.Module()
    dit.blocks = torch.nn.ModuleList(Block() for _ in range(3))
    return dit

def refuse(*_args, **_kwargs):
    raise RuntimeError("this block rejects compilation")

record = {"rank": rank, "error": None}
try:
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method="file://" + store,
                            timeout=datetime.timedelta(seconds=20))
    names = ["cond", "uncond"]
    models = {name: model(seed) for seed, name in enumerate(names)}
    plain = copy.deepcopy(models)
    if rank == 1 and case["fails"]:
        models[case["fails"]].blocks[1].compile = refuse  # part-way: block 0 is wrapped by then
    for dit in models.values():
        worker_compile.maybe_compile_dit(dit)
    record["failed_here"] = [name for name in names if worker_compile.compile_failed(models[name])]
    patchers = [types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=models[name])) for name in names]
    if case["agree"]:
        worker_compile.agree_on_compile(*patchers, 2)
    record["compiled"] = {name: [block._compiled_call_impl is not None for block in models[name].blocks]
                          for name in names}
    record["replaced"] = {name: ["forward" in vars(block.mlp) for block in models[name].blocks] for name in names}
    if case["fails"] and case["agree"]:  # everything is eager here, so nothing is traced
        x = torch.linspace(-1, 1, 8).reshape(2, 4)
        with torch.no_grad():
            for name in names:
                got = want = x
                for block, twin in zip(models[name].blocks, plain[name].blocks, strict=True):
                    got, want = block(got), twin(want)
                record[name + "_equal"] = torch.equal(got, want)
except Exception as exc:
    record["error"] = f"{type(exc).__name__}: {exc}"
record["lines"] = [line for line in lines if "ompile" in line]
pathlib.Path(out).write_text(json.dumps(record))
peer = pathlib.Path(out).with_name(f"rank{1 - rank}.json")
import time
deadline = time.monotonic() + 30
while time.monotonic() < deadline and not peer.exists():
    time.sleep(0.05)
''' + ENDING


def _two_ranks(tmp_path: Path, **case) -> list[dict]:
    child = tmp_path / "compile_child.py"
    child.write_text(_CHILD)
    outs = [tmp_path / f"rank{r}.json" for r in (0, 1)]
    logs = [(tmp_path / f"rank{r}.log").open("w") for r in (0, 1)]
    procs: list[subprocess.Popen] = []
    try:
        for r in (0, 1):
            procs.append(subprocess.Popen(
                [sys.executable, str(child), str(r), str(tmp_path / "store"), json.dumps(case), str(outs[r]), str(SRC)],
                stdout=logs[r], stderr=subprocess.STDOUT))
        for proc in procs:
            proc.wait(timeout=120)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        for log in logs:
            log.close()
    if missing := [str(out) for out in outs if not out.exists()]:
        pytest.fail(f"a rank wrote no record: {missing}: "
                    + " | ".join((tmp_path / f"rank{r}.log").read_text()[-1500:] for r in (0, 1)))
    records = [json.loads(out.read_text()) for out in outs]
    assert [record["error"] for record in records] == [None, None], records
    return records


NONE, ALL = [False] * 3, [True] * 3
PEER_LINE = "a rank could not compile its DiT blocks, so this rank runs every block eager too"


@pytest.mark.parametrize("fails", ["cond", "uncond"])
def test_one_rank_that_cannot_compile_leaves_both_ranks_eager(tmp_path, fails):
    """Every block of both models, on both ranks, and each rank's log says why; nobody waits."""
    healthy, failing = _two_ranks(tmp_path, fails=fails, agree=True)
    assert (healthy["failed_here"], failing["failed_here"]) == ([], [fails])
    for record in (healthy, failing):
        assert record["compiled"] == record["replaced"] == {"cond": NONE, "uncond": NONE}, record
        assert record["cond_equal"] and record["uncond_equal"], record  # as a model never compiled
        assert any(PEER_LINE in line for line in record["lines"]), record
    cause = "DiT block compile failed"
    assert any(cause in line and "rejects compilation" in line for line in failing["lines"]), failing
    assert not any(cause in line for line in healthy["lines"]), healthy


def test_two_ranks_that_compile_keep_their_blocks_compiled(tmp_path):
    for record in _two_ranks(tmp_path, fails=None, agree=True):
        assert record["compiled"] == {"cond": ALL, "uncond": ALL}, record
        assert not any(PEER_LINE in line for line in record["lines"]), record


def test_without_the_agreement_the_ranks_run_two_paths(tmp_path):
    """The negative control: the healthy rank stays compiled beside a peer whose model is eager."""
    healthy, failing = _two_ranks(tmp_path, fails="cond", agree=False)
    assert healthy["compiled"]["cond"] == ALL
    assert failing["compiled"]["cond"] == NONE
