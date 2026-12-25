"""A cancel beside data parallelism: each data-parallel group agrees within itself (actor/cancel_agreement.py).

Under uly2+dp2 or cfg2+dp2 at world 4, and uly2+cfg2+dp2 at world 8, each
data-parallel group samples its own slice, its ranks step-locked by the model
calls' own collectives over their sequence and cfg groups, and an adaptive
sampler can take another number of steps in each group. So the per-step cancel
crossing runs over that group alone: every rank of the cancelled group stops at
the same step, and the other group neither waits on it nor stops.

One process per rank joins one gloo group on the CPU and builds xFuser's own
groups with the call the Worker makes, as tests/test_cond_batch_agreement_four_ranks.py
does. Each step makes the call's own all-gathers over its groups, then the step
callback reads the cancel. In data-parallel group 0 the driver's cancel lands
on one rank at step 2 and on each other rank one step after the one before it;
group 1 is never cancelled and takes a different number of steps.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import xfuser.core.distributed  # noqa: F401  (a required dependency: a skip would hide the agreement in CI)

import rank_port_helpers
from rank_exit_helpers import ENDING

SRC = Path(__file__).resolve().parents[1] / "src"
STEPS = [8, 6]  # each data-parallel group's steps, as two slices under an adaptive sampler can take
WAIT_S = 8

_RANK = r"""
import datetime, json, os, sys, threading, time
from types import SimpleNamespace

rank, port, scenario = int(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
topology = scenario["topology"]
world = scenario["world"]
os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", port

import torch
import torch.distributed as dist

# xFuser binds a CUDA device, by a name it takes at import; this runs on the CPU.
torch.cuda.set_device = lambda *args, **kwargs: None
from xfuser.core.distributed import (
    get_cfg_group,
    get_data_parallel_rank,
    get_sp_group,
    init_distributed_environment,
    initialize_model_parallel,
)

dist.init_process_group("gloo", rank=rank, world_size=world,
                        timeout=datetime.timedelta(seconds=scenario["init_s"]))
init_distributed_environment(rank=rank, world_size=world, local_rank=0, backend="gloo")
sp = int(topology.get("ulysses", 1)) * int(topology.get("ring", 1))
cfg = int(topology.get("cfg", 1))
initialize_model_parallel(
    data_parallel_degree=int(topology.get("dp", 1)),
    sequence_parallel_degree=sp,
    classifier_free_guidance_degree=cfg,
    ulysses_degree=int(topology.get("ulysses", 1)),
    ring_degree=int(topology.get("ring", 1)),
    backend="gloo",
)

from dgx_monarch.actor import cancel_agreement
from dgx_monarch.actor.sampling import RenderCancelledError, make_progress_callback

# The groups a model call gathers over: the sequence group in each block, the cfg group at its end.
call_groups = [group().device_group for degree, group in ((sp, get_sp_group), (cfg, get_cfg_group)) if degree > 1]
inner = 0  # this rank's place among the ranks that share its model calls
for group in reversed(call_groups):
    inner = inner * dist.get_world_size(group) + dist.get_rank(group)
dp_rank = get_data_parallel_rank()
steps = scenario["steps"][dp_rank]
# Group 0: the cancel lands at step 2 on one rank and a step later on each next one.
cancel_at = (2 + inner) if dp_rank == 0 else None

event = threading.Event()
if scenario["agree"]:
    cancel_agreement.bind(event, SimpleNamespace(topology=topology, world=world))
callback, _finish = make_progress_callback(None, steps, event)
record = {"rank": rank, "dp_rank": dp_rank, "inner": inner}
step = -1
try:
    for step in range(steps):
        # The model call's own collectives, over the ranks that share it.
        for group in call_groups:
            got = [torch.zeros(1) for _ in range(dist.get_world_size(group))]
            dist.all_gather(got, torch.ones(1), group=group)
        if cancel_at is not None and step == cancel_at:
            event.set()
        callback(step, None, None, steps)
    record["stopped_at"] = "finished"
except RenderCancelledError:
    record["stopped_at"] = step
except Exception as exc:
    record["stopped_at"] = "waited: " + type(exc).__name__
# A Worker whose render ended waits for its next request, in no collective.
open(os.path.join(scenario["done_dir"], "done-%d" % rank), "w").close()
deadline = time.monotonic() + scenario["wait_s"]
while time.monotonic() < deadline and not all(
        os.path.exists(os.path.join(scenario["done_dir"], "done-%d" % peer)) for peer in range(world)):
    time.sleep(0.05)
print(json.dumps(record), flush=True)
""" + ENDING


def _run(tmp_path: Path, topology: dict, agree: bool, init_s: int) -> list[dict]:
    env = {**os.environ, "PYTHONPATH": str(SRC), "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
    attempt = 0
    world = topology["ulysses"] * topology["ring"] * topology["cfg"] * topology["dp"]

    def argv_for(port: str) -> list[list[str]]:
        nonlocal attempt
        attempt += 1
        done_dir = tmp_path / f"attempt-{attempt}"
        done_dir.mkdir(parents=True, exist_ok=True)
        scenario = {"topology": topology, "world": world, "agree": agree, "steps": STEPS, "init_s": init_s,
                    "wait_s": WAIT_S, "done_dir": str(done_dir)}
        payload = json.dumps(scenario)
        return [[sys.executable, "-c", _RANK, str(rank), port, payload] for rank in range(world)]

    outputs = rank_port_helpers.run_ranks(argv_for, env=env, timeout=init_s + 90)
    reports = [json.loads(out.strip().splitlines()[-1]) for out in outputs]
    return sorted(reports, key=lambda report: report["rank"])


LAYOUTS = {
    "uly2+dp2": {"ulysses": 2, "ring": 1, "cfg": 1, "dp": 2, "fsdp": False},
    "cfg2+dp2": {"ulysses": 1, "ring": 1, "cfg": 2, "dp": 2, "fsdp": False},
    "uly2+cfg2+dp2": {"ulysses": 2, "ring": 1, "cfg": 2, "dp": 2, "fsdp": False},
}


@pytest.mark.parametrize("name", sorted(LAYOUTS))
def test_the_cancelled_group_stops_at_one_step_and_the_other_group_runs_on(tmp_path, name):
    reports = _run(tmp_path, LAYOUTS[name], agree=True, init_s=120)
    group0 = [report for report in reports if report["dp_rank"] == 0]
    group1 = [report for report in reports if report["dp_rank"] == 1]
    size = LAYOUTS[name]["ulysses"] * LAYOUTS[name]["cfg"]
    assert sorted(report["inner"] for report in group0) == list(range(size)), reports
    assert len(group1) == size, reports
    # Every rank of the cancelled group stops at the first rank's step, the late ones included.
    assert [report["stopped_at"] for report in group0] == [2] * size, reports
    # The other group takes its own number of steps and never waits on the first.
    assert [report["stopped_at"] for report in group1] == ["finished"] * size, reports


def test_without_the_agreement_the_late_rank_of_the_group_waits_in_its_next_collective(tmp_path):
    """The shape before: the early rank stops, its partner enters the next step's all-gather alone."""
    reports = _run(tmp_path, LAYOUTS["uly2+dp2"], agree=False, init_s=10)
    group0 = sorted((report for report in reports if report["dp_rank"] == 0), key=lambda r: r["inner"])
    assert group0[0]["stopped_at"] == 2, reports
    assert str(group0[1]["stopped_at"]).startswith("waited"), reports
