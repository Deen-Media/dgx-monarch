"""Fleet job assembly, one job dict per conditioning entry or prompt line, and the jobs' one progress bar."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .. import capacity_reply
from . import residency_record

MAX_FLEET_JOBS = 1024
MAX_FLEET_SEED = 0xFFFFFFFFFFFFFFFF


class WaveResidency:
    """Publish a conditional base only once every local actor holds it.

    Fleet always loads the request model in cond, whatever slot its loader
    used. A short wave leaves other local actors untouched. They count only
    if the whole box was already known to hold this same base.
    """

    def __init__(self, local: tuple[int, ...], width: int, model: dict, handle: Any):
        self.model = model
        self.handle = handle
        self.stamp = capacity_reply.setup_stamp(handle)
        self.targets = {i for i in local if i < width}
        self.complete = len(local) == len(self.targets)
        self.confirmed: set[int] = set()
        self.token: residency_record.Dispatch | None = None

    def dispatch(self, index: int) -> None:
        if index in self.targets and self.token is None:
            self.complete = self.complete or residency_record.held(
                self.model.get("unet_name"), options=self.model.get("options"), fleet=self.handle)
            with residency_record.publication() as owner:
                self.token = residency_record.dispatched(
                    {"cond": self.model}, independent=True, owner=owner, fleet=self.handle)

    def confirm(self, index: int, result: dict) -> None:
        # The sample result carries no world. This path always sets up
        # independent world-one groups and verifies that setup at settlement.
        if index in self.targets and capacity_reply.actor_matches(
                self.handle, index, result.get("host"), result.get("rank"), 1):
            self.confirmed.add(index)

    def finish(self) -> None:
        if (self.complete and self.confirmed == self.targets
                and self.stamp == capacity_reply.setup_stamp(self.handle)):
            residency_record.settled(self.token)
        else:
            residency_record.failed(self.token)


def step_bar(steps: int, jobs: int) -> Callable[[int], Callable[[dict], None]]:
    """One ComfyUI progress bar over every job's steps.

    Returns a function that takes a job's index and gives that job's step
    callback. Several jobs step at once, each on its own thread.
    """
    try:
        from comfy.utils import ProgressBar

        bar = ProgressBar(steps * jobs)
    except Exception:
        bar = None
    done = [0] * jobs

    def on_step(job: int) -> Callable[[dict], None]:
        def step(msg: dict) -> None:
            done[job] = msg.get("step", 0)
            if bar is not None:
                bar.update_absolute(sum(done), steps * jobs)
        return step

    return on_step


def build_jobs(prompts_text: str, positive_list, negative_list, base_seed: int):
    """Assemble one job dict (positive, text, negative, seed) per job.

    Conditioning-list jobs come first, then prompt lines, which carry their raw
    ``text`` and a None ``positive`` until the caller encodes them.
    """
    jobs = []
    for cond in positive_list or []:
        jobs.append({"positive": cond, "text": None})
        if len(jobs) > MAX_FLEET_JOBS:
            raise ValueError(
                f"fleet: more than {MAX_FLEET_JOBS} jobs exceeds the per-prompt limit")
    for line in (prompts_text or "").splitlines():
        line = line.strip()
        if line:
            jobs.append({"positive": None, "text": line})
            if len(jobs) > MAX_FLEET_JOBS:
                raise ValueError(
                    f"fleet: more than {MAX_FLEET_JOBS} jobs exceeds the per-prompt limit")
    if len(jobs) > MAX_FLEET_JOBS:
        raise ValueError(
            f"fleet: {len(jobs)} jobs exceeds the per-prompt limit of {MAX_FLEET_JOBS}")
    negatives = list(negative_list or [])
    if len(negatives) > 1 and len(negatives) != len(jobs):
        raise ValueError(
            f"negative list has {len(negatives)} entries but there are {len(jobs)} "
            "jobs; provide one negative (broadcast) or exactly one per job")
    if isinstance(base_seed, bool) or not isinstance(base_seed, int):
        raise ValueError(f"fleet: noise_seed must be an integer, got {type(base_seed).__name__}")
    if base_seed < 0 or base_seed > MAX_FLEET_SEED:
        raise ValueError(f"fleet: noise_seed {base_seed} is outside 0..{MAX_FLEET_SEED}")
    if jobs and base_seed + len(jobs) - 1 > MAX_FLEET_SEED:
        raise ValueError(
            f"fleet: seed span {base_seed}..{base_seed + len(jobs) - 1} exceeds 0..{MAX_FLEET_SEED}"
        )
    for i, job in enumerate(jobs):
        job["negative"] = negatives[i] if len(negatives) > 1 else (
            negatives[0] if negatives else None)
        job["seed"] = base_seed + i
    return jobs
