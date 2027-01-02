"""One rank of an engine run on the CPU, for the engine's link and loop tests.

Reads jobs.json from its folder, runs every job in order, and writes what each
one gave to rank<N>.json. Started by tests/engine_rank_helpers.py as a script;
it runs its ranks as soon as it is loaded, so nothing imports it. The ranks meet
over ``CpuLink``, or with ENGINE_TEST_LINK over the link of the cable.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from dgx_monarch.engine import ops
from dgx_monarch.engine.link import CpuLink, Link, NoLink, part_range
from dgx_monarch.engine.loop import ROUTED_ROWS, Cancelled, ExpertHead, StepDone, Work, run_steps
from dgx_monarch.engine.models.tiny import TinyClip, TinyConfig, TinyJob
from dgx_monarch.engine.models.tiny import forward as tiny
from engine_cable_helpers import join_as_told
from engine_rank_helpers import forced_bank, forced_rows, seeded
from rank_exit_helpers import leave


def _model(job: dict, rank: int) -> tuple:
    """Return the clip that a job names, and how many layers it has."""
    if "streamed" in job:  # a small MAGI-2 on published files, with the banks of this rank's heads from slots
        from engine_source_helpers import streamed_clip

        heads = job["heads"]
        model = streamed_clip(job["streamed"], sum(heads[:rank]), heads[rank], job["steps"], job["each"], job["kept"])
        return model, model.sheet.layers
    if "planned" in job:  # the same, with the share that the planner gives this rank
        from engine_source_helpers import planned_clip

        model = planned_clip(job["planned"], rank, len(job["heads"]), job["tight"])
        return model, model.sheet.layers
    if "two_sequences" in job:
        from engine_border_model import TwoSequences

        return TwoSequences(), 1
    if "magi2" in job:
        from engine_magi2_clip_helpers import small_clip

        model = small_clip(**job["magi2"])
        return _spoiled(model, job), model.sheet.layers
    sheet = {name: tuple(value) if isinstance(value, list) else value for name, value in job.get("sheet", {}).items()}
    tiny = TinyClip(TinyJob(**job.get("job", {})), TinyConfig(**sheet))
    return _spoiled(tiny, job), len(tiny.sheet.layers)


def _spoiled(model, job: dict):
    """Put a number that is not finite into the tensor that ``spoiled`` names, on this rank only. The key does not say so."""
    if name := job.get("spoiled"):
        model._weights = SpoiledWeights(model._weights, name)
    return model


class SpoiledWeights:
    """The weights of a clip with one number that is not finite in the tensor ``name``."""

    def __init__(self, source, name: str) -> None:
        self._source, self._name = source, name

    def __getattr__(self, name: str):
        return getattr(self._source, name)

    def __getitem__(self, name: str) -> torch.Tensor:
        found = self._source[name]
        if name == self._name:
            found = found.clone()
            found.view(-1)[3] = torch.nan
        return found


def clip(link: Link, job: dict) -> dict:
    """Run a Tiny clip, or with ``magi2`` a small MAGI-2 one; return its steps, those ``on_step`` heard of, and the
    bytes received.

    ``stop_in`` [step, layer] makes rank ``stop_rank`` ask for a cancel there,
    and ``stop_after`` asks for one once that step is saved. ``bend`` changes
    one value of this rank's latent after that step. ``deaf_at`` makes this
    rank's ``on_step`` fail at that step, and ``mute_at`` its ``cancelled`` the
    time it is asked with that number. With ``exits`` they fail by ending the
    program, which this rank then does not do.
    """
    model, layers = _model(job, link.rank)
    asked = 0
    heard: list[StepDone] = []
    failure = SystemExit if job.get("exits") else RuntimeError

    def cancelled() -> bool:
        nonlocal asked
        asked += 1
        if asked == job.get("mute_at"):
            raise failure("the cancel button is gone")
        if "stop_after" in job:
            return len(heard) >= job["stop_after"]
        if "stop_in" not in job or link.rank != job["stop_rank"]:
            return False
        step, layer = job["stop_in"]
        return asked > step * layers + layer

    def on_step(done: StepDone) -> None:
        heard.append(done)
        if done.step == job.get("deaf_at"):
            raise failure("the page is gone")

    if "bend" in job:
        straight = model.advance

        def advance(latent, prediction, step):
            after = straight(latent, prediction, step)
            if step + 1 == job["bend"]:
                after["sound"][0, 0] += 1e-3
            return after

        model.advance = advance  # type: ignore[method-assign]

    # Only rank 0 may touch the saved steps, so the others get a folder that cannot exist.
    folder = Path(job["folder"]) if link.rank == 0 else Path("/dev/null/not-for-this-rank")
    before = link.received_bytes
    found: dict = {"heard": heard}
    try:
        found["steps"] = run_steps(
            model, link, rows=job["rows"], heads=job["heads"], folder=folder,
            continue_from=job.get("continue_from", 0), cancelled=cancelled, on_step=on_step,
            heads_per_fill=job.get("fill"),
        )
    except Cancelled as stop:
        found |= {"finished_steps": stop.finished_steps, "layer": stop.layer}
    except (Exception, SystemExit) as error:
        found |= {"error": type(error).__name__, "text": str(error)}
    return found | {"received": link.received_bytes - before}


def exchange(link: Link, job: dict) -> dict:
    """Gather and swap numbered rows of one dtype, and say whether all arrived in place."""
    rows, heads = job["rows"], job["heads"]
    dtype = getattr(torch, job["dtype"])
    whole = (torch.arange(sum(rows) * sum(heads) * 3) % 251).reshape(sum(rows), sum(heads), 3).to(dtype)
    mine = whole[part_range(rows, link.rank)]
    swapped = link.swap_heads(mine, rows, heads)
    return {
        "gathered": torch.equal(link.gather_rows(mine, rows), whole),
        "swapped": torch.equal(swapped, whole[:, part_range(heads, link.rank)]),
        "back": torch.equal(link.swap_heads(swapped, rows, heads, back=True), mine),
        "started": _started(Work(link, rows, heads, 1, lambda: False), whole),
    }


def _started(work: Work, whole: torch.Tensor) -> bool:
    """Whether the exchanges that only start bring the same rows, in the type that they were given, in any order."""
    mine = work.mine(whole)
    gathered, swapped = work.all_rows(mine), work.to_heads(mine)
    answers = swapped.wait()
    back = work.from_heads(answers)
    return all(got.dtype == whole.dtype and torch.equal(got, wanted)
               for got, wanted in ((back.wait(), mine), (gathered.wait(), whole), (swapped.wait(), answers)))


def notes(link: Link, job: dict) -> dict:
    """Exchange notes of unequal length, one of them empty and one with zeros at its end."""
    wanted = [b"", b"ab\0\0", b"c" * 300, b"d"][: link.world]
    return {"notes": link.gather_notes(wanted[link.rank]) == wanted}


def leaves(link: Link, job: dict) -> dict:
    """Rank 1 goes home after the first exchange; the others try a second one. Only good as the last job."""
    parts = (1,) * link.world
    mine = torch.ones(1, 1000)
    link.gather_rows(mine, parts)
    if link.rank != 1:
        link.gather_rows(mine, parts)
        link.swap_heads(torch.ones(1, link.world), parts, parts)
    return {"left": True}


def loads(link: Link, job: dict) -> dict:
    """Run experts with forced loads through the exchange and return the digest of all rows."""
    whole, router = forced_rows()
    work = Work(link, job["rows"], job["heads"], job["piece_heads"], lambda: False)
    answer = _answers(work, whole, router, forced_bank(), 1)
    data = link.gather_rows(answer, job["rows"]).contiguous().numpy().tobytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "routed_rows": work.counts().get(ROUTED_ROWS, 0)}


def _answers(work: Work, whole: torch.Tensor, router: torch.Tensor, bank: tuple, chosen: int) -> torch.Tensor:
    """Run the expert part of Tiny on my rows of ``whole`` [rows, heads, width]."""
    sheet = SimpleNamespace(expert_heads=whole.shape[1], expert_width=whole.shape[2], chosen=chosen, limit=2.0)
    weights = SimpleNamespace(expert_head=lambda layer, head: ExpertHead(router[head], *(part[head] for part in bank)))
    return tiny._experts(sheet, weights, work, 0, work.mine(whole).flatten(1)).unflatten(1, whole.shape[1:])


def services(link: Link, job: dict) -> dict:
    """Compare what a forward gets with the plain operations on the whole clip, rounded where the model says."""
    work = Work(link, job["rows"], job["heads"], job["piece_heads"], lambda: False)
    count = sum(job["rows"])

    def carried(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(torch.bfloat16)  # written out, so that another dtype in the engine shows here

    whole, router, bank = seeded(1, count, 4, 32), seeded(2, 4, 32, 32), forced_bank()
    experts, shares = ops.route(carried(whole), router, 3)
    wanted = carried(ops.grouped_experts(carried(whole), experts, shares, *bank, limit=2.0).rows)
    got = _answers(work, whole, router, bank, 3)
    sheet = SimpleNamespace(query_heads=8, key_heads=4, head_width=16)
    rows, angles = seeded(3, count, 128), seeded(8, count, 6)
    weights = {f"x.{name}": seeded(at, *shape) for at, (name, shape) in enumerate({
        "query": (128, 128), "key": (64, 128), "value": (64, 128), "out": (40, 128), "sink_key": (4, 16),
        "sink_value": (4, 16)}.items())}
    queries, keys, values = (ops.linear(rows, weights[f"x.{name}"]).unflatten(1, (-1, 16)) for name in ("query", "key", "value"))
    seen = ops.attention(ops.rotate(queries, angles), carried(ops.rotate(keys, angles)), carried(values),
                         weights["x.sink_key"], weights["x.sink_value"])
    mine = tiny._attention(sheet, weights, work, "x", work.mine(rows), work.mine(angles))
    return {
        "experts": torch.equal(got, work.mine(wanted).float()),
        "attention": torch.equal(mine, work.mine(ops.linear(seen.flatten(1), weights["x.out"]))),
    }


def magi2(link: Link, job: dict) -> dict:
    """Run one forward pass of the small MAGI-2 and return the digest of all rows, and the rows my experts saw."""
    from dgx_monarch.engine.models.magi2.choices import Choices
    from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
    from engine_magi2_helpers import LONG, make_clip, run_on

    choices = Choices(**job.get("choices", {}))
    work = Work(link, job["rows"], job["heads"], SMALL.piece_heads, lambda: False, rows_per_call=job.get("call", 128),
                heads_per_fill=job.get("fill"))
    mine = run_on(work, make_clip(LONG, choices=choices), RandomWeights(SMALL, 1), choices)
    data = link.gather_rows(mine, job["rows"]).contiguous().numpy().tobytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "routed_rows": work.counts().get(ROUTED_ROWS, 0)}


JOBS = {
    "clip": clip, "exchange": exchange, "leaves": leaves, "loads": loads, "magi2": magi2, "notes": notes,
    "services": services,
}


def main() -> None:
    """Join the other ranks, run the jobs, write the results."""
    folder, rank, world = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    torch.set_num_threads(1)
    results = []
    meet = join_as_told(folder, rank, world) or partial(CpuLink, rank, world, f"file://{folder / 'meeting'}")
    with NoLink() if world == 1 else meet() as link:
        for job in json.loads((folder / "jobs.json").read_text()):
            job |= job.pop(f"rank{rank}", {})
            start = time.monotonic()
            try:
                result = JOBS[job["kind"]](link, job)
            except Exception as error:
                result = {"error": type(error).__name__, "text": str(error)}
            results.append(result | {"seconds": time.monotonic() - start})
    (folder / f"rank{rank}.json").write_text(json.dumps(results))


main()
leave()
