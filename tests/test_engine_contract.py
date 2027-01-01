"""The contracts between model code, maths, weights, exchange and session: what they promise before their code exists."""
from __future__ import annotations

import dataclasses
import inspect
import json
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from dgx_monarch.engine.api import Count, Job, JobState, KernelChoice, NamedText, from_json, to_json
from dgx_monarch.engine.api.plan import OPERATIONS, PLAIN
from dgx_monarch.engine.kernels.bank_views import weights_of
from dgx_monarch.engine.link import CpuLink, Link, NoLink
from dgx_monarch.engine.loop import Work, run_steps
from dgx_monarch.engine.loop import contract as loop_contract
from dgx_monarch.engine.maths import contract
from dgx_monarch.engine.maths.choose import maths_of
from dgx_monarch.engine.maths.plain import plain_maths
from dgx_monarch.engine.models.magi2.decoding import decode_picture, decode_sound
from dgx_monarch.engine.models.tiny import TinyClip, TinyJob
from dgx_monarch.engine.output.mp4 import write_movie
from dgx_monarch.engine.session.rank import RankSpec, run_rank
from dgx_monarch.engine.session.record import RankRecord, StepRecord
from dgx_monarch.engine.unbuilt import NotBuiltYet
from dgx_monarch.engine.weights.fill_stream import FillStream
from dgx_monarch.engine.weights.fills import fill_of

NOWHERE = Path("nowhere")
CPU = torch.device("cpu")
SIZES = contract.MathsSizes(128, 256, 0, 128, 4, 8, 16, 32)
SPEC = RankSpec(Job("made-up", "light", "small", "rain", 7), 0, 1, None, NOWHERE, {}, {})
DIGEST = "ab" * 32


def public(kind: type) -> set[str]:
    return {name for name, value in vars(kind).items() if inspect.isfunction(value) and name[0] != "_"}


def test_a_plan_can_name_a_kernel_for_every_operation_and_for_nothing_else() -> None:
    assert set(OPERATIONS) == public(contract.Maths)
    assert len(set(OPERATIONS)) == len(OPERATIONS)


def test_the_loop_hands_on_the_names_that_model_code_needs() -> None:
    for name in ("ExpertBank", "FusedExpertHead", "Weight"):
        assert getattr(loop_contract, name) is getattr(contract, name)


@pytest.mark.parametrize(("call", "task"), [
    (lambda: plain_maths(SIZES), "Plain maths, and the model on the contract"),
    (lambda: maths_of((KernelChoice("walk", PLAIN),), SIZES, CPU), "Fast maths"),
    (lambda: weights_of("bf16", {}, {}, 0), "Published form"),
    (lambda: fill_of(2, 0, []), "Fills"),
    (lambda: FillStream(None, None), "Fills"),  # type: ignore[arg-type]
    (lambda: run_rank(SPEC, lambda: False), "One rank, slow path"),
    (lambda: write_movie(NOWHERE, (), None, torch.zeros(2, 1), 1), "Output and decoding"),  # type: ignore[arg-type]
    (lambda: decode_picture(torch.zeros(1), NOWHERE, CPU, 0, 1), "Output and decoding"),
    (lambda: decode_sound(torch.zeros(1), NOWHERE, CPU), "Output and decoding"),
])
def test_what_is_not_built_names_the_work_that_brings_it(call: Callable[[], object], task: str) -> None:
    with pytest.raises(NotBuiltYet, match=f"does not exist yet. It comes with the task '{task}'. Until then "):
        call()


def test_the_exchange_of_one_rank_rounds_nothing_and_is_there_at_once() -> None:
    work = Work(NoLink(), (5,), (4,), 1, lambda: False)
    rows = torch.randn(5, 4, 3, dtype=torch.float64)
    for pending in (work.all_rows(rows), work.to_heads(rows), work.from_heads(rows)):
        assert pending.wait() is rows
        assert pending.wait() is rows
    for call in (work.fills, lambda: work.count("rows", torch.ones(1))):
        with pytest.raises(NotBuiltYet, match="expert_pieces"):
            call()


def test_a_link_that_only_blocks_gets_the_started_form_for_nothing() -> None:
    for name in ("start_gather", "start_swap"):
        assert name in vars(Link) and name not in vars(CpuLink) and name not in vars(NoLink)


def test_a_clip_with_borders_is_refused_before_its_first_step(tmp_path: Path) -> None:
    class TwoParts(TinyClip):
        borders = (128,)  # type: ignore[assignment]

    model = TwoParts(TinyJob())
    with pytest.raises(NotBuiltYet, match="only a model with one numbering of its rows can run"):
        run_steps(model, NoLink(), rows=(model.rows,), heads=(model.heads,), folder=tmp_path)
    assert not list(tmp_path.iterdir())
    assert TinyClip(TinyJob()).borders == ()


@pytest.mark.parametrize(("change", "words"), [
    ({"rank": 1}, "ranks count from 0"),
    ({"rank": -1}, "ranks count from 0"),
    ({"world": 2}, "give an address"),
    ({"address": "192.0.2.1"}, "none for one rank"),
    ({"continue_from": -1}, "0 starts from the beginning"),
    ({"plain": ("walk", "everything")}, "plain names everything; use all or some of walk, "),
])
def test_a_rank_is_told_only_what_hangs_together(change: dict[str, object], words: str) -> None:
    with pytest.raises(ValueError, match=words):
        dataclasses.replace(SPEC, **change)  # type: ignore[arg-type]
    assert dataclasses.replace(SPEC, plain=("all",)).plain == ("all",)
    assert dataclasses.replace(SPEC, rank=1, world=2, address="192.0.2.1").world == 2


def record(**changes: object) -> RankRecord:
    values: dict[str, object] = {
        "job": SPEC.job, "rank": 0, "world": 1, "state": JobState.RUNNING, "started": 5.0, "rows": (641,),
        "heads": (16,), "kernels": tuple(KernelChoice(name, PLAIN) for name in OPERATIONS),
        "versions": (NamedText("torch", "2"),), "weights": (), "choices": (NamedText("gate", "first"),),
        "settings": (), "steps": (StepRecord(1, DIGEST, (Count("routed rows", 8),), 2.5), StepRecord(2, DIGEST))}
    return RankRecord(**{**values, **changes})  # type: ignore[arg-type]


def test_a_rank_record_survives_json_and_an_older_one_stays_readable() -> None:
    made = record()
    assert from_json(to_json(made), RankRecord) == made
    body = json.loads(to_json(made))
    for name in ("continued_from", "ended", "plan", "digests", "measurements", "artifacts", "failure"):
        del body["data"][name]
    assert from_json(json.dumps(body), RankRecord) == made
    del body["data"]["choices"]
    with pytest.raises(ValueError, match="RankRecord lacks keys: choices"):
        from_json(json.dumps(body), RankRecord)


@pytest.mark.parametrize(("change", "words"), [
    ({"rank": 1}, "rank 1 of 1"),
    ({"heads": (8, 8)}, "2 of heads"),
    ({"ended": 9.0}, "only then"),
    ({"state": JobState.FINISHED}, "only then"),
    ({"state": JobState.FINISHED, "ended": 1.0}, "before started"),
    ({"state": JobState.FAILED, "ended": 9.0}, "names its failure"),
    ({"state": JobState.FINISHED, "ended": 9.0, "failure": "lost"}, "no other job has one"),
    ({"steps": (StepRecord(2, DIGEST),)}, "from 1 upwards"),
    ({"choices": (NamedText("gate", "a"), NamedText("gate", "b"))}, "twice"),
])
def test_a_rank_record_does_not_contradict_itself(change: dict[str, object], words: str) -> None:
    with pytest.raises(ValueError, match=words):
        record(**change)
    assert record(state=JobState.FAILED, ended=9.0, failure="lost").failure == "lost"
