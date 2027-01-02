"""The contracts between model code, maths, weights, exchange and session: what they promise before their code exists."""
from __future__ import annotations

import ast
import dataclasses
import inspect
import json
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from dgx_monarch.engine.api import Count, Job, JobState, KernelChoice, NamedText, from_json, to_json
from dgx_monarch.engine.api.plan import OPERATIONS, PLAIN
from dgx_monarch.engine.kernels import route, small_passes, streams_plain, turned_heads
from dgx_monarch.engine.kernels.bank_views import weights_of
from dgx_monarch.engine.link import CpuLink, Link, NoLink, any_rank
from dgx_monarch.engine.link.cable import CableLink
from dgx_monarch.engine.loop import Work, run_steps
from dgx_monarch.engine.loop import contract as loop_contract
from dgx_monarch.engine.maths import contract
from dgx_monarch.engine.maths.choose import maths_of
from dgx_monarch.engine.maths.plain import plain_maths
from dgx_monarch.engine.models.magi2 import Magi2Sheet
from dgx_monarch.engine.models.magi2.choices import Choices, open_choices
from dgx_monarch.engine.models.magi2.decoding import decode_picture, decode_sound
from dgx_monarch.engine.models.magi2.needs import count_stages
from dgx_monarch.engine.models.magi2.planning import planner_sheet
from dgx_monarch.engine.models.tiny import TinyClip, TinyJob
from dgx_monarch.engine.ops import mixing_tables
from dgx_monarch.engine.output.mp4 import write_movie
from dgx_monarch.engine.planner import facts_as_read, make_plan
from dgx_monarch.engine.planner.reading import fill_order, kept_fills, read_order
from dgx_monarch.engine.session.rank import RankSpec, run_rank
from dgx_monarch.engine.session.record import RankRecord, StepRecord
from dgx_monarch.engine.unbuilt import NotBuiltYet
from dgx_monarch.engine.weights.fill_stream import FillStream
from dgx_monarch.engine.weights.fills import fill_of

ENGINE = Path(inspect.getfile(NotBuiltYet)).parent
TASKS = {"Output and decoding", "One rank, slow path", "Published form", "Plain maths, and the model on the contract",
         "Fills", "Fast maths"}
NOWHERE = Path("nowhere")
SIZES = contract.MathsSizes(128, 300, 0, 128, 4, 8, 16, 32)
SPEC = RankSpec(Job("made-up", "light", "small", "rain", 7), 0, 1, None, NOWHERE, {}, {})
DIGEST = "ab" * 32


def public(kind: type) -> set[str]:
    return {name for name, value in vars(kind).items() if inspect.isfunction(value) and name[0] != "_"}


def test_a_plan_can_name_a_kernel_for_every_operation_and_for_nothing_else() -> None:
    assert set(OPERATIONS) == public(contract.Maths)
    assert len(set(OPERATIONS)) == len(OPERATIONS)
    with pytest.raises(ValueError, match="no operation is called 'attention'; use one of walk"):
        KernelChoice("attention", PLAIN)


def test_the_loop_hands_on_the_names_that_model_code_needs() -> None:
    for name in ("ExpertBank", "FusedExpertHead", "Weight"):
        assert getattr(loop_contract, name) is getattr(contract, name)


def test_the_records_of_the_streams_are_those_of_their_kernels_and_choose_nothing_themselves() -> None:
    """A model names the form of its mixing table. A form that nobody named would be a wrong clip without an error."""
    for name in ("StreamRecipe", "Wanted"):
        kind = getattr(contract, name)
        assert kind is getattr(streams_plain, name)
        assert all(each.default is each.default_factory is dataclasses.MISSING for each in dataclasses.fields(kind))
    forms = open_choices()["mixing_form"]
    assert set(forms.options) == set(streams_plain.MIXINGS) and Choices().mixing_form == "softmax-rounds"


@pytest.mark.parametrize(("call", "names"), [
    (contract.Maths.walk, "self recipe state classes keep_source"),
    (plain_maths, "sizes"),
    (maths_of, "kernels sizes device measuring"),
    (weights_of, "form planes factors head"),
    (fill_of, "layer part planes scales"),
    (mixing_tables, "tables form rounds small rows_first"),
    (CableLink, "rank world address port gone timeout_s meet_s silent_s route backend settings"),
    (any_rank, "link flag error failed"),
    (route.choose, "logits bias chosen factor floor bias_on_logit"),
    (turned_heads.turned, "heads scales classes small angles pairs apart"),
    (turned_heads.gate_heads, "heads gates"),
    (small_passes.gated, "product layout limit slope shift"),
    (small_passes.add_up, "parts factors"),
    (make_plan, "machines sheet level job"),
    (facts_as_read, "name available_bytes whole_bytes program_bytes read_bytes_per_second pace keep_free_bytes"),
    (planner_sheet, "clip sheet kernels times stages"),
    (count_stages, "clip sheet picture sound held piece device"),
    (read_order, "streamed steps slots reads_per_layer"),
    (fill_order, "plan steps"),
    (kept_fills, "plan"),
    (FillStream, "backend pool"),
    (FillStream.start, "self order kept"),
    (FillStream.take, "self layer part"),
    (FillStream.release, "self lease streams"),
    (run_rank, "spec cancelled held"),
    (write_movie, "path frames rate sound sound_rate"),
    (decode_picture, "latent folder device rank world"),
    (decode_sound, "latent file device"),
])
def test_a_function_keeps_the_arguments_that_others_write_against(call: Callable[..., object], names: str) -> None:
    assert " ".join(inspect.signature(call).parameters) == names


def unbuilt_calls() -> list[tuple[str, list[str | None]]]:
    """Every place that makes a NotBuiltYet, with its texts; None for one that only shows when it runs."""
    found = []
    for path in sorted(ENGINE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        named = {target.id: node.value.value for node in tree.body
                 if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                 for target in node.targets if isinstance(target, ast.Name)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "NotBuiltYet":
                texts = [each.value if isinstance(each, ast.Constant) else named.get(getattr(each, "id", ""))
                         for each in node.args]
                found.append((f"{path.relative_to(ENGINE)}:{node.lineno}", texts))
    return found


def test_what_is_not_built_names_the_work_that_brings_it() -> None:
    """It reads the source, so the code that takes the place of such an error needs no change here."""
    for place, texts in unbuilt_calls():
        assert len(texts) == 3 and texts[1] in TASKS and texts[2], place
    with pytest.raises(NotBuiltYet, match="A wing does not exist yet"):
        raise NotBuiltYet("A wing", "Fills", "walk")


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
    ({"files": {"text": NOWHERE, "first picture": NOWHERE}}, "files names first picture; use some of text, first_picture"),
])
def test_a_rank_is_told_only_what_hangs_together(change: dict[str, object], words: str) -> None:
    with pytest.raises(ValueError, match=words):
        dataclasses.replace(SPEC, **change)  # type: ignore[arg-type]
    assert dataclasses.replace(SPEC, plain=("all",)).plain == ("all",)
    assert dataclasses.replace(SPEC, rank=1, world=2, address="192.0.2.1").world == 2


@pytest.mark.parametrize(("change", "words"), [
    ({"rows": 301}, "do not lie in a clip of 300"),
    ({"first_row": 256}, "128 rows from row 256 on do not lie"),
    ({"rows_per_call": 100}, "choose a multiple of 128"),
    ({"rows_per_call": 0}, "choose a multiple of 128"),
    ({"first_row": 100}, "row 100 lies inside a call"),
    ({"first_row": 128, "borders": (100,)}, "row 128 lies inside a call"),
    ({"first_row": 128, "rows_per_call": 256}, "row 128 lies inside a call"),
    ({"borders": (200, 100)}, "must rise and lie inside"),
    ({"borders": (0,)}, "must rise and lie inside"),
    ({"borders": (300,)}, "must rise and lie inside"),
])
def test_the_sizes_of_a_clip_refuse_a_cut_inside_a_call(change: dict[str, object], words: str) -> None:
    with pytest.raises(ValueError, match=words):
        dataclasses.replace(SIZES, **change)  # type: ignore[arg-type]


def test_a_cut_may_lie_at_a_border_or_whole_calls_behind_one() -> None:
    for first, rows in ((0, 100), (100, 200), (228, 72), (300, 0), (77, 0)):
        made = dataclasses.replace(SIZES, rows=rows, first_row=first, borders=(100,))
        assert (made.first_row, made.rows) == (first, rows)


@pytest.mark.parametrize("apart", [48, 12, 1])
def test_one_rule_names_the_channels_that_turn_together(apart: int) -> None:
    sheet = Magi2Sheet()
    assert sheet.turned_pairs == 48
    first, second = contract.TurnRule(48, apart).channels()
    assert sorted(first + second) == list(range(96))
    assert [there - here for here, there in zip(first, second, strict=True)] == [apart] * 48
    if apart == sheet.turned_pairs:  # the rule of this model: angle n turns channel n
        assert first == list(range(48))
    for wrong in (0, 5, 96):
        with pytest.raises(ValueError, match="choose a divisor of the pairs"):
            contract.TurnRule(48, wrong).channels()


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
