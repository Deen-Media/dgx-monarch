"""The engine's public records: JSON there and back, strict reading, and the seven calls."""
from __future__ import annotations

import dataclasses
import inspect
import json

import pytest

from dgx_monarch.engine import api
from dgx_monarch.engine.api import (
    Artifact,
    CancelWhen,
    Count,
    EngineCalls,
    EngineDescription,
    Event,
    EventKind,
    InputFile,
    InputSpec,
    Job,
    JobState,
    JobStatus,
    LevelOption,
    Measurement,
    ModelDescription,
    NamedText,
    RateOption,
    Read,
    Refusal,
    RunPlan,
    RunRecord,
    SecondsRange,
    ShapeOption,
    SizeOption,
    from_json,
    to_json,
)
from dgx_monarch.engine.planner import make_plan
from engine_sheet_helpers import job as job_size
from engine_sheet_helpers import machine, machines, sheet

DIGEST = "ab" * 32
JOB = Job("made-up", "light", "small", "the water, évening", 7, files=(InputFile("start", DIGEST),))
ARTIFACT = Artifact("f1", "j1", "clip.mp4", "video/mp4", 1_000, DIGEST)


def plan() -> RunPlan:
    found = make_plan(machines(2), sheet(), "light", job_size("small", steps=2))
    assert isinstance(found, RunPlan)
    return found


def refusal() -> Refusal:
    found = make_plan([machine("a", limit=60.0), machine("b")], sheet(), "light", job_size("small"))
    assert isinstance(found, Refusal)
    return found


def record(**changes: object) -> RunRecord:
    made = plan()
    values: dict[str, object] = {
        "job": "j1", "state": JobState.FINISHED, "started": 10.0, "ended": 20.5, "plan": made,
        "versions": (NamedText("engine", "1"),), "weights": (NamedText("bank", DIGEST),), "digests": (),
        "measurements": (Measurement("step", "s", 28.7, 29.0, "a", 1), Measurement("peak", "bytes", None, 5.0)),
        "counts": made.counts, "artifacts": (ARTIFACT,)}
    return RunRecord(**{**values, **changes})  # type: ignore[arg-type]


def description() -> EngineDescription:
    model = ModelDescription(
        "made-up", "Made up", "Apache-2.0", "https://example.org/licence", False,
        (InputSpec("text", "text/plain", True, 8_000),), (SizeOption("small", (ShapeOption("wide", 64, 32), ShapeOption("tall", 32, 64)),
                    (RateOption(25.0, 17, 1, 33, 4), RateOption(12.5, 9, 1, 17, 4)), 2, 1, 50),),
        (LevelOption("light", "INT8", True),))
    return EngineDescription("1", ("a", "b"), (model,))


def records() -> list[object]:
    return [JOB, ARTIFACT, plan(), refusal(), record(), description(),
            Event(1, 12.5, "j1", EventKind.STEP, "step 1 is done", step=1, machine="a"),
            JobStatus("j1", "key", JobState.FINISHED, JOB, CancelWhen.AFTER_STEP, False, record(), (ARTIFACT,))]


def test_every_record_survives_json():
    for made in records():
        text = to_json(made)
        assert from_json(text, type(made)) == made
        assert from_json(text.encode(), type(made)) == made
        assert to_json(from_json(text, type(made))) == text


def test_every_public_record_is_frozen():
    found = [value for name in api.__all__ if dataclasses.is_dataclass(value := getattr(api, name))]
    assert len(found) > 20
    for kind in found:
        assert kind.__dataclass_params__.frozen, kind.__name__  # type: ignore[union-attr]
    with pytest.raises(dataclasses.FrozenInstanceError):
        JOB.seed = 8  # type: ignore[misc]


def test_one_reader_takes_a_plan_or_a_refusal():
    for made in (plan(), refusal()):
        assert from_json(to_json(made), RunPlan, Refusal) == made
    with pytest.raises(ValueError, match="found record 'Job', expected RunPlan or Refusal"):
        from_json(to_json(JOB), RunPlan, Refusal)


def changed(**changes: object) -> str:
    body = json.loads(to_json(JOB))
    body["data"].update(changes)
    return json.dumps(body)


@pytest.mark.parametrize(("text", "words"), [
    (changed(extra=1), "Job holds unknown keys: extra"),
    (changed(seed="7"), "Job.seed must be of type int"),
    (changed(seed=True), "Job.seed must be of type int"),
    (changed(seed=7.0), "Job.seed must be of type int"),
    (changed(seed=None), "Job.seed must be of type int"),
    (changed(seed=-1), "seed is -1"),
    (changed(steps=0), "steps is 0"),
    (changed(frames=0), "frames is 0"),
    (changed(frames_per_second=0), "frames_per_second is 0"),
    (changed(shape=""), "shape is empty"),
    (changed(text="\ud800"), "Job.text holds half of a character pair"),
    (changed(model=" "), "model is empty"),
    (changed(files={}), "Job.files must be a JSON list"),
    (changed(files=[{"name": "start"}]), r"Job.files\[0\] lacks keys: sha256"),
    (changed(files=[{"name": "start", "sha256": "AB" * 32}]), "not a SHA-256"),
    (to_json(JOB).replace('"seed":7,', ""), "Job lacks keys: seed"),
    (to_json(JOB).replace('"seed":7', '"seed":7,"seed":8'), "same key twice"),
    (to_json(JOB).replace('"seed":7', '"seed":NaN'), "NaN is not a finite number"),
    (to_json(JOB).replace('"version":1', '"version":2'), "record version 2"),
    (to_json(JOB).replace('"version":1', '"version":true'), "record version True"),
    ("[]", "must be a JSON object"),
    ("{", "Expecting"),
    ("[" * 200_000, "nested|Expecting"),
])
def test_a_fault_in_the_text_is_named(text, words):
    with pytest.raises(ValueError, match=words):
        from_json(text, Job)


def test_numbers_and_choices_are_read_strictly():
    event = to_json(Event(1, 12.0, "j1", EventKind.STATE, "queued"))
    assert from_json(event.replace("12.0", "12"), Event).time == 12.0
    for value in ("1e999", "1" + "0" * 400):
        with pytest.raises(ValueError, match=r"Event.time is not a finite number"):
            from_json(event.replace("12.0", value), Event)
    with pytest.raises(ValueError, match="expected one of state, stage"):
        from_json(event.replace('"kind":"state"', '"kind":"party"'), Event)


def test_equal_records_give_equal_text():
    for one, two in ((Measurement("x", "s", 5, 5), Measurement("x", "s", 5.0, 5.0)),
                     (Measurement("x", "s", 0.0, 0.0), Measurement("x", "s", -0.0, 0))):
        assert one == two and to_json(one) == to_json(two)
        assert from_json(to_json(one), Measurement) == one


@pytest.mark.parametrize(("made", "words"), [
    (dataclasses.replace(JOB, seed=True), "Job.seed must be of type int"),
    (dataclasses.replace(JOB, seed=7.0), "Job.seed must be of type int"),
    (dataclasses.replace(JOB, text="\ud800"), "Job.text holds half of a character pair"),
    (dataclasses.replace(JOB, files=[JOB.files[0]]), "Job.files must be a tuple"),
    (dataclasses.replace(JOB, files=(NamedText("start", DIGEST),)), r"Job.files\[0\] must be of type InputFile"),
    (EngineDescription("1", ["a"], ()), "EngineDescription.machines must be a tuple"),  # type: ignore[arg-type]
    (Event(1, 1.0, "j1", "state", "queued"), "Event.kind must be of type EventKind"),  # type: ignore[arg-type]
    (Measurement("x", "s", None, 2**53 + 1), "Measurement.measured has more digits"),
])
def test_only_what_can_be_read_back_is_written(made, words):
    with pytest.raises(ValueError, match=words):
        to_json(made)


def test_a_size_offers_only_what_hangs_together():
    with pytest.raises(ValueError, match="lengths that the rate allows"):
        RateOption(25.0, 16, 1, 33, 4)
    with pytest.raises(ValueError, match="lengths that the rate allows"):
        RateOption(25.0, 17, 1, 34, 4)
    good = description().models[0].sizes[0]
    for change, words in (({"steps": 51}, "steps must be one"), ({"shapes": ()}, "at least one shape"),
                          ({"rates": good.rates[:1] * 2}, "twice")):
        with pytest.raises(ValueError, match=words):
            dataclasses.replace(good, **change)
    assert [length for length in range(20) if good.rates[1].allows(length)] == [1, 5, 9, 13, 17]


def test_only_a_record_can_be_written():
    for value in ({}, Job, "text"):
        with pytest.raises(ValueError, match="not an engine record"):
            to_json(value)


@pytest.mark.parametrize("name", ["../clip.mp4", "a/b", "a\\b", "..", ""])
def test_an_artifact_is_a_bare_file_name(name):
    with pytest.raises(ValueError):
        dataclasses.replace(ARTIFACT, file=name)


def test_a_run_record_tells_the_truth_about_its_end():
    with pytest.raises(ValueError, match="names its failure"):
        record(state=JobState.FAILED)
    with pytest.raises(ValueError, match="names its failure"):
        record(failure="the partner stopped")
    with pytest.raises(ValueError, match="has ended"):
        record(state=JobState.RUNNING)
    with pytest.raises(ValueError, match="before started"):
        record(ended=1.0)
    assert record(state=JobState.FAILED, failure="the partner stopped").counts_match()
    assert not record(counts=(Count("routed rows", 1),)).counts_match()
    assert not record(counts=()).counts_match()


def test_a_status_does_not_contradict_itself():
    with pytest.raises(ValueError, match="before it is asked"):
        JobStatus("j1", "key", JobState.RUNNING, JOB, cancel_confirmed=True)
    with pytest.raises(ValueError, match="needs its record"):
        JobStatus("j1", "key", JobState.FINISHED, JOB)
    assert JobStatus("j1", "key", JobState.FAILED, JOB).record is None
    with pytest.raises(ValueError, match="another job or state"):
        JobStatus("j2", "key", JobState.FINISHED, JOB, record=record())


def test_a_plan_refuses_numbers_that_do_not_add_up():
    made = plan()
    with pytest.raises(ValueError, match="every token"):
        dataclasses.replace(made, tokens=made.tokens + 1)
    with pytest.raises(ValueError, match="either a forecast"):
        dataclasses.replace(made, no_time="none yet")
    with pytest.raises(ValueError, match="over its memory limit"):
        dataclasses.replace(made.machines[0], limit_bytes=1)
    with pytest.raises(ValueError, match="before its layer is due"):
        Read(1, 3, 0, 1, 3)
    with pytest.raises(ValueError, match="rise"):
        SecondsRange(2.0, 1.0, 3.0)


def test_the_interface_has_exactly_seven_calls():
    calls = {name for name, value in vars(EngineCalls).items() if inspect.isfunction(value) and name[0] != "_"}
    assert calls == {"describe", "plan", "submit", "get", "events", "cancel", "artifact"}


def test_the_calls_say_what_happens_to_a_refused_job_and_an_unknown_id():
    assert inspect.signature(EngineCalls.submit).return_annotation == "str | Refusal"
    for call in (EngineCalls.get, EngineCalls.cancel, EngineCalls.artifact):
        assert "KeyError" in (call.__doc__ or "")
    assert "unmeasured stages is" in (EngineCalls.submit.__doc__ or "")
