"""Tiny against arithmetic written apart from the engine, and Tiny planned and run as one."""
from __future__ import annotations

from dataclasses import asdict, replace

import pytest
import torch

from dgx_monarch.engine.api import Basis, Count, InputFile, InputSpec, Job, JobState, Refusal, RunPlan, RunRecord
from dgx_monarch.engine.link import NoLink
from dgx_monarch.engine.loop import ExpertHead, Work
from dgx_monarch.engine.models.tiny import TinyClip, TinyConfig, TinyJob
from dgx_monarch.engine.models.tiny.planning import LEVEL, ROUTED_ROWS, clip_of, description, planner_sheet
from dgx_monarch.engine.models.tiny.sampling import euler_step, noise_levels
from dgx_monarch.engine.models.tiny.weights import TinyWeights
from dgx_monarch.engine.planner import MachineFacts, make_plan, settle
from engine_rank_helpers import run_ranks
from engine_tiny_reference import one_step

SMALL = TinyJob(picture=(2, 3, 4), sound=7, text="hi")
JOB = Job("tiny", LEVEL, "small", "a small red kite", 7, steps=3)


def test_the_noise_levels_by_hand() -> None:
    assert noise_levels(4, 1.0) == [1.0, 0.75, 0.5, 0.25, 0.0]
    # Shift 3 turns the level x into 3x / (1 + 2x).
    assert noise_levels(4, 3.0) == pytest.approx([1.0, 2.25 / 2.5, 1.5 / 2.0, 0.75 / 1.5, 0.0])


def test_the_sampler_step_by_hand() -> None:
    latent, velocity = torch.tensor([2.0, -1.0]), torch.tensor([4.0, 8.0])
    assert euler_step(latent, velocity, 1.0, 0.75).tolist() == [1.0, -3.0]


def _step(model: TinyClip) -> dict[str, torch.Tensor]:
    latent = model.first_latent()
    work = Work(NoLink(), (model.rows,), (model.heads,), model.piece_heads, lambda: False)
    with torch.inference_mode():
        return model.advance(latent, model.predict(work, latent, 0), 0)


def test_one_step_matches_the_forward_written_a_second_time() -> None:
    model = TinyClip(SMALL)
    start, got = model.first_latent(), _step(model)
    wanted = one_step(SMALL, TinyConfig(), start)
    for part in ("picture", "sound"):
        moved = (wanted[part] - start[part]).abs().max()
        gap = (got[part] - wanted[part]).abs().max()
        assert gap < 2e-3 * moved, f"{part}: off by {float(gap / moved):.2e} of the step"


class _Copies:
    """A weight source that is not Tiny's own: it offers what the contract names and nothing more."""

    def __init__(self, seed: int) -> None:
        self._from = TinyWeights(TinyConfig(), seed)
        self.identity = f"copies of {seed}"

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._from[name].clone()

    def expert_head(self, layer: int, head: int) -> ExpertHead:
        return ExpertHead(*(part.clone() for part in self._from.expert_head(layer, head)))


def test_weights_come_from_any_source_and_their_identity_enters_the_key() -> None:
    own, given, other = TinyClip(SMALL), TinyClip(SMALL, weights=_Copies(1)), TinyClip(SMALL, weights=_Copies(2))
    assert len({own.key, given.key, other.key}) == 3
    steps = [_step(model)["picture"] for model in (own, given, other)]
    assert torch.equal(steps[0], steps[1]) and not torch.equal(steps[0], steps[2])


def _machines() -> list[MachineFacts]:
    return [MachineFacts(name, 2**30, 2**30, 2**20, Basis.ASSUMED, 1e9, pace) for name, pace in (("a", 1.0), ("b", 2.5))]


def _planned(job: Job) -> tuple[RunPlan, TinyJob, TinyConfig]:
    found = clip_of(job)
    assert not isinstance(found, Refusal), found
    plan = make_plan(_machines(), planner_sheet(*found)[0], job.level, planner_sheet(*found)[1])
    assert isinstance(plan, RunPlan), plan
    return plan, *found


def test_the_planned_weights_are_the_real_ones() -> None:
    sheet = TinyConfig()
    level = planner_sheet(SMALL, sheet)[0].levels[0]
    weights = TinyWeights(sheet, 1)
    assert level.held_bytes == sum(weights[name].nbytes for name, row in sheet.tensors().items() if not row.per_head)
    assert level.part_bytes == sheet.piece_heads * sum(part.nbytes for part in weights.expert_head(1, 0))


def test_open_choices_get_the_usual_values_and_the_rest_is_refused() -> None:
    plain = clip_of(JOB)
    assert not isinstance(plain, Refusal)
    assert (plain[0].picture, plain[0].sound, plain[1].steps) == ((3, 12, 14), 96, 3)
    chosen = clip_of(replace(JOB, shape="tall", frames=5, frames_per_second=12.5, steps=None))
    assert not isinstance(chosen, Refusal)
    assert (chosen[0].picture, chosen[0].sound, chosen[1].steps) == ((5, 14, 12), 320, TinyConfig().steps)
    for change, code in (({"shape": "round"}, "unknown_shape"), ({"frames_per_second": 24.0}, "unknown_rate"),
                         ({"frames": 10}, "length_not_offered"), ({"steps": 65}, "steps_not_offered"),
                         ({"size": "huge"}, "unknown_size"), ({"level": "none"}, "unknown_level")):
        refusal = clip_of(replace(JOB, **change))  # type: ignore[arg-type]
        assert isinstance(refusal, Refusal) and refusal.code == code
    assert description().sizes[0].name == JOB.size


def test_a_job_that_tiny_cannot_take_as_written_is_refused() -> None:
    most = description().inputs[0].most_bytes
    for change, code in (({"model": "another"}, "other_model"),
                         ({"files": (InputFile("start", "ab" * 32),)}, "unknown_input_file"),
                         ({"text": "x" * (most + 1)}, "input_too_large"),
                         ({"text": "\u00e9" * (most // 2) + "x"}, "input_too_large"),  # few letters, many bytes
                         ({"text": ""}, "missing_input")):
        refusal = clip_of(replace(JOB, **change))  # type: ignore[arg-type]
        assert isinstance(refusal, Refusal) and refusal.code == code, change
    assert not isinstance(clip_of(replace(JOB, text="\u00e9" * (most // 2))), Refusal)


def test_the_inputs_of_any_model_are_held_against_its_description() -> None:
    text, start = InputSpec("text", "text/plain", True, 1_000), InputSpec("start", "image/png", True, 9)
    sound, named_text = InputFile("sound", "ab" * 32), InputFile("text", "ab" * 32)
    given = InputFile("start", "ab" * 32)
    for inputs, change, code in (
            ((text, start), {"files": (given,)}, None),
            ((text, start), {}, "missing_input"),
            ((text, replace(start, required=False)), {}, None),
            ((text, start), {"files": (given, sound)}, "unknown_input_file"),
            ((text,), {"files": (named_text,), "text": ""}, "unknown_input_file"),  # a file is not the job's text
            ((text,), {"text": "  "}, "missing_input"),
            ((start,), {"files": (given,)}, "unknown_input"),  # a text for a model that takes none
            ((start,), {"files": (given,), "text": ""}, None),
            ((replace(text, required=False),), {"text": ""}, None)):
        found = settle(replace(description(), inputs=inputs), replace(JOB, **change))  # type: ignore[arg-type]
        assert (found.code if isinstance(found, Refusal) else None) == code, (inputs, change)


@pytest.fixture(scope="module")
def planned_runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[RunPlan, dict[str, list[dict]]]:
    """Tiny run on two ranks exactly as the plan for two unequal machines says."""
    base = tmp_path_factory.mktemp("planned")
    plan, clip, sheet = _planned(JOB)
    what = {
        "kind": "clip", "job": asdict(clip), "sheet": {"steps": sheet.steps},
        "rows": [row.rows for row in plan.machines],
        "heads": [row.parts * sheet.piece_heads for row in plan.machines],
    }
    jobs = {
        "whole": {**what, "folder": str(base / "whole")},
        "stopped": {**what, "folder": str(base / "stopped"), "stop_after": 1},
        "continued": {**what, "folder": str(base / "stopped"), "continue_from": 1},
    }
    ranks = run_ranks(base / "ranks", 2, list(jobs.values()))
    return plan, {name: [rank[index] for rank in ranks] for index, name in enumerate(jobs)}


def test_the_planned_bytes_are_the_ones_that_arrive(planned_runs: tuple[RunPlan, dict[str, list[dict]]]) -> None:
    plan, runs = planned_runs
    assert plan.machines[0].rows != plan.machines[1].rows and plan.machines[0].parts != plan.machines[1].parts
    for machine, rank in zip(plan.machines, runs["whole"], strict=True):
        assert rank["received"] == plan.steps * sum(entry.receive_bytes for entry in machine.exchanges) > 0


def _record(plan: RunPlan, steps: list, state: JobState) -> RunRecord:
    counted = Count(ROUTED_ROWS, sum(routed for _, _, routed in steps))
    return RunRecord("j1", state, 1.0, 2.0, plan, (), (), (), (), (counted,), ())


def test_a_whole_and_a_continued_clip_both_match_the_planned_count(
    planned_runs: tuple[RunPlan, dict[str, list[dict]]],
) -> None:
    plan, runs = planned_runs
    for rank in range(2):
        assert _record(plan, runs["whole"][rank]["steps"], JobState.FINISHED).counts_match()
        assert not _record(plan, runs["stopped"][rank]["heard"], JobState.CANCELLED).counts_match()
        assert runs["continued"][rank]["steps"] == runs["whole"][rank]["steps"]
        assert _record(plan, runs["continued"][rank]["steps"], JobState.FINISHED).counts_match()
