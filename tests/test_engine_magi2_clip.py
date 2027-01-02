"""Whole small MAGI-2 clips through the core's step loop: equal bytes on every split, stop and continue, and the plan."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
import torch

from dgx_monarch.engine.api import Basis, Job, RunPlan
from dgx_monarch.engine.loop import load_step, saved_steps
from dgx_monarch.engine.maths.plain import plain_maths
from dgx_monarch.engine.models.magi2 import Magi2Clip, Magi2Job, forward
from dgx_monarch.engine.models.magi2.choices import FIRST, Around, open_choices
from dgx_monarch.engine.models.magi2.noise import OUR_RULE
from dgx_monarch.engine.models.magi2.planning import clip_of, planner_sheet
from dgx_monarch.engine.models.magi2.prompt import EMPTY, TextSlot
from dgx_monarch.engine.models.magi2.rows import lay_out
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
from dgx_monarch.engine.planner import MachineFacts, make_plan
from engine_magi2_clip_helpers import BARE, FULL, one_step, small_clip, small_inputs, whole_work
from engine_magi2_helpers import maths_for
from engine_rank_helpers import run_ranks

STOP = 9
# A real job at the smallest length: 540p, one slice, two written frames. Only the network is small.
JOB = Job("magi2", "bf16", "540p", "a small red kite", 5, shape="1:1", frames=2)


def _plan() -> tuple[Magi2Job, RunPlan]:
    clip = clip_of(JOB)
    assert isinstance(clip, Magi2Job)
    sheet, size = planner_sheet(clip, SMALL)
    machines = [MachineFacts(name, 2**33, 2**33, 2**20, Basis.ASSUMED, 1e9, pace) for name, pace in (("a", 1.0), ("b", 2.5))]
    plan = make_plan(machines, sheet, JOB.level, size)
    assert isinstance(plan, RunPlan), plan
    return clip, plan


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("magi2")


@pytest.fixture(scope="module")
def runs(base: Path) -> dict[str, list[dict]]:
    """Every clip of this module, by name, with one result per rank."""
    def clip(name: str, rows: list[int], heads: list[int], **more: Any) -> dict:
        return {"kind": "clip", "magi2": {"job": "full"}, "folder": str(base / name), "rows": rows, "heads": heads, **more}

    job, plan = _plan()
    asked = {"width": job.width, "height": job.height, "seconds": str(job.seconds), "text_rows": job.text_rows,
             "seed": job.seed, "steps": job.steps}
    uneven = [256, 0, 128, 257], [2, 8, 0, 6]
    short = {"job": "full", "steps": 3}
    worlds: dict[int, dict[str, dict]] = {
        1: {"one": clip("one", [641], [16]), "short": clip("short", [641], [16], magi2=short)},
        2: {"two": clip("two", [384, 257], [8, 8]),
            "planned": clip("planned", [row.rows for row in plan.machines],
                            [row.parts * SMALL.piece_heads for row in plan.machines]) | {"magi2": {"job": "bare", **asked}},
            "short, stopped after 1": clip("edges", [128, 513], [14, 2], magi2=short, stop_after=1),
            "short, continued after 1": clip("edges", [640, 1], [0, 16], magi2=short, continue_from=1),
            "short, continued after all": clip("edges", [0, 641], [16, 0], magi2=short, continue_from=3)},
        4: {"four, stopped": clip("stopped", *uneven, stop_in=[STOP, 2], stop_rank=3),
            "four, continued": clip("stopped", [256, 128, 128, 129], [4, 4, 4, 4], continue_from=STOP)},
    }
    found: dict[str, list[dict]] = {}
    for world, jobs in worlds.items():
        ranks = run_ranks(base / f"world{world}", world, list(jobs.values()))
        found |= {name: [rank[index] for rank in ranks] for index, name in enumerate(jobs)}
    return found


def test_a_whole_clip_has_equal_bytes_on_1_2_and_4_processes(runs: dict[str, list[dict]]) -> None:
    """S-SAMP-1: 16 steps with one network run each, with a first picture and a reference of every kind."""
    (one,) = runs["one"]
    assert [step for step, _, _ in one["steps"]] == list(range(1, 17))
    assert len({sha256 for _, sha256, _ in one["steps"]}) == 16
    assert {routed for _, _, routed in one["steps"]} == {641 * 16 * 8 * 2}  # one run through two expert layers
    for rank in runs["two"]:
        assert rank["steps"] == rank["heard"] == one["steps"]


def test_a_stopped_and_continued_clip_equals_an_uninterrupted_one(runs: dict[str, list[dict]]) -> None:
    whole = runs["one"][0]["steps"]
    for rank in runs["four, stopped"]:
        assert (rank["finished_steps"], rank["layer"]) == (STOP, 2), rank
        assert rank["heard"] == whole[:STOP]
    for rank in runs["four, continued"]:
        assert rank["steps"] == whole and rank["heard"] == whole[STOP:]


def test_a_clip_may_stop_after_its_first_and_after_its_last_step(runs: dict[str, list[dict]]) -> None:
    """The shares are as uneven as they can be: one row against 640, and every expert head on one process."""
    whole = runs["short"][0]["steps"]
    assert len(whole) == 3
    for rank in runs["short, stopped after 1"]:
        assert (rank["finished_steps"], rank["layer"], rank["heard"]) == (1, 0, whole[:1]), rank
    for rank in runs["short, continued after 1"]:
        assert (rank["steps"], rank["heard"]) == (whole, whole[1:])
    for rank in runs["short, continued after all"]:
        assert (rank["steps"], rank["heard"]) == (whole, [])


def test_the_saved_steps_hold_the_first_picture_clean(runs: dict[str, list[dict]], base: Path) -> None:
    """S-FIRST-3: slice 0 is the given latent, normalized, after every step, the last one included."""
    model = small_clip()
    given = small_inputs(FULL)
    assert given.first_picture is not None
    clean = (given.first_picture - given.picture_statistics.mean.view(-1, 1, 1, 1)) / (
        given.picture_statistics.deviation.view(-1, 1, 1, 1))
    for folder in ("one", "stopped"):
        assert saved_steps(base / folder) == list(range(1, 17))
        for step in range(1, 17):
            latent = load_step(base / folder, step, model.key).latent
            assert torch.equal(latent["picture"][:, :1], clean)
            assert latent["picture"].shape == (10, 3, 12, 14) and latent["sound"].shape == (14, 18)
    last = model.for_decoders(load_step(base / "one", 16, model.key).latent)
    assert torch.allclose(last["picture"][:, :1], given.first_picture, atol=1e-5)  # S-LAT-2


def test_a_job_runs_as_planned_to_its_final_latents(runs: dict[str, list[dict]], base: Path) -> None:
    """From the engine's job to the last latent: the planned rows, bytes and counts are those that ran."""
    job, plan = _plan()
    assert plan.machines[0].rows != plan.machines[1].rows and plan.machines[0].parts != plan.machines[1].parts
    for machine, rank in zip(plan.machines, runs["planned"], strict=True):
        assert "steps" in rank, rank
        assert len(rank["steps"]) == plan.steps == 16
        assert rank["received"] == plan.steps * sum(entry.receive_bytes for entry in machine.exchanges) > 0
        assert sum(routed for _, _, routed in rank["steps"]) == plan.counts[0].number
    model = Magi2Clip(job, small_inputs(job), RandomWeights(SMALL, 1), plain_maths, SMALL)
    final = load_step(base / "planned", 16, model.key).latent
    assert final["picture"].shape == (10, 1, 45, 45) and final["sound"].shape == (14, 4)


def test_two_steps_written_out_by_hand() -> None:
    """S-IN-2, S-TIME-1, S-SAMP-4, S-SAMP-5 and S-LAT-1: what the clip gives the network and does with its answer."""
    model = small_clip(steps=2)
    given = model._inputs
    generator = torch.Generator().manual_seed(7)
    picture = torch.randn(10, 3, 12, 14, generator=generator)
    sound = torch.randn(14, 18, generator=generator)
    latent = model.first_latent()
    assert torch.equal(latent["picture"][:, 1:], picture[:, 1:]) and torch.equal(latent["sound"], sound)
    picture[:, 0] = latent["picture"][:, 0]
    order = [0, 3, 1, 2]  # references: pictures before videos
    cells = []
    for at in order:
        raw = given.references[at].picture
        if raw is not None:
            for k in range(raw.shape[1]):
                for y in range(raw.shape[2]):
                    for x in range(raw.shape[3]):
                        cells.append((raw[:, k, y, x] - given.picture_statistics.mean) / given.picture_statistics.deviation)
    sounds = [(each.sound[:, j] - given.sound_statistics.mean) / given.sound_statistics.deviation
              for each in given.references if each.sound is not None for j in range(each.sound.shape[1])]
    rows = lay_out(SMALL, model.shape, [each.facts for each in given.references])
    levels = ((1.0, 7 * 0.5 / 4, 0.0), (1.0, 3 * 0.5 / 2, 0.0))  # two steps with shift 7 and 3
    for step in range(2):
        features = torch.zeros(641, 14)
        times = torch.zeros(641, dtype=torch.float64)
        for row in range(504):
            k, y, x = row // 168, row // 14 % 12, row % 14
            features[row, :10] = picture[:, k, y, x]
            times[row] = levels[0][step] if k else 0.0
        for j in range(18):
            features[504 + j], times[504 + j] = sound[:, j], levels[1][step]
        features[504 + 18 + 75 : 504 + 18 + 75 + 11] = torch.stack(sounds)
        features[504 + 18 + 75 + 11 :, :10] = torch.stack(cells)
        with torch.inference_mode():
            work = whole_work(model)
            velocity = forward(SMALL, RandomWeights(SMALL, 1), maths_for(work), work, rows, features, given.text, times)
        for row in range(168, 504):
            k, y, x = row // 168, row // 14 % 12, row % 14
            picture[:, k, y, x] -= velocity[row, :10] * (levels[0][step] - levels[0][step + 1])
        for j in range(18):
            sound[:, j] -= velocity[504 + j] * (levels[1][step] - levels[1][step + 1])
        latent = one_step(model, latent, step)
        assert torch.equal(latent["picture"], picture) and torch.equal(latent["sound"], sound)


def test_a_held_slice_is_a_slice_with_no_velocity() -> None:
    """S-FIRST-3 and S-FIRST-5: the given picture takes the place of slice 0, adds no slice, and is not moved."""
    model, free = small_clip(steps=1), small_clip(steps=1, locked_first=False)
    assert model.rows == free.rows and model.job.length(SMALL) == free.job.length(SMALL)
    start, prediction = model.first_latent(), torch.randn(641, 14, generator=torch.Generator().manual_seed(1))
    still = prediction.clone()
    still[:168] = 0
    held = model.advance(start, prediction, 0)
    moved = free.advance(start, still, 0)
    assert all(torch.equal(held[name], moved[name]) for name in held)


def test_the_clip_lays_references_out_in_the_order_of_the_sequence() -> None:
    """S-SEQ-1 and S-REF-5: changing one reference changes its own rows only, and the clip hears of it."""
    base = small_clip()
    seen = []
    for at, each in enumerate(base._inputs.references):
        for part in ("picture", "sound"):
            tensor = getattr(each, part)
            if tensor is None:
                continue
            references = list(base._inputs.references)
            references[at] = replace(each, **{part: tensor + 1})
            other = Magi2Clip(base.job, replace(base._inputs, references=tuple(references)), RandomWeights(SMALL, 1), plain_maths, SMALL)
            assert other.key != base.key
            changed = [(mine != its).any(1).nonzero().flatten().tolist()
                       for mine, its in zip(base._given, other._given, strict=True)]
            seen.append((at, part, changed))
    assert seen == [
        (0, "picture", [list(range(8)), []]), (1, "picture", [list(range(17, 33)), []]),
        (1, "sound", [[], list(range(5))]), (2, "sound", [[], list(range(5, 11))]),
        (3, "picture", [list(range(8, 17)), []])]


def test_every_choice_around_the_network_that_acts_here_changes_the_clip() -> None:
    """O22, O53, O54 and O57 change the latents; O46 changes what the decoder gets. All stand in the key."""
    plain = small_clip(steps=3)
    first = one_step(plain, plain.first_latent(), 1)
    table = open_choices(Around)
    for name in ("picture_space", "level_start", "network_time", "noise_first", "noise_sound", "noise_generators"):
        for option in table[name].options[1:]:
            other = small_clip(steps=3, around={name: option})
            latent = one_step(other, other.first_latent(), 1)
            assert any(not torch.equal(latent[part], first[part]) for part in latent), name
            assert other.key != plain.key
    left = small_clip(steps=3, around={"picture_undo": "left out"})
    assert torch.equal(left.for_decoders(first)["picture"], first["picture"])
    assert torch.equal(left.for_decoders(first)["sound"], plain.for_decoders(first)["sound"])
    raw = small_clip(steps=3, around={"picture_space": "raw"})
    assert torch.equal(raw.for_decoders(first)["picture"], first["picture"])
    assert torch.equal(raw.first_latent()["picture"][:, :1], small_inputs(FULL).first_picture)
    numbers = plain._inputs.sound_statistics
    wanted = first["sound"] * numbers.deviation[:, None] + numbers.mean[:, None]  # S-LAT-3
    assert torch.equal(plain.for_decoders(first)["sound"], wanted)


def test_everything_that_decides_the_result_is_in_the_key() -> None:
    base = small_clip("bare")
    assert base.key == small_clip("bare").key
    changes: list[dict] = [
        {"seed": 8}, {"steps": 4}, {"width": 64}, {"frames_per_second": "25/2"}, {"seconds": "14/25"}, {"text_rows": 6},
        {"weights": 2}, {"locked_first": True}, {"reference_rows": 44}, {"choices": {"velocity": "clean minus noise"}},
        {"around": {"closing_rows": 1}}, {"around": {"noise_first": "sound"}}]
    assert len({base.key, *(small_clip("bare", **change).key for change in changes)}) == len(changes) + 1
    given = base._inputs
    numbers = given.picture_statistics
    others = [replace(given, text=given.text + 1), replace(given, slot=TextSlot("x")),
              replace(given, picture_statistics=numbers._replace(mean=numbers.mean + 1)),
              replace(given, sound_statistics=given.sound_statistics._replace(deviation=given.sound_statistics.deviation * 2))]
    assert len({base.key, *(Magi2Clip(BARE, each, RandomWeights(SMALL, 1), plain_maths, SMALL).key for each in others)}) == 5


def test_the_record_names_our_own_rules_and_the_slot() -> None:
    """S-TEXT-4, S-NOISE-3 and S-FIRST-1."""
    notes = small_clip().notes()
    assert notes["noise rule"] == OUR_RULE and notes["text around the prompt"] == EMPTY.sha256
    assert notes["first picture filter"] == "lanczos"
    assert {"text features", "first picture", "reference 2 sound", "sound means"} <= set(notes)
    assert "first picture filter" not in small_clip("bare").notes()


def test_inputs_that_do_not_fit_the_job_are_refused() -> None:
    weights = RandomWeights(SMALL, 1)
    inputs, bare = small_inputs(FULL), small_inputs(BARE)
    broken = bare.text.clone()
    broken[1, 1] = float("nan")
    for job, given, says in (
            (BARE, replace(bare, text=bare.text[:4]), "the text has the shape"),
            (BARE, replace(bare, text=broken), "not finite"),
            (BARE, replace(bare, first_picture=torch.zeros(10, 1, 2, 3)), "the first picture has the shape"),
            (replace(BARE, locked_first=True), bare, "the first picture has the shape None"),
            (FULL, inputs, "the references have 0 rows"),
            (replace(BARE, width=56), bare, "multiples of 16"),
            (replace(BARE, seconds=Fraction(31)), bare, "at most 30 seconds")):
        with pytest.raises(ValueError, match=says):
            Magi2Clip(job, given, weights, plain_maths, SMALL, FIRST)
