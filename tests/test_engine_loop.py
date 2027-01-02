"""The engine's step loop with the Tiny model: equal bytes on 1, 2 and 4 processes, stop and continue."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch

from dgx_monarch.engine.link import NoLink, WorldSizeError
from dgx_monarch.engine.loop import (
    Cancelled,
    OtherClipError,
    SavedStepError,
    StepDone,
    latent_digest,
    load_step,
    run_steps,
    save_step,
    saved_steps,
)
from dgx_monarch.engine.models.tiny import TinyClip, TinyConfig, TinyJob
from dgx_monarch.engine.planner.shares import split, split_rows
from dgx_monarch.engine.rows import BLOCK_ROWS
from engine_rank_helpers import run_ranks

ROWS = 641
SMALL = TinyJob(picture=(1, 4, 5), sound=7, text="hi")
SHORT = TinyConfig(layers=("dense", "experts"), steps=3)
BRIEF = {"layers": ["dense", "experts"], "steps": 2}


def _clip(folder: Path, rows: list[int], heads: list[int], **more: object) -> dict:
    return {"kind": "clip", "folder": str(folder), "rows": rows, "heads": heads, **more}


def _even(world: int) -> tuple[list[int], list[int]]:
    """The planner's shares for equal machines; a piece is two heads."""
    rows, pieces = split_rows(ROWS, BLOCK_ROWS, (1.0,) * world), split(4, (1.0,) * world)
    assert rows is not None and pieces is not None
    return list(rows), [2 * count for count in pieces]


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[dict]]:
    """Every clip of this module, by name, with one result per rank."""
    base = tmp_path_factory.mktemp("engine")
    uneven2, uneven4 = ([128, 513], [6, 2]), ([256, 0, 128, 257], [2, 4, 0, 2])
    stop = {"stop_in": [9, 2]}
    plan: dict[int, dict[str, dict]] = {
        2: {
            "two": _clip(base / "two", *_even(2)),
            "two uneven, stopped": _clip(base / "stopped2", *uneven2, **stop, stop_rank=1),
            "two uneven, continued": _clip(base / "stopped2", *uneven2, continue_from=9),
            "two, laid out for four": _clip(base / "refused", *_even(4)),
            "loads two": {"kind": "loads", "rows": [512, 128], "heads": [1, 3], "piece_heads": 1},
            "services two": {"kind": "services", "rows": [128, 172], "heads": [1, 3], "piece_heads": 1},
        },
        4: {
            "four": _clip(base / "four", *_even(4)),
            "four uneven": _clip(base / "uneven4", *uneven4),
            "four, stopped": _clip(base / "stopped4", *_even(4), **stop, stop_rank=3),
            "loads four": {"kind": "loads", "rows": [128, 256, 0, 256], "heads": [0, 2, 1, 1], "piece_heads": 1},
        },
        1: {
            "one": _clip(base / "one", *_even(1)),
            "four, continued on one": _clip(base / "stopped4", *_even(1), continue_from=9),
            "loads one": {"kind": "loads", "rows": [640], "heads": [4], "piece_heads": 2},
            "services one": {"kind": "services", "rows": [300], "heads": [4], "piece_heads": 2},
        },
    }
    results: dict[str, list[dict]] = {}
    for world, jobs in plan.items():
        ranks = run_ranks(base / f"world{world}", world, list(jobs.values()))
        for index, name in enumerate(jobs):
            results[name] = [rank[index] for rank in ranks]
    return results


@pytest.mark.parametrize("name", ["two", "four", "four uneven"])
def test_every_step_has_equal_bytes_on_every_split(runs: dict[str, list[dict]], name: str) -> None:
    (one,) = runs["one"]
    assert [step for step, _, _ in one["steps"]] == list(range(1, 17))
    assert len({sha256 for _, sha256, _ in one["steps"]}) == 16
    assert all(rank["steps"] == rank["heard"] == one["steps"] for rank in runs[name])


@pytest.mark.parametrize(
    ("stopped", "continued"),
    [("two uneven, stopped", "two uneven, continued"), ("four, stopped", "four, continued on one")],
)
def test_a_clip_stopped_after_step_9_ends_with_the_same_record(
    runs: dict[str, list[dict]], stopped: str, continued: str
) -> None:
    whole = runs["one"][0]["steps"]
    for rank in runs[stopped]:
        assert (rank["finished_steps"], rank["layer"]) == (9, 2)
        assert rank["heard"] == whole[:9]
    for rank in runs[continued]:
        assert rank["steps"] == whole  # the nine steps before the stop come back from the saved file
        assert rank["heard"] == whole[9:]


def test_awkward_expert_loads_have_equal_bytes_on_every_split(runs: dict[str, list[dict]]) -> None:
    ranks = runs["loads one"] + runs["loads two"] + runs["loads four"]
    assert len({rank["sha256"] for rank in ranks}) == 1
    assert [rank["routed_rows"] for rank in ranks] == [640 * heads for heads in (4, 1, 3, 0, 2, 1, 1)]


@pytest.mark.parametrize("name", ["services one", "services two"])
def test_a_forward_gets_the_plain_result_of_the_whole_clip(runs: dict[str, list[dict]], name: str) -> None:
    for rank in runs[name]:
        assert (rank.get("experts"), rank.get("attention")) == (True, True), rank


def test_the_row_count_of_a_whole_clip(runs: dict[str, list[dict]]) -> None:
    sheet = TinyConfig()
    wanted = ROWS * sheet.expert_heads * sheet.chosen * sheet.layers.count("experts")
    assert {routed for _, _, routed in runs["one"][0]["steps"]} == {wanted}


def test_a_clip_laid_out_for_four_is_refused_on_two(runs: dict[str, list[dict]]) -> None:
    for rank in runs["two, laid out for four"]:
        assert rank["error"] == "WorldSizeError"


@pytest.fixture(scope="module")
def faults(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, list[dict]]]:
    """Short clips on two ranks in which something goes wrong on one of them."""
    base = tmp_path_factory.mktemp("faults")
    parts = _even(2)
    jobs = {
        "weights": _clip(base / "weights", *parts, sheet=BRIEF, rank1={"job": {"weight_seed": 2}}),
        "text": _clip(base / "text", *parts, sheet=BRIEF, rank1={"job": {"text": "a small red kite over the quiet waves"}}),
        "rows": _clip(base / "rows", *parts, sheet=BRIEF, rank1={"rows": [256, 385]}),
        "heads": _clip(base / "heads", *parts, sheet=BRIEF, rank1={"heads": [6, 2]}),
        "start": _clip(base / "start", *parts, sheet=BRIEF, rank1={"continue_from": 1}),
        "bent": _clip(base / "bent", *parts, sheet=BRIEF, rank1={"bend": 2}),
        "used": _clip(base / "bent", *parts, sheet=BRIEF),
        "unreadable": _clip(base / "bent", *parts, sheet=BRIEF, continue_from=2),
        "deaf": _clip(base / "deaf", *parts, sheet=BRIEF, rank1={"deaf_at": 1}),
        "deaf at the end": _clip(base / "deaf2", *parts, sheet=BRIEF, rank1={"deaf_at": 2}),
        "deaf on rank 0": _clip(base / "deaf0", *parts, sheet=BRIEF, rank0={"deaf_at": 2}),
        "deaf by exit": _clip(base / "deaf3", *parts, sheet=BRIEF, rank1={"deaf_at": 2, "exits": True}),
        "mute": _clip(base / "mute", *parts, sheet=BRIEF, rank1={"mute_at": 4}),
        "mute by exit": _clip(base / "mute2", *parts, sheet=BRIEF, rank1={"mute_at": 4, "exits": True}),
        "mute in a cancel": _clip(base / "mute3", *parts, sheet=BRIEF, stop_after=1, rank1={"mute_at": 3}),
        "after": _clip(base / "after", *parts, sheet=BRIEF),
    }
    ranks = run_ranks(base / "ranks", 2, list(jobs.values()))
    return base, {name: [rank[index] for rank in ranks] for index, name in enumerate(jobs)}


@pytest.mark.parametrize(("name", "named"), [
    ("weights", "key"), ("text", "key"), ("rows", "rows"), ("heads", "heads"), ("start", "continue from"),
])
def test_ranks_that_were_given_different_work_are_refused(
    faults: tuple[Path, dict[str, list[dict]]], name: str, named: str
) -> None:
    base, found = faults
    for rank in found[name]:
        assert rank.get("error") == "LinkError", rank
        assert rank["text"].endswith(f"they differ in: {named}")
        assert rank["heard"] == [] and rank["received"] == 0
    assert not (base / name).exists()


def test_ranks_that_hold_different_latents_stop_unsaved(faults: tuple[Path, dict[str, list[dict]]]) -> None:
    base, found = faults
    for rank in found["bent"]:
        assert rank.get("error") == "LinkError", rank
        assert "different latents after step 2" in rank["text"]
        assert [step for step, _, _ in rank["heard"]] == [1]
    assert saved_steps(base / "bent") == [1]


@pytest.mark.parametrize(("name", "words"), [("used", "already holds 1"), ("unreadable", "cannot be read")])
def test_a_folder_fault_on_rank_0_stops_every_rank_at_once(
    faults: tuple[Path, dict[str, list[dict]]], name: str, words: str
) -> None:
    first, second = faults[1][name]
    assert first.get("error") == "SavedStepError" and words in first["text"]
    assert second.get("error") == "LinkError" and "rank 0 could not" in second["text"]
    assert max(first["seconds"], second["seconds"]) < 60  # the timeout is 120
    # No rank was left behind in an exchange: the next clip on the same ranks runs.
    assert all(len(rank["steps"]) == 2 for rank in faults[1]["after"])


@pytest.mark.parametrize(("name", "at", "own", "words", "steps"), [
    ("deaf", 1, "the page is gone", "rank 1 failed in on_step after step 1", [1]),
    ("deaf at the end", 1, "the page is gone", "rank 1 failed in on_step after step 2", [1, 2]),
    ("deaf on rank 0", 0, "the page is gone", "rank 0 failed in on_step after step 2", [1, 2]),
    ("deaf by exit", 1, "the page is gone", "rank 1 failed in on_step after step 2", [1, 2]),
    ("mute", 1, "the cancel button is gone", "rank 1 failed in cancelled before layer 1 of step 2", [1]),
    ("mute by exit", 1, "the cancel button is gone", "rank 1 failed in cancelled before layer 1 of step 2", [1]),
    # Rank 0 asks for a cancel in the same exchange: the failure is what both hear of.
    ("mute in a cancel", 1, "the cancel button is gone", "rank 1 failed in cancelled before layer 0 of step 2", [1]),
])
def test_a_callback_that_fails_on_one_rank_stops_every_rank_at_once(
    faults: tuple[Path, dict[str, list[dict]]], name: str, at: int, own: str, words: str, steps: list[int]
) -> None:
    ranks = faults[1][name]
    failed, other = ranks[at], ranks[1 - at]
    assert (failed.get("error"), failed.get("text")) == ("SystemExit" if "exit" in name else "RuntimeError", own)
    assert (other.get("error"), other.get("text")) == ("LinkError", words)
    for rank in ranks:
        assert "steps" not in rank and rank["seconds"] < 60
        assert [step for step, _, _ in rank["heard"]] == steps
    assert all(len(rank["steps"]) == 2 for rank in faults[1]["after"])


def _run(model: TinyClip, folder: Path, **more) -> list[StepDone]:
    return run_steps(model, NoLink(), rows=(model.rows,), heads=(model.heads,), folder=folder, **more)


def test_a_clip_for_two_is_refused_on_one(tmp_path: Path) -> None:
    model = TinyClip(SMALL, SHORT)
    with pytest.raises(WorldSizeError):
        run_steps(model, NoLink(), rows=(model.rows, 0), heads=(4, 4), folder=tmp_path)
    assert saved_steps(tmp_path) == []


def test_parts_that_do_not_hold_the_clip_are_refused(tmp_path: Path) -> None:
    model = TinyClip(SMALL, SHORT)
    with pytest.raises(ValueError, match="the clip has"):
        run_steps(model, NoLink(), rows=(model.rows + 1,), heads=(8,), folder=tmp_path)


def test_every_step_is_saved_with_its_digest(tmp_path: Path) -> None:
    model = TinyClip(SMALL, SHORT)
    done = _run(model, tmp_path)
    assert saved_steps(tmp_path) == [1, 2, 3]
    for step, sha256, _ in done:
        saved = load_step(tmp_path, step, model.key)
        assert latent_digest(saved.latent) == sha256
        assert list(saved.done) == done[:step]
    assert _run(model, tmp_path, continue_from=3) == done
    assert not list(tmp_path.glob("*.part"))


def test_a_cancel_after_a_step_keeps_that_step(tmp_path: Path) -> None:
    model = TinyClip(SMALL, SHORT)
    heard: list[StepDone] = []
    with pytest.raises(Cancelled) as stop:
        _run(model, tmp_path, on_step=heard.append, cancelled=lambda: bool(heard))
    assert (stop.value.finished_steps, stop.value.layer) == (1, 0)
    assert [done.step for done in heard] == saved_steps(tmp_path) == [1]


def test_a_new_clip_never_writes_over_saved_steps(tmp_path: Path) -> None:
    _run(TinyClip(SMALL, SHORT), tmp_path)
    with pytest.raises(SavedStepError, match="already holds 3"):
        _run(TinyClip(SMALL, SHORT), tmp_path)


def _done(latent: dict[str, torch.Tensor], steps: int = 1) -> list[StepDone]:
    return [StepDone(step, latent_digest(latent), 5) for step in range(1, steps + 1)]


def test_a_saved_step_that_does_not_fit_is_refused(tmp_path: Path) -> None:
    model = TinyClip(SMALL, SHORT)
    latent = model.first_latent()
    save_step(tmp_path, model.key, latent, _done(latent))
    with pytest.raises(SavedStepError, match="cannot be read"):
        _run(model, tmp_path, continue_from=2)
    with pytest.raises(SavedStepError, match="another clip"):
        _run(TinyClip(TinyJob(picture=(1, 4, 5), sound=7, text="ho"), SHORT), tmp_path, continue_from=1)
    shutil.copy(tmp_path / "step-0001.safetensors", tmp_path / "step-0002.safetensors")
    with pytest.raises(SavedStepError, match="another step"):
        _run(model, tmp_path, continue_from=2)
    half = {"picture": latent["picture"]}
    save_step(tmp_path, model.key, half, _done(half))
    with pytest.raises(SavedStepError, match="other tensors"):
        _run(model, tmp_path, continue_from=1)


def test_one_changed_byte_in_a_saved_step_is_refused(tmp_path: Path) -> None:
    model = TinyClip(SMALL, SHORT)
    latent = model.first_latent()
    save_step(tmp_path, model.key, latent, _done(latent))
    path = tmp_path / "step-0001.safetensors"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(SavedStepError, match="does not match its digest"):
        load_step(tmp_path, 1, model.key)


def test_a_changed_digest_of_an_earlier_step_is_refused(tmp_path: Path) -> None:
    """A continued clip takes the results of the steps before from this file, so they are as safe as the latent."""
    model = TinyClip(SMALL, SHORT)
    latent, other = model.first_latent(), {"picture": torch.zeros(1)}
    save_step(tmp_path, model.key, latent, [StepDone(1, latent_digest(other), 5), StepDone(2, latent_digest(latent), 5)])
    path = tmp_path / "step-0002.safetensors"
    first, data = latent_digest(other).encode(), path.read_bytes()
    assert load_step(tmp_path, 2, model.key).done[0].sha256.encode() == first and data.count(first) == 1
    path.write_bytes(data.replace(first, first[::-1]))
    with pytest.raises(SavedStepError, match="says about its clip does not match its digest") as caught:
        load_step(tmp_path, 2, model.key)
    assert not isinstance(caught.value, OtherClipError)


def test_seed_text_and_weights_all_reach_the_picture_and_the_sound(tmp_path: Path) -> None:
    jobs = {
        "same": SMALL,
        "seed": TinyJob(picture=(1, 4, 5), sound=7, text="hi", seed=8),
        "text": TinyJob(picture=(1, 4, 5), sound=7, text="ho"),
        "weights": TinyJob(picture=(1, 4, 5), sound=7, text="hi", weight_seed=2),
    }
    ends = {}
    for name, job in jobs.items():
        model = TinyClip(job, SHORT)
        _run(model, tmp_path / name)
        ends[name] = load_step(tmp_path / name, 3, model.key).latent
    for part in ("picture", "sound"):
        assert all(not torch.equal(ends["same"][part], ends[name][part]) for name in ("seed", "text", "weights"))


def test_a_value_that_is_not_finite_stops_the_clip_unsaved(tmp_path: Path) -> None:
    class Broken(TinyClip):
        def advance(self, latent, prediction, step):
            return super().advance(latent, prediction * (float("nan") if step == 1 else 1.0), step)

    heard: list[StepDone] = []
    with pytest.raises(FloatingPointError, match="after step 2"):
        _run(Broken(SMALL, SHORT), tmp_path, on_step=heard.append)
    assert saved_steps(tmp_path) == [1]
    assert [done.step for done in heard] == [1]  # what ran before the failure is still known
