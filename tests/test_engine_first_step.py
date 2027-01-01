"""The measuring tool for one step, from end to end on the small copy with random weights and a made up clip."""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import replace
from math import ceil
from pathlib import Path
from typing import Any

import pytest
import torch
from benchmark.engine import guard
from benchmark.engine.magi2 import first_step, lockstep
from benchmark.engine.magi2.estimate import estimate
from benchmark.engine.magi2.inputs import Given, TextFile, cut, prepare, read_clip
from benchmark.engine.magi2.scores import marks, plain_controls, spread_of_rows, stream_marks
from benchmark.engine.magi2.variants import read_variant, read_variants
from safetensors.torch import save_file

from dgx_monarch.engine.link import NoLink
from dgx_monarch.engine.loop import ROUTED_ROWS, Work
from dgx_monarch.engine.maths.plain import plain_maths
from dgx_monarch.engine.models.magi2 import forward
from dgx_monarch.engine.models.magi2.rows import PICTURE
from dgx_monarch.engine.models.magi2.sheet import Magi2Sheet
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights

LIST = Path(first_step.__file__).with_name("variants.txt")
SHEET = replace(SMALL, picture_channels=48, sound_channels=64)
CPU = torch.device("cpu")
SLICES, HEIGHT, WIDTH = 5, 6, 8
FRAMES = 4 * (SLICES - 1) + 1
SOUND = ceil(FRAMES / 12.5 * 44100 / 1024)


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A clip, the text features of its caption and of another one, and both statistics."""
    home = tmp_path_factory.mktemp("clips")
    draw = torch.Generator().manual_seed(5)
    save_file({"picture": torch.randn(48, SLICES, HEIGHT, WIDTH, generator=draw),
               "sound": torch.randn(SOUND, 64, generator=draw)}, home / "made.safetensors")
    (home / "clips.json").write_text(json.dumps({"made": {
        "file": "made.safetensors", "sha256": hashlib.sha256((home / "made.safetensors").read_bytes()).hexdigest(),
        "caption": "own words", "seconds": FRAMES / 12.5, "frames_per_second": 12.5, "frames": FRAMES}}))
    for name, rows, noted in (("own words", 9, lambda notes: notes),
                              ("other words", 7, lambda notes: {"record": json.dumps(notes)})):  # both forms are in use
        save_file({"bare, closed | 2": torch.randn(rows, 20, generator=draw), "bare | 0": torch.randn(rows - 2, 20, generator=draw),
                   "bare | 0 | ids": torch.arange(rows - 2)}, home / f"{name.split()[0]}.safetensors",
                  metadata=noted({"caption_sha256": hashlib.sha256(name.encode()).hexdigest()}))
    (home / "list.txt").write_text("first:\n\n# a remark\nraw: picture_space=raw\ncontrol: picture_rows=shuffled,caption=other\n")
    (home / "config.json").write_text(json.dumps({
        "latents_mean": [-0.2289, *[0.1] * 46, -0.0667], "latents_std": [0.4765, *[1.5] * 46, 0.7744]}))
    return home


@pytest.fixture(scope="module")
def given(folder: Path) -> Given:
    from dgx_monarch.engine.models.magi2.latents import picture_statistics

    made = Given(SHEET, read_clip(folder, "made"), TextFile(folder / "own.safetensors"), TextFile(folder / "other.safetensors"),
                 picture_statistics((folder / "config.json").read_bytes()), None, 1)
    made.check()
    return made


def quiet(layer: int, walkers: Any, reading_s: float) -> None:
    pass


class CountedWeights(RandomWeights):
    """Counts how often each tensor is asked for, and may fail at one."""

    def __init__(self, broken: str = "") -> None:
        super().__init__(SHEET, 3)
        self.asked: list[str] = []
        self.broken = broken

    def __getitem__(self, name: str) -> torch.Tensor:
        self.asked.append(name)
        if name == self.broken:
            raise OSError("the drive is gone")
        return super().__getitem__(name)

    def fused_expert_head(self, layer: int, head: int) -> Any:
        self.asked.append(f"{layer} head {head}")
        return super().fused_expert_head(layer, head)


def test_side_by_side_gives_the_bytes_of_the_network_alone(given: Given) -> None:
    variants = read_variants(LIST.read_text().splitlines())
    runs = [*(prepare(given, variant, 10) for variant in variants), prepare(given, variants[0], 15)]
    before = [[part.clone() for part in (run.features, run.text, run.times, *run.rows)] for run in runs]
    source, seen = CountedWeights(), []
    outcomes, held = lockstep.walk(runs, SHEET, source, CPU, lambda layer, walkers, seconds: seen.append(layer))

    answers = []
    for run, outcome, kept in zip(runs, outcomes, before, strict=True):
        work = Work(NoLink(), (len(run.features),), (SHEET.expert_heads,), SHEET.piece_heads, lambda: False)
        with torch.inference_mode():
            maths = plain_maths(work.sizes(SHEET.experts, SHEET.expert_width, SHEET.expert_hidden))
            alone = forward(SHEET, RandomWeights(SHEET, 3), maths, work, run.rows, run.features, run.text, run.times, run.choices)
        assert outcome.failed is None and outcome.answer is not None
        assert torch.equal(outcome.answer, alone), run.variant.name
        assert all(map(torch.equal, kept, (run.features, run.text, run.times, *run.rows)))
        assert sum(int(load.sum()) for load in outcome.loads.values()) == work.counts()[ROUTED_ROWS]
        assert [len(sizes) for sizes in outcome.sizes] == [SHEET.streams] * SHEET.layers
        answers.append(outcome.answer)
    # Each variant does something: no two answers are the same.
    assert not any(a.shape == b.shape and torch.equal(a, b) for i, a in enumerate(answers) for b in answers[:i])
    assert seen == list(range(SHEET.layers))
    assert len(source.asked) == len(set(source.asked)) == held.reads, "a tensor was read twice"
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("variant-")]


def test_the_size_of_a_state_is_told_for_each_stream() -> None:
    state = torch.cat([torch.full((3, SHEET.width), size) for size in (1.0, 2.0, 0.5, 4.0)], dim=1).bfloat16()
    assert lockstep.stream_sizes(state, SHEET.streams) == [1.0, 2.0, 0.5, 4.0]


def test_a_variant_that_explodes_leaves_the_others_alone(given: Given) -> None:
    good, bad = (prepare(given, read_variant(name), 10) for name in ("good", "bad"))
    bad = bad._replace(features=torch.full_like(bad.features, torch.inf))
    (broken, whole), _ = lockstep.walk([bad, good], SHEET, CountedWeights(), CPU, quiet)
    (alone,), _ = lockstep.walk([good], SHEET, CountedWeights(), CPU, quiet)
    assert broken.answer is None and broken.failed and "finite" in broken.failed
    assert whole.answer is not None and alone.answer is not None and torch.equal(whole.answer, alone.answer)


def test_weights_that_cannot_be_read_end_the_walk(given: Given) -> None:
    runs = [prepare(given, read_variant(name), 10) for name in ("one", "two")]
    with pytest.raises(lockstep.SourceFailed, match="the drive is gone"):
        lockstep.walk(runs, SHEET, CountedWeights("block.layers.2.attention.sinks"), CPU, quiet)
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("variant-")]


def test_the_scores_of_answers_that_are_known() -> None:
    draw = torch.Generator().manual_seed(1)
    clean, noise = torch.randn(40, 8, generator=draw), torch.randn(40, 8, generator=draw)
    target = noise - clean
    assert marks(target, target)["score"] == 0.0
    assert marks(torch.zeros_like(target), target) == {
        "score": 1.0, "cosine": None, "size": 0.0, "best_factor": None, "score_at_best_factor": 1.0}
    assert marks(-target, target)["score"] == 4.0
    half = marks(target / 2, target)
    assert (half["score"], half["size"], half["best_factor"], half["score_at_best_factor"]) == (0.25, 0.5, 2.0, 0.0)
    assert half["cosine"] == pytest.approx(1.0)
    assert marks(target * torch.nan, target)["score"] is None

    wrong = target.clone()
    wrong[8:16] = 0  # the second of five parts
    wrong[:, 6:] *= -1  # the last quarter of the channels
    found = stream_marks(wrong, clean, noise, 5)
    assert found["by_slice"][1] == 1.0 and found["by_slice"][0] > 0
    assert found["by_quarter_of_channels"][3] > 3 > 1 > found["by_quarter_of_channels"][0] > 0
    plain = plain_controls(0.8 * noise + 0.2 * clean, clean, noise)
    assert (plain["zero"], plain["sign_turned"]) == (1.0, 4.0)
    assert plain["input_at_best_factor"] is not None and 0.5 < plain["input_at_best_factor"] < 1


def test_the_spread_over_the_experts() -> None:
    even, one = torch.full((2, 4), 3), torch.tensor([[12, 0, 0, 0], [3, 3, 3, 3]])
    assert spread_of_rows(even)["evenness"] == pytest.approx(1.0) and spread_of_rows(even)["fullest"] == 1.0
    found = spread_of_rows(one)
    assert found["evenness_of_worst_head"] == pytest.approx(0.0) and found["fullest_of_worst_head"] == 4.0
    assert found["idle_experts_of_worst_head"] == 3 and found["rows"] == 24


def test_the_input_is_clean_and_noise_at_the_level_of_each_stream(given: Given) -> None:
    run = prepare(given, read_variant("first"), 10)
    assert (run.facts["level_picture"], run.facts["level_sound"]) == pytest.approx((0.8077, 0.6429), abs=5e-5)
    for truth, level in ((run.picture, run.facts["level_picture"]), (run.sound, run.facts["level_sound"])):
        assert isinstance(level, float)
        assert torch.allclose(truth.given, (1 - level) * truth.clean + level * truth.noise)
    cell = run.picture.clean[2 * HEIGHT * WIDTH + 3 * WIDTH + 4]  # slice 2, row 3, column 4
    assert torch.equal(cell, given.clip.picture[:, 2, 3, 4])
    assert torch.equal(run.features[len(run.picture.clean) + 7], run.sound.given[7])
    assert set(run.times.tolist()) == {run.facts["level_picture"], run.facts["level_sound"], 0.0}


def test_what_the_controls_and_the_other_spaces_change(given: Given) -> None:
    first, shuffled, other, none, raw = (prepare(given, read_variant(line), 10) for line in (
        "a", "b: picture_rows=shuffled", "c: caption=other", "d: caption=none", "e: picture_space=raw"))
    cells = first.rows.kinds == PICTURE
    assert torch.equal(first.features, shuffled.features) and not torch.equal(first.rows.places, shuffled.rows.places)
    assert torch.equal(first.rows.places[~cells], shuffled.rows.places[~cells])
    assert sorted(first.rows.places[cells].tolist()) == sorted(shuffled.rows.places[cells].tolist())
    assert [len(run.text) for run in (first, other, none)] == [9, 7, 0]
    assert raw.facts["noise_sha256"] == first.facts["noise_sha256"]
    assert torch.allclose(raw.picture.clean[:, 1], first.picture.clean[:, 1] * 1.5 + 0.1)
    with pytest.raises(ValueError, match="needs the sound of another clip"):
        prepare(given, read_variant("i: sound=other"), 10)
    strange = replace(given, other_sound=given.clip.sound.flip(1))
    strange.check()
    mixed = prepare(strange, read_variant("i: sound=other"), 10)
    assert torch.equal(mixed.sound.clean, first.sound.clean.flip(0)) and torch.equal(mixed.picture.clean, first.picture.clean)
    assert torch.equal(mixed.rows.places, first.rows.places) and torch.equal(mixed.sound.noise, first.sound.noise)
    with pytest.raises(ValueError, match="the other sound is"):
        replace(given, other_sound=given.clip.sound[:, 1:]).check()
    with pytest.raises(ValueError, match="needs the sound statistics"):
        prepare(given, read_variant("f: stored_latents=raw"), 10)
    assert given.text.pick(read_variant("g: prompt_form=bare").around)[0] == "bare | 0"
    with pytest.raises(ValueError, match="no features 'user turn"):
        prepare(given, read_variant("h: prompt_form=user turn"), 10)


def test_a_piece_is_a_clip_of_its_own(given: Given) -> None:
    clip = given.clip
    centre, corner = (cut(clip, SHEET, (2, 4), 3, place) for place in ("centre", "corner"))
    assert torch.equal(centre.picture, clip.picture[:, :3, 2:4, 2:6])
    assert torch.equal(corner.picture, clip.picture[:, :3, :2, :4])
    assert (centre.frames, centre.seconds) == (9, 0.72) and centre.sound.shape[1] == ceil(9 / 12.5 * 44100 / 1024)
    assert cut(clip, SHEET, None, None, "centre").sound is clip.sound
    with pytest.raises(ValueError, match="does not fit"):
        cut(clip, SHEET, (7, 4), None, "centre")


def test_variants_are_read_strictly() -> None:
    found = {variant.name: variant for variant in read_variants(LIST.read_text().splitlines())}
    both = found["write first and table turned"].choices
    assert (both.coefficient_order, both.mixing_direction) == ("write read mix", "column is output")
    assert found["first candidates"].facts() == ""
    based = read_variant("x: turn=forward,sound_time=middle, over the asked length", "turn=backward,time_first=sine")
    assert based.facts() == "time_first=sine,sound_time=middle, over the asked length"
    for line, reason in (("no_such: field=1", "names no open choice"), (": turn=backward", "has no name"),
                         ("x: turn=left", "options are"), ("x: caption=mine", "options are"),
                         ("x: noise_first=sound", "same noise"), ("x: reference_word=0", "no reference"),
                         ("x: turn=backward,turn=forward", "second time")):
        with pytest.raises(ValueError, match=reason):
            read_variant(line)
    with pytest.raises(ValueError, match="same fields"):
        read_variants(["a", "b: turn=forward"])


def options(folder: Path, out: Path, *more: str) -> list[str]:
    return ["--role", "worker", "--out", str(out), "--clips", str(folder), "--clip", "made",
            "--text", str(folder / "own.safetensors"), "--other-text", str(folder / "other.safetensors"),
            "--picture-statistics", str(folder / "config.json"), "--variants", str(folder / "list.txt"), *more]


def test_from_end_to_end(folder: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    line = options(folder, tmp_path, "--small-copy", "3", "--device", "cpu", "--cells", "4", "6", "--points", "10", "14")
    assert first_step.main(line) == 0
    (path,) = tmp_path.glob("*.json")
    written = path.read_text(encoding="utf-8")
    assert str(folder) not in written and "NaN" not in written
    record = json.loads(written)
    assert len(record["samples"]) == 2 * 3
    assert record["summary"]["weights"] == "random numbers from seed 3"
    assert record["summary"]["clip"]["picture"] == [48, SLICES, 4, 6]
    assert [row["layer"] for row in record["summary"]["layers"]] == list(range(SHEET.layers))
    assert {sample["noise_sha256"] for sample in record["samples"]} == {record["samples"][0]["noise_sha256"]}
    for sample in record["samples"]:
        assert sample["failed"] is None and set(sample["expert_loads"]) == {"1", "2"}
        for stream in ("picture", "sound"):
            assert len(sample[stream]["by_slice"]) == SLICES and len(sample[stream]["by_quarter_of_channels"]) == 4
            assert sample[stream]["score"] > 0.5  # random weights know nothing
            plain = sample[f"{stream}_without_a_network"]
            assert (plain["zero"], plain["sign_turned"]) == (1.0, 4.0)
    shown = capsys.readouterr().out
    assert "layer 3 of 0 to 3" in shown and "control, point 14" in shown


def test_wrong_inputs_are_refused_before_the_start(folder: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for more, reason in ((["--small-copy", "1", "--points", "16"], "grid points"), ([], "either --weights"),
                         (["--small-copy", "1", "--text", str(folder / "other.safetensors")], "do not belong"),
                         (["--small-copy", "1", "--clip", "none"], "there is no clip"),
                         (["--small-copy", "1", "--expert-layers", "0"], "layers with experts"),
                         (["--weights", str(tmp_path)], "the network takes")):
        with pytest.raises(SystemExit) as stopped:
            first_step.main(options(folder, tmp_path, "--device", "cpu", *more))
        assert stopped.value.code == 2 and reason in capsys.readouterr().err
    assert not list(tmp_path.glob("*.json"))


def test_a_run_on_the_gpu_goes_through_the_guard(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[Any] = []

    def run(module: str, args: Any, argv: Any, need: Any, measure: Any) -> int:
        asked.append((module, need))
        return 0

    monkeypatch.setattr(guard, "run", run)
    assert first_step.main(options(folder, tmp_path, "--small-copy", "1")) == 0
    ((module, need),) = asked
    assert module == "benchmark.engine.magi2.first_step" and need.memory > 4 * 1024**3
    assert "estimate:" in capsys.readouterr().out


def test_the_estimate_grows_with_rows_and_runs() -> None:
    sheet = Magi2Sheet()
    one, two, whole = (estimate(sheet, rows, runs, 10**9) for rows, runs in ((7959, 1), (7959, 2), (30807, 1)))
    assert two.operations == 2 * one.operations and one.operations < whole.operations
    state = 2 * 7959 * 4 * 6144
    assert state < two.memory - one.memory < 3 * state
    assert one.reading_s == two.reading_s > 0
