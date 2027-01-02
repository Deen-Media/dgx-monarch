"""Whole jobs on the CPU, from a job file to a film: what the record says, and what stopping and going on changes."""
from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from itertools import cycle, islice
from pathlib import Path

import pytest
import torch

from dgx_monarch.engine.api import JobState, from_json
from dgx_monarch.engine.loop import saved_steps
from dgx_monarch.engine.models.magi2 import opening
from dgx_monarch.engine.models.magi2.small import SMALL
from dgx_monarch.engine.output.mp4 import MovieError
from dgx_monarch.engine.session import run as session_run
from dgx_monarch.engine.session.job_file import read_job_file
from dgx_monarch.engine.session.journal import FILM, record_path, steps_folder
from dgx_monarch.engine.session.rank import RankSpec, open_held, run_rank
from dgx_monarch.engine.session.record import RankRecord
from dgx_monarch.engine.session.refused import JobRefused
from engine_session_helpers import CONFIG, SMALL_JOB, TINY, StandIn, put_small_magi2_in_place, small_magi2, write_job

pytestmark = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                reason="needs the programs ffmpeg and ffprobe")


@pytest.fixture(autouse=True)
def own_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("ENGINE_LOCK", str(tmp_path / "lock"))
    put_small_magi2_in_place(monkeypatch.setattr)


def never() -> bool:
    return False


def after(count: int) -> Callable[[], bool]:
    """Say True from the question number ``count`` on."""
    asked: list[int] = []
    return lambda: asked.append(1) or len(asked) >= count


def spec_of(path: Path, folder: str | None = None, **changes: object) -> RankSpec:
    file = read_job_file(path)
    out, weights, files = file.places(path.parent)
    spec = RankSpec(file.job, 0, 1, None, path.parent / folder if folder else out, weights, files, file.plain, device="cpu")
    return replace(spec, **changes)  # type: ignore[arg-type]


@pytest.fixture(params=["tiny", "magi2"])
def job(request, tmp_path) -> Path:
    return write_job(tmp_path / "job.json", TINY, "out") if request.param == "tiny" else small_magi2(tmp_path)


def on_disk(spec: RankSpec) -> RankRecord:
    return from_json(record_path(spec.folder, 0).read_bytes(), RankRecord)


def results(record: RankRecord) -> tuple[object, ...]:
    """Everything of a record that must not depend on how often the job was stopped."""
    return ([(row.step, row.sha256, row.counts) for row in record.steps], record.digests, record.settings, record.choices,
            record.weights, record.rows, [row.sha256 for row in record.artifacts])


def probe(file: Path) -> dict[str, dict[str, str]]:
    said = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(file)],
                          capture_output=True, check=True)
    return {row["codec_type"]: row for row in json.loads(said.stdout)["streams"]}


def test_a_job_becomes_a_film_and_its_record_says_how(job):
    spec = spec_of(job)
    record = run_rank(spec, never)
    assert record == on_disk(spec) and record.state is JobState.FINISHED and record.failure is None
    film = probe(spec.folder / FILM)
    settings = {row.name: row.value for row in record.settings}
    magi2 = spec.job.model == "magi2"
    assert (film["video"]["width"], film["video"]["height"]) == ((64, 48) if magi2 else (14, 12))
    assert int(film["video"]["nb_read_frames"]) == (9 if magi2 else 4)  # at 25 a second the last one is there twice
    assert Fraction(film["video"]["avg_frame_rate"]) == (Fraction(25, 2) if magi2 else 25)
    assert film["audio"]["channels"] == 2
    assert {row.kernel for row in record.kernels} == {"plain"} and len(record.kernels) == 8
    assert len(record.steps) == (16 if magi2 else 3) and all(row.seconds > 0 for row in record.steps)
    assert saved_steps(steps_folder(spec.folder)) == [row.step for row in record.steps]
    assert [row.name for row in record.digests] == ["latents", "frames", "sound"]
    assert record.digests[0].value == record.steps[-1].sha256 and settings["device"] == "cpu"
    measured = {row.name: row for row in record.measurements}
    assert measured["bytes that the weights gave"].measured > measured["memory of the weights"].measured > 0
    assert measured["swapped out of memory, whole machine"].planned == 0
    assert {"ffmpeg", "torch", "python"} <= {row.name for row in record.versions}
    if magi2:
        assert measured["memory of the weights"].planned == measured["memory of the weights"].measured  # with one bank
        (weights,) = StandIn.used()
        assert weights.closed and weights.most_out == 1 and weights.out == 0
        assert weights.given == 16 * 2 * SMALL.expert_heads
        assert len(weights.names) == len(set(weights.names))  # the reader of files would read them again in each step
        assert settings["picture decoder"] == "TurboVAED" and settings["text rows"] == "29"
        assert [row.name for row in record.weights] == ["network", "picture decoder", "sound decoder", "text encoder"]
        assert "gate input" in {row.name for row in record.choices}


@pytest.mark.parametrize("question", [1, 7, "first frame"])
def test_a_stopped_job_goes_on_to_the_same_bytes(job, question):
    whole = run_rank(spec_of(job, "whole"), never)
    layers = 4
    count = len(whole.steps) * layers + 2 if question == "first frame" else question
    spec = spec_of(job, "stopped")
    stopped = run_rank(spec, after(count))
    assert stopped == on_disk(spec) and stopped.state is JobState.CANCELLED and not stopped.artifacts
    done = min((count - 1) // layers, len(whole.steps))
    assert len(stopped.steps) == done and not (spec.folder / FILM).exists()
    assert not list(spec.folder.glob(".*"))
    ended = run_rank(replace(spec, continue_from=done), never)
    assert results(ended) == results(whole) and ended.continued_from == done
    assert [row.seconds for row in ended.steps[:done]] == [row.seconds for row in stopped.steps]
    assert from_json((spec.folder / "record-rank0.1.json").read_bytes(), RankRecord) == stopped


def test_a_job_can_stop_itself_after_a_step(job):
    spec = spec_of(job, stop_after=2)
    assert len(run_rank(spec, never).steps) == 2 and on_disk(spec).state is JobState.CANCELLED


def test_a_fault_is_written_down_and_raised(job, monkeypatch):
    spec = spec_of(job)

    def broken(*_: object) -> None:
        raise MovieError("the drive is full")

    with monkeypatch.context() as patch:
        patch.setattr(session_run, "write_movie", broken)
        with pytest.raises(MovieError):
            run_rank(spec, never)
    failed = on_disk(spec)
    assert failed.state is JobState.FAILED and failed.failure == "MovieError: the drive is full"
    steps = len(failed.steps)
    assert run_rank(replace(spec, continue_from=steps), never).state is JobState.FINISHED
    assert results(on_disk(spec)) == results(run_rank(spec_of(job, "whole"), never))


@pytest.mark.parametrize("frames", [8, 10])
def test_a_film_with_a_wrong_number_of_frames_never_gets_its_name(frames, tmp_path, monkeypatch):
    spec = spec_of(small_magi2(tmp_path))
    real = opening._one_by_one
    monkeypatch.setattr(opening, "_one_by_one", lambda pieces: islice(cycle(list(real(pieces))), frames))
    with pytest.raises(MovieError, match=f"gave {frames} frames in place of 9"):
        run_rank(spec, never)
    assert on_disk(spec).state is JobState.FAILED and not (spec.folder / FILM).exists() and not list(spec.folder.glob(".*"))


def test_a_film_is_made_again_from_the_saved_steps(job):
    spec = spec_of(job)
    first = run_rank(spec, never)
    last = replace(spec, continue_from=len(first.steps))
    with pytest.raises(JobRefused, match="move it away and start with --continue"):
        run_rank(last, never)
    (spec.folder / FILM).unlink()
    assert results(run_rank(last, never)) == results(first)


def test_a_kill_while_an_earlier_record_is_set_aside_loses_nothing(tmp_path, monkeypatch):
    """Once the new record had no file yet and the old one had lost its name, and the times of its steps were gone."""
    spec = spec_of(write_job(tmp_path / "job.json", TINY, "out"))
    stopped = run_rank(replace(spec, stop_after=2), never)

    def killed(self: session_run.Journal) -> None:
        raise SystemExit

    with monkeypatch.context() as patch:
        patch.setattr(session_run.Journal, "_write", killed)
        with pytest.raises(SystemExit):
            run_rank(replace(spec, continue_from=2), never)
    assert on_disk(spec) == stopped
    ended = run_rank(replace(spec, continue_from=2), never)
    assert [row.seconds for row in ended.steps[:2]] == [row.seconds for row in stopped.steps]


def test_a_record_that_cannot_be_written_does_not_hide_the_first_fault(tmp_path, monkeypatch):
    spec = spec_of(write_job(tmp_path / "job.json", TINY, "out"))
    real = session_run.Journal._write

    def full(self: session_run.Journal) -> None:
        if self.record.steps:
            raise OSError(28, "No space left on device")
        real(self)

    monkeypatch.setattr(session_run.Journal, "_write", full)
    with pytest.raises(OSError, match="No space left") as caught:
        run_rank(spec, never)
    assert "could not be written either" in caught.value.__notes__[0]
    assert on_disk(spec).state is JobState.RUNNING and saved_steps(steps_folder(spec.folder)) == [1]


def test_open_weights_serve_two_jobs_and_no_other_model(tmp_path):
    first = spec_of(small_magi2(tmp_path))
    second = replace(first, job=replace(SMALL_JOB, seed=8), folder=tmp_path / "second")
    alone = [run_rank(replace(each, folder=tmp_path / f"alone-{at}"), never) for at, each in enumerate((first, second))]
    StandIn.opened.clear()
    with open_held(first) as held:
        together = [run_rank(each, never, held) for each in (first, second)]
        (weights,) = StandIn.used()
        assert not weights.closed
        other = spec_of(write_job(tmp_path / "tiny.json", TINY, "tiny"))
        with pytest.raises(JobRefused, match="opened for another model"):
            run_rank(other, never, held)
        with pytest.raises(JobRefused, match="Another engine job"):
            run_rank(other, never)
    assert weights.closed and [results(each) for each in together] == [results(each) for each in alone]
    assert together[0].digests != together[1].digests


def test_only_the_weights_of_an_own_run_are_gone_before_the_decoders_come(tmp_path, monkeypatch):
    spec, seen = spec_of(small_magi2(tmp_path)), []
    real = session_run.write_movie

    def looked(*given: object) -> object:
        seen.append(StandIn.used()[-1].closed)
        return real(*given)  # type: ignore[arg-type]

    monkeypatch.setattr(session_run, "write_movie", looked)
    run_rank(spec, never)
    other = replace(spec, folder=tmp_path / "held")
    with open_held(other) as held:
        run_rank(other, never, held)
    assert seen == [True, False]


def test_the_key_of_a_clip_names_its_device():
    """The key names a device that is no CPU, so steps of one are never taken for those of the other."""
    from dgx_monarch.engine.models.magi2 import Magi2Clip
    from engine_magi2_clip_helpers import small_clip

    plain = small_clip("bare")
    given = (plain.job, plain._inputs, plain._weights, plain._make_maths, plain.sheet, plain.choices, plain.around)
    assert Magi2Clip(*given, torch.device("cpu")).key == plain.key
    assert Magi2Clip(*given, torch.device("meta")).key != plain.key


def test_the_allowance_for_the_program_counts_until_the_gpu_was_used(monkeypatch):
    """The look at the versions asks for the GPU's name, which opens CUDA. That alone must not take the allowance away."""
    from dgx_monarch.engine.session import before

    gpu, held = torch.device("cuda"), {}
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: held)
    assert before._program(gpu) == before.PROGRAM["cuda"] and before._program(torch.device("cpu")) == before.PROGRAM["cpu"]
    held["allocation.all.allocated"] = 1
    assert before._program(gpu) == 0


def test_the_memory_of_a_whole_clip_is_counted_from_the_published_sizes():
    """The bytes of weights, matrices and banks by hand, for 448 x 256 pixels and 65 frames."""
    from dgx_monarch.engine.models.magi2 import Magi2Job, Magi2Sheet
    from dgx_monarch.engine.models.magi2.needs import count_needs
    from dgx_monarch.engine.parts.picture.published import CODER
    from dgx_monarch.engine.parts.sound.published import EAR_44K, HELD_NUMBERS, PIECE

    clip = Magi2Job(448, 256, Fraction(25, 2), Fraction(26, 5), 77, 42, 16)
    needs = count_needs(clip, Magi2Sheet(), CODER, EAR_44K, HELD_NUMBERS, PIECE, "cuda")
    lines = {row.name: row.bytes for row in needs.steps}
    gib = 2**30
    bank = lines["expert bank that the source of the weights keeps"]
    assert bank == 256 * 3 * 2048 * 512 * 2 and lines["one call of experts"] == 2 * bank
    assert needs.weights_held == lines["weights that every row uses"] + bank and 36.3 < needs.weights_held / gib < 36.4
    assert lines["matrices of one layer in FP32"] == (3 * 3 + 2) * 16384 * 6144 * 4
    reading = 9 * 3 * 2 * 16384 * 6144 * 2  # a dense layer's gate and up for all classes, unpacked whole
    both = lines["one call of experts"] + lines["matrices of one layer in FP32"]
    assert lines["more than both while the widest matrix is read"] == reading - both > 0
    assert lines["queries and their answers"] == 3 * (17 * 16 * 28 + 224 + 77) * 8192 * 4
    assert needs.saved_step == 4 * (48 * 17 * 16 * 28 + 64 * 224)
    assert needs.raw_film == 65 * 448 * 256 * 3 + 224 * 1024 * 2 * 2
    assert sum(row.bytes for row in needs.steps) == needs.steps_bytes < 60 * gib
    longer = count_needs(replace(clip, seconds=Fraction(10)), Magi2Sheet(), CODER, EAR_44K, HELD_NUMBERS, PIECE, "cuda")
    assert longer.steps_bytes > needs.steps_bytes and longer.film_bytes > needs.film_bytes


def test_the_memory_of_both_picture_decoders_covers_what_a_gpu_took():
    """Measured at 896 x 512 pixels and 65 frames on 2027-01-01, with the published weights."""
    from dgx_monarch.engine.models.magi2 import Magi2Job, Magi2Sheet
    from dgx_monarch.engine.models.magi2.needs import count_needs
    from dgx_monarch.engine.parts.picture.published import CODER, WINDOW_EPS
    from dgx_monarch.engine.parts.picture.sizes import WindowSizes
    from dgx_monarch.engine.parts.sound.published import EAR_44K, HELD_NUMBERS, PIECE

    fast = WindowSizes.from_config(CONFIG | {
        "decoder_block_out_channels": [64, 128, 256, 512], "decoder_layers_per_block": [2, 2, 2, 3, 3],
        "latent_channels": 48}, eps=WINDOW_EPS)
    clip = Magi2Job(896, 512, Fraction(25, 2), Fraction(26, 5), 77, 42, 16)
    for sizes, took in ((fast, 2.69), (CODER, 9.84)):
        film = count_needs(clip, Magi2Sheet(), sizes, EAR_44K, HELD_NUMBERS, PIECE, "cuda").film
        planned = next(row.bytes for row in film if row.name == "the larger of both decoders") / 2**30
        assert took <= planned < 1.15 * took
