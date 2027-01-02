"""The command in processes of their own: killed, told to stop, and shown; and each refusal before the first step."""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import IO

import pytest

import dgx_monarch
from dgx_monarch.engine.api import InputFile, JobState, from_json
from dgx_monarch.engine.loop import saved_steps
from dgx_monarch.engine.models import open_job
from dgx_monarch.engine.models.magi2 import opening
from dgx_monarch.engine.models.magi2.small import SMALL
from dgx_monarch.engine.output.mp4 import UNFINISHED
from dgx_monarch.engine.session import before, command, journal, machine, rank
from dgx_monarch.engine.session.record import RankRecord
from engine_session_helpers import (
    SMALL_JOB,
    TEXT,
    TINY,
    StandIn,
    put_small_magi2_in_place,
    small_magi2,
    write_features,
    write_job,
)

PROBE = Path(__file__).with_name("engine_session_probe.py")
LIMIT_S = 240
films = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                           reason="needs the programs ffmpeg and ffprobe")


@pytest.fixture(autouse=True)
def own_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("ENGINE_LOCK", str(tmp_path / "lock"))


def started(job: Path, *more: str, signal_at: str = "", stdout: int | IO[str] = subprocess.PIPE) -> subprocess.CompletedProcess[str]:
    """Run the command in a process of its own."""
    env = os.environ | {"PYTHONPATH": str(Path(dgx_monarch.__file__).resolve().parents[1]), "CUDA_VISIBLE_DEVICES": "",
                        "OMP_NUM_THREADS": "1", "SIGNAL_AT": signal_at}
    return subprocess.run([sys.executable, str(PROBE), "run", str(job), "--device", "cpu", *more], env=env,
                          stdout=stdout, stderr=subprocess.PIPE, text=True, timeout=LIMIT_S, check=False)


def record_of(folder: Path, name: str = "record-rank0.json") -> RankRecord:
    return from_json((folder / name).read_bytes(), RankRecord)


def same(one: RankRecord, other: RankRecord) -> bool:
    return ([row.sha256 for row in one.steps], one.digests, one.artifacts[0].sha256) == (
        [row.sha256 for row in other.steps], other.digests, other.artifacts[0].sha256)


@films
def test_a_killed_job_goes_on_to_the_same_film(tmp_path):
    """Once in the middle of a step and once while the film is written. Nothing could be tidied up either time."""
    job = small_magi2(tmp_path)
    assert started(job).returncode == 0
    whole = record_of((tmp_path / "out").rename(tmp_path / "whole"))
    out = tmp_path / "out"
    assert started(job, signal_at="11:SIGKILL").returncode == -9
    killed = record_of(out)
    assert killed.state is JobState.RUNNING and [row.step for row in killed.steps] == saved_steps(out / "steps") == [1, 2]
    again = started(job)
    assert again.returncode == 2 and "refused (folder_used)" in again.stderr and "--continue" in again.stderr
    film = started(job, "--continue", signal_at=f"{14 * 4 + 4}:SIGKILL")
    assert film.returncode == -9 and "frame 2 of 9 is written" in film.stdout.splitlines()[-1]
    assert len(saved_steps(out / "steps")) == 16 and list(out.glob(f"{UNFINISHED}*"))
    done = started(job, "--continue")
    assert done.returncode == 0 and "continued after step 16" in done.stdout and not list(out.glob(".*"))
    assert same(record_of(out), whole)
    assert [record_of(out, f"record-rank0.{at}.json").state for at in (1, 2)] == [JobState.RUNNING] * 2
    assert "refused (job_finished)" in started(job, "--continue").stderr


@films
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM"])
def test_a_job_that_is_told_to_stop_ends_cleanly(name, tmp_path):
    job = small_magi2(tmp_path)
    ended = started(job, signal_at=f"6:{name}")
    assert ended.returncode == 3 and "asked to stop" in ended.stdout and "Go on with --continue" in ended.stdout
    assert "step 1 of 16, 1 of 4 layers" in ended.stdout and "step 1 of 16 is done and saved" in ended.stdout
    assert record_of(tmp_path / "out").state is JobState.CANCELLED
    assert len(record_of(tmp_path / "out").steps) == 1


@films
@pytest.mark.parametrize(("signal_at", "code", "state"), [("", 0, JobState.FINISHED), ("6:SIGTERM", 3, JobState.CANCELLED)])
def test_a_job_whose_lines_nobody_takes_ends_as_usual(signal_at, code, state, tmp_path):
    """The log's drive is full, or the terminal is gone: neither a line of progress nor that of the stop is a fault."""
    job = small_magi2(tmp_path)
    with open("/dev/full", "w") as full:
        ended = started(job, signal_at=signal_at, stdout=full)
    assert ended.returncode == code and record_of(tmp_path / "out").state is state
    assert ended.stderr.count("\n") == 1 and "goes on without it" in ended.stderr


@films
def test_a_job_can_be_looked_at(tmp_path, capsys):
    job = write_job(tmp_path / "job.json", TINY, "out")
    assert command.main(["show", str(tmp_path / "out")]) == 2
    assert "refused (no_job)" in capsys.readouterr().err
    assert command.main(["run", str(job), "--device", "cpu"]) == 0
    capsys.readouterr()
    assert command.main(["show", str(tmp_path / "out")]) == 0
    said = capsys.readouterr().out
    for part in ("state: finished", "saved steps: 3, up to step 3", "latents: ", "network: random numbers", "clip.mp4: ",
                 "(planned 0)"):
        assert part in said


@films
def test_a_fault_gives_its_own_exit_code(tmp_path, monkeypatch, capsys):
    job = write_job(tmp_path / "job.json", TINY, "out")
    monkeypatch.setattr(journal.Journal, "step", lambda *_: 1 / 0)
    assert command.main(["run", str(job), "--device", "cpu"]) == 1
    assert "go on with --continue" in capsys.readouterr().err
    assert record_of(tmp_path / "out").failure == "ZeroDivisionError: division by zero"


def _bin(tmp_path: Path, patch: pytest.MonkeyPatch) -> None:
    patch.setenv("PATH", str(tmp_path / "empty"))


REFUSALS: list[tuple[str, str, list[str], Callable[[Path, pytest.MonkeyPatch], object]]] = [
    ("several_ranks_missing", "cut of rows and expert heads", ["--world", "2"], lambda *_: None),
    ("job_wrong", "rank 1 of 1", ["--rank", "1"], lambda *_: None),
    ("job_wrong", "give an address", ["--address", "192.0.2.1:5000"], lambda *_: None),
    ("job_wrong", "cannot stop after step 0", ["--stop-after", "0"], lambda *_: None),
    ("job_wrong", "it has 16 steps", ["--stop-after", "17"], lambda *_: None),
    ("gpu_missing", "--device cpu", ["--device", "cuda"],
     lambda _, patch: patch.setattr(before.torch.cuda, "is_available", lambda: False)),
    ("film_program_missing", "Install the package ffmpeg", [], _bin),
    ("drive_full", "16 saved steps and the film", [],
     lambda _, patch: patch.setattr(machine, "free_on_drive", lambda folder: 2**30 + 100)),
    ("memory_short", "weights that every row uses", [],
     lambda _, patch: patch.setattr(machine, "memory", lambda: (9 * 2**30, 120 * 2**30))),
    ("text_file_other_prompt", "text.safetensors was made with another prompt", [],
     lambda path, _: write_features(path / "text.safetensors", "another prompt")),
    ("text_file_damaged", "the prompt gives FP32", [],
     lambda path, _: write_features(path / "text.safetensors", TEXT, channels=7)),
    ("encoder_files_incomplete", "tokenizer.json cannot be read", [],
     lambda path, _: (path / "text_encoder/tokenizer.json").unlink()),
    ("encoder_other_model", "gives rows of 20 numbers", [],
     lambda _, patch: patch.setattr(opening, "SHEET", replace(SMALL, text_channels=24))),
    ("file_not_fit", "holds 0 safetensors files", [], lambda path, _: (path / "picture/model.safetensors").unlink()),
    ("file_not_fit", "Fetch ear_vae_44k.pyt again", [],
     lambda path, _: (path / "sound.pyt").write_bytes((path / "sound.pyt").read_bytes() + b"\0")),
    ("file_not_fit", "sound statistics have the digest", [],
     lambda path, _: (path / "network" / opening.SOUND_STATISTICS).write_bytes(b"other")),
    ("file_not_fit", "No such file", [], lambda path, _: (path / "network" / opening.SOUND_STATISTICS).unlink()),
    ("folder_wrong", "is a file", [], lambda path, _: (path / "out").write_text("")),
    ("file_not_fit", "pre_adapter.video_embedder.weight", [],
     lambda _, patch: patch.setattr(opening, "published_weights", READER)),
]
READER = opening.published_weights


@films
@pytest.mark.parametrize(("code", "words", "more", "spoil"), REFUSALS, ids=lambda each: each if isinstance(each, str) else "")
def test_a_job_that_cannot_end_well_is_refused_before_its_first_step(code, words, more, spoil, tmp_path, monkeypatch, capsys):
    put_small_magi2_in_place(monkeypatch.setattr)
    job = small_magi2(tmp_path)
    spoil(tmp_path, monkeypatch)
    device = [] if "--device" in more else ["--device", "cpu"]
    assert command.main(["run", str(job), *device, *more]) == command.REFUSED
    said = capsys.readouterr().err
    assert said.startswith(f"refused ({code}): ") and words in said
    assert not (tmp_path / "out").is_dir() and all(weights.closed for weights in StandIn.opened)


@films
def test_a_machine_that_is_taken_is_not_taken_again(tmp_path, capsys):
    job = write_job(tmp_path / "job.json", TINY, "out")
    with open(tmp_path / "lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert command.main(["run", str(job), "--device", "cpu"]) == 2
        assert "refused (engine_busy)" in capsys.readouterr().err
    assert command.main(["run", str(job), "--device", "cpu"]) == 0


@films
def test_a_folder_that_was_used_before_the_lock_was_taken_is_seen(tmp_path, monkeypatch, capsys):
    """Two starts at once: the second looked at the folder while it was still empty, and got the lock after the first."""
    job = write_job(tmp_path / "job.json", TINY, "out")
    real = rank.machine_lock

    @contextmanager
    def after_another() -> Iterator[None]:
        monkeypatch.setattr(rank, "machine_lock", real)
        assert command.main(["run", str(job), "--device", "cpu"]) == 0
        with real():
            yield

    monkeypatch.setattr(rank, "machine_lock", after_another)
    assert command.main(["run", str(job), "--device", "cpu"]) == 2
    assert "refused (job_finished)" in capsys.readouterr().err
    assert record_of(tmp_path / "out").state is JobState.FINISHED and not list((tmp_path / "out").glob("record-rank0.1*"))


@films
@pytest.mark.parametrize(("change", "name"), [({"seed": 8}, "seed"), ({"level": "bf16"}, "level"), ({"text": TEXT + "s"}, "text"),
                                              ({"frames": 17}, "frames"), ({"size": "64x64"}, "height")])
def test_another_job_is_not_continued_and_hears_what_differs(change, name, tmp_path, monkeypatch, capsys):
    """No key of a clip sees the level: without a look at the record a job went on that named another one."""
    put_small_magi2_in_place(monkeypatch.setattr)
    job = small_magi2(tmp_path)
    assert command.main(["run", str(job), "--device", "cpu", "--stop-after", "1"]) == 3
    old, opened = (tmp_path / "out/record-rank0.json").read_bytes(), len(StandIn.used())
    small_magi2(tmp_path, replace(SMALL_JOB, **change))
    write_features(tmp_path / "text.safetensors", change.get("text", TEXT))
    assert command.main(["run", str(job), "--device", "cpu", "--continue"]) == 2
    said = capsys.readouterr().err
    assert "refused (other_job)" in said and name in said.split("Different are: ")[1].split(". ")[0].split(", ")
    assert (tmp_path / "out/record-rank0.json").read_bytes() == old and len(StandIn.used()) == opened


@films
@pytest.mark.parametrize("changed", ["weights", "text features"])
def test_the_steps_of_another_clip_are_not_continued(changed, tmp_path, monkeypatch, capsys):
    """Here the job file is the same, and what it names is not."""
    put_small_magi2_in_place(monkeypatch.setattr)
    job = small_magi2(tmp_path)
    assert command.main(["run", str(job), "--device", "cpu", "--stop-after", "1"]) == 3
    old = (tmp_path / "out/record-rank0.json").read_bytes()
    if changed == "weights":
        monkeypatch.setattr(StandIn, "identity", "other numbers")
    else:
        write_features(tmp_path / "text.safetensors", TEXT, seed=12)
    assert command.main(["run", str(job), "--device", "cpu", "--continue"]) == 2
    said = capsys.readouterr().err
    assert "refused (step_of_another_clip)" in said and changed in said
    assert (tmp_path / "out/record-rank0.json").read_bytes() == old


@films
@pytest.mark.parametrize("damage", ["cut off", "empty", "latent", "results"])
def test_a_damaged_step_is_named_and_the_one_before_it_serves(damage, tmp_path, capsys):
    job = write_job(tmp_path / "job.json", TINY, "out")
    assert command.main(["run", str(job), "--device", "cpu"]) == 0
    whole = record_of((tmp_path / "out").rename(tmp_path / "whole"))
    assert command.main(["run", str(job), "--device", "cpu", "--stop-after", "2"]) == 3
    path = tmp_path / "out/steps/step-0002.safetensors"
    data = path.read_bytes()
    first = whole.steps[0].sha256.encode()
    path.write_bytes({"cut off": data[:-9], "empty": b"", "latent": data[:-1] + bytes([data[-1] ^ 1]),
                      "results": data.replace(first, b"g" + first[1:])}[damage])
    assert command.main(["run", str(job), "--device", "cpu", "--continue"]) == 2
    said = capsys.readouterr().err
    assert "refused (step_damaged)" in said and f"Remove the file {path}" in said and "goes on after step 1" in said
    path.unlink()
    assert command.main(["run", str(job), "--device", "cpu", "--continue"]) == 0
    assert same(record_of(tmp_path / "out"), whole)


@films
def test_a_job_that_goes_on_with_other_versions_says_so(tmp_path, capsys):
    job = write_job(tmp_path / "job.json", TINY, "out")
    assert command.main(["run", str(job), "--device", "cpu", "--stop-after", "1"]) == 3
    path = tmp_path / "out/record-rank0.json"
    path.write_text(path.read_text().replace('"name":"torch","value":"', '"name":"torch","value":"1.'))
    assert command.main(["run", str(job), "--device", "cpu", "--continue"]) == 0
    assert "made with other versions (torch 1." in capsys.readouterr().out


def test_a_job_file_that_is_none_is_refused_with_its_fault(tmp_path, capsys):
    path = tmp_path / "job.json"
    assert command.main(["run", str(path)]) == 2
    assert "refused (job_file_missing)" in capsys.readouterr().err
    good = json.loads(write_job(path, TINY, "out").read_text())
    for change, words in ((good | {"record": "Job"}, "expected JobFile"),
                          (good | {"data": good["data"] | {"where": "x"}}, "where"),
                          (good | {"data": good["data"] | {"folder": " "}}, "folder is empty")):
        path.write_text(json.dumps(change))
        assert command.main(["run", str(path)]) == 2
        said = capsys.readouterr().err
        assert "refused (job_file_wrong)" in said and words in said


@films
def test_kernels_are_refused_until_they_are_there(tmp_path, capsys):
    job = write_job(tmp_path / "job.json", TINY, "out")
    body = json.loads(job.read_text())
    body["data"]["plain"] = ["attend"]
    job.write_text(json.dumps(body))
    assert command.main(["run", str(job), "--device", "cpu"]) == 2
    assert "refused (not_built_yet)" in capsys.readouterr().err


def test_a_model_says_what_it_does_not_take(tmp_path, monkeypatch):
    put_small_magi2_in_place(monkeypatch.setattr)
    small_magi2(tmp_path)
    weights = {"network": tmp_path / "network", "picture": tmp_path / "picture", "sound": tmp_path / "sound.pyt",
               "text_encoder": tmp_path / "text_encoder"}
    text = {"text": tmp_path / "text.safetensors"}
    for job, given, files, code in (
            (replace(TINY, model="other"), {}, {}, "unknown_model"), (TINY, weights, {}, "file_not_taken"),
            (replace(TINY, size="large"), {}, {}, "unknown_size"),
            (SMALL_JOB, weights, {}, "text_encoder_missing"), (SMALL_JOB, {}, text, "weights_not_named"),
            (SMALL_JOB, weights | {"more": tmp_path}, text, "file_not_taken"),
            (SMALL_JOB, weights, text | {"first_picture": tmp_path}, "first_picture_missing"),
            (replace(SMALL_JOB, files=(InputFile("first picture", "0" * 64),)), weights, text, "first_picture_missing"),
            (replace(SMALL_JOB, size="65x48"), weights, text, "size_not_possible"),
            (replace(SMALL_JOB, size="64 x 48"), weights, text, "unknown_size"),
            (replace(SMALL_JOB, frames=10), weights, text, "length_not_offered"),
            (replace(SMALL_JOB, steps=8), weights, text, "steps_not_offered"),
            (replace(SMALL_JOB, seed=2**64), weights, text, "seed_too_large")):
        assert open_job(job, given, files).code == code
    assert open_job(replace(SMALL_JOB, size="720p", shape="1:1"), weights, text).settings["width"] == "960"


def test_naming_the_models_and_counting_a_job_loads_no_torch():
    code = ("import sys\n"
            "from dgx_monarch.engine import models\n"
            "from dgx_monarch.engine.session import job_file, lock\n"
            "from dgx_monarch.engine.models.magi2 import needs\n"
            "sys.exit('torch' in sys.modules or sorted(models.MODELS) != ['magi2', 'tiny'])\n")
    env = os.environ | {"PYTHONPATH": str(Path(dgx_monarch.__file__).resolve().parents[1])}
    assert subprocess.run([sys.executable, "-c", code], env=env, check=False).returncode == 0
