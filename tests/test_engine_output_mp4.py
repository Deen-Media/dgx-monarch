"""The film file: read back with ffmpeg and ffprobe, and every way in which the program can fail."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import pytest
import torch

from dgx_monarch.engine.output import mp4
from dgx_monarch.engine.output.mp4 import MovieError, frames_digest, sound_digest, write_movie
from dgx_monarch.engine.parts.sound import wav

FFMPEG, FFPROBE = shutil.which("ffmpeg"), shutil.which("ffprobe")
pytestmark = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="needs the programs ffmpeg and ffprobe")
RATE = 44_100


def _frames(count: int, height: int = 32, width: int = 48) -> torch.Tensor:
    """A soft drawn pattern that moves, different in each frame."""
    time, y, x = torch.meshgrid(torch.arange(count), torch.arange(height), torch.arange(width), indexing="ij")
    return torch.stack([(4 * x + 9 * time) % 200, 5 * y + 20, 30 + 11 * time % 200], dim=-1).to(torch.uint8)


def _tone(samples: int) -> torch.Tensor:
    moments = torch.arange(samples, dtype=torch.float64) / RATE * 2 * math.pi
    return torch.stack([torch.sin(440 * moments), torch.sin(660 * moments)]).mul(12_000).round().to(torch.int16)


def _read(*arguments: str) -> bytes:
    return subprocess.run([str(FFMPEG), "-v", "error", *arguments, "pipe:1"], check=True, stdout=subprocess.PIPE).stdout


def _tracks(path: Path) -> tuple[dict, dict]:
    done = subprocess.run([str(FFPROBE), "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(path)],
                          check=True, stdout=subprocess.PIPE)
    picture, sound = json.loads(done.stdout)["streams"]
    return picture, sound


@pytest.mark.parametrize(("rate", "count", "written", "samples"), [
    (Fraction(25, 2), 65, 65, 229_376), (Fraction(25), 13, 14, 24_576), (Fraction(24), 9, 9, 44_101),
    (Fraction(25, 2), 1, 1, 4_097), (Fraction(25), 1, 2, 1), (Fraction(30_000, 1_001), 7, 7, 10_001)])
def test_a_film_holds_every_frame_and_every_sample(tmp_path, rate, count, written, samples):
    frames, sound, path = _frames(count), _tone(samples), tmp_path / "a clip.mp4"
    facts = write_movie(path, iter(frames), rate, sound, RATE)
    assert (facts.given_frames, facts.frames, facts.samples, facts.rate) == (count, written, samples, rate)
    assert (facts.height, facts.width, facts.sound_rate) == (32, 48, RATE)
    assert facts.bytes == path.stat().st_size and facts.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert facts.frames_sha256 == hashlib.sha256(frames.numpy().tobytes()).hexdigest()
    assert facts.sound_sha256 == hashlib.sha256(sound.T.contiguous().numpy().tobytes()).hexdigest()
    assert [entry.name for entry in tmp_path.iterdir()] == ["a clip.mp4"]
    picture, track = _tracks(path)
    assert (picture["codec_name"], picture["pix_fmt"], int(picture["nb_read_frames"])) == ("h264", "yuv420p", written)
    assert Fraction(picture["avg_frame_rate"]) == Fraction(picture["r_frame_rate"]) == rate
    assert {picture[name] for name in ("color_space", "color_transfer", "color_primaries")} == {"bt709"}
    assert (picture["color_range"], picture["chroma_location"]) == ("tv", "left")
    assert (track["codec_name"], track["sample_rate"], track["channels"]) == ("aac", "44100", 2)
    assert (track["duration_ts"], track["start_pts"], picture["start_pts"]) == (samples, 0, 0)


def test_the_sound_keeps_its_place_and_the_last_frame_comes_twice(tmp_path):
    frames, sound = _frames(6), _tone(20_480)
    write_movie(tmp_path / "a.mp4", frames, Fraction(25), sound, RATE)
    heard = torch.frombuffer(bytearray(_read("-i", str(tmp_path / "a.mp4"), "-map", "0:a", "-f", "s16le")), dtype=torch.int16)
    away = heard.view(-1, 2).T.double() - sound
    assert away[:, 2048:-2048].norm() / sound[:, 2048:-2048].double().norm() < 0.01
    light = torch.frombuffer(bytearray(_read("-i", str(tmp_path / "a.mp4"), "-f", "rawvideo", "-pix_fmt", "gray")),
                             dtype=torch.uint8).view(7, -1).float()
    steps = (light[1:] - light[:-1]).abs().mean(dim=1)
    assert steps[-1] < 1 < steps[:-1].min()


def test_the_sound_lies_beside_the_frames_as_the_sound_coder_would_write_it(tmp_path):
    sound = _tone(1_001)
    mp4._write_sound(tmp_path / "a.wav", sound, RATE)
    wav.write_wav(tmp_path / "b.wav", sound, RATE)
    assert (tmp_path / "a.wav").read_bytes() == (tmp_path / "b.wav").read_bytes()


def test_silence_stays_silent(tmp_path):
    write_movie(tmp_path / "a.mp4", _frames(5), Fraction(25, 2), torch.zeros(2, 17_640, dtype=torch.int16), RATE)
    assert not any(_read("-i", str(tmp_path / "a.mp4"), "-map", "0:a", "-f", "s16le"))


def _by_the_standard(rgb: torch.Tensor) -> torch.Tensor:
    """BT.709 in the limited range, from its two weights: [..., 3] levels to luma and both colour differences."""
    red, green, blue = (rgb.double() / 255).unbind(-1)
    light = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return torch.stack([16 + 219 * light, 128 + 224 * (blue - light) / 1.8556, 128 + 224 * (red - light) / 1.5748], dim=-1)


def _planes(path: Path, height: int, width: int) -> list[torch.Tensor]:
    """The first frame as it lies in the file, without any change of colour."""
    raw = torch.frombuffer(bytearray(_read("-i", str(path), "-frames:v", "1", "-f", "rawvideo")), dtype=torch.uint8).double()
    light, blue, red = raw.split([height * width, height * width // 4, height * width // 4])
    return [light.view(height, width), blue.view(height // 2, -1), red.view(height // 2, -1)]


def test_the_colours_are_those_that_the_marks_claim(tmp_path):
    colours = torch.tensor([[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [0, 255, 255],
                            [255, 0, 255], [128, 128, 128], [200, 30, 90]], dtype=torch.uint8)
    picture = colours.repeat_interleave(32, dim=0).expand(64, -1, -1)
    write_movie(tmp_path / "a.mp4", [picture] * 3, Fraction(25, 2), _tone(2048), RATE)
    wanted = _by_the_standard(colours)
    light, blue, red = _planes(tmp_path / "a.mp4", 64, 320)
    for at in range(len(colours)):  # the middle of each bar, away from its neighbours
        found = [light[16:48, 32 * at + 8:32 * at + 24], blue[8:24, 16 * at + 4:16 * at + 12], red[8:24, 16 * at + 4:16 * at + 12]]
        for plane, level in zip(found, wanted[at], strict=True):
            assert (plane.mean() - level).abs() < 1.5, (colours[at].tolist(), float(plane.mean()), float(level))


def test_the_colour_samples_lie_at_the_left(tmp_path):
    ramp = torch.zeros(64, 64, 3, dtype=torch.uint8)
    ramp[..., 2] = torch.arange(64) * 4
    write_movie(tmp_path / "a.mp4", [ramp], Fraction(25, 2), _tone(2048), RATE)
    blue = _planes(tmp_path / "a.mp4", 64, 64)[1].mean(dim=0)
    slope = 4 / 255 * 224 * (1 - 0.0722) / 1.8556
    places = (blue - 128) / slope - 2 * torch.arange(32)
    assert abs(float(places[6:26].mean())) < 0.2  # the middle between two pixels would be 0.5


def _program(folder: Path, name: str, text: str) -> None:
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(f"#!/bin/bash\n{text}\n")
    (folder / name).chmod(0o755)


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """Put a script in front of the real ffmpeg. It gets the text for a film and passes questions on."""
    def put(film: str, encoders: str = f'exec "{FFMPEG}" "$@"') -> None:
        _program(tmp_path / "bin", "ffmpeg", f'case "$*" in *-version) exec "{FFMPEG}" "$@";; *-encoders) {encoders};; esac\n{film}')
        _program(tmp_path / "bin", "ffprobe", f'exec "{FFPROBE}" "$@"')
        monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")
    (tmp_path / "out").mkdir()
    return put


def _fails(tmp_path: Path, match: str, frames: object = None) -> str:
    """The film fails, an older file at its place stays, and nothing else is left."""
    path = tmp_path / "out" / "a.mp4"
    path.write_bytes(b"older")
    with pytest.raises(MovieError, match=match) as caught:
        write_movie(path, _frames(40, 128, 128) if frames is None else frames, Fraction(25, 2), _tone(2048), RATE)
    assert path.read_bytes() == b"older" and [entry.name for entry in path.parent.iterdir()] == ["a.mp4"]
    return str(caught.value)


@pytest.mark.parametrize("name", ["ffmpeg", "ffprobe"])
def test_a_missing_program_is_named_before_a_frame_is_asked_for(tmp_path, monkeypatch, name):
    other = {"ffmpeg": "ffprobe", "ffprobe": "ffmpeg"}[name]
    _program(tmp_path / "bin", other, "exit 0")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))

    def never() -> Iterator[torch.Tensor]:
        raise AssertionError("a frame was asked for")
        yield
    with pytest.raises(MovieError, match=f"{name} is missing.*Install"):
        write_movie(tmp_path / "a.mp4", never(), Fraction(25), _tone(9), RATE)


def test_a_missing_encoder_is_named(tmp_path, stand_in):
    stand_in("exit 9", encoders='echo " A....D aac  AAC"; exit 0')
    assert "libx264" in _fails(tmp_path, "no encoder libx264, so no film.*Install")


def test_a_program_that_ends_early_is_quoted(tmp_path, stand_in):
    stand_in("head -c 100000 > /dev/null; echo first line >&2; echo the reason >&2; exit 3")
    _fails(tmp_path, r"ended early, at frame \d+ \(exit code 3\).*first line \| the reason")
    stand_in("cat > /dev/null; exit 4")
    _fails(tmp_path, r"could not finish the film \(exit code 4\).*no reason")
    stand_in("kill -9 $$")
    _fails(tmp_path, "signal 9")


def test_a_full_drive_is_called_so(tmp_path, stand_in, monkeypatch):
    stand_in("cat > /dev/null; echo 'av_interleaved_write_frame(): No space left on device' >&2; exit 1")
    _fails(tmp_path, "drive is full.*Make room")

    def full(*_: object) -> None:
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(mp4, "_write_sound", full)
    _fails(tmp_path, "drive is full.*Make room")


def test_a_program_that_talks_much_does_not_stop_the_film(tmp_path, stand_in):
    stand_in(f'head -c 3000000 /dev/zero | tr "\\0" x >&2; exec "{FFMPEG}" "$@"')
    facts = write_movie(tmp_path / "out" / "a.mp4", _frames(20, 128, 128), Fraction(25, 2), _tone(2048), RATE)
    assert facts.frames == 20
    stand_in('head -c 3000000 /dev/zero | tr "\\0" x >&2; echo >&2; echo the end >&2; exit 5')
    assert len(_fails(tmp_path, "the end$")) < 6000


def test_a_film_with_a_frame_too_few_is_not_kept(tmp_path, stand_in):
    stand_in(f'exec "{FFMPEG}" "${{@:1:$#-1}}" -frames:v 39 "${{@: -1}}"')
    _fails(tmp_path, "frames 39 in place of 40", _frames(40))


def test_a_fault_in_the_frames_comes_through_and_leaves_nothing(tmp_path):
    def broken(error: Exception) -> Iterator[torch.Tensor]:
        yield from _frames(3)
        raise error
    for error in (RuntimeError("the GPU is gone"), BrokenPipeError("another pipe")):
        with pytest.raises(type(error), match=str(error)):
            write_movie(tmp_path / "a.mp4", broken(error), Fraction(25), _tone(9), RATE)
    with pytest.raises(ValueError, match="the first one had"):
        write_movie(tmp_path / "a.mp4", [*_frames(2), _frames(1, 64, 64)[0]], Fraction(25), _tone(9), RATE)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("frames", "rate", "sound", "match"), [
    ([], Fraction(25), _tone(9), "at least one frame"), (_frames(1, 33), Fraction(25), _tone(9), "even height"),
    (_frames(1).float(), Fraction(25), _tone(9), "8-bit frames"), (_frames(1).mT, Fraction(25), _tone(9), "8-bit frames"),
    (_frames(1), 12.5, _tone(9), "fraction above 0"), (_frames(1), Fraction(0), _tone(9), "fraction above 0"),
    (_frames(1), Fraction(25), _tone(9).float(), "16-bit sound"), (_frames(1), Fraction(25), _tone(9)[:1], "16-bit sound"),
    (_frames(1), Fraction(25), _tone(0), "16-bit sound")])
def test_wrong_input_is_refused(tmp_path, frames, rate, sound, match):
    with pytest.raises(ValueError, match=match):
        write_movie(tmp_path / "a.mp4", frames, rate, sound, RATE)
    assert not list(tmp_path.iterdir())


def test_the_digests_do_not_see_how_frames_are_cut():
    frames = _frames(7)
    assert frames_digest(frames) == frames_digest([frames[:3], frames[3:]]) == frames_digest([frames])
    assert frames_digest([frames[3:], frames[:3]]) != frames_digest([frames])
    assert sound_digest(_tone(9)) != sound_digest(_tone(9).flip(0))
