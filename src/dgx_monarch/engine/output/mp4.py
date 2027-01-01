"""One finished clip as an MP4 file: H.264 picture and AAC sound, written by the program ffmpeg.

Frames go to ffmpeg through a pipe, one after the other, so a clip is never in
memory twice. The sound lies beside them as a WAV file. Everything unfinished is
in a hidden folder next to the wanted file. Only a film whose frames and samples
were counted again leaves it, by a rename. After a failure nothing stays.

The colours are turned from RGB to YUV by the numbers that the file then claims:
the matrix of BT.709, the limited range, and the colour samples at the left.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import select
import shutil
import subprocess
import tempfile
import threading
import wave
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import IO, Any, NoReturn, cast

import torch

VIDEO_CODER, SOUND_CODER = "libx264", "aac"
QUALITY = "14"  # CRF of H.264
SOUND_BITS = "320k"  # per second, both sides together
REPEATS_LAST = Fraction(25)  # at this rate the last frame is written twice, S-FILEOUT-1
_SOUND, _FILM = "sound.wav", "film.mp4"
UNFINISHED = ".unfinished-film-"  # how the hidden folder beside a film begins; one of a killed program stays
_TAIL = 4096  # bytes that are kept of what a program says
PATIENCE = 300.0  # seconds without any progress, after which a program counts as hung
_LAST_WORDS = 5.0  # seconds to wait for the end of what an ended program said; something it started may still hold the pipe
_BLOCK = 1024  # samples in one AAC frame; the last one is filled up
# Without the place of the colour samples, ffmpeg takes the middle of a square while the file says left.
_COLOURS = ("scale=in_range=full:out_range=limited:out_color_matrix=bt709:out_h_chr_pos=0:"
            "flags=bicubic+accurate_rnd,format=yuv420p")
_FULL = ("the drive is full, so the film was not written. Make room or choose another folder. "
         "Nothing unfinished was left there")
_HELP = "Look whether the drive still answers and whether other programs take the whole processor, then try again"
_MARKS = {"color_range": "tv", "color_space": "bt709", "color_transfer": "bt709", "color_primaries": "bt709",
          "pix_fmt": "yuv420p"}


class MovieError(RuntimeError):
    """No film was written. The text says why and what to do."""


@dataclass(frozen=True)
class MovieFacts:
    """A finished file, for the record of its job. The two digests of raw data do not depend on ffmpeg."""

    frames: int  # in the file
    given_frames: int
    height: int
    width: int
    rate: Fraction
    samples: int  # for each side
    sound_rate: int
    bytes: int
    sha256: str
    frames_sha256: str  # of the given frames, see ``frames_digest``
    sound_sha256: str  # see ``sound_digest``
    program: str  # the version of ffmpeg


@dataclass(frozen=True)
class Programs:
    """Where the two programs are, and the version that the first one names."""

    ffmpeg: str
    ffprobe: str
    version: str


def find_programs() -> Programs:
    """Find ffmpeg and ffprobe and look whether both coders are there. A job asks this before its first step."""
    places = []
    for name in ("ffmpeg", "ffprobe"):
        if (place := shutil.which(name)) is None:
            raise MovieError(f"the program {name} is missing, so no film can be written. Install the package ffmpeg "
                             "of this system, or put its folder into PATH")
        places.append(os.path.abspath(place))  # PATH may hold relative folders, and ffmpeg runs in another one
    ffmpeg, ffprobe = places
    version = _ask([ffmpeg, "-hide_banner", "-version"]).split()
    coders = {line.split()[1] for line in _ask([ffmpeg, "-hide_banner", "-encoders"]).splitlines() if len(line.split()) > 1}
    if missing := [name for name in (VIDEO_CODER, SOUND_CODER) if name not in coders]:
        raise MovieError(f"this ffmpeg has no encoder {' and no '.join(missing)}, so no film can be written. "
                         "Install an ffmpeg that is built with both")
    return Programs(ffmpeg, ffprobe, version[2] if version[:2] == ["ffmpeg", "version"] else "unknown")


def frames_digest(pieces: Iterable[torch.Tensor]) -> str:
    """The SHA-256 of raw frames in their order, as 8-bit RGB. How they are cut into pieces makes no difference."""
    digest = hashlib.sha256()
    for piece in pieces:
        digest.update(_raw(piece))
    return digest.hexdigest()


def sound_digest(sound: torch.Tensor) -> str:
    """The SHA-256 of 16-bit samples [sides, samples], all sides of a moment together as in a WAV file."""
    return hashlib.sha256(_interleaved(sound)).hexdigest()


def write_movie(path: Path, frames: Iterable[torch.Tensor], rate: Fraction, sound: torch.Tensor,
                sound_rate: int) -> MovieFacts:
    """Write 8-bit frames [height, width, 3] and 16-bit sound [2, samples] into ``path`` and count both again.

    At 25 frames per second the last frame is written twice. The sound keeps
    every sample, also where it is longer than the picture. A file that is
    already at ``path`` is replaced, and only by a finished one.
    """
    if not isinstance(rate, Fraction) or rate <= 0:
        raise ValueError(f"the rate must be a fraction above 0, not {rate!r}")
    if sound.dtype != torch.int16 or sound.dim() != 2 or sound.shape[0] != 2 or not sound.shape[1]:
        raise ValueError(f"expected 16-bit sound [2, samples], got {sound.dtype} {tuple(sound.shape)}")
    path, sound = Path(path), sound.cpu()
    if path.is_dir() or not path.parent.is_dir():
        raise ValueError(f"no film can be written to {path}: " + (
            "this is a folder. Add the name of the film" if path.is_dir() else "its folder does not exist. Make it first"))
    programs = find_programs()
    with _unfinished(path) as folder:  # before the first frame is asked for, because frames are costly
        waiting = iter(frames)
        first = next(waiting, None)
        if first is None:
            raise ValueError("a film needs at least one frame")
        _check(first, None)
        size = (first.shape[0], first.shape[1])
        if size[0] % 2 or size[1] % 2:
            raise ValueError(f"{size[0]} x {size[1]} pixels: this kind of film needs an even height and width")
        _write_sound(folder / _SOUND, sound, sound_rate)
        given, written, digest = _encode(programs, folder, _joined(first, waiting), size, rate, sound_rate)
        _count_again(programs, folder, size, rate, written, sound.shape[1], sound_rate)
        film = folder / _FILM
        with open(film, "rb") as file:
            os.fsync(file.fileno())
            whole = hashlib.file_digest(file, "sha256").hexdigest()
        facts = MovieFacts(written, given, *size, rate, sound.shape[1], sound_rate, film.stat().st_size, whole, digest,
                           sound_digest(sound), programs.version)
        os.replace(film, path)
    _keep_name(path.parent)
    return facts


def _joined(first: torch.Tensor, others: Iterator[torch.Tensor]) -> Iterator[torch.Tensor]:
    yield first
    yield from others


def _check(frame: torch.Tensor, size: tuple[int, int] | None) -> None:
    if frame.dtype != torch.uint8 or frame.dim() != 3 or frame.shape[2] != 3 or not frame.numel():
        raise ValueError(f"expected 8-bit frames [height, width, 3], got {frame.dtype} {tuple(frame.shape)}")
    if size is not None and tuple(frame.shape[:2]) != size:
        raise ValueError(f"a frame has {tuple(frame.shape[:2])} pixels and the first one had {size}")


def _raw(frame: torch.Tensor) -> memoryview:
    return memoryview(frame.cpu().contiguous().reshape(-1).numpy())


def _interleaved(sound: torch.Tensor) -> memoryview:
    return _raw(sound.T)


def _write_sound(path: Path, sound: torch.Tensor, rate: int) -> None:
    """A plain WAV file. The sound coder's own writer gives the same bytes, but it is a part, and the core takes none."""
    with wave.open(str(path), "wb") as file:
        file.setparams((sound.shape[0], 2, rate, sound.shape[1], "NONE", ""))
        file.writeframes(_interleaved(sound))


@contextmanager
def _unfinished(path: Path) -> Iterator[Path]:
    """A hidden folder beside the wanted file. It goes away with all that is in it, whatever happens."""
    try:
        with tempfile.TemporaryDirectory(prefix=UNFINISHED, dir=path.parent) as name:
            yield Path(name)
    except OSError as error:
        if error.errno in (errno.ENOSPC, errno.EDQUOT):
            raise MovieError(_FULL) from error
        raise


def _command(ffmpeg: str, size: tuple[int, int], rate: Fraction, sound_rate: int) -> list[str]:
    """The whole call. All files are named without a folder, because ffmpeg runs inside the unfinished one."""
    shown = f"{rate.numerator}/{rate.denominator}"
    return [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{size[1]}x{size[0]}", "-framerate", shown, "-i", "pipe:0",
        "-f", "wav", "-i", _SOUND, "-map", "0:v:0", "-map", "1:a:0",
        "-vf", _COLOURS, "-fps_mode", "passthrough", "-c:v", VIDEO_CODER, "-crf", QUALITY, "-preset", "medium",
        "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", SOUND_CODER, "-b:a", SOUND_BITS,
        # The film's clock counts samples, so the length of the sound is exact in the file.
        "-movie_timescale", str(sound_rate), "-movflags", "+faststart", "-f", "mp4", _FILM]


def _encode(programs: Programs, folder: Path, frames: Iterator[torch.Tensor], size: tuple[int, int], rate: Fraction,
            sound_rate: int) -> tuple[int, int, str]:
    """Send every frame to ffmpeg. Returns the given frames, the written ones, and the digest of the given ones."""
    digest, given, last = hashlib.sha256(), 0, None
    coder = _Coder(_command(programs.ffmpeg, size, rate, sound_rate), folder)
    try:
        for frame in frames:
            _check(frame, size)
            last = _raw(frame)
            digest.update(last)
            given += 1
            coder.take(last, given)
        written = given
        if rate == REPEATS_LAST and last is not None:
            written += 1
            coder.take(last, written)
        coder.finish()
    finally:
        coder.stop()
    return given, written, digest.hexdigest()


class _Coder:
    """The running ffmpeg. Whoever starts it calls ``stop`` in the end, whatever happened."""

    def __init__(self, command: Sequence[str], folder: Path) -> None:
        self._program = subprocess.Popen(command, cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.PIPE, bufsize=0)
        # Both are there, because PIPE was asked for; the type of Popen cannot say so.
        self._pipe, self._said = cast("IO[bytes]", self._program.stdin), _Tail(cast("IO[bytes]", self._program.stderr))
        os.set_blocking(self._pipe.fileno(), False)
        self._room = select.poll()
        self._room.register(self._pipe, select.POLLOUT)

    def take(self, frame: memoryview, number: int) -> None:
        """Hand one frame over. It waits while ffmpeg is busy, but not for one that takes nothing any more."""
        while frame:
            if not self._room.poll(PATIENCE * 1000):
                self._hung(f"took nothing of frame {number}")
            try:
                frame = frame[os.write(self._pipe.fileno(), frame):]
            except BrokenPipeError:
                _failed(f"ffmpeg ended early, at frame {number}", self._code(), self._said.text())

    def finish(self) -> None:
        """Say that no frame follows, and wait for the whole file."""
        self._pipe.close()
        if code := self._code():
            _failed("ffmpeg could not finish the film", code, self._said.text())

    def stop(self) -> None:
        """End ffmpeg if it still runs, and let go of its pipe."""
        if self._program.poll() is None:
            self._program.kill()
            self._program.wait()
        self._pipe.close()

    def _code(self) -> int:
        try:
            return self._program.wait(PATIENCE)
        except subprocess.TimeoutExpired:
            self._hung("did not end after its last frame")

    def _hung(self, what: str) -> NoReturn:
        self.stop()
        raise MovieError(f"ffmpeg {what} for {PATIENCE:g} seconds, so it was ended and nothing was kept. {_HELP}. "
                         f"{_last_lines(self._said.text())}")


class _Tail:
    """Reads what a program says all the time, so that it never has to wait, and keeps the end of it."""

    def __init__(self, pipe: IO[bytes]) -> None:
        self._kept = b""
        self._thread = threading.Thread(target=self._read, args=(pipe,), daemon=True)
        self._thread.start()

    def _read(self, pipe: IO[bytes]) -> None:
        with pipe:
            while piece := os.read(pipe.fileno(), 1 << 16):
                self._kept = (self._kept + piece)[-_TAIL:]

    def text(self) -> str:
        """The last lines. Call it when the program has ended."""
        self._thread.join(_LAST_WORDS)
        return self._kept.decode(errors="replace")


def _failed(what: str, code: int, said: str) -> NoReturn:
    if os.strerror(errno.ENOSPC) in said or os.strerror(errno.EDQUOT) in said:
        raise MovieError(f"{_FULL}. {_last_lines(said)}")
    how = f"signal {-code}" if code < 0 else f"exit code {code}"
    raise MovieError(f"{what} ({how}), and nothing was kept. {_last_lines(said)}")


def _last_lines(said: str) -> str:
    lines = [line.strip() for line in said.splitlines() if line.strip()][-8:]
    return "It said last: " + " | ".join(lines) if lines else "It gave no reason"


def _ask(command: Sequence[str], folder: Path | None = None) -> str:
    """Run a program that only answers."""
    name = Path(command[0]).name
    try:
        done = subprocess.run(command, cwd=folder, stdin=subprocess.DEVNULL, capture_output=True, check=False, timeout=PATIENCE)
    except subprocess.TimeoutExpired as error:
        raise MovieError(f"{name} gave no answer for {PATIENCE:g} seconds, so it was ended and no film was kept. "
                         f"{_HELP}") from error
    if done.returncode:
        raise MovieError(f"{name} ended with code {done.returncode}, so the film cannot be made or checked. "
                         f"{_last_lines(done.stderr.decode(errors='replace'))}")
    return done.stdout.decode(errors="replace")


def _count_again(programs: Programs, folder: Path, size: tuple[int, int], rate: Fraction, frames: int, samples: int,
                 sound_rate: int) -> None:
    """Decode the film once and compare it with what went in."""
    try:
        found = _counted(programs, folder)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise MovieError(f"ffprobe did not say what the film holds ({error!r}), so the film was not kept. "
                         "Install ffmpeg and ffprobe from one package") from error
    wanted = {"pictures": 1, "sounds": 1, "frames": frames, "size": size, "rate": rate, "picture start": 0,
              "samples": samples, "sound rate": sound_rate, "sides": 2, "sound start": 0, **_MARKS}
    if wrong := [f"{name} {found[name]} in place of {wanted[name]}" for name in wanted if found[name] != wanted[name]]:
        raise MovieError(f"the film was written but is not what went in: {', '.join(wrong)}. It was not kept. "
                         "Another version of ffmpeg may be the reason")


def _counted(programs: Programs, folder: Path) -> dict[str, Any]:
    def probe(stream: str, *wanted: str) -> dict[str, Any]:
        return json.loads(_ask([programs.ffprobe, "-v", "error", "-select_streams", stream, *wanted, "-of", "json", _FILM],
                               folder))

    pictures = probe("v", "-count_frames", "-show_streams")["streams"]
    sounds = probe("a", "-show_streams", "-show_frames", "-show_entries", "frame=nb_samples")
    if not pictures or not sounds["streams"]:
        raise ValueError(f"{len(pictures)} pictures and {len(sounds['streams'])} sounds")
    picture, track = pictures[0], sounds["streams"][0]
    # The file states the samples, and the sound decodes to as many, filled up to whole blocks of the coder.
    heard, stated = sum(int(frame["nb_samples"]) for frame in sounds["frames"]), int(track["duration_ts"])
    return {
        "pictures": len(pictures), "sounds": len(sounds["streams"]),
        "frames": int(picture["nb_read_frames"]), "size": (picture["height"], picture["width"]),
        "rate": Fraction(picture["avg_frame_rate"]), "picture start": Fraction(picture["start_time"]),
        "samples": stated if stated <= heard < stated + _BLOCK else heard,
        "sound rate": int(track["sample_rate"]), "sides": int(track["channels"]),
        "sound start": Fraction(track["start_time"]), **{name: picture.get(name) for name in _MARKS}}


def _keep_name(folder: Path) -> None:
    """Make the rename last through a power cut."""
    entry = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(entry)
    finally:
        os.close(entry)
