"""WAV files with the standard library only: 16-bit ones written, the common uncompressed ones read."""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import BinaryIO, NamedTuple

import torch

from ....safetensors_header import open_regular_file

PCM, FLOAT, EXTENDED = 1, 3, 0xFFFE
SLOWEST, FASTEST = 1_000, 1_000_000  # samples per second; anything outside is a damaged header
UNKNOWN_SIZE = 0xFFFF_FFFF  # a program that writes into a pipe cannot know the size and leaves this
# An extended header names the format again, as two bytes in front of this fixed tail.
_EXTENDED_TAIL = bytes.fromhex("000000001000800000aa00389b71")
_TYPES = {(PCM, 8): torch.uint8, (PCM, 16): torch.int16, (PCM, 24): torch.uint8, (PCM, 32): torch.int32,
          (FLOAT, 32): torch.float32, (FLOAT, 64): torch.float64}


class Recording(NamedTuple):
    """A sound as it lies in a file: [channels, samples] in FP32, full scale is 1, and its samples per second."""

    sound: torch.Tensor
    rate: int


class _Form(NamedTuple):
    kind: int
    channels: int
    rate: int
    bits: int


def interleaved(samples: torch.Tensor) -> bytes:
    """The bytes of a sound track from [channels, samples] in 16 bit: all channels of a moment together."""
    if samples.dtype != torch.int16 or samples.ndim != 2:
        raise ValueError(f"a sound track takes [channels, samples] in 16 bit, not {samples.dtype} {tuple(samples.shape)}")
    if not samples.numel():
        raise ValueError("a sound track without samples")
    data = bytearray(2 * samples.numel())
    torch.frombuffer(data, dtype=torch.int16).copy_(samples.T.flatten())
    return bytes(data)


def write_wav(path: str | os.PathLike[str], samples: torch.Tensor, rate: int) -> None:
    """Write [channels, samples] in 16 bit as a plain WAV file."""
    data = interleaved(samples)
    channels = samples.shape[0]
    if not 0 < channels < 1 << 15 or not 0 < rate < 1 << 32 or len(data) + 36 >= 1 << 32:
        raise ValueError(f"a WAV file cannot hold {channels} channels of {samples.shape[1]} samples at {rate} per second")
    form = struct.pack("<HHIIHH", PCM, channels, rate, rate * channels * 2, channels * 2, 16)
    Path(path).write_bytes(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<I", 16) + form
                           + b"data" + struct.pack("<I", len(data)) + data)


def read_wav(path: str | os.PathLike[str], most_bytes: int) -> Recording:
    """Read a WAV file with whole numbers of 8 to 32 bits or with FP32 or FP64 samples.

    Whole numbers are divided by half their range, so 16-bit -32,768 becomes
    -1. Sound data of more than ``most_bytes`` is refused before it is read.
    """
    name = Path(path).name
    with open(open_regular_file(path), "rb") as file:
        try:
            form, data = _parts(file, most_bytes)
            return Recording(_decoded(data, form), form.rate)
        except ValueError as error:
            raise ValueError(f"{name} cannot be used as a sound: {error}") from error


def _parts(file: BinaryIO, most_bytes: int) -> tuple[_Form, bytearray]:
    """Walk over the chunks up to the sound data."""
    size = os.fstat(file.fileno()).st_size
    head = file.read(12)
    if head[:4] != b"RIFF" or head[8:] != b"WAVE":
        raise ValueError("it is no WAV file")
    form = None
    while len(chunk := file.read(8)) == 8:
        kind, length = chunk[:4], struct.unpack("<I", chunk[4:])[0]
        left = size - file.tell()
        if kind == b"data":
            if form is None:
                raise ValueError("its sound comes before its format")
            length = left if length == UNKNOWN_SIZE else length
            if length > left:
                raise ValueError(f"it ends {length - left} bytes before its sound does")
            if length > most_bytes:
                raise ValueError(f"its sound has {length} bytes, more than the limit of {most_bytes}")
            data = bytearray(length)
            if file.readinto(data) != length:  # type: ignore[attr-defined]
                raise ValueError("it became shorter while it was read")
            return form, data
        if length > left:
            raise ValueError("a chunk is longer than the file")
        behind = file.tell() + length + (length & 1)
        if kind == b"fmt ":
            form = _form(file.read(min(length, 40)))
        file.seek(behind)
    raise ValueError("it has no sound data")


def _form(raw: bytes) -> _Form:
    if len(raw) < 16:
        raise ValueError("its format chunk is too short")
    kind, channels, rate, _, frame, bits = struct.unpack("<HHIIHH", raw[:16])
    if kind == EXTENDED:
        if len(raw) < 40 or raw[26:] != _EXTENDED_TAIL:
            raise ValueError("its extended format is unknown")
        kind = struct.unpack("<H", raw[24:26])[0]
    if (kind, bits) not in _TYPES:
        raise ValueError(f"its samples are of type {kind} with {bits} bits; use plain PCM or floating point")
    if not channels or not SLOWEST <= rate <= FASTEST or frame != channels * bits // 8:
        raise ValueError(f"its format does not add up: {channels} channels, {rate} samples per second, {frame} bytes each")
    return _Form(kind, channels, rate, bits)


def _decoded(data: bytearray, form: _Form) -> torch.Tensor:
    frame = form.channels * form.bits // 8
    frames = len(data) // frame  # a last moment without all its channels is no sound
    if not frames:
        raise ValueError("its sound is empty")
    raw = torch.frombuffer(data, dtype=_TYPES[form.kind, form.bits], count=frames * frame // _width(form))
    if form.bits == 24:
        low, middle, high = raw.view(-1, 3).to(torch.int32).unbind(1)
        raw = low + (middle << 8) + (((high ^ 0x80) - 0x80) << 16)
    elif form.bits == 8:
        raw = raw.to(torch.int32) - 128
    values = raw.double() if form.kind == FLOAT else raw.double() / (1 << (form.bits - 1))
    return values.float().view(frames, form.channels).T.contiguous()


def _width(form: _Form) -> int:
    """Bytes of one number as torch reads it; 24-bit samples are read byte by byte."""
    return 1 if form.bits == 24 else form.bits // 8
