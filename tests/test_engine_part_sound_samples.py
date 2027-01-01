"""Sound samples on their way in and out: 16 bit, another rate, and WAV files against the standard library's own."""
from __future__ import annotations

import math
import struct
import wave

import pytest
import torch

from dgx_monarch.engine.parts.sound import samples, wav
from dgx_monarch.engine.parts.sound.published import CROSSINGS, RATE, ROLLOFF

FILTER = samples.Filter(CROSSINGS, ROLLOFF)


def _tone(hertz: float, rate: int, count: int) -> torch.Tensor:
    return torch.sin(torch.arange(count, dtype=torch.float64) / rate * 2 * math.pi * hertz).float()


def _level(error: torch.Tensor, sound: torch.Tensor) -> float:
    return 20 * math.log10(float(error.double().norm() / sound.double().norm()))


def test_16_bit_samples_are_limited_and_rounded_with_ties_to_even():
    values = [0.0, 1.0, -1.0, 1.5, -7.0, 0.5, -0.5, 1 / 32767, 2.0**-16]
    found = samples.to_16_bit(torch.tensor([values]))
    assert found.samples.tolist() == [[max(-32767, min(32767, round(value * 32767))) for value in values]]
    assert found.samples[0, 5] == 16384  # 16,383.5 goes to the even number
    assert found.samples.dtype == torch.int16 and found.limited == 2
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError, match="not finite"):
            samples.to_16_bit(torch.tensor([bad]))


@pytest.mark.parametrize("old", [48_000, 32_000, 96_000, 22_050, 44_101])
def test_a_tone_keeps_its_pitch_and_level_at_another_rate(old):
    tone = samples.resample(_tone(1000, old, old // 2), old, RATE, FILTER)
    assert len(tone) == math.ceil(old // 2 * RATE / old)
    inner = slice(100, -100)  # silence outside the sound bends the edges
    wanted = _tone(1000, RATE, len(tone))
    assert _level(tone[inner] - wanted[inner], wanted[inner]) < -50


def test_resampling_is_the_written_out_sum():
    x = torch.randn(40, generator=torch.Generator().manual_seed(1))
    edge = 441 / 480 * ROLLOFF
    wanted = []
    for n in range(math.ceil(40 * 441 / 480)):
        total = 0.0
        for k, value in enumerate(x.tolist()):
            t = (n * 480 / 441 - k) * edge
            if abs(t) < CROSSINGS:
                sine = math.sin(math.pi * t) / (math.pi * t) if t else 1.0
                total += value * sine * math.cos(math.pi * t / (2 * CROSSINGS)) ** 2 * edge
        wanted.append(total)
    torch.testing.assert_close(samples.resample(x, 48_000, RATE, FILTER), torch.tensor(wanted), rtol=1e-5, atol=1e-6)


def test_a_tone_above_the_new_half_rate_goes_away_and_pieces_change_nothing(monkeypatch):
    high = _tone(30_000, 96_000, 9600)
    whole = samples.resample(high, 96_000, RATE, FILTER)
    assert _level(whole[100:-100], high) < -45
    monkeypatch.setattr(samples, "WEIGHTS_AT_ONCE", 1000)
    assert torch.equal(samples.resample(high, 96_000, RATE, FILTER), whole)
    same = _tone(100, RATE, 50)
    assert torch.equal(samples.resample(same, RATE, RATE, FILTER), same)


def test_a_reference_becomes_stereo_and_whole_latents():
    ready = samples.ready_reference(_tone(500, RATE, 2500)[None], RATE, RATE, 1024, FILTER)
    assert ready.sound.shape == (1, 2, 3072) and (ready.was_sides, ready.was_rate, ready.filled) == (1, RATE, 572)
    assert torch.equal(ready.sound[0, 0], ready.sound[0, 1]) and not ready.sound[..., 2500:].any()
    assert samples.ready_reference(torch.ones(2, 2048), RATE, RATE, 1024, FILTER).filled == 0
    for bad, words in ((torch.zeros(3, 99), "stereo first"), (torch.zeros(1, 0), "one or two"),
                       (torch.full((1, 9), math.nan), "not finite")):
        with pytest.raises(ValueError, match=words):
            samples.ready_reference(bad, RATE, RATE, 1024, FILTER)
    with pytest.raises(ValueError, match="no resampling"):
        samples.resample(torch.ones(4), 0, RATE, FILTER)


@pytest.mark.parametrize("old", [8_000, RATE, 96_000])
def test_a_reference_of_one_sample_is_a_whole_latent(old):
    ready = samples.ready_reference(torch.tensor([[0.5]]), old, RATE, 1024, FILTER)
    assert ready.sound.shape == (1, 2, 1024) and ready.sound.isfinite().all()
    assert ready.filled == 1024 - math.ceil(RATE / old)
    assert ready.sound[0, 0, 0] == pytest.approx(0.5 * ROLLOFF * min(1, RATE / old) if old != RATE else 0.5)


def test_a_written_file_is_what_the_standard_library_reads(tmp_path):
    numbers = torch.tensor([[1, -2, 32767], [300, -32767, 5]], dtype=torch.int16)
    wav.write_wav(tmp_path / "a.wav", numbers, RATE)
    with wave.open(str(tmp_path / "a.wav"), "rb") as file:
        assert (file.getnchannels(), file.getsampwidth(), file.getframerate(), file.getnframes()) == (2, 2, RATE, 3)
        assert struct.unpack("<6h", file.readframes(3)) == (1, 300, -2, -32767, 32767, 5)
    back = wav.read_wav(tmp_path / "a.wav", 1 << 20)
    assert back.rate == RATE and torch.equal(back.sound * 32768, numbers.float())
    for bad in (numbers.float(), numbers[0], numbers[:, :0]):
        with pytest.raises(ValueError, match="a sound track"):
            wav.write_wav(tmp_path / "b.wav", bad, RATE)


def _file(kind: int, bits: int, data: bytes, channels: int = 1, *, extra: bytes = b"", size: int | None = None,
          extended: bool = False, rate: int = 8000) -> bytes:
    frame = channels * bits // 8
    form = struct.pack("<HHIIHH", 0xFFFE if extended else kind, channels, rate, rate * frame, frame, bits)
    if extended:
        form += struct.pack("<HHIH", 22, bits, 0, kind) + bytes.fromhex("000000001000800000aa00389b71")
    return (b"RIFF\0\0\0\0WAVE" + extra + b"fmt " + struct.pack("<I", len(form)) + form
            + b"data" + struct.pack("<I", len(data) if size is None else size) + data)


@pytest.mark.parametrize(("raw", "wanted"), [
    (_file(1, 8, bytes([0, 128, 255])), [-1, 0, 127 / 128]),
    (_file(1, 16, struct.pack("<2h", -32768, 16384)), [-1, 0.5]),
    (_file(1, 24, bytes([0, 0, 0x80, 0, 0, 0x40, 0xFF, 0xFF, 0xFF])), [-1, 0.5, -(2.0**-23)]),
    (_file(1, 32, struct.pack("<2i", -(2**31), 2**30)), [-1, 0.5]),
    (_file(3, 32, struct.pack("<2f", 1.5, -0.25)), [1.5, -0.25]),
    (_file(3, 64, struct.pack("<2d", 1.5, -0.25)), [1.5, -0.25]),
    (_file(1, 16, struct.pack("<h", 16384), extended=True), [0.5]),
    (_file(1, 16, struct.pack("<h", 16384), extra=b"LIST\x03\0\0\0abc\0"), [0.5]),
    (_file(1, 16, struct.pack("<h", 16384), size=0xFFFFFFFF), [0.5]),
    (_file(1, 16, struct.pack("<h", 16384) + b"x"), [0.5])],
    ids=["8", "16", "24", "32", "float", "double", "extended", "other-chunk", "no-size", "half-a-sample"])
def test_the_common_kinds_of_file_are_read(tmp_path, raw, wanted):
    (tmp_path / "a.wav").write_bytes(raw)
    found = wav.read_wav(tmp_path / "a.wav", 1 << 20)
    assert found.rate == 8000 and found.sound.dtype == torch.float32
    assert torch.equal(found.sound, torch.tensor([wanted], dtype=torch.float32))


@pytest.mark.parametrize(("raw", "words"), [
    (b"", "no WAV file"), (b"RIFF\0\0\0\0AVI ", "no WAV file"), (b"RIFF\0\0\0\0WAVE", "no sound data"),
    (b"RIFF\0\0\0\0WAVEdata\0\0\0\0", "before its format"), (b"RIFF\0\0\0\0WAVELIST\xff\0\0\0", "longer than the file"),
    (b"RIFF\0\0\0\0WAVEfmt \x04\0\0\0abcd", "too short"), (_file(2, 4, b"ab"), "type 2 with 4 bits"),
    (_file(1, 16, b""), "is empty"), (_file(1, 16, b"abcd", size=90), "86 bytes before"),
    (_file(1, 16, b"ab" * 99), "more than the limit"), (_file(1, 16, b"ab", channels=0), "does not add up"),
    (_file(1, 16, b"ab", rate=4_000_000_000 // 2), "does not add up")])
def test_a_damaged_file_is_refused_in_words(tmp_path, raw, words):
    (tmp_path / "bad.wav").write_bytes(raw)
    with pytest.raises(ValueError, match=rf"bad\.wav cannot be used as a sound: .*{words}"):
        wav.read_wav(tmp_path / "bad.wav", 100)
