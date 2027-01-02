"""A15: how long the picture and sound decoders take on stored latents, and the film file behind them.

This one needs real files: the last latents of a clip, the decoders' published
weights and the scale of the sound latent. It runs on one Spark and does this:

1. decode the picture with the fast decoder in BF16 and, as ``--cases`` asks, in
   FP32 and with the slow decoder, each several times;
2. decode it once more as two ranks would share it, and compare the bytes;
3. say how far the 8-bit frames of the decoders are from each other;
4. decode the sound, write the film and count its frames and samples.

The sound latent may lie as [channels, rows], as the engine saves its steps, or as
[rows, channels]. The side with 64 numbers is the channels. When both sides have 64,
only ``--sound-layout`` can say which is which, and without it the run is refused.

It shows no frame to anyone. The records hold numbers and digests only.
"""
from __future__ import annotations

import math
import statistics
import time
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file

from dgx_monarch.engine.models.magi2.decoding import decode_sound_counted, open_picture_decoder
from dgx_monarch.engine.output.mp4 import frames_digest, write_movie
from dgx_monarch.engine.parts.picture.latents import undo
from dgx_monarch.engine.parts.picture.published import STATISTICS
from dgx_monarch.engine.parts.sound.coder import read_scale
from dgx_monarch.engine.parts.sound.published import EAR_44K, RATE

from . import kernel_bench as kb

MEMORY = 16 * kb.GIB  # the slow decoder in FP32 at the largest size, and finished frames
MINUTES = 5
CASES = ("fp32", "slow", "film")
CHANNELS_FIRST, ROWS_FIRST = LAYOUTS = ("channels-first", "rows-first")


def sound_layout(shape: Sequence[int], named: str | None = None) -> str:
    """Say how a sound latent of this shape lies. ``named`` is what the user said of it. ValueError says what does not fit."""
    channels = EAR_44K.latent
    fitting = [layout for layout, side in zip(LAYOUTS, shape, strict=False) if side == channels] if len(shape) == 2 else []
    if not fitting or not all(shape):
        raise ValueError(f"the sound latent has the shape {list(shape)}. It must be [{channels}, rows] or [rows, {channels}]")
    if named is None and len(fitting) > 1:
        raise ValueError(f"the sound latent has the shape {list(shape)}, so its channels can be either side. Say which with "
                         f"--sound-layout {CHANNELS_FIRST} (a saved step of the engine) or --sound-layout {ROWS_FIRST}")
    if named is not None and named not in fitting:
        raise ValueError(f"the sound latent has the shape {list(shape)}, and that is {fitting[0]}, not {named}")
    return named or fitting[0]


def layout_in(file: Path, named: str | None) -> str:
    """The same for the clip in a file, of which this reads the header only."""
    with safe_open(file, framework="pt") as clip:
        if missing := sorted({"picture", "sound"} - set(clip.keys())):
            raise ValueError(f"{file.name} has no tensor named {' or '.join(missing)}")
        return sound_layout(clip.get_slice("sound").get_shape(), named)


def channels_first(sound: torch.Tensor, layout: str) -> torch.Tensor:
    """Return the sound latent as [channels, rows], which the decoder takes."""
    return sound if layout == CHANNELS_FIRST else sound.T


def decibels(one: torch.Tensor, other: torch.Tensor) -> float:
    """20 x log10(255 / root of the mean squared difference) of two clips in 8 bit."""
    squares = sum(float((a.double() - b.double()).square().sum()) for a, b in zip(one, other, strict=True))
    return math.inf if not squares else 10 * math.log10(255**2 * one.numel() / squares)


def picture_case(bench: kb.Bench, folder: Path, kind: torch.dtype, latent: torch.Tensor, repeats: int,
                 others: dict[str, torch.Tensor]) -> torch.Tensor:
    """Time one decoder. Returns its frames and adds them to ``others`` under the decoder's name."""
    bench.clean()
    started, device = time.time(), torch.device(bench.device)
    decoder = open_picture_decoder(folder, device, kind)
    samples, digests, frames = [], [], torch.empty(0)
    for _ in range(repeats + 1):  # the first one also reads the weights
        begin = time.perf_counter()
        frames = torch.cat([piece for _, piece in decoder.decode(latent, 0, 1)])
        samples.append((time.perf_counter() - begin) * 1000)
        digests.append(frames_digest([frames]))
    shared, seconds = [], []
    for rank in (0, 1):
        begin = time.perf_counter()
        shared += list(decoder.decode(latent, rank, 2))
        seconds.append(time.perf_counter() - begin)
    joined = frames_digest(piece for _, piece in sorted(shared, key=lambda piece: piece[0]))
    name = f"{decoder.notes['picture decoder']} {decoder.notes['picture decoder type']}"
    bench.result(
        f"picture {name}", {"frames": len(frames), "height": frames.shape[1], "width": frames.shape[2], "repeats": repeats},
        [kb.Mark("other digests in repeats", 0, len(set(digests)) - 1, ""),
         kb.Mark("other digest from two ranks", 0, int(joined != digests[0]), "")],
        started=started, samples=samples[1:] or samples,
        notes={"digest": digests[0], "first_call_ms": samples[0], "median_ms": statistics.median(samples[1:] or samples),
               "seconds_of_two_ranks": seconds, "decibels_to": {other: decibels(frames, seen) for other, seen in others.items()},
               **decoder.notes},
        remark=f"first {samples[0]:.0f} ms, then {', '.join(f'{sample:.0f}' for sample in samples[1:]) or 'none'} ms; "
               f"two ranks {seconds[0]:.2f} and {seconds[1]:.2f} s; peak {bench.peak():.2f} GiB; "
               + "; ".join(f"{decibels(frames, seen):.2f} dB to {other}" for other, seen in others.items()))
    others[name] = frames
    return frames


def sound_case(bench: kb.Bench, latent: torch.Tensor, file: Path, repeats: int) -> torch.Tensor:
    """Time the sound decoder with everything around it: the digest of its file, the checks, and reading."""
    bench.clean()
    started, samples, found = time.time(), [], []
    for _ in range(repeats + 1):
        begin = time.perf_counter()
        found.append(decode_sound_counted(latent, file, torch.device(bench.device)))
        samples.append((time.perf_counter() - begin) * 1000)
    wrong = sum(not torch.equal(each.samples, found[0].samples) for each in found)
    level = float(found[0].samples.double().square().mean().sqrt())
    bench.result("sound", {"samples": found[0].samples.shape[1], "repeats": repeats},
                 [kb.Mark("repeats with other samples", 0, wrong, "")], started=started, samples=samples[1:],
                 notes={"first_call_ms": samples[0], "limited_samples": found[0].limited, "root_mean_square": level},
                 remark=f"{', '.join(f'{sample:.0f}' for sample in samples)} ms; peak {bench.peak():.2f} GiB; "
                        f"level {level:.0f} of 32767, {found[0].limited} samples limited")
    return found[0].samples


def film_case(bench: kb.Bench, path: Path, frames: torch.Tensor, rate: Fraction, sound: torch.Tensor) -> None:
    """Write the film. ``write_movie`` raises if a frame or a sample is missing."""
    started, begin = time.time(), time.perf_counter()
    facts = write_movie(path, frames, rate, sound, RATE)
    took = (time.perf_counter() - begin) * 1000
    bench.result("film", {"rate": str(rate)}, [kb.Mark("frames of the file", len(frames), facts.frames, "", at_least=True)],
                 started=started, samples=[took],
                 notes={"bytes": facts.bytes, "samples": facts.samples, "sha256": facts.sha256, "ffmpeg": facts.program,
                        "frames_sha256": facts.frames_sha256, "sound_sha256": facts.sound_sha256},
                 remark=f"{took:.0f} ms, {facts.bytes} bytes, {facts.samples} samples")


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a15", __doc__)
    parser.add_argument("--clip", type=Path, required=True,
                        help="safetensors with the normalized latents: picture as [channels, slices, height, width], and "
                             "sound as [channels, rows], as in a saved step of the engine, or as [rows, channels]")
    parser.add_argument("--sound-layout", choices=LAYOUTS,
                        help="how the sound latent lies; needed only when it has as many rows as channels")
    parser.add_argument("--fast", type=Path, required=True, help="folder of MAGI-2-TurboVAED")
    parser.add_argument("--slow", type=Path, help="folder of the Wan 2.2 picture coder, for the case slow")
    parser.add_argument("--sound", type=Path, required=True, help="ear_vae_44k.pyt")
    parser.add_argument("--scale", type=Path, required=True, help="audio_latent_stats.safetensors")
    parser.add_argument("--film", type=Path, required=True, help="the MP4 file to write, from the fast decoder in BF16")
    parser.add_argument("--rate", default="25/2", help="frames per second, such as 25/2")
    parser.add_argument("--cases", nargs="*", choices=CASES, default=list(CASES), help="what follows the fast decoder in BF16")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    rate = Fraction(args.rate)
    if "slow" in args.cases and args.slow is None:
        parser.error("the case slow needs --slow, or leave it out of --cases")
    try:
        layout = layout_in(args.clip, args.sound_layout)
    except (OSError, SafetensorError, ValueError) as error:
        parser.error(f"--clip cannot be used: {error}")

    def body(bench: kb.Bench) -> None:
        clip = load_file(args.clip)
        picture = undo(clip["picture"], STATISTICS)
        sound = read_scale(load_file(args.scale)).undone(channels_first(clip["sound"], layout)[None])[0]
        seen: dict[str, torch.Tensor] = {}
        frames = picture_case(bench, args.fast, torch.bfloat16, picture, args.repeats, seen)
        if "fp32" in args.cases:
            picture_case(bench, args.fast, torch.float32, picture, args.repeats, seen)
        if "film" in args.cases:
            film_case(bench, args.film, frames, rate, sound_case(bench, sound, args.sound, args.repeats))
        if "slow" in args.cases:  # last, because it takes minutes
            picture_case(bench, args.slow, torch.float32, picture, 0, seen)  # once alone and once as two ranks

    return kb.run("benchmark.engine.a15_decoders", args, argv, MEMORY, MINUTES, body)


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
