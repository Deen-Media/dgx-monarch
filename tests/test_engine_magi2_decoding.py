"""From latents to bytes with small random decoders: the same frames on one rank and on several, and clear refusals."""
from __future__ import annotations

import hashlib
import json
import shutil
from collections import OrderedDict
from dataclasses import replace
from fractions import Fraction
from math import prod, sqrt
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from dgx_monarch.engine.models.magi2 import decoding
from dgx_monarch.engine.ops import half_speeds
from dgx_monarch.engine.output.mp4 import frames_digest, sound_digest, write_movie
from dgx_monarch.engine.parts.picture import chain, coder, window_decoder
from dgx_monarch.engine.parts.picture.frames import levels
from dgx_monarch.engine.parts.picture.latents import normalize
from dgx_monarch.engine.parts.picture.layers import Manner
from dgx_monarch.engine.parts.picture.published import WINDOW_EPS
from dgx_monarch.engine.parts.picture.sizes import CoderSizes, Statistics, WindowSizes
from dgx_monarch.engine.parts.sound import coder as sound_coder
from dgx_monarch.engine.parts.sound.published import EAR_44K
from dgx_monarch.engine.parts.sound.samples import to_16_bit
from dgx_monarch.engine.parts.sound.sizes import stored_shapes

CPU = torch.device("cpu")
CONFIG = {
    "decoder_block_out_channels": [4, 6, 8, 10], "decoder_causal": False, "latent_channels": 5,
    "decoder_layers_per_block": [1, 1, 1, 1, 1], "out_channels": 3, "patch_size": 2, "patch_size_t": 1,
    "resnet_norm_eps": 1e-6, "decoder_spatio_temporal_scaling": [False, True, True, True],
    "decoder_spatio_only": [False, True, False, False], "decoder_is_dw_conv": [False] * 5,
    "spatial_compression_ratio": 16, "temporal_compression_ratio": 4, "first_chunk_size": 7, "step_size": 7,
    "use_unpatchify": True}
WINDOW = WindowSizes.from_config(CONFIG, eps=WINDOW_EPS)
SLOW = CoderSizes(colours=3, latent=5, patch=2, encoder_base=4, decoder_base=4, multiples=(1, 2, 4, 4), blocks=1,
                  halves_time=(False, True, True), floor=1e-12)
SOUND = replace(EAR_44K, latent=8, wave=(2, 2, 3, 4), strides=(2, 2, 4), head=4, inner=6)


def _random(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _made(shapes: chain.Shapes) -> dict[str, torch.Tensor]:
    return {name: _random(*shape, seed=at) * (1 if name.endswith("gamma") else 1 / sqrt(prod(shape[1:]) or 1))
            for at, (name, shape) in enumerate(shapes.items())}


FAST_WEIGHTS, SLOW_WEIGHTS = _made(chain.window_tensors(WINDOW)), _made(chain.coder_tensors(SLOW))


@pytest.fixture
def fast(tmp_path) -> Path:
    folder = tmp_path / "fast"
    folder.mkdir()
    save_file(FAST_WEIGHTS, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(CONFIG))
    return folder


@pytest.fixture
def slow(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(decoding, "CODER", SLOW)
    folder = tmp_path / "slow"
    folder.mkdir()
    save_file(SLOW_WEIGHTS, folder / "model.safetensors")
    return folder


def _joined(latent: torch.Tensor, folder: Path, world: int) -> torch.Tensor:
    """The pieces of all ranks by their first frame. They leave no gap and no frame comes twice."""
    pieces = [piece for rank in range(world) for piece in decoding.decode_picture(latent, folder, CPU, rank, world)]
    pieces.sort(key=lambda piece: piece[0])
    at = 0
    for first, frames in pieces:
        assert first == at and frames.dtype == torch.uint8 and frames.device.type == "cpu"
        at += len(frames)
    return torch.cat([frames for _, frames in pieces])


@pytest.mark.parametrize("slices", [1, 7, 8, 15])
@pytest.mark.parametrize("decoder", ["fast", "slow"])
def test_ranks_together_give_the_bytes_of_one(slices, decoder, request):
    folder, latent = request.getfixturevalue(decoder), _random(5, slices, 2, 3, seed=slices)
    alone = _joined(latent, folder, 1)
    assert alone.shape == (4 * slices - 3, 32, 48, 3) and alone.float().std() > 1
    for world in (2, 3):
        assert frames_digest([_joined(latent, folder, world)]) == frames_digest([alone])


def test_the_fast_frames_are_those_of_the_part_with_the_statistics_undone_once(fast):
    statistics, clean = Statistics((0.5, -1.0, 0.0, 0.25, 2.0), (0.5, 2.0, 1.0, 0.25, 1.5)), _random(5, 9, 2, 3, seed=1)
    whole = torch.cat(list(window_decoder.decode(
        FAST_WEIGHTS, normalize(clean, statistics), WINDOW, statistics, Manner(torch.float32, CPU, None))), dim=1)
    decoder = decoding.open_picture_decoder(fast, CPU, torch.float32)
    found = torch.cat([frames for _, frames in decoder.decode(clean, 0, 1)])
    assert (found.int() - levels(whole, False).permute(1, 2, 3, 0).int()).abs().max() <= 1
    assert decoder.notes["picture decoder type"] == "float32"
    assert decoding.open_picture_decoder(fast, CPU).notes == {
        "picture decoder": "TurboVAED", "picture decoder type": "bfloat16", "picture to 8 bit": "fraction cut off"}


def test_the_slow_frames_are_those_of_the_part(slow):
    latent = _random(5, 4, 2, 3, seed=2)
    whole = torch.cat(list(coder.decode(SLOW_WEIGHTS, latent, SLOW, Manner(torch.float32, CPU, None))), dim=1)
    assert torch.equal(_joined(latent, slow, 1), levels(whole, False).permute(1, 2, 3, 0))
    assert not list(decoding.decode_picture(latent, slow, CPU, 1, 2))
    assert decoding.open_picture_decoder(slow, CPU).notes["picture decoder"] == "Wan 2.2"


def test_a_window_is_calculated_only_when_it_is_asked_for(fast, monkeypatch):
    seen, real = [], window_decoder.decode_window

    def watched(*given: object) -> torch.Tensor:
        seen.append(torch.backends.cudnn.allow_tf32)
        return real(*given)
    monkeypatch.setattr(window_decoder, "decode_window", watched)
    before = torch.backends.cudnn.allow_tf32
    pieces = decoding.decode_picture(_random(5, 15, 2, 2, seed=3), fast, CPU, 0, 1)
    for count in (1, 2, 3):
        next(pieces)
        assert seen == [False] * count and torch.backends.cudnn.allow_tf32 is before
    assert next(pieces, None) is None


def test_a_picture_that_cannot_be_decoded_is_refused_at_once(fast, slow, tmp_path):
    latent = _random(5, 3, 2, 2, seed=4)
    for bad, rank, world, match in (
            (latent[:4], 0, 1, "expected a picture latent"), (latent[:, :0], 0, 1, "expected a picture latent"),
            (latent, 2, 2, "no rank 2 among 2"), (latent, -1, 2, "no rank -1"), (latent / 0, 0, 1, "not finite")):
        for folder in (fast, slow):
            with pytest.raises(ValueError, match=match):
                decoding.decode_picture(bad, folder, CPU, rank, world)
    (fast / "config.json").unlink()
    with pytest.raises(ValueError, match=r"not the Wan 2.2 picture coder.*no config.json.*Copy the whole folder"):
        decoding.decode_picture(latent, fast, CPU, 0, 1)
    with pytest.raises(ValueError, match="holds 0 safetensors files"):
        decoding.decode_picture(latent, tmp_path, CPU, 0, 1)
    (slow / "config.json").write_text(json.dumps(CONFIG))
    with pytest.raises(ValueError, match="picture decoder"):
        decoding.decode_picture(latent, slow, CPU, 0, 1)


@pytest.fixture
def sound_file(tmp_path, monkeypatch) -> Path:
    found = {name: _random(*shape, seed=at) * 0.4 for at, (name, shape) in enumerate(stored_shapes(SOUND).items())}
    for name in found:
        if name.endswith("norm.beta"):
            found[name] = torch.zeros_like(found[name])
        for number in ("alpha", "beta"):
            if name.endswith(f".layers.2.{number}"):
                found[name] = found[f"{name.removesuffix(f'2.{number}')}0.{number}"]
    found["transformers.rotary_pos_emb.inv_freq"] = half_speeds(SOUND.head // 2, SOUND.turn_base, CPU)
    path = tmp_path / "sound.pyt"
    torch.save(OrderedDict(found), path)
    monkeypatch.setattr(decoding, "EAR_44K", SOUND)
    monkeypatch.setattr(decoding, "FILE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def test_the_sound_is_that_of_the_part_in_16_bit(sound_file):
    latent = _random(8, 70, seed=5)  # longer than one piece
    found = decoding.decode_sound_counted(latent, sound_file, CPU)
    with decoding.TorchZip(sound_file) as weights:
        wanted = to_16_bit(sound_coder.decode(weights, latent[None], SOUND, sound_coder.Manner(10**9, 10**9))[0])
    assert found.samples.shape == (2, 70 * SOUND.hop) and found.limited == wanted.limited
    assert (found.samples.int() - wanted.samples.int()).abs().max() <= 1
    assert torch.equal(decoding.decode_sound(latent, sound_file, CPU), found.samples)


def test_a_sound_that_cannot_be_decoded_is_refused(sound_file, monkeypatch):
    for bad, match in ((_random(7, 9, seed=6), "expected a sound latent"), (_random(8, 0, seed=6), "expected a sound latent"),
                       (_random(8, 9, seed=6) / 0, "sound latent holds values that are not finite")):
        with pytest.raises(ValueError, match=match):
            decoding.decode_sound(bad, sound_file, CPU)
    monkeypatch.setattr(decoding, "FILE_SHA256", "0" * 64)
    with pytest.raises(ValueError, match=r"has the digest .* and not 000000000000. Fetch"):
        decoding.decode_sound(_random(8, 9, seed=6), sound_file, CPU)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs the programs ffmpeg and ffprobe")
def test_latents_become_a_film(fast, sound_file, tmp_path):
    pieces = list(decoding.decode_picture(_random(5, 8, 2, 3, seed=7), fast, CPU, 0, 1))
    sound = decoding.decode_sound(_random(8, 40, seed=8), sound_file, CPU)
    facts = write_movie(tmp_path / "a.mp4", (frame for _, piece in pieces for frame in piece), Fraction(25), sound, 44_100)
    assert (facts.given_frames, facts.frames, facts.samples) == (29, 30, 40 * SOUND.hop)
    assert facts.frames_sha256 == frames_digest(piece for _, piece in pieces) and facts.sound_sha256 == sound_digest(sound)
