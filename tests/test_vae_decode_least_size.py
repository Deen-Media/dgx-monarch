"""A decode too small to gain from a split stays on one Spark, and the log says so (no ComfyUI needed).

``vae_decode_families.LEAST_MEGAPIXELS`` holds one size for each decoder. The other tests of the split use tiny
latents, so ``conftest.py`` sets every size to 0 for them. Here the sizes are the real ones.
"""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path

import pytest
import torch

from dgx_monarch import vae_decode_families
from dgx_monarch.vae_decode_families import DECODE, DECODE_TILED, LEAST_MEGAPIXELS, classify, megapixels
from test_vae_decode_route import _CENSUS_TAKEN, _fsm, _open, _vae

MODELS = Path(__file__).resolve().parents[1] / "docs" / "MODELS.md"

# Per decoder: its VAE, the node that splits it, the latent height and width of a usual clip, and one clip of that
# size as latent frames, picture frames, picture height and width.
DECODERS = {
    "wan21": (_vae("comfy.ldm.wan.vae.WanVAE", formula=(4, 8, 8)), DECODE_TILED, (60, 104), (21, 81, 480, 832)),
    "wan22": (_vae("comfy.ldm.wan.vae2_2.WanVAE", formula=(4, 16, 16), channels=48, ratio=16),
              DECODE_TILED, (44, 80), (31, 121, 704, 1280)),
    "hunyuan_video": (_vae("comfy.ldm.models.autoencoder.AutoencoderKL", formula=(4, 8, 8)),
                      DECODE_TILED, (60, 104), (9, 33, 480, 832)),
    "hunyuan_video15": (_vae("comfy.ldm.models.autoencoder.AutoencodingEngine", formula=(4, 16, 16), channels=32,
                             ratio=16, decoder=_fsm("comfy.ldm.hunyuan_video.vae_refiner.Decoder")),
                        DECODE_TILED, (45, 80), (9, 33, 720, 1280)),
    "ltx": (_vae("comfy.ldm.lightricks.vae.na_diffusion_decoder.CausalDiffusionVAE", formula=(8, 32, 32), ratio=32),
            DECODE_TILED, (22, 40), (16, 121, 704, 1280)),
    "ltx_conv": (_vae("comfy.ldm.lightricks.vae.causal_video_autoencoder.VideoVAE", formula=(8, 32, 32), ratio=32),
                 DECODE_TILED, (22, 40), (16, 121, 704, 1280)),
    "minimax_h3": (_vae("comfy.ldm.minimax.vae.MiniMaxH3VideoVAE", handles_tiling=True, decoder=object(), ratio=16,
                        frames=lambda latent: max(1, (latent - 2) // 5 * 17 + 5)),
                   DECODE, (48, 84), (37, 124, 768, 1344)),
}


def _latent(name, frames, clips=1):
    return torch.empty(clips, 16, frames, *DECODERS[name][2], device="meta")


def _lines(caplog):
    return [record.getMessage() for record in caplog.records if record.name == "dgx_monarch.vae_decode"]


def test_every_decoder_that_splits_has_a_size():
    assert DECODERS.keys() == LEAST_MEGAPIXELS.keys()
    for name, (vae, entry, *_sizes) in DECODERS.items():
        family, why = classify(vae)
        assert family is not None and family.name == name.removesuffix("_conv") and entry in family.entries, why


@pytest.mark.parametrize("name", DECODERS)
def test_the_size_counts_every_frame_of_every_clip(name):
    vae, _entry, _latent_size, (latent_frames, frames, height, width) = DECODERS[name]
    assert megapixels(vae, _latent(name, latent_frames)) == frames * height * width / 1e6
    assert megapixels(vae, _latent(name, latent_frames, clips=3)) == 3 * frames * height * width / 1e6


def test_a_still_counts_as_one_frame():
    vae = DECODERS["wan21"][0]
    assert megapixels(vae, torch.empty(1, 16, 1, 128, 128)) == megapixels(vae, torch.empty(1, 16, 128, 128)) == 1.048576


@pytest.mark.parametrize("name", [name for name, least in LEAST_MEGAPIXELS.items() if least < math.inf])
def test_a_decode_splits_from_its_decoders_size_on(monkeypatch, caplog, name):
    """The last clip under the size stays here before anything of the VAE is read; the next longer one splits."""
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    vae, entry, *_sizes = DECODERS[name]
    least = LEAST_MEGAPIXELS[name]
    enough = next(frames for frames in range(2, 1000) if megapixels(vae, _latent(name, frames)) >= least)
    below = max(frames for frames in range(1, enough) if megapixels(vae, _latent(name, frames)) < least)
    assert below > 1, "the size is under two latent frames of a usual clip, so this test would show a still"
    _CENSUS_TAKEN.clear()
    assert _open(monkeypatch, vae, _latent(name, below), entry) is None and not _CENSUS_TAKEN
    (line,) = _lines(caplog)
    tenths = int(megapixels(vae, _latent(name, below)) * 10)
    assert (f"this decode is small and one Spark is as fast: it is {tenths // 10}.{tenths % 10} MP, all frames "
            f"together, and a decode with this VAE splits from {least:g} MP on") in line
    route = _open(monkeypatch, vae, _latent(name, enough), entry)
    assert route is not None and route.family.name == name and _CENSUS_TAKEN == [entry]
    assert len(_lines(caplog)) == 1


@pytest.mark.parametrize("name", [name for name, least in LEAST_MEGAPIXELS.items() if least == math.inf])
def test_a_decoder_that_gained_at_no_size_splits_at_none(monkeypatch, caplog, name):
    """And it would split with a size in the table, so the table alone keeps it here."""
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    vae, entry, *_sizes = DECODERS[name]
    for frames in (2, 16, 1000):
        assert _open(monkeypatch, vae, _latent(name, frames), entry) is None
    lines = _lines(caplog)
    assert len(lines) == 3 and all("one Spark decodes with this LTX VAE as fast as two do" in line for line in lines)
    monkeypatch.setitem(vae_decode_families.LEAST_MEGAPIXELS, name, 0.0)
    assert _open(monkeypatch, vae, _latent(name, 2), entry) is not None


def test_a_still_of_qwen_images_vae_stays_here(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    vae, entry, *_sizes = DECODERS["wan21"]  # Qwen Image's VAE is of the same class
    assert _open(monkeypatch, vae, torch.empty(1, 16, 1, 166, 166, device="meta"), entry) is None
    (line,) = _lines(caplog)
    assert "this decode is small and one Spark is as fast: it is 1.7 MP" in line


def test_a_size_just_under_the_least_does_not_read_as_the_least(monkeypatch, caplog):
    """23.96 MP: rounded to the nearest tenth the line would say that 24.0 MP is under 24 MP."""
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    vae, entry, *_sizes = DECODERS["wan21"]
    latent = torch.empty(1, 16, 1, 599, 625, device="meta")
    assert megapixels(vae, latent) == 23.96 and LEAST_MEGAPIXELS["wan21"] == 24.0
    assert _open(monkeypatch, vae, latent, entry) is None
    (line,) = _lines(caplog)
    assert "it is 23.9 MP, all frames together, and a decode with this VAE splits from 24 MP on" in line


def test_the_models_page_names_the_same_sizes():
    """The table under "Which size" has a row for each decoder, in the order of the code."""
    section = MODELS.read_text(encoding="utf-8").split("**Which size.**", 1)[1].split("**Which Python.**", 1)[0]
    cells = [row.split("|")[2].strip() for row in section.splitlines() if row.startswith("|")][2:]
    found = [math.inf if cell == "never" else float(re.fullmatch(r"([\d.]+) MP", cell)[1]) for cell in cells]
    assert found == list(LEAST_MEGAPIXELS.values())
