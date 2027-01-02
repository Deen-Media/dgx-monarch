"""Job files for Tiny and for the small MAGI-2, and the small files that the latter reads in place of the published ones."""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import replace
from functools import partial
from math import prod, sqrt
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from dgx_monarch.engine.api import Job, NamedText, to_json
from dgx_monarch.engine.loop import FusedExpertHead
from dgx_monarch.engine.models.magi2 import decoding, opening
from dgx_monarch.engine.models.magi2.encoder_files import EncoderFiles
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
from dgx_monarch.engine.models.magi2.text_features import TextAsk, TextFeatures, facts_of, lay_out, save_features
from dgx_monarch.engine.models.magi2.unpacked import UnpackedBank
from dgx_monarch.engine.ops import half_speeds
from dgx_monarch.engine.parts.picture.chain import window_tensors
from dgx_monarch.engine.parts.picture.published import WINDOW_EPS
from dgx_monarch.engine.parts.picture.sizes import Statistics, WindowSizes
from dgx_monarch.engine.parts.sound.published import EAR_44K
from dgx_monarch.engine.parts.sound.sizes import stored_shapes
from dgx_monarch.engine.session.job_file import JobFile
from engine_rank_helpers import seeded
from engine_text_helpers import LAYERS, SIZES, opened, tensors, write_encoder

TEXT = "a small boat on a quiet lake"
CONFIG = {
    "decoder_block_out_channels": [4, 6, 8, 10], "decoder_causal": False, "latent_channels": SMALL.picture_channels,
    "decoder_layers_per_block": [1, 1, 1, 1, 1], "out_channels": 3, "patch_size": 2, "patch_size_t": 1,
    "resnet_norm_eps": 1e-6, "decoder_spatio_temporal_scaling": [False, True, True, True],
    "decoder_spatio_only": [False, True, False, False], "decoder_is_dw_conv": [False] * 5,
    "spatial_compression_ratio": 16, "temporal_compression_ratio": 4, "first_chunk_size": 7, "step_size": 7,
    "use_unpatchify": True}
ENCODER = replace(SIZES, width=SMALL.text_channels)
SOUND = replace(EAR_44K, latent=SMALL.sound_channels, wave=(2, 2, 3, 4), strides=(2, 2, 4), head=2, inner=6)
TINY = Job("tiny", "random", "small", TEXT, 7, steps=3)
SMALL_JOB = Job("magi2", "nvfp4", "64x48", TEXT, 7, frames=9, frames_per_second=12.5)


class StandIn:
    """Random weights with the face of the reader of published files. It counts the banks that are out."""

    opened: list[StandIn] = []

    def __init__(self, folder: Path, sheet: Any, device: torch.device, level: str) -> None:
        self._weights, self._device = RandomWeights(sheet, 1), device
        self.out = self.most_out = self.given = self.kept_bytes = 0
        self.names: list[str] = []
        self.closed = False
        self.opened.append(self)

    @classmethod
    def used(cls) -> list[StandIn]:
        """Those that gave a weight. A look at the files before the job opens one that gives none."""
        return [weights for weights in cls.opened if weights.names or weights.given]

    @property
    def identity(self) -> str:
        return self._weights.identity

    def __getitem__(self, name: str) -> torch.Tensor:
        assert not self.closed
        self.names.append(name)
        return self._weights[name].to(self._device)

    def bank(self, layer: int, heads: range) -> UnpackedBank:
        return UnpackedBank(layer, heads, self.fused_expert_head, self.give_back)

    def fused_expert_head(self, layer: int, head: int) -> FusedExpertHead:
        assert not self.closed
        self.out, self.given = self.out + 1, self.given + 1
        self.most_out = max(self.most_out, self.out)
        return FusedExpertHead(*(part.to(self._device) for part in self._weights.fused_expert_head(layer, head)))

    def give_back(self, bank: FusedExpertHead) -> None:
        assert not self.closed
        self.out, self.kept_bytes = self.out - 1, sum(part.nbytes for part in bank)

    def close(self) -> None:
        self.closed = True


def put_small_magi2_in_place(patch: Any) -> None:
    """Let a job of MAGI-2 run the small copy. ``patch`` is ``monkeypatch.setattr`` or ``setattr``."""
    StandIn.opened = []
    numbers = torch.arange(1, SMALL.picture_channels + 1).tolist()
    patch(opening, "SHEET", SMALL)
    patch(opening, "STATISTICS", Statistics(tuple(0.1 * each for each in numbers), tuple(0.5 + 0.1 * each for each in numbers)))
    patch(opening, "SOUND_FILE_SHA256", hashlib.sha256(_sound_statistics()).hexdigest())
    patch(opening, "published_weights", StandIn)
    patch(opening, "EncoderFiles", partial(EncoderFiles, layers=LAYERS))
    patch(decoding, "EAR_44K", SOUND)
    patch(decoding, "FILE_SHA256", SoundFile.sha256())


def small_magi2(folder: Path, job: Job = SMALL_JOB, name: str = "job.json") -> Path:
    """Write every file of a small job and return the job file."""
    for place in ("network", "picture"):
        (folder / place).mkdir(parents=True, exist_ok=True)
    (folder / "network" / opening.SOUND_STATISTICS).write_bytes(_sound_statistics())
    shapes = window_tensors(WindowSizes.from_config(CONFIG, eps=WINDOW_EPS))
    save_file({name: seeded(at, *shape) * (1 if name.endswith("gamma") else 1 / sqrt(prod(shape[1:]) or 1))
               for at, (name, shape) in enumerate(shapes.items())}, folder / "picture" / "model.safetensors")
    (folder / "picture" / "config.json").write_text(json.dumps(CONFIG))
    SoundFile.write(folder / "sound.pyt")
    write_encoder(folder / "text_encoder", tensors(ENCODER, 30), sizes=ENCODER)  # no job runs it, so a short table will do
    write_features(folder / "text.safetensors", TEXT)
    return write_job(folder / name, job, "out", {
        "network": "network", "picture": "picture", "sound": "sound.pyt", "text_encoder": "text_encoder"},
        {"text": "text.safetensors"})


def write_features(path: Path, text: str, channels: int = SMALL.text_channels, seed: int = 11) -> None:
    """Write random text features as the text stage writes its own, for the encoder that lies beside the file."""
    ask, encoder = TextAsk(text), opened(path.parent / "text_encoder")
    layout = lay_out(ask, encoder)
    rows = seeded(seed, len(layout.kept), channels).bfloat16().float()
    save_features(path, TextFeatures(rows, layout.ids, layout.kept, facts_of(ask, encoder)))


def write_job(path: Path, job: Job, folder: str, weights: dict[str, str] | None = None,
              files: dict[str, str] | None = None) -> Path:
    """Write a job file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    weights, files = ({} if rows is None else rows for rows in (weights, files))
    path.write_text(to_json(JobFile(job, folder, tuple(NamedText(*row) for row in weights.items()),
                                    tuple(NamedText(*row) for row in files.items()))))
    return path


def _sound_statistics() -> bytes:
    from safetensors.torch import save

    return save({"mean": seeded(14, SMALL.sound_channels), "std": seeded(15, SMALL.sound_channels).abs() + 0.5})


class SoundFile:
    """The small sound coder as torch writes one. Its bytes are made once in each process."""

    _bytes: bytes | None = None

    @classmethod
    def content(cls) -> bytes:
        if cls._bytes is None:
            import io

            found = {name: seeded(at, *shape) * 0.4 for at, (name, shape) in enumerate(stored_shapes(SOUND).items())}
            for name in found:
                if name.endswith("norm.beta"):
                    found[name] = torch.zeros_like(found[name])
                for number in ("alpha", "beta"):
                    if name.endswith(f".layers.2.{number}"):
                        found[name] = found[f"{name.removesuffix(f'2.{number}')}0.{number}"]
            found["transformers.rotary_pos_emb.inv_freq"] = half_speeds(SOUND.head // 2, SOUND.turn_base, torch.device("cpu"))
            buffer = io.BytesIO()
            torch.save(OrderedDict(found), buffer)
            cls._bytes = buffer.getvalue()
        return cls._bytes

    @classmethod
    def sha256(cls) -> str:
        return hashlib.sha256(cls.content()).hexdigest()

    @classmethod
    def write(cls, path: Path) -> None:
        path.write_bytes(cls.content())
