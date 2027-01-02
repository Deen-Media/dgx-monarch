"""A whole MAGI-2 job: from the engine's description of it to frames and sound.

Everything that can be wrong with the files is found in ``open_job``, before
anything large is read. The weights of the network come through the one function
``published_weights``. The text features come finished from a file until a job
runs the text encoder itself. The encoder's files are needed all the same: they say
which tokens the prompt gives, and so whether the features belong to it.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import torch

from ....refusal import RefusalClass
from ...api import Job, ModelDescription, Refusal, ShapeOption, SizeOption
from ...formats.refusals import FormatRefusalError
from ...loop.contract import FusedWeightSource, Latent
from ...parts.picture.published import STATISTICS, WINDOW_EPS
from ...parts.picture.sizes import CoderSizes, WindowSizes
from ...parts.sound.checks import check_file
from ...parts.sound.published import HELD_NUMBERS, PIECE, RATE
from ...parts.sound.torch_zip import TorchZip
from ...planner import settle
from ..contract import Film, Needs, OpenWeights
from ..counted import CountedWeights
from . import decoding
from .choices import AROUND_FIRST, FIRST
from .clip import ClipInputs, Magi2Clip
from .encoder_files import EncoderFiles, TextRefused, refuse
from .latents import SOUND_FILE_SHA256, sound_statistics, statistics
from .needs import count_needs
from .planning import FIRST_PICTURE, LEVELS, MOST_SEED, description
from .published import PublishedWeights
from .sheet import Magi2Sheet
from .sizes import Magi2Job, Standing, judge
from .tensors import BANK, tensor_table
from .text_features import TextAsk, TextFeatures, features_name, stored_features

SHEET = Magi2Sheet()
WEIGHTS = {"network": "the folder with the weight files of the network",
           "picture": "the folder of a picture decoder, with its config.json",
           "sound": "the file ear_vae_44k.pyt",
           "text_encoder": "the folder of the published text encoder"}
TEXT, PICTURE_FILE = "text", "first_picture"
SOUND_STATISTICS = "audio_latent_stats.safetensors"  # beside the weights of the network, S-LAT-3
# The cards of ``formats`` that a stored form of ``planning.LEVELS`` means. Each of them is read the same way in every set.
CARDS = {"BF16": ("bf16",), "INT8": ("int8_row",), "NVFP4": ("nvfp4_tiled", "nvfp4_plain", "nvfp4_parts")}
_OWN_SIZE = re.compile(r"(\d{2,5})x(\d{2,5})")


def published_weights(folder: Path, sheet: Magi2Sheet, device: torch.device, level: str) -> Any:
    """Open the weight files of the network. This looks at the header and the length of each one and reads no weight.

    What comes back has ``identity`` as text, ``weights[name]`` as a tensor on
    ``device``, ``fused_expert_head(layer, head)``, ``give_back(bank)`` and ``close()``.
    It keeps nothing, so each request reads the drive again. ValueError says what does not fit.
    """
    try:
        weights = PublishedWeights(folder, sheet, device)
    except FormatRefusalError as error:
        raise ValueError(f"the weight files in {folder} do not fit: {error}") from error
    try:
        _need_level(weights.forms, sheet, level)
    except BaseException:
        weights.close()
        raise
    return weights


def _need_level(forms: Mapping[str, str], sheet: Magi2Sheet, level: str) -> None:
    """Refuse files that are stored in another way than the level of the job says. FP32 tensors are so in every set."""
    wanted = LEVELS[level]
    for name, facts in tensor_table(sheet).items():
        if facts.stored == "FP32":
            continue
        kind = wanted.banks if facts.part == BANK else wanted.matrices
        found = forms[name].split()[0]
        if found not in CARDS[kind]:
            fitting = [other for other, stored in LEVELS.items()
                       if found in CARDS[stored.banks if facts.part == BANK else stored.matrices]]
            raise ValueError(f"{name} is stored as {found}, and the level {level} of this job means {kind} there. "
                             + (f"Ask for the level {' or '.join(fitting)}, or name" if fitting else "Name")
                             + " the folder of other weight files")


def open_job(job: Job, weights: Mapping[str, Path], files: Mapping[str, Path]) -> OpenMagi2 | Refusal:
    """Settle a job, and look at each of its files without reading the large ones."""
    if fault := _wrong_files(job, weights, files):
        return fault
    settled = settle_job(job)
    if isinstance(settled, Refusal):
        return settled
    try:
        text = _stored_text(files[TEXT], job.text, weights["text_encoder"])
        return OpenMagi2(replace(settled, text_rows=len(text.rows)), text, weights, job.level)
    except TextRefused as error:
        return error.refusal
    except (OSError, ValueError, KeyError) as error:
        return Refusal(RefusalClass.PHYSICS, "file_not_fit", f"A file of this job cannot be used: {error}")


def _stored_text(file: Path, prompt: str, folder: Path) -> TextFeatures:
    """Return the finished features of this prompt, or raise TextRefused."""
    encoder = EncoderFiles(folder)
    if encoder.sizes.width != SHEET.text_channels:
        refuse("encoder_other_model", f"The text encoder in {folder.name} gives rows of {encoder.sizes.width} numbers, and "
                                      f"MAGI-2 takes {SHEET.text_channels}. Use the published folder.")
    return stored_features(file, TextAsk(prompt), encoder)


def settle_job(job: Job) -> Magi2Job | Refusal:
    """Fill the open choices. A size is a listed name, or its own pixels written as width x height without spaces.

    The clip gets one text row here; its real count comes with the features.
    """
    chosen = settle(_with_own_size(description(), job.size), job)
    if isinstance(chosen, Refusal):
        return chosen
    if job.seed > MOST_SEED:
        return Refusal(RefusalClass.PHYSICS, "seed_too_large", f"The seed must be at most {MOST_SEED}.")
    rate = Fraction(chosen.frames_per_second)
    clip = Magi2Job(chosen.shape.width, chosen.shape.height, rate, chosen.frames / rate, 1, job.seed, chosen.steps)
    verdict = judge(SHEET, clip.width, clip.height, rate, clip.seconds)
    if verdict.standing is Standing.REFUSED:
        return Refusal(RefusalClass.PHYSICS, "size_not_possible", verdict.reason)
    return clip


def _with_own_size(offered: ModelDescription, name: str) -> ModelDescription:
    """Add the size that a job writes as pixels. It has the rates and steps of the listed ones, and ``judge`` checks it."""
    found = _OWN_SIZE.fullmatch(name)
    if found is None:
        return offered
    usual = offered.sizes[0]
    own = SizeOption(name, (ShapeOption("own", int(found[1]), int(found[2])),), usual.rates, usual.steps,
                     usual.least_steps, usual.most_steps)
    return replace(offered, sizes=(*offered.sizes, own))


def _wrong_files(job: Job, weights: Mapping[str, Path], files: Mapping[str, Path]) -> Refusal | None:
    if PICTURE_FILE in files or any(row.name == FIRST_PICTURE for row in job.files):
        return Refusal(RefusalClass.PHYSICS, "first_picture_missing",
                       "A whole job cannot take a first picture yet: the picture encoder is not connected. "
                       "Leave the picture out.")
    if TEXT not in files:
        return Refusal(RefusalClass.PHYSICS, "text_encoder_missing",
                       "A job cannot run the text encoder yet. Give finished text features as the file named text.")
    if unknown := sorted(set(weights) - set(WEIGHTS)):
        return Refusal(RefusalClass.PHYSICS, "file_not_taken",
                       f"MAGI-2 has no weights named {', '.join(unknown)}. It takes: {', '.join(WEIGHTS)}.")
    if missing := [f"{name} ({what})" for name, what in WEIGHTS.items() if name not in weights]:
        return Refusal(RefusalClass.PHYSICS, "weights_not_named", f"The job names no place for: {', '.join(missing)}.")
    return None


class OpenMagi2:
    """Implements ``OpenJob``."""

    devices = ("cuda", "cpu")

    def __init__(self, clip: Magi2Job, text: TextFeatures, weights: Mapping[str, Path], level: str) -> None:
        """Check every file that a later stage needs. ValueError and OSError say which one does not fit."""
        self.clip, self._text, self._weights, self._level = clip, text, dict(weights), level
        folder = weights["network"]
        if not folder.is_dir():
            raise ValueError(f"the folder {folder} of the network does not exist")
        self._picture = statistics(*(torch.tensor(row, dtype=torch.float64) for row in (
            STATISTICS.means, STATISTICS.deviations)))
        self._sound = sound_statistics((folder / SOUND_STATISTICS).read_bytes(), SOUND_FILE_SHA256)
        published_weights(folder, SHEET, torch.device("cpu"), level).close()  # a missing or cut file shows here
        self._decoder = _picture_sizes(weights["picture"])
        _check_sound_file(weights["sound"])
        (file,) = weights["picture"].glob("*.safetensors")  # the decoder looked that there is exactly one
        with open(file, "rb") as held:
            self._picture_sha256 = hashlib.file_digest(held, "sha256").hexdigest()

    @property
    def layers(self) -> int:
        return SHEET.layers

    @property
    def steps(self) -> int:
        return self.clip.steps

    @property
    def settings(self) -> dict[str, str]:
        clip, length = self.clip, self.clip.length(SHEET)
        return {
            "width": str(clip.width), "height": str(clip.height), "frames per second": str(clip.frames_per_second),
            "seconds": str(clip.seconds), "frames": str(length.written_frames), "slices": str(length.slices),
            "sound rows": str(length.sound_rows), "text rows": str(clip.text_rows), "steps": str(clip.steps),
            "seed": str(clip.seed), "reading of the prompt": features_name(AROUND_FIRST)}

    @property
    def choices(self) -> dict[str, str]:
        return {name.replace("_", " "): str(value) for name, value in (asdict(FIRST) | asdict(AROUND_FIRST)).items()}

    @property
    def other_weights(self) -> dict[str, str]:
        made = self._text.record
        return {"picture decoder": self._picture_sha256, "sound decoder": decoding.FILE_SHA256,
                "text encoder": made.get("files_sha256") or f"list of files {made['index_sha256']}"}  # old files lack the first

    def needs(self, device: str) -> Needs:
        return count_needs(self.clip, SHEET, self._decoder, decoding.EAR_44K, HELD_NUMBERS, PIECE, device)

    def open_weights(self, device: torch.device) -> OpenWeights:
        """A forward pass uses the banks of one call at a time, so no more of them stay out."""
        source = published_weights(self._weights["network"], SHEET, device, self._level)
        return CountedWeights(source, source.identity, SHEET.piece_heads)

    def open_clip(self, weights: OpenWeights, device: torch.device) -> Magi2Clip:
        inputs = ClipInputs(self._text.rows, self._picture, self._sound)
        return Magi2Clip(self.clip, inputs, cast(FusedWeightSource, weights), SHEET, FIRST, AROUND_FIRST, device)

    def film(self, latent: Latent, device: torch.device) -> Film:
        """The sound goes first and whole. It is small, and a fault in it then shows before the long work."""
        sound = decoding.decode_sound_counted(latent["sound"], self._weights["sound"], device)
        decoder = decoding.open_picture_decoder(self._weights["picture"], device)
        pieces = decoder.decode(latent["picture"], 0, 1)
        return Film(_one_by_one(pieces), self.clip.length(SHEET).decoded_frames, self.clip.frames_per_second,
                    sound.samples, RATE, decoder.notes | {"sound decoder": "EAR-VAE 44k",
                                                          "samples above the limit": str(sound.limited)})


def _one_by_one(pieces: Iterator[decoding.Piece]) -> Iterator[torch.Tensor]:
    for _, frames in pieces:
        yield from frames


def _picture_sizes(folder: Path) -> WindowSizes | CoderSizes:
    """Look at the picture decoder's files, which reads no weight, and return the sizes that its costs are made from."""
    decoder = decoding.open_picture_decoder(folder, torch.device("cpu"))
    if isinstance(decoder, decoding.WindowDecoder):
        return WindowSizes.from_config(json.loads((folder / "config.json").read_bytes()), eps=WINDOW_EPS)
    return decoding.CODER


def _check_sound_file(file: Path) -> None:
    """The same checks that the decoder makes before it reads, hours earlier."""
    with TorchZip(file) as weights:
        if (found := weights.sha256()) != decoding.FILE_SHA256:
            raise ValueError(f"{file.name} has the digest {found[:12]}, and not {decoding.FILE_SHA256[:12]}. "
                             "Fetch ear_vae_44k.pyt again")
        check_file(weights.shapes, weights, decoding.EAR_44K)
