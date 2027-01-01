"""The inputs of the step: a clip's last latents, text features, noise at a known level, and what each variant makes of them."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors import safe_open

from dgx_monarch.engine.models.magi2.choices import Around, Choices
from dgx_monarch.engine.models.magi2.latents import ChannelStatistics
from dgx_monarch.engine.models.magi2.noise import start_noise
from dgx_monarch.engine.models.magi2.positions import ClipShape
from dgx_monarch.engine.models.magi2.rows import PICTURE, ClipRows, latent_rows, lay_out
from dgx_monarch.engine.models.magi2.sampling import stream_levels
from dgx_monarch.engine.models.magi2.sheet import Magi2Sheet, SamplerSheet
from dgx_monarch.engine.models.magi2.sizes import clip_length

from ..kernel_bench import digest
from .variants import Variant


@dataclass(frozen=True)
class Clip:
    """One clip, or a piece of one."""

    name: str
    picture: torch.Tensor  # [channels, slices, rows, columns]
    sound: torch.Tensor  # [channels, latents]
    frames_per_second: float
    seconds: float
    frames: int
    file_sha256: str
    caption_sha256: str


def read_clip(folder: Path, name: str) -> Clip:
    """Read a clip of ``clips.json`` and check its digest and shapes."""
    table = json.loads((folder / "clips.json").read_text(encoding="utf-8"))
    if name not in table:
        raise ValueError(f"there is no clip {name!r}; the clips are {', '.join(table)}")
    facts = table[name]
    path = folder / facts["file"]
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != facts["sha256"]:
        raise ValueError(f"the file of {name} has the digest {found[:12]}, and not {facts['sha256'][:12]}")
    with safe_open(path, "pt") as file:
        picture, sound = file.get_tensor("picture"), file.get_tensor("sound").T.contiguous()
    return Clip(name, picture, sound, facts["frames_per_second"], facts["seconds"], facts["frames"], found,
                hashlib.sha256(facts["caption"].encode()).hexdigest())


def cut(clip: Clip, sheet: Magi2Sheet, cells: tuple[int, int] | None, slices: int | None, place: str) -> Clip:
    """Cut a piece out: height and width in cells, from the centre or the first corner, and the first ``slices``.

    The piece is then treated as a clip of its own, with its own origin. Slices are taken from the start, because
    slice 0 holds one frame and every other one four. The sound is cut to the same time.
    """
    have = tuple(clip.picture.shape[1:])
    wanted = (slices or have[0], *(cells or have[1:]))
    if any(not 1 <= want <= size for want, size in zip(wanted, have, strict=True)):
        raise ValueError(f"a piece of {wanted} slices, rows and columns does not fit into {have}")
    top, left = ((size - want) // 2 if place == "centre" else 0 for want, size in zip(wanted[1:], have[1:], strict=True))
    picture = clip.picture[:, : wanted[0], top : top + wanted[1], left : left + wanted[2]].contiguous()
    if wanted[0] == have[0]:
        return replace(clip, picture=picture)
    frames = sheet.frames_per_slice * (wanted[0] - 1) + 1
    length = clip_length(sheet, frames / clip.frames_per_second, clip.frames_per_second)
    return replace(clip, picture=picture, sound=clip.sound[:, : length.sound_rows].contiguous(),
                   seconds=float(length.seconds), frames=length.written_frames)


class TextFile:
    """Text features of one caption in several prompt forms.

    A tensor is named ``form | closing rows``, with `` | split off`` behind it where the cut of Chinese, Japanese and
    Korean characters is off and changes something. The file's notes hold the digest of the caption.
    """

    def __init__(self, path: Path) -> None:
        with safe_open(path, "pt") as file:
            self.notes = _notes(file.metadata() or {})
            self._tensors = {name: file.get_tensor(name) for name in file.keys() if file.get_slice(name).get_dtype() == "F32"}
        if len(widths := {tensor.shape[1] if tensor.dim() == 2 else 0 for tensor in self._tensors.values()}) != 1:
            raise ValueError(f"{path.name} does not hold text features of one width")
        self.channels = widths.pop()

    def pick(self, around: Around) -> tuple[str, torch.Tensor]:
        """Return name and features, [rows, channels], for the prompt fields of a variant."""
        # What follows the kept rows cannot change them, and a bare prompt has no closing rows.
        form = "user turn" if around.prompt_form == "user turn, opened" else around.prompt_form
        name = f"{form} | {0 if form == 'bare' else int(around.closing_rows)}"
        if around.split_characters == "off":
            name += " | split off"
        if name not in self._tensors:
            raise ValueError(f"the text file has no features {name!r}")
        return name, self._tensors[name]


def _notes(metadata: dict[str, str]) -> dict[str, str]:
    """Return a file's notes. They stand side by side, or all in one entry ``record`` as JSON."""
    return {**metadata, **{name: str(value) for name, value in json.loads(metadata.get("record", "{}")).items()}}


@dataclass(frozen=True)
class Given:
    """Everything that the variants share."""

    sheet: Magi2Sheet
    clip: Clip
    text: TextFile
    other_text: TextFile | None
    picture_statistics: ChannelStatistics | None
    sound_statistics: ChannelStatistics | None
    seed: int
    other_sound: torch.Tensor | None = None  # of another clip, [channels, latents], as long as this one's

    def check(self) -> None:
        """Refuse sizes that do not fit the sheet, text of another caption, and a control caption that is the clip's own."""
        sheet = self.sheet
        found = (len(self.clip.picture), len(self.clip.sound), *{each.channels for each in (self.text, self.other_text) if each})
        if found != (sheet.picture_channels, sheet.sound_channels, sheet.text_channels):
            raise ValueError(f"picture, sound and text have {found} channels, and the network takes "
                             f"{(sheet.picture_channels, sheet.sound_channels, sheet.text_channels)}")
        if self.text.notes.get("caption_sha256") != self.clip.caption_sha256:
            raise ValueError(f"the text features do not belong to the caption of {self.clip.name}")
        if self.other_text and self.other_text.notes.get("caption_sha256") in (None, self.clip.caption_sha256):
            raise ValueError("the other text features belong to this clip too, or do not say to which caption")
        if self.other_sound is not None and self.other_sound.shape != self.clip.sound.shape:
            raise ValueError(f"the other sound is {tuple(self.other_sound.shape)}, and the clip's {tuple(self.clip.sound.shape)}")


class StreamTruth(NamedTuple):
    """One stream as rows, [rows, channels]: what the score needs besides the answer."""

    clean: torch.Tensor
    noise: torch.Tensor
    given: torch.Tensor


class Ready(NamedTuple):
    """One variant at one level, ready for the network. No tensor is shared with another one, but for the text."""

    variant: Variant
    point: int
    rows: ClipRows
    features: torch.Tensor
    text: torch.Tensor
    times: torch.Tensor
    picture: StreamTruth
    sound: StreamTruth
    facts: dict[str, object]

    @property
    def choices(self) -> Choices:
        """The network's share of the variant."""
        return self.variant.choices


def prepare(given: Given, variant: Variant, point: int) -> Ready:
    """Mix clean and noise at grid point ``point`` of the 16 steps: input = (1 - t) clean + t noise, each with its own t."""
    sheet, sampler, around = given.sheet, SamplerSheet(), variant.around
    clean_picture, clean_sound = _clean(given, variant)
    noise_picture, noise_sound = start_noise(given.seed, tuple(clean_picture.shape), tuple(clean_sound.shape))  # type: ignore[arg-type]
    text_name, text = ("none", torch.zeros((0, sheet.text_channels)))
    if variant.caption != "none":
        source = given.text if variant.caption == "own" else given.other_text
        if source is None:
            raise ValueError(f"the variant {variant.name!r} needs the text features of another caption")
        text_name, text = source.pick(around)
    slices, height, width = clean_picture.shape[1:]
    shape = ClipShape(slices, height, width, clean_sound.shape[1], len(text), given.clip.frames_per_second,
                      given.clip.seconds, given.clip.frames)
    rows = lay_out(sheet, shape, (), variant.choices)
    if variant.picture_rows == "shuffled":
        rows = rows._replace(places=_shuffled(rows, given.seed))
    streams, levels, times = [], [], []
    for clean, noise, shift in ((clean_picture.flatten(1).T, noise_picture.flatten(1).T, sampler.picture_shift),
                                (clean_sound.T, noise_sound.T, sampler.sound_shift)):
        grid = stream_levels(sampler.steps, shift, around)
        level = grid.levels[point]
        streams.append(StreamTruth(clean, noise, (1 - level) * clean + level * noise))
        levels.append(level)
        times.append(grid.times[point])
    picture, sound = streams
    features = latent_rows(sheet, rows, picture.given, sound.given)
    return Ready(variant, point, rows, features, text, rows.times(*times), picture, sound, {
        "level_picture": levels[0], "level_sound": levels[1], "text_features": text_name, "text_rows": len(text),
        "rows": len(features), "input_sha256": digest(features), "noise_sha256": digest(noise_picture, noise_sound),
        "text_sha256": digest(text), "places_sha256": digest(rows.places)})


def _clean(given: Given, variant: Variant) -> tuple[torch.Tensor, torch.Tensor]:
    """Bring the stored latents into the space that the variant takes the network to work in, S-LAT-1."""
    picture, sound = given.clip.picture, given.clip.sound
    if variant.sound == "other":
        if given.other_sound is None:
            raise ValueError(f"the variant {variant.name!r} needs the sound of another clip")
        sound = given.other_sound
    stored_raw, wanted_raw = variant.stored_latents == "raw", variant.around.picture_space == "raw"
    if stored_raw != wanted_raw:
        statistics = _needed(given.picture_statistics, "picture", variant)
        picture = statistics.normalize(picture) if stored_raw else statistics.undo(picture)
    if stored_raw:
        sound = _needed(given.sound_statistics, "sound", variant).normalize(sound)
    return picture, sound


def _needed(statistics: ChannelStatistics | None, kind: str, variant: Variant) -> ChannelStatistics:
    if statistics is None:
        raise ValueError(f"the variant {variant.name!r} needs the {kind} statistics")
    return statistics


def _shuffled(rows: ClipRows, seed: int) -> torch.Tensor:
    """Hand the places of the picture rows round at random. Every cell keeps its values, noise and target."""
    cells = torch.nonzero(rows.kinds == PICTURE)[:, 0]
    order = torch.randperm(len(cells), generator=torch.Generator().manual_seed(seed))
    places = rows.places.clone()
    places[cells] = rows.places[cells[order]]
    return places
