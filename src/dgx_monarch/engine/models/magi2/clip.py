"""One MAGI-2 clip: joins the rows, the network, the sampler and the given inputs into what the step loop runs.

A text, picture or sound model is not here. Text features and given latents
come in as the encoders leave them, and the finished latents go out as the
decoders take them.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import torch

from ...loop.contract import BankSource, Latent, RowWork
from ...maths.contract import MakeMaths, Maths, MathsSizes
from .choices import AROUND_FIRST, FIRST, Around, Choices
from .latents import ChannelStatistics
from .network import forward
from .noise import rule_name, start_noise
from .positions import ClipShape, Reference
from .prompt import EMPTY, TextSlot
from .rows import latent_rows, lay_out
from .sampling import euler_step, stream_levels
from .sheet import Magi2Sheet, SamplerSheet
from .sizes import Magi2Job, Standing, judge


@dataclass(frozen=True)
class GivenReference:
    """One reference and its latents as the encoders give them: the mean, not normalized."""

    facts: Reference
    picture: torch.Tensor | None = None  # [channels, slices, rows, columns]
    sound: torch.Tensor | None = None  # [channels, rows]


@dataclass(frozen=True)
class ClipInputs:
    """Everything that is given besides the job."""

    text: torch.Tensor  # [kept text rows, text channels], see prompt.py
    picture_statistics: ChannelStatistics
    sound_statistics: ChannelStatistics
    slot: TextSlot = EMPTY  # what stood around the prompt when ``text`` was made
    first_picture: torch.Tensor | None = None  # [channels, 1, rows, columns], the encoder's mean, not normalized
    references: tuple[GivenReference, ...] = ()


class Magi2Clip:
    """Implements ``StepModel`` for one job."""

    def __init__(
        self, job: Magi2Job, inputs: ClipInputs, weights: BankSource, maths: MakeMaths,
        sheet: Magi2Sheet | None = None, choices: Choices = FIRST, around: Around = AROUND_FIRST,
        device: torch.device | str = "cpu",
    ) -> None:
        """Lay the clip out once. Inputs that do not fit the job are refused here, before the first step.

        The network runs on ``device``, where ``weights`` must be too. Rows, latents and the sampler stay in main
        memory: they are small, and so each step starts from the same bytes wherever the network runs.
        ``maths`` is called once, in the first step, when it is known which rows are mine.
        """
        self._device = torch.device(device)
        self.job, self.sheet, self.choices, self.around = job, sheet or Magi2Sheet(), choices, around
        verdict = judge(self.sheet, job.width, job.height, job.frames_per_second, job.seconds)
        if verdict.standing is Standing.REFUSED:
            raise ValueError(verdict.reason)
        self._inputs, self._weights, self._make_maths = inputs, weights, maths
        self._maths: tuple[MathsSizes, Maths] | None = None
        length, (height, width) = job.length(self.sheet), job.cells
        self.shape = ClipShape(
            length.slices, height, width, length.sound_rows, job.text_rows, float(job.frames_per_second),
            float(job.seconds), length.written_frames, job.locked_first)
        self._picture_shape = (self.sheet.picture_channels, length.slices, height, width)
        self._sound_shape = (self.sheet.sound_channels, length.sound_rows)
        self._check_inputs()
        self._rows = lay_out(self.sheet, self.shape, [each.facts for each in inputs.references], choices)
        sampler = SamplerSheet()
        self._picture = stream_levels(job.steps, sampler.picture_shift, around)
        self._sound = stream_levels(job.steps, sampler.sound_shift, around)
        self._text = inputs.text.to(self._device)
        self._locked = None if inputs.first_picture is None else self._into_space(inputs.first_picture)
        self._given = self._given_rows(inputs.references)
        self._digests = self._digest_inputs()

    @property
    def key(self) -> str:
        """The digest of everything that decides the result."""
        facts = {
            "model": "magi2", "sheet": asdict(self.sheet), "sampler": asdict(SamplerSheet()),
            "job": {name: str(value) for name, value in asdict(self.job).items()},
            "choices": asdict(self.choices), "around": asdict(self.around), "noise": rule_name(self.around),
            "weights": self._weights.identity, "inputs": self._digests,
            "references": [asdict(each.facts) for each in self._inputs.references],
        }
        if self._device.type != "cpu":  # it rounds in another order, so its steps are not those of a CPU
            facts["device"] = self._device.type
        return hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()

    @property
    def steps(self) -> int:
        """Steps of the sampler, one network run each."""
        return self.job.steps

    @property
    def rows(self) -> int:
        """Picture, sound, text and reference rows together."""
        return len(self._rows.kinds)

    @property
    def borders(self) -> tuple[int, ...]:
        """None: the network sees all rows as one sequence."""
        return ()

    @property
    def heads(self) -> int:
        """Heads of the expert banks."""
        return self.sheet.expert_heads

    @property
    def piece_heads(self) -> int:
        """Heads per expert call."""
        return self.sheet.piece_heads

    def notes(self) -> dict[str, str]:
        """Return what the clip record must name besides the plan: rules of our own, and digests of the inputs."""
        said = {"noise rule": rule_name(self.around)}
        if self._locked is not None:
            said["first picture filter"] = self.around.picture_filter
        return said | self._digests

    def first_latent(self) -> Latent:
        """Return the noise of the job's seed, with slice 0 set to the given picture, S-FIRST-3."""
        picture, sound = start_noise(self.job.seed, self._picture_shape, self._sound_shape, self.around)
        return {"picture": self._hold(picture), "sound": sound}

    def predict(self, work: RowWork, latent: Latent, step: int) -> torch.Tensor:
        """Put both latents into their rows, take mine, and run the network once."""
        given_picture, given_sound = self._given
        picture = torch.cat([_cells_to_rows(latent["picture"]), given_picture])
        sound = torch.cat([latent["sound"].T, given_sound])
        features = work.mine(latent_rows(self.sheet, self._rows, picture, sound))
        times = work.mine(self._rows.times(self._picture.times[step], self._sound.times[step]))
        rows = self._rows.mine(work).to(self._device)
        return forward(
            self.sheet, self._weights, self._maths_for(work), work, rows, features.to(self._device), self._text,
            times.to(self._device), self.choices)

    def advance(self, latent: Latent, prediction: torch.Tensor, step: int) -> Latent:
        """Cut the prediction into picture and sound and move both by one step, S-SAMP-4."""
        prediction = prediction.to(latent["picture"].device)
        end = self.shape.picture + self.shape.sound
        channels, *cells = self._picture_shape
        picture = prediction[: self.shape.picture, :channels].reshape(*cells, channels).movedim(-1, 0)
        sound = prediction[self.shape.picture : end, : self.sheet.sound_channels].T
        return {
            "picture": self._hold(euler_step(latent["picture"], picture, *self._picture.levels[step : step + 2])),
            "sound": euler_step(latent["sound"], sound, *self._sound.levels[step : step + 2]),
        }

    def for_decoders(self, latent: Latent) -> Latent:
        """Return the finished latents as the picture and the sound decoder take them, S-LAT-2 and S-LAT-3."""
        picture = latent["picture"]
        if self.around.picture_space == "normalized" and self.around.picture_undo == "before the decoder":
            picture = self._inputs.picture_statistics.undo(picture)
        return {"picture": picture, "sound": self._inputs.sound_statistics.undo(latent["sound"])}

    def _maths_for(self, work: RowWork) -> Maths:
        """Return the maths of this clip. Another share of the rows needs another one."""
        sizes = work.sizes(self.sheet.experts, self.sheet.expert_width, self.sheet.expert_hidden)
        if self._maths is None or self._maths[0] != sizes:
            self._maths = sizes, self._make_maths(sizes)
        return self._maths[1]

    def _hold(self, picture: torch.Tensor) -> torch.Tensor:
        """Set slice 0 to the clean given picture, if there is one."""
        return picture if self._locked is None else torch.cat([self._locked, picture[:, 1:]], dim=1)

    def _into_space(self, picture: torch.Tensor) -> torch.Tensor:
        """Bring an encoder's picture latent into the space that the network works in, S-LAT-1."""
        if self.around.picture_space == "raw":
            return picture.float()
        return self._inputs.picture_statistics.normalize(picture)

    def _given_rows(self, references: Sequence[GivenReference]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the reference rows in the order of S-SEQ-1: pictures before videos, and every sound."""
        pictures = [torch.empty((0, self.sheet.picture_channels))]
        for kind in ("picture", "video"):
            pictures += [_cells_to_rows(self._into_space(each.picture)) for each in references
                         if each.facts.kind == kind and each.picture is not None]
        sounds = [torch.empty((0, self.sheet.sound_channels))]
        sounds += [self._inputs.sound_statistics.normalize(each.sound).T for each in references
                   if each.sound is not None]
        return torch.cat(pictures), torch.cat(sounds)

    def _check_inputs(self) -> None:
        """Every given tensor has the shape that the job and the sheet call for, and holds numbers."""
        given, sheet = self._inputs, self.sheet
        wanted = [("the text", given.text, (self.job.text_rows, sheet.text_channels)),
                  ("the first picture", given.first_picture,
                   (sheet.picture_channels, 1, *self._picture_shape[2:]) if self.job.locked_first else None)]
        count = 0
        for number, each in enumerate(given.references, start=1):
            facts = each.facts
            cells = (facts.slices, facts.height, facts.width)
            count += facts.slices * facts.height * facts.width + facts.sound
            wanted += [(f"picture of reference {number}", each.picture,
                        (sheet.picture_channels, *cells) if all(cells) else None),
                       (f"sound of reference {number}", each.sound,
                        (sheet.sound_channels, facts.sound) if facts.sound else None)]
        for name, tensor, shape in wanted:
            found = None if tensor is None else tuple(tensor.shape)
            if found != shape:
                raise ValueError(f"{name} has the shape {found}, and the job needs {shape}")
            if tensor is not None and not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} holds a value that is not finite")
        if count != self.job.reference_rows:
            raise ValueError(f"the references have {count} rows, and the job says {self.job.reference_rows}")

    def _digest_inputs(self) -> dict[str, str]:
        given = self._inputs
        tensors: dict[str, torch.Tensor | None] = {
            "text features": given.text, "first picture": given.first_picture,
            "picture means": given.picture_statistics.mean, "picture deviations": given.picture_statistics.deviation,
            "sound means": given.sound_statistics.mean, "sound deviations": given.sound_statistics.deviation,
        }
        for number, each in enumerate(given.references, start=1):
            tensors |= {f"reference {number} picture": each.picture, f"reference {number} sound": each.sound}
        return {"text around the prompt": given.slot.sha256} | {
            name: _digest(tensor) for name, tensor in tensors.items() if tensor is not None}


def _digest(tensor: torch.Tensor) -> str:
    """Return the SHA-256 of a tensor's type, shape and bytes."""
    held = tensor.detach().cpu().contiguous()
    facts = json.dumps([str(held.dtype), list(held.shape)]).encode()
    return hashlib.sha256(facts + held.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def _cells_to_rows(latent: torch.Tensor) -> torch.Tensor:
    """Turn [channels, slices, rows, columns] into [cells, channels], the column fastest, S-IN-3."""
    return latent.flatten(1).T
