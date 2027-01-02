"""One Tiny clip: joins the sheet, weights, forward and sampler into what the step loop runs."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import torch

from ...loop.contract import Latent, RowWork, WeightSource
from .forward import PICTURE, SOUND, TEXT, forward
from .prompt import text_ids
from .sampling import euler_step, noise_levels, positions
from .sheet import TinyConfig, TinyJob
from .weights import TinyWeights, seeded_generator


class TinyClip:
    """Implements ``StepModel`` for one job."""

    def __init__(self, job: TinyJob, sheet: TinyConfig | None = None, weights: WeightSource | None = None) -> None:
        """Without ``weights`` the clip makes random ones from the job's weight seed."""
        self.job = job
        self.sheet = sheet or TinyConfig()
        self._weights = weights or TinyWeights(self.sheet, job.weight_seed)
        words = text_ids(job.text)
        frames, height, width = job.picture
        self._picture_rows = frames * height * width
        made = self._picture_rows + job.sound
        self._words = torch.cat([torch.zeros(made, dtype=torch.int64), words])
        self._kinds = torch.full((made + len(words),), TEXT)
        self._kinds[:made] = SOUND
        self._kinds[: self._picture_rows] = PICTURE
        self._places = positions(job.picture, job.sound, len(words))
        self._levels = noise_levels(self.sheet.steps, self.sheet.shift)

    @property
    def key(self) -> str:
        """The digest of the sheet, the job and the weights."""
        facts = {
            "model": "tiny", "sheet": asdict(self.sheet), "job": asdict(self.job), "weights": self._weights.identity,
        }
        return hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()

    @property
    def steps(self) -> int:
        """Steps of the sampler."""
        return self.sheet.steps

    @property
    def rows(self) -> int:
        """Picture, sound and text rows together."""
        return len(self._kinds)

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

    def first_latent(self) -> Latent:
        """Return the noise of the job's seed."""
        shapes = {
            "picture": (*self.job.picture, self.sheet.picture_channels),
            "sound": (self.job.sound, self.sheet.sound_channels),
        }
        return {
            name: torch.randn(shape, generator=seeded_generator(self.job.seed, f"noise.{name}"))
            for name, shape in shapes.items()
        }

    def predict(self, work: RowWork, latent: Latent, step: int) -> torch.Tensor:
        """Lay the clip out as rows, take mine, and run the forward."""
        features = torch.zeros((self.rows, max(self.sheet.picture_channels, self.sheet.sound_channels)))
        sound_end = self._picture_rows + self.job.sound
        features[: self._picture_rows, : self.sheet.picture_channels] = latent["picture"].flatten(0, 2)
        features[self._picture_rows : sound_end, : self.sheet.sound_channels] = latent["sound"]
        rows, words, kinds, places = (
            work.mine(whole) for whole in (features, self._words, self._kinds, self._places)
        )
        return forward(self.sheet, self._weights, work, rows, words, kinds, places, self._levels[step])

    def advance(self, latent: Latent, prediction: torch.Tensor, step: int) -> Latent:
        """Cut the prediction back into picture and sound and take one step."""
        sound_end = self._picture_rows + self.job.sound
        picture = prediction[: self._picture_rows, : self.sheet.picture_channels].reshape(latent["picture"].shape)
        sound = prediction[self._picture_rows : sound_end, : self.sheet.sound_channels]
        level, next_level = self._levels[step], self._levels[step + 1]
        return {
            "picture": euler_step(latent["picture"], picture, level, next_level),
            "sound": euler_step(latent["sound"], sound, level, next_level),
        }

    def notes(self) -> dict[str, str]:
        """What the record of a job names besides the settings: where the noise comes from."""
        return {"noise rule": "tiny noise 1: CPU, FP32, one generator for each part, seeded by its name"}

    def for_decoders(self, latent: Latent) -> Latent:
        """The latents as they are; Tiny has no statistics to undo."""
        return latent
