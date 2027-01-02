"""What a whole job asks of a model, from the description of the job to frames and sound. It loads no torch.

``session`` runs any model through these four steps and never learns which one:

1. ``open_job`` of the model folder settles the job and looks at its files. It
   answers with a refusal or with an ``OpenJob``. Nothing large is read yet.
2. ``open_weights`` opens the weights of the network.
3. ``open_clip`` makes the clip that the step loop runs.
4. ``film`` turns the finished latents into frames and sound. The weights of the
   network may be gone by then.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Protocol

from ..api import MemoryLine

if TYPE_CHECKING:
    import torch

    from ..loop.contract import Latent
    from ..maths.contract import MakeMaths
    from .whole_clip import WholeClip


@dataclass(frozen=True)
class Needs:
    """What a job takes of the machine, known before anything large is loaded. Everything in bytes.

    ``steps`` is memory while the steps run, ``film`` while frames and sound
    are made, when the weights of the network are gone. Neither counts the
    program itself. ``weights_held`` is the part of ``steps`` that the weights
    of the network take once all of them were asked for.
    """

    steps: tuple[MemoryLine, ...]
    film: tuple[MemoryLine, ...]
    weights_held: int
    saved_step: int  # on the drive, for each step
    raw_film: int  # the frames and the sound as plain numbers. The file is smaller

    @property
    def steps_bytes(self) -> int:
        return sum(row.bytes for row in self.steps)

    @property
    def film_bytes(self) -> int:
        return sum(row.bytes for row in self.film)


@dataclass(frozen=True)
class Film:
    """Frames and sound of a finished clip, as the writer of the file takes them."""

    frames: Iterator[torch.Tensor]  # 8-bit [height, width, 3], made while they are asked for
    given_frames: int  # how many ``frames`` gives
    rate: Fraction
    sound: torch.Tensor  # 16-bit [2, samples]
    sound_rate: int
    notes: Mapping[str, str]  # for the record of the job


class OpenWeights(Protocol):
    """The weights of a network with what the record of a job names.

    The model folder that opened them knows their real type.
    """

    @property
    def identity(self) -> str:
        """Which weights these are."""
        ...

    @property
    def held_bytes(self) -> int:
        """What they keep in memory now."""
        ...

    @property
    def given_bytes(self) -> int:
        """What they have given to the model so far, in the type that they gave it in. A weight given twice counts twice."""
        ...

    def close(self) -> None:
        """Let go of the files and of the memory. A second call does nothing."""
        ...


class OpenJob(Protocol):
    """One settled job of one model. It was looked at, and nothing large is loaded."""

    @property
    def devices(self) -> tuple[str, ...]:
        """Where the network can run: "cuda", "cpu" or both."""
        ...

    @property
    def layers(self) -> int:
        """How often a clip asks between two layers whether it shall stop, in each step."""
        ...

    @property
    def steps(self) -> int:
        """Runs of the network, as ``StepModel.steps`` will say."""
        ...

    @property
    def settings(self) -> dict[str, str]:
        """Every choice of the job, none left open."""
        ...

    @property
    def choices(self) -> dict[str, str]:
        """Every open convention of the model with the value that is used."""
        ...

    @property
    def other_weights(self) -> dict[str, str]:
        """The digest of every weight file besides those of the network, by what it is for."""
        ...

    def needs(self, device: str) -> Needs:
        """Count memory and drive space. ``device`` is "cuda" or "cpu"."""
        ...

    def open_weights(self, device: torch.device) -> OpenWeights:
        """Open the weights of the network for the clips of this model."""
        ...

    def open_clip(self, weights: OpenWeights, device: torch.device, maths: MakeMaths) -> WholeClip:
        """Make the clip with weights that ``open_weights`` gave, for this job or for an earlier one.

        The clip calls ``maths`` itself, when it knows which rows are its own. A
        model that adds its own sums with ``ops`` leaves it alone.
        """
        ...

    def film(self, latent: Latent, device: torch.device) -> Film:
        """Decode the sound at once and the frames while they are asked for."""
        ...
