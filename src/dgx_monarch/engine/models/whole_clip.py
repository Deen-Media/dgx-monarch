"""A clip with what stands around its steps. Apart from contract.py, because the step loop's contract loads torch."""
from __future__ import annotations

from typing import Protocol

from ..loop.contract import Latent, StepModel


class WholeClip(StepModel, Protocol):
    """A ``StepModel`` that also speaks for the record and hands its result to the decoders."""

    def notes(self) -> dict[str, str]:
        """What the record must name besides the choices: rules of our own, and digests of the inputs."""
        ...

    def for_decoders(self, latent: Latent) -> Latent:
        """Return the finished latents as ``OpenJob.film`` takes them."""
        ...
