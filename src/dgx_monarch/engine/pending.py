"""An exchange that has been started and may still be on its way."""
from __future__ import annotations

from typing import Protocol

import torch


class Pending(Protocol):
    """What ``start_gather`` and ``start_swap`` give back at once, and what a forward waits on later."""

    def wait(self) -> torch.Tensor:
        """Return what arrived. It may be asked more than once and always gives the same tensor.

        On a GPU this makes the caller's stream wait, never the CPU. Until then
        nobody may change what was handed to the exchange.
        """
        ...


class Arrived:
    """A ``Pending`` for an exchange that was over before the caller got it."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def wait(self) -> torch.Tensor:
        """Return it at once."""
        return self._tensor
