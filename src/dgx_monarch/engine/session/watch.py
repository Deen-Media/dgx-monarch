"""How far a job is: it counts the layers, says so, and passes on the wish to stop."""
from __future__ import annotations

import logging
import time
from collections.abc import Callable

from . import machine

LINES_A_STEP = 8  # about as many lines of progress for each step, one for each group of layers
_log = logging.getLogger(__name__)


class Watch:
    """Stands in the place of ``cancelled``, which the step loop asks once before every layer."""

    def __init__(self, cancelled: Callable[[], bool], layers: int, steps: int, done: int) -> None:
        self._cancelled, self._layers, self._steps = cancelled, layers, steps
        self._group = max(1, layers // LINES_A_STEP)
        self._done, self._layer, self._run = done, 0, 0
        self._start = self._step_start = time.monotonic()
        self._told = False
        self.least_available = machine.memory()[0]

    def stop(self) -> None:
        """Stop at the next question, whatever ``cancelled`` says."""
        self._told = True

    def asked(self) -> bool:
        """Whether the job shall stop. It also looks at the memory."""
        self.least_available = min(self.least_available, machine.memory()[0])
        return self._told or self._cancelled()

    def __call__(self) -> bool:
        """Answer the step loop before a layer. All layers before it are done."""
        if self._layer and self._layer % self._group == 0:
            _log.info("step %d of %d, %d of %d layers, %s left for the steps, %.1f GiB of memory available",
                      self._done + 1, self._steps, self._layer, self._layers, self._left(),
                      machine.memory()[0] / machine.GIB)
        if self.asked():
            return True
        self._layer += 1
        self._run += 1
        return False

    def step_done(self) -> float:
        """Say that a step was finished and saved, and return its seconds."""
        now = time.monotonic()
        seconds, self._step_start = now - self._step_start, now
        self._done, self._layer = self._done + 1, 0
        _log.info("step %d of %d is done and saved after %s, %s left for the steps", self._done, self._steps,
                  spoken(seconds), self._left())
        return seconds

    def _left(self) -> str:
        """The time that the layers to come take if they take as long as those of this run so far."""
        to_come = (self._steps - self._done) * self._layers - self._layer
        return spoken((time.monotonic() - self._start) / max(1, self._run) * to_come)


def spoken(seconds: float) -> str:
    """Write a duration as a person reads it."""
    whole = round(seconds)
    if whole < 60:
        return f"{seconds:.1f} s"
    return f"{whole // 60} min {whole % 60} s" if whole < 3600 else f"{whole // 3600} h {whole % 3600 // 60} min"
