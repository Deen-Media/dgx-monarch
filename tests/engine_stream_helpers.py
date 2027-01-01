"""Maths for the small MAGI-2 network whose walk goes over the streams with another function than the plain one."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from dgx_monarch.engine.kernels.streams_plain import Crossed, StreamRecipe, Wanted, Written, coefficients_plain
from dgx_monarch.engine.maths.contract import MathsSizes, Row
from dgx_monarch.engine.maths.plain import PlainMaths

Crossing = Callable[[StreamRecipe, torch.Tensor, torch.Tensor, Written | None, Wanted | None], Crossed]


class CrossingMaths(PlainMaths):
    """Plain maths, but for the walk."""

    def __init__(self, sizes: MathsSizes, crossing: Crossing) -> None:
        super().__init__(sizes)
        self._crossing = crossing

    def walk(self, recipe: StreamRecipe, state: torch.Tensor, classes: torch.Tensor, keep_source: bool) -> Any:
        return _Walk(self._crossing, recipe, state, classes, keep_source)


class _Walk:
    def __init__(self, crossing: Crossing, recipe: StreamRecipe, state: torch.Tensor, classes: torch.Tensor,
                 keep_source: bool) -> None:
        self._keep_source = keep_source
        self._crossing, self._recipe, self._state, self._classes = crossing, recipe, state, classes
        self._steer: tuple[torch.Tensor, torch.Tensor] | None = None

    def start(self, wanted: Wanted) -> Row:
        return self._pass(None, wanted)

    def cross(self, answer: torch.Tensor, wanted: Wanted) -> Row:
        assert self._steer is not None
        return self._pass(Written(answer, *self._steer), wanted)

    def finish(self, answer: torch.Tensor) -> torch.Tensor:
        assert self._steer is not None
        return self._crossing(self._recipe, self._state, self._classes, Written(answer, *self._steer), None).state

    def _pass(self, written: Written | None, wanted: Wanted) -> Row:
        self._state, numbers, source, normed = self._crossing(self._recipe, self._state, self._classes, written, wanted)
        assert numbers is not None and normed is not None
        self._steer = coefficients_plain(self._recipe, numbers)
        return Row(normed, source if self._keep_source else None)
