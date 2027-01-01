"""The convolution layers of the sound coder, in FP32, run group by group and piece by piece."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch.nn import functional

from ...rows import spans
from ..weights import NamedTensors
from .sizes import Group, Kind, Stage

Run = Callable[[torch.Tensor], torch.Tensor]

# torch 2.15 on an ARM CPU gives wrong numbers, without an error, when a dilated convolution writes its input
# out to more than this many bytes. A wave of 128 channels reaches it at 27 seconds in one piece.
CPU_UNFOLD_LIMIT = 1 << 32


def snake(x: torch.Tensor, speed: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """Return ``x + sin(speed x)^2 / size`` for [clips, channels, samples]; both vectors have one number per channel."""
    wave = (x * speed[:, None]).sin_()
    return wave.square_().div_(size[:, None]).add_(x)


def folded(gain: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Return ``gain x direction / length``, with one length for each index of the first axis."""
    return direction * (gain / torch.linalg.vector_norm(direction, dim=(1, 2), keepdim=True))


def load_stage(stage: Stage, weights: NamedTensors, device: torch.device, snake_eps: float) -> Run:
    """Fetch the weights of one stage, each once and in their order, and return its work."""
    def fetch(name: str) -> torch.Tensor:
        return weights[name].to(device=device, dtype=torch.float32)

    if stage.kind is Kind.SNAKE:
        speed, size = fetch(f"{stage.name}.alpha").exp(), fetch(f"{stage.name}.beta").exp() + snake_eps
        return lambda x: snake(x, speed, size)
    if stage.kind is Kind.UNIT:
        # The snake behind the first convolution is this one again, under a second name that is not read.
        bend, wide, _, narrow = stage.parts()
        runs = [load_stage(part, weights, device, snake_eps) for part in (bend, wide, narrow)]
        return lambda x: runs[2](runs[0](runs[1](runs[0](x)))).add_(x)
    weight = folded(fetch(f"{stage.name}.weight_g"), fetch(f"{stage.name}.weight_v"))
    bias = fetch(f"{stage.name}.bias") if stage.bias else None
    if stage.kind is Kind.RISE:
        return lambda x: functional.conv_transpose1d(x, weight, bias, stage.stride, stage.padding)

    def convolve(x: torch.Tensor) -> torch.Tensor:
        unfolded = 4 * stage.kernel * stage.taken * stage.length(x.shape[-1])
        if stage.dilation > 1 and x.device.type == "cpu" and unfolded > CPU_UNFOLD_LIMIT:
            raise ValueError(f"{x.shape[-1]} samples of {stage.name} in one piece are more than torch computes "
                             "correctly on a CPU. Use shorter pieces")
        return functional.conv1d(x, weight, bias, stage.stride, stage.padding, stage.dilation)

    return convolve


def run_groups(
    x: torch.Tensor, groups: Sequence[Group], weights: NamedTensors, piece: int, snake_eps: float
) -> torch.Tensor:
    """Run all groups over [clips, channels, samples]. Only one group's weights are in memory at a time."""
    for group in groups:
        runs = [load_stage(stage, weights, x.device, snake_eps) for stage in group.stages]
        x = _in_pieces(x, group, runs, piece)
        del runs  # before the next group's weights are fetched
    return x


def _in_pieces(x: torch.Tensor, group: Group, runs: Sequence[Run], piece: int) -> torch.Tensor:
    """Run one group over pieces of ``piece`` latents, each with the group's margin at its inner edges.

    Samples behind the last whole latent stay with the last piece. So the
    outer ends, where zeros are filled in, are those of the uncut sound.
    """
    samples = x.shape[-1]
    latents = samples // group.before
    cuts = tuple(spans(latents, piece))
    if len(cuts) == 1:
        return _run(x, runs)
    whole = None
    for first, stop in cuts:
        is_last = stop == latents
        start = max(0, first - group.margin)
        end = samples if is_last else min(samples, (stop + group.margin) * group.before)
        result = _run(x[..., start * group.before:end], runs)
        own = result[..., (first - start) * group.after:]
        if not is_last:
            own = own[..., :piece * group.after]
        if whole is None:
            whole = own.new_empty((*own.shape[:-1], group.length(samples)))
        whole[..., first * group.after:first * group.after + own.shape[-1]] = own
        del result, own
    assert whole is not None  # noqa: S101  there is at least one piece
    return whole


def _run(x: torch.Tensor, runs: Sequence[Run]) -> torch.Tensor:
    for run in runs:
        x = run(x)
    return x
