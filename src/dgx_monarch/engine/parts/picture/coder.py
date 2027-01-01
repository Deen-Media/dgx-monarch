"""The coder that looks back in time: pixels to a latent, and a latent to pixels.

Each layer runs over all slices of a group before the next one is asked for.
Between groups only the last one or two slices in front of each convolution
over time are kept, and the result has the same bits for every size of group.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from math import sqrt

import torch
from torch.nn import functional

from ...rows import spans
from ..weights import NamedTensors
from .chain import (
    ADD,
    ADD_LARGER,
    ADD_SMALLER,
    ATTENTION,
    CONV,
    CONVS,
    GAMMAS,
    KEEP,
    LARGER,
    LAST,
    POINT,
    RESIDUAL,
    SIDE,
    SMALLER,
    SPACE,
    TIME,
    Layer,
    decoder_chain,
    encoder_chain,
)
from .layers import Kernel, Manner, Slices, Watch, convolve, double, drain, fold, halves, kernel, spread
from .sizes import CoderSizes


@dataclass
class Group:
    """What the layers of one group need beside its slices. ``past`` goes from group to group."""

    weights: NamedTensors
    how: Manner
    floor: float
    first: bool
    last: bool
    past: dict[str, Slices] = field(default_factory=dict)

    def seen(self, name: str) -> Slices:
        """The slices that a convolution over time still has to see again."""
        return self.past.setdefault(name, [])


def encode(
    weights: NamedTensors, pixels: torch.Tensor, sizes: CoderSizes, how: Manner, watch: Watch | None = None
) -> torch.Tensor:
    """Turn pixels [colours, frames, height, width] from -1 to 1 into the mean [latent, slices, h, w] in FP32.

    One picture is a clip of one frame. Two pictures never go in together: the
    second would be mixed with the first.
    """
    grain, step = sizes.grain, sizes.frames_a_slice
    if pixels.dim() != 4 or pixels.shape[0] != sizes.colours or not pixels.is_floating_point():
        raise ValueError(f"expected [{sizes.colours}, frames, height, width] as fractions, got {tuple(pixels.shape)}")
    frames, height, width = pixels.shape[1:]
    if height % grain or width % grain or not height or not width:
        raise ValueError(f"{height} x {width} pixels: both sides must be multiples of {grain}")
    if frames % step != 1 % step:
        raise ValueError(f"{frames} frames: the number must be a multiple of {step}, plus 1. Cut the clip first")
    layers, past, found = encoder_chain(sizes), dict[str, Slices](), []
    count = (frames - 1) // step + 1
    for start, stop in spans(count, how.at_once):
        mine = pixels[:, (start - 1) * step + 1 if start else 0:(stop - 1) * step + 1]
        slices = [fold(frame.to(how.device, how.kind), sizes.patch) for frame in mine.unbind(1)]
        group = Group(weights, how, sizes.floor, start == 0, stop == count, past)
        found += [mean[:sizes.latent].float() for mean in _run(layers, slices, group, watch)]
    return torch.stack(found, dim=1)


def decode(
    weights: NamedTensors, latent: torch.Tensor, sizes: CoderSizes, how: Manner, watch: Watch | None = None
) -> Iterator[torch.Tensor]:
    """Turn a latent [latent, slices, h, w], statistics undone, into pixels from -1 to 1 in FP32, group by group."""
    for patched in decode_patched(weights, latent, sizes, how, watch):
        yield spread(patched, sizes.patch).clamp_(-1, 1)


def decode_patched(
    weights: NamedTensors, latent: torch.Tensor, sizes: CoderSizes, how: Manner, watch: Watch | None = None
) -> Iterator[torch.Tensor]:
    """The decoder's own result in FP32, each square of pixels still in the channels and nothing limited."""
    if latent.dim() != 4 or latent.shape[0] != sizes.latent or not latent.numel():
        raise ValueError(f"expected a latent [{sizes.latent}, slices, height, width], got {tuple(latent.shape)}")
    layers, past = decoder_chain(sizes), dict[str, Slices]()
    for start, stop in spans(latent.shape[1], how.at_once):
        slices = [part.to(how.device, how.kind) for part in latent[:, start:stop].unbind(1)]
        group = Group(weights, how, sizes.floor, start == 0, stop == latent.shape[1], past)
        yield torch.stack(_run(layers, slices, group, watch), dim=1).float()


def unit_length(rows: torch.Tensor, gamma: torch.Tensor, floor: float) -> torch.Tensor:
    """Bring each position to length sqrt(channels), then multiply by the learned scale. No mean is taken away.

    Length and division are FP32 in every working type: ``floor`` is 0 in FP16.
    """
    wide = rows.float()
    length = wide.square().sum(dim=0, keepdim=True).sqrt_().clamp_min_(floor)
    return (wide / length).to(rows.dtype).mul_(sqrt(rows.shape[0])).mul_(gamma)


def _run(layers: Sequence[Layer], slices: Slices, group: Group, watch: Watch | None) -> Slices:
    kept: Slices = []
    for layer in layers:
        if layer.kind == KEEP:
            kept = list(slices)
            continue
        if layer.kind in _SIDES:
            _SIDES[layer.kind](slices, kept, layer, group)
        else:
            slices = _LAYERS[layer.kind](slices, layer, group)
        if group.last:  # nothing comes after, so this layer need not remember
            for name in [name for name in group.past if f"{name}.".startswith(f"{layer.name}.")]:
                del group.past[name]
        if watch is not None:
            watch(layer, slices)
    return slices


def _gamma(name: str, group: Group) -> torch.Tensor:
    return group.weights[f"{name}.gamma"].to(group.how.device, group.how.kind).reshape(-1, 1, 1)


def _next(seen: Slices, new: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Add a slice and return it behind the two before it; older ones are forgotten."""
    seen.append(new)
    del seen[:-3]
    found = tuple(seen)
    del seen[:-2]
    return found


def _conv(slices: Slices, layer: Layer, group: Group) -> Slices:
    part, seen = kernel(group.weights, layer.name, group.how), group.seen(layer.name)
    return [convolve(_next(seen, rows), part) for rows in drain(slices)]


def _point(slices: Slices, layer: Layer, group: Group) -> Slices:
    part = kernel(group.weights, layer.name, group.how)
    return [convolve([rows], part) for rows in drain(slices)]


def _residual(slices: Slices, layer: Layer, group: Group) -> Slices:
    steps = []
    for norm, conv in zip(GAMMAS, CONVS, strict=True):
        name = f"{layer.name}.{conv}"
        steps.append((_gamma(f"{layer.name}.{norm}", group), kernel(group.weights, name, group.how), group.seen(name)))
    side = None if layer.before == layer.after else kernel(group.weights, f"{layer.name}.{SIDE}", group.how)
    found = []
    for rows in drain(slices):
        main = rows
        for gamma, part, seen in steps:
            main = convolve(_next(seen, functional.silu(unit_length(main, gamma, group.floor), inplace=True)), part)
        found.append(main.add_(rows if side is None else convolve([rows], side)))
    return found


def _attention(slices: Slices, layer: Layer, group: Group) -> Slices:
    """Every position of a slice looks at all positions of the same slice. Scores and answers are FP32."""
    gamma = _gamma(f"{layer.name}.norm", group)
    ask, out = (kernel(group.weights, f"{layer.name}.{part}", group.how) for part in ("to_qkv", "proj"))
    return [_look(rows, unit_length(rows, gamma, group.floor), ask, out) for rows in drain(slices)]


def _look(rows: torch.Tensor, even: torch.Tensor, ask: Kernel, out: Kernel) -> torch.Tensor:
    queries, keys, values = convolve([even], ask).flatten(1).float().chunk(3)
    scores = (queries.mT @ keys).div_(sqrt(rows.shape[0])).softmax(dim=-1)
    answer = (values @ scores.mT).reshape(rows.shape).to(rows.dtype)
    return convolve([answer], out).add_(rows)


def _smaller(slices: Slices, layer: Layer, group: Group) -> Slices:
    """Halve height and width, then time where the layer does. Slice 0 never goes through the time convolution."""
    space = kernel(group.weights, f"{layer.name}.{SPACE}", group.how)
    small = (convolve([functional.pad(rows, (0, 1, 0, 1))], space, stride=2) for rows in drain(slices))
    if not layer.time:
        return list(small)
    time, seen = kernel(group.weights, f"{layer.name}.{TIME}", group.how), group.seen(layer.name)
    found: Slices = []
    for rows in small:
        seen.append(rows)
        if group.first and not found:
            found.append(rows.clone())  # the next group still needs ``rows`` as it is, and the side path adds to its result
        elif len(seen) == 3:
            found.append(convolve(seen, time))
            del seen[:2]
    return found


def _larger(slices: Slices, layer: Layer, group: Group) -> Slices:
    """Double time where the layer does, then height and width. Slice 0 passes the time convolution, and none sees it."""
    time = kernel(group.weights, f"{layer.name}.{TIME}", group.how) if layer.time else None
    space = kernel(group.weights, f"{layer.name}.{SPACE}", group.how)
    found: Slices = []
    for rows in drain(slices):
        if time is None or (group.first and not found):
            found.append(convolve([double(rows)], space))
        else:
            both = convolve(_next(group.seen(layer.name), rows), time)
            found += [convolve([double(part)], space) for part in halves(both)]
    return found


def _last(slices: Slices, layer: Layer, group: Group) -> Slices:
    gamma, name = _gamma(f"{layer.name}.0", group), f"{layer.name}.2"
    part, seen = kernel(group.weights, name, group.how), group.seen(name)
    return [convolve(_next(seen, functional.silu(unit_length(rows, gamma, group.floor), inplace=True)), part)
            for rows in drain(slices)]


_LAYERS: dict[str, Callable[[Slices, Layer, Group], Slices]] = {
    CONV: _conv, POINT: _point, RESIDUAL: _residual, ATTENTION: _attention, SMALLER: _smaller, LARGER: _larger,
    LAST: _last}


def _add(slices: Slices, kept: Slices, layer: Layer, group: Group) -> None:
    for rows, side in zip(slices, drain(kept), strict=True):
        rows.add_(side)


def _add_smaller(slices: Slices, kept: Slices, layer: Layer, group: Group) -> None:
    """Add the mean of each 2 x 2 square. Where time is halved, two slices lie in even and odd channels.

    Slice 0 has no partner, so the even channels get nothing from it.
    """
    for at, rows in enumerate(slices):
        if not layer.time:
            rows.add_(_square_mean(kept.pop(0)))
            continue
        if at or not group.first:
            rows[0::2].add_(_square_mean(kept.pop(0)))
        rows[1::2].add_(_square_mean(kept.pop(0)))


def _square_mean(rows: torch.Tensor) -> torch.Tensor:
    return functional.avg_pool2d(rows, 2)


def _add_larger(slices: Slices, kept: Slices, layer: Layer, group: Group) -> None:
    """Add copies. Where the width halves, even channels fill even rows and odd channels odd rows."""
    places = iter(slices)
    for at, rows in enumerate(drain(kept)):
        if layer.before == layer.after:
            side = double(rows)
        else:
            side = rows.unflatten(0, (-1, 2)).movedim(1, 2).flatten(1, 2).repeat_interleave(2, dim=2)
        for _ in range(2 if layer.time and (at or not group.first) else 1):
            next(places).add_(side)


_SIDES: dict[str, Callable[[Slices, Slices, Layer, Group], None]] = {
    ADD: _add, ADD_SMALLER: _add_smaller, ADD_LARGER: _add_larger}
