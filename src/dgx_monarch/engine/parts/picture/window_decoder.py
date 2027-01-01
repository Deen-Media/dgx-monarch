"""The fast decoder. It sees one slice before and one after, so a clip is decoded in windows that overlap."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import torch
from torch.nn import functional

from ...ops import unit_rms
from ..weights import NamedTensors
from .chain import (
    CONV,
    LARGER,
    LAST,
    RESIDUAL,
    SPACE,
    WINDOW_CONVS,
    WINDOW_SIDE,
    WINDOW_TIME,
    Layer,
    window_chain,
)
from .latents import undo
from .layers import Kernel, Manner, Slices, Watch, convolve, double, drain, halves, kernel, spread
from .sizes import Statistics, WindowSizes
from .windows import Window, windows


def decode(
    weights: NamedTensors, normalized: torch.Tensor, sizes: WindowSizes, statistics: Statistics, how: Manner,
    watch: Watch | None = None,
) -> Iterator[torch.Tensor]:
    """Turn a normalized latent [latent, slices, h, w] into pixels in FP32, window by window. Nothing is limited."""
    for window in windows(normalized.shape[1], sizes.window, sizes.frames_a_slice):
        yield decode_window(weights, normalized, window, sizes, statistics, how, watch)


def decode_window(
    weights: NamedTensors, normalized: torch.Tensor, window: Window, sizes: WindowSizes, statistics: Statistics,
    how: Manner, watch: Watch | None = None,
) -> torch.Tensor:
    """Return the frames that one window gives to the clip. It needs nothing from any other window."""
    if window.at + window.keep > (normalized.shape[1] - 1) * sizes.frames_a_slice + 1:
        raise ValueError(f"the window gives frames up to {window.at + window.keep}, but the latent has only "
                         f"{normalized.shape[1]} slices. Every machine needs the whole latent")
    numbers = torch.arange(window.start, window.stop, device=normalized.device).clamp_(max=normalized.shape[1] - 1)
    latent = undo(normalized[:, numbers], statistics)
    frames = decode_slices(weights, latent, window.first, sizes, how, watch)
    kept = frames[window.skip:window.skip + window.keep]
    frames.clear()
    return spread(torch.stack(kept, dim=1).float(), sizes.patch)


def decode_slices(
    weights: NamedTensors, latent: torch.Tensor, first: bool, sizes: WindowSizes, how: Manner,
    watch: Watch | None = None,
) -> Slices:
    """Run all layers over one window whose statistics are undone. Each frame comes back patched, in the working type."""
    if latent.dim() != 4 or latent.shape[0] != sizes.latent or not latent.numel():
        raise ValueError(f"expected a latent [{sizes.latent}, slices, height, width], got {tuple(latent.shape)}")
    slices = [part.to(how.device, how.kind) for part in latent.unbind(1)]
    for layer in window_chain(sizes):
        slices = _LAYERS[layer.kind](slices, layer, weights, how, sizes, first)
        if watch is not None:
            watch(layer, slices)
    return slices


def even_norm(rows: torch.Tensor, eps: float) -> torch.Tensor:
    """Divide each position by its root mean square. All of it is FP32, and only the product is rounded."""
    return unit_rms(rows, eps, 0).to(rows.dtype)


def around(slices: Iterable[torch.Tensor]) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Each slice between its two neighbours. At both ends the slice itself stands in for the missing one."""
    before = here = None
    for after in slices:
        if here is not None and before is not None:
            yield before, here, after
        before, here = (after if here is None else here), after
    if here is not None and before is not None:
        yield before, here, here


def _conv(
    slices: Slices, layer: Layer, weights: NamedTensors, how: Manner, sizes: WindowSizes, first: bool
) -> Slices:
    part = kernel(weights, layer.name, how)
    return [convolve(three, part) for three in around(drain(slices))]


def _residual(
    slices: Slices, layer: Layer, weights: NamedTensors, how: Manner, sizes: WindowSizes, first: bool
) -> Slices:
    parts = [kernel(weights, f"{layer.name}.{conv}", how) for conv in WINDOW_CONVS]
    side = None if layer.before == layer.after else kernel(weights, f"{layer.name}.{WINDOW_SIDE}", how)
    waiting: Slices = []  # what the main path has taken and the side path has not
    main = _noted(slices, waiting)
    for part, act in zip(parts, (functional.relu if layer.relu else functional.silu, functional.silu), strict=True):
        main = _step(main, part, act, sizes.eps)
    found = []
    for new in main:
        old = waiting.pop(0)
        found.append(new.add_(old if side is None else convolve([even_norm(old, sizes.side_eps)], side)))
    return found


def _noted(slices: Slices, waiting: Slices) -> Iterator[torch.Tensor]:
    for rows in drain(slices):
        waiting.append(rows)
        yield rows


def _step(slices: Iterator[torch.Tensor], part: Kernel, act: Callable, eps: float) -> Iterator[torch.Tensor]:
    """Norm, activation and convolution, one slice after the other."""
    for three in around(act(even_norm(rows, eps), inplace=True) for rows in slices):
        yield convolve(three, part)


def _larger(
    slices: Slices, layer: Layer, weights: NamedTensors, how: Manner, sizes: WindowSizes, first: bool
) -> Slices:
    """Double time where the layer does, then height and width. A first window drops the very first result."""
    time = kernel(weights, f"{layer.name}.{WINDOW_TIME}", how) if layer.time else None
    space = kernel(weights, f"{layer.name}.{SPACE}", how)
    if time is None:
        return [convolve([double(rows)], space) for rows in drain(slices)]
    doubled = (part for three in around(drain(slices)) for part in halves(convolve(three, time)))
    if first:
        next(doubled)
    return [convolve([double(rows)], space) for rows in doubled]


def _last(
    slices: Slices, layer: Layer, weights: NamedTensors, how: Manner, sizes: WindowSizes, first: bool
) -> Slices:
    return list(_step(drain(slices), kernel(weights, layer.name, how), functional.silu, sizes.eps))


_LAYERS: dict[str, Callable[[Slices, Layer, NamedTensors, Manner, WindowSizes, bool], Slices]] = {
    CONV: _conv, RESIDUAL: _residual, LARGER: _larger, LAST: _last}
