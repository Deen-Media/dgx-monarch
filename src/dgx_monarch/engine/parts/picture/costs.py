"""What the picture part costs: bytes at the worst moment, and multiplications, as formulas. No torch here.

The bytes are those that the part itself holds: one layer's weights in the
type of the sums, its own slices, and the input of a stage with a side path.
What the source of the weights needs to read or decode a tensor comes on top,
and so do a kernel's own scratch space, the pixels or the latent that the caller
holds, and the slices and frames that are finished.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from math import prod

from ...rows import spans
from .chain import (
    ADD,
    ADD_LARGER,
    ADD_SMALLER,
    ATTENTION,
    CONV,
    KEEP,
    LARGER,
    LAST,
    POINT,
    RESIDUAL,
    SMALLER,
    Layer,
    Shapes,
    decoder_chain,
    encoder_chain,
    layer_shapes,
    window_chain,
    window_layer_shapes,
)
from .sizes import CoderSizes, WindowSizes
from .windows import Window

WIDE = 4  # bytes of an FP32 number


@dataclass(frozen=True)
class Cost:
    """``weights`` and ``work`` are bytes at the same worst moment; ``read`` is how many weights one pass asks for."""

    weights: int
    work: int
    multiplications: int
    read: int
    passes: int

    @property
    def peak(self) -> int:
        return self.weights + self.work


@dataclass(frozen=True)
class _Place:
    """One layer inside one pass: slices and positions that go in and come out."""

    layer: Layer
    slices: int
    area: int
    new_slices: int
    new_area: int
    kept: int  # numbers that a side path holds
    alias: bool  # whether those are the layer's own input
    first: bool
    seen: int = 3  # slices that the layer has had at the end of this pass, counted from the start of the clip


def encoder_cost(sizes: CoderSizes, frames: int, height: int, width: int, kind_bytes: int, at_once: int | None) -> Cost:
    """A picture is one frame. ``height`` and ``width`` are pixels; ``at_once`` counts latent slices."""
    slices = (frames - 1) // sizes.frames_a_slice + 1
    step, area = sizes.frames_a_slice, height * width // sizes.patch**2
    return _coder(encoder_chain(sizes), slices, lambda count, first: count * step - (step - 1 if first else 0),
                  area, kind_bytes, at_once)


def decoder_cost(sizes: CoderSizes, slices: int, height: int, width: int, kind_bytes: int, at_once: int | None) -> Cost:
    """``height`` and ``width`` are pixels of the finished frames."""
    return _coder(decoder_chain(sizes), slices, lambda count, first: count, height * width // sizes.grain**2,
                  kind_bytes, at_once)


def window_cost(sizes: WindowSizes, cut: Iterable[Window], height: int, width: int, kind_bytes: int) -> Cost:
    """The windows that one machine decodes, one after the other."""
    layers, area, cut = window_chain(sizes), height * width // sizes.grain**2, tuple(cut)
    runs = [list(_walk(layers, window.slices, area, window.first)) for window in cut]
    if not runs:
        return Cost(0, 0, 0, 0, 0)
    moments = [_moment(place, 0, 0, _window_work(place, kind_bytes), window_layer_shapes(place.layer), kind_bytes)
               for run in runs for place in run]
    weights, work = max([*moments, *(_finish(run[-1], window.keep, kind_bytes) for window, run in zip(cut, runs, strict=True))], key=sum)
    return Cost(weights, work, sum(_multiplications(place, 3 * place.slices, 3 * place.slices)
                                   for run in runs for place in run),
                _numbers(layers, window_layer_shapes), len(runs))


def _coder(layers: tuple[Layer, ...], slices: int, enter: Callable[[int, bool], int], area: int, kind_bytes: int,
           at_once: int | None) -> Cost:
    groups = tuple(spans(slices, at_once))
    whole = list(_walk(layers, enter(slices, True), area, True))
    shapes = [layer_shapes(layer) for layer in layers]
    moments = []
    # Every group from the third on is like the third, but for the last one.
    for start, stop in {*groups[:3], groups[-1]}:
        run = list(_walk(layers, enter(stop - start, start == 0), area, start == 0, enter(stop, True)))
        old = [_state(place) for place in _walk(layers, enter(start, True), area, True)] if start else [0] * len(run)
        new = [_state(place) for place in _walk(layers, enter(stop, True), area, True)] if stop < slices else [0] * len(run)
        for at, place in enumerate(run):
            others = (sum(new[:at]) + sum(old[at + 1:])) * kind_bytes
            moments.append(_moment(place, others, old[at] * kind_bytes, _coder_work(place, kind_bytes), shapes[at],
                                   kind_bytes))
        weights, work = _finish(run[-1], run[-1].slices, kind_bytes)
        moments.append((weights, work + sum(new) * kind_bytes))
    weights, work = max(moments, key=sum)
    done = sum(_multiplications(place, _seen(place.slices), _seen(place.slices - 1)) for place in whole)
    return Cost(weights, work, done, _numbers(layers, layer_shapes), len(groups))


def _walk(layers: tuple[Layer, ...], slices: int, area: int, first: bool, seen: int = 3) -> Iterator[_Place]:
    """Follow the sizes through a chain."""
    kept, alias = 0, False
    for layer in layers:
        new_slices, new_area = slices, area
        if layer.kind == SMALLER:
            new_slices, new_area = ((slices + 1) // 2 if layer.time else slices), area // 4
        elif layer.kind == LARGER:
            new_slices, new_area = (2 * slices - first if layer.time else slices), area * 4
        elif layer.kind == KEEP:
            kept, alias = slices * area * layer.before, True
        yield _Place(layer, slices, area, new_slices, new_area, kept, alias, first, seen)
        if layer.kind in (ADD, ADD_SMALLER, ADD_LARGER):
            kept = 0
        alias = alias and layer.kind == KEEP
        slices, area, seen = new_slices, new_area, _after(layer, seen)


def _after(layer: Layer, seen: int) -> int:
    """Slices since the start of the clip, behind a layer."""
    if not layer.time or layer.kind not in (SMALLER, LARGER):
        return seen
    return (seen + 1) // 2 if layer.kind == SMALLER else 2 * seen - 1


def _seen(slices: int) -> int:
    """Time places that a convolution looking back really uses over so many slices: 1, 2, then 3 each."""
    return sum(min(number + 1, 3) for number in range(min(slices, 3))) + 3 * max(slices - 3, 0)


def _numbers(layers: tuple[Layer, ...], shapes: Callable[[Layer], Shapes]) -> int:
    return sum(prod(shape) for layer in layers for shape in shapes(layer).values())


def _state(place: _Place) -> int:
    """Numbers that one layer keeps from group to group."""
    layer, area, two = place.layer, place.area, min(place.slices, 2)
    if layer.kind in (CONV, LAST):
        return two * layer.before * area
    if layer.kind == RESIDUAL:
        return two * (layer.before + layer.after) * area
    if layer.kind == SMALLER and layer.time:
        return layer.after * place.new_area
    if layer.kind == LARGER and layer.time:
        return min(place.slices - 1, 2) * layer.before * area
    return 0


def _moment(place: _Place, others: int, own: int, work: int, shapes: Shapes, kind_bytes: int) -> tuple[int, int]:
    """Bytes of weights and of everything else. ``others`` is what other layers remember, ``own`` what this one does.

    A weight there twice while its time places are laid side by side.
    """
    if not shapes:
        return 0, others + work
    counts = [prod(shape) for shape in shapes.values()]
    waiting = (place.slices * place.area * place.layer.before + (0 if place.alias else place.kept)) * kind_bytes
    return sum(counts) * kind_bytes, others + max(work, own + waiting + max(counts) * kind_bytes)


def _finish(place: _Place, frames: int, kind_bytes: int) -> tuple[int, int]:
    """Bytes at the end of a pass: the result as it is, in FP32, and with its squares of pixels in place."""
    return 0, frames * place.new_area * place.layer.after * (kind_bytes + 2 * WIDE)


def _held(place: _Place, late: int = 0) -> int:
    """Numbers in the slices that wait, in those that are done, and in the side path, at the worse end of a layer.

    ``late`` counts the slices that are let go of later than their own turn.
    """
    if place.layer.kind in (ADD, ADD_SMALLER, ADD_LARGER):
        return place.kept + place.slices * place.layer.after * place.area
    goes_in, comes_out = place.layer.before * place.area, place.layer.after * place.new_area
    done = (place.new_slices - 1) * comes_out
    if place.alias:
        return place.kept + done
    return place.kept + max(place.slices * goes_in, min(place.slices, 1 + late) * goes_in + done)


def _norm(width: int, area: int, kind_bytes: int) -> int:
    """Bytes of a norm at work: the slice in FP32, its squares or its quotients, and the rounded result."""
    return width * area * (WIDE if kind_bytes == WIDE else 2 * WIDE + kind_bytes)


def _coder_work(place: _Place, size: int) -> int:
    layer, area = place.layer, place.area
    before, after = layer.before * area, layer.after * place.new_area
    two, three = (min(place.seen, most) for most in (2, 3))  # what it remembers, and what it looks at
    held = _held(place) * size
    if layer.kind == RESIDUAL:
        return held + two * (before + after) * size + max(
            _norm(layer.before, area, size), (2 * three - two) * before * size + after * size,
            after * size + _norm(layer.after, area, size), (2 + 2 * three - two) * after * size)
    if layer.kind in (CONV, LAST):
        return held + two * before * size + max(
            _norm(layer.before, area, size), ((2 * three - two) * before + after) * size)
    if layer.kind == SMALLER:
        return held + (before + 3 * layer.after * place.new_area * (2 if layer.time else 0) + after) * size
    if layer.kind == LARGER:
        both = 2 * before if layer.time else 0
        two, three = (min(place.seen - 1, most) if layer.time else 0 for most in (2, 3))
        return held + max(2 * three * before + both, (two + 6) * before + both,
                          (two + 4) * before + both + after) * size
    return held + _simple_work(place, size)


def _simple_work(place: _Place, size: int) -> int:
    """The layers that look at one slice only."""
    layer, area = place.layer, place.area
    before, after = layer.before * area, layer.after * place.new_area
    if layer.kind == ATTENTION:
        asked, scores = 3 * before * WIDE, area**2 * WIDE
        narrow = 0 if size == WIDE else 1
        return before * size + max(asked * (1 + narrow) + _norm(layer.before, area, size) * narrow, asked + 2 * scores,
                                   asked + scores + before * (WIDE * narrow + 2 * size))
    if layer.kind == ADD_LARGER:  # the copies of one slice, half doubled and doubled, beside those of the slice before
        return (10 if layer.before == layer.after else 5) * before // 4 * size
    return (before if layer.kind in (ADD_SMALLER, KEEP, ADD) else before + after) * size


def _window_work(place: _Place, size: int) -> int:
    layer, area = place.layer, place.area
    before, after = layer.before * area, layer.after * place.new_area
    if layer.kind == RESIDUAL:
        seen = 4 * (before + after) * size
        return _held(place) * size + seen + max(
            _norm(layer.before, area, size), (3 * before + after) * size,
            after * size + _norm(layer.after, area, size), 4 * after * size)
    if layer.kind == LARGER:
        both = 2 * before if layer.time else 0
        most = max(3 * before + both, both + 6 * before, both + 4 * before + after)
        return (_held(place, 2 if layer.time else 0) + most) * size
    own = 3 * before if layer.kind == LAST else 0
    norm = _norm(layer.before, area, size) if layer.kind == LAST else 0
    return _held(place, 2) * size + own * size + max(norm, (3 * before + after) * size)


def _multiplications(place: _Place, seen: int, seen_later: int) -> int:
    """Of one layer over all slices. ``seen`` counts the time places of its convolutions over those slices."""
    layer, area = place.layer, place.area
    before, after = layer.before, layer.after
    if layer.kind in (CONV, LAST):
        return seen * 9 * before * after * area
    if layer.kind == POINT:
        return place.slices * before * after * area
    if layer.kind == RESIDUAL:
        side = before * after if before != after else 0
        return (seen * 9 * (before + after) * after + place.slices * side) * area
    if layer.kind == ATTENTION:
        return place.slices * (4 * before**2 * area + 2 * before * area**2)
    if layer.kind == SMALLER:
        time = 3 * (place.new_slices - 1) * after**2 if layer.time else 0
        return (place.slices * 9 * before * after + time) * place.new_area
    if layer.kind == LARGER:
        time = seen_later * 2 * before**2 * area if layer.time else 0
        return time + place.new_slices * 9 * before * after * place.new_area
    return 0
