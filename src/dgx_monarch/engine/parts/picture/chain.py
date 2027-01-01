"""Every layer of both coders in order, with the names and shapes of its tensors. No torch here.

The passes, the costs and the check of a weight file all read these lists, so
they cannot disagree about a layer.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..shapes import Shape
from .sizes import CoderSizes, WindowSizes

CONV, POINT, RESIDUAL, ATTENTION, LAST = "conv", "point", "residual", "attention", "last"
SMALLER, LARGER = "smaller", "larger"
# A stage with a side path: KEEP holds on to what goes in, and one of the others adds it at the end.
KEEP, ADD, ADD_SMALLER, ADD_LARGER = "keep", "add", "add smaller", "add larger"

# The parts of a residual block, in the order of the work.
GAMMAS = ("residual.0", "residual.3")
CONVS = ("residual.2", "residual.6")
SIDE = "shortcut"
WINDOW_CONVS = ("conv1.conv", "conv2.conv")
WINDOW_SIDE = "conv_shortcut.conv"
SPACE, TIME, WINDOW_TIME = "resample.1", "time_conv", "time_conv.conv"

Shapes = dict[str, Shape]


@dataclass(frozen=True)
class Layer:
    """One step of a chain. ``time`` says whether a change of size reaches the time axis too."""

    kind: str
    name: str
    before: int
    after: int
    time: bool = False
    relu: bool = False  # the first activation of a residual block; SiLU otherwise


def encoder_chain(sizes: CoderSizes) -> tuple[Layer, ...]:
    """From patched pixels to mean and logarithm of the variance."""
    widths = [sizes.encoder_base * part for part in (1, *sizes.multiples)]
    layers = [Layer(CONV, "encoder.conv1", sizes.patched, widths[0])]
    for stage, time in enumerate((*sizes.halves_time, None)):
        name, before, after = f"encoder.downsamples.{stage}", widths[stage], widths[stage + 1]
        layers.append(Layer(KEEP, name, before, before))
        layers += [Layer(RESIDUAL, f"{name}.downsamples.{block}", before if block == 0 else after, after)
                   for block in range(sizes.blocks)]
        if time is None:
            layers.append(Layer(ADD, name, before, after))
        else:
            layers.append(Layer(SMALLER, f"{name}.downsamples.{sizes.blocks}", after, after, time))
            layers.append(Layer(ADD_SMALLER, name, before, after, time))
    return (*layers, *_middle("encoder", widths[-1]),
            Layer(LAST, "encoder.head", widths[-1], 2 * sizes.latent),
            Layer(POINT, "conv1", 2 * sizes.latent, 2 * sizes.latent))


def decoder_chain(sizes: CoderSizes) -> tuple[Layer, ...]:
    """From a latent to patched pixels."""
    parts = tuple(reversed(sizes.multiples))
    widths = [sizes.decoder_base * part for part in (parts[0], *parts)]
    layers = [Layer(POINT, "conv2", sizes.latent, sizes.latent),
              Layer(CONV, "decoder.conv1", sizes.latent, widths[0]), *_middle("decoder", widths[0])]
    for stage, time in enumerate((*reversed(sizes.halves_time), None)):
        name, before, after = f"decoder.upsamples.{stage}", widths[stage], widths[stage + 1]
        if time is not None:
            layers.append(Layer(KEEP, name, before, before))
        layers += [Layer(RESIDUAL, f"{name}.upsamples.{block}", before if block == 0 else after, after)
                   for block in range(sizes.blocks + 1)]
        if time is not None:
            layers.append(Layer(LARGER, f"{name}.upsamples.{sizes.blocks + 1}", after, after, time))
            layers.append(Layer(ADD_LARGER, name, before, after, time))
    return (*layers, Layer(LAST, "decoder.head", widths[-1], sizes.patched))


def _middle(half: str, width: int) -> tuple[Layer, ...]:
    return (Layer(RESIDUAL, f"{half}.middle.0", width, width), Layer(ATTENTION, f"{half}.middle.1", width, width),
            Layer(RESIDUAL, f"{half}.middle.2", width, width))


def window_chain(sizes: WindowSizes) -> tuple[Layer, ...]:
    """From a latent to patched pixels, for the decoder that works in windows."""
    width = sizes.widths[0]
    layers = [Layer(CONV, "decoder.conv_in.conv", sizes.latent, width)]
    layers += [Layer(RESIDUAL, f"decoder.mid_block.resnets.{block}", width, width)
               for block in range(sizes.middle_blocks)]
    for stage, after in enumerate(sizes.widths):
        name = f"decoder.up_blocks.{stage}"
        if after != width:
            layers.append(Layer(RESIDUAL, f"{name}.conv_in", width, after))
        width, space = after, sizes.doubles_space[stage]
        if space:
            layers.append(Layer(LARGER, f"{name}.upsamplers.0", width, width, sizes.doubles_time[stage]))
        layers += [Layer(RESIDUAL, f"{name}.resnets.{block}", width, width, relu=space)
                   for block in range(sizes.blocks[stage])]
    return (*layers, Layer(LAST, "decoder.conv_out.conv", width, sizes.patched))


def layer_shapes(layer: Layer) -> Shapes:
    """The tensors of one layer of the coder that looks back, in the order in which they are asked for."""
    name, before, after = layer.name, layer.before, layer.after
    if layer.kind in (CONV, POINT):
        return _conv(name, after, before, *([3, 3, 3] if layer.kind == CONV else [1, 1, 1]))
    if layer.kind == RESIDUAL:
        found = {f"{name}.{GAMMAS[0]}.gamma": (before, 1, 1, 1), **_conv(f"{name}.{CONVS[0]}", after, before, 3, 3, 3),
                 f"{name}.{GAMMAS[1]}.gamma": (after, 1, 1, 1), **_conv(f"{name}.{CONVS[1]}", after, after, 3, 3, 3)}
        return found if before == after else found | _conv(f"{name}.{SIDE}", after, before, 1, 1, 1)
    if layer.kind == ATTENTION:
        return {f"{name}.norm.gamma": (before, 1, 1), **_conv(f"{name}.to_qkv", 3 * before, before, 1, 1),
                **_conv(f"{name}.proj", before, before, 1, 1)}
    if layer.kind == SMALLER:
        time = _conv(f"{name}.{TIME}", after, after, 3, 1, 1) if layer.time else {}
        return _conv(f"{name}.{SPACE}", after, before, 3, 3) | time
    if layer.kind == LARGER:
        time = _conv(f"{name}.{TIME}", 2 * before, before, 3, 1, 1) if layer.time else {}
        return time | _conv(f"{name}.{SPACE}", after, before, 3, 3)
    if layer.kind == LAST:
        return {f"{name}.0.gamma": (before, 1, 1, 1), **_conv(f"{name}.2", after, before, 3, 3, 3)}
    return {}


def window_layer_shapes(layer: Layer) -> Shapes:
    """The tensors of one layer of the decoder that works in windows. Its norms have none."""
    name, before, after = layer.name, layer.before, layer.after
    if layer.kind == RESIDUAL:
        found = (_conv(f"{name}.{WINDOW_CONVS[0]}", after, before, 3, 3, 3)
                 | _conv(f"{name}.{WINDOW_CONVS[1]}", after, after, 3, 3, 3))
        return found if before == after else found | _conv(f"{name}.{WINDOW_SIDE}", after, before, 1, 1, 1)
    if layer.kind == LARGER:
        time = _conv(f"{name}.{WINDOW_TIME}", 2 * before, before, 3, 1, 1) if layer.time else {}
        return time | _conv(f"{name}.{SPACE}", after, before, 3, 3)
    return _conv(name, after, before, 3, 3, 3)


def _conv(name: str, *shape: int) -> Shapes:
    return {f"{name}.weight": shape, f"{name}.bias": shape[:1]}


def coder_tensors(sizes: CoderSizes) -> Shapes:
    """Every tensor of the coder that looks back."""
    return _all(layer_shapes(layer) for layer in (*encoder_chain(sizes), *decoder_chain(sizes)))


def window_tensors(sizes: WindowSizes) -> Shapes:
    """Every tensor of the decoder that works in windows."""
    return _all(window_layer_shapes(layer) for layer in window_chain(sizes))


def _all(parts: Iterable[Shapes]) -> Shapes:
    return {name: shape for part in parts for name, shape in part.items()}
