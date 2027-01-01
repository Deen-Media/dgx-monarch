"""The layers of the sound coder as a table: names, shapes, lengths and reach. No torch here.

A *stage* is the smallest piece of work that is run at once: a snake, a
convolution, a transposed convolution ("rise") or a residual unit. A *group* is
a run of stages whose weights are in memory together. Lengths are counted in
latents, or in samples at the place where a stage stands.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from ..shapes import Shape


class Kind(StrEnum):
    SNAKE = "snake"
    CONV = "conv"
    RISE = "rise"
    UNIT = "unit"


@dataclass(frozen=True)
class SoundSizes:
    """One sound coder. ``wave`` is the sizes between the encoder's blocks, outermost first.

    The decoder walks ``wave`` and ``strides`` backwards. ``head`` and ``inner``
    belong to the transformer layers, of which there are ``depth``.
    """

    sides: int
    latent: int
    wave: tuple[int, ...]
    strides: tuple[int, ...]
    dilations: tuple[int, ...]
    kernel: int
    last_kernel: int
    depth: int
    head: int
    inner: int
    turn_base: float
    norm_eps: float
    snake_eps: float

    def __post_init__(self) -> None:
        if len(self.wave) != len(self.strides) + 1:
            raise ValueError(f"{len(self.strides)} blocks need {len(self.strides) + 1} sizes, not {len(self.wave)}")
        if any(stride < 2 or stride % 2 for stride in self.strides):
            raise ValueError(f"every stride must be even: {self.strides}")
        if not self.kernel % 2 or not self.last_kernel % 2:
            raise ValueError("the kernels in front and behind must be odd, or the length changes")
        if self.latent % self.head or self.head % 2:
            raise ValueError(f"heads of {self.head} values do not fit {self.latent}")

    @property
    def hop(self) -> int:
        """Samples of one latent."""
        product = 1
        for stride in self.strides:
            product *= stride
        return product


@dataclass(frozen=True)
class Stage:
    """One stage. ``name`` goes in front of its weight names; only a convolution uses every number."""

    kind: Kind
    name: str
    taken: int
    given: int
    kernel: int = 1
    stride: int = 1
    dilation: int = 1
    padding: int = 0
    bias: bool = True

    def parts(self) -> tuple[Stage, ...]:
        """The stages inside: a residual unit has four, two of them with one shared snake."""
        if self.kind is not Kind.UNIT:
            return (self,)
        size = self.taken
        return (Stage(Kind.SNAKE, f"{self.name}.layers.0", size, size),
                Stage(Kind.CONV, f"{self.name}.layers.1", size, size, self.kernel, 1, self.dilation, self.padding),
                Stage(Kind.SNAKE, f"{self.name}.layers.2", size, size),
                Stage(Kind.CONV, f"{self.name}.layers.3", size, size))

    def shapes(self) -> dict[str, Shape]:
        """The stored tensors, the second name of a shared snake included."""
        found: dict[str, Shape] = {}
        for part in self.parts():
            if part.kind is Kind.SNAKE:
                found |= {f"{part.name}.alpha": (part.given,), f"{part.name}.beta": (part.given,)}
                continue
            first, second = (part.taken, part.given) if part.kind is Kind.RISE else (part.given, part.taken)
            found |= {f"{part.name}.weight_g": (first, 1, 1), f"{part.name}.weight_v": (first, second, part.kernel)}
            if part.bias:
                found[f"{part.name}.bias"] = (part.given,)
        return found

    def numbers(self) -> int:
        """Folded weights and biases that are in memory while the stage is held."""
        total = 0
        for part in self.parts():
            if part.kind is Kind.SNAKE:
                total += 2 * part.given
            else:
                total += part.taken * part.given * part.kernel + part.bias * part.given
        return total - (2 * self.taken if self.kind is Kind.UNIT else 0)  # the shared snake is held once

    def length(self, before: int) -> int:
        """How many samples come out of so many."""
        if self.kind is Kind.CONV:
            return (before + 2 * self.padding - self.dilation * (self.kernel - 1) - 1) // self.stride + 1
        return before * self.stride if self.kind is Kind.RISE else before

    def needs(self, first: int, last: int) -> tuple[int, int]:
        """The input samples that the output samples ``first`` to ``last`` depend on, both ends included."""
        if self.kind is Kind.RISE:
            return -((self.kernel - 1 - self.padding - first) // self.stride), (last + self.padding) // self.stride
        reach = self.dilation * (self.kernel - 1)
        return first * self.stride - self.padding, last * self.stride - self.padding + reach


@dataclass(frozen=True)
class Group:
    """Stages that are held together. ``before`` and ``after`` are samples per latent in front and behind.

    ``margin`` is how many more latents a piece needs at each inner edge, so
    that the cut changes nothing.
    """

    stages: tuple[Stage, ...]
    before: int
    after: int
    margin: int

    def length(self, before: int) -> int:
        for stage in self.stages:
            before = stage.length(before)
        return before


def units(name: str, first: int, size: int, sizes: SoundSizes) -> list[Stage]:
    """The residual units of one block, numbered from ``first``."""
    return [Stage(Kind.UNIT, f"{name}.layers.{first + at}", size, size, sizes.kernel, 1, dilation,
                  dilation * (sizes.kernel // 2)) for at, dilation in enumerate(sizes.dilations)]


def encoder_block(name: str, taken: int, given: int, stride: int, sizes: SoundSizes) -> list[Stage]:
    """Residual units first, the strided convolution last."""
    after = len(sizes.dilations)
    return [*units(name, 0, taken, sizes), Stage(Kind.SNAKE, f"{name}.layers.{after}", taken, taken),
            Stage(Kind.CONV, f"{name}.layers.{after + 1}", taken, given, 2 * stride, stride, 1, stride // 2)]


def decoder_block(name: str, taken: int, given: int, stride: int, sizes: SoundSizes) -> list[Stage]:
    """The transposed convolution first, residual units last."""
    return [Stage(Kind.SNAKE, f"{name}.layers.0", taken, taken),
            Stage(Kind.RISE, f"{name}.layers.1", taken, given, 2 * stride, stride, 1, stride // 2),
            *units(name, 2, given, sizes)]


def encoder_stages(sizes: SoundSizes) -> list[Stage]:
    wave, blocks = sizes.wave, len(sizes.strides)
    found = [Stage(Kind.CONV, "encoder.layers.0", sizes.sides, wave[0], sizes.kernel, padding=sizes.kernel // 2)]
    for at, stride in enumerate(sizes.strides):
        found += encoder_block(f"encoder.layers.{at + 1}", wave[at], wave[at + 1], stride, sizes)
    return [*found, Stage(Kind.SNAKE, f"encoder.layers.{blocks + 1}", wave[-1], wave[-1]),
            Stage(Kind.CONV, f"encoder.layers.{blocks + 2}", wave[-1], 2 * sizes.latent, sizes.last_kernel,
                  padding=sizes.last_kernel // 2)]


def decoder_stages(sizes: SoundSizes) -> list[Stage]:
    wave, blocks = sizes.wave[::-1], len(sizes.strides)
    found = [Stage(Kind.CONV, "decoder.layers.0", sizes.latent, wave[0], sizes.kernel, padding=sizes.kernel // 2)]
    for at, stride in enumerate(sizes.strides[::-1]):
        found += decoder_block(f"decoder.layers.{at + 1}", wave[at], wave[at + 1], stride, sizes)
    return [*found, Stage(Kind.SNAKE, f"decoder.layers.{blocks + 1}", wave[-1], wave[-1]),
            Stage(Kind.CONV, f"decoder.layers.{blocks + 2}", wave[-1], sizes.sides, sizes.kernel,
                  padding=sizes.kernel // 2, bias=False)]


def reach(stages: Sequence[Stage], before: int, after: int) -> tuple[int, int]:
    """Input samples in front of and behind its own that the samples of one latent depend on."""
    first, last = 0, after - 1
    for stage in reversed(stages):
        first, last = stage.needs(first, last)
    return -first, last - (before - 1)


def grouped(stages: Iterable[Stage], before: int, held: int) -> list[Group]:
    """Put stages together, front to back, while their weights stay within ``held`` numbers.

    A stage above that stands alone. The split decides the memory and never
    the result.
    """
    runs: list[list[Stage]] = []
    room = -1
    for stage in stages:
        room -= stage.numbers()
        if room < 0:
            runs.append([])
            room = held - stage.numbers()
        runs[-1].append(stage)
    groups = []
    for run in runs:
        after = before
        for stage in run:
            after = after * stage.stride if stage.kind is Kind.RISE else after // stage.stride
        margin = max(0, *(-(-samples // before) for samples in reach(run, before, after)))
        groups.append(Group(tuple(run), before, after, margin))
        before = after
    return groups


def encoder_groups(sizes: SoundSizes, held: int) -> list[Group]:
    return grouped(encoder_stages(sizes), sizes.hop, held)


def decoder_groups(sizes: SoundSizes, held: int) -> list[Group]:
    return grouped(decoder_stages(sizes), 1, held)


def transformer_shapes(sizes: SoundSizes) -> dict[str, Shape]:
    """The stored tensors of the transformer layers, those with fixed values included."""
    size = sizes.latent
    found: dict[str, Shape] = {"transformers.rotary_pos_emb.inv_freq": (sizes.head // 2,)}
    for at in range(sizes.depth):
        name = f"transformers.layers.{at}"
        found |= {
            f"{name}.pre_norm.gamma": (size,), f"{name}.pre_norm.beta": (size,),
            f"{name}.self_attn.to_qkv.weight": (3 * size, size), f"{name}.self_attn.to_out.weight": (size, size),
            f"{name}.ff_norm.gamma": (size,), f"{name}.ff_norm.beta": (size,),
            f"{name}.ff.ff.0.proj.weight": (2 * sizes.inner, size), f"{name}.ff.ff.0.proj.bias": (2 * sizes.inner,),
            f"{name}.ff.ff.2.weight": (size, sizes.inner), f"{name}.ff.ff.2.bias": (size,),
        }
    return found


def stored_shapes(sizes: SoundSizes) -> dict[str, Shape]:
    """Every name of a whole weight file with its shape."""
    found = transformer_shapes(sizes)
    for stage in (*encoder_stages(sizes), *decoder_stages(sizes)):
        found |= stage.shapes()
    return found
