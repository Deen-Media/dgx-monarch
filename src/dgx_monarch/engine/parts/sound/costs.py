"""What a pass of the sound coder costs: bytes at the worst moment, and multiplications, as formulas. No torch here.

The bytes are those of the part's own tensors, all in FP32: the sound or latent
that the caller holds, one group's weights, and the waves in work. What the
source of the weights needs to read a tensor comes on top.

A kernel's own scratch space is not part of ``peak_bytes``. On a CPU it is the
larger share, so ``cpu_peak_bytes`` adds it: torch writes the input of a dilated
convolution and the result of a transposed one out once for each place of the
kernel, and copies waves and weights into another order for the others. These
three rules were measured with torch 2.15 on an ARM CPU. No graphics card was measured.
The process also keeps memory that it has freed: for 30 seconds of sound in pieces
of 64 latents it grew by up to 1.42 times ``cpu_peak_bytes``. Plan a CPU run with that margin.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ...rows import spans
from .sizes import Group, Kind, SoundSizes, Stage, decoder_groups, encoder_groups

WIDE = 4  # bytes of an FP32 number


@dataclass(frozen=True)
class SoundCost:
    """``read_bytes`` is what the source gives in one pass if it gives FP32."""

    peak_bytes: int
    cpu_peak_bytes: int
    multiplications: int
    read_bytes: int


def decode_cost(sizes: SoundSizes, latents: int, held: int, piece: int) -> SoundCost:
    """Decoding ``latents`` rows of one clip."""
    size, inner = sizes.latent, sizes.inner
    matrices = 4 * size * size + 3 * size * inner  # of one transformer layer
    heads = size // sizes.head
    rows = latents * size
    # The worst moment of a layer: the turned queries, keys and values beside the scores and their softmax.
    table = WIDE * (12 * rows + 2 * heads * latents * latents + matrices)
    wave = _wave_cost(decoder_groups(sizes, held), size, latents, piece)
    return SoundCost(
        WIDE * rows + max(table, wave.peak_bytes), WIDE * rows + max(table, wave.cpu_peak_bytes),
        wave.multiplications + sizes.depth * (latents * matrices + 2 * latents * latents * size),
        wave.read_bytes + WIDE * sizes.depth * (matrices + 3 * size + 2 * inner))


def encode_cost(sizes: SoundSizes, samples: int, held: int, piece: int) -> SoundCost:
    """Encoding ``samples`` samples per side of one sound. The caller's sound is the input of the first group."""
    return _wave_cost(encoder_groups(sizes, held), sizes.sides, samples, piece)


def _wave_cost(groups: Sequence[Group], values: int, length: int, piece: int) -> SoundCost:
    peak = cpu_peak = work = read = 0
    given = WIDE * values * length  # the caller keeps it to the end
    for at, group in enumerate(groups):
        loading, held = _weight_bytes(group)
        before = WIDE * group.stages[0].taken * length
        after_length = group.length(length)
        after = WIDE * group.stages[-1].given * after_length
        latents = length // group.before
        moment = cpu_moment = 0
        for first, stop in spans(latents, piece):
            start = max(0, first - group.margin)
            end = length if stop == latents else min(length, (stop + group.margin) * group.before)
            plain, scratched, steps = _piece_cost(group.stages, end - start * group.before)
            moment, cpu_moment, work = max(moment, plain), max(cpu_moment, scratched), work + steps
        whole = after if latents > piece else 0
        base = before if at == 0 else given + before
        peak = max(peak, base + loading, base + held + whole + moment)
        cpu_peak = max(cpu_peak, base + loading, base + held + whole + cpu_moment)
        read += sum(_read_numbers(stage) for stage in group.stages)
        length = after_length
    return SoundCost(peak, cpu_peak, work, WIDE * read)


def _read_numbers(stage: Stage) -> int:
    """What the source gives for a stage: the folded numbers, and one gain for each index of the first axis."""
    gains = sum(part.taken if part.kind is Kind.RISE else part.given
                for part in stage.parts() if part.kind is not Kind.SNAKE)
    return stage.numbers() + gains


def _weight_bytes(group: Group) -> tuple[int, int]:
    """Bytes at the worst moment of loading, when a stored direction lies beside its folded weight, and bytes held."""
    worst = held = 0
    for stage in group.stages:
        for part in stage.parts():
            stored = part.taken * part.given * part.kernel if part.kind is not Kind.SNAKE else part.given
            worst = max(worst, held + WIDE * (part.numbers() + stored))
            held += WIDE * part.numbers()
    return worst, held


def _cpu_scratch(part: Stage, length: int) -> int:
    """What torch's CPU kernel takes for one convolution beside its input, weight and result."""
    taken, given = part.taken * length, part.given * part.length(length)
    if part.kind is Kind.RISE:
        return WIDE * (taken + part.kernel * part.given * length)
    if part.kind is Kind.CONV and part.dilation > 1:
        return WIDE * (taken + part.kernel * part.taken * part.length(length))
    return WIDE * (taken + given + part.taken * part.given * part.kernel) if part.kind is Kind.CONV else 0


def _piece_cost(stages: Sequence[Stage], length: int) -> tuple[int, int, int]:
    """One piece: bytes at its worst moment without and with the CPU's scratch space, and multiplications.

    The whole input that the piece is cut from is not counted here.
    """
    peak = cpu_peak = work = own = 0
    for stage in stages:
        after = stage.length(length)
        out = WIDE * stage.given * after
        # A residual unit holds its input and two waves of the same size; the other stages their input and their result.
        moment = own + (2 * out if stage.kind is Kind.UNIT else out)
        peak = max(peak, moment)
        cpu_peak = max(cpu_peak, moment + max(_cpu_scratch(part, length) for part in stage.parts()))
        for part in stage.parts():
            if part.kind is Kind.SNAKE:
                work += 3 * part.given * after
            else:
                work += part.taken * part.given * part.kernel * (length if part.kind is Kind.RISE else after)
        length, own = after, out
    return peak, cpu_peak, work
