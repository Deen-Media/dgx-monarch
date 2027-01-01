"""Sizes of both coders and the statistics of the latent. No torch here."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Any


@dataclass(frozen=True)
class Statistics:
    """Mean and deviation of each latent channel."""

    means: tuple[float, ...]
    deviations: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.means) != len(self.deviations) or min(self.deviations) <= 0:
            raise ValueError("each channel needs one mean and one deviation above 0")


@dataclass(frozen=True)
class CoderSizes:
    """The coder that looks back in time. Stage ``i`` of the encoder is ``encoder_base * multiples[i]`` wide."""

    colours: int
    latent: int
    patch: int
    encoder_base: int
    decoder_base: int
    multiples: tuple[int, ...]
    blocks: int  # residual blocks in a stage of the encoder; the decoder has one more
    halves_time: tuple[bool, ...]  # for each stage but the last; each of them halves height and width too
    floor: float  # the smallest length that the norm divides by

    def __post_init__(self) -> None:
        if len(self.halves_time) != len(self.multiples) - 1:
            raise ValueError("every stage but the last needs to know whether it halves time")
        for (before, after), time in zip(pairwise((1, *self.multiples)), (*self.halves_time, False), strict=True):
            if after != before * (2 if time else 1):
                raise ValueError("a stage of the encoder gets twice as wide where it halves time, and nowhere else")

    @property
    def grain(self) -> int:
        """Pixels along one side of a latent cell."""
        return self.patch * 2 ** len(self.halves_time)

    @property
    def frames_a_slice(self) -> int:
        """Frames in every latent slice but the first, which has one."""
        return 2 ** sum(self.halves_time)

    @property
    def patched(self) -> int:
        return self.colours * self.patch**2


@dataclass(frozen=True)
class WindowSizes:
    """The decoder that works in windows. The tuples go from the latent to the pixels."""

    colours: int
    latent: int
    patch: int
    middle_blocks: int
    widths: tuple[int, ...]
    blocks: tuple[int, ...]
    doubles_time: tuple[bool, ...]
    doubles_space: tuple[bool, ...]
    window: int  # slices that a window gives to the clip
    eps: float  # in every norm of a main path
    side_eps: float  # in the norm of a side path that changes the width

    def __post_init__(self) -> None:
        if not len(self.widths) == len(self.blocks) == len(self.doubles_time) == len(self.doubles_space):
            raise ValueError("every stage needs a width, a number of blocks and two choices")
        if any(time and not space for time, space in zip(self.doubles_time, self.doubles_space, strict=True)):
            raise ValueError("no stage doubles time alone")

    @property
    def grain(self) -> int:
        return self.patch * 2 ** sum(self.doubles_space)

    @property
    def frames_a_slice(self) -> int:
        return 2 ** sum(self.doubles_time)

    @property
    def patched(self) -> int:
        return self.colours * self.patch**2

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, eps: float) -> WindowSizes:
        """Read the published ``config.json``. Settings that the part has no code for are refused."""
        for name, known in {"decoder_causal": False, "patch_size_t": 1, "patch_size": 2, "use_unpatchify": True}.items():
            if config[name] != known:
                raise ValueError(f"{name} is {config[name]!r}; this part only knows {known!r}")
        if any(config["decoder_is_dw_conv"]):
            raise ValueError("this part has no code for convolutions that keep the channels apart")
        if config["first_chunk_size"] != config["step_size"]:
            raise ValueError("this part only knows windows whose first size and step are equal")
        # The file lists the stages from the pixels to the latent, and the middle as the last entry of the blocks.
        *stages, middle = config["decoder_layers_per_block"]
        both = tuple(map(bool, reversed(config["decoder_spatio_temporal_scaling"])))
        alone = tuple(map(bool, reversed(config["decoder_spatio_only"])))
        found = cls(
            colours=config["out_channels"], latent=config["latent_channels"], patch=config["patch_size"],
            middle_blocks=middle, widths=tuple(reversed(config["decoder_block_out_channels"])),
            blocks=tuple(reversed(stages)), doubles_space=both,
            doubles_time=tuple(time and not space for time, space in zip(both, alone, strict=True)),
            window=config["step_size"], eps=eps, side_eps=config["resnet_norm_eps"])
        if (found.grain, found.frames_a_slice) != (
                config["spatial_compression_ratio"], config["temporal_compression_ratio"]):
            raise ValueError("the stages do not give the published size of a cell")
        return found
