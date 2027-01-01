"""Sizes of the two halves, read from the published configuration. No torch here."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

LINEAR, FULL = "linear_attention", "full_attention"


@dataclass(frozen=True)
class TextSizes:
    """The text half."""

    width: int
    inner: int
    kinds: tuple[str, ...]  # LINEAR or FULL for each layer
    query_heads: int
    key_heads: int
    head_width: int
    turned: int  # how many numbers of a head the positions turn
    base: float
    sections: tuple[int, int, int]  # speeds for time, height and width
    linear_key_heads: int
    linear_value_heads: int
    linear_key_width: int
    linear_value_width: int
    kernel: int
    eps: float

    def __post_init__(self) -> None:
        if set(self.kinds) - {LINEAR, FULL}:
            raise ValueError(f"unknown kinds of layer: {sorted(set(self.kinds) - {LINEAR, FULL})}")
        if self.query_heads % self.key_heads or self.linear_value_heads % self.linear_key_heads:
            raise ValueError("the key heads must divide the heads that use them")
        if self.turned % 2 or self.turned > self.head_width or sum(self.sections) != self.turned // 2:
            raise ValueError(f"{self.sections} speeds do not turn {self.turned} numbers of {self.head_width}")

    @property
    def asked_width(self) -> int:
        """Query, key and value of linear attention side by side."""
        return 2 * self.linear_key_heads * self.linear_key_width + self.linear_out

    @property
    def linear_out(self) -> int:
        return self.linear_value_heads * self.linear_value_width

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> TextSizes:
        """Read ``config.json``. Settings that the part has no code for are refused."""
        text = config["text_config"]
        rotary = text["rope_parameters"]
        _only(text, {"attention_bias": False, "attn_output_gate": True, "hidden_act": "silu", "mlp_only_layers": []})
        _only(rotary, {"rope_type": "default", "mrope_interleaved": True})
        time, height, width = rotary["mrope_section"]
        return cls(
            width=text["hidden_size"], inner=text["intermediate_size"], kinds=tuple(text["layer_types"]),
            query_heads=text["num_attention_heads"], key_heads=text["num_key_value_heads"],
            head_width=text["head_dim"], turned=int(text["head_dim"] * rotary["partial_rotary_factor"]),
            base=float(rotary["rope_theta"]), sections=(time, height, width),
            linear_key_heads=text["linear_num_key_heads"], linear_value_heads=text["linear_num_value_heads"],
            linear_key_width=text["linear_key_head_dim"], linear_value_width=text["linear_value_head_dim"],
            kernel=text["linear_conv_kernel_dim"], eps=text["rms_norm_eps"])


@dataclass(frozen=True)
class VisionSizes:
    """The vision half. ``base`` and ``eps`` are not in the configuration file."""

    width: int
    inner: int
    blocks: int
    heads: int
    table_side: int  # the learned places are a square of this many rows and columns
    colours: int
    patch: int
    frames: int  # source frames in one time step
    merge: int
    out: int
    base: float
    eps: float

    @property
    def patch_numbers(self) -> int:
        return self.colours * self.frames * self.patch**2

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, base: float, eps: float) -> VisionSizes:
        vision = config["vision_config"]
        _only(vision, {"hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": []})
        side = round(vision["num_position_embeddings"] ** 0.5)
        if side**2 != vision["num_position_embeddings"]:
            raise ValueError(f"{vision['num_position_embeddings']} learned places are no square")
        return cls(
            width=vision["hidden_size"], inner=vision["intermediate_size"], blocks=vision["depth"],
            heads=vision["num_heads"], table_side=side, colours=vision["in_channels"], patch=vision["patch_size"],
            frames=vision["temporal_patch_size"], merge=vision["spatial_merge_size"],
            out=vision["out_hidden_size"], base=base, eps=eps)


@dataclass(frozen=True)
class PictureRule:
    """How a picture or a clip is brought to size."""

    patch: int
    merge: int
    frames: int
    least_area: int
    most_area: int
    longest_shape: int  # long side over short side
    mean: tuple[float, ...]
    spread: tuple[float, ...]

    @property
    def grain(self) -> int:
        return self.patch * self.merge

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, longest_shape: int) -> PictureRule:
        """Read ``preprocessor_config.json`` or ``video_preprocessor_config.json``."""
        return cls(
            patch=config["patch_size"], merge=config["merge_size"], frames=config["temporal_patch_size"],
            least_area=config["size"]["shortest_edge"], most_area=config["size"]["longest_edge"],
            longest_shape=longest_shape, mean=tuple(config["image_mean"]), spread=tuple(config["image_std"]))


@dataclass(frozen=True)
class FrameRule:
    """Which frames of a clip are looked at."""

    per_second: float
    fewest: int
    most: int


@dataclass(frozen=True)
class VisionMarks:
    """Ids of the marks around and in place of pictures."""

    picture: int
    video: int
    start: int
    end: int

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> VisionMarks:
        return cls(picture=config["image_token_id"], video=config["video_token_id"],
                   start=config["vision_start_token_id"], end=config["vision_end_token_id"])


def _only(settings: Mapping[str, Any], known: Mapping[str, Any]) -> None:
    for name, value in known.items():
        if settings.get(name, value) != value:
            raise ValueError(f"{name} is {settings[name]!r}; this part only knows {value!r}")
