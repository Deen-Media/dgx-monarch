"""Pure validation for per-render model-sampling overrides.

Four kinds travel on the wire. ``sd3`` is ComfyUI's ModelSamplingSD3 shift, and
``aura_flow`` its ModelSamplingAuraFlow node, the same shift at multiplier 1.0.
``minimax_h3`` is ComfyUI's ModelSamplingMiniMaxH3 node (``MiniMaxH3SigmaShift``),
which sets the video and audio flow shifts together; p-h3-image needs it at 1.0
and 1.0 (h3_sigma_shift.py). ``discrete`` is ComfyUI's ModelSamplingDiscrete
node; CogVideoX needs it at v_prediction with zsnr on
(nodes/cogvideo_sampling.py). Each kind has an exact key set, so the
protocol stays fail-closed as new kinds arrive, and an ``sd3`` wire value is the
same two keys it has always been.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Literal, TypedDict

SD3: Literal["sd3"] = "sd3"
MINIMAX_H3: Literal["minimax_h3"] = "minimax_h3"
DISCRETE: Literal["discrete"] = "discrete"
AURA_FLOW: Literal["aura_flow"] = "aura_flow"
# ComfyUI's ModelSamplingAuraFlow choices, in its order.
AURA_FLOW_SAMPLINGS = ("flow", "img_to_img_velocity")
# ComfyUI's MiniMaxH3SigmaShift bounds both widgets to 0.01..100.
H3_SHIFT_MIN = 0.01
H3_SHIFT_MAX = 100.0
# ComfyUI's ModelSamplingDiscrete choices, in its order.
DISCRETE_SAMPLINGS = ("eps", "v_prediction", "lcm", "x0", "img_to_img", "img_to_img_flow")


class ModelSamplingWire(TypedDict):
    kind: Literal["sd3"]
    shift: float


class H3ModelSamplingWire(TypedDict):
    kind: Literal["minimax_h3"]
    shift_video: float
    shift_audio: float


class DiscreteModelSamplingWire(TypedDict):
    kind: Literal["discrete"]
    sampling: str
    zsnr: bool


class AuraFlowModelSamplingWire(TypedDict):
    kind: Literal["aura_flow"]
    shift: float
    sampling: str


AnyModelSamplingWire = (ModelSamplingWire | H3ModelSamplingWire | DiscreteModelSamplingWire
                        | AuraFlowModelSamplingWire)


@dataclass(frozen=True)
class ModelSamplingSpec:
    """Canonical immutable graph-side representation of a sampling patch.

    For ``minimax_h3``, ``shift`` is the video shift and ``shift_audio`` the
    audio shift; ``sd3`` leaves ``shift_audio`` unset. ``discrete`` has no shift
    and holds the stock node's ``sampling`` and ``zsnr``. ``aura_flow`` holds a
    shift and its own ``sampling``. A field a kind does not name stays unset.
    """

    kind: Literal["sd3", "minimax_h3", "discrete", "aura_flow"]
    shift: float = 0.0
    shift_audio: float | None = None
    sampling: str | None = None
    zsnr: bool | None = None

    def to_wire(self) -> AnyModelSamplingWire:
        if self.kind == MINIMAX_H3:
            return {"kind": MINIMAX_H3, "shift_video": self.shift,
                    "shift_audio": float(self.shift_audio or 0.0)}
        if self.kind == DISCRETE:
            return {"kind": DISCRETE, "sampling": self.sampling, "zsnr": self.zsnr}  # type: ignore[typeddict-item]
        if self.kind == AURA_FLOW:
            return {"kind": AURA_FLOW, "shift": self.shift, "sampling": self.sampling}  # type: ignore[typeddict-item]
        return {"kind": self.kind, "shift": self.shift}  # type: ignore[typeddict-item]


def _shift(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"model_sampling {name} must be a finite number in {low:g}..{high:g}")
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"model_sampling {name} must be a finite number in {low:g}..{high:g}")
    return number


def normalize_model_sampling(value: object | None) -> AnyModelSamplingWire | None:
    """Validate and copy a model-sampling wire value.

    The exact-key check keeps the protocol fail-closed as new sampling variants
    arrive. JSON integers become floats; booleans are refused although ``bool``
    subclasses ``int``.
    """
    if value is None:
        return None
    if isinstance(value, ModelSamplingSpec):
        if value.kind == MINIMAX_H3 and value.shift_audio is None:
            raise ValueError("model_sampling minimax_h3 needs shift_audio")
        if value.kind in (SD3, AURA_FLOW) and value.shift_audio is not None:
            raise ValueError(f"model_sampling {value.kind} takes no shift_audio")
        if value.kind == AURA_FLOW and value.zsnr is not None:
            raise ValueError("model_sampling aura_flow takes no zsnr")
        if value.kind not in (DISCRETE, AURA_FLOW) and (value.sampling is not None or value.zsnr is not None):
            raise ValueError(f"model_sampling {value.kind} takes no sampling or zsnr")
        if value.kind == DISCRETE and (value.shift != 0.0 or value.shift_audio is not None):
            raise ValueError("model_sampling discrete takes no shift")
        value = value.to_wire()
    if not isinstance(value, Mapping):
        raise ValueError("model_sampling must be a mapping or null")
    kind = value.get("kind")
    if kind == MINIMAX_H3:
        if set(value) != {"kind", "shift_video", "shift_audio"}:
            raise ValueError("model_sampling minimax_h3 must contain exactly 'kind', "
                             "'shift_video' and 'shift_audio'")
        return {"kind": MINIMAX_H3,
                "shift_video": _shift(value["shift_video"], "shift_video", H3_SHIFT_MIN, H3_SHIFT_MAX),
                "shift_audio": _shift(value["shift_audio"], "shift_audio", H3_SHIFT_MIN, H3_SHIFT_MAX)}
    if kind == DISCRETE:
        if set(value) != {"kind", "sampling", "zsnr"}:
            raise ValueError("model_sampling discrete must contain exactly 'kind', 'sampling' and 'zsnr'")
        sampling, zsnr = value["sampling"], value["zsnr"]
        if not isinstance(sampling, str) or sampling not in DISCRETE_SAMPLINGS:
            raise ValueError(f"model_sampling sampling must be one of {', '.join(DISCRETE_SAMPLINGS)}")
        if not isinstance(zsnr, bool):
            raise ValueError("model_sampling zsnr must be true or false")
        return {"kind": DISCRETE, "sampling": sampling, "zsnr": zsnr}
    if kind == AURA_FLOW:
        if set(value) != {"kind", "shift", "sampling"}:
            raise ValueError("model_sampling aura_flow must contain exactly 'kind', 'shift' and 'sampling'")
        if not isinstance(value["sampling"], str) or value["sampling"] not in AURA_FLOW_SAMPLINGS:
            raise ValueError(f"model_sampling sampling must be one of {', '.join(AURA_FLOW_SAMPLINGS)}")
        return {"kind": AURA_FLOW, "shift": _shift(value["shift"], "shift", 0.0, 100.0),
                "sampling": value["sampling"]}
    if set(value) != {"kind", "shift"}:
        raise ValueError("model_sampling must contain exactly 'kind' and 'shift'")
    if kind != SD3:
        raise ValueError("model_sampling kind must be 'sd3', 'aura_flow', 'minimax_h3' or 'discrete'")
    return {"kind": SD3, "shift": _shift(value["shift"], "shift", 0.0, 100.0)}


def freeze_model_sampling(value: object | None) -> ModelSamplingSpec | None:
    """Return the immutable graph-side form of a validated wire value."""
    normalized = normalize_model_sampling(value)
    if normalized is None:
        return None
    if normalized["kind"] == MINIMAX_H3:
        return ModelSamplingSpec(kind=MINIMAX_H3, shift=normalized["shift_video"],
                                 shift_audio=normalized["shift_audio"])
    if normalized["kind"] == DISCRETE:
        return ModelSamplingSpec(kind=DISCRETE, sampling=normalized["sampling"], zsnr=normalized["zsnr"])
    if normalized["kind"] == AURA_FLOW:
        return ModelSamplingSpec(kind=AURA_FLOW, shift=normalized["shift"], sampling=normalized["sampling"])
    return ModelSamplingSpec(kind=SD3, shift=normalized["shift"])


def sampling_kind(value: object | None) -> str | None:
    """The kind of a spec or wire value, or None; never raises."""
    if isinstance(value, ModelSamplingSpec):
        return value.kind
    if isinstance(value, Mapping):
        kind = value.get("kind")
        return kind if isinstance(kind, str) else None
    return None
