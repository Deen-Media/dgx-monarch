"""Driver-side nodes for per-render ComfyUI model-sampling patches."""
from __future__ import annotations

from ..constants import MODEL_TYPE, NODE_CATEGORY
from .common import ModelSpec
from .model_patch_preflight import refuse_shift_after_skip


class DGXMonarchModelSamplingSD3:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL_TYPE,),
                "shift": (
                    "FLOAT",
                    {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.01},
                ),
            },
        }

    RETURN_TYPES = (MODEL_TYPE,)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = NODE_CATEGORY

    def patch(self, model: ModelSpec, shift: float):
        refuse_shift_after_skip(model)
        return (model.with_model_sampling({"kind": "sd3", "shift": shift}),)


class DGXMonarchModelSamplingMiniMaxH3:
    """Stock ModelSamplingMiniMaxH3's two widgets, applied on every Worker.

    The names, order, defaults and ranges are stock's (``MiniMaxH3SigmaShift``,
    comfy_extras/nodes_minimax_h3.py), so a graph advisor swap keeps both
    values. Each Worker applies ComfyUI's own node to its render clone
    (actor/model_sampling_render.py). Like stock, a later sampling node
    replaces an earlier one. The schema stays literal for the Studio inventory;
    tests/test_h3_sigma_shift.py holds it to h3_sigma_shift.py's constants, and
    the comfy test to stock's.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL_TYPE,),
                "shift_video": ("FLOAT", {"default": 12.0, "min": 0.01, "max": 100.0, "step": 0.01}),
                "shift_audio": ("FLOAT", {"default": 3.0, "min": 0.01, "max": 100.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = (MODEL_TYPE,)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Sets the MiniMax H3 video and audio flow shifts on every Worker, as ComfyUI's "
        "ModelSamplingMiniMaxH3 node does. p-h3-image needs 1.0 and 1.0. It refuses on a "
        "checkpoint that is not MiniMax H3 (docs/TROUBLESHOOTING.md #144)."
    )

    def patch(self, model: ModelSpec, shift_video: float, shift_audio: float):
        refuse_shift_after_skip(model, "ModelSamplingMiniMaxH3 (DGX Monarch)")
        return (model.with_model_sampling(
            {"kind": "minimax_h3", "shift_video": shift_video, "shift_audio": shift_audio}),)


class DGXMonarchModelSamplingDiscrete:
    """Stock ModelSamplingDiscrete's two widgets, applied on every Worker.

    The names, order, choices and defaults are stock's, so a graph advisor swap
    keeps both values. Each Worker applies ComfyUI's own node to its render
    clone (actor/model_sampling_render.py). Like stock, a later sampling node
    replaces an earlier one. The schema stays literal for the Studio inventory;
    tests/test_discrete_sampling_comfy.py holds it to stock's.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL_TYPE,),
                "sampling": (["eps", "v_prediction", "lcm", "x0", "img_to_img", "img_to_img_flow"],),
                "zsnr": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = (MODEL_TYPE,)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Sets the prediction type on every Worker, as ComfyUI's ModelSamplingDiscrete node "
        "does. CogVideoX needs v_prediction with zsnr on. The defaults here are ComfyUI's, eps with "
        "zsnr off. With eps that model would render noise under an ordinary sampler, as it would without "
        "the node, so both refuse before the first step. With zsnr off its video comes out worse "
        "(docs/TROUBLESHOOTING.md #160)."
    )

    def patch(self, model: ModelSpec, sampling: str, zsnr: bool):
        refuse_shift_after_skip(model, "Model Sampling Discrete (DGX Monarch)")
        return (model.with_model_sampling({"kind": "discrete", "sampling": sampling, "zsnr": zsnr}),)


class DGXMonarchModelSamplingAuraFlow:
    """Stock ModelSamplingAuraFlow's two widgets, applied on every Worker.

    The names, order, choices, range and defaults are stock's, so a graph
    advisor swap keeps both values. Each Worker applies ComfyUI's own node to
    its render clone (actor/model_sampling_render.py). Like stock, a later
    sampling node replaces an earlier one, and no model is refused. The schema
    stays literal for the Studio inventory; tests/test_aura_flow_sampling_comfy.py
    holds it to stock's.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL_TYPE,),
                "shift": ("FLOAT", {"default": 1.73, "min": 0.0, "max": 100.0, "step": 0.01}),
            },
            "optional": {
                "sampling": (["flow", "img_to_img_velocity"], {"default": "flow", "advanced": True}),
            },
        }

    RETURN_TYPES = (MODEL_TYPE,)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Sets the flow shift on every Worker at multiplier 1.0, as ComfyUI's "
        "ModelSamplingAuraFlow node does. It fits the families that sample at that "
        "multiplier, such as Chroma and Qwen-Image. Wan and Kandinsky 5 take Model "
        "Sampling SD3 (DGX Monarch)."
    )

    def patch(self, model: ModelSpec, shift: float, sampling: str = "flow"):
        refuse_shift_after_skip(model, "Model Sampling AuraFlow (DGX Monarch)")
        return (model.with_model_sampling({"kind": "aura_flow", "shift": shift, "sampling": sampling}),)
