"""Guider nodes: build guider spec dicts consumed by DGXMonarchSamplerCustom.

Guider objects hold model references, so the driver never builds real comfy
guiders. The workers materialize them from these specs against their
resident models (actor/sampling.build_guider).

DGXMonarchDualModelGuider is the Ideogram4 asymmetric-CFG guider: the positive
pass runs the conditional model, the negative pass runs a separate
unconditional model (with no text conditioning when no negative is wired).
With no second model wired it is a plain CFG guider on one model.
"""
from __future__ import annotations

from ..cfg_pair import text_rows_differ, text_rows_equal
from ..constants import GUIDER_TYPE, MODEL_TYPE, NODE_CATEGORY
from . import cfg_pair_notice, gate_quarantine_scope
from .common import MeshSpec, ModelSpec, conditioning_for_wire
from .consent_projection import ProjectionState
from .consent_rescue import QUARANTINE_LEVER
from .reference_preflight import sequence_split_refused
from .render_preflight import (
    CFG_PAIR_DIFFERS_METADATA_KEY,
    CFG_PAIR_SEQUENCE_REFUSED_METADATA_KEY,
    krea2_ref_preflight_summary,
)


class DGXMonarchBasicGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL_TYPE,),
                "conditioning": ("CONDITIONING",),
            },
        }

    RETURN_TYPES = (GUIDER_TYPE,)
    RETURN_NAMES = ("guider",)
    FUNCTION = "get_guider"
    CATEGORY = NODE_CATEGORY

    def get_guider(self, model: ModelSpec, conditioning):
        spec = {"kind": "basic", "positive": conditioning_for_wire(conditioning)}
        ref_summary = krea2_ref_preflight_summary(conditioning, None)
        return ({"model": model, "spec": spec, "cfg": 1.0, "uncond_model": None,
                 "_dgxm_krea2_ref_preflight": ref_summary},)


class DGXMonarchCFGGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL_TYPE,),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            },
        }

    RETURN_TYPES = (GUIDER_TYPE,)
    RETURN_NAMES = ("guider",)
    FUNCTION = "get_guider"
    CATEGORY = NODE_CATEGORY

    def get_guider(self, model: ModelSpec, positive, negative, cfg):
        spec = {
            "kind": "cfg",
            "positive": conditioning_for_wire(positive),
            "negative": conditioning_for_wire(negative),
            "cfg": float(cfg),
        }
        ref_summary = krea2_ref_preflight_summary(positive, negative)
        return ({"model": model, "spec": spec, "cfg": float(cfg), "uncond_model": None,
                 "_dgxm_krea2_ref_preflight": ref_summary,
                 CFG_PAIR_DIFFERS_METADATA_KEY: text_rows_differ(positive, negative),
                 CFG_PAIR_SEQUENCE_REFUSED_METADATA_KEY: sequence_split_refused(
                     model, positive, negative),
                 cfg_pair_notice.REQUEST_KEY: text_rows_equal(positive, negative)},)


def _worker_policy(mesh: MeshSpec) -> tuple[dict, dict]:
    """Read the Init request without spending a loader's temporary projection."""
    args = mesh.worker_args.copy()
    state = getattr(mesh, "_projection_state", None)
    if (isinstance(state, ProjectionState) and state.policy is mesh.worker_args
            and state.checkpoint and args.get(QUARANTINE_LEVER) is True):
        if state.present:
            args[QUARANTINE_LEVER] = state.previous
        else:
            del args[QUARANTINE_LEVER]

    # A quarantine keeps the original values after taking over a projection.
    # Compare its scope too, so a peer cannot lose a restriction at dispatch.
    restrictions = {}
    record = gate_quarantine_scope._record_for(mesh.worker_args)
    if record is not None:
        for lever, requested in record["requested"].items():
            if args.get(lever) is False:
                restrictions[lever] = (record.get("combination"), requested)
    return args, restrictions


def _same_init(main: MeshSpec, peer: MeshSpec) -> bool:
    # Cached outputs can share a retired handle that the render will heal.
    # Matching config alone cannot prove where a different handle will attach.
    if main.handle is None or main.handle is not peer.handle:
        return False
    if main is peer:
        return True
    if (main.topology_preset != peer.topology_preset or main.attention != peer.attention
            or main.sync_ulysses != peer.sync_ulysses or main.pipeline_depth != peer.pipeline_depth
            or main.auto_gate != peer.auto_gate):
        return False
    with gate_quarantine_scope._LOCK:
        left = _worker_policy(main)
        right = _worker_policy(peer)
    return left == right


class DGXMonarchDualModelGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL_TYPE, {"tooltip": "Conditional model; it runs the positive pass."}),
                "positive": ("CONDITIONING",),
                "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            },
            "optional": {
                "model_negative": (MODEL_TYPE, {"tooltip": "Unconditional model from the Uncond loader. "
                                                "Leave it unconnected for plain CFG on one model."}),
                "negative": ("CONDITIONING", {"tooltip": "Leave unconnected if the negative pass is skipped "
                                                 "or the model can run without text. For an active negative "
                                                 "pass on MiniMax H3 or MiniMax-H3-Image, connect encoded "
                                                 "text even for an empty prompt."}),
            },
        }

    RETURN_TYPES = (GUIDER_TYPE,)
    RETURN_NAMES = ("guider",)
    FUNCTION = "get_guider"
    CATEGORY = NODE_CATEGORY

    def get_guider(self, model: ModelSpec, positive, cfg, model_negative: ModelSpec | None = None,
                   negative=None):
        if model_negative is not None and getattr(model_negative, "slot", None) != "uncond":
            raise ValueError(
                "model_negative must come from the DGX Monarch UNCOND loader "
                "(DGXMonarchUncondUNETLoader): the workers keep it in the second model slot. "
                "Wiring the regular loader here would evict the conditional model instead."
            )
        if model_negative is not None:
            if getattr(model, "slot", None) != "cond":
                raise ValueError("Connect the regular UNET loader to model for the conditional pass.")
            if not _same_init(model.mesh, model_negative.mesh):
                raise ValueError(
                    "Both models need the same mesh and Init policy. "
                    "Connect both loaders to the same DGX Monarch Init."
                )
        ref_summary = krea2_ref_preflight_summary(positive, negative)
        if model_negative is None:
            spec = {
                "kind": "cfg",
                "positive": conditioning_for_wire(positive),
                "negative": conditioning_for_wire(negative) if negative is not None else [[None, {}]],
                "cfg": float(cfg),
            }
            return ({"model": model, "spec": spec, "cfg": float(cfg), "uncond_model": None,
                     "_dgxm_krea2_ref_preflight": ref_summary,
                     CFG_PAIR_DIFFERS_METADATA_KEY: text_rows_differ(positive, negative),
                     CFG_PAIR_SEQUENCE_REFUSED_METADATA_KEY: sequence_split_refused(
                         model, positive, negative),
                     cfg_pair_notice.REQUEST_KEY: (negative is not None
                                                   and text_rows_equal(positive, negative))},)

        spec = {
            "kind": "dual_model",
            "positive": conditioning_for_wire(positive),
            "negative": conditioning_for_wire(negative) if negative is not None else None,
            "cfg": float(cfg),
        }
        return ({
            "model": model,
            "spec": spec,
            "cfg": float(cfg),
            "uncond_model": model_negative.request_dict(),
            "_dgxm_krea2_ref_preflight": ref_summary,
        },)
