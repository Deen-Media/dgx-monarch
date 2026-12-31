"""Generate ComfyUI workflows from graph specifications.

Public templates go in example_workflows/; sweep fixtures go in
tests/fixtures/workflows/generated/ and do not appear in the template browser.

DGX Monarch widget order comes from INPUT_TYPES. Stock ComfyUI nodes use the
explicit STOCK map. Regenerate and commit the JSON after changing either:

    python tools/gen_templates.py

``--check`` writes nothing and exits 1 if a committed file's text differs from
what the generator would write.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import os
import sys
import textwrap
import types
from collections.abc import Callable, Iterator

# The sibling src, so `python tools/gen_templates.py` runs from any directory
# and a worktree reads its own node definitions. The entry leaves sys.path
# once the package is imported: its submodules resolve through the package's
# own __path__, and a process that imports this file as a library (the sweep
# converter, the tests) keeps the sys.path it had.
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
_ADDED_SRC = _SRC not in sys.path
if _ADDED_SRC:
    sys.path.insert(0, _SRC)
try:
    from dgx_monarch.demo_inputs import shipped as shipped_demo_inputs
    from dgx_monarch.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    from dgx_monarch.nodes.expander_prompt import TROUBLESHOOTING as EXPANDER_ENTRY
    from dgx_monarch.stock_widget_drift import NEWER as NAMED_STOCK
finally:
    if _ADDED_SRC:
        sys.path.remove(_SRC)

# Comfy stubs: INPUT_TYPES reads dropdown lists from comfy. The stubs enter
# sys.modules only inside comfy_stubs(), for one call, never at import. Never
# install them at module level: a stub left in sys.modules made a later
# real-comfy test meet a bare `comfy` with no __path__ and fail to import
# comfy.options (2026-10-05).
fp = types.ModuleType("folder_paths")
fp.get_filename_list = lambda kind: ["stub.safetensors"]
fp.get_output_directory = lambda: "/tmp"
fp.base_path = "/tmp"
comfy = types.ModuleType("comfy")
samplers_mod = types.ModuleType("comfy.samplers")


class _KS:
    SAMPLERS = ["euler"]
    SCHEDULERS = ["simple"]


samplers_mod.KSampler = _KS
comfy.samplers = samplers_mod
STUBS = {"folder_paths": fp, "comfy": comfy, "comfy.samplers": samplers_mod}


@contextlib.contextmanager
def comfy_stubs() -> Iterator[None]:
    """Temporarily install the three ComfyUI stubs and restore previous entries.

    Replace existing entries, including incomplete stubs from other tests, so
    ``comfy.samplers`` remains importable. Remove entries that did not exist on entry.
    """
    before = {name: sys.modules[name] for name in STUBS if name in sys.modules}
    sys.modules.update(STUBS)
    try:
        yield
    finally:
        for name in STUBS:
            sys.modules.pop(name, None)
        sys.modules.update(before)


def _with_comfy_stubs(function: Callable) -> Callable:
    """Run the function under comfy_stubs(); nesting is cheap and exact."""

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        with comfy_stubs():
            return function(*args, **kwargs)

    return wrapped


WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN"}
# The frontend gives a seed its own control widget and stores that control in
# the next positional slot of widgets_values. It attaches one to any INT input
# that asks for it, and, when the input says nothing, to any INT named `seed`
# or `noise_seed` (comfyui_frontend_package 1.48.7,
# src/renderer/extensions/vueNodes/widgets/composables/useIntWidget.ts:
# `inputSpec.control_after_generate ?? ['seed', 'noise_seed'].includes(name)`).
# The combo is created right after its seed widget and LGraphNode.serialize
# walks node.widgets in order, so the shipped value belongs directly after the
# seed. Comfy's own default graph stores it that way:
# `[42, 'fixed', 8, 1, 'res_multistep', 'simple', 1]`. A template that leaves
# the slot out hands the control the next widget's value, which is not a
# control name, so the frontend falls back to `fixed` and a second Queue press
# re-submits the same graph and is served from the execution cache.
CONTROL_WIDGET = "control_after_generate"
CONTROL_VALUE = "randomize"
SEED_WIDGET_NAMES = ("seed", "noise_seed")
# Stock Comfy nodes list widget names in order; connection inputs are excluded.
STOCK = {
    "DualCLIPLoader": ["clip_name1", "clip_name2", "type", "device"],
    "CLIPLoader": ["clip_name", "type", "device"],
    "CLIPTextEncode": ["text"],
    # A multiline string source with no dynamicPrompts flag: the MOSS-Image
    # layout graph keeps its JSON here and wires it to CLIP Text Encode, whose
    # own text box the browser would rewrite on Queue (_moss_template says why).
    "PrimitiveStringMultiline": ["value"],
    # The MiniMax-H3-Image expander chain, as ComfyUI's templates wire it:
    # Replace Text stores ["", "{input text}", ""] with string and replace
    # wired. It marks no input for the browser's dynamic
    # prompt pass, so the marker's braces stay as typed.
    "StringReplace": ["string", "find", "replace"],
    # The empty-caption fallback: Trim Text and Compare Text, whose advanced
    # case_sensitive widget still holds a slot. Neither marks an input for the
    # dynamic prompt pass.
    "StringTrim": ["string", "mode"],
    "StringCompare": ["string_a", "string_b", "mode", "case_sensitive"],
    # Concatenate Text: the WanDancer graph joins its global prompt and the
    # frame-rate phrase this way, as ComfyUI's own WanDancer graph does.
    "StringConcatenate": ["string_a", "string_b", "delimiter"],
    # Extract Text and Replace Text (Regex), the caption read. Their three
    # flag widgets and group_index are advanced and still hold their slots.
    "RegexExtract": ["string", "regex_pattern", "mode", "case_insensitive", "multiline",
                     "dotall", "group_index"],
    "RegexReplace": ["string", "regex_pattern", "replace", "case_insensitive", "multiline",
                     "dotall", "count"],
    # The p-h3-image graph's V3 nodes. Their autogrow image sockets start
    # empty, as BerniniConditioning's do, so none is declared below.
    "PH3ImageConditioning": ["prompt", "width", "height"],
    # MiniMax-H3-Image's V3 node (ComfyUI 0.45.0). Its pictures are an autogrow
    # input: a graph that wires none carries no socket for them, and a wired
    # one is named in AUTOGROW_SOCKETS below.
    "MiniMaxH3ImageConditioning": ["prompt", "width", "height"],
    "TextGenerateV2": ["prompt", "max_length", "sampling_mode", "thinking",
                       "use_default_template", "mtp"],
    "ComfySwitchNode": ["switch"],
    "PreviewAny": [],
    # The Ideogram 4.6 graphs' nodes (ComfyUI 0.48.0). Int is one number that
    # feeds several nodes. Load LoRA (Text Encoder), since ComfyUI 0.40.0, puts
    # its LoRAs on the text model alone, on the driver; the older Load LoRA also
    # asks for a stock MODEL, which this pack's loader does not give. Its rows
    # are a dynamic group (DYNAMIC_GROUPS below). Magic Prompt takes width and
    # height as sockets only.
    "PrimitiveInt": ["value"],
    "LoadLoraTextEncoder": ["loras"],
    "Ideogram46MagicPrompt": ["prompt", "seed", "max_length", "temperature", "top_k", "top_p"],
    "Ideogram46Snapback": ["change_threshold", "blur", "feather", "shade_match"],
    # Set Reference Multi Latent: resolution is a dynamic combo.
    "ReferenceMultiLatent": ["resolution"],
    "TextEncodeMageFlowEdit": ["prompt", "negative_prompt", "width", "height", "batch_size"],
    # The native Qwen Image 2.1 node has two text widgets followed by the
    # reference-image target resolution. `vae` and its autogrowing images are
    # sockets, not widgets; the generator declares all 16 image sockets below
    # so image_10 never changes index when a reader adds more. targets arrived
    # in ComfyUI's main branch of 2026-12-23; every template holds its default,
    # 1, which dgx_monarch/stock_widget_drift.py lets older ComfyUI skip.
    "TextEncodeQwenImage21": ["prompt", "negative_prompt", "resolution", "targets"],
    "QwenImage21Cache": ["device", "dtype"],
    "CLIPVisionLoader": ["clip_name"],
    "CLIPVisionEncode": ["crop"],
    "ConditioningZeroOut": [],
    "FluxGuidance": ["guidance"],
    "PiDConditioning": ["latent_format", "degrade_sigma"],
    "InstructPixToPixConditioning": [],
    "EmptySD3LatentImage": ["width", "height", "batch_size"],
    "EmptyLatentImage": ["width", "height", "batch_size"],
    "EmptyMiniMaxH3LatentAV": ["width", "height", "length"],
    "MiniMaxH3ImageToVideo": ["prompt", "width", "height", "length"],
    "MiniMaxH3AddGuide": ["frame_idx"],
    # A V3 schema node: comfy converts it required-then-optional, so the one
    # optional widget, replacement_mode, lands last rather than beside
    # batch_size where the schema declares it. Cross-checked against comfy's
    # own shipped SCAIL-2 template, which serializes this node as
    # [512, 896, 65, 1, 1, 0, 1, 0, 5, true].
    "WanSCAILToVideo": ["width", "height", "length", "batch_size",
                        "pose_strength", "pose_start", "pose_end",
                        "video_frame_offset", "previous_frame_count",
                        "replacement_mode"],
    "WanImageToVideo": ["width", "height", "length", "batch_size"],
    # Wan-Animate2 is a V3 schema node. Its scalar inputs retain this order
    # when serialized to the legacy UI graph; media and conditioning are sockets.
    "WanAnimate2ToVideo": ["width", "height", "length", "batch_size",
                           "video_frame_offset", "pose_strength",
                           "pose_start_percent", "pose_end_percent",
                           "reference_image_strength"],
    "TrimVideoLatent": ["trim_amount"],
    "WanDancerEncodeAudio": ["video_frames", "audio_inject_scale"],
    "WanDancerVideo": ["width", "height", "length"],
    "WanDancerPadKeyframesList": ["segment_length", "num_segments"],
    "BerniniConditioning": ["width", "height", "length", "batch_size",
                            "ref_max_size"],
    "EmptyHunyuanLatentVideo": ["width", "height", "length", "batch_size"],
    # The Wan 2.2 TI2V latent node: a V3 schema whose optional start_image is a
    # socket, so the widgets are the four integers in schema order.
    "Wan22ImageToVideoLatent": ["width", "height", "length", "batch_size"],
    "EmptyHunyuanVideo15Latent": ["width", "height", "length", "batch_size"],
    "EmptyHunyuanImageLatent": ["width", "height", "batch_size"],
    # noise_augmentation is required, and marked advanced, so the frontend
    # draws it like any other widget.
    "HunyuanRefinerLatent": ["noise_augmentation"],
    "EmptyLTXVLatentVideo": ["width", "height", "length", "batch_size"],
    "EmptyFlux2LatentImage": ["width", "height", "batch_size"],
    "EmptyChromaRadianceLatentImage": ["width", "height", "batch_size"],
    "CLIPTextEncodeKandinsky5": ["clip_l", "qwen25_7b"],
    "LTXVConditioning": ["frame_rate"],
    "LTXVEmptyLatentAudio": ["frames_number", "frame_rate", "batch_size"],
    "LTXVConcatAVLatent": [],
    "LTXVSeparateAVLatent": [],
    "LTXVImgToVideo": ["width", "height", "length", "batch_size", "strength"],
    "LTXVAddGuide": ["frame_idx", "strength"],
    "LTXVCropGuides": [],
    "LTXVLatentUpsampler": [],
    # image_upload puts a second widget after the filename; the official LTX
    # 2.5 templates serialize it as ["<file>.png", "image"].
    "LoadImage": ["image", "upload"],
    "LoadImageMask": ["image", "channel"],
    "JoinImageWithAlpha": [],
    # video_upload puts the same second widget after the filename combo that
    # image_upload puts after LoadImage's: the frontend's Comfy.UploadImage
    # extension appends one required input named `upload` whose stored value is
    # the literal "image" for every media kind.
    "LoadVideo": ["file", "upload"],
    # The audio upload extension appends a player widget and an upload button
    # after the filename, and the official WanDancer template serializes the
    # node as ["<file>.mp3", null, null].
    "LoadAudio": ["audio", "audioUI", "upload"],
    "GetVideoComponents": [],
    "GetImageSize": [],
    "ImageFromBatch": ["batch_index", "length"],
    "ImageScale": ["upscale_method", "width", "height", "crop"],
    "ImageScaleBy": ["upscale_method", "scale_by"],
    "ImageToMask": ["channel"],
    "MaskToImage": [],
    "LatentCutToBatch": ["dim", "slice_size"],
    "VAEEncode": [],
    # The FLUX.3 edit graphs spell ReferenceMultiLatent out in these three
    # stock nodes; _flux3_template says why. resolution_steps is an advanced
    # widget the frontend still serializes.
    "ImageScaleToTotalPixels": ["upscale_method", "megapixels", "resolution_steps"],
    # Resize Image/Mask, a V3 node: resize_type is a dynamic combo whose chosen
    # key reveals the widgets that follow it (DYNAMIC_WIDGETS below), then
    # scale_method. ComfyUI's MiniMax-H3-Image edit template stores
    # ["scale total pixels", 4, "area"] and ["scale to multiple", 32, "area"].
    "ResizeImageMaskNode": ["resize_type", "scale_method"],
    "ReferenceLatent": [],
    "LatentMultiply": ["multiplier"],
    "LTXVScheduler": ["steps", "max_shift", "base_shift", "stretch", "terminal"],
    "ManualSigmas": ["sigmas"],
    # alpha arrived in ComfyUI 0.48.0 (7f20a415); every template holds its
    # default, 0.5, which dgx_monarch/stock_widget_drift.py lets older ComfyUI skip.
    "Ideogram4Scheduler": ["steps", "width", "height", "mu", "std", "alpha"],
    "KSamplerSelect": ["sampler_name"],
    "RandomNoise": ["noise_seed"],
    "LatentUpscaleModelLoader": ["model_name"],
    "VAELoader": ["vae_name"],
    "VAEDecode": [],
    "VAEDecodeTiled": ["tile_size", "overlap", "temporal_size", "temporal_overlap"],
    "VAEDecodeAudio": [],
    "LTXVAudioVAEDecode": [],
    "SaveImage": ["filename_prefix"],
    "SaveWEBM": ["filename_prefix", "codec", "fps", "crf"],
    # Create Video is V3. Every declared widget retains a positional slot even
    # when a graph wires it: the converter consumes that slot while preserving
    # the link, so the later widgets never shift behind a linked FPS.
    "CreateVideo": ["fps", "bit_depth", "color_space", "chroma_subsampling", "codec"],
    "SaveVideo": ["filename_prefix", "format", "codec"],
    "SaveAudioAdvanced": ["filename_prefix", "format"],
    "Note": [],  # Note stores its text in widgets_values directly
}
STOCK_OUTPUTS = {
    "DualCLIPLoader": [("CLIP", "CLIP")],
    "CLIPLoader": [("CLIP", "CLIP")],
    "CLIPTextEncode": [("CONDITIONING", "CONDITIONING")],
    "PrimitiveStringMultiline": [("STRING", "STRING")],
    "StringReplace": [("STRING", "STRING")],
    "StringTrim": [("STRING", "STRING")],
    "StringCompare": [("BOOLEAN", "BOOLEAN")],
    "StringConcatenate": [("STRING", "STRING")],
    "RegexExtract": [("STRING", "STRING")],
    "RegexReplace": [("STRING", "STRING")],
    "PH3ImageConditioning": [("positive", "CONDITIONING"), ("LATENT", "LATENT")],
    "MiniMaxH3ImageConditioning": [("positive", "CONDITIONING"), ("LATENT", "LATENT")],
    "TextGenerateV2": [("generated_text", "STRING"), ("thinking", "STRING")],
    # A match-type output takes its input's type; this graph switches strings.
    "ComfySwitchNode": [("output", "STRING")],
    "PreviewAny": [("STRING", "STRING")],
    "PrimitiveInt": [("INT", "INT")],
    "LoadLoraTextEncoder": [("CLIP", "CLIP")],
    "Ideogram46MagicPrompt": [("caption", "STRING")],
    "Ideogram46Snapback": [("IMAGE", "IMAGE")],
    "ReferenceMultiLatent": [("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                             ("empty_latent", "LATENT")],
    "TextEncodeMageFlowEdit": [("positive", "CONDITIONING"),
                               ("negative", "CONDITIONING"), ("latent", "LATENT")],
    "TextEncodeQwenImage21": [("positive", "CONDITIONING"),
                                ("negative", "CONDITIONING"),
                                ("latent", "LATENT")],
    "QwenImage21Cache": [("MODEL", "MODEL")],
    "CLIPVisionLoader": [("CLIP_VISION", "CLIP_VISION")],
    "CLIPVisionEncode": [("CLIP_VISION_OUTPUT", "CLIP_VISION_OUTPUT")],
    "ConditioningZeroOut": [("CONDITIONING", "CONDITIONING")],
    "FluxGuidance": [("CONDITIONING", "CONDITIONING")],
    "PiDConditioning": [("CONDITIONING", "CONDITIONING")],
    "InstructPixToPixConditioning": [("positive", "CONDITIONING"),
                                     ("negative", "CONDITIONING"),
                                     ("latent", "LATENT")],
    "EmptySD3LatentImage": [("LATENT", "LATENT")],
    "EmptyLatentImage": [("LATENT", "LATENT")],
    "EmptyMiniMaxH3LatentAV": [("LATENT", "LATENT")],
    "MiniMaxH3ImageToVideo": [("positive", "CONDITIONING"), ("LATENT", "LATENT")],
    "MiniMaxH3AddGuide": [("positive", "CONDITIONING")],
    "WanSCAILToVideo": [("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                        ("latent", "LATENT"), ("video_frame_offset", "INT")],
    "WanImageToVideo": [("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                        ("latent", "LATENT")],
    "WanAnimate2ToVideo": [("positive", "CONDITIONING"),
                             ("negative", "CONDITIONING"), ("latent", "LATENT"),
                             ("trim_latent", "INT"), ("trim_image", "INT"),
                             ("video_frame_offset", "INT")],
    "TrimVideoLatent": [("LATENT", "LATENT")],
    "WanDancerEncodeAudio": [("audio_encoder_output", "AUDIO_ENCODER_OUTPUT"),
                             ("fps_string", "STRING")],
    "WanDancerVideo": [("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                       ("latent", "LATENT")],
    "WanDancerPadKeyframesList": [("keyframes_sequence", "IMAGE"),
                                  ("keyframes_mask", "MASK"),
                                  ("audio_segment", "AUDIO")],
    "BerniniConditioning": [("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                            ("latent", "LATENT")],
    "EmptyHunyuanLatentVideo": [("LATENT", "LATENT")],
    "Wan22ImageToVideoLatent": [("LATENT", "LATENT")],
    "EmptyHunyuanVideo15Latent": [("LATENT", "LATENT")],
    "EmptyHunyuanImageLatent": [("LATENT", "LATENT")],
    "HunyuanRefinerLatent": [("positive", "CONDITIONING"),
                             ("negative", "CONDITIONING"),
                             ("latent", "LATENT")],
    "EmptyLTXVLatentVideo": [("LATENT", "LATENT")],
    "EmptyFlux2LatentImage": [("LATENT", "LATENT")],
    "EmptyChromaRadianceLatentImage": [("LATENT", "LATENT")],
    "CLIPTextEncodeKandinsky5": [("CONDITIONING", "CONDITIONING")],
    "LTXVConditioning": [("positive", "CONDITIONING"), ("negative", "CONDITIONING")],
    "LTXVEmptyLatentAudio": [("Latent", "LATENT")],
    "LTXVConcatAVLatent": [("latent", "LATENT")],
    "LTXVSeparateAVLatent": [("video_latent", "LATENT"), ("audio_latent", "LATENT")],
    "LTXVImgToVideo": [("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                       ("latent", "LATENT")],
    "LTXVAddGuide": [("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                     ("latent", "LATENT")],
    "LTXVCropGuides": [("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                       ("latent", "LATENT")],
    "LTXVLatentUpsampler": [("LATENT", "LATENT")],
    "LatentUpscaleModelLoader": [("LATENT_UPSCALE_MODEL",
                                  "LATENT_UPSCALE_MODEL")],
    "LoadImage": [("IMAGE", "IMAGE"), ("MASK", "MASK")],
    "LoadImageMask": [("MASK", "MASK")],
    "JoinImageWithAlpha": [("IMAGE", "IMAGE")],
    "LoadVideo": [("VIDEO", "VIDEO")],
    "LoadAudio": [("AUDIO", "AUDIO")],
    # All five slots, though no shipped graph wires the last two: slot
    # indices are positional, so a short list renumbers every wire after it.
    "GetVideoComponents": [("images", "IMAGE"), ("audio", "AUDIO"),
                           ("fps", "FLOAT"), ("bit_depth", "COMBO"),
                           ("color_space", "COMBO")],
    "GetImageSize": [("width", "INT"), ("height", "INT"),
                     ("batch_size", "INT")],
    "ImageFromBatch": [("IMAGE", "IMAGE")],
    "ImageScale": [("IMAGE", "IMAGE")],
    "ImageScaleBy": [("IMAGE", "IMAGE")],
    "ImageToMask": [("MASK", "MASK")],
    "MaskToImage": [("IMAGE", "IMAGE")],
    "LatentCutToBatch": [("LATENT", "LATENT")],
    "VAEEncode": [("LATENT", "LATENT")],
    "ImageScaleToTotalPixels": [("IMAGE", "IMAGE")],
    # A match-type output takes its input's type; these graphs resize images.
    "ResizeImageMaskNode": [("resized", "IMAGE")],
    "ReferenceLatent": [("CONDITIONING", "CONDITIONING")],
    "LatentMultiply": [("LATENT", "LATENT")],
    "LTXVScheduler": [("SIGMAS", "SIGMAS")],
    "ManualSigmas": [("SIGMAS", "SIGMAS")],
    "Ideogram4Scheduler": [("SIGMAS", "SIGMAS")],
    "KSamplerSelect": [("SAMPLER", "SAMPLER")],
    "RandomNoise": [("NOISE", "NOISE")],
    "VAELoader": [("VAE", "VAE")],
    "VAEDecode": [("IMAGE", "IMAGE")],
    "VAEDecodeTiled": [("IMAGE", "IMAGE")],
    "VAEDecodeAudio": [("AUDIO", "AUDIO")],
    "LTXVAudioVAEDecode": [("Audio", "AUDIO")],
    # Save nodes grew an output socket upstream (comfy b0f9e326, 2026-06-22),
    # so RETURN_TYPES is ("IMAGE",) and RETURN_NAMES is ("images",). Nothing
    # wires it here, but the slot is positional, so declare it.
    "SaveImage": [("images", "IMAGE")],
    "SaveWEBM": [("images", "IMAGE")],
    "CreateVideo": [("VIDEO", "VIDEO")],
    "SaveVideo": [("video", "VIDEO")],
    "SaveAudioAdvanced": [("audio", "AUDIO")],
    "Note": [],
}


@_with_comfy_stubs
def _widget_options(node_type: str, wname: str) -> dict:
    if node_type in STOCK:
        return {}
    declared = NODE_CLASS_MAPPINGS[node_type].INPUT_TYPES()
    for section in ("required", "optional"):
        spec = declared.get(section, {}).get(wname)
        if isinstance(spec, tuple) and len(spec) > 1 and isinstance(spec[1], dict):
            return spec[1]
    return {}


# Stock numbers that are no seed by name and declare a control widget all the same.
STOCK_CONTROL = {"PrimitiveInt": {"value"}}


def _takes_control_widget(node_type: str, wname: str) -> bool:
    """Does the frontend attach a control widget to this seed? Mirrors
    useIntWidget: a declared control_after_generate decides on its own
    truthiness, and an input that declares nothing falls back to its name."""
    if wname in STOCK_CONTROL.get(node_type, ()):
        return True
    options = _widget_options(node_type, wname)
    if CONTROL_WIDGET in options:
        return bool(options[CONTROL_WIDGET])
    return wname in SEED_WIDGET_NAMES


@_with_comfy_stubs
def _widget_names(node_type: str) -> list[str]:
    """Widget slots in frontend order, control widgets included."""
    if node_type in STOCK:
        declared = list(STOCK[node_type])
    else:
        cls = NODE_CLASS_MAPPINGS[node_type]
        declared = []
        for section in ("required", "optional"):
            for name, spec in cls.INPUT_TYPES().get(section, {}).items():
                kind = spec[0] if isinstance(spec, tuple) else spec
                if isinstance(kind, list) or kind in WIDGET_TYPES:
                    declared.append(name)
    names = []
    for name in declared:
        names.append(name)
        if _takes_control_widget(node_type, name):
            names.append(CONTROL_WIDGET)
    return names


# A dynamic combo (COMFY_DYNAMICCOMBO_V3) reveals child widgets by the key it
# holds. The frontend stores them right after the combo, in the option's own
# order, and the API prompt names each "<combo>.<child>". Each row lists the
# keys a committed graph may hold and the children each reveals; a key that is
# not listed stops the build. The widget canary holds every row to ComfyUI's
# schema. Generate Text's seed is a child here, named sampling_mode.seed, and
# takes no control widget: ComfyUI's own template stores thirteen values for
# that node with sampling on, ["", 8192, "on", 1, 20, 0.95, 0, 1, 0, 0, true,
# true, "auto"].
DYNAMIC_WIDGETS = {
    "TextGenerateV2": {"sampling_mode": {
        "on": ["temperature", "top_k", "top_p", "min_p", "repetition_penalty",
               "presence_penalty", "seed"],
        "off": []}},
    "ResizeImageMaskNode": {"resize_type": {
        "scale total pixels": ["megapixels"],
        "scale to multiple": ["multiple"],
        "stretch to multiple": ["multiple"]}},
    "ReferenceMultiLatent": {"resolution": {
        "keep resolution": [],
        "resize": ["megapixels"]}},
}


# A dynamic group (COMFY_DYNAMICGROUP_V3) repeats a row of widgets. The frontend
# stores the number of rows first and then each row's values, and names each
# "<group>.<row>.<field>". Each row here lists the fields of one such row.
DYNAMIC_GROUPS = {
    "LoadLoraTextEncoder": {"loras": ["lora_name", "strength", "enabled"]},
}


def _node_widget_names(node_type: str, widgets: dict) -> list[str]:
    """One spec node's widget slots: _widget_names, plus each dynamic combo's
    revealed children after it, for the key this node's ``widgets`` hold, and
    each dynamic group's rows after their number."""
    dynamic = DYNAMIC_WIDGETS.get(node_type, {})
    groups = DYNAMIC_GROUPS.get(node_type, {})
    names = []
    for name in _widget_names(node_type):
        names.append(name)
        if name in groups:
            names.extend(f"{name}.{row}.{field}" for row in range(widgets[name]) for field in groups[name])
        if name in dynamic:
            key = widgets.get(name)
            if key not in dynamic[name]:
                raise KeyError(f"{node_type}.{name} holds {key!r}; DYNAMIC_WIDGETS lists "
                               f"{sorted(dynamic[name])}")
            names.extend(f"{name}.{child}" for child in dynamic[name][key])
    return names


@_with_comfy_stubs
def _connection_inputs(node_type: str) -> list[tuple[str, str]]:
    if node_type in STOCK:
        # Optional slots count: they hold their position in the slot index,
        # so leaving them out would renumber every wire after them.
        return {"CLIPTextEncode": [("clip", "CLIP")],
                "PH3ImageConditioning": [("clip", "CLIP"), ("vae", "VAE")],
                "MiniMaxH3ImageConditioning": [("clip", "CLIP"), ("vae", "VAE")],
                # system_prompt is a forced input; the autogrow media sockets start empty.
                "TextGenerateV2": [("clip", "CLIP"), ("system_prompt", "STRING")],
                "ComfySwitchNode": [("on_false", "STRING"), ("on_true", "STRING")],
                "PreviewAny": [("source", "*")],
                "LoadLoraTextEncoder": [("clip", "CLIP")],
                # width and height are forced inputs, so they are sockets.
                "Ideogram46MagicPrompt": [("clip", "CLIP"), ("width", "INT"),
                                          ("height", "INT")],
                "Ideogram46Snapback": [("image", "IMAGE"), ("reference", "IMAGE"),
                                       ("mask", "MASK")],
                "ReferenceMultiLatent": [("positive", "CONDITIONING"),
                                         ("negative", "CONDITIONING"), ("vae", "VAE")],
                "TextEncodeMageFlowEdit": [("clip", "CLIP"),
                                            ("images.image_1", "IMAGE"),
                                            ("images.image_2", "IMAGE"),
                                            ("images.image_3", "IMAGE"),
                                            ("images.image_4", "IMAGE"),
                                            ("vae", "VAE")],
                "TextEncodeQwenImage21": [
                    ("clip", "CLIP"), ("vae", "VAE"),
                    *[(f"images.image_{i}", "IMAGE") for i in range(1, 17)],
                ],
                "QwenImage21Cache": [("model", "MODEL")],
                "CLIPTextEncodeKandinsky5": [("clip", "CLIP")],
                "CLIPVisionEncode": [("clip_vision", "CLIP_VISION"),
                                     ("image", "IMAGE")],
                "ConditioningZeroOut": [("conditioning", "CONDITIONING")],
                "FluxGuidance": [("conditioning", "CONDITIONING")],
                "PiDConditioning": [("positive", "CONDITIONING"),
                                    ("latent", "LATENT")],
                "InstructPixToPixConditioning": [("positive", "CONDITIONING"),
                                                 ("negative", "CONDITIONING"),
                                                 ("vae", "VAE"),
                                                 ("pixels", "IMAGE")],
                "GetVideoComponents": [("video", "VIDEO")],
                "GetImageSize": [("image", "IMAGE")],
                "ImageFromBatch": [("image", "IMAGE")],
                "ImageScale": [("image", "IMAGE")],
                "ImageScaleBy": [("image", "IMAGE")],
                "ImageToMask": [("image", "IMAGE")],
                "MaskToImage": [("mask", "MASK")],
                "LatentCutToBatch": [("samples", "LATENT")],
                "VAEEncode": [("pixels", "IMAGE"), ("vae", "VAE")],
                "ImageScaleToTotalPixels": [("image", "IMAGE")],
                "ResizeImageMaskNode": [("input", "IMAGE")],
                # latent is optional and keeps its slot.
                "ReferenceLatent": [("conditioning", "CONDITIONING"),
                                    ("latent", "LATENT")],
                "LatentMultiply": [("samples", "LATENT")],
                "LTXVConditioning": [("positive", "CONDITIONING"),
                                     ("negative", "CONDITIONING")],
                "LTXVEmptyLatentAudio": [("audio_vae", "VAE")],
                "LTXVConcatAVLatent": [("video_latent", "LATENT"),
                                       ("audio_latent", "LATENT")],
                "LTXVSeparateAVLatent": [("av_latent", "LATENT")],
                "LTXVImgToVideo": [("positive", "CONDITIONING"),
                                   ("negative", "CONDITIONING"),
                                   ("vae", "VAE"), ("image", "IMAGE")],
                "JoinImageWithAlpha": [("image", "IMAGE"), ("alpha", "MASK")],
                "LTXVAddGuide": [("positive", "CONDITIONING"),
                                 ("negative", "CONDITIONING"),
                                 ("vae", "VAE"), ("latent", "LATENT"),
                                 ("image", "IMAGE"),
                                 ("attention_mask", "MASK"),
                                 ("iclora_parameters", "IC_LORA_PARAMETERS")],
                "LTXVCropGuides": [("positive", "CONDITIONING"),
                                   ("negative", "CONDITIONING"),
                                   ("latent", "LATENT")],
                "LTXVLatentUpsampler": [("samples", "LATENT"),
                                        ("upscale_model",
                                         "LATENT_UPSCALE_MODEL"),
                                        ("vae", "VAE")],
                "HunyuanRefinerLatent": [("positive", "CONDITIONING"),
                                         ("negative", "CONDITIONING"),
                                         ("latent", "LATENT")],
                "LTXVScheduler": [("latent", "LATENT")],
                "MiniMaxH3ImageToVideo": [("clip", "CLIP"), ("vae", "VAE"),
                                          ("first_frame", "IMAGE"), ("last_frame", "IMAGE")],
                # Another required-then-optional reorder: the schema declares
                # vae and audio_vae between positive and latent, but both are
                # optional=True, so create_input_dict_v1 files them under
                # `optional` and the frontend's transformNodeDefV1ToV2 walks
                # required first. latent is required, so it takes slot 1.
                "MiniMaxH3AddGuide": [("positive", "CONDITIONING"),
                                      ("latent", "LATENT"),
                                      ("vae", "VAE"), ("audio_vae", "VAE"),
                                      ("image", "IMAGE"), ("audio", "AUDIO")],
                "WanSCAILToVideo": [("positive", "CONDITIONING"),
                                    ("negative", "CONDITIONING"),
                                    ("vae", "VAE"), ("pose_video", "IMAGE"),
                                    ("pose_video_mask", "IMAGE"),
                                    ("reference_image", "IMAGE"),
                                    ("reference_image_mask", "IMAGE"),
                                    ("clip_vision_output", "CLIP_VISION_OUTPUT"),
                                    ("previous_frames", "IMAGE")],
                "WanImageToVideo": [("positive", "CONDITIONING"),
                                    ("negative", "CONDITIONING"),
                                    ("vae", "VAE"),
                                    ("clip_vision_output", "CLIP_VISION_OUTPUT"),
                                    ("start_image", "IMAGE")],
                # start_image is optional and keeps its slot.
                "Wan22ImageToVideoLatent": [("vae", "VAE"), ("start_image", "IMAGE")],
                "WanAnimate2ToVideo": [
                    ("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                    ("vae", "VAE"), ("reference_image", "IMAGE"),
                    ("pose_video", "IMAGE"),
                    ("clip_vision_output", "CLIP_VISION_OUTPUT"),
                    ("positive_pose", "CONDITIONING"),
                    ("clip_vision_output_pose", "CLIP_VISION_OUTPUT"),
                    ("continue_motion", "IMAGE"),
                    # V3 moves linked scalar widgets after the optional media
                    # sockets. The pinned blueprint wires dimensions here.
                    ("width", "INT"), ("height", "INT"),
                    # A duplicate Animate2 chunk wires the prior node's
                    # output here. Keep this primitive socket visible even
                    # when its first-chunk value is still the widget default.
                    ("video_frame_offset", "INT")],
                # trim_amount is a widget until it receives the native
                # Animate2 trim-latent output; the legacy graph keeps the
                # connected primitive as a socket at this same position.
                "TrimVideoLatent": [("samples", "LATENT"), ("trim_amount", "INT")],
                "WanDancerEncodeAudio": [("audio", "AUDIO")],
                "WanDancerVideo": [("positive", "CONDITIONING"),
                                   ("negative", "CONDITIONING"),
                                   ("vae", "VAE"),
                                   ("clip_vision_output", "CLIP_VISION_OUTPUT"),
                                   ("clip_vision_output_ref", "CLIP_VISION_OUTPUT"),
                                   ("start_image", "IMAGE"), ("mask", "MASK"),
                                   ("audio_encoder_output", "AUDIO_ENCODER_OUTPUT")],
                "WanDancerPadKeyframesList": [("images", "IMAGE"),
                                              ("audio", "AUDIO")],
                # reference_images must stay absent. The schema declares it
                # between reference_video and ref_max_size, but as an autogrow
                # input (COMFY_AUTOGROW_V3) with min 0, so a freshly built node
                # carries no socket for it at all: the frontend draws an add
                # control and expands one IMAGE socket per press, serialized as
                # `reference_images.reference_image_N`. Listing a literal
                # `reference_images` socket here would emit an input line no real
                # graph carries. Wiring the in-context path means adding those
                # expanded names, which land after reference_video and renumber
                # nothing above them.
                "BerniniConditioning": [("positive", "CONDITIONING"),
                                        ("negative", "CONDITIONING"),
                                        ("vae", "VAE"),
                                        ("source_video", "IMAGE"),
                                        ("reference_video", "IMAGE")],
                "VAEDecode": [("samples", "LATENT"), ("vae", "VAE")],
                "VAEDecodeTiled": [("samples", "LATENT"), ("vae", "VAE")],
                "VAEDecodeAudio": [("samples", "LATENT"), ("vae", "VAE")],
                "LTXVAudioVAEDecode": [("samples", "LATENT"),
                                       ("audio_vae", "VAE")],
                "SaveImage": [("images", "IMAGE")],
                "SaveWEBM": [("images", "IMAGE"), ("fps", "FLOAT")],
                "CreateVideo": [("images", "IMAGE"), ("fps", "FLOAT"),
                                ("audio", "AUDIO")],
                "SaveVideo": [("video", "VIDEO")],
                "SaveAudioAdvanced": [("audio", "AUDIO")]}.get(node_type, [])
    cls = NODE_CLASS_MAPPINGS[node_type]
    declared = cls.INPUT_TYPES()
    out = []
    for section in ("required", "optional"):
        for name, spec in declared.get(section, {}).items():
            kind = spec[0] if isinstance(spec, tuple) else spec
            if not isinstance(kind, list) and kind not in WIDGET_TYPES:
                out.append((name, kind))
    return out


def _outputs(node_type: str) -> list[tuple[str, str]]:
    if node_type in STOCK_OUTPUTS:
        return STOCK_OUTPUTS[node_type]
    cls = NODE_CLASS_MAPPINGS[node_type]
    names = getattr(cls, "RETURN_NAMES", None) or cls.RETURN_TYPES
    return list(zip(names, cls.RETURN_TYPES, strict=False))


# A wired autogrow input. The frontend grows one socket per wire and names it
# "<input>.<slot>"; a node that wires none carries no such socket
# (BerniniConditioning's comment in _connection_inputs says why). Each row
# gives the socket type and the declared input the grown sockets sit before,
# or None for after every declared input, which is where ComfyUI's schema
# order puts them. MiniMax H3 Image Conditioning names its pictures image_1,
# image_2 and so on; Generate Text names its own image1, image2. Those go last
# although its schema has them before system_prompt: as frontend 1.61.21
# opens the graph it moves the wired prompt to slot 1 before the picture socket
# exists, and a picture wire saved there makes it log an error.
AUTOGROW_SOCKETS = {
    "MiniMaxH3ImageConditioning": {"images": ("IMAGE", None)},
    "TextGenerateV2": {"images": ("IMAGE", None)},
    "Ideogram46MagicPrompt": {"images": ("IMAGE", None)},
    "ReferenceMultiLatent": {"images": ("IMAGE", None)},
}


def _sockets(node: dict, types: dict[str, str]) -> list[tuple[str, str, bool]]:
    """Every input socket of one spec node: (name, type, is a wired widget).

    The node's connection inputs come first, in slot order. A ``wire`` entry
    that names a slot of an autogrow input (AUTOGROW_SOCKETS) adds that socket
    among them. A ``wire`` entry
    that names one of the node's widgets instead becomes a widget socket after
    them, in wire order, typed by the output that feeds it; the frontend
    serializes such an input with a ``widget`` key and keeps the widget's slot
    in ``widgets_values``. A node that wires neither keeps exactly its
    connection inputs, so every graph without one is unchanged.
    """
    ntype = node["type"]
    sockets = [(name, kind, False) for name, kind in _connection_inputs(ntype)]
    grown = AUTOGROW_SOCKETS.get(ntype, {})
    for inp in node.get("wire") or {}:
        group, dot, _slot = inp.partition(".")
        if dot and group in grown:
            kind, before = grown[group]
            index = next((i for i, (name, _kind, _widget) in enumerate(sockets)
                          if name == before), len(sockets))
            sockets.insert(index, (inp, kind, False))
    declared = {name for name, _kind, _widget in sockets}
    for inp, (src_key, out_idx) in (node.get("wire") or {}).items():
        if inp in declared:
            continue
        if inp not in _node_widget_names(ntype, node.get("widgets") or {}):
            raise KeyError(f"{ntype} has no input or widget named {inp!r}")
        sockets.append((inp, _outputs(types[src_key])[out_idx][1], True))
    return sockets


def _workflow_id(title: str) -> str:
    """Return the legacy 0.4 graph ID without WidgetId's reserved delimiter."""
    # ComfyUI Nodes 2 keys every widget as ``graphId:nodeId:name`` and inserts
    # the graph ID verbatim, so a colon kept from a title makes every widget key
    # unparseable. Drop only the colon: the other title-derived IDs stay as
    # they shipped.
    return title.lower().replace(" ", "-").replace(":", "")


# Node geometry. When the frontend loads a graph it grows every node to at
# least the size LGraphNode.computeSize gives (comfyui_frontend_package 1.58.5,
# loadGraphData), so a node saved smaller is drawn larger than saved and can
# cover its neighbour. Each node is saved at no less than that size, and the
# grid below places nodes by the size they are drawn at. computeSize: one slot
# row of 20 for each input or output on the busier side, at least one; each
# widget row 20 high, a multi-line text box at least 50, each followed by a gap
# of 4; 8 under the last widget and 6 at the foot. The title bar, 30 high, sits
# above a node's pos, outside its size. The width covers the title, 30 + 9.9 +
# its text; the slot labels, 40 + 5 + the longest input and output label; and
# a wired widget's label beside its value, 104 more. Text width uses the
# frontend's own estimate, 0.6 of the font size a character (14 px titles, 12
# px labels), which is wider than the Inter text it draws. A text box gets 72,
# not the 50 this frontend computes: ComfyUI's own templates, saved by earlier
# and later frontends, hold no CLIP Text Encode under 100 high and no three-box
# Replace Text under 260, so a frontend that draws text boxes taller fits too.
SLOT_HEIGHT = 20
WIDGET_ROW = 20 + 4
MULTILINE_ROW = 72 + 4
TITLE_HEIGHT = 30
TITLE_CHAR = 14 * 0.6
LABEL_CHAR = 12 * 0.6
WIDGET_VALUE_WIDTH = 42 + 2 * (15 + 6 + 10)
# A node that shows a picture, a clip, a track or a text grows once it holds
# one: a loader as soon as the graph opens, a save or preview node after a
# render. The canvas image preview is at least 220 high and the audio and text
# previews less, so those nodes get 224. A video preview takes the node's
# width and the clip's shape (useNodeVideo: width over the clip's aspect, at
# least 64), so a video node gets the room a 9:16 portrait clip takes at its
# width: 560 at 315, past the 546 the shipped 480x832 clip takes.
PREVIEW_ROW = 220 + 4
PREVIEW_NODES = frozenset({"LoadImageMask", "SaveImage", "PreviewImage", "SaveWEBM", "SaveVideo",
                           "SaveAudioAdvanced", "PreviewAny"})
VIDEO_PREVIEW_NODES = frozenset({"LoadVideo", "SaveVideo", "SaveWEBM"})
VIDEO_PORTRAIT = 16 / 9


def _preview_room(ntype: str, names: list[str], width: int) -> int:
    """The height a node's preview adds once it shows one, at the node's width."""
    if ntype in VIDEO_PREVIEW_NODES:
        return math.ceil(width * VIDEO_PORTRAIT) + 4
    return PREVIEW_ROW if "upload" in names or ntype in PREVIEW_NODES else 0
NODE_WIDTH = 315
# The grid a spec's (col, row) names: a column 340 right of the one before and
# a row 190 below, or more where the nodes before are wider or taller, keeping
# 25 beside a node and 20 under it before the next title bar.
COLUMN_PITCH, ROW_PITCH = 340, 190
COLUMN_GAP, ROW_GAP = 25, 20
# Stock text boxes the frontend draws multi-line (multiline in ComfyUI's input
# spec; tests/test_template_layout.py holds this to the recorded schema).
STOCK_MULTILINE = {
    "CLIPTextEncode": {"text"},
    "CLIPTextEncodeKandinsky5": {"clip_l", "qwen25_7b"},
    "Ideogram46MagicPrompt": {"prompt"},
    "MiniMaxH3ImageConditioning": {"prompt"},
    "MiniMaxH3ImageToVideo": {"prompt"},
    "PH3ImageConditioning": {"prompt"},
    "PrimitiveStringMultiline": {"value"},
    "RegexExtract": {"string", "regex_pattern"},
    "RegexReplace": {"string", "regex_pattern", "replace"},
    "StringCompare": {"string_a", "string_b"},
    "StringConcatenate": {"string_a", "string_b"},
    "StringReplace": {"string", "find", "replace"},
    "StringTrim": {"string"},
    "TextEncodeMageFlowEdit": {"prompt", "negative_prompt"},
    "TextEncodeQwenImage21": {"prompt", "negative_prompt"},
    "TextGenerateV2": {"prompt"},
}


# Socket rows the page adds to a node as it opens a graph. Generate Text shows
# an empty socket for each of its pictures, clips and tracks, and from ComfyUI
# 0.48 one for a model state. The page drew the shipped nodes up to 516, 476
# and 308 high (frontend 1.58.5, ComfyUI 0.45.0 and 0.49.1); five rows leave at
# least 22 to spare.
PAGE_SOCKETS = {"TextGenerateV2": 5}


def _multiline(ntype: str, wname: str) -> bool:
    if ntype == "Note":
        return True
    if ntype in STOCK:
        return wname in STOCK_MULTILINE.get(ntype, ())
    return bool(_widget_options(ntype, wname).get("multiline"))


def _drawn_size(ntype: str, title: str, sockets: list, outputs: list,
                names: list[str]) -> list[int]:
    """[width, height] no smaller than the frontend draws this node at on load.

    ``names`` are the node's widget rows, a Note's one text box included. The
    height the generator saved before it sized nodes this way stays the floor,
    so no node loses room this estimate leaves out.
    """
    slot_inputs = [name for name, _kind, widget in sockets if not widget]
    rows = [MULTILINE_ROW if _multiline(ntype, name) else WIDGET_ROW for name in names]
    height = SLOT_HEIGHT * max(len(slot_inputs) + PAGE_SOCKETS.get(ntype, 0), len(outputs), 1) + 6
    if rows:
        height += sum(rows) + 8
    saved = 30 + 22 * (len(sockets) + len(outputs) + len(names))
    labels = [name.rpartition(".")[2] for name in names if name != CONTROL_WIDGET]
    width = math.ceil(max(
        NODE_WIDTH,
        TITLE_HEIGHT * 1.33 + TITLE_CHAR * len(title),
        40 + 5 + LABEL_CHAR * (max(map(len, slot_inputs), default=0)
                               + max((len(name) for name, _kind in outputs), default=0)),
        WIDGET_VALUE_WIDTH + LABEL_CHAR * max(map(len, labels), default=0),
    ))
    height += _preview_room(ntype, names, width)
    return [width, max(80, saved, height)]


# The Note shows its whole text without a scroll bar. Its box holds monospace
# text at the frontend's default textarea size (Comfy.TextareaWidget.FontSize,
# 10 px, about 6.02 px a character) wrapped at the box's width, less 40 for its
# margins, padding and a scroll bar, at 15 px a line (line height 1.5, the Vue
# renderer's; the canvas renderer sets less), plus 24 of padding around the
# text. The Note stands in a lane of its own left of the grid, so its height
# moves no row and its width no column. NOTE_HEIGHT_CAP is what the longest
# shipped note, MiniMax-H3-Image edit's, needs (1172), rounded up to the next
# hundred; tests/test_template_layout.py fails on any note that needs more.
NOTE_WIDTH = 560
NOTE_CHAR = 10 * 0.602
NOTE_LINE = 15
NOTE_TEXT_INSET, NOTE_TEXT_PAD = 40, 24
NOTE_HEIGHT_CAP = 1200
LANE_GAP = 40


def _note_size(text: str, title: str, floor: list[int]) -> list[int]:
    """[width, height] of a Note whose box shows all of ``text``, up to the cap."""
    width = max(NOTE_WIDTH, floor[0])
    per_line = int((width - NOTE_TEXT_INSET) / NOTE_CHAR)
    lines = sum(max(1, len(textwrap.wrap(paragraph, per_line))) for paragraph in text.split("\n"))
    height = SLOT_HEIGHT + lines * NOTE_LINE + NOTE_TEXT_PAD + 4 + 8 + 6
    return [width, max(floor[1], min(height, NOTE_HEIGHT_CAP))]


def _grid(cells: list[tuple[int, int]], sizes: list[list[int]],
          origin: int = 80) -> list[list[int]]:
    """The pos of each node: its spec cell, moved right of the widest node of
    every column before it and below the tallest node of every row above."""
    widest: dict[int, int] = {}
    tallest: dict[int, int] = {}
    for (col, row), (width, height) in zip(cells, sizes, strict=True):
        widest[col] = max(widest.get(col, 0), width)
        tallest[row] = max(tallest.get(row, 0), height)
    left, top = {0: origin}, {0: 80}
    for col in range(1, max(widest) + 1):
        left[col] = left[col - 1] + max(COLUMN_PITCH, widest.get(col - 1, 0) + COLUMN_GAP)
    for row in range(1, max(tallest) + 1):
        top[row] = top[row - 1] + max(ROW_PITCH, tallest.get(row - 1, 0) + TITLE_HEIGHT + ROW_GAP)
    return [[left[col], top[row]] for col, row in cells]


@_with_comfy_stubs
def build(spec: dict) -> dict:
    """spec: {title, nodes: [{key, type, widgets:{name:value}, wire:{input: (key, out_idx)},
    pos:(col,row), note?}]} -> UI-format workflow dict."""
    nodes_out, links = [], []
    key_to_id = {n["key"]: i + 1 for i, n in enumerate(spec["nodes"])}
    key_to_type = {n["key"]: n["type"] for n in spec["nodes"]}
    # A public graph that loads a demo input the pack ships says so in its
    # note. A testing-only graph is hidden from the browser and says nothing.
    demo_names = {path.name for path in shipped_demo_inputs()}
    loads_demo = not spec.get("testing") and any(
        value in demo_names for n in spec["nodes"]
        for value in (n.get("widgets") or {}).values() if isinstance(value, str))
    sockets = {n["key"]: _sockets(n, key_to_type) for n in spec["nodes"]}
    link_id = 0
    node_links: dict = {}

    for n in spec["nodes"]:
        nid = key_to_id[n["key"]]
        for inp, (src_key, out_idx) in (n.get("wire") or {}).items():
            link_id += 1
            slot, kind = next((i, kind) for i, (name, kind, _widget)
                              in enumerate(sockets[n["key"]]) if name == inp)
            links.append([link_id, key_to_id[src_key], out_idx, nid, slot, kind])
            node_links.setdefault((key_to_id[src_key], out_idx), []).append(link_id)
            node_links[("in", nid, inp)] = link_id

    cells = [tuple(n["pos"]) for n in spec["nodes"]]
    shared = sorted({cell for cell in cells if cells.count(cell) > 1})
    if shared:
        raise ValueError(f"{spec['title']}: two nodes share grid cell(s) {shared}")
    sizes = []
    for order, n in enumerate(spec["nodes"]):
        nid = key_to_id[n["key"]]
        ntype = n["type"]
        widgets = n.get("widgets", {})
        names = [] if ntype == "Note" else _node_widget_names(ntype, widgets)
        unknown = sorted(set(widgets) - set(names))
        if unknown:
            raise KeyError(f"{spec['title']}: {ntype} has no widget {', '.join(unknown)}")
        if ntype == "Note":
            note = n.get("note", "")
            if GATE in note and _nothing_to_compare(spec):
                note = note.replace(GATE, GATE_NOTHING)
            wv = [note + (f" {DEMO_INPUTS}" if loads_demo else "")]
        else:
            wv = []
            for wname in names:
                if wname == CONTROL_WIDGET:
                    # Ship every seed advancing. The seed value still holds,
                    # so the first render of a fresh template is the one the
                    # card shows. A seed that never reaches the render stays: a new
                    # value would only keep ComfyUI's cache from answering.
                    wv.append("fixed" if n.get("idle_seed") else CONTROL_VALUE)
                elif wname in widgets:
                    wv.append(widgets[wname])
                elif wname.partition(".")[0] in {**DYNAMIC_WIDGETS.get(ntype, {}),
                                                 **DYNAMIC_GROUPS.get(ntype, {})}:
                    # A revealed child has no stock default here: a silent ""
                    # would shift nothing and still ship a wrong value.
                    raise KeyError(f"{ntype} reveals {wname!r}; the spec must set it")
                else:
                    wv.append(_default_for(ntype, wname))
        inputs = [{"name": name, "type": kind, "widget": {"name": name},
                   "link": node_links.get(("in", nid, name))} if widget else
                  {"name": name, "type": kind,
                   "link": node_links.get(("in", nid, name))}
                  for name, kind, widget in sockets[n["key"]]]
        outputs = [{"name": name, "type": kind, "slot_index": i,
                    "links": node_links.get((nid, i), [])}
                   for i, (name, kind) in enumerate(_outputs(ntype))]
        if ntype == "Note":
            title = "DGX Monarch | " + spec["title"].removeprefix("DGX Monarch ")
        else:
            # A node the reader must tell from its twins carries its own title.
            title = n.get("title") or NODE_DISPLAY_NAME_MAPPINGS.get(ntype, ntype)
        sizes.append(_drawn_size(ntype, title, sockets[n["key"]], _outputs(ntype),
                                 ["text"] if ntype == "Note" else names))
        if ntype == "Note":
            sizes[-1] = _note_size(wv[0], title, sizes[-1])
        node_out = {
            "id": nid, "type": ntype,
            "pos": None,  # placed below, once every node's size is known
            "size": sizes[-1],
            "flags": {}, "order": order, "mode": 0,
            "inputs": inputs, "outputs": outputs,
            "properties": {"Node name for S&R": ntype},
            "widgets_values": wv,
        }
        if ntype == "Note" or "title" in n:
            node_out["title"] = title
        if ntype in NODE_CLASS_MAPPINGS or ntype in NAMED_STOCK:
            # This is the name-to-value map web/js/dgx_monarch_widgets.js saves,
            # so a widget added after release never sends a shipped template
            # through the positional heal meant for legacy saves. A stock node
            # in NAMED_STOCK carries one too, so a ComfyUI without one of its
            # newer widgets restores the rest by name.
            node_out["dgxm_widgets"] = dict(zip(names, wv, strict=True))
        nodes_out.append(node_out)
    # Notes first, in the lane, one under another; then the grid right of it.
    notes = [i for i, node_out in enumerate(nodes_out) if node_out["type"] == "Note"]
    top = 80
    for i in notes:
        nodes_out[i]["pos"] = [80, top]
        top += sizes[i][1] + TITLE_HEIGHT + ROW_GAP
    rest = [i for i in range(len(nodes_out)) if i not in notes]
    origin = 80 + (max(sizes[i][0] for i in notes) + LANE_GAP if notes else 0)
    for i, pos in zip(rest, _grid([cells[i] for i in rest], [sizes[i] for i in rest], origin),
                      strict=True):
        nodes_out[i]["pos"] = pos
    # A testing-only spec carries no layout, so its graph keeps an empty extra.
    extra = (_app_mode_extra(spec["app_mode"], spec["nodes"], key_to_id)
             if "app_mode" in spec else {})
    # A retitled template keeps its graph id: Studio binding identities, and
    # every saved draft and record that names them, start with it.
    return {"id": spec.get("graph_id") or _workflow_id(spec["title"]), "revision": 0,
            "last_node_id": len(nodes_out), "last_link_id": link_id,
            "nodes": nodes_out, "links": links, "groups": [],
            "config": {}, "extra": extra, "version": 0.4}


@_with_comfy_stubs
def _default_for(ntype: str, wname: str):
    if ntype in STOCK:
        defaults = {"width": 1024, "height": 1024, "batch_size": 1, "text": "",
                "type": "flux", "device": "default", "length": 124, "format": "flac",
                "clip_l": "", "qwen25_7b": "", "frame_rate": 24.0, "steps": 20,
                "max_shift": 2.05, "base_shift": 0.95, "stretch": True, "terminal": 0.1,
                "mu": 0.0, "std": 1.75, "noise_seed": 0, "sampler_name": "euler",
                "filename_prefix": "dgx_monarch", "chroma_subsampling": "auto",
                "fps": 30.0, "trim_amount": 0, "upload": "image"}
        if wname not in defaults:
            raise KeyError(f"{ntype}.{wname} has no default here; the spec must set it")
        return defaults[wname]
    cls = NODE_CLASS_MAPPINGS[ntype]
    declared = cls.INPUT_TYPES()
    for section in ("required", "optional"):
        if wname in declared.get(section, {}):
            spec = declared[section][wname]
            kind = spec[0] if isinstance(spec, tuple) else spec
            opts = spec[1] if isinstance(spec, tuple) and len(spec) > 1 else {}
            if isinstance(kind, list):
                return opts.get("default", kind[0])
            return opts.get("default",
                            {"INT": 0, "FLOAT": 0.0, "STRING": "", "BOOLEAN": False}[kind])
    raise KeyError(f"{ntype}.{wname}")


FLUX_STACK = [
    {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
     "widgets": {"topology": "auto", "mode": "auto"}},
    {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
     "widgets": {"unet_name": "flux1-dev.safetensors"},
     "wire": {"mesh": ("init", 0)}},
    {"key": "clip", "type": "DualCLIPLoader", "pos": (0, 2),
     "widgets": {"clip_name1": "clip_l.safetensors", "clip_name2": "t5xxl_fp16.safetensors",
                 "type": "flux"}},
    {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
     "widgets": {"text": "a lighthouse on a rocky coast at dusk, dramatic sky"},
     "wire": {"clip": ("clip", 0)}},
    {"key": "neg", "type": "ConditioningZeroOut", "pos": (2, 2),
     "wire": {"conditioning": ("pos", 0)}},
    {"key": "latent", "type": "EmptySD3LatentImage", "pos": (1, 3),
     "widgets": {"width": 1024, "height": 1024}},
    {"key": "vae", "type": "VAELoader", "pos": (3, 3), "widgets": {"vae_name": "ae.safetensors"}},
]


def _tail(sampler_key: str) -> list[dict]:
    return [
        {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
         "wire": {"samples": (sampler_key, 0), "vae": ("vae", 0)}},
        {"key": "save", "type": "SaveImage", "pos": (5, 1),
         "wire": {"images": ("dec", 0)}},
    ]


# Both CogVideoX templates: the node, and why these settings.
COGVIDEO_SAMPLING = (
    "Keep Model Sampling Discrete (DGX Monarch) between the loader and the "
    "sampler, at v_prediction with zsnr on: without it a KSampler renders noise "
    "on this family, in ComfyUI on one GPU too (docs/TROUBLESHOOTING.md #160). "
    "With it, euler on the simple scheduler takes the steps of the scheduler "
    "that the 1.5 checkpoints ship, and 50 steps at cfg 6.0 are the model "
    "card's. ")

# Many template notes share these sentences. GATE states what the first-use
# gate compares and what it costs, on every graph a DGX Monarch sampler drives,
# Sampler Custom and the dual-model guider included: the ceremony renders on the
# graph's own mesh and topology (nodes/gate_ceremony.py,
# nodes/gate_cross_mode.py) and the automatic one runs at most two steps
# (nodes/gate_proof_request.py). GATE_DUAL_PLACEMENTS adds, on a dual-model
# graph, the two placements where its proof cannot run (nodes/gate_dual.py). DERIVED marks a
# graph read off the adapter and the stock node definitions, not replayed from
# a committed reference render. FRAMES explains the image-batch decode tail on
# the video graphs. FSDP_RULES states the FSDP launch contract
# (adapters/fsdp.py, adapters/fsdp_lora_admission.py). Some notes repeat these
# words inline instead of using the constant; regenerate and diff after any
# edit. tests/test_template_note_claims.py holds each one to the code. Its
# AUTO_GATED_KINDS and DUAL_MODEL_AUTO_GATES switches name the renders the
# first-use gate reaches.
GATE = ("The first render of a new model, LoRA and residency combination runs the "
        "identity gate before any pixels, on this graph's mesh and topology: proof "
        "renders of at most two steps, from a fresh load before and after the swap "
        "or reload under test, must match bit for bit, and with slab residency on, "
        "one more render with slab off must match too. Allow a few minutes for these "
        "two to four proof renders. Later renders of the same combination skip the "
        "gate.")
GATE_DUAL_PLACEMENTS = ("The gate proves both models together, and its verdict covers only "
                        "this pair. It cannot run on cfg2, where each rank holds one of the "
                        "two models, so a cfg2 render uses stock residency; and with auto_gate "
                        "on first_use, as shipped, a *+fsdp preset refuses this graph, "
                        "because the clean-reload proof reloads one model.")
FSDP_RULES = ("FSDP shards a bf16 or fp16 file, and an fp8 or int8 file as its stored "
              "bytes; it refuses block-scaled files such as mxfp8 and nvfp4, and an fp8 "
              "weight_dtype cast at load. A LoRA on FSDP needs lora_low_rss on, and "
              "refuses on a comfy-kitchen quantized file (scaled fp8, fp8mixed or int8) "
              "whatever lora_low_rss says.")
NO_FIRST_USE_GATE = ("With slab, low-RSS and FSDP disabled, there is nothing for the "
                     "first-use gate to prove, so the first render skips it.")
# build() puts GATE_NOTHING in place of GATE on a graph the driver proves has
# nothing to compare (nodes/gate_nothing_to_gate.py): no LoRA stack, no
# dual-model guider, slab_weights auto with no forced family on checkpoints
# outside the slab-vouched families, no FSDP layout, comfy-managed off. VOUCHED_CHECKPOINT_MARKS
# names the shipped checkpoints of capacity_fit.SLAB_VOUCHED_FAMILIES by file
# name (Kroma reads as krea2); tests/test_gate_nothing_to_gate.py holds the
# marks to that set and the sentence to the code.
GATE_NOTHING = ("This graph has no LoRA stack and its model takes no slab residency "
                "under slab_weights=auto, so the identity gate has nothing to compare "
                "on it: the first render runs no proof render. The gate loads the model, "
                "records that there was nothing to gate, and the render starts. Add a "
                "LoRA or set slab_weights on, "
                "and the first render of each new combination runs the gate's proof "
                "renders of at most two steps first.")
VOUCHED_CHECKPOINT_MARKS = {"krea2": ("krea2", "kroma"), "flux2": ("flux2",)}


def _nothing_to_compare(spec: dict) -> bool:
    """Whether the shipped graph is one the driver records as nothing to gate."""
    nodes = spec["nodes"]
    if {n["type"] for n in nodes} & {"DGXMonarchLoraLoader", "DGXMonarchUncondUNETLoader",
                                     "DGXMonarchIdentityGate"}:
        return False
    inits = [n.get("widgets") or {} for n in nodes if n["type"] == "DGXMonarchInit"]
    unets = [str((n.get("widgets") or {}).get("unet_name", "")).lower()
             for n in nodes if n["type"] == "DGXMonarchUNETLoader"]
    if len(inits) != 1 or not unets:
        return False
    init = inits[0]
    if (init.get("slab_weights", "auto") != "auto" or init.get("comfy_managed", "off") != "off"
            or init.get("family_adapter", "auto") != "auto"
            or "fsdp" in str(init.get("topology", "auto"))):
        return False
    # Each sampler pass renders one model, so a two-pass graph qualifies when
    # every checkpoint does; the dual-model guider was excluded above.
    return not any(mark in unet for unet in unets
                   for marks in VOUCHED_CHECKPOINT_MARKS.values() for mark in marks)


# The pairs of two prompts that a cfg2 row reads as equal text rows
# (docs/MODELS.md, Support matrix).
CFG2_PLAIN_PAIRS = ("Auto counts a pair as equal if a side has several prompts, or carries "
                    "a ControlNet, an area, a mask, a hook or a timestep range other than "
                    "0 to 1. ")
# The files whose equal pair stays on cfg2 on the rows of Chroma below 1.2 MP, Qwen-Image
# and Boogu (topology_cfg_evidence, pair_quants).
CFG2_KEPT_PAIRS = ("An MXFP8 or NVFP4 file, and a file cast to FP8 at load, keep cfg2 for an "
                   "equal pair too. ")
DERIVED = ("This graph is derived from the family adapter and stock node definitions, "
           "without a committed reference render. Check filenames and shapes against "
           "your artifacts before running it.")
FRAMES = ("VAE Decode returns an image batch; Save Image writes numbered frames. "
          "For a video file, use the stock Create Video and Save Video nodes.")
# build() ends the note of every graph that loads a shipped demo input with
# this (src/dgx_monarch/demo_inputs.py; tests/test_demo_inputs.py holds it).
DEMO_INPUTS = ("The pack places a demo file drawn from code under each name this graph "
               "loads that ComfyUI's input folder lacks; one you delete comes back at the "
               "next start unless DGXM_DEMO_INPUTS=off is set. Load your own for real work.")

# The Kandinsky 5 text encode node takes the prompt once per encoder, so each
# demo prompt is named once here: two written copies could drift apart.
_KANDINSKY5_IMAGE_PROMPT = (
    "A three-quarter side profile shot captured from a slightly low, stationary "
    "camera angle, this image frames a joyful hiker against the jagged, dramatic "
    "peaks of the Dolomites, where the elevated perspective emphasizes both the "
    "grandeur of the alpine landscape and the upward, hopeful tilt of his gaze. "
    "He wears a snug, mustard-yellow knit beanie that matches his chunky, "
    "textured sweater, paired with round, wire-rimmed glasses that add a "
    "thoughtful, approachable charm, while a rugged, oversized hiking backpack in "
    "weathered taupe is secured across his shoulders with gray, adjustable "
    "straps, complemented by a utility waist belt with a small, functional pouch. "
    "The scene is enhanced by a warm, vintage-inspired filter that bathes the "
    "frame in rich golden-amber tones, boosting contrast between the hiker's "
    "vibrant knitwear and the tawny mountain slopes, and a subtle film grain that "
    "lends a nostalgic, cinematic quality; soft, directional sunlight casts gentle "
    "shadows along his beard and sweater to add depth, with the crisp, saturated "
    "blue sky providing a striking counterpoint to the earthy foreground, creating "
    "an immersive portrait of adventure and warmth."
)
_KANDINSKY5_LITE_PROMPT = (
    "Rim light, side light, soft light, medium close-up, dusk, sunset, central "
    "composition, warm tones with low saturation, telephoto lens. A woman with "
    "fluffy brown curly hair stands elegantly in front of a magnificent stained "
    "glass window. She is wearing a flowing white dress, her hair neatly combed "
    "back, and her soft facial contours are gently illuminated by the colorful "
    "light filtering through the window from outside. The woman is talking to "
    "someone off-camera, yet there is a hint of sadness in her eyes, adding a "
    "layer of depth to her mysterious temperament. The background is dim, with a "
    "strong contrast between light and shadow, further emphasizing the tension of "
    "the character's emotions. The stained glass, under the glow of the setting "
    "sun, casts colorful light and shadows, enhancing the artistic sense and "
    "atmosphere of the overall picture."
)
_KANDINSKY5_PRO_PROMPT = (
    "Wide shot, slow dolly out, golden hour, low sun, side light, warm tones with "
    "low saturation, anamorphic lens. A wooden sailboat drifts across a calm bay "
    "while long shadows stretch over the water. The camera pulls back steadily to "
    "reveal a rocky headland crowned with pine trees, gulls crossing the frame, "
    "small waves catching the light. Fine spray lifts off the bow, the sail flexes "
    "in a light breeze, and the horizon stays level as the shot widens."
)
# What the separate-output MiniMax H3 template saves. Its note ends with this
# sentence, and the MP4 template, which starts from that note, drops it.
H3_SEPARATE_OUTPUTS = (
    " Saves the video as PNG frames through Save Image and the soundtrack as a "
    "separate FLAC file through Save Audio (Advanced). For one MP4 with "
    "sound, use the "
    "MiniMax H3 MP4 template."
)


# The Ideogram 4 template's caption: one line of compact JSON, valid against
# the official caption schema. compositional_deconstruction with background
# and elements is required, style_description carries aesthetics and
# lighting and exactly one of photo or art_style, and the photo key order is
# fixed. bbox is [y_min, x_min, y_max, x_max] over 0 to 1000 from the top
# left. It sits in Text (Multiline): CLIP Text Encode marks its own text for
# the browser's dynamic prompt pass, which strips every brace pair on Queue.
IDEOGRAM_CAPTION = (
    '{"high_level_description":"A close-up photograph of a '
    'chalkboard menu sign propped on a wooden bakery counter '
    'beside a tray of fresh croissants.","style_description":'
    '{"aesthetics":"warm, rustic, inviting","lighting":"soft '
    'morning window light from the left with gentle falloff",'
    '"photo":"50mm, f/2.8, shallow depth of field, eye level",'
    '"medium":"photograph","color_palette":["#2B2018",'
    '"#E8D5B7","#C98A3C","#F5EFE6","#6B4A2F"]},'
    '"compositional_deconstruction":{"background":"A warm '
    'wooden bakery counter with a softly blurred shelf of bread '
    'loaves and a copper kettle behind it.","elements":'
    '[{"type":"text","bbox":[120,180,520,820],"text":"FRESH '
    'BAKED DAILY","desc":"Hand lettered white chalk capitals on '
    'a black chalkboard, set in three stacked centered lines '
    'inside a thin chalk border, with a small wheat sprig drawn '
    'beneath."},{"type":"obj","bbox":[560,120,940,880],"desc":'
    '"A shallow metal tray of golden croissants with flaky '
    'layered crusts, dusted lightly with flour, angled toward '
    'the camera."}]}}'
)

TEMPLATES = {
    "dgx-monarch-quickstart": {
        "title": "DGX Monarch quickstart",
        "nodes": [*FLUX_STACK,
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "DGX Monarch quickstart. It runs on one Spark as shipped (mode=auto). "
             "With a cluster.toml configured, topology=auto splits each render "
             "across the pair. " + GATE},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
         *_tail("ks")],
    },
    "dgx-monarch-lora-low-rss": {
        "title": "LoRA stack with low-RSS mode",
        "nodes": [*FLUX_STACK,
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "LoRA stack on unified memory. lora_low_rss=auto turns low-RSS mode on "
             "for DGX Spark: it frees comfy's backup of the original weights, about "
             "the size of the LoRA-covered model, and stack changes stay exact. A "
             "stack change restores the weights from the checkpoint bytes and bakes "
             "them again with the same values in seconds. Replace the placeholder LoRA "
             "names with your own. " + GATE},
            {"key": "lora0", "type": "DGXMonarchLoraLoader", "pos": (2, 0),
             "widgets": {"lora_name": "your_first_lora.safetensors", "strength_model": 0.8},
             "wire": {"model": ("unet", 0)}},
            {"key": "lora1", "type": "DGXMonarchLoraLoader", "pos": (2, 1),
             "widgets": {"lora_name": "your_second_lora.safetensors", "strength_model": 0.5},
             "wire": {"model": ("lora0", 0)}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 1.0},
             "wire": {"model": ("lora1", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
         *_tail("ks")],
    },
    "dgx-monarch-fleet": {
        "title": "Fleet: many prompts, one per GPU",
        "nodes": [*FLUX_STACK,
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Fleet mode: each line in `prompts` becomes its own render on one GPU, "
             "with stock single-GPU math and no NCCL. Jobs go to the GPUs in turn, "
             "one per GPU per wave, and a wave starts when the one before it is "
             "done. The output is one latent batch in prompt order, and line i "
             "renders with seed noise_seed+i. For per-prompt weighted conditioning, wire a "
             "CONDITIONING list into `positive` instead."},
            {"key": "fleet", "type": "DGXMonarchFleetKSampler", "pos": (3, 1),
             "widgets": {"prompts": "a lighthouse on a rocky coast at dusk\n"
                                    "a wolf in a snowy forest, moonlight\n"
                                    "a desert caravan at golden hour\n"
                                    "a rainy neon street, reflections",
                         "steps": 20, "cfg": 1.0},
             "wire": {"model": ("unet", 0), "clip": ("clip", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
         *_tail("fleet")],
    },
    "dgx-monarch-identity-gate": {
        "title": "Identity Gate: prove your stack swaps exactly",
        "nodes": [*FLUX_STACK,
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "The Identity Gate renders your workflow from a fresh load, nudges the "
             "first LoRA's strength and swaps it back, renders again on the same mesh "
             "and topology, and reports PASS or FAIL with the largest latent "
             "difference; with slab residency on, it also renders once with slab off. "
             "Each proof render runs the steps widget's count, 2 here, as the "
             "automatic gate does. A PASS means these renders matched bit for bit: a "
             "finite check of what ran, not a proof for every prompt, size or step "
             "count. You rarely need this node, because the first render of a new "
             "combination runs the gate on its own, through any DGX Monarch sampler. "
             "It is the CI form: strict=true raises on any verdict but PASS."},
            {"key": "lora0", "type": "DGXMonarchLoraLoader", "pos": (2, 0),
             "widgets": {"lora_name": "your_first_lora.safetensors", "strength_model": 0.8},
             "wire": {"model": ("unet", 0)}},
            {"key": "gate", "type": "DGXMonarchIdentityGate", "pos": (3, 1),
             "widgets": {"steps": 2},
             "wire": {"model": ("lora0", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
         *_tail("gate")],
    },
    "dgx-monarch-dual-spark-split": {
        "title": "Dual Spark: one render split across the pair",
        "nodes": [dict(n) for n in FLUX_STACK] + [
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Two Sparks, one render: with cluster.toml configured (two IPs), "
             "topology=auto picks the split from the auto table by resolution and "
             "CFG. This graph renders Flux 1 Dev at 1536x1536 and cfg 1.0, because "
             "the checkpoint is guidance distilled, so auto picks sequence-parallel "
             "(Ulysses). Auto picks cfg-parallel only where the auto table has a "
             "measured cfg2 row for the family, size and precision, such as "
             "Chroma BF16 below 1.64 MP with a prompt and a negative that encode "
             "to different text rows; Flux 1 has none. It also needs a CFG above "
             "1.0, or "
             "a cfg_pp sampler, which keeps the unconditional pass at cfg 1.0. "
             "Nothing else changes from the one-box workflow. dgxm top "
             "shows one burst of rail traffic per denoise step. " + GATE},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
         *_tail("ks")],
    },
    # Per-family templates. Two of these (krea2, minimax-h3-t2va) take their
    # graph shape, not every widget value, from the committed API reference in
    # tests/fixtures/workflows/. The rest are read off the family adapter and
    # the stock node definitions; most say so in their own note through DERIVED
    # (h3-guide, ltx-t2v and ideogram4-t2i do not).
    "dgx-monarch-krea2-t2i": {
        "title": "Krea 2 text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Krea 2 text to image at 1536x1536 through the turbo checkpoint: 8 steps "
             "at cfg 1.0 with euler_cfg_pp. ComfyUI's own Krea 2 graph samples with "
             "plain euler. euler_cfg_pp still guides at cfg 1.0, so the same seed "
             "gives another picture here. topology=auto runs it on one Spark and "
             "splits it across the pair once a cluster.toml is configured. On a pair "
             "auto picks cfg2 for this graph: auto table row 15 covers an fp8 or "
             "bf16 checkpoint from 1.2 to 2.36 MP, and euler_cfg_pp keeps the "
             "unconditional pass at cfg 1.0, so cfg2 has two halves to split. A "
             "bf16 file takes cfg2 only with a prompt and a negative that encode "
             "to different text rows, as the shipped ones do; an equal pair of it "
             "takes Ulysses, where an fp8 file keeps cfg2. " + CFG2_PLAIN_PAIRS +
             "Campaign K (2026-10-14) read this graph on cfg2 bit-identical to one "
             "GPU and faster than Ulysses. Above 2.36 MP, or under a plain sampler "
             "such as euler at cfg 1.0, auto picks Ulysses and turns SAGE on for an "
             "fp8 checkpoint, so the kernel the Init widget shows is replaced at "
             "dispatch. sageattention must then be installed on every worker, "
             "because a first configure that cannot import it raises instead of "
             "falling back. " + GATE + " Expects "
             "krea2_turbo_fp8_scaled.safetensors in models/diffusion_models, "
             "qwen3vl_4b_bf16.safetensors in models/text_encoders, and "
             "qwen_image_vae.safetensors in models/vae, the VAE the official Krea 2 "
             "graphs name. The gate fixture tests/fixtures/workflows/krea2_uly2_api.json "
             "names wan_2.1_vae.safetensors because it records what one gate run "
             "loaded. VAE decode runs after the ranks' results are gathered, so "
             "the cross-rank latent check does not depend on which VAE is used. "
             "A published NRMS figure that compares decoded pixels holds for the VAE "
             "it decoded with."},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "krea2_turbo_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen3vl_4b_bf16.safetensors", "type": "krea2"}},
            # The vendor prompting guide asks for long, detailed prompts and
            # ships this paragraph as one of its own examples.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "A tiny, russet-brown harvest mouse clings to a "
                                 "slender diagonal branch amid vibrant green lobed "
                                 "leaves and small round buds. The mouse has soft "
                                 "textured fur, glossy black eyes, a pink nose, fine "
                                 "whiskers, and delicate pink paws firmly gripping "
                                 "the wood. In this macro photograph, an extremely "
                                 "shallow depth of field sharply focuses on the "
                                 "animal's face. The deep green background dissolves "
                                 "into a smooth, creamy bokeh, illuminated by soft, "
                                 "diffused natural lighting that highlights the "
                                 "intricate details of the fur and foliage."},
             "wire": {"clip": ("clip", 0)}},
            # Krea 2 turbo is CFG distilled, so cfg stays at 1.0. The empty encode
            # still reaches the render: euler_cfg_pp evaluates the negative at cfg
            # 1.0 and steps along that result, so zeroing it out or dropping it
            # changes the pixels (docs/TROUBLESHOOTING.md #21).
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": ""}, "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptyLatentImage", "pos": (2, 3),
             "widgets": {"width": 1536, "height": 1536}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 8, "cfg": 1.0, "sampler_name": "euler_cfg_pp"},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "qwen_image_vae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_krea2"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-minimax-h3-t2va": {
        "title": "MiniMax H3 text to video, PNG frames plus separate FLAC audio",
        "graph_id": "minimax-h3-text-to-video-with-sound",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "MiniMax H3 text to video with sound: one packed video and audio sequence "
             "is denoised once, then decoded twice, the frames through the video VAE "
             "and the soundtrack through the audio VAE. 1344x768, 124 frames (about "
             "5 s at 24 fps), 20 steps at cfg 1.0, because the released checkpoints "
             "are CFG distilled. Comfy caps this DiT at batch 1, so cfg-parallel and "
             "data-parallel refuse; topology=auto asks for sequence-parallel on a "
             "configured pair and single on one box. Connect an image to "
             "first_frame (and last_frame) to make this a keyframe render. Width, "
             "height and length stand on two nodes, MiniMax H3 Image to Video and "
             "Empty MiniMax H3 AV Latent: change them on both, because the "
             "sampler takes the second node's latent. " + GATE + " "
             "Expects "
             "minimax_h3_fl2va_pruned_int8_convrot.safetensors in "
             "models/diffusion_models, qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors in "
             "models/text_encoders, and minimax_h3_video_vae_fp16.safetensors plus "
             "minimax_h3_audio_vae_fp32.safetensors in models/vae." + H3_SEPARATE_OUTPUTS},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                         "type": "minimax"}},
            {"key": "vvae", "type": "VAELoader", "pos": (0, 3),
             "widgets": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
            {"key": "avae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
            # The video VAE encodes any keyframe here, so this node needs it even
            # on the text-only path where both image slots stay empty.
            # The family convention is a structured prompt, not a caption: a look
            # line, a scene overview, a timed storyboard covering the whole clip,
            # a camera line in the vendor's own vocabulary, an audio line, and the
            # exclusions folded into the positive. Dialogue goes in the <d> speaker
            # tag, which holds only the language tag and the spoken words.
            {"key": "cond", "type": "MiniMaxH3ImageToVideo", "pos": (1, 2),
             "widgets": {"prompt":
                         "Realistic live-action cinematic look, craft documentary: "
                         "practical film photography, a glassblower's studio at "
                         "night, anamorphic lens, shallow depth of field, warm "
                         "furnace light against cold blue windows, fine film grain, "
                         "dust drifting in the air, restrained grading.\n\n"
                         "Scene overview: a glassblower turns a glowing gather of "
                         "molten glass on a blowpipe at the furnace mouth, shapes it "
                         "with wet folded paper, and lifts the finished bowl into "
                         "the light. One continuous craft moment, calm and "
                         "precise.\n\n"
                         "Storyboard (each shot its own scene, clean cuts):\n"
                         "[0s-1.5s] Shot 1: close on the furnace mouth, orange light "
                         "spilling out, the blowpipe entering frame and turning "
                         "steadily.\n"
                         "[1.5s-3s] Shot 2: medium side angle at the bench, forearms "
                         "rolling the pipe on the rails, the gather glowing white at "
                         "its core. The glassblower, a calm low voice (S1), says "
                         "without looking up: <d>[English] Keep it turning, or it "
                         "falls.</d>\n"
                         "[3s-4s] Shot 3: close on wet folded paper pressed to the "
                         "glass, steam bursting off the surface, the shape tightening "
                         "under the hand.\n"
                         "[4s-5s] Shot 4: the finished bowl lifted toward the window, "
                         "cold daylight passing through the amber wall of the glass, "
                         "holding.\n\n"
                         "Camera: shot 1 pushes in with small amplitude at slow "
                         "speed, shot 2 holds a static shot, shot 3 tracks with the "
                         "hands, shot 4 tilts up with small amplitude.\n\n"
                         "Audio: the low roar of the furnace under everything, the "
                         "steady scrape of the pipe on the bench rails, a sharp hiss "
                         "of steam at 3s, one soft chime as the bowl settles at 4.5s, "
                         "a sparse low string bed throughout.\n\n"
                         "No text, subtitles, logos or watermarks, no cartoon or CG "
                         "rendering, keep the live-action texture.",
                         "width": 1344, "height": 768, "length": 124},
             "wire": {"clip": ("clip", 0), "vae": ("vvae", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (2, 2),
             "widgets": {"text": ""}, "wire": {"clip": ("clip", 0)}},
            # Keep width/height/length equal to the conditioning node's: they
            # describe the same packed sequence twice.
            {"key": "latent", "type": "EmptyMiniMaxH3LatentAV", "pos": (2, 3),
             "widgets": {"width": 1344, "height": 768, "length": 124}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 1.0, "sampler_name": "res_multistep"},
             "wire": {"model": ("unet", 0), "positive": ("cond", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vdec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vvae", 0)}},
            {"key": "adec", "type": "VAEDecodeAudio", "pos": (4, 2),
             "wire": {"samples": ("ks", 0), "vae": ("avae", 0)}},
            {"key": "simg", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_minimax_h3"},
             "wire": {"images": ("vdec", 0)}},
            {"key": "saud", "type": "SaveAudioAdvanced", "pos": (5, 2),
             "widgets": {"filename_prefix": "audio/dgx_monarch_minimax_h3",
                         "format": "flac"},
             "wire": {"audio": ("adec", 0)}},
        ],
    },
    "dgx-monarch-minimax-h3-guide": {
        "title": "MiniMax H3 with a guide anchored mid video, PNG frames plus separate FLAC audio",
        "graph_id": "minimax-h3-with-a-guide-anchored-mid-video",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "MiniMax H3 with an image anchored partway through the video. Add "
             "Guide for MiniMax H3 pins a still or a clip at any frame of the "
             "target, not only the first "
             "and last frames the image-to-video node reaches. Chain several of "
             "these nodes to anchor several frames; each takes the conditioning "
             "from the one "
             "before it. frame_idx counts pixel frames from the start, and a "
             "negative value counts back from the end. A multi-frame image batch is "
             "anchored as a clip and cropped to the model's legal clip lengths (5, "
             "22, 39 and so on); a batch under 5 frames uses its first image only. To "
             "anchor a soundtrack starting at the same frame, connect audio_vae and "
             "an audio input instead. The guide adds condition rows to the sequence "
             "the workers split, so it costs memory: a clip charges a whole frame "
             "grid per latent frame, which the capacity preflight prices before the "
             "model loads. The guide also encodes through the video VAE first, and "
             "that encode is what runs out on a 121.6 GiB box: on 2026-08-14 it took "
             "13.6 GiB for one frame at this canvas and over 94 GiB for five, which "
             "never completed. Load Image names its file, so the preflight opens it "
             "and counts frames: one frame renders, an animated file or a video is "
             "refused, and a real clip needs a smaller canvas "
             "(docs/TROUBLESHOOTING.md #82 and #83). Point Load Image at your own "
             "still; the shipped filename is ComfyUI's stock sample. Any node "
             "between the loader and the guide hides the file, so nothing is proved "
             "and the clip charge stands. 1344x768, 124 frames at 24 fps, 20 steps "
             "at cfg 1.0, because the released checkpoints are CFG distilled. "
             "Width, height and length stand on two nodes, MiniMax H3 Image to "
             "Video and Empty MiniMax H3 AV Latent: change them on both, because "
             "the sampler takes the second node's latent. Comfy caps this DiT at "
             "batch 1, so cfg-parallel and data-parallel refuse. "
             "Expects "
             "minimax_h3_fl2va_pruned_int8_convrot.safetensors in "
             "models/diffusion_models, qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors in "
             "models/text_encoders, and minimax_h3_video_vae_fp16.safetensors plus "
             "minimax_h3_audio_vae_fp32.safetensors in models/vae. " + GATE},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                         "type": "minimax"}},
            {"key": "vvae", "type": "VAELoader", "pos": (0, 3),
             "widgets": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
            {"key": "avae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
            {"key": "image", "type": "LoadImage", "pos": (0, 5),
             "widgets": {"image": "example.png", "upload": "image"}},
            # Same structured shape as the text to video template, written so the
            # middle beat sits at 2.5s to 3.5s: frame_idx 62 is 2.58 s into a 124
            # frame clip, so the anchored still has a described moment to pin.
            {"key": "cond", "type": "MiniMaxH3ImageToVideo", "pos": (1, 2),
             "widgets": {"prompt":
                         "Realistic live-action cinematic look, nature short: "
                         "practical film photography, a shallow mountain stream in "
                         "late autumn, anamorphic lens, shallow depth of field, low "
                         "golden sun through bare branches, fine film grain, cool "
                         "shadows against warm highlights.\n\n"
                         "Scene overview: a paper lantern set adrift on the stream "
                         "floats downstream, catches for a moment against a mossy "
                         "stone at the middle of the clip, then turns free and "
                         "carries on out of frame.\n\n"
                         "Storyboard (each shot its own scene, clean cuts):\n"
                         "[0s-2.5s] Shot 1: low over the water, the lantern drifting "
                         "toward camera, its candle steady, fallen leaves turning on "
                         "the surface beside it.\n"
                         "[2.5s-3.5s] Shot 2: the lantern meets a mossy stone and "
                         "holds there, the flame leaning, water folding around the "
                         "wet paper.\n"
                         "[3.5s-5s] Shot 3: the current lifts it free, it turns once "
                         "and slides away downstream into the low sun, going "
                         "small.\n\n"
                         "Camera: shot 1 tracks with the lantern at slow speed, shot "
                         "2 holds a static shot, shot 3 pulls out with small "
                         "amplitude.\n\n"
                         "Audio: running water throughout, close and shallow, a soft "
                         "knock as the lantern meets the stone at 2.6s, wind moving "
                         "through dry leaves, a single sustained low note under the "
                         "last two seconds.\n\n"
                         "No text, subtitles, logos or watermarks, no cartoon or CG "
                         "rendering, keep the live-action texture.",
                         "width": 1344, "height": 768, "length": 124},
             "wire": {"clip": ("clip", 0), "vae": ("vvae", 0)}},
            # Keep width, height and length equal to the conditioning node's: both
            # describe the same packed sequence. Add Guide reads them off this latent
            # to resolve frame_idx and to size the guide.
            {"key": "latent", "type": "EmptyMiniMaxH3LatentAV", "pos": (2, 3),
             "widgets": {"width": 1344, "height": 768, "length": 124}},
            {"key": "guide", "type": "MiniMaxH3AddGuide", "pos": (2, 4),
             "widgets": {"frame_idx": 62},
             "wire": {"positive": ("cond", 0), "vae": ("vvae", 0),
                      "latent": ("latent", 0), "image": ("image", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (2, 2),
             "widgets": {"text": ""}, "wire": {"clip": ("clip", 0)}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 1.0, "sampler_name": "res_multistep"},
             "wire": {"model": ("unet", 0), "positive": ("guide", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vdec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vvae", 0)}},
            {"key": "adec", "type": "VAEDecodeAudio", "pos": (4, 2),
             "wire": {"samples": ("ks", 0), "vae": ("avae", 0)}},
            {"key": "simg", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_minimax_h3_guide"},
             "wire": {"images": ("vdec", 0)}},
            {"key": "saud", "type": "SaveAudioAdvanced", "pos": (5, 2),
             "widgets": {"filename_prefix": "audio/dgx_monarch_minimax_h3_guide",
                         "format": "flac"},
             "wire": {"audio": ("adec", 0)}},
        ],
    },
    "dgx-monarch-wan-t2v": {
        "title": "Wan text to video",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Wan 2.1 text to video at 832x480, 81 frames (about 5 s at 16 fps), "
             "20 steps at cfg 5.0 with uni_pc, the solver both official Wan 2.1 "
             "sources use. Wan's own defaults for this 14B checkpoint are 50 steps "
             "and shift 5.0; this graph runs 20 steps at shift 8.0, the shift of "
             "ComfyUI's graph for the 1.3B checkpoint. "
             "auto splits the token sequence, not the CFG batch, on "
             "this family (docs/MODELS.md) and runs the same graph on one Spark "
             "when no cluster.toml is configured. The SD3 sampling shift is render "
             "math on the resident model, so it goes through Model Sampling SD3 "
             "(DGX Monarch); the stock patch node cannot take a mesh model. Wan "
             "2.2's 14B mixture of experts is two checkpoints on one denoise "
             "schedule: open dgx-monarch-wan22-t2v or dgx-monarch-wan22-i2v "
             "instead of rebuilding this graph by hand, because those also run a "
             "different sampling shift and a second sampler stage. " + FRAMES + " " +
             GATE + " Expects wan2.1_t2v_14B_fp8_scaled.safetensors in "
             "models/diffusion_models, umt5_xxl_fp8_e4m3fn_scaled.safetensors in "
             "models/text_encoders, and wan_2.1_vae.safetensors in models/vae. " +
             DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "wan2.1_t2v_14B_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "shift", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 0),
             "widgets": {"shift": 8.0}, "wire": {"model": ("unet", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "wan"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "a paper lantern drifting over a quiet harbour at "
                                 "night, reflections on the water, slow drift"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "blurry, low quality, static, watermark, text, "
                                 "distorted"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptyHunyuanLatentVideo", "pos": (2, 3),
             "widgets": {"width": 832, "height": 480, "length": 81, "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             # sampler_name is explicit: the generator's comfy stub lists only
             # euler, so an omitted value ships euler with no error.
             "widgets": {"steps": 20, "cfg": 5.0, "sampler_name": "uni_pc"},
             "wire": {"model": ("shift", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "wan_2.1_vae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_wan_t2v"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-wan21-i2v": {
        "title": "Wan 2.1 image to video",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Wan 2.1 image to video at 832x480, 81 frames (about 5 s at 16 fps), "
             "20 steps at cfg 6.0 with uni_pc. Point Load Image at your own first "
             "frame; the shipped filename is a placeholder. WanImageToVideo "
             "resizes the still to the widget size through a center crop, so keep "
             "the aspect ratio close, and write the prompt about what moves, "
             "because the subject comes from the image. That node encodes the "
             "frame into concat conditioning on both the positive and the "
             "negative, so neither may bypass it, and it builds the latent itself, "
             "so the graph has no Empty latent node. CLIP Vision Encode at crop "
             "none carries the same frame into the replicated cross-attention "
             "context, which Wan 2.1 image to video uses and Wan 2.2 image to video "
             "drops. auto splits the token sequence, not the CFG batch, on this "
             "family (docs/MODELS.md), so cfg above 1.0 changes quality and never "
             "adds a rank, and the same graph runs on one Spark when no "
             "cluster.toml is configured. The SD3 sampling shift is render math on "
             "the resident model, so it goes through Model Sampling SD3 (DGX "
             "Monarch); the stock patch node cannot take a mesh model. For the "
             "720p tier load wan2.1_i2v_720p_14B_fp8_scaled.safetensors and raise "
             "the canvas to match. The uly2+fsdp capacity preset is for a file too "
             "large to fit resident, such as the BF16 file, "
             "wan2.1_i2v_480p_14B_bf16.safetensors, with weight_dtype set to bf16 on "
             "the loader, since ComfyUI runs Wan in fp16 by default and FSDP refuses a "
             "bf16 file that loads as fp16; FSDP shards FP8 and INT8 files as stored "
             "bytes too. The scoped HW "
             "evidence covers the FP8-scaled auto/Ulysses 81-frame path: cold and "
             "warm renders completed (docs/MODELS.md). It does not cover this BF16 capacity "
             "variant, other quantizations, FSDP or unlisted workflows. " + FRAMES + " " +
             GATE + " Expects wan2.1_i2v_480p_14B_fp8_scaled.safetensors in "
             "models/diffusion_models, umt5_xxl_fp8_e4m3fn_scaled.safetensors in "
             "models/text_encoders, wan_2.1_vae.safetensors in models/vae, and "
             "clip_vision_h.safetensors in models/clip_vision. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "wan2.1_i2v_480p_14B_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "shift", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 0),
             "widgets": {"shift": 8.0}, "wire": {"model": ("unet", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "wan"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "a market stall at first light, steam curling from "
                                 "a copper pot, the striped awning lifting in a slow "
                                 "breeze, crates of fruit catching warm low sun, a "
                                 "slow cinematic push-in, gentle natural motion, "
                                 "shallow depth of field"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "blurry, low quality, static, watermark, text, "
                                 "distorted"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "wan_2.1_vae.safetensors"}},
            {"key": "cvl", "type": "CLIPVisionLoader", "pos": (0, 5),
             "widgets": {"clip_name": "clip_vision_h.safetensors"}},
            {"key": "image", "type": "LoadImage", "pos": (0, 6),
             "widgets": {"image": "example.png", "upload": "image"}},
            # crop none matches every official Wan 2.1 i2v source. The default,
            # center, would crop the frame square for CLIP Vision and cut edges
            # the 832x480 canvas keeps.
            {"key": "cve", "type": "CLIPVisionEncode", "pos": (1, 5),
             "widgets": {"crop": "none"},
             "wire": {"clip_vision": ("cvl", 0), "image": ("image", 0)}},
            # Width, height and length live here instead of on an Empty latent
            # node: this node builds the latent. It also writes concat_latent_image
            # and concat_mask onto both conditionings, so the negative has to come
            # through it too; a negative wired straight to the sampler reaches the
            # model with zeros in those channels and changes the render.
            {"key": "i2v", "type": "WanImageToVideo", "pos": (2, 3),
             "widgets": {"width": 832, "height": 480, "length": 81, "batch_size": 1},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0),
                      "vae": ("vae", 0), "clip_vision_output": ("cve", 0),
                      "start_image": ("image", 0)}},
            # sampler_name is explicit for the reason the Wan text to video graph gives.
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 6.0, "sampler_name": "uni_pc"},
             "wire": {"model": ("shift", 0), "positive": ("i2v", 0),
                      "negative": ("i2v", 1), "latent_image": ("i2v", 2)}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_wan21_i2v"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-wan-animate2": {
        "title": "Wan-Animate 2 motion transfer",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use",
                         "slab_weights": "off", "lora_low_rss": "off"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Wan-Animate 2 Base motion transfer: one 81-frame chunk. The visible "
             "Upscale Image node alone sets the output size; it defaults "
             "to portrait 480x832 for portrait reference and driving media. For a "
             "landscape character and driving clip, set it to 832x480 and use a "
             "landscape reference. Load Video is the driving motion and Load Image "
             "is the reference character; the reference prompt describes appearance "
             "and the pose prompt describes the driving action. Animate2 "
             "conditioning requires both CLIP Vision encodes and both prompt paths. "
             "Upscale Image resizes the raw driving frames to this canvas before "
             "the native conditioner reads them; it crops a clip of another shape "
             "from the centre, as ComfyUI's blueprint does, and stretches "
             "nothing. The export uses the loaded video's FPS, so playback speed "
             "does "
             "not change. For a longer clip, load a driving video of more than 81 "
             "frames and copy WanAnimate2ToVideo, the KSampler, Trim Video Latent "
             "and VAE Decode with their links. Wire this chunk's decoded frames "
             "to the copy's continue_motion and this WanAnimate2ToVideo's "
             "video_frame_offset output to the copy's input of that name. The "
             "copy starts on this chunk's last frame, so put Get Image from Batch "
             "(batch_index 1, length 4096) after the copy's VAE Decode, join the "
             "two parts with Batch Images and feed the result to the one Create "
             "Video. One Queue press then renders both parts, 161 frames, and the "
             "sound runs from the start of the driving video. Each further copy "
             "adds a chunk less its first frame. "
             "This is the current ComfyUI Base blueprint recipe: the supplied "
             "LightX2V LoRA at 1.0, LCM, six steps, and the serialized DGX SD3 shift "
             "5.0. The sampler needs cfg=1.0, which here applies no CFG guidance. The "
             "template defaults to the official INT8 ConvRot DiT to lower model "
             "memory; the Base-quality and Distilled templates keep their BF16 "
             "defaults. The distributed model stays resident after decode, so later "
             "renders reuse it. This recipe uses ordinary weight and LoRA residency, "
             "with slab and low-RSS off; the warm tests do not cover them. " + NO_FIRST_USE_GATE + " Stock "
             "WanAnimate2Cache and stock model-patch nodes take MODEL, not "
             "DGXM_MODEL, so cache stays off here. See docs/MODELS.md for the "
             "measured Base and Distilled BF16 recipes and the accelerated "
             "BF16/INT8+LightX2V six-step recipes. The separate Wan-Animate 2 "
             "memory-saver template recycles actors before decode, for when lower "
             "memory use is worth reloading the model later. Unlisted settings, "
             "broader continuation, cache, first-use LoRA, slab/low-RSS, FSDP, ring, "
             "and background replacement have no passing reference comparison. Expects "
             "wan_animate_2_int8_convrot.safetensors in models/diffusion_models, "
             "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors in "
             "models/loras, umt5_xxl_fp8_e4m3fn_scaled.safetensors in "
             "models/text_encoders, clip_vision_h.safetensors in models/clip_vision, "
             "and Wan2_1_VAE_bf16.safetensors in models/vae. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "wan_animate_2_int8_convrot.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "lora", "type": "DGXMonarchLoraLoader", "pos": (2, 0),
             "widgets": {"lora_name": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
                         "strength_model": 1.0}, "wire": {"model": ("unet", 0)}},
            {"key": "shift", "type": "DGXMonarchModelSamplingSD3", "pos": (3, 0),
             "widgets": {"shift": 5.0}, "wire": {"model": ("lora", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "a dancer in an indigo jacket, cinematic natural light, detailed fabric"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "blur, low quality, distorted anatomy, watermark, text"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "pose", "type": "CLIPTextEncode", "pos": (1, 4),
             "widgets": {"text": "a dancer makes a smooth turn, then steps forward with expressive arms"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 5),
             "widgets": {"vae_name": "Wan2_1_VAE_bf16.safetensors"}},
            {"key": "vision", "type": "CLIPVisionLoader", "pos": (0, 6),
             "widgets": {"clip_name": "clip_vision_h.safetensors"}},
            {"key": "reference", "type": "LoadImage", "pos": (0, 7),
             "widgets": {"image": "wan_animate2_reference.png", "upload": "image"}},
            {"key": "driving", "type": "LoadVideo", "pos": (0, 8),
             "widgets": {"file": "wan_animate2_driving.mp4", "upload": "image"}},
            {"key": "parts", "type": "GetVideoComponents", "pos": (1, 8),
             "wire": {"video": ("driving", 0)}},
            {"key": "driving_scale", "type": "ImageScale", "pos": (1, 9),
             "widgets": {"upscale_method": "lanczos", "width": 480, "height": 832,
                         "crop": "center"}, "wire": {"image": ("parts", 0)}},
            {"key": "canvas", "type": "GetImageSize", "pos": (2, 9),
             "wire": {"image": ("driving_scale", 0)}},
            {"key": "ref_vision", "type": "CLIPVisionEncode", "pos": (1, 6),
             "widgets": {"crop": "none"},
             "wire": {"clip_vision": ("vision", 0), "image": ("ref_scale", 0)}},
            {"key": "pose_first", "type": "ImageFromBatch", "pos": (2, 8),
             "widgets": {"batch_index": 0, "length": 1}, "wire": {"image": ("driving_scale", 0)}},
            {"key": "pose_vision", "type": "CLIPVisionEncode", "pos": (2, 6),
             "widgets": {"crop": "none"},
             "wire": {"clip_vision": ("vision", 0), "image": ("pose_first", 0)}},
            {"key": "animate", "type": "WanAnimate2ToVideo", "pos": (3, 3),
             "widgets": {"width": 480, "height": 832, "length": 81, "batch_size": 1,
                         "video_frame_offset": 0, "pose_strength": 1.0,
                         "pose_start_percent": 0.0, "pose_end_percent": 1.0,
                         "reference_image_strength": 1.0},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0), "vae": ("vae", 0),
                      "width": ("canvas", 0), "height": ("canvas", 1),
                      "reference_image": ("reference", 0), "pose_video": ("driving_scale", 0),
                      "clip_vision_output": ("ref_vision", 0), "positive_pose": ("pose", 0),
                      "clip_vision_output_pose": ("pose_vision", 0)}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (4, 2),
             "widgets": {"steps": 6, "cfg": 1.0, "sampler_name": "lcm", "scheduler": "simple"},
             "wire": {"model": ("shift", 0), "positive": ("animate", 0),
                      "negative": ("animate", 1), "latent_image": ("animate", 2)}},
            {"key": "trim", "type": "TrimVideoLatent", "pos": (5, 2),
             "wire": {"samples": ("ks", 0), "trim_amount": ("animate", 3)}},
            {"key": "dec", "type": "VAEDecode", "pos": (6, 2),
             "wire": {"samples": ("trim", 0), "vae": ("vae", 0)}},
            {"key": "video", "type": "CreateVideo", "pos": (7, 2),
             "widgets": {"bit_depth": 8, "color_space": "sRGB", "codec": "none"},
             "wire": {"images": ("dec", 0), "audio": ("parts", 1), "fps": ("parts", 2)}},
            {"key": "save", "type": "SaveVideo", "pos": (8, 2),
             "widgets": {"filename_prefix": "video/dgx_monarch_wan_animate2", "format": "auto", "codec": "auto"},
             "wire": {"video": ("video", 0)}},
            # The conditioner crops the reference to the canvas for its latent; CLIP
            # Vision has to see that same cut, as in ComfyUI's blueprint.
            {"key": "ref_scale", "type": "ImageScale", "pos": (1, 7),
             "title": "Crop Reference to Canvas",
             "widgets": {"upscale_method": "area", "width": 480, "height": 832,
                         "crop": "center"},
             "wire": {"image": ("reference", 0), "width": ("canvas", 0),
                      "height": ("canvas", 1)}},
        ],
    },
    "dgx-monarch-wan-animate2-distilled": {
        "title": "Wan-Animate 2 Distilled motion transfer",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use",
                         "slab_weights": "off", "lora_low_rss": "off"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Wan-Animate 2 Distilled motion transfer: one 81-frame chunk. The "
             "visible Upscale Image node defaults to portrait 480x832 for "
             "portrait reference and driving media; for a landscape composition, use "
             "832x480 with landscape media. Use your own raw driving video and "
             "reference image. The generation and pose prompts, the reference CLIP "
             "Vision encode and the CLIP Vision encode of the driving clip's first "
             "frame all stay in the native conditioning. Upscale Image resizes "
             "the driving frames before the native node reads them and crops a "
             "clip of another shape from the centre. The export takes the loaded "
             "driving video's "
             "FPS. "
             "For a longer clip, copy WanAnimate2ToVideo, the KSampler, Trim "
             "Video Latent and VAE Decode with their links, wire this chunk's "
             "decoded frames to the copy's continue_motion and this chunk's "
             "video_frame_offset output to the copy's input, take the doubled "
             "first frame off the copy's frames with Get Image from Batch "
             "(batch_index 1, length 4096), and join the parts with Batch Images "
             "before the one Create Video. This is the pinned ComfyUI Distilled "
             "blueprint recipe: ten LCM steps, no LightX2V LoRA, and the serialized "
             "DGX SD3 shift 5.0. cfg=1.0 fills the sampler input and adds no CFG "
             "guidance. Cache stays off because native MODEL cache and patch nodes "
             "cannot take DGXM_MODEL. See docs/MODELS.md for the measured Base and "
             "Distilled BF16 recipes and the accelerated INT8+LightX2V six-step "
             "recipe. Unlisted settings, broader continuation, cache, first-use "
             "LoRA, slab/low-RSS, FSDP, ring, and background replacement remain "
             "without a passing reference comparison. This template ships slab and low-RSS off. " + NO_FIRST_USE_GATE +
             " Expects wan_animate_2_distill_bf16.safetensors in models/diffusion_models, "
             "umt5_xxl_fp8_e4m3fn_scaled.safetensors in models/text_encoders, "
             "clip_vision_h.safetensors in models/clip_vision, and "
             "Wan2_1_VAE_bf16.safetensors in models/vae. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "wan_animate_2_distill_bf16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "shift", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 0),
             "widgets": {"shift": 5.0}, "wire": {"model": ("unet", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "a dancer in an indigo jacket, cinematic natural light, detailed fabric"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "blur, low quality, distorted anatomy, watermark, text"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "pose", "type": "CLIPTextEncode", "pos": (1, 4),
             "widgets": {"text": "a dancer makes a smooth turn, then steps forward with expressive arms"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 5),
             "widgets": {"vae_name": "Wan2_1_VAE_bf16.safetensors"}},
            {"key": "vision", "type": "CLIPVisionLoader", "pos": (0, 6),
             "widgets": {"clip_name": "clip_vision_h.safetensors"}},
            {"key": "reference", "type": "LoadImage", "pos": (0, 7),
             "widgets": {"image": "wan_animate2_reference.png", "upload": "image"}},
            {"key": "driving", "type": "LoadVideo", "pos": (0, 8),
             "widgets": {"file": "wan_animate2_driving.mp4", "upload": "image"}},
            {"key": "parts", "type": "GetVideoComponents", "pos": (1, 8),
             "wire": {"video": ("driving", 0)}},
            {"key": "driving_scale", "type": "ImageScale", "pos": (1, 9),
             "widgets": {"upscale_method": "lanczos", "width": 480, "height": 832,
                         "crop": "center"}, "wire": {"image": ("parts", 0)}},
            {"key": "canvas", "type": "GetImageSize", "pos": (2, 9),
             "wire": {"image": ("driving_scale", 0)}},
            {"key": "ref_vision", "type": "CLIPVisionEncode", "pos": (1, 6),
             "widgets": {"crop": "none"},
             "wire": {"clip_vision": ("vision", 0), "image": ("ref_scale", 0)}},
            {"key": "pose_first", "type": "ImageFromBatch", "pos": (2, 8),
             "widgets": {"batch_index": 0, "length": 1}, "wire": {"image": ("driving_scale", 0)}},
            {"key": "pose_vision", "type": "CLIPVisionEncode", "pos": (2, 6),
             "widgets": {"crop": "none"},
             "wire": {"clip_vision": ("vision", 0), "image": ("pose_first", 0)}},
            {"key": "animate", "type": "WanAnimate2ToVideo", "pos": (3, 3),
             "widgets": {"width": 480, "height": 832, "length": 81, "batch_size": 1,
                         "video_frame_offset": 0, "pose_strength": 1.0,
                         "pose_start_percent": 0.0, "pose_end_percent": 1.0,
                         "reference_image_strength": 1.0},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0), "vae": ("vae", 0),
                      "width": ("canvas", 0), "height": ("canvas", 1),
                      "reference_image": ("reference", 0), "pose_video": ("driving_scale", 0),
                      "clip_vision_output": ("ref_vision", 0), "positive_pose": ("pose", 0),
                      "clip_vision_output_pose": ("pose_vision", 0)}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (4, 2),
             "widgets": {"steps": 10, "cfg": 1.0, "sampler_name": "lcm", "scheduler": "simple"},
             "wire": {"model": ("shift", 0), "positive": ("animate", 0),
                      "negative": ("animate", 1), "latent_image": ("animate", 2)}},
            {"key": "trim", "type": "TrimVideoLatent", "pos": (5, 2),
             "wire": {"samples": ("ks", 0), "trim_amount": ("animate", 3)}},
            {"key": "dec", "type": "VAEDecode", "pos": (6, 2),
             "wire": {"samples": ("trim", 0), "vae": ("vae", 0)}},
            {"key": "video", "type": "CreateVideo", "pos": (7, 2),
             "widgets": {"bit_depth": 8, "color_space": "sRGB", "codec": "none"},
             "wire": {"images": ("dec", 0), "audio": ("parts", 1), "fps": ("parts", 2)}},
            {"key": "save", "type": "SaveVideo", "pos": (8, 2),
             "widgets": {"filename_prefix": "video/dgx_monarch_wan_animate2_distilled", "format": "auto", "codec": "auto"},
             "wire": {"video": ("video", 0)}},
            # The conditioner crops the reference to the canvas for its latent; CLIP
            # Vision has to see that same cut, as in ComfyUI's blueprint.
            {"key": "ref_scale", "type": "ImageScale", "pos": (1, 7),
             "title": "Crop Reference to Canvas",
             "widgets": {"upscale_method": "area", "width": 480, "height": 832,
                         "crop": "center"},
             "wire": {"image": ("reference", 0), "width": ("canvas", 0),
                      "height": ("canvas", 1)}},
        ],
    },
    "dgx-monarch-wan22-t2v": {
        "title": "Wan 2.2 text to video",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Wan 2.2 text to video at 832x480, 81 frames (about 5 s at 16 fps), on "
             "the 14B mixture of experts: 20 steps at cfg 3.5 split at step 10, the "
             "high-noise checkpoint first and the low-noise one second, with sampling "
             "shift 5.0 on both stages. Each stage is its own render against a store "
             "that holds one base per slot, so a queue run loads the high-noise "
             "checkpoint, drops it, and loads the low-noise one; the second stage "
             "continues from the leftover noise the first returns. auto splits the "
             "token sequence, not the CFG batch, on this family (docs/MODELS.md), "
             "and this canvas is 32760 tokens per stream, which halves with no pad. "
             "Both loaders set weight_dtype to bf16, because the row behind this "
             "template covers the BF16 high/low pair and leaves FP8 unclaimed; the "
             "official example ships "
             "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors and "
             "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors at the default dtype "
             "instead, which is half the download and leaves every number above "
             "unchanged. For the four-step lightx2v path, add a Load LoRA (DGX "
             "Monarch) node after each Load Diffusion Model (DGX Monarch) with "
             "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors and "
             "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors at strength "
             "1.0, then set 4 steps split at 2 and cfg 1.0. When you change the "
             "steps, change them on both stages, set end_at_step of the "
             "high-noise stage and start_at_step of the low-noise stage to half "
             "of them, and end_at_step of the low-noise stage to all of them. " + FRAMES +
             " " + GATE + " Expects wan2.2_t2v_high_noise_14B_fp16.safetensors plus "
             "wan2.2_t2v_low_noise_14B_fp16.safetensors in models/diffusion_models, "
             "umt5_xxl_fp8_e4m3fn_scaled.safetensors in models/text_encoders, and "
             "wan_2.1_vae.safetensors in models/vae. " + DERIVED},
            # Two loaders, one Init: the MoE's high-noise and low-noise experts are
            # two checkpoints on one denoise schedule, not a base and a refiner.
            {"key": "high", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "wan2.2_t2v_high_noise_14B_fp16.safetensors",
                         "weight_dtype": "bf16"},
             "wire": {"mesh": ("init", 0)}},
            # The SD3 sampling shift patches the resident model, so it goes through
            # the DGX Monarch node; each stage patches its own model at 5.0.
            {"key": "hshift", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 0),
             "widgets": {"shift": 5.0}, "wire": {"model": ("high", 0)}},
            {"key": "low", "type": "DGXMonarchUNETLoader", "pos": (1, 1),
             "widgets": {"unet_name": "wan2.2_t2v_low_noise_14B_fp16.safetensors",
                         "weight_dtype": "bf16"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "lshift", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 1),
             "widgets": {"shift": 5.0}, "wire": {"model": ("low", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "wan"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "Two anthropomorphic cats in comfy boxing gear and "
                                 "bright gloves fight intensely on a spotlighted "
                                 "stage."},
             "wire": {"clip": ("clip", 0)}},
            # Wan ships its negative as one Chinese boilerplate string and both
            # official 14B templates carry it; this is that string verbatim. The
            # text to video variant keeps the tail the image to video one drops.
            # RUF001 flags the full-width commas as lookalikes of ASCII; they are
            # the real characters.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text":
                         "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，"  # noqa: RUF001
                         "画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"  # noqa: RUF001
                         "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"  # noqa: RUF001
                         "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"  # noqa: RUF001
                         "三条腿，背景人很多，倒着走，裸露，NSFW"},  # noqa: RUF001
             "wire": {"clip": ("clip", 0)}},
            # 832x480 with 81 frames is 21 latent frames over a /16 token grid:
            # 21 * 30 * 52 = 32760 rows, even, so neither rank attends a pad row.
            {"key": "latent", "type": "EmptyHunyuanLatentVideo", "pos": (2, 3),
             "widgets": {"width": 832, "height": 480, "length": 81, "batch_size": 1}},
            # High stage: adds the noise, stops at the boundary and hands the
            # leftover noise on. Its end_at_step and the low stage's start_at_step
            # are the same number, and both stages carry the full step count.
            {"key": "ks_high", "type": "DGXMonarchKSamplerAdvanced", "pos": (3, 0),
             "widgets": {"add_noise": "enable", "steps": 20, "cfg": 3.5,
                         "sampler_name": "euler", "scheduler": "simple",
                         "start_at_step": 0, "end_at_step": 10,
                         "return_with_leftover_noise": "enable"},
             "wire": {"model": ("hshift", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            # Low stage: takes the high stage's latent, adds no noise of its own and
            # finishes the schedule. end_at_step is written as the step count rather
            # than left at the node's 10000 default, matching the official graph.
            {"key": "ks_low", "type": "DGXMonarchKSamplerAdvanced", "pos": (3, 1), "idle_seed": True,
             "widgets": {"add_noise": "disable", "steps": 20, "cfg": 3.5,
                         "sampler_name": "euler", "scheduler": "simple",
                         "start_at_step": 10, "end_at_step": 20,
                         "return_with_leftover_noise": "disable"},
             "wire": {"model": ("lshift", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("ks_high", 0)}},
            # The 14B checkpoints use the Wan 2.1 VAE; wan2.2_vae.safetensors
            # belongs to the 5B TI2V model.
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "wan_2.1_vae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks_low", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_wan22_t2v"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-wan22-i2v": {
        "title": "Wan 2.2 image to video",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Wan 2.2 image to video at 640x640, 81 frames (about 5 s at 16 fps). "
             "The 14B mixture of experts is two checkpoints on one schedule: the "
             "high-noise stage runs steps 0 to 10 and hands its leftover noise to "
             "the low-noise stage, which finishes 10 to 20, both at cfg 3.5 with "
             "euler, simple, and SD3 sampling shift 5.0. Each stage is its own "
             "render, and the one-base-per-slot store drops one checkpoint to load "
             "the other, so one queue run loads twice (docs/MODELS.md). auto splits "
             "the token sequence, not the CFG batch, on this family and runs the "
             "same graph on one Spark when no cluster.toml is configured; 640x640 "
             "with 21 latent frames gives 33600 tokens per stream, which halves at "
             "world 2 with no pad. Point Load Image at your own first frame, because "
             "the shipped filename is a placeholder, and leave clip_vision_output "
             "empty: Wan 2.2 image to video needs no CLIP Vision encode. For the "
             "four-step lightx2v path, add a Load LoRA (DGX Monarch) node after each "
             "Load Diffusion Model (DGX Monarch) with "
             "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors and "
             "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors from "
             "models/loras at strength 1.0, then set 4 steps split at 2 and cfg "
             "1.0, and leave sampler, scheduler and shift alone. When you change "
             "the steps, change them on both stages, set end_at_step of the "
             "high-noise stage and start_at_step of the low-noise stage to half "
             "of them, and end_at_step of the low-noise stage to all of them. Two "
             "recipes "
             "have a hardware record, each its own: that four-step path at "
             "640x640 with 17 decoded frames, and an FP8-scaled high and low pair "
             "without a LoRA, as in this graph, whose 81 decoded one-step frames "
             "matched a local reference. " + FRAMES + " " +
             GATE + " Expects wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors plus "
             "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors in "
             "models/diffusion_models, umt5_xxl_fp8_e4m3fn_scaled.safetensors in "
             "models/text_encoders, and wan_2.1_vae.safetensors in models/vae. " +
             DERIVED},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "wan"}},
            {"key": "image", "type": "LoadImage", "pos": (0, 3),
             "widgets": {"image": "example.png", "upload": "image"}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "wan_2.1_vae.safetensors"}},
            # Two checkpoints, one Init: the store swaps the resident base between
            # the two sampler stages.
            {"key": "unet_high", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name":
                         "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "unet_low", "type": "DGXMonarchUNETLoader", "pos": (1, 1),
             "widgets": {"unet_name":
                         "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "the subject holds still while the scene comes alive "
                                 "around it, the camera pushes in slowly and drifts "
                                 "left, soft natural light, gentle atmospheric "
                                 "motion, cinematic depth of field"},
             "wire": {"clip": ("clip", 0)}},
            # This is the Wan negative from the Wan 2.2 text to video graph, cut where
            # the official image to video template cuts it: at the walking backwards
            # clause, with no NSFW tail.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text":
                         "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，"  # noqa: RUF001
                         "画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"  # noqa: RUF001
                         "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"  # noqa: RUF001
                         "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"  # noqa: RUF001
                         "三条腿，背景人很多，倒着走"},  # noqa: RUF001
             "wire": {"clip": ("clip", 0)}},
            # Each expert gets its own shift node at the official 5.0, not the
            # 8.0 the Wan 2.1 template uses.
            {"key": "shift_high", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 0),
             "widgets": {"shift": 5.0}, "wire": {"model": ("unet_high", 0)}},
            {"key": "shift_low", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 1),
             "widgets": {"shift": 5.0}, "wire": {"model": ("unet_low", 0)}},
            # Wan Image To Video builds the latent itself and writes the first frame
            # into both conditionings, so both stages take positive and negative from
            # here. clip_vision_output stays empty: Wan 2.2 i2v needs no CLIP Vision.
            {"key": "cond", "type": "WanImageToVideo", "pos": (2, 3),
             "widgets": {"width": 640, "height": 640, "length": 81, "batch_size": 1},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0),
                      "vae": ("vae", 0), "start_image": ("image", 0)}},
            # The two stages split the schedule as in the Wan 2.2 text to video graph.
            {"key": "ks_high", "type": "DGXMonarchKSamplerAdvanced", "pos": (3, 0),
             "widgets": {"add_noise": "enable", "steps": 20, "cfg": 3.5,
                         "sampler_name": "euler", "scheduler": "simple",
                         "start_at_step": 0, "end_at_step": 10,
                         "return_with_leftover_noise": "enable"},
             "wire": {"model": ("shift_high", 0), "positive": ("cond", 0),
                      "negative": ("cond", 1), "latent_image": ("cond", 2)}},
            {"key": "ks_low", "type": "DGXMonarchKSamplerAdvanced", "pos": (3, 1), "idle_seed": True,
             "widgets": {"add_noise": "disable", "steps": 20, "cfg": 3.5,
                         "sampler_name": "euler", "scheduler": "simple",
                         "start_at_step": 10, "end_at_step": 20,
                         "return_with_leftover_noise": "disable"},
             "wire": {"model": ("shift_low", 0), "positive": ("cond", 0),
                      "negative": ("cond", 1), "latent_image": ("ks_high", 0)}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks_low", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_wan22_i2v"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-wan22-ti2v": {
        "title": "Wan 2.2 TI2V 5B text to video",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Wan 2.2 TI2V 5B at 1280x704, 121 frames (about 5 s at 24 fps), on the one "
             "5B checkpoint: 20 steps at cfg 5.0 with uni_pc on the simple schedule and "
             "sampling shift 8.0, the settings of ComfyUI's own TI2V template, so a stock "
             "render of that template is comparable. As shipped it is text to video. For "
             "image to video, add a Load Image node and wire it to start_image on "
             "Wan22ImageToVideoLatent: that node encodes the image into the first "
             "latent "
             "frame and adds a noise mask that keeps it, and the model then runs that "
             "frame at its own timestep. The 5B model uses the Wan 2.2 VAE, which "
             "compresses 16x in space and 4x in time; the 14B models use the Wan 2.1 VAE. "
             "auto splits the token sequence, not the CFG batch, on this family "
             "(docs/MODELS.md) and runs the same graph on one Spark when no cluster.toml "
             "is configured; 121 frames at 1280x704 are 31 latent frames of 22x40 tokens, "
             "27280 tokens, which halve at world 2 with no pad. VAE Decode runs the whole "
             "clip at once on the driver; to split the decode over the Workers with "
             "worker_vae_decode set to auto, swap it for VAE Decode (Tiled), which gives "
             "different bytes from VAE Decode. Create Video and Save Video write an MP4 at "
             "24 fps. " + GATE + " Expects wan2.2_ti2v_5B_fp16.safetensors in "
             "models/diffusion_models, umt5_xxl_fp8_e4m3fn_scaled.safetensors in "
             "models/text_encoders, and wan2.2_vae.safetensors in models/vae. " +
             DERIVED},
            # One checkpoint, not a high/low pair: the 5B model runs the whole
            # schedule in one sampler stage.
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "wan2.2_ti2v_5B_fp16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "shift", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 0),
             "widgets": {"shift": 8.0}, "wire": {"model": ("unet", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "wan"}},
            # The official TI2V template's prompt and negative, verbatim.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "Low contrast. In a retro 1970s-style subway station, a "
                                 "street musician plays in dim colors and rough textures. "
                                 "He wears an old jacket, playing guitar with focus. "
                                 "Commuters hurry by, and a small crowd gathers to listen. "
                                 "The camera slowly moves right, capturing the blend of "
                                 "music and city noise, with old subway signs and mottled "
                                 "walls in the background."},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text":
                         "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，"  # noqa: RUF001
                         "画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"  # noqa: RUF001
                         "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"  # noqa: RUF001
                         "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"  # noqa: RUF001
                         "三条腿，背景人很多，倒着走"},  # noqa: RUF001
             "wire": {"clip": ("clip", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "wan2.2_vae.safetensors"}},
            # The official graph keeps its Load Image bypassed, so its stock render
            # is text to video; start_image stays unwired here for the same render.
            {"key": "latent", "type": "Wan22ImageToVideoLatent", "pos": (2, 3),
             "widgets": {"width": 1280, "height": 704, "length": 121, "batch_size": 1},
             "wire": {"vae": ("vae", 0)}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 5.0, "sampler_name": "uni_pc",
                         "scheduler": "simple"},
             "wire": {"model": ("shift", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "video", "type": "CreateVideo", "pos": (5, 1),
             "widgets": {"fps": 24.0, "bit_depth": 8, "color_space": "sRGB",
                         "codec": "none"},
             "wire": {"images": ("dec", 0)}},
            {"key": "save", "type": "SaveVideo", "pos": (6, 1),
             "widgets": {"filename_prefix": "video/dgx_monarch_wan22_ti2v",
                         "format": "auto", "codec": "auto"},
             "wire": {"video": ("video", 0)}},
        ],
    },
    "dgx-monarch-wan-flowrvs": {
        "title": "Wan FlowRVS referring video segmentation",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Wan FlowRVS is referring video object segmentation, not video "
             "generation: it takes your clip and a short phrase naming one object "
             "and returns a mask of that object for each frame, here at 832x480 "
             "over 17 frames, one euler step on the simple schedule at cfg 1.0, "
             "starting from the VAE encode of the source frames with no added "
             "noise. ComfyUI ships no example clip, and the one the pack places "
             "under the Load Video filename is a drawn stand-in of 33 frames. For "
             "your own clip, upload it, point the widget at "
             "it, give it at least 17 frames, and keep any frame count you change on "
             "the 4k+1 grid the Wan VAE needs (17, 33, 81; the official example "
             "uses 81). The prompt is a referring expression, so keep it short and "
             "name one object. The negative is the positive zeroed out, because cfg "
             "1.0 evaluates no second branch, and the seed has no effect, because "
             "the sampler discards its noise before the first forward. One Load "
             "VAE serves both ends: the mask VAE keeps the stock Wan encoder and "
             "changes only the decoder, which writes a single channel. So the tail "
             "passes through Convert Image to Mask and Convert Mask to Image before "
             "Save Image. VAE Decode (Tiled) reads this file too and returns the "
             "one channel three times. The official way to present a binary mask or "
             "an overlay is stock Threshold Mask at 0.5 with Image Composite Masked "
             "over the source frames. "
             "Detection reads the checkpoint's safetensors metadata, not its tensor "
             "shapes, so a repack or requantize that drops the metadata loads as a "
             "plain Wan 2.1 text to video model and renders nothing useful. "
             + FRAMES + " " + GATE + " Expects "
             "wan21_1.3b_flow_rvs_bf16.safetensors in models/diffusion_models, "
             "umt5_xxl_fp8_e4m3fn_scaled.safetensors in models/text_encoders, and "
             "wan21_flow_rvs_mask_vae_bf16.safetensors in models/vae. Every tensor "
             "in that checkpoint is bf16, so the loader's weight_dtype is set to "
             "bf16, where ComfyUI's default would run it in fp16. Tests of this "
             "graph before 2026-12-01, when its loader still held the default, "
             "cover BF16 synthetic-clip auto/Ulysses: cold and warm renders "
             "completed, and the decoded 17-frame one-step probe matched its local "
             "reference exactly. On 2026-12-15 the graph as it now ships rendered "
             "to the end on two Sparks, on uly2 under auto, and its one-step "
             "latent was bytes equal to one GPU's. Real-media segmentation "
             "quality, other recipes and FSDP have no passing reference "
             "comparison. "
             + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "wan21_1.3b_flow_rvs_bf16.safetensors",
                         "weight_dtype": "bf16"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "wan"}},
            # Names the one object the placed stand-in clip draws.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "the red box sliding across the frame"},
             "wire": {"clip": ("clip", 0)}},
            # cfg 1.0 evaluates one branch, so a typed negative would never be
            # read. The official graph zeroes the positive instead.
            {"key": "neg", "type": "ConditioningZeroOut", "pos": (2, 2),
             "wire": {"conditioning": ("pos", 0)}},
            {"key": "video", "type": "LoadVideo", "pos": (0, 3),
             "widgets": {"file": "source_video.mp4", "upload": "image"}},
            {"key": "comp", "type": "GetVideoComponents", "pos": (1, 3),
             "wire": {"video": ("video", 0)}},
            # 17 frames on the 4k+1 grid, then 832x480 so both axes divide by 16
            # and the 7800-token grid shards by 2 with no pad.
            {"key": "frames", "type": "ImageFromBatch", "pos": (2, 3),
             "widgets": {"batch_index": 0, "length": 17},
             "wire": {"image": ("comp", 0)}},
            {"key": "scale", "type": "ImageScale", "pos": (2, 4),
             "widgets": {"upscale_method": "bilinear", "width": 832, "height": 480,
                         "crop": "disabled"},
             "wire": {"image": ("frames", 0)}},
            # The source latent is the starting point: FlowRVS keeps
            # IMG_TO_IMG_FLOW, whose noise scaling returns the latent unchanged.
            {"key": "enc", "type": "VAEEncode", "pos": (3, 4),
             "wire": {"pixels": ("scale", 0), "vae": ("vae", 0)}},
            # One loader for both ends: the mask VAE's encoder half is the stock
            # Wan encoder and only its decoder head changed, to one channel.
            {"key": "vae", "type": "VAELoader", "pos": (3, 5),
             "widgets": {"vae_name": "wan21_flow_rvs_mask_vae_bf16.safetensors"}},
            # One step of euler on simple puts the DiT at timestep 999 on the
            # eps-style table this family keeps; a hand-written 1.0 sigma would
            # land on 354 instead.
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1), "idle_seed": True,
             "widgets": {"steps": 1, "cfg": 1.0, "sampler_name": "euler",
                         "scheduler": "simple", "denoise": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("enc", 0)}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            # The decode returns one channel, which Save Image cannot write.
            # Mask and back is the official bridge to three channels.
            {"key": "tomask", "type": "ImageToMask", "pos": (4, 2),
             "widgets": {"channel": "red"},
             "wire": {"image": ("dec", 0)}},
            {"key": "toimage", "type": "MaskToImage", "pos": (5, 2),
             "wire": {"mask": ("tomask", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_wan_flowrvs"},
             "wire": {"images": ("toimage", 0)}},
        ],
    },
    "dgx-monarch-wan-bernini": {
        "title": "Wan Bernini-R text to video (high and low experts)",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Wan Bernini-R text to video at 832x480, 81 frames (about 5 s at 16 fps), "
             "40 steps at cfg 5.0 split between the two experts: the high-noise "
             "checkpoint runs steps 0 to 20 and hands the part-denoised latent to the "
             "low-noise one for steps 20 to 40, and each stage starts its own "
             "res_multistep solver history. Bernini-R is a renderer fine tune of Wan "
             "2.2 and loads through the stock Wan path, so auto splits the token "
             "sequence, not the CFG batch. The two experts share one model slot "
             "on the "
             "workers, so a render loads the high checkpoint and then swaps it for "
             "the low one, and each checkpoint runs its own first-render identity "
             "gate. With nothing wired into it, Bernini Conditioning is text to "
             "video; wiring a source video or reference images into it asks for the "
             "in-context conditioning path, which no recorded render has measured. "
             "The reference_images socket is a growable group with a minimum of "
             "none, so this graph ships it collapsed: for the r2v and rv2v tasks, "
             "grow it on the node and wire your own images. Sampling shift is Wan's "
             "own 8.0, which the public Comfy Bernini graph inherits by setting no "
             "shift node. The vendor demo runs flow shift 5.0 with UniPC and APG "
             "guidance, and this graph reproduces neither, so change the widget "
             "only to try that shift. The negative prompt is an English rendering "
             "of the vendor default, not a string the vendor published. The "
             "prompt starts with a task sentence, as in ComfyUI's own Bernini "
             "graph; keep it, with no space after it, when you write your own. "
             "This graph uses the one for text to video, \"You are a helpful "
             "assistant specialized in text-to-video generation.\" For another "
             "task put its own words in place of text-to-video generation, from "
             "ComfyUI's list: image-to-video generation, video editing, video "
             "editing on content propagation, video editing with reference, or "
             "ads insertion. For the "
             "six-step preview recipe, add Load LoRA (DGX Monarch) with "
             "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors from "
             "models/loras at 3.0 on the high expert and 1.5 on the low one, set "
             "both stages to 6 steps split at 3, and drop cfg to 1.0. When you "
             "change the steps, change them on both stages and set end_at_step of "
             "the high-noise stage and start_at_step of the low-noise stage to "
             "half of them; the low-noise stage's end_at_step of 10000 means the "
             "last step. The "
             "int8_convrot pair in the same repository has the same shape and loads "
             "the same way, with no fidelity claim here. Tests "
             "cover the FP8-scaled high/low auto/Ulysses text-to-video graph: cold "
             "and warm 81-frame renders completed, and the decoded one-step probe "
             "matched its local reference exactly. It does not cover in-context "
             "conditioning, other quantizations, FSDP, LoRA or continuous solver "
             "history. "
             + FRAMES + " " + GATE + " Expects "
             "wan2.2_bernini_r_high_noise_fp8_scaled.safetensors plus "
             "wan2.2_bernini_r_low_noise_fp8_scaled.safetensors in "
             "models/diffusion_models, umt5_xxl_fp8_e4m3fn_scaled.safetensors in "
             "models/text_encoders, and wan_2.1_vae.safetensors in models/vae. " +
             DERIVED},
            {"key": "high", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name":
                         "wan2.2_bernini_r_high_noise_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "low", "type": "DGXMonarchUNETLoader", "pos": (1, 1),
             "widgets": {"unet_name":
                         "wan2.2_bernini_r_low_noise_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # One shift node per expert: the patch applies to the resident model,
            # and the two stages are two separate models on the mesh.
            {"key": "shift_high", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 0),
             "widgets": {"shift": 8.0}, "wire": {"model": ("high", 0)}},
            {"key": "shift_low", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 1),
             "widgets": {"shift": 8.0}, "wire": {"model": ("low", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "wan"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "You are a helpful assistant specialized in "
                                 "text-to-video generation."
                                 "Day time, side lighting, medium shot, center "
                                 "composition. A large, fluffy white polar bear sits "
                                 "upright on a snowbank, holding a brown wooden "
                                 "acoustic guitar. The bear's thick furry right paw "
                                 "continuously strums the metal strings up and down, "
                                 "while its heavy body sways side to side. The bear's "
                                 "dark black nose twitches, and its mouth is slightly "
                                 "open as it moves its head. Behind the polar bear, "
                                 "white snowflakes gently drift downward across a vast "
                                 "icy landscape under a bright, deep blue sky. "
                                 "Sunlight casts crisp shadows on the snowy ground, "
                                 "illuminating the bear's thick fur and the polished "
                                 "surface of the guitar."},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "oversaturated, overexposed, static, blurry details, "
                                 "subtitles, style, artwork, painting, still image, "
                                 "overall grey, worst quality, low quality, JPEG "
                                 "compression artifacts, ugly, mutilated, extra "
                                 "fingers, badly drawn hands, badly drawn face, "
                                 "deformed, disfigured, malformed limbs, fused "
                                 "fingers, motionless frame, cluttered background, "
                                 "three legs, crowd in the background, walking "
                                 "backwards"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "wan_2.1_vae.safetensors"}},
            # With no media wired this node is a pass-through plus an empty
            # latent of the same shape Empty Hunyuan Latent Video builds, and it
            # sets no conditioning keys at all. It is here because it names the
            # family and carries the media sockets for the other tasks.
            {"key": "cond", "type": "BerniniConditioning", "pos": (2, 2),
             "widgets": {"width": 832, "height": 480, "length": 81, "batch_size": 1,
                         "ref_max_size": 848},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0),
                      "vae": ("vae", 0)}},
            # 40 steps of the `simple` schedule cut at 20 is the sigma pair the
            # public graph builds with Basic Scheduler plus Split Sigmas. Basic
            # Scheduler (DGX Monarch) refuses under topology auto, so the two
            # stages are KSampler Advanced instead.
            {"key": "ks_high", "type": "DGXMonarchKSamplerAdvanced", "pos": (3, 0),
             "widgets": {"add_noise": "enable", "noise_seed": 42, "steps": 40,
                         "cfg": 5.0, "sampler_name": "res_multistep",
                         "scheduler": "simple", "start_at_step": 0, "end_at_step": 20,
                         "return_with_leftover_noise": "enable"},
             "wire": {"model": ("shift_high", 0), "positive": ("cond", 0),
                      "negative": ("cond", 1), "latent_image": ("cond", 2)}},
            # add_noise stays disabled here: the latent arrives from the high
            # stage still carrying its leftover noise.
            {"key": "ks_low", "type": "DGXMonarchKSamplerAdvanced", "pos": (3, 1), "idle_seed": True,
             "widgets": {"add_noise": "disable", "noise_seed": 0, "steps": 40,
                         "cfg": 5.0, "sampler_name": "res_multistep",
                         "scheduler": "simple", "start_at_step": 20,
                         "end_at_step": 10000,
                         "return_with_leftover_noise": "disable"},
             "wire": {"model": ("shift_low", 0), "positive": ("cond", 0),
                      "negative": ("cond", 1), "latent_image": ("ks_high", 0)}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks_low", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_wan_bernini"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-wan-scail": {
        "title": "Wan SCAIL Preview character animation",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Wan SCAIL Preview animates one reference character image at 512x896, 81 "
             "frames (about 5 s at 16 fps), 40 steps at cfg 5.0 with uni_pc and an SD3 "
             "sampling shift of 3.0, the vendor's own defaults. This recipe rendered, "
             "but its reference failed for capacity; that comparison remains CHECK. "
             "Hardware fidelity covers only a synthetic 256x256, five-frame test at "
             "four steps, using Ulysses and Torch Flash with the BF16 "
             "checkpoint executing in FP16. It does not qualify this default recipe, "
             "pose input, LoRA, ring or FSDP. See docs/VALIDATION.md for details. "
             "The driver prices the render before "
             "dispatch and can still refuse it (docs/TROUBLESHOOTING.md #47). Run the "
             "small probe from #47 first, 384x384 at length 17 with this one "
             "reference image, no pose video, and auto_gate off on the Init node, "
             "then return to this geometry; width and height must stay divisible by "
             "32, and length must stay on the 4k+1 grid. SCAIL normally takes its "
             "motion from a rendered 3D-consistent pose video. pose_video is left "
             "unwired here, so the clip animates from the reference image and the "
             "prompt alone. To drive a specific performance, draw the pose video "
             "with ComfyUI's Render 3D Body Pose at render_style scail (SCAIL 3D "
             "capsules), at half this resolution, and wire it in. Point Load "
             "Image at your own "
             "character; the shipped filename is a placeholder. The model was "
             "trained on long detailed prompts, so keep the description of subject, "
             "motion and scene. Expects "
             "Wan21-14B-SCAIL-preview_comfy_bf16.safetensors in "
             "models/diffusion_models, umt5_xxl_fp8_e4m3fn_scaled.safetensors in "
             "models/text_encoders, clip_vision_h.safetensors in models/clip_vision, "
             "and wan_2.1_vae.safetensors in models/vae; "
             "Wan21-14B-SCAIL-preview_fp8_scaled_mixed.safetensors halves the weights "
             "resident on each rank if bf16 does not fit. FSDP admits either file. The "
             "fp8 one shards as its stored bytes. For the bf16 one, set weight_dtype to "
             "bf16 on the loader, because ComfyUI runs this family in fp16 by default "
             "and FSDP refuses a bf16 file that loads as fp16 "
             "(docs/TROUBLESHOOTING.md #17). FSDP has no hardware test on SCAIL. 40 "
             "steps at cfg 5.0 on a 14B video "
             "model is a long first render: the lightx2v rank64 step and cfg distill "
             "LoRA runs it in 6 steps at cfg 1.0 with shift 7.0 and dpmpp_2m_sde, "
             "which this graph does not wire because the distilled recipe is not the "
             "contract this row was built against. " + FRAMES + " " + GATE + " "
             + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name":
                         "Wan21-14B-SCAIL-preview_comfy_bf16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # The vendor's default sample_shift is 3.0. It goes through the DGX
            # Monarch node: the stock patch node cannot take a mesh model.
            {"key": "shift", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 0),
             "widgets": {"shift": 3.0}, "wire": {"model": ("unet", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "wan"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "A dancer with long braided hair moves along a "
                                 "windswept rocky shoreline at golden hour, wearing a "
                                 "flowing teal jacket over dark trousers and worn "
                                 "leather boots. She turns through a full spin, lifts "
                                 "both arms overhead, then steps forward and leans "
                                 "into the sea breeze as her jacket and hair trail "
                                 "the motion. Waves break on the rocks behind her, "
                                 "gulls cross the sky, and low warm sunlight rims her "
                                 "shoulders while the camera holds a steady "
                                 "medium-wide shot."},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "blurry, low quality, static, watermark, text, "
                                 "distorted"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "image", "type": "LoadImage", "pos": (0, 3),
             "widgets": {"image": "example.png", "upload": "image"}},
            {"key": "cvload", "type": "CLIPVisionLoader", "pos": (0, 4),
             "widgets": {"clip_name": "clip_vision_h.safetensors"}},
            # crop stays none: the model is trained with a stretch resize to the
            # target aspect, so a centre crop throws away the edges it expects.
            {"key": "cvenc", "type": "CLIPVisionEncode", "pos": (1, 4),
             "widgets": {"crop": "none"},
             "wire": {"clip_vision": ("cvload", 0), "image": ("image", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 5),
             "widgets": {"vae_name": "wan_2.1_vae.safetensors"}},
            # This node builds the empty video latent itself and writes the
            # reference latent, the CLIP vision features and the ref mask flag
            # onto both conditionings, so the sampler must read positive and
            # negative from here, not straight from the text encodes.
            # pose_video, pose_video_mask, reference_image_mask and
            # previous_frames stay unwired: the last three are SCAIL-2 only.
            {"key": "scail", "type": "WanSCAILToVideo", "pos": (2, 3),
             "widgets": {"width": 512, "height": 896, "length": 81,
                         "batch_size": 1, "pose_strength": 1.0, "pose_start": 0.0,
                         "pose_end": 1.0, "video_frame_offset": 0,
                         "previous_frame_count": 5, "replacement_mode": False},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0),
                      "vae": ("vae", 0), "reference_image": ("image", 0),
                      "clip_vision_output": ("cvenc", 0)}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 40, "cfg": 5.0, "sampler_name": "uni_pc",
                         "scheduler": "simple"},
             "wire": {"model": ("shift", 0), "positive": ("scail", 0),
                      "negative": ("scail", 1), "latent_image": ("scail", 2)}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_wan_scail"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-wan-scail2": {
        "title": "Wan SCAIL-2 character replacement",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Wan SCAIL-2 puts your character into your driving video at 896x512, 81 "
             "frames (about 5 s at 16 fps), 40 steps at cfg 5.0 with euler on the "
             "simple schedule, an SD3 sampling shift of 5.0 and the DPO LoRA at "
             "strength 1.0. That is the official Comfy base recipe with turbo off, "
             "and it is the contract docs/VALIDATION.md records. It takes four media "
             "inputs. No ComfyUI install ships any of them, and the four the pack "
             "places are drawn stand-ins. One Load Video takes the driving "
             "clip and the other takes its colored per-identity mask; one Load Image "
             "takes the reference character and the other takes that character's "
             "mask. Both modes require the masks. This graph ships Replacement Mode, "
             "which wants a white background on the driving mask and a black "
             "background on the reference mask; Animation Mode (replacement_mode "
             "false) wants the reverse, and without a correct mask Animation behaves "
             "like Replacement. In both masks a character takes the same color, from "
             "the palette Create SCAIL-2 Colored Mask paints with, blue for the first, "
             "as the placed stand-ins draw it; white and black are grounds, not "
             "character colors. To have the masks drawn for you, add the stock SAM3 "
             "nodes: Load Checkpoint on sam3.1_multiplex_fp16.safetensors, a CLIP Text "
             "Encode naming the tracking target (the official graph writes `human`, "
             "which is a tracking target, not the render prompt), one Run SAM3 "
             "Video Track per media input, then Create SCAIL-2 Colored Mask, "
             "whose own "
             "replacement_mode must match the one here. That route needs its own "
             "SAM3 checkpoint, so this graph leaves it out and starts from mask media "
             "you already have. Wan SCAIL-2 resizes each input itself, the pose pair "
             "to half the render size and the reference pair to full size, so the "
             "four files need not match in resolution. Frame counts do matter: the "
             "driving clip and its mask are trimmed together to the shorter of the "
             "two. Width and height must both divide by 32, and length sits on the "
             "4k+1 grid. The graph renders one 81-frame chunk; longer video is "
             "manual and takes 1 + ceil((total_frames - 81) / 76) Queue presses in "
             "all, with total_frames the driving clip's length rounded down to the "
             "4k+1 grid: each chunk after the first repeats 5 frames and adds 76. "
             "Each later press wires video_frame_offset from the previous chunk's "
             "fourth output and previous_frames from the previous chunk's decoded "
             "frames. Nothing here queues its own segments. The negative is empty, as "
             "the official SCAIL-2 template ships it, instead of the long Wan 2.1 "
             "house negative other graphs here use. 40 steps at cfg 5.0 on a 14B video model is a "
             "long first render, and the driver prices the activation footprint "
             "before dispatch and can refuse it (docs/TROUBLESHOOTING.md #47): run "
             "the small probe from #47 first, 384x384 at length 17 with auto_gate "
             "off on the Init node, then return to this geometry. The official fast "
             "preset (lightx2v rank64 at 0.8, six steps, cfg 1.0) is left out, "
             "because a distilled cfg 1.0 path is not the sampler contract this row "
             "was measured against. Tests cover FP8-scaled "
             "synthetic-conditioning auto/Ulysses: cold and warm renders completed, "
             "and the decoded 81-frame one-step probe matched its local reference "
             "exactly. Arbitrary driving media, Turbo, FSDP and unlisted LoRA "
             "settings have no passing reference comparison. " + FRAMES + " " + GATE +
             " Expects wan2.1_14B_SCAIL_2_fp8_scaled.safetensors in "
             "models/diffusion_models, wan2.1_SCAIL_2_DPO_lora_bf16.safetensors in "
             "models/loras, umt5_xxl_fp8_e4m3fn_scaled.safetensors in "
             "models/text_encoders, clip_vision_h.safetensors in models/clip_vision, "
             "and wan_2.1_vae.safetensors in models/vae. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name":
                         "wan2.1_14B_SCAIL_2_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # The DPO LoRA is part of the base recipe, not an option: the row was
            # measured with it at strength 1.0 and turbo off.
            {"key": "lora", "type": "DGXMonarchLoraLoader", "pos": (2, 0),
             "widgets": {"lora_name": "wan2.1_SCAIL_2_DPO_lora_bf16.safetensors",
                         "strength_model": 1.0},
             "wire": {"model": ("unet", 0)}},
            # The shift goes through the DGX Monarch node: the stock one cannot take
            # a mesh model.
            {"key": "shift", "type": "DGXMonarchModelSamplingSD3", "pos": (3, 0),
             "widgets": {"shift": 5.0}, "wire": {"model": ("lora", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "wan"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "A young woman with dark hair tied in a neat high "
                                 "bun, with a few loose strands framing her face, is "
                                 "dancing outdoors on a sunny coastal hillside. She "
                                 "has a normal-sized head and a slim face, with no "
                                 "hat, no headwear, and no oversized hair volume. She "
                                 "wears a fitted black long-sleeve crop top with a "
                                 "shoulder cutout, extremely baggy black cargo pants "
                                 "with straps and pockets, and chunky black combat "
                                 "boots. She performs energetic dance moves with one "
                                 "leg lifted and arms extended, moving naturally in "
                                 "front of a large tree, a small white stone house "
                                 "with a terracotta roof, and a bright blue sea under "
                                 "a clear sky with light clouds."},
             "wire": {"clip": ("clip", 0)}},
            # Empty, like the official template: this family ships no house negative.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": ""},
             "wire": {"clip": ("clip", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 6),
             "widgets": {"vae_name": "wan_2.1_vae.safetensors"}},
            {"key": "video", "type": "LoadVideo", "pos": (0, 4),
             "widgets": {"file": "driving_video.mp4", "upload": "image"}},
            {"key": "comp", "type": "GetVideoComponents", "pos": (1, 4),
             "wire": {"video": ("video", 0)}},
            # The mask video is a second media file, not a derivative of the first:
            # Create SCAIL-2 Colored Mask needs SAM3 track data on its driving side
            # and cannot take a plain mask there, so a graph without SAM3 takes the
            # colored mask as media.
            {"key": "maskvideo", "type": "LoadVideo", "pos": (0, 5),
             "widgets": {"file": "scail2_driving_video_mask.mp4", "upload": "image"}},
            {"key": "maskcomp", "type": "GetVideoComponents", "pos": (1, 5),
             "wire": {"video": ("maskvideo", 0)}},
            {"key": "image", "type": "LoadImage", "pos": (0, 3),
             "widgets": {"image": "reference_character.png", "upload": "image"}},
            {"key": "maskimage", "type": "LoadImage", "pos": (0, 7),
             "widgets": {"image": "scail2_reference_character_mask.png", "upload": "image"}},
            {"key": "cvload", "type": "CLIPVisionLoader", "pos": (1, 6),
             "widgets": {"clip_name": "clip_vision_h.safetensors"}},
            # crop stays none, as the official template stores it (reason at the
            # SCAIL Preview graph's CLIP Vision Encode).
            {"key": "cvenc", "type": "CLIPVisionEncode", "pos": (2, 6),
             "widgets": {"crop": "none"},
             "wire": {"clip_vision": ("cvload", 0), "image": ("image", 0)}},
            # Both mask sockets are IMAGE, not MASK: the colored mask carries one
            # palette color per identity, which a single-channel mask cannot.
            # previous_frames stays unwired because this is the first chunk.
            {"key": "scail", "type": "WanSCAILToVideo", "pos": (2, 3),
             "widgets": {"width": 896, "height": 512, "length": 81,
                         "batch_size": 1, "pose_strength": 1.0, "pose_start": 0.0,
                         "pose_end": 1.0, "video_frame_offset": 0,
                         "previous_frame_count": 5, "replacement_mode": True},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0),
                      "vae": ("vae", 0), "pose_video": ("comp", 0),
                      "pose_video_mask": ("maskcomp", 0),
                      "reference_image": ("image", 0),
                      "reference_image_mask": ("maskimage", 0),
                      "clip_vision_output": ("cvenc", 0)}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (4, 1),
             "widgets": {"steps": 40, "cfg": 5.0, "sampler_name": "euler",
                         "scheduler": "simple", "denoise": 1.0},
             "wire": {"model": ("shift", 0), "positive": ("scail", 0),
                      "negative": ("scail", 1), "latent_image": ("scail", 2)}},
            {"key": "dec", "type": "VAEDecode", "pos": (5, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (6, 1),
             "widgets": {"filename_prefix": "dgx_monarch_wan_scail2"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-wandancer": {
        "title": "WanDancer music to dance, global to local",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "WanDancer music to dance at 480x832, 149 frames a segment: the global "
             "checkpoint plans the whole track at a low frame rate, that plan is cut "
             "to one image per latent frame to make the keyframes, and the local "
             "checkpoint refines the first five seconds at 30 fps, 25 steps then 24 "
             "steps, both at cfg 5.0. Point Load Image at one reference dancer and "
             "Load Audio at a music track of about 25 seconds, the length the "
             "official graph trims to. Use an upright picture: the start image is cut "
             "to 480x832 around its center, while CLIP Vision takes the whole picture. "
             "The graph keeps the official demo names, "
             "blue_dancer.png and wan_dancer_reference_audio.mp3, but the files under "
             "them are the pack's own, a drawn figure and a synthetic 25-second loop, "
             "which show the graph runs, not what the model can do. Both stages need "
             "the reference image: without start_image and CLIP vision every "
             "topology returns non-finite latents, which stock ComfyUI writes out as "
             "black frames. Track length sets the rest: the global pass reads its "
             "frame rate as 149 frames over the track, so a track near five seconds "
             "lands on 30 fps and runs the local head on the global checkpoint, "
             "while a very long track leaves almost no keyframes in each segment. "
             "num_segments counts five-second steps of finished video, so raise it "
             "only as far as your track reaches. The global prompt reaches its CLIP "
             "Text Encode through Concatenate Text, which appends the frame-rate "
             "phrase the global WanDancerEncodeAudio writes, after a space, as "
             "the "
             "official graph does: type the global prompt in Concatenate Text's "
             "first box and the local one in its own CLIP Text Encode. Only the "
             "global expert takes a Model Sampling SD3 (DGX Monarch) node, "
             "because the official graph patches no model "
             "sampling onto the local checkpoint; adding a second one changes the "
             "local stage's math. Set Reference Latent typed-refuses on this "
             "family. FSDP "
             "admits the FP8 files as stored bytes, with no measured fidelity here. The "
             "official graph also skips layer 9 of the global model on the negative "
             "pass. Skip Layer Guidance (DGX Monarch) after the shift node, with "
             "double_layers 9 and single_layers empty, carries that, but this graph "
             "takes it only on one GPU: set mode local and gpus_per_host 1 on the Init "
             "node. On a pair uly2, which auto picks, and cfg2 refuse the skip "
             "(docs/TROUBLESHOOTING.md #126), and single and dp2 need an even batch, "
             "where this graph makes one video. Nothing here has run that route. For "
             "the official fast path, put "
             "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors in "
             "models/loras, add a Load LoRA (DGX Monarch) after each Load Diffusion "
             "Model (DGX Monarch) at strength 3.0 global and 1.03 local, and drop "
             "both stages to 6 steps at cfg 1.0; nothing here has run that route. " +
             FRAMES + " " + GATE + " Expects "
             "wan2.2_dancer_14b_global_fp8_scaled.safetensors and "
             "wan2.2_dancer_14b_local_fp8_scaled.safetensors in "
             "models/diffusion_models, umt5_xxl_fp8_e4m3fn_scaled.safetensors in "
             "models/text_encoders, clip_vision_h.safetensors in models/clip_vision, "
             "and wan_2.1_vae.safetensors in models/vae. " + DERIVED},
            {"key": "gunet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "wan2.2_dancer_14b_global_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # Only the global branch takes a shift: the official graph applies no
            # model sampling on the local checkpoint.
            {"key": "shift", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 0),
             "widgets": {"shift": 5.0}, "wire": {"model": ("gunet", 0)}},
            # Two checkpoints, not one. The release ships separate global and
            # local experts, and a graph that samples one of them twice is wrong.
            {"key": "lunet", "type": "DGXMonarchUNETLoader", "pos": (1, 1),
             "widgets": {"unet_name": "wan2.2_dancer_14b_local_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "wan"}},
            # The global prompt reaches this encode through a link into its text
            # widget, from gtext below.
            {"key": "posg", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": ""},
             "wire": {"clip": ("clip", 0), "text": ("gtext", 0)}},
            # The local prompt is the global one plus the clarity and amplitude
            # clause the official graph appends, with no frame-rate phrase.
            {"key": "posl", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text":
                         "一个人正在跳舞，舞蹈种类是拉丁舞,图像清晰程度高,人物动作幅度中等"},  # noqa: RUF001
             "wire": {"clip": ("clip", 0)}},
            # Both stages run at cfg 5.0, so both take the real negative. The
            # official graph zeroes its local negative only because that branch
            # is a distilled cfg 1.0 pass where nothing reads it.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 4),
             "widgets": {"text":
                         "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，"  # noqa: RUF001
                         "画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"  # noqa: RUF001
                         "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"  # noqa: RUF001
                         "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"  # noqa: RUF001
                         "三条腿，背景人很多，倒着走"},  # noqa: RUF001
             "wire": {"clip": ("clip", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 3),
             "widgets": {"vae_name": "wan_2.1_vae.safetensors"}},
            {"key": "cvload", "type": "CLIPVisionLoader", "pos": (0, 4),
             "widgets": {"clip_name": "clip_vision_h.safetensors"}},
            {"key": "image", "type": "LoadImage", "pos": (0, 5),
             "widgets": {"image": "blue_dancer.png", "upload": "image"}},
            {"key": "audio", "type": "LoadAudio", "pos": (0, 6),
             "widgets": {"audio": "wan_dancer_reference_audio.mp3",
                         "audioUI": None, "upload": None}},
            # crop stays none on both CLIP Vision nodes, as the official graph
            # stores it: center cuts a 480x832 picture to its middle square, and
            # the dancer's head and feet never reach either stage's embedding.
            {"key": "cvref", "type": "CLIPVisionEncode", "pos": (1, 5),
             "widgets": {"crop": "none"},
             "wire": {"clip_vision": ("cvload", 0), "image": ("image", 0)}},
            {"key": "genc", "type": "WanDancerEncodeAudio", "pos": (1, 6),
             "widgets": {"video_frames": 149, "audio_inject_scale": 1.0},
             "wire": {"audio": ("audio", 0)}},
            # Global stage: the reference image is both the first frame and the
            # reference embedding, and mask stays unconnected so the whole span
            # generates.
            {"key": "gvid", "type": "WanDancerVideo", "pos": (2, 2),
             "widgets": {"width": 480, "height": 832, "length": 149},
             "wire": {"positive": ("posg", 0), "negative": ("neg", 0),
                      "vae": ("vae", 0), "clip_vision_output": ("cvref", 0),
                      "clip_vision_output_ref": ("cvref", 0),
                      "start_image": ("image", 0),
                      "audio_encoder_output": ("genc", 0)}},
            {"key": "gks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 25, "cfg": 5.0, "sampler_name": "euler",
                         "scheduler": "simple", "denoise": 1.0},
             "wire": {"model": ("shift", 0), "positive": ("gvid", 0),
                      "negative": ("gvid", 1), "latent_image": ("gvid", 2)}},
            # One image per latent frame, not per pixel frame. The bridge wants a
            # sparse plan to hang the 30 fps segment on; decoding the whole global
            # latent hands the pad node 149 keyframes instead of 38 and pins one
            # output frame in five, which locks the local expert to an upsampled
            # low-frame-rate plan.
            {"key": "gcut", "type": "LatentCutToBatch", "pos": (4, 1),
             "widgets": {"dim": "t", "slice_size": 1},
             "wire": {"samples": ("gks", 0)}},
            {"key": "gdec", "type": "VAEDecode", "pos": (5, 1),
             "wire": {"samples": ("gcut", 0), "vae": ("vae", 0)}},
            # The pad node has three LIST outputs. ComfyUI iterates everything
            # downstream once per emitted segment; monarch adds no loop of its own.
            {"key": "pad", "type": "WanDancerPadKeyframesList", "pos": (6, 1),
             "widgets": {"segment_length": 149, "num_segments": 1},
             "wire": {"images": ("gdec", 0), "audio": ("audio", 0)}},
            {"key": "lenc", "type": "WanDancerEncodeAudio", "pos": (6, 3),
             "widgets": {"video_frames": 149, "audio_inject_scale": 1.0},
             "wire": {"audio": ("pad", 2)}},
            {"key": "first", "type": "ImageFromBatch", "pos": (6, 4),
             "widgets": {"batch_index": 0, "length": 1},
             "wire": {"image": ("pad", 0)}},
            {"key": "cvkey", "type": "CLIPVisionEncode", "pos": (7, 4),
             "widgets": {"crop": "none"},
             "wire": {"clip_vision": ("cvload", 0), "image": ("first", 0)}},
            # Local stage: clip_vision_output is this segment's first keyframe,
            # clip_vision_output_ref stays the reference dancer.
            {"key": "lvid", "type": "WanDancerVideo", "pos": (7, 2),
             "widgets": {"width": 480, "height": 832, "length": 149},
             "wire": {"positive": ("posl", 0), "negative": ("neg", 0),
                      "vae": ("vae", 0), "clip_vision_output": ("cvkey", 0),
                      "clip_vision_output_ref": ("cvref", 0),
                      "start_image": ("pad", 0), "mask": ("pad", 1),
                      "audio_encoder_output": ("lenc", 0)}},
            {"key": "lks", "type": "DGXMonarchKSampler", "pos": (8, 1),
             "widgets": {"steps": 24, "cfg": 5.0, "sampler_name": "euler",
                         "scheduler": "simple", "denoise": 1.0},
             "wire": {"model": ("lunet", 0), "positive": ("lvid", 0),
                      "negative": ("lvid", 1), "latent_image": ("lvid", 2)}},
            {"key": "ldec", "type": "VAEDecode", "pos": (9, 1),
             "wire": {"samples": ("lks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (10, 1),
             "widgets": {"filename_prefix": "dgx_monarch_wandancer"},
             "wire": {"images": ("ldec", 0)}},
            # The vendor ships its dance-genre prompts in Chinese, one file per
            # genre, and the official template's strings are Chinese too. The
            # official graph appends the global audio encode's frame-rate phrase
            # (its fps_string output) to the global prompt with Concatenate Text
            # and a space, and encodes the join; so does this one. The node comes
            # last so every earlier node keeps the id saved Studio drafts name.
            {"key": "gtext", "type": "StringConcatenate", "pos": (2, 6),
             "widgets": {"string_a": "一个人正在跳舞，舞蹈种类是拉丁舞",  # noqa: RUF001
                         "string_b": "", "delimiter": " "},
             "wire": {"string_b": ("genc", 1)}},
        ],
    },
    "dgx-monarch-ltx-t2v": {
        "title": "LTX 2.3 text to video",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "LTX 2.3 text to video at 1280x704, 121 frames (about 5 s at 24 fps), 8 "
             "steps on the distilled checkpoint at cfg 1.0. The official graph asks "
             "for 1280x720 and lands on the same latent, because the latent math "
             "floors the height to a multiple of 32. Video sequences are long, "
             "which is what sequence-parallel is for, so auto picks uly2 on a "
             "configured pair. The graph uses the custom-sampler route because the "
             "distilled checkpoint was tuned on a fixed sigma schedule: the nine "
             "values are typed into ManualSigmas instead of computed by a "
             "scheduler node, and Sampler Custom (DGX Monarch) takes them without "
             "needing a mesh model. The two text-encoder files load through one "
             "Load CLIP (Dual) node set to type ltxv. Large video latents can "
             "come back "
             "over RDMA; that path is off by default, and native RDMA has not been run "
             "for LTX 2.3 (NOT RUN / HOLD in docs/MODELS.md and docs/VALIDATION.md). " + FRAMES + " " + GATE +
             " Expects "
             "ltx-2.3-22b-distilled_transformer_only_fp8_scaled.safetensors in "
             "models/diffusion_models, gemma_3_12B_it.safetensors plus "
             "ltx-2.3_text_projection_bf16.safetensors in models/text_encoders, and "
             "LTX23_video_vae_bf16.safetensors in models/vae. The split layout is "
             "needed because a transformer-only checkpoint carries no VAE, so the "
             "VAE and the decode tail come from the stock node definitions."},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name":
                         "ltx-2.3-22b-distilled_transformer_only_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "DualCLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name1": "gemma_3_12B_it.safetensors",
                         "clip_name2": "ltx-2.3_text_projection_bf16.safetensors",
                         "type": "ltxv"}},
            # The 2.3 prompting guidance asks for a long chronological prompt that
            # names the single camera move and describes the soundtrack.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "One unbroken take. The camera pushes in slowly and "
                                 "steadily, holding level, then settles into a medium "
                                 "framing and holds there. Light moves across the "
                                 "surfaces as the air stirs, loose material drifts "
                                 "and settles, and the background stays soft. Nothing "
                                 "cuts and the camera never pulls back. Audio: a "
                                 "quiet room tone under moving air, small close "
                                 "sounds near the lens, one distant bell."},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "pc game, console game, video game, cartoon, "
                                 "childish, ugly"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "ltxc", "type": "LTXVConditioning", "pos": (2, 2),
             "widgets": {"frame_rate": 24.0},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0)}},
            {"key": "latent", "type": "EmptyLTXVLatentVideo", "pos": (2, 3),
             "widgets": {"width": 1280, "height": 704, "length": 121,
                         "batch_size": 1}},
            # The official 2.3 graphs, all but the two IC-LoRA ones, hand the sampler
            # this fixed nine-value list.
            # The shift-plus-terminal curve the LTXV Scheduler builds is the LTXV
            # 0.9-era recipe, not what the distilled 2.3 checkpoint was tuned on,
            # so the schedule is typed, not computed, and needs no latent wire.
            {"key": "sched", "type": "ManualSigmas", "pos": (2, 4),
             "widgets": {"sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, "
                                   "0.725, 0.421875, 0.0"}},
            {"key": "sampler", "type": "KSamplerSelect", "pos": (1, 4),
             "widgets": {"sampler_name": "euler"}},
            {"key": "noise", "type": "RandomNoise", "pos": (1, 5),
             "widgets": {"noise_seed": 42}},
            {"key": "guider", "type": "DGXMonarchCFGGuider", "pos": (3, 0),
             "widgets": {"cfg": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("ltxc", 0),
                      "negative": ("ltxc", 1)}},
            {"key": "sc", "type": "DGXMonarchSamplerCustom", "pos": (3, 1),
             "wire": {"noise": ("noise", 0), "guider": ("guider", 0),
                      "sampler": ("sampler", 0), "sigmas": ("sched", 0),
                      "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "LTX23_video_vae_bf16.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("sc", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_ltx_t2v"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-ltx-i2v-av": {
        "title": "LTX 2.3 image to video with sound",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "LTX 2.3 image to video with sound at 1280x704, 121 frames (about 5 s at 24 "
             "fps): one packed video and audio latent, denoised once, then decoded "
             "twice, the frames through the video VAE and the soundtrack through the "
             "audio VAE. This is the concat route: LTXVImgToVideo encodes your "
             "first frame into the head of an otherwise empty video latent and "
             "returns a noise mask that holds it still while the rest denoises. It "
             "sets no conditioning keys, so the prompt wiring matches text to video. "
             "Point Load Image at your own first frame; the shipped filename is a "
             "placeholder. The distilled checkpoint runs 8 steps at cfg 1.0 on a "
             "fixed sigma schedule, typed into ManualSigmas instead of computed "
             "by "
             "a scheduler node, and sampled with euler. This graph runs one pass; "
             "the official graph upsamples the latent and runs the 22B DiT a "
             "second time. It also sends the start image through LTXV Preprocess "
             "at img_compression 18 and holds it at strength 0.7 in the first "
             "pass; this graph wires Load Image straight in at strength 1.0. The "
             "canvas gives 14080 video rows and 126 audio rows, both even, "
             "so neither stream pads at world 2. Packed data-parallel refuses with a "
             "typed refusal. FSDP admits this FP8 file as stored bytes and passes the "
             "load checks, but has no passing output comparison. This graph cannot "
             "use cfg-parallel, so cfg stays 1.0. Describe the soundtrack after Audio: in the "
             "prompt, and quote a line of dialogue to make the model speak it. "
             + FRAMES + " " + GATE +
             " Expects ltx-2.3-22b-distilled_transformer_only_fp8_scaled.safetensors in "
             "models/diffusion_models, gemma_3_12B_it.safetensors and "
             "ltx-2.3_text_projection_bf16.safetensors in models/text_encoders through "
             "one Load CLIP (Dual) node at type ltxv, and "
             "LTX23_video_vae_bf16.safetensors "
             "plus LTX23_audio_vae_bf16.safetensors in models/vae. "
             + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name":
                         "ltx-2.3-22b-distilled_transformer_only_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # LTX 2.3 keeps the text projection in a second file, so this is a dual
            # loader where the LTX 2.5 templates need only one.
            {"key": "clip", "type": "DualCLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name1": "gemma_3_12B_it.safetensors",
                         "clip_name2": "ltx-2.3_text_projection_bf16.safetensors",
                         "type": "ltxv"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "One unbroken take. The camera pushes in slowly and "
                                 "steadily, holding level, then settles into a medium "
                                 "framing and holds there. Light moves across the "
                                 "surfaces as the air stirs, loose material drifts and "
                                 "settles, and the background stays soft. Nothing cuts "
                                 "and the camera never pulls back. Audio: a quiet room "
                                 "tone under moving air, small close sounds near the "
                                 "lens, one distant bell."},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "pc game, console game, video game, cartoon, childish, "
                                 "ugly"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "ltxc", "type": "LTXVConditioning", "pos": (2, 2),
             "widgets": {"frame_rate": 24.0},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0)}},
            {"key": "vvae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "LTX23_video_vae_bf16.safetensors"}},
            {"key": "avae", "type": "VAELoader", "pos": (0, 5),
             "widgets": {"vae_name": "LTX23_audio_vae_bf16.safetensors"}},
            {"key": "image", "type": "LoadImage", "pos": (0, 3),
             "widgets": {"image": "example.png", "upload": "image"}},
            # Width, height and length here replace the Empty LTXV Latent Video the
            # text to video graph uses: this node builds the latent itself. 1280x704
            # x 121 frames gives 14080 video rows and 126 audio rows, both even, so
            # neither stream pads at world 2 and no rank attends a synthetic row.
            {"key": "i2v", "type": "LTXVImgToVideo", "pos": (2, 3),
             "widgets": {"width": 1280, "height": 704, "length": 121,
                         "batch_size": 1, "strength": 1.0},
             "wire": {"positive": ("ltxc", 0), "negative": ("ltxc", 1),
                      "vae": ("vvae", 0), "image": ("image", 0)}},
            {"key": "alatent", "type": "LTXVEmptyLatentAudio", "pos": (1, 5),
             "widgets": {"frames_number": 121, "frame_rate": 24.0, "batch_size": 1},
             "wire": {"audio_vae": ("avae", 0)}},
            # Concat carries the video noise mask through as a packed pair, filling
            # the audio half with ones so the soundtrack denoises normally.
            {"key": "latent", "type": "LTXVConcatAVLatent", "pos": (2, 4),
             "wire": {"video_latent": ("i2v", 2),
                      "audio_latent": ("alatent", 0)}},
            {"key": "sigmas", "type": "ManualSigmas", "pos": (2, 5),
             "widgets": {"sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, "
                                   "0.725, 0.421875, 0.0"}},
            # The released 2.3 recipe reaches this schedule through Sampler Euler
            # Ancestral at eta 0.0, which injects no ancestral noise and is plain
            # euler; asking KSamplerSelect for euler_ancestral would run comfy's
            # default eta 1.0 instead, which is a different sampler.
            {"key": "sampler", "type": "KSamplerSelect", "pos": (1, 6),
             "widgets": {"sampler_name": "euler"}},
            {"key": "noise", "type": "RandomNoise", "pos": (1, 7),
             "widgets": {"noise_seed": 42}},
            {"key": "guider", "type": "DGXMonarchCFGGuider", "pos": (3, 0),
             "widgets": {"cfg": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("i2v", 0),
                      "negative": ("i2v", 1)}},
            {"key": "sc", "type": "DGXMonarchSamplerCustom", "pos": (3, 1),
             "wire": {"noise": ("noise", 0), "guider": ("guider", 0),
                      "sampler": ("sampler", 0), "sigmas": ("sigmas", 0),
                      "latent_image": ("latent", 0)}},
            {"key": "vdec", "type": "VAEDecodeTiled", "pos": (4, 1),
             "widgets": {"tile_size": 512, "overlap": 64, "temporal_size": 64,
                         "temporal_overlap": 16},
             "wire": {"samples": ("sc", 0), "vae": ("vvae", 0)}},
            {"key": "adec", "type": "LTXVAudioVAEDecode", "pos": (4, 2),
             "wire": {"samples": ("sc", 0), "audio_vae": ("avae", 0)}},
            {"key": "simg", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_ltx_i2v_av"},
             "wire": {"images": ("vdec", 0)}},
            {"key": "saud", "type": "SaveAudioAdvanced", "pos": (5, 2),
             "widgets": {"filename_prefix": "audio/dgx_monarch_ltx_i2v_av",
                         "format": "flac"},
             "wire": {"audio": ("adec", 0)}},
        ],
    },
    "dgx-monarch-ltx25-t2v": {
        "title": "LTX 2.5 text to video with sound",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "LTX 2.5 text to video with sound at 1280x704, 121 frames (about 5 s at "
             "24 fps). One packed video and audio latent is denoised once, then "
             "decoded twice: the frames through the video VAE and the soundtrack "
             "through the audio VAE. Both decode nodes take the packed latent and "
             "read their own half of it. The distilled checkpoint runs 8 steps at "
             "cfg 1.0 on a fixed sigma schedule, so the schedule is typed into "
             "ManualSigmas instead of computed by a scheduler node; "
             "euler_ancestral "
             "is the sampler the released recipe uses. This is the single-stage "
             "shape: the official two-stage graph samples at half resolution and "
             "upsamples the video latent between two sampler passes, which runs the "
             "22B DiT twice. VAE Decode (Tiled) is required at this size. The "
             "prompt "
             "enhancer is left out: it is a second Gemma text encoder resident "
             "beside the 14.3 GiB main one, so paste an enhanced prompt instead. "
             "The "
             "official template asks for 1280x720 and lands on this same latent, "
             "because Empty LTXV Latent Video builds height//32 rows and the model "
             "card wants both dimensions divisible by 32. Needs ComfyUI "
             "0.45.0 or newer. The LTX 2.5 files are in a gated Hugging Face "
             "repo: accept the license on Lightricks/LTX-2.5, then download with a "
             "Hugging Face token from that account, or the downloads fail. The "
             "Gemma 4 encoder row in example_workflows/artifacts.toml pins the current "
             "vendor revision of that file, the one these templates were last "
             "tested with. The vendor replaced the earlier revision in August 2026 "
             "to align it with the LTX-2.5 checkpoints, so a copy downloaded "
             "before then has a different sha256 and gives different output. "
             + FRAMES + " " + GATE + " Expects "
             "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors in "
             "models/diffusion_models, "
             "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors in "
             "models/text_encoders, and ltx-2.5-video-vae-bf16.safetensors plus "
             "ltx-2.5-audio-vae-bf16.safetensors in models/vae. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name":
                         "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot"
                         ".safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # One file: LTX 2.5 folds the text projection into the encoder, so
            # this is a single loader where LTX 2.3 needed a dual one.
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name":
                         "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
                         "type": "ltxv"}},
            # The vendor guide asks for one flowing paragraph covering shot, scene,
            # action, camera move and audio; the audio sits in the prose, not
            # behind a label, as in every official 2.5 prompt.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "A low tracking shot glides along a wet cobblestone "
                                 "alley just after a rainstorm, blue evening light "
                                 "pooling in the puddles while warm lamplight spills "
                                 "from a corner bakery window. A tabby cat picks its "
                                 "way between the stones, paws lifting high, whiskers "
                                 "twitching at the steam curling off a grate. The "
                                 "camera pushes past the cat and rises into a shallow "
                                 "focus medium shot of the window, where a baker in a "
                                 "flour dusted apron slides a tray of rolls onto a "
                                 "rack, her breath fogging the cold glass for a "
                                 "moment before it clears. The push settles and holds "
                                 "on the glass. Water drips steadily from the awning, "
                                 "a distant tram bell rings twice, and the low hum of "
                                 "the ovens sits under the soft patter of the last "
                                 "rain."},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "pc game, console game, video game, cartoon, "
                                 "childish, ugly"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "ltxc", "type": "LTXVConditioning", "pos": (2, 2),
             "widgets": {"frame_rate": 24.0},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0)}},
            {"key": "vvae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "ltx-2.5-video-vae-bf16.safetensors"}},
            {"key": "avae", "type": "VAELoader", "pos": (0, 5),
             "widgets": {"vae_name": "ltx-2.5-audio-vae-bf16.safetensors"}},
            # 1280x704 x 121 frames: 14080 video rows and 126 audio rows, both
            # even, so neither stream pads at world 2.
            {"key": "vlatent", "type": "EmptyLTXVLatentVideo", "pos": (1, 4),
             "widgets": {"width": 1280, "height": 704, "length": 121, "batch_size": 1}},
            # frames_number and frame_rate describe the same clip as the video
            # latent and the conditioning; the audio length follows from them.
            {"key": "alatent", "type": "LTXVEmptyLatentAudio", "pos": (1, 5),
             "widgets": {"frames_number": 121, "frame_rate": 24.0, "batch_size": 1},
             "wire": {"audio_vae": ("avae", 0)}},
            {"key": "latent", "type": "LTXVConcatAVLatent", "pos": (2, 4),
             "wire": {"video_latent": ("vlatent", 0),
                      "audio_latent": ("alatent", 0)}},
            {"key": "sigmas", "type": "ManualSigmas", "pos": (2, 5),
             "widgets": {"sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, "
                                   "0.725, 0.421875, 0.0"}},
            {"key": "sampler", "type": "KSamplerSelect", "pos": (1, 6),
             "widgets": {"sampler_name": "euler_ancestral"}},
            {"key": "noise", "type": "RandomNoise", "pos": (1, 7),
             "widgets": {"noise_seed": 42}},
            # The stock LTX 2.5 dual-CFG guider collapses to a single-scale
            # guider when its video and audio scales are equal, and the
            # distilled recipe sets both to 1.0.
            {"key": "guider", "type": "DGXMonarchCFGGuider", "pos": (3, 0),
             "widgets": {"cfg": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("ltxc", 0),
                      "negative": ("ltxc", 1)}},
            {"key": "sc", "type": "DGXMonarchSamplerCustom", "pos": (3, 1),
             "wire": {"noise": ("noise", 0), "guider": ("guider", 0),
                      "sampler": ("sampler", 0), "sigmas": ("sigmas", 0),
                      "latent_image": ("latent", 0)}},
            {"key": "vdec", "type": "VAEDecodeTiled", "pos": (4, 1),
             "widgets": {"tile_size": 512, "overlap": 64, "temporal_size": 64,
                         "temporal_overlap": 16},
             "wire": {"samples": ("sc", 0), "vae": ("vvae", 0)}},
            {"key": "adec", "type": "LTXVAudioVAEDecode", "pos": (4, 2),
             "wire": {"samples": ("sc", 0), "audio_vae": ("avae", 0)}},
            {"key": "simg", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_ltx25"},
             "wire": {"images": ("vdec", 0)}},
            {"key": "saud", "type": "SaveAudioAdvanced", "pos": (5, 2),
             "widgets": {"filename_prefix": "audio/dgx_monarch_ltx25",
                         "format": "flac"},
             "wire": {"audio": ("adec", 0)}},
        ],
    },
    "dgx-monarch-ltx25-i2v": {
        "title": "LTX 2.5 image to video with sound",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "LTX 2.5 image to video with sound at 1280x704, 121 frames (about 5 s "
             "at 24 fps). This is the concat route: LTXVImgToVideo encodes your "
             "first frame, writes it into an otherwise empty video latent and "
             "returns a per-frame noise mask that holds those frames still while the "
             "rest denoises. It sets no conditioning keys, so the prompt wiring "
             "matches text to video. Point Load Image at your own first frame; the "
             "shipped filename is a placeholder. strength 1.0 keeps the frame "
             "exactly, and lower values let the model redraw it. The geometry gives "
             "14080 video rows and 126 audio rows, both even, so neither stream pads "
             "at world 2. The official 2.5 image to video template takes the other "
             "route: LTXVImgToVideoInplace writes into an existing latent after "
             "the image passes through LTXV Preprocess at img_compression 18, and it "
             "runs strength 0.7 in the first of two stages and 1.0 in the second. "
             "This template takes the route the row proves, and one stage wants "
             "strength 1.0. " + FRAMES + " " + GATE + " Expects the same four files "
             "as the text to video template, from the same gated Hugging Face repo. "
             + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name":
                         "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot"
                         ".safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name":
                         "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
                         "type": "ltxv"}},
            # The official guidance for an image to video prompt: name the motion,
            # the camera move and the sounds that follow from the input image, and
            # do not re-describe what the frame already shows.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "Use the provided start image as the first frame. "
                                 "The camera pushes in slowly and steadily, holding "
                                 "the framing while the light shifts across the scene "
                                 "and dust turns in the air. Small movements build: "
                                 "fabric stirs, a shadow slides a little to the left, "
                                 "a reflection brightens and settles. The push in ends "
                                 "in a medium shot and holds. A low room tone runs "
                                 "under the shot, with distant traffic and the faint "
                                 "creak of a floorboard."},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "pc game, console game, video game, cartoon, "
                                 "childish, ugly"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "ltxc", "type": "LTXVConditioning", "pos": (2, 2),
             "widgets": {"frame_rate": 24.0},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0)}},
            {"key": "vvae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "ltx-2.5-video-vae-bf16.safetensors"}},
            {"key": "avae", "type": "VAELoader", "pos": (0, 5),
             "widgets": {"vae_name": "ltx-2.5-audio-vae-bf16.safetensors"}},
            {"key": "image", "type": "LoadImage", "pos": (0, 3),
             "widgets": {"image": "example.png", "upload": "image"}},
            # Width, height and length here replace the Empty LTXV Latent Video the
            # text to video graph uses: this node builds the latent itself.
            {"key": "i2v", "type": "LTXVImgToVideo", "pos": (2, 3),
             "widgets": {"width": 1280, "height": 704, "length": 121,
                         "batch_size": 1, "strength": 1.0},
             "wire": {"positive": ("ltxc", 0), "negative": ("ltxc", 1),
                      "vae": ("vvae", 0), "image": ("image", 0)}},
            {"key": "alatent", "type": "LTXVEmptyLatentAudio", "pos": (1, 5),
             "widgets": {"frames_number": 121, "frame_rate": 24.0, "batch_size": 1},
             "wire": {"audio_vae": ("avae", 0)}},
            # Concat keeps the video noise mask, as in the LTX 2.3 image to video graph.
            {"key": "latent", "type": "LTXVConcatAVLatent", "pos": (2, 4),
             "wire": {"video_latent": ("i2v", 2),
                      "audio_latent": ("alatent", 0)}},
            {"key": "sigmas", "type": "ManualSigmas", "pos": (2, 5),
             "widgets": {"sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, "
                                   "0.725, 0.421875, 0.0"}},
            {"key": "sampler", "type": "KSamplerSelect", "pos": (1, 6),
             "widgets": {"sampler_name": "euler_ancestral"}},
            {"key": "noise", "type": "RandomNoise", "pos": (1, 7),
             "widgets": {"noise_seed": 42}},
            {"key": "guider", "type": "DGXMonarchCFGGuider", "pos": (3, 0),
             "widgets": {"cfg": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("i2v", 0),
                      "negative": ("i2v", 1)}},
            {"key": "sc", "type": "DGXMonarchSamplerCustom", "pos": (3, 1),
             "wire": {"noise": ("noise", 0), "guider": ("guider", 0),
                      "sampler": ("sampler", 0), "sigmas": ("sigmas", 0),
                      "latent_image": ("latent", 0)}},
            {"key": "vdec", "type": "VAEDecodeTiled", "pos": (4, 1),
             "widgets": {"tile_size": 512, "overlap": 64, "temporal_size": 64,
                         "temporal_overlap": 16},
             "wire": {"samples": ("sc", 0), "vae": ("vvae", 0)}},
            {"key": "adec", "type": "LTXVAudioVAEDecode", "pos": (4, 2),
             "wire": {"samples": ("sc", 0), "audio_vae": ("avae", 0)}},
            {"key": "simg", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_ltx25_i2v"},
             "wire": {"images": ("vdec", 0)}},
            {"key": "saud", "type": "SaveAudioAdvanced", "pos": (5, 2),
             "widgets": {"filename_prefix": "audio/dgx_monarch_ltx25_i2v",
                         "format": "flac"},
             "wire": {"audio": ("adec", 0)}},
        ],
    },
    "dgx-monarch-ltx25-i2v-guide": {
        "title": "LTX 2.5 image to video with sound (guide route)",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "LTX 2.5 image to video at 1280x704, 121 frames, through the guide "
             "route. LTXVAddGuide appends your frame to the video latent as an "
             "extra latent frame and records its position on the conditioning, "
             "where the concat route writes the frame in place. The appended frame "
             "passes through the sampler as ordinary tokens and LTXVCropGuides "
             "removes it afterwards, so keep LTXVCropGuides in the graph or the "
             "decode returns eight extra frames. LTXVAddGuide runs on the video "
             "latent before Concat AV "
             "Latent: it refuses a packed latent. Guide strength is not pinned to "
             "1.0 here. Any other value, or a connected attention_mask, asks for an "
             "additive self-attention bias, and Ulysses re-expresses that bias "
             "exactly: the shipped topology auto resolves to uly2 for LTX at every "
             "canvas, so an attenuated guide renders, while ring and hybrid refuse "
             "it before any pixels because the ring kernel takes no bias argument "
             "(docs/TROUBLESHOOTING.md #80). This graph ships strength 1.0, which "
             "Ulysses and ring both take. The latent packs video with sound, so "
             "cfg2, dp2 and, on two Sparks, single refuse it at any strength. The "
             "released "
             "first-and-last-frame recipe uses 0.7, so a graph diffed against the "
             "stock template will not match at 1.0. Point Load Image at your own "
             "first frame. One guide frame gives 14960 video rows, still even. "
             + FRAMES + " " +
             GATE + " " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name":
                         "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot"
                         ".safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name":
                         "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
                         "type": "ltxv"}},
            # The prompt follows the official guidance given at the LTX 2.5 image to
            # video graph.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "Use the provided start image as the first frame. "
                                 "The camera pushes in slowly and steadily, holding "
                                 "the framing while the light shifts across the scene "
                                 "and dust turns in the air. Small movements build: "
                                 "fabric stirs, a shadow slides a little to the left, "
                                 "a reflection brightens and settles. The push in ends "
                                 "in a medium shot and holds. A low room tone runs "
                                 "under the shot, with distant traffic and the faint "
                                 "creak of a floorboard."},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "pc game, console game, video game, cartoon, "
                                 "childish, ugly"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "ltxc", "type": "LTXVConditioning", "pos": (2, 2),
             "widgets": {"frame_rate": 24.0},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0)}},
            {"key": "vvae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "ltx-2.5-video-vae-bf16.safetensors"}},
            {"key": "avae", "type": "VAELoader", "pos": (0, 5),
             "widgets": {"vae_name": "ltx-2.5-audio-vae-bf16.safetensors"}},
            {"key": "image", "type": "LoadImage", "pos": (0, 3),
             "widgets": {"image": "example.png", "upload": "image"}},
            {"key": "vlatent", "type": "EmptyLTXVLatentVideo", "pos": (1, 4),
             "widgets": {"width": 1280, "height": 704, "length": 121, "batch_size": 1}},
            {"key": "guide", "type": "LTXVAddGuide", "pos": (2, 3),
             "widgets": {"frame_idx": 0, "strength": 1.0},
             "wire": {"positive": ("ltxc", 0), "negative": ("ltxc", 1),
                      "vae": ("vvae", 0), "latent": ("vlatent", 0),
                      "image": ("image", 0)}},
            {"key": "alatent", "type": "LTXVEmptyLatentAudio", "pos": (1, 5),
             "widgets": {"frames_number": 121, "frame_rate": 24.0, "batch_size": 1},
             "wire": {"audio_vae": ("avae", 0)}},
            {"key": "latent", "type": "LTXVConcatAVLatent", "pos": (2, 4),
             "wire": {"video_latent": ("guide", 2),
                      "audio_latent": ("alatent", 0)}},
            {"key": "sigmas", "type": "ManualSigmas", "pos": (2, 5),
             "widgets": {"sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, "
                                   "0.725, 0.421875, 0.0"}},
            {"key": "sampler", "type": "KSamplerSelect", "pos": (1, 6),
             "widgets": {"sampler_name": "euler_ancestral"}},
            {"key": "noise", "type": "RandomNoise", "pos": (1, 7),
             "widgets": {"noise_seed": 42}},
            {"key": "guider", "type": "DGXMonarchCFGGuider", "pos": (3, 0),
             "widgets": {"cfg": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("guide", 0),
                      "negative": ("guide", 1)}},
            {"key": "sc", "type": "DGXMonarchSamplerCustom", "pos": (3, 1),
             "wire": {"noise": ("noise", 0), "guider": ("guider", 0),
                      "sampler": ("sampler", 0), "sigmas": ("sigmas", 0),
                      "latent_image": ("latent", 0)}},
            # Crop Guides takes a plain video latent, so the packed pair splits
            # first; the audio half needs no cropping.
            {"key": "sep", "type": "LTXVSeparateAVLatent", "pos": (4, 0),
             "wire": {"av_latent": ("sc", 0)}},
            {"key": "crop", "type": "LTXVCropGuides", "pos": (4, 1),
             "wire": {"positive": ("guide", 0), "negative": ("guide", 1),
                      "latent": ("sep", 0)}},
            {"key": "vdec", "type": "VAEDecodeTiled", "pos": (5, 1),
             "widgets": {"tile_size": 512, "overlap": 64, "temporal_size": 64,
                         "temporal_overlap": 16},
             "wire": {"samples": ("crop", 2), "vae": ("vvae", 0)}},
            {"key": "adec", "type": "LTXVAudioVAEDecode", "pos": (5, 2),
             "wire": {"samples": ("sep", 1), "audio_vae": ("avae", 0)}},
            {"key": "simg", "type": "SaveImage", "pos": (6, 1),
             "widgets": {"filename_prefix": "dgx_monarch_ltx25_i2v_guide"},
             "wire": {"images": ("vdec", 0)}},
            {"key": "saud", "type": "SaveAudioAdvanced", "pos": (6, 2),
             "widgets": {"filename_prefix": "audio/dgx_monarch_ltx25_i2v_guide",
                         "format": "flac"},
             "wire": {"audio": ("adec", 0)}},
        ],
    },
    "dgx-monarch-ltx25-flf2v": {
        "title": "LTX 2.5 first and last frame to video with sound",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "LTX 2.5 first and last frame to video with sound at 1280x704, 121 "
             "frames. Two LTXVAddGuide nodes chain on the video latent: the first "
             "at frame_idx 0 for your opening frame, the second at frame_idx -1, "
             "which counts back from the end. Both append a latent frame, so the "
             "video stream carries 15840 rows here, still even at world 2, and "
             "LTXVCropGuides strips both before the decode. Guide strength is 1.0 "
             "on both "
             "guides here, which Ulysses and ring both take. Any other value, or "
             "a "
             "connected attention_mask, asks for an additive self-attention bias, "
             "and Ulysses re-expresses that bias exactly: the shipped topology auto "
             "resolves to uly2 for LTX at every canvas, so an attenuated guide "
             "renders, while ring and hybrid refuse it before any pixels because the "
             "ring kernel takes no bias argument (docs/TROUBLESHOOTING.md #80). "
             "The latent packs video with sound, so cfg2, dp2 and, on two Sparks, "
             "single refuse it at any strength. The released "
             "recipe runs strength 0.7 on both guides, so a graph diffed against the "
             "stock template will not match at 1.0. The decode reads the sampler's "
             "denoised output, slot 1, as the released first-and-last-frame recipe "
             "does; slot 0 is the plain sample. The sampler is euler, not the "
             "euler_ancestral its three siblings ship, because the released recipes "
             "differ: the official first-and-last-frame graph reaches this sigma "
             "list through SamplerEulerAncestral at eta 0.0, which adds no "
             "ancestral noise and is plain euler, while the official text-to-video "
             "and image-to-video graphs ask KSamplerSelect for euler_ancestral "
             "and "
             "get comfy's eta 1.0. Point both Load Image nodes at your own frames. "
             + FRAMES + " " +
             GATE + " " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name":
                         "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot"
                         ".safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name":
                         "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
                         "type": "ltxv"}},
            # The official guidance for a first-and-last-frame prompt: describe the
            # transition, the camera move and the audio, and keep both frames named.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "Use the provided start image as the first frame and "
                                 "the provided end image as the final frame. A single "
                                 "continuous take carries the scene from the first "
                                 "framing to the last, the camera moving steadily and "
                                 "without a cut while the light keeps the same "
                                 "direction and warmth throughout. The motion resolves "
                                 "exactly on the closing composition and settles "
                                 "there. A quiet room tone runs the length of the "
                                 "shot, with a soft rustle as the movement finishes."},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "pc game, console game, video game, cartoon, "
                                 "childish, ugly"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "ltxc", "type": "LTXVConditioning", "pos": (2, 2),
             "widgets": {"frame_rate": 24.0},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0)}},
            {"key": "vvae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "ltx-2.5-video-vae-bf16.safetensors"}},
            {"key": "avae", "type": "VAELoader", "pos": (0, 5),
             "widgets": {"vae_name": "ltx-2.5-audio-vae-bf16.safetensors"}},
            {"key": "first", "type": "LoadImage", "pos": (0, 3),
             "title": "Load Image (first frame)",
             "widgets": {"image": "example.png", "upload": "image"}},
            {"key": "last", "type": "LoadImage", "pos": (0, 6),
             "title": "Load Image (last frame)",
             "widgets": {"image": "example.png", "upload": "image"}},
            {"key": "vlatent", "type": "EmptyLTXVLatentVideo", "pos": (1, 4),
             "widgets": {"width": 1280, "height": 704, "length": 121, "batch_size": 1}},
            {"key": "g1", "type": "LTXVAddGuide", "pos": (2, 3),
             "widgets": {"frame_idx": 0, "strength": 1.0},
             "wire": {"positive": ("ltxc", 0), "negative": ("ltxc", 1),
                      "vae": ("vvae", 0), "latent": ("vlatent", 0),
                      "image": ("first", 0)}},
            # The second guide reads the first one's conditioning, so the two
            # keyframe records stack in the order the model expects.
            {"key": "g2", "type": "LTXVAddGuide", "pos": (3, 3),
             "widgets": {"frame_idx": -1, "strength": 1.0},
             "wire": {"positive": ("g1", 0), "negative": ("g1", 1),
                      "vae": ("vvae", 0), "latent": ("g1", 2),
                      "image": ("last", 0)}},
            {"key": "alatent", "type": "LTXVEmptyLatentAudio", "pos": (1, 5),
             "widgets": {"frames_number": 121, "frame_rate": 24.0, "batch_size": 1},
             "wire": {"audio_vae": ("avae", 0)}},
            {"key": "latent", "type": "LTXVConcatAVLatent", "pos": (3, 4),
             "wire": {"video_latent": ("g2", 2),
                      "audio_latent": ("alatent", 0)}},
            {"key": "sigmas", "type": "ManualSigmas", "pos": (2, 5),
             "widgets": {"sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, "
                                   "0.725, 0.421875, 0.0"}},
            # The released first-and-last-frame recipe reaches this schedule through
            # Sampler Euler Ancestral at eta 0.0, which injects no ancestral noise
            # and reduces to plain euler; the three other 2.5 templates follow their
            # own official graphs, which ask KSampler Select for euler_ancestral and
            # so keep comfy's eta 1.0 default. The recipes differ, not the port.
            {"key": "sampler", "type": "KSamplerSelect", "pos": (1, 6),
             "widgets": {"sampler_name": "euler"}},
            {"key": "noise", "type": "RandomNoise", "pos": (1, 7),
             "widgets": {"noise_seed": 42}},
            {"key": "guider", "type": "DGXMonarchCFGGuider", "pos": (4, 0),
             "widgets": {"cfg": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("g2", 0),
                      "negative": ("g2", 1)}},
            {"key": "sc", "type": "DGXMonarchSamplerCustom", "pos": (4, 1),
             "wire": {"noise": ("noise", 0), "guider": ("guider", 0),
                      "sampler": ("sampler", 0), "sigmas": ("sigmas", 0),
                      "latent_image": ("latent", 0)}},
            {"key": "sep", "type": "LTXVSeparateAVLatent", "pos": (5, 0),
             "wire": {"av_latent": ("sc", 1)}},
            {"key": "crop", "type": "LTXVCropGuides", "pos": (5, 1),
             "wire": {"positive": ("g2", 0), "negative": ("g2", 1),
                      "latent": ("sep", 0)}},
            {"key": "vdec", "type": "VAEDecodeTiled", "pos": (6, 1),
             "widgets": {"tile_size": 512, "overlap": 64, "temporal_size": 64,
                         "temporal_overlap": 16},
             "wire": {"samples": ("crop", 2), "vae": ("vvae", 0)}},
            {"key": "adec", "type": "LTXVAudioVAEDecode", "pos": (6, 2),
             "wire": {"samples": ("sep", 1), "audio_vae": ("avae", 0)}},
            {"key": "simg", "type": "SaveImage", "pos": (7, 1),
             "widgets": {"filename_prefix": "dgx_monarch_ltx25_flf2v"},
             "wire": {"images": ("vdec", 0)}},
            {"key": "saud", "type": "SaveAudioAdvanced", "pos": (7, 2),
             "widgets": {"filename_prefix": "audio/dgx_monarch_ltx25_flf2v",
                         "format": "flac"},
             "wire": {"audio": ("adec", 0)}},
        ],
    },
    "dgx-monarch-hunyuan-image": {
        "title": "HunyuanImage 2.1 text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "HunyuanImage 2.1 text to image at 2048x2048, 20 steps at cfg 3.5. A "
             "17B DiT: auto picks uly2 on a configured pair at every resolution, and "
             "on 2026-10-06 this graph's uly2 render matched the single-GPU output exactly. "
             "The negative comes from Conditioning Zero Out instead of an empty text "
             "encode, which keeps the two conditionings the same length, so an "
             "explicit cfg2 preset splits one batched call. The vendor's own code "
             "encodes an empty prompt for the negative instead, and runs 50 steps. "
             "Conditioning Zero Out leaves the glyph tokens of quoted words in the "
             "negative, so guidance does not strengthen those words. A real negative of "
             "another length, with quoted text or without, runs on cfg2 too: each "
             "Spark runs one of the two prompts whole. On 2026-12-27 a long "
             "prompt against a short negative read bytes equal to one GPU that "
             "way, with the FP8 file at 1024 square and 2 steps. Put any words "
             "you want rendered in "
             "double quotes: the tokenizer builds glyph tokens only from quoted "
             "spans, so without them the second text encoder this graph loads does "
             "nothing. The refiner is a separate checkpoint with its own VAE and "
             "latent layout, so it cannot resample this graph's latent: "
             "decode with the 2.1 VAE, re-encode the pixels with "
             "hunyuan_image_refiner_vae_fp16.safetensors, pass both conditionings "
             "through Hunyuan Latent Refiner, then sample the refiner checkpoint "
             "for 4 steps at cfg 1.0. " + GATE + " Expects "
             "hunyuanimage2.1_fp8_e4m3fn.safetensors in models/diffusion_models, "
             "qwen_2.5_vl_7b_fp8_scaled.safetensors plus "
             "byt5_small_glyphxl_fp16.safetensors in models/text_encoders, and "
             "hunyuan_image_2.1_vae_fp16.safetensors in models/vae; the refiner "
             "stage adds hunyuanimage2.1_refiner_fp8_e4m3fn.safetensors and "
             "hunyuan_image_refiner_vae_fp16.safetensors to the same two "
             "folders. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "hunyuanimage2.1_fp8_e4m3fn.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "DualCLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name1": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                         "clip_name2": "byt5_small_glyphxl_fp16.safetensors",
                         "type": "hunyuan_image"}},
            # A long prompt carrying one quoted span: the tokenizer builds byt5
            # glyph tokens only from double-quoted text, so the second encoder this
            # graph loads is inert on a prompt without one.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "A weathered brass compass resting on a folded "
                                 "nautical chart in a lighthouse keeper's study, "
                                 "late afternoon light raking across the desk "
                                 "through a salt streaked window. The chart shows "
                                 "hand inked coastlines, depth soundings and a "
                                 "pencilled course line; a small card tucked under "
                                 "the compass rim reads \"TRUE NORTH\" in crisp "
                                 "letterpress capitals. Beside it sit a stub of red "
                                 "wax, a coil of tarred twine and a chipped enamel "
                                 "mug. Warm amber light against cool teal shadow, "
                                 "fine grain in the aged paper, tarnish and "
                                 "fingerprints on the brass, shallow depth of field "
                                 "with the far edge of the desk softening into haze. "
                                 "Photographic realism, 2K detail, natural colour."},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "ConditioningZeroOut", "pos": (2, 2),
             "wire": {"conditioning": ("pos", 0)}},
            {"key": "latent", "type": "EmptyHunyuanImageLatent", "pos": (2, 3),
             "widgets": {"width": 2048, "height": 2048, "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 3.5},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "hunyuan_image_2.1_vae_fp16.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_hunyuan_image"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-hunyuan-video": {
        "title": "HunyuanVideo 1.5 text to video",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "HunyuanVideo 1.5 text to video at 1280x720, 121 frames (about 5 s at "
             "24 fps), 20 steps at cfg 6.0. An 8.3B DiT with a /16 spatial latent, "
             "so use the Empty Hunyuan Video 1.5 Latent node, not the 1.0 node "
             "beside "
             "it in the menu. auto picks uly2 on a configured pair. The "
             "super-resolution checkpoints are a separate stage with an explicit "
             "topology, not part of this graph. Quoted text in the prompt adds ByT5 "
             "glyph tokens, which uly2 handles. An explicit cfg2 preset takes them "
             "too: with prompts of different length each Spark runs one of the "
             "two whole, and on 2026-12-27 a long prompt against a short negative "
             "read bytes equal to one GPU that way, with the FP16 file at "
             "832x480, 33 frames and 2 steps. The negative is "
             "empty, as the official template ships it. Under uly2 the conditional "
             "and unconditional text streams shard separately, and the pad row an "
             "odd stream takes is dropped from attention: on 2026-10-06 a uly2 "
             "one-step render of this file at this shape, with 77 text rows, was "
             "equal to the single-GPU output. " +
             FRAMES + " " + GATE + " Expects "
             "hunyuanvideo1.5_720p_t2v_fp16.safetensors in models/diffusion_models, "
             "qwen_2.5_vl_7b_fp8_scaled.safetensors plus "
             "byt5_small_glyphxl_fp16.safetensors in models/text_encoders, and "
             "hunyuanvideo15_vae_fp16.safetensors in models/vae. Use the 1.5 VAE, not "
             "the 1.0 one. Filenames, shape and sampler values follow the official "
             "ComfyUI 720p text to video template; for the Hunyuan team's quality "
             "setting, their own table asks for shift 9 at 50 steps. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "hunyuanvideo1.5_720p_t2v_fp16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "DualCLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name1": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                         "clip_name2": "byt5_small_glyphxl_fp16.safetensors",
                         "type": "hunyuan_video_15"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "A paper airplane released from the top of a "
                                 "skyscraper, gliding through urban canyons, "
                                 "crossing traffic, flying over streets, spiraling "
                                 "upward between buildings. The camera follows the "
                                 "paper airplane's perspective, shooting cityscape "
                                 "in first-person POV, finally flying toward the "
                                 "sunset, disappearing in golden light. Creative "
                                 "camera movement, free perspective, dreamlike "
                                 "colors."},
             "wire": {"clip": ("clip", 0)}},
            # The official template and the vendor CLI both ship an empty negative,
            # and the tokenizer prevents an empty text encode from collapsing.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": ""},
             "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptyHunyuanVideo15Latent", "pos": (2, 3),
             "widgets": {"width": 1280, "height": 720, "length": 121,
                         "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 6.0},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "hunyuanvideo15_vae_fp16.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_hunyuan_video"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-kandinsky5-image": {
        "title": "Kandinsky 5 text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Kandinsky 5 text to image at 1024x1024, 50 steps at cfg 3.5. Model "
             "Sampling SD3 (DGX Monarch) carries shift 3 because the official Image "
             "workflow does, but ComfyUI already defaults to 3 for this model, so the node "
             "restates the value instead of changing it: it puts the number where "
             "you can see and change it. In the two Video templates the node does "
             "override the default. The text side is two encoders in one Load "
             "CLIP (Dual) node, and the Kandinsky text encode node takes the "
             "prompt twice, "
             "once per encoder. The latent is the native 16-channel image layout, "
             "which EmptySD3LatentImage builds. auto picks uly2 at every "
             "resolution. " + GATE + " Expects "
             "kandinsky5lite_t2i.safetensors in models/diffusion_models, "
             "clip_l.safetensors plus qwen_2.5_vl_7b_fp8_scaled.safetensors in "
             "models/text_encoders, and the Flux VAE, ae.safetensors, in models/vae: "
             "the image model uses the Flux latent layout and has no VAE of its "
             "own. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "kandinsky5lite_t2i.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "shift", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 0),
             "widgets": {"shift": 3.0}, "wire": {"model": ("unet", 0)}},
            {"key": "clip", "type": "DualCLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name1": "clip_l.safetensors",
                         "clip_name2": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                         "type": "kandinsky5_image"}},
            # Both encoder fields take the official demo prompt.
            {"key": "pos", "type": "CLIPTextEncodeKandinsky5", "pos": (1, 2),
             "widgets": {"clip_l": _KANDINSKY5_IMAGE_PROMPT,
                         "qwen25_7b": _KANDINSKY5_IMAGE_PROMPT},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncodeKandinsky5", "pos": (1, 3),
             "widgets": {"clip_l": "", "qwen25_7b": ""},
             "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptySD3LatentImage", "pos": (2, 3),
             "widgets": {"width": 1024, "height": 1024}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 50, "cfg": 3.5},
             "wire": {"model": ("shift", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "ae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_kandinsky5_image"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-kandinsky5-video-lite": {
        "title": "Kandinsky 5 Video Lite text to video",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Kandinsky 5 Video Lite text to video at 768x512, 121 frames (about 5 s "
             "at 24 fps, 31 latent frames), 50 steps at cfg 5.0 with euler_ancestral "
             "on the beta schedule. Video runs SD3 sampling shift 5, where ComfyUI's "
             "default for this model is 10, so Model Sampling SD3 (DGX Monarch) stays in "
             "the chain; without it the graph does not reproduce the official "
             "workflow. Lite fits resident on one Spark, so FSDP was never exercised "
             "for it; auto picks uly2 on a configured pair. " + FRAMES + " " + GATE +
             " Expects kandinsky5lite_t2v_sft_5s.safetensors in "
             "models/diffusion_models, clip_l.safetensors plus "
             "qwen_2.5_vl_7b_fp8_scaled.safetensors in models/text_encoders, and the "
             "HunyuanVideo VAE, hunyuan_video_vae_bf16.safetensors, in models/vae: "
             "the video models use the HunyuanVideo latent layout and have no VAE of "
             "their own. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "kandinsky5lite_t2v_sft_5s.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "shift", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 0),
             "widgets": {"shift": 5.0}, "wire": {"model": ("unet", 0)}},
            {"key": "clip", "type": "DualCLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name1": "clip_l.safetensors",
                         "clip_name2": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                         "type": "kandinsky5"}},
            {"key": "pos", "type": "CLIPTextEncodeKandinsky5", "pos": (1, 2),
             "widgets": {"clip_l": _KANDINSKY5_LITE_PROMPT,
                         "qwen25_7b": _KANDINSKY5_LITE_PROMPT},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncodeKandinsky5", "pos": (1, 3),
             "widgets": {"clip_l": "", "qwen25_7b": ""},
             "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptyHunyuanLatentVideo", "pos": (2, 3),
             "widgets": {"width": 768, "height": 512, "length": 121,
                         "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 50, "cfg": 5.0,
                         "sampler_name": "euler_ancestral", "scheduler": "beta"},
             "wire": {"model": ("shift", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "hunyuan_video_vae_bf16.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_kandinsky5_video_lite"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-kandinsky5-video-pro": {
        "title": "Kandinsky 5 Video Pro text to video",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Kandinsky 5 Video Pro text to video at 768x512, 121 frames (about 5 s "
             "at 24 fps, 31 latent frames), 50 steps at cfg 5.0 with euler_ancestral "
             "on the beta schedule. No official ComfyUI workflow ships for Pro, so "
             "those values come from the official Lite workflow and the vendor's "
             "own Pro config. It is the Lite graph with the Pro checkpoint and the "
             "same SD3 sampling shift 5, where ComfyUI's default for this model is "
             "10. Pro is the 4096-dim model: if it does not fit resident, set "
             "the Init topology to uly2+fsdp, which shards the weights across the "
             "pair for capacity and takes roughly twice the time. FSDP adds "
             "capacity, never speed. " + FSDP_RULES + " Pro passed under explicit "
             "FSDP with a full render and an exact one-step comparison; LoRA on FSDP "
             "and quantized Pro files have no FSDP test. " +
             FRAMES + " " + GATE + " Expects "
             "kandinsky5pro_t2v_sft_5s.safetensors in models/diffusion_models, "
             "clip_l.safetensors plus qwen_2.5_vl_7b_fp8_scaled.safetensors in "
             "models/text_encoders, and the HunyuanVideo VAE, "
             "hunyuan_video_vae_bf16.safetensors, in models/vae. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "kandinsky5pro_t2v_sft_5s.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "shift", "type": "DGXMonarchModelSamplingSD3", "pos": (2, 0),
             "widgets": {"shift": 5.0}, "wire": {"model": ("unet", 0)}},
            {"key": "clip", "type": "DualCLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name1": "clip_l.safetensors",
                         "clip_name2": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                         "type": "kandinsky5"}},
            {"key": "pos", "type": "CLIPTextEncodeKandinsky5", "pos": (1, 2),
             "widgets": {"clip_l": _KANDINSKY5_PRO_PROMPT,
                         "qwen25_7b": _KANDINSKY5_PRO_PROMPT},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncodeKandinsky5", "pos": (1, 3),
             "widgets": {"clip_l": "", "qwen25_7b": ""},
             "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptyHunyuanLatentVideo", "pos": (2, 3),
             "widgets": {"width": 768, "height": 512, "length": 121,
                         "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 50, "cfg": 5.0,
                         "sampler_name": "euler_ancestral", "scheduler": "beta"},
             "wire": {"model": ("shift", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "hunyuan_video_vae_bf16.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_kandinsky5_video_pro"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-cogvideox-t2v": {
        "title": "CogVideoX text to video",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "CogVideoX text to video at 1360x768, 45 frames (about 2.8 s at 16 fps), "
             "50 steps at cfg 6.0. " + COGVIDEO_SAMPLING + "ComfyUI pads every prompt of this family to at "
             "least 226 tokens and does not cut a longer one, so the positive and "
             "the negative match in length up to 226 tokens each. cfg2 runs a "
             "longer prompt too. The auto table has no cfg2 row for "
             "this family, though, so auto picks uly2 at every resolution; for the CFG split, set the Init "
             "topology to cfg2 by hand. 1360x768 is the only size the vendor "
             "supports for text to video with 1.5. The latent frame count must "
             "be even, because 1.5 patches two latent frames at once and the "
             "transformer pads an odd count by wrapping frame 0 around: pick 45, "
             "53, 61, 69, 77 or 85, which are 8 apart. The length box moves in steps "
             "of 4, and the steps between those, the vendor's 81 included, give an "
             "odd count. Change the three latent widgets together. A "
             "CogVideoX 1.0-layout LoRA skips every key on a 1.5 checkpoint and "
             "raises no error. " + FRAMES + " " + GATE +
             " Expects CogVideoX_1_5_5b_T2V_bf16.safetensors in "
             "models/diffusion_models, t5xxl_fp16.safetensors in "
             "models/text_encoders, and cogvideox_vae_bf16.safetensors in models/vae. "
             "The checkpoint must be in the ComfyUI layout: the diffusers-layout file "
             "of the same name on Kijai/CogVideoX-comfy does not load, and "
             "docs/TROUBLESHOOTING.md #102 gives the key rename that converts it. " +
             DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "CogVideoX_1_5_5b_T2V_bf16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # ComfyUI's own sampling for this family does not fit a KSampler
            # (docs/TROUBLESHOOTING.md #160).
            {"key": "sampling", "type": "DGXMonarchModelSamplingDiscrete", "pos": (2, 0),
             "widgets": {"sampling": "v_prediction", "zsnr": True},
             "wire": {"model": ("unet", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "t5xxl_fp16.safetensors", "type": "cogvideox"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "a hot air balloon rising over a patchwork of "
                                 "fields at dawn, slow ascent"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "blurry, low quality, distorted, watermark, text"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptyHunyuanLatentVideo", "pos": (2, 3),
             "widgets": {"width": 1360, "height": 768, "length": 45,
                         "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 50, "cfg": 6.0},
             "wire": {"model": ("sampling", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "cogvideox_vae_bf16.safetensors"}},
            # Tiled, as in the image to video template at this canvas.
            {"key": "dec", "type": "VAEDecodeTiled", "pos": (4, 1),
             "widgets": {"tile_size": 512, "overlap": 64, "temporal_size": 64,
                         "temporal_overlap": 16},
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_cogvideox"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-cogvideox-i2v": {
        "title": "CogVideoX image to video",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "CogVideoX image to video at 1360x768, 45 frames (about 2.8 s at 16 fps), "
             "50 steps at cfg 6.0. " + COGVIDEO_SAMPLING + "Point Load Image at your own first frame; the "
             "shipped filename is a placeholder, and Upscale Image puts it on the "
             "latent canvas before the VAE sees it. Comfy ships no CogVideoX image "
             "node, so the bridge is VAE Encode, LatentMultiply and the stock Hunyuan "
             "Latent Refiner, which only puts that one encoded frame into both "
             "conditionings as the concat latent; the model zero pads it to the length "
             "of the clip, as the vendor pipeline does. This model ignores the "
             "refiner's noise_augmentation, and its LATENT output stays unwired: "
             "Empty Hunyuan Video 1.0 Latent builds the real canvas. "
             "LatentMultiply is at 2.04 "
             "because the 1.5 image to video weights were trained on a start image "
             "divided by the VAE's scale factor 0.7, and ComfyUI multiplies by it. Set "
             "it to 1.0 for CogVideoX 1.0 image to video or Fun inpaint weights "
             "(docs/TROUBLESHOOTING.md #160). "
             "Keep every node on the image path wired: with an input missing "
             "there ComfyUI refuses the prompt. Without the Hunyuan Latent "
             "Refiner in the path the graph renders text to video, with no error. "
             "The 1.5 image to video card asks for the short side at 768 and "
             "the long side between 768 and 1360 and divisible by 16, and the latent "
             "frame count must be even because 1.5 patches two latent frames at "
             "once, so 45 frames is safe where the vendor's 81 is not; 53, 61, 69, "
             "77 and 85 are the longer safe lengths. The length box moves in steps "
             "of 4, and the steps between those give an odd count. "
             "ComfyUI pads every prompt of this family to "
             "at least 226 tokens and does not cut a longer one; cfg2 runs "
             "both, but the auto table has no cfg2 row for this family and picks uly2 at every resolution; for the CFG split, set the Init "
             "topology to cfg2 by hand. A CogVideoX 1.0-layout LoRA skips every key "
             "on a 1.5 checkpoint and raises no error, and the 1.0 files sit beside "
             "the 1.5 one under nearly the same name. On 2026-12-27 this graph "
             "rendered as shipped on two Sparks, on uly2 in about 11 minutes, and "
             "the result is not noise. After 4 of the 50 steps it was close to "
             "ComfyUI's own nodes on one GPU but not equal, NRMS 0.0014. "
             "Diffusers-layout loading and inpaint are not "
             "covered. " + FRAMES +
             " " + GATE + " Expects CogVideoX_1_5_5b_I2V_bf16.safetensors in "
             "models/diffusion_models, t5xxl_fp16.safetensors in "
             "models/text_encoders, and cogvideox_vae_bf16.safetensors in models/vae. "
             "The checkpoint must be in the ComfyUI layout: the diffusers-layout file "
             "of the same name on Kijai/CogVideoX-comfy does not load, and "
             "docs/TROUBLESHOOTING.md #102 gives the key rename that converts it. " +
             DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "CogVideoX_1_5_5b_I2V_bf16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # ComfyUI's own sampling for this family does not fit a KSampler
            # (docs/TROUBLESHOOTING.md #160).
            {"key": "sampling", "type": "DGXMonarchModelSamplingDiscrete", "pos": (2, 0),
             "widgets": {"sampling": "v_prediction", "zsnr": True},
             "wire": {"model": ("unet", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "t5xxl_fp16.safetensors", "type": "cogvideox"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "A weathered wooden sailboat drifts across a calm "
                                 "turquoise bay in the late afternoon. The single sail "
                                 "fills slowly as a light breeze crosses the water and "
                                 "the hull rocks with an even, unhurried rhythm. "
                                 "Sunlight scatters into bright moving ripples along "
                                 "the surface, and a thin trail of white foam widens "
                                 "behind the stern. The camera holds a steady wide "
                                 "shot and drifts almost imperceptibly to the right, "
                                 "keeping the boat just off center. Distant green "
                                 "headlands soften into a warm haze, seabirds glide in "
                                 "slow arcs overhead, and the whole scene keeps a "
                                 "quiet, cinematic calm."},
             "wire": {"clip": ("clip", 0)}},
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "blurry, low quality, distorted, watermark, text"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "cogvideox_vae_bf16.safetensors"}},
            {"key": "image", "type": "LoadImage", "pos": (0, 5),
             "widgets": {"image": "example.png", "upload": "image"}},
            # VAE Encode never resizes, so the pixels are put on the canvas here
            # instead of letting concat_cond resize the encoded latent.
            {"key": "scale", "type": "ImageScale", "pos": (1, 5),
             "widgets": {"upscale_method": "lanczos", "width": 1360, "height": 768,
                         "crop": "center"},
             "wire": {"image": ("image", 0)}},
            # The CogVideoX VAE is 3D, so one image encodes to a one-frame latent
            # and CogVideoX.concat_cond zero pads it to the clip.
            {"key": "enc", "type": "VAEEncode", "pos": (2, 5),
             "wire": {"pixels": ("scale", 0), "vae": ("vae", 0)}},
            # The 1.5 image-to-video weights expect the start latent divided by the
            # VAE's scale factor (invert_scale_latents in the vendor's vae/config.json),
            # and concat_cond multiplies by it: 1 / 0.7**2 = 2.0408, in the widget's
            # steps 2.04.
            {"key": "gain", "type": "LatentMultiply", "pos": (2, 6),
             "widgets": {"multiplier": 2.04}, "wire": {"samples": ("enc", 0)}},
            # The stock node that sets concat_latent_image from a latent with no
            # mask. Slot 2 (a 32-channel latent of zeros) stays unwired.
            {"key": "i2v", "type": "HunyuanRefinerLatent", "pos": (2, 2),
             "widgets": {"noise_augmentation": 0.0},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0),
                      "latent": ("gain", 0)}},
            {"key": "latent", "type": "EmptyHunyuanLatentVideo", "pos": (2, 4),
             "widgets": {"width": 1360, "height": 768, "length": 45,
                         "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 50, "cfg": 6.0},
             "wire": {"model": ("sampling", 0), "positive": ("i2v", 0),
                      "negative": ("i2v", 1), "latent_image": ("latent", 0)}},
            # A full-frame decode at this canvas prices well past a pair's unified
            # memory, so the tiled decoder is the shipped path.
            {"key": "dec", "type": "VAEDecodeTiled", "pos": (4, 1),
             "widgets": {"tile_size": 512, "overlap": 64, "temporal_size": 64,
                         "temporal_overlap": 16},
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_cogvideox_i2v"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-flux2-t2i": {
        "title": "Flux 2 text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "uly2", "mode": "auto",
                         "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Flux 2 text to image at 1024x1024, 20 steps at cfg 1.0 with the "
             "guidance embed at 4.0. Flux 2 is guidance distilled, so cfg stays at "
             "1.0, and the Conditioning Zero Out negative gives the sampler a real "
             "unconditional; it steers nothing. The FluxGuidance node sets prompt "
             "adherence instead, so change guidance, not cfg. The latent is the Flux "
             "2 layout (128 channels, /16 spatial), which only Empty Flux 2 Latent "
             "builds. The topology is resident uly2 on the fp8mixed repack, "
             "measured 2026-08-21 at 1-step NRMS 0.016 (1024) and 0.022 (1536) "
             "against DP2 with a 20-step render; on 2026-10-06 it was "
             "equal to the dp2 output at 1024 and 1040. The bf16 release with the "
             "`uly2+fsdp` preset carries the 2026-07-28 evidence instead. This graph "
             "ships the resident path. " + FSDP_RULES + " The launch contract admits "
             "this fp8mixed file, but only the bf16 release has an FSDP comparison. "
             + GATE +
             " Expects flux2_dev_fp8mixed.safetensors in "
             "models/diffusion_models, mistral_3_small_flux2_bf16.safetensors in "
             "models/text_encoders, and flux2-vae.safetensors in models/vae. " +
             DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             # Resident uly2 wants the fp8mixed repack (2026-08-21 evidence);
             # the literal bf16 release belongs to the `uly2+fsdp` preset and
             # its 2026-07-28 scope (benchmark/flux2_cross_topology_matrix.toml).
             "widgets": {"unet_name": "flux2_dev_fp8mixed.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "mistral_3_small_flux2_bf16.safetensors",
                         "type": "flux2"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "high fashion, vintage couture, street photography, "
                                 "luxury fashion shoot, neo brutalist architecture, "
                                 "pastel paints"},
             "wire": {"clip": ("clip", 0)}},
            # The guidance embed, not cfg, is what steers a distilled Flux 2. With
            # no such node comfy falls back to 3.5; the official graph sets 4.0.
            # Zero Out reads the guided conditioning, so both branches carry the
            # same guidance key and the same token count.
            {"key": "guid", "type": "FluxGuidance", "pos": (2, 1),
             "widgets": {"guidance": 4.0},
             "wire": {"conditioning": ("pos", 0)}},
            {"key": "neg", "type": "ConditioningZeroOut", "pos": (2, 2),
             "wire": {"conditioning": ("guid", 0)}},
            {"key": "latent", "type": "EmptyFlux2LatentImage", "pos": (2, 3),
             "widgets": {"width": 1024, "height": 1024, "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("guid", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "flux2-vae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_flux2"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-ideogram4-t2i": {
        "title": "Ideogram 4 text to image (dual model CFG)",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "uly2", "mode": "auto",
                         "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Ideogram 4 text to image at 1024x1024, 20 steps at cfg 7.0. Two things "
             "set this family apart. First, the unconditional pass is a separate "
             "checkpoint, so there is no CFG batch to split: the second loader holds "
             "the unconditional model, the Dual Model Guider (DGX Monarch) drives "
             "both, and the "
             "negative input stays unconnected for the text-free unconditional. "
             "Both models are resident at once, so budget memory for the pair. "
             "Second, the topology is uly2, the row auto resolves to for this "
             "family: on 2026-08-11 uly2 matched the DP2 reference at 1-step NRMS "
             "0.000 on this exact fp8 pair, and on 2026-10-06 this graph's uly2 "
             "render matched the single-GPU output exactly on the bf16, fp8 and int8 pairs. "
             "Ring2 measured 0.102 against the 0.100 limit and is an explicit "
             "diagnostic only. On 2026-08-21 the MXFP8 pair passed that limit on uly2 "
             "and the NVFP4 pair failed it; other quantizations inherit the head-divisible "
             "choice with no hardware claim of their own. The prompt is the "
             "structured JSON this family expects, not a plain sentence: plain text "
             "is accepted but performs worse and raises the safety filter's "
             "false-positive rate, and the caption is validated against a schema, "
             "so compositional_deconstruction with its background and elements is "
             "required and the key order inside style_description is fixed. The "
             "JSON sits in Text (Multiline) and reaches CLIP Text Encode through a "
             "link: typed into CLIP Text Encode's own box, the browser's dynamic "
             "prompt pass would strip its braces on Queue and send broken JSON. The "
             "official presets drop guidance to 3 for the final polish steps, which "
             "the DGX Monarch guider cannot express, so this template runs the "
             "vendor's constant-guidance mode at cfg 7.0. Sigmas come from the stock "
             "Ideogram 4 Scheduler, so keep its width and height equal to the "
             "latent's. " + GATE + " " + GATE_DUAL_PLACEMENTS +
             " Expects ideogram4_fp8_scaled.safetensors plus "
             "ideogram4_unconditional_fp8_scaled.safetensors in "
             "models/diffusion_models, qwen3vl_8b_fp8_scaled.safetensors in "
             "models/text_encoders, and the Flux 2 VAE, flux2-vae.safetensors, in "
             "models/vae: this family uses the Flux 2 latent layout and has no "
             "VAE of its own. The two diffusion files come from "
             "Comfy-Org/Ideogram-4, the encoder from Comfy-Org/Qwen3-VL and the "
             "VAE from Comfy-Org/flux2-dev. The VAE and "
             "the decode tail come from the stock node definitions."},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "ideogram4_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "uncond", "type": "DGXMonarchUncondUNETLoader", "pos": (1, 1),
             "widgets": {"unet_name":
                         "ideogram4_unconditional_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen3vl_8b_fp8_scaled.safetensors",
                         "type": "ideogram4"}},
            # The caption reaches CLIP Text Encode through a link; IDEOGRAM_CAPTION
            # says why. `text` is a wired widget: build() gives it a socket after
            # `clip`, and its widgets_values slot stays empty.
            {"key": "caption", "type": "PrimitiveStringMultiline", "pos": (0, 3),
             "widgets": {"value": IDEOGRAM_CAPTION}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": ""},
             "wire": {"clip": ("clip", 0), "text": ("caption", 0)}},
            {"key": "latent", "type": "EmptyFlux2LatentImage", "pos": (2, 3),
             "widgets": {"width": 1024, "height": 1024, "batch_size": 1}},
            # mu 0.0 with std 1.75 at 20 steps is the vendor's V4_DEFAULT_20 preset.
            # Its fast preset is 12 steps at mu 0.5, and no official preset runs
            # fewer steps.
            {"key": "sched", "type": "Ideogram4Scheduler", "pos": (2, 4),
             "widgets": {"steps": 20, "width": 1024, "height": 1024, "mu": 0.0,
                         "std": 1.75, "alpha": 0.5}},
            {"key": "sampler", "type": "KSamplerSelect", "pos": (1, 4),
             "widgets": {"sampler_name": "euler"}},
            {"key": "noise", "type": "RandomNoise", "pos": (1, 5),
             "widgets": {"noise_seed": 42}},
            {"key": "guider", "type": "DGXMonarchDualModelGuider", "pos": (3, 0),
             "widgets": {"cfg": 7.0},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "model_negative": ("uncond", 0)}},
            {"key": "sc", "type": "DGXMonarchSamplerCustom", "pos": (3, 1),
             "wire": {"noise": ("noise", 0), "guider": ("guider", 0),
                      "sampler": ("sampler", 0), "sigmas": ("sched", 0),
                      "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "flux2-vae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("sc", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_ideogram4"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-flux1-t2i": {
        "title": "Flux 1 text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto",
                         "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Flux 1 Dev text to image at 1024x1024, 20 steps at cfg 1.0, guidance "
             "embed 3.5. Flux 1 Dev is guidance distilled, so cfg stays at 1.0, and "
             "the Conditioning Zero Out negative gives the sampler an unconditional; "
             "it steers nothing. The FluxGuidance node sets prompt adherence, and "
             "its 3.5 is also what comfy applies when the graph has no such node. "
             "topology=auto runs this on one Spark and splits it across the pair "
             "once a cluster.toml is configured. At 1.05 MP no flux row of the auto "
             "table applies, so auto takes the generic uly2 fallback, the mode the "
             "2026-08-11 Flux 1 Dev hardware run covers; on 2026-10-06 this graph's uly2 "
             "render matched the single-GPU output exactly. Sequence-parallel shards the "
             "text and the image stream separately. 1024x1024 and the shipped prompt "
             "both divide by two, so nothing pads. A stream that does not divide "
             "is padded, and its pad rows are excluded from every attention call: "
             "on 2026-10-06 BF16 uly2 matched the dp2 latents exactly at 1024 and "
             "1448 pixels a side, with odd and even image rows and with 313 and 316 "
             "text rows. A prompt past the T5 floor of 256 tokens to an "
             "odd length pads the text stream, and an odd canvas such as 1456 "
             "square, 91 by 91 = 8281 rows, pads the image stream. For Flux 1 "
             "Schnell, point the loader at flux1-schnell.safetensors and set steps "
             "to 4, nothing else; the guidance value is then ignored, because that "
             "checkpoint carries no guidance embed. Schnell has its own record: on "
             "2026-08-21 uly2 matched DP2 at 1-step NRMS 0.048 at 1024x1024 and its "
             "4-step render passed; no padded Schnell render has been measured. "
             "XLabs-format LoRAs do not load here; use a converted release. " + GATE +
             " Expects flux1-dev.safetensors in models/diffusion_models, "
             "clip_l.safetensors and t5xxl_fp16.safetensors in models/text_encoders, and "
             "ae.safetensors in models/vae; flux1-dev-fp8.safetensors is an all in one "
             "checkpoint for models/checkpoints, not a diffusion-model file. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "flux1-dev.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "DualCLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name1": "clip_l.safetensors",
                         "clip_name2": "t5xxl_fp16.safetensors", "type": "flux"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "A fairy tale scene of a young girl with silver "
                                 "curly hair wearing a delicate white dress, standing "
                                 "among crystal butterflies and glowing glass roses. "
                                 "The scene is filled with soft magical light, like a "
                                 "dream from a fantasy world."},
             "wire": {"clip": ("clip", 0)}},
            # The guidance embed, not cfg, is what steers a distilled Flux 1. 3.5 is
            # both the node default and the value comfy applies with no node in the
            # graph, so this node changes nothing until the value is moved. Set it
            # explicitly: the stock default map in _default_for carries no
            # `guidance` key.
            {"key": "guid", "type": "FluxGuidance", "pos": (2, 2),
             "widgets": {"guidance": 3.5},
             "wire": {"conditioning": ("pos", 0)}},
            # Zero out the guided conditioning, so both branches carry the same
            # guidance key and the same token count. At cfg 1.0 comfy skips the
            # unconditional pass; the sampler still requires the input.
            {"key": "neg", "type": "ConditioningZeroOut", "pos": (2, 3),
             "wire": {"conditioning": ("guid", 0)}},
            {"key": "latent", "type": "EmptySD3LatentImage", "pos": (1, 3),
             "widgets": {"width": 1024, "height": 1024, "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("guid", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "ae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_flux1"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-chroma-t2i": {
        "title": "Chroma 1 HD text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Chroma 1 HD text to image at 1024x1024, 26 steps at cfg 3.5 with euler "
             "and the beta scheduler. Model Sampling AuraFlow (DGX Monarch) sets the "
             "shift to 1.0, as the ComfyUI workflow of the model's creator does; "
             "without it ComfyUI samples this family at a shift of about 3.16, which "
             "spends fewer steps on fine detail. topology=auto runs it on one "
             "Spark. On a configured pair below 1.2 MP with cfg above 1.0 it "
             "picks cfg2 for a bf16, fp8 or int8 checkpoint when the prompt and "
             "the negative encode to different text rows; an equal pair takes "
             "Ulysses. " + CFG2_KEPT_PAIRS + CFG2_PLAIN_PAIRS +
             "1024x1024 is 1.05 MP and the shipped pair counts 100 and 28 rows, "
             "so the shipped fp8 graph lands on cfg2. The negative is a real "
             "prompt: cfg-parallel pads the shorter side, and each Worker trims "
             "that pad before the model runs. From 1.2 to 1.64 MP auto keeps cfg2 "
             "on the same terms (Campaign K, 2026-10-14), and there an fp8 file "
             "keeps it for an equal pair too. At 1.64 MP and above auto selects "
             "uly2 for every pair: at 1536 square BF16 matched one GPU exactly, "
             "and an fp8 file, which runs SAGE there, read 1-step NRMS 0.072037. "
             "A Chroma stream that does not divide the sequence-parallel degree "
             "is padded and its pad rows are dropped from every attention call, "
             "so an "
             "odd prompt and a blank negative both reach uly2 instead of refusing. "
             "The shipped counts are both even on purpose: that exclusion has a "
             "full-sequence point only under "
             "Ulysses, so on ring or hybrid a padded stream stops with the "
             "waivable ring_pad card. The sharded kernel still refuses an "
             "effective attention mask, so send a masked or regional "
             "conditioning to cfg2 or to a one-GPU run. " + GATE + " Expects "
             "Chroma1-HD-fp8mixed.safetensors in models/diffusion_models, "
             "t5xxl_fp8_e4m3fn_scaled.safetensors in models/text_encoders, and the "
             "Flux VAE, ae.safetensors, in models/vae. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "Chroma1-HD-fp8mixed.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # ComfyUI's class for Chroma takes 1.15 as an exponent, a shift of 3.16.
            {"key": "sampling", "type": "DGXMonarchModelSamplingAuraFlow", "pos": (2, 0),
             "widgets": {"shift": 1.0, "sampling": "flow"},
             "wire": {"model": ("unet", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "t5xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "chroma"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "This is a nature documentary close-up photograph of "
                                 "the right side of the face of a tiger. The photograph "
                                 "is centered on its highly detailed and speckled eye "
                                 "surrounded by intricately detailed fur. Overlaid at "
                                 "the center of the image is a title text that says "
                                 "\"CHROMA1-HD\" in large white 3D letters. Amateur "
                                 "photography. Unfiltered. Real life. Natural light. "
                                 "Subtle shadows. Sharp focus. "},
             "wire": {"clip": ("clip", 0)}},
            # A real text negative of another length than the prompt: each Worker
            # pads the shorter side and trims the pad again. It counts 28
            # tokens against the positive's 100, so the pair stays unequal and
            # both halves stay even. uly2 does not need even counts: since
            # 2026-09-03 chroma pads a text stream that does not divide and drops
            # the pad rows from every attention call. That exclusion works only
            # under Ulysses; on ring or hybrid a padded stream takes the waivable
            # ring_pad card, so both prompts stay even (made so on 2026-09-02).
            # Count them with tools/count_t5_tokens.py before changing either one.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (2, 2),
             "widgets": {"text": "low quality, blurry, watermark, text artifacts, "
                                 "oversaturated colors, deformed anatomy, noisy "
                                 "background"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptySD3LatentImage", "pos": (2, 3),
             "widgets": {"width": 1024, "height": 1024, "batch_size": 1}},
            # scheduler is spelled out: the generator's comfy stub defaults the
            # combo to its first entry, and beta is the sigma schedule the
            # official Chroma template's BasicScheduler names.
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 26, "cfg": 3.5, "sampler_name": "euler",
                         "scheduler": "beta"},
             "wire": {"model": ("sampling", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "ae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_chroma"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-radiance-t2i": {
        "title": "Chroma 1 Radiance text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Chroma 1 Radiance text to image at 1024x1024, 30 steps at cfg 3.5 with "
             "euler and the beta schedule; ComfyUI's own Radiance graph samples "
             "another curve: it sets the flow shift to 1.0 with "
             "ModelSamplingAuraFlow and runs beta at alpha and beta 0.4. This "
             "graph keeps the shift ComfyUI's class for this model sets, 3.16, "
             "and the KSampler's beta of 0.6, because the comparisons on record "
             "ran at that shift; none ran at shift 1.0, which Model Sampling "
             "AuraFlow (DGX Monarch) can set. The checkpoint reports family "
             "chroma at "
             "runtime, but this is the Radiance row, validated on hardware "
             "2026-08-21 (cfg2 1-step NRMS 0.043 plus a 30-step render). The "
             "Conditioning Zero Out negative is deliberate: Radiance denoises in "
             "pixel space, where cfg-parallel cannot pad a prompt pair of different "
             "lengths to one, so topology=auto sends such a pair to Ulysses (an "
             "explicit cfg2 preset refuses it on the Workers before sampling); the "
             "zeroed negative keeps the token counts equal, so cfg-parallel stays "
             "open. The sampler records every prompt entry's length, so a pair with "
             "a ControlNet, a timestep range or an area wired is read the same way. "
             "Megapixels count the pixel "
             "grid here, so 1024x1024 prices as about 1.0 MP. On a configured pair, "
             "this graph as shipped (a BF16 file and the zeroed negative, so an "
             "equal pair) takes Ulysses on topology=auto; auto takes cfg-parallel "
             "only when the file is cast to FP8 at load, up to 1.64 MP, and asks "
             "for Ulysses above it. On cfg-parallel the zeroed negative must keep the "
             "two token counts equal at every size. Under Ulysses a stream that does not "
             "divide the split is padded and its pad rows are dropped from every "
             "attention call: Radiance runs the Chroma adapter, which excludes "
             "them. No "
             "Radiance render above 1.2 MP has been measured, so keep the canvas at "
             "1024x1024. " + GATE +
             " Expects chroma-radiance-x0.safetensors in models/diffusion_models and "
             "t5xxl_fp8_e4m3fn_scaled.safetensors in models/text_encoders. There is "
             "no VAE file to fetch: pick pixel_space in the Load VAE list, and "
             "the "
             "decode passes the pixels through. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "chroma-radiance-x0.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "t5xxl_fp8_e4m3fn_scaled.safetensors",
                         "type": "chroma"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "A surreal, high-contrast macro photograph of a "
                                 "small cluster of delicate, slightly withered "
                                 "flowers against a solid black background. Thin, "
                                 "green-brown stems rise from the bottom, presenting "
                                 "blossoms with papery, off-white and brown petals. "
                                 "The most striking feature is the ethereal, "
                                 "rainbow-colored light that emanates from the "
                                 "flowers like gentle flames or an aura. This "
                                 "translucent, iridescent glow is most prominent "
                                 "around the intricate, golden-tipped stamens and "
                                 "contains vibrant hues of purple, blue, green, "
                                 "yellow, and orange, creating a magical and "
                                 "mesmerizing effect."},
             "wire": {"clip": ("clip", 0)}},
            # Conditioning Zero Out, not a written negative: under an explicit
            # cfg2 the pad-plus-mask path for unequal prompt lengths dies in
            # stock mask upscaling on a pixel-space grid (measured 2026-08-21;
            # docs/MODELS.md Radiance row). Zeroing the positive gives an
            # equal-length real unconditional input, so cfg2 batches unmasked
            # whatever the prompt says. auto takes Ulysses for this equal pair.
            {"key": "neg", "type": "ConditioningZeroOut", "pos": (2, 2),
             "wire": {"conditioning": ("pos", 0)}},
            # Pixel space: this node emits a 3-channel image-sized tensor, so the
            # driver prices it 1:1 rather than at the /8 VAE scale. No other Empty
            # Latent builds it.
            {"key": "latent", "type": "EmptyChromaRadianceLatentImage", "pos": (2, 3),
             "widgets": {"width": 1024, "height": 1024, "batch_size": 1}},
            # No model sampling node. ComfyUI's class takes its default 1.15 as an
            # exponent, a shift of 3.16. The creator's own code uses 2.72, or 3.16
            # with its recommended setting, and their ComfyUI workflow 3.0.
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 30, "cfg": 3.5, "sampler_name": "euler",
                         "scheduler": "beta"},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "pixel_space"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_radiance"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-longcat-t2i": {
        "title": "LongCat-Image text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "LongCat-Image text to image at 1024x1024, 20 steps at cfg 4.0; the "
             "vendor's own card asks for 50 steps, so raise steps first for "
             "quality. This family runs real CFG, so the negative is a real text "
             "encode, not Conditioning Zero Out, and auto splits that CFG batch "
             "below 1.2 MP and moves to uly2 sequence-parallel at and above it. The "
             "text encoder pads every prompt to 512 tokens, positive and negative "
             "alike, so the two conditionings always match in length and cfg2 stays "
             "available whatever you type. To render readable words, put them in "
             "quotation marks: the model encodes a quoted span character by "
             "character, and without the quotes that path never runs. The official "
             "ComfyUI graph also patches the model with CFGNorm to hold "
             "saturation "
             "down at cfg 4.0, and the stock patch node cannot take a mesh model, so "
             "this graph leaves it out and relies on the negative prompt, which "
             "lists oversaturated for that reason. " + GATE + " Expects longcat_image_bf16.safetensors in "
             "models/diffusion_models, qwen_2.5_vl_7b_fp8_scaled.safetensors in "
             "models/text_encoders, and the Flux VAE, ae.safetensors, in models/vae: "
             "this family uses the Flux latent layout and has no VAE of its own. "
             + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "longcat_image_bf16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                         "type": "longcat_image"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "High-fashion portrait of a man with a shaved head and "
                                 "stubble, head tilted back and gazing upward. His skin "
                                 "and thick-knitted dark green turtleneck sweater are "
                                 "bathed in a monochromatic teal-green light, creating a "
                                 "uniform, matte finish. He wears round, thin-framed "
                                 "sunglasses with reflective amber-orange lenses that "
                                 "catch the light. The background is a solid, vibrant "
                                 "burnt orange, creating a bold, high-contrast color "
                                 "palette. The lighting is hard and directional, casting "
                                 "sharp shadows on his face. Hyper-detailed, "
                                 "photorealistic, sharp focus on facial features and "
                                 "fabric texture, editorial photography, 8K."},
             "wire": {"clip": ("clip", 0)}},
            # cfg 4.0 is real guidance, so the unconditional does real steering
            # work: this family takes a written negative, not Conditioning Zero
            # Out. The tokenizer pads both sides to 512 tokens, so the asymmetric
            # lengths cost nothing under cfg2.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "blurry, low resolution, oversaturated, harsh lighting, "
                                 "messy composition, distorted face, extra fingers, bad "
                                 "anatomy, cheap jewelry, plastic texture, cartoon, "
                                 "illustration, anime, watermark, text, logo"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptySD3LatentImage", "pos": (2, 3),
             "widgets": {"width": 1024, "height": 1024}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 4.0},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "ae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_longcat"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-qwen-image-t2i": {
        "title": "Qwen-Image 2512 text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Qwen-Image text to image at 1328x1328, 50 steps at cfg 4.0 with euler "
             "and simple: the base 2512 checkpoint is not guidance distilled, so cfg "
             "4.0 is real CFG and the negative prompt steers, and a 20B model at "
             "this size for 50 steps is a long first render. There is no model "
             "sampling node here: the official ComfyUI example sets shift 3.1, "
             "which Model Sampling AuraFlow (DGX Monarch) can do, but "
             "the render runs ComfyUI's own setting for this model, 1.15 as an exponent and "
             "so a shift of 3.16, the value the recorded legs ran. On a configured pair topology=auto picks cfg2 for "
             "an FP8 checkpoint from 1.2 to 1.77 MP (auto table row 68), which "
             "covers this 1328x1328 canvas, when the prompt and the negative "
             "encode to different text rows, as the shipped ones do; an equal "
             "pair takes Ulysses. " + CFG2_KEPT_PAIRS + CFG2_PLAIN_PAIRS +
             "Campaign K (2026-10-14) read the base "
             "2512 FP8 file on cfg2 bit-identical to one GPU and faster than "
             "Ulysses. Above 1.77 MP, and for other precisions from 1.2 MP, auto "
             "picks Ulysses, and below 1.2 MP it takes the generic uly2 fallback; "
             "docs/MODELS.md records Ulysses and cfg2 evidence for the base 2512 "
             "FP8 file. Qwen-Image-Edit 2511 is out of "
             "scope, and under Ulysses the sharded forward refuses any render that "
             "carries a text attention mask. Auto keeps the Init node's attention "
             "kernel on this family and does not switch it to SAGE: on this graph "
             "SAGE under Ulysses read 1-step NRMS 0.162 against one GPU in the "
             "September 2026 campaign, over the 0.10 limit. An explicit SAGE choice "
             "still runs as selected and needs sageattention on every worker, "
             "because a first configure that cannot import it raises instead of "
             "falling back. This canvas is the official one, and at 1328 square it "
             "patchifies to 83 by 83 image tokens, an odd 6889. Under pure Ulysses "
             "the pad row of that odd stream is dropped from attention: on "
             "2026-10-06 uly2 matched the single-GPU output exactly at 1328 and at 1024. "
             "1024 square gives 64 by 64, an even 4096, and is the canvas the row's "
             "fresh run used. "
             + GATE +
             " Expects qwen_image_2512_fp8_e4m3fn.safetensors in "
             "models/diffusion_models, qwen_2.5_vl_7b_fp8_scaled.safetensors in "
             "models/text_encoders, and qwen_image_vae.safetensors in models/vae. "
             + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "qwen_image_2512_fp8_e4m3fn.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                         "type": "qwen_image"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "Urban alleyway at dusk. Tall, statuesque "
                                 "high-fashion model striding elegantly, mid distant "
                                 "full body shot from an angular perspective, "
                                 "cinematic/editorial with bold contrasts and tactile "
                                 "materials. They wear a rose-gold metallic trench "
                                 "coat with deconstructed elements over a black "
                                 "long-sleeved turtleneck with subtle texture; paired "
                                 "with forest-green pleated pants with raw hems and a "
                                 "soft texture. Long braided dark hair, medium "
                                 "complexion. They carry a vibrant yellow designer "
                                 "handbag with geometric details and a structured "
                                 "silhouette. White architectural sneakers with bold "
                                 "geometric cutouts. Bold, high-contrast, tactile, "
                                 "urban-grit meets high-fashion impact, extreme "
                                 "clarity, extreme layering, post-processing with "
                                 "transparent light-transmitting ultra-smooth "
                                 "high-definition film effect, removing all noise and "
                                 "grain, removing all blur, removing all vintage feel, "
                                 "removing all roughness, drawn with 32K pixel "
                                 "precision, unparalleled fine line drawing of every "
                                 "single detail, the entire image like a brand new "
                                 "photograph, photorealistic"},
             "wire": {"clip": ("clip", 0)}},
            # Qwen-Image is not guidance distilled, so cfg 4.0 is a real CFG and this
            # encode steers. The official negative is Chinese; this is an English
            # rendering of it.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "low resolution, low quality, deformed limbs, "
                                 "deformed fingers, oversaturated, waxy skin, faces "
                                 "with no detail, overly smooth, AI look, messy "
                                 "composition, blurry or distorted text"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptySD3LatentImage", "pos": (2, 3),
             "widgets": {"width": 1328, "height": 1328, "batch_size": 1}},
            # No model sampling node: ComfyUI's own shift for this model is the one
            # the recorded renders ran. Model Sampling SD3 (DGX Monarch) patches with
            # multiplier 1000 and does not fit this multiplier 1.0 family; Model
            # Sampling AuraFlow (DGX Monarch) does (the note above names it).
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 50, "cfg": 4.0},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "qwen_image_vae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_qwen_image"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-qwen-image21-t2i": {
        "title": "Qwen Image 2.1 RGBA text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Qwen Image 2.1 text to image: the pinned ComfyUI 2026-09-28 recipe is "
             "1024x1024, 25 Euler/simple steps, cfg 1.0. At cfg 1.0 ComfyUI does "
             "not evaluate the negative prompt, so its text changes nothing. This "
             "family uses its native "
             "Text Encode Qwen Image 2.1 node, whose positive, negative and empty "
             "64-channel /16 latent outputs stay together. The Qwen Image 2.1 VAE "
             "decodes four channels, so Save Image writes an RGBA PNG. Expects qwen_image_2.1_bf16"
             ".safetensors in models/diffusion_models, qwen3vl_8b_bf16.safetensors in "
             "models/text_encoders, and qwen_image_2.1_vae_bf16.safetensors in models/vae. "
             "This graph leaves the Qwen prefix KV cache off. Do not insert stock "
             "Qwen Image 2.1 Cache here: its MODEL port cannot keep the resident "
             "DGXM_MODEL ownership contract. The optional Qwen Image 2.1 Cache "
             "(DGX Monarch) node turns on a replicated worker cache only when a "
             "custom graph asks for it. Its default storage equals ComfyUI's own "
             "cache, and its int8/int4 K/V compression is approximate. The prefix "
             "cache itself changes the picture a little: at 25 steps two BF16 "
             "renders read NRMS 0.0200 and 0.0461 against the same renders "
             "without it (docs/VALIDATION.md, Qwen Image 2.1). docs/MODELS.md "
             "records its limited native "
             "mode-equivalence scope, the exact 25-step T2I, masked-edit and "
             "ten-reference controls, and the classic three-step default/int8/int4 "
             "cache equivalence. These results do not extend past their named "
             "inputs, resolution, topology or FSDP scope. " + GATE + " " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "qwen_image_2.1_bf16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen3vl_8b_bf16.safetensors", "type": "qwen_image"}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 3),
             "widgets": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
            {"key": "cond", "type": "TextEncodeQwenImage21", "pos": (1, 2),
             "widgets": {"prompt": "A quiet, sunlit studio with a ceramicist shaping a "
                                      "blue vase at a wooden wheel; documentary photograph, "
                                      "soft window light, natural materials, fine detail.",
                         "negative_prompt": "blurry, low quality, watermark, text, logo", "resolution": 1024,
                         "targets": 1},
             "wire": {"clip": ("clip", 0), "vae": ("vae", 0)}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 25, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"},
             "wire": {"model": ("unet", 0), "positive": ("cond", 0),
                      "negative": ("cond", 1), "latent_image": ("cond", 2)}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_qwen_image21_t2i"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-qwen-image21-edit-rgba": {
        "title": "Qwen Image 2.1 ten-reference RGBA edit",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Qwen Image 2.1 native edit with ten ordered references. Load Image "
             "returns RGB plus its inverse-alpha MASK, so every reference first passes "
             "through Join Image with Alpha. Text Encode Qwen Image 2.1 then "
             "composites "
             "that alpha over white for the vision tower while passing all four RGBA "
             "channels to the VAE reference latent. image_1 is the canvas and "
             "sets the output size; image_2 through image_10 are ordered references, "
             "with image_10 named as an optional RGBA mask/reference. Keep this "
             "order: the model records each insertion index. A Load Image that "
             "still holds a demo file counts as a reference too, so for fewer "
             "than ten pictures disconnect the unused image inputs on Text Encode "
             "Qwen Image 2.1; it skips an empty one. The sampler is the native "
             "25-step "
             "Euler/simple cfg 1.0 recipe and Save Image writes PNG. At cfg 1.0 "
             "ComfyUI does not evaluate the negative prompt, so its text changes "
             "nothing. It uses the same "
             "bf16 DiT, Qwen3-VL-8B encoder and Qwen Image 2.1 VAE as the text graph: "
             "qwen_image_2.1_bf16.safetensors in models/diffusion_models, "
             "qwen3vl_8b_bf16.safetensors in models/text_encoders, and "
             "qwen_image_2.1_vae_bf16.safetensors in models/vae. "
             "This graph leaves prefix caching off; do not add stock Qwen Image 2.1 "
             "Cache to a DGX graph. Qwen Image 2.1 Cache (DGX Monarch) is the "
             "optional node for it. Its default storage equals ComfyUI's own "
             "cache, and its int8/int4 K/V compression is approximate. The prefix "
             "cache itself changes the picture a little: at 25 steps two BF16 "
             "renders read NRMS 0.0200 and 0.0461 against the same renders "
             "without it (docs/VALIDATION.md, Qwen Image 2.1). "
             "docs/MODELS.md records its limited native mode-equivalence scope, the "
             "exact 25-step T2I, masked-edit and ten-reference controls, and the "
             "classic three-step default/int8/int4 cache equivalence. These results "
             "do not extend past their named inputs, resolution, topology or FSDP "
             "scope. " + GATE + " " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "qwen_image_2.1_bf16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen3vl_8b_bf16.safetensors", "type": "qwen_image"}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 3),
             "widgets": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
            *[{"key": f"ref{i}", "type": "LoadImage", "pos": (1 + (i - 1) % 5, 4 + (i - 1) // 5),
               "widgets": {"image": ("qwen21_canvas_rgba.png" if i == 1 else
                                     "qwen21_mask_rgba.png" if i == 10 else
                                     f"qwen21_reference_{i:02d}_rgba.png")}}
              for i in range(1, 11)],
            *[{"key": f"rgba{i}", "type": "JoinImageWithAlpha", "pos": (1 + (i - 1) % 5, 6 + (i - 1) // 5),
               "wire": {"image": (f"ref{i}", 0), "alpha": (f"ref{i}", 1)}}
              for i in range(1, 11)],
            {"key": "cond", "type": "TextEncodeQwenImage21", "pos": (2, 2),
             "widgets": {"prompt": "Edit image_1 while preserving its subject and layout. "
                                      "Use image_2 through image_9 as ordered visual references. "
                                      "Use image_10's alpha-matted region as the change guide: replace "
                                      "only that region with hand-painted blue-and-gold ceramic detail, "
                                      "keeping edges clean and the unmasked composition unchanged.",
                         "negative_prompt": "blurry, low quality, watermark, text, logo", "resolution": 1024,
                         "targets": 1},
             "wire": {"clip": ("clip", 0), "vae": ("vae", 0),
                      **{f"images.image_{i}": (f"rgba{i}", 0) for i in range(1, 11)}}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (4, 2),
             "widgets": {"steps": 25, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"},
             "wire": {"model": ("unet", 0), "positive": ("cond", 0),
                      "negative": ("cond", 1), "latent_image": ("cond", 2)}},
            {"key": "dec", "type": "VAEDecode", "pos": (5, 2),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (6, 2),
             "widgets": {"filename_prefix": "dgx_monarch_qwen_image21_edit_rgba"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-qwen-image21-edit-mask-rgba": {
        "title": "Qwen Image 2.1 masked RGBA reference edit",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Qwen Image 2.1 single-reference masked edit. Load Image supplies the "
             "source RGB; Load Image (as Mask) reads qwen21_edit_mask_alpha.png's "
             "alpha "
             "channel; Join Image with Alpha restores those RGBA channels before "
             "the "
             "native Qwen encoder sees image_1. The encoder composites transparent "
             "pixels over white for vision and sends the four-channel reference through "
             "the VAE. This is alpha-conditioned reference editing, not traditional "
             "locked-pixel or denoise-mask inpainting: this model exposes no separate "
             "mask input. The native source recipe stays 1024x1024, 25 Euler/simple "
             "steps at cfg 1.0, saving an RGBA PNG through the four-channel VAE. "
             "At cfg 1.0 ComfyUI does not evaluate the negative prompt, so its "
             "text changes nothing. Expects "
             "qwen_image_2.1_bf16.safetensors in models/diffusion_models, "
             "qwen3vl_8b_bf16.safetensors in models/text_encoders, and "
             "qwen_image_2.1_vae_bf16.safetensors in models/vae. The prefix cache is "
             "off. Qwen Image 2.1 Cache (DGX Monarch) is the optional node for "
             "it. Its default storage equals ComfyUI's own cache, and its "
             "int8/int4 K/V compression is approximate. The prefix cache itself "
             "changes the picture a little: at 25 steps two BF16 renders read "
             "NRMS 0.0200 and 0.0461 against the same renders without it "
             "(docs/VALIDATION.md, Qwen Image 2.1). docs/MODELS.md records its "
             "limited native mode-equivalence scope, the exact 25-step T2I, "
             "masked-edit and ten-reference controls, and the classic three-step "
             "default/int8/int4 cache equivalence. These results do not extend past "
             "their named inputs, resolution, topology or FSDP scope. " + GATE + " " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "qwen_image_2.1_bf16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen3vl_8b_bf16.safetensors", "type": "qwen_image"}},
            {"key": "vae", "type": "VAELoader", "pos": (0, 3),
             "widgets": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
            {"key": "source", "type": "LoadImage", "pos": (1, 3),
             "widgets": {"image": "qwen21_source.png"}},
            {"key": "mask", "type": "LoadImageMask", "pos": (1, 4),
             "widgets": {"image": "qwen21_edit_mask_alpha.png", "channel": "alpha"}},
            {"key": "rgba", "type": "JoinImageWithAlpha", "pos": (2, 3),
             "wire": {"image": ("source", 0), "alpha": ("mask", 0)}},
            {"key": "cond", "type": "TextEncodeQwenImage21", "pos": (2, 2),
             "widgets": {"prompt": "Edit only the alpha-matted region of image_1: "
                                      "replace the vase's painted decoration with a blue-and-gold "
                                      "botanical pattern, while retaining the visible studio, shape, "
                                      "lighting and all opaque source content.",
                         "negative_prompt": "blurry, low quality, watermark, text, logo", "resolution": 1024,
                         "targets": 1},
             "wire": {"clip": ("clip", 0), "vae": ("vae", 0),
                      "images.image_1": ("rgba", 0)}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (4, 2),
             "widgets": {"steps": 25, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"},
             "wire": {"model": ("unet", 0), "positive": ("cond", 0),
                      "negative": ("cond", 1), "latent_image": ("cond", 2)}},
            {"key": "dec", "type": "VAEDecode", "pos": (5, 2),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (6, 2),
             "widgets": {"filename_prefix": "dgx_monarch_qwen_image21_edit_mask_rgba"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-ernie-t2i": {
        "title": "Ernie Image text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Ernie Image text to image at 1024x1024, 20 steps at cfg 4.0, on the base "
             "checkpoint. topology=auto runs it on one Spark and asks for uly2 on a "
             "configured pair, the mode this family's hardware evidence covers; "
             "there is no resolution crossover row, so every canvas resolves the "
             "same way. Do not pin cfg2 here: this family pads no prompt, so a long "
             "positive and an empty negative cannot share one batched call, and "
             "cfg2 sends them to separate ranks, a path with no passing reference "
             "comparison for this family; auto never selects cfg2 for it. Under uly2 "
             "the joint image and text stream is sharded as one sequence, and the "
             "pad row an odd joint token count takes is dropped from attention: on "
             "2026-10-06 uly2 matched the single-GPU output exactly at 1024 and 1040, and on "
             "this graph. At 1024 square the image half is 64 by 64, an even 4096, "
             "so the text length decides whether a pad row is needed. The sampling "
             "shift of 3.0 comes from ComfyUI's class for this model, so this graph adds no model "
             "sampling node. The vendor recommends 50 steps; 20 is what the official "
             "ComfyUI template ships and what this family was accepted on, so start "
             "there. The prompt is a dense paragraph because the optional prompt "
             "enhancer, a second text model the official template switches in to "
             "expand short prompts, is not part of this graph. " + GATE + " Expects ernie-image.safetensors in "
             "models/diffusion_models, ministral-3-3b.safetensors in "
             "models/text_encoders, and flux2-vae.safetensors in models/vae: this "
             "family borrows the Flux 2 latent layout, 128 channels at /16 spatial, "
             "which only Empty Flux 2 Latent builds. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "ernie-image.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # The text encoder is Ministral 3 3B. Comfy routes it on the detected
            # weights, so the `type` value never reaches the loader's choice; it
            # stays flux2 only to match the official template.
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "ministral-3-3b.safetensors", "type": "flux2"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "High-fashion style summer outfit infographic "
                                 "featuring color-coordinated floating elements "
                                 "arranged in an elegant expanded circular "
                                 "composition. It includes a breathable straw hat, a "
                                 "sleeveless organic cotton top, a flowing pleated "
                                 "skirt, handcrafted leather sandals, and a woven palm "
                                 "leaf handbag. Exquisite annotations highlight fabric "
                                 "breathability, refreshing texture, moisture-wicking "
                                 "properties, and seasonal comfort. The color palette "
                                 "adopts warm neutral tones: ivory white, terracotta, "
                                 "sand, and soft tan. Subtle dynamic trajectories and "
                                 "flowing fabric swirls suggest a gentle summer breeze, "
                                 "while bright natural sunlight creates soft shadows "
                                 "and sun-kissed sheen, in a Mediterranean style."},
             "wire": {"clip": ("clip", 0)}},
            # An empty text encode, not Conditioning Zero Out: the official base
            # workflow wires a second empty encode, and that is the shape the
            # family was accepted on. Zero Out is the turbo workflow's pattern.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": ""}, "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptyFlux2LatentImage", "pos": (2, 3),
             "widgets": {"width": 1024, "height": 1024, "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 4.0, "sampler_name": "euler",
                         "scheduler": "simple"},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "flux2-vae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_ernie"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-zimage-t2i": {
        "title": "Z-Image text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto",
                         "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Z-Image text to image at 1536x1536 through the Turbo checkpoint: 8 "
             "steps at cfg 1.0 with res_multistep and the simple scheduler. Turbo "
             "is CFG distilled, so cfg stays at 1.0, and the Conditioning Zero Out "
             "negative gives the sampler a real unconditional; it steers nothing. "
             "1536x1536 is 2.36 MP, which keeps topology=auto on the uly2 row, "
             "and it is the shape the 2026-08-11 run recorded (uly2 matched the "
             "DP2 reference at 1-step NRMS 0.000). docs/VALIDATION.md also "
             "records equal-token cfg2 at NRMS 0.028 and FSDP output equal to the "
             "resident one. Below 1.2 MP no zimage row applies, and auto takes "
             "the "
             "generic uly2 fallback instead. The official ComfyUI graph adds a shift "
             "3 model sampling patch that only restates ComfyUI's default for this model, so "
             "this template leaves it out; do not substitute Model Sampling SD3 "
             "(DGX Monarch), whose sd3 kind applies a 1000x timestep multiplier "
             "Z-Image already carries. Reference latents (the omni and edit path) "
             "and an effective caption attention mask both typed-refuse under "
             "sequence parallel, so keep the conditioning plain. The non-distilled "
             "z_image_bf16.safetensors is the higher-step alternative, 30 to 50 "
             "steps at cfg 3 to 5, with an empty CLIP Text Encode as the negative in "
             "place of Conditioning Zero Out, as in ComfyUI's graph for that file; keep it at or above 1.2 MP too, the band the "
             "2026-08-11 Z-Image uly2 evidence covers. " + GATE + " Expects "
             "z_image_turbo_bf16.safetensors in models/diffusion_models, "
             "qwen_3_4b.safetensors in models/text_encoders, and ae.safetensors, "
             "the Flux 1 autoencoder, in models/vae. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "z_image_turbo_bf16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # Z-Image uses the lumina2 CLIP target: ComfyUI's CLIPLoader type
            # list has no z_image entry, and ZImage subclasses Lumina2.
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen_3_4b.safetensors",
                         "type": "lumina2"}},
            # The sign text tests the family's two stated strengths,
            # photorealism and bilingual glyphs. 夜市 is Chinese for
            # "night market"; json.dump escapes it, so the generated JSON stays
            # ASCII.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": 'A weathered enamel sign hanging above a '
                                 'rain-slicked noodle shop at dusk, the sign '
                                 'reading "NIGHT MARKET" in crisp block letters '
                                 'with 夜市 beneath it, steam rising '
                                 'through warm lantern light, wet asphalt '
                                 'reflecting red and amber, shallow depth of '
                                 'field, 50mm photograph, fine grain.'},
             "wire": {"clip": ("clip", 0)}},
            # Turbo is CFG distilled and runs at cfg 1.0, so the negative only
            # has to be a real unconditional; zeroing the positive keeps both
            # conditionings the same length, which is what the family's cfg2
            # trim path wants if anyone raises cfg later.
            {"key": "neg", "type": "ConditioningZeroOut", "pos": (2, 2),
             "wire": {"conditioning": ("pos", 0)}},
            {"key": "latent", "type": "EmptySD3LatentImage", "pos": (2, 3),
             "widgets": {"width": 1536, "height": 1536, "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 8, "cfg": 1.0,
                         "sampler_name": "res_multistep"},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            # Z-Image has no VAE of its own; it decodes through the Flux 1
            # autoencoder, which Comfy-Org repacks alongside the checkpoint.
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "ae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_zimage"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-zimage-dct-t2i": {
        "title": "Z-Image DCT PixelSpace text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Z-Image DCT PixelSpace text to image at 1536x1536, 30 steps at cfg 4.0 "
             "with res_multistep. This surface is HW-scoped: on 2026-08-21 at 1536 "
             "square uly2 matched DP2 at one-step NRMS 0.000 and ring2 at 0.015, and "
             "equal-token cfg2 at 1024 square read 0.013. The steps and cfg come "
             "from the non-distilled latent Z-Image guidance because this model "
             "publishes no recipe of its own. The model decodes RGB patches through "
             "its own dec_net head after the sharded gather, so there is no VAE file "
             "to fetch: pixel_space is a built-in entry in the Load VAE list. The "
             "sampler tensor is raw RGB at the output size, so "
             "EmptyChromaRadianceLatentImage builds it, and the Empty Latent "
             "width and height are the "
             "decoded image size, not eight times smaller. topology=auto runs it on "
             "one Spark and splits it across the pair once a cluster.toml is "
             "configured; at 2.36 MP it lands on uly2, which this family's 30 "
             "attention heads tile and uly4 does not. Below 1.2 MP no zimage row "
             "applies, and auto takes the generic uly2 fallback instead. "
             "ComfyUI's class for this model sets the sampling shift the official Z-Image "
             "graphs patch in, 3.0, so this graph needs no model sampling node and has no shift "
             "widget. " + GATE +
             " Expects zeta-chroma-base-x0-pixel-no-dino.safetensors in "
             "models/diffusion_models and qwen_3_4b.safetensors in "
             "models/text_encoders. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "zeta-chroma-base-x0-pixel-no-dino.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # ZImagePixelSpace subclasses ZImage subclasses Lumina2, and the
            # checkpoint's cap_embedder.0.weight is 2560 wide, the Qwen3-4B hidden
            # size, so it takes the same text encoder as latent Z-Image on the
            # lumina2 CLIP target.
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2"}},
            # This reuses the latent template's bilingual signage prompt, so one
            # research sample prompt covers both Z-Image surfaces.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": 'A weathered enamel sign hanging above a '
                                 'rain-slicked noodle shop at dusk, the sign '
                                 'reading "NIGHT MARKET" in crisp block letters '
                                 'with 夜市 beneath it, steam rising '
                                 'through warm lantern light, wet asphalt '
                                 'reflecting red and amber, shallow depth of '
                                 'field, 50mm photograph, fine grain.'},
             "wire": {"clip": ("clip", 0)}},
            # cfg is above 1.0, so the sampler needs a real unconditional pass. The
            # non-distilled Z-Image template ships an empty encode here rather than
            # Conditioning Zero Out, and that is the family convention.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": ""}, "wire": {"clip": ("clip", 0)}},
            # ZImagePixelSpace's latent_format subclasses ChromaRadiance: 3 channels
            # at spacial_downscale_ratio 1. EmptySD3LatentImage would build a 16
            # channel /8 tensor that only the downscale_ratio_spacial rescale in
            # fix_empty_latent_channels turns into 1536x1536 pixels. Since 2026-10-05
            # the workers run that rescale (before, this rendered at 192x192) and the
            # driver's estimates read the rescaled shape, but the driver falls back
            # to the shape as built when comfy cannot name the checkpoint's config.
            # Empty Chroma Radiance Latent builds the right tensor directly, so the
            # driver prices the true 2.36 MP either way.
            {"key": "latent", "type": "EmptyChromaRadianceLatentImage", "pos": (2, 3),
             "widgets": {"width": 1536, "height": 1536, "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 30, "cfg": 4.0, "sampler_name": "res_multistep",
                         "scheduler": "simple"},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            # pixel_space is a synthetic entry VAELoader.vae_list always appends; it
            # has no backing file, and load_vae builds an identity encode and decode.
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "pixel_space"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_zimage_dct"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-lens-t2i": {
        "title": "Lens text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "uly2", "mode": "auto",
                         "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Microsoft Lens text to image at 1344x1344, 20 steps at cfg 5.0 with "
             "euler and the simple scheduler. The cfg is real, so the negative "
             "encode is a live unconditional pass. The latent is the Flux 2 "
             "layout, 128 channels at /16 spatial, which only Empty Flux 2 Latent "
             "builds. The topology is pinned to uly2, the scope this row measured: "
             "on 2026-07-28 uly2 matched the DP2 reference at NRMS 0.060 to 0.061 "
             "across 1328x1328 and 1344x1344, and on 2026-10-06 this graph's uly2 "
             "render matched the single-GPU output exactly. Auto reads this "
             "/16 latent at its true size and resolves the same uly2 row. The "
             "weights are bf16 only because fp16 produces NaNs, and padded ring and "
             "hybrid refuse instead of drifting unless an operator stamps the "
             "waiver, so stay on uly2 or cfg2. The stock ComfyUI graph for this "
             "family also carries a Flux model-sampling node and CFGNorm, neither of "
             "which takes a DGXM_MODEL: the built-in shift already covers a render "
             "this large and the measured run was plain CFG, so both are left out. "
             + GATE + " Expects "
             "lens_bf16.safetensors in models/diffusion_models, "
             "gpt_oss_20b_nvfp4.safetensors in models/text_encoders, a quantized "
             "encoder and the only published Comfy native form of it, and "
             "flux2-vae.safetensors in models/vae. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "lens_bf16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "gpt_oss_20b_nvfp4.safetensors",
                         "type": "lens"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "A cluster of wild cosmos flowers swaying in gentle "
                                 "wind, crinkled soft petals and slender green stems, "
                                 "warm golden hour sunlight, natural field scenery, "
                                 "detailed floral texture, lifelike outdoor "
                                 "atmosphere"},
             "wire": {"clip": ("clip", 0)}},
            # Lens is not CFG distilled: cfg 5.0 runs a real unconditional pass.
            # The row's uly2 evidence ran a negative of another length than
            # the prompt, as this one is (docs/MODELS.md, Lens row).
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "blurry, low quality"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptyFlux2LatentImage", "pos": (2, 3),
             "widgets": {"width": 1344, "height": 1344, "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 5.0},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "flux2-vae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_lens"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-omnigen2-t2i": {
        "title": "OmniGen2 text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto",
                         "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "OmniGen2 text to image at 1024x1024, 20 steps at cfg 5.0 with euler "
             "and the simple scheduler, and no shift node because ComfyUI's class for this "
             "model sets the 2.6 sampling shift. The stock ComfyUI graph reaches "
             "these same numbers through a Dual CFG Guider whose second scale is "
             "reference image guidance, which does nothing without a reference "
             "image, so plain cfg 5.0 here is the same arithmetic and drops no "
             "value. Ulysses cannot split this family's 21 query heads, so ring is "
             "the only sequence-parallel topology: topology=auto picks ring2 for "
             "this graph once a cluster.toml is configured, and one Spark runs it "
             "unsharded. Ring2 shards one joined stream of text and image tokens "
             "and needs an even total for each prompt, which both shipped prompts "
             "have at 1024x1024. Where a prompt of yours makes an odd total, auto "
             "takes cfg2 for this fp16 file below 1.2 MP (auto table row 81) when the "
             "prompt and the negative encode to different text rows; cfg2 runs each "
             "prompt whole on one Spark. " + CFG2_PLAIN_PAIRS +
             "Any other odd total is refused "
             "(docs/TROUBLESHOOTING.md #77): set topology=cfg2, or at cfg 1.0 render "
             "on one GPU with topology=single, mode=local and gpus_per_host=1. " +
             GATE + " Expects omnigen2_fp16.safetensors in "
             "models/diffusion_models, qwen_2.5_vl_fp16.safetensors in "
             "models/text_encoders, and ae.safetensors in models/vae. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "omnigen2_fp16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen_2.5_vl_fp16.safetensors",
                         "type": "omnigen2"}},
            # Both prompts are even-length, which keeps auto on ring2: its forward
            # joins text and image tokens into one stream and refuses an odd total
            # (adapters/omnigen2.py, docs/TROUBLESHOOTING.md #77). 58 and 44 tokens
            # through the Omnigen2 tokenizer wrapper, 4096 image tokens at
            # 1024x1024, so both joined lengths are even.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "A cat with a crown lounging on a velvet throne, "
                                 "royal atmosphere, luxurious fabric texture, "
                                 "regal pose, detailed fur, ornate crown, "
                                 "dramatic lighting."},
             "wire": {"clip": ("clip", 0)}},
            # An empty negative is 25 tokens of chat template. That is odd, so auto
            # would take cfg2; real negative text keeps the shipped graph on ring2.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "blurry, low quality, distorted, ugly, bad "
                                 "anatomy, deformed, poorly drawn."},
             "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptySD3LatentImage", "pos": (2, 3),
             "widgets": {"width": 1024, "height": 1024, "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 20, "cfg": 5.0, "sampler_name": "euler",
                         "scheduler": "simple"},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "ae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_omnigen2"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-anima-t2i": {
        "title": "Anima text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Anima text to image at 1024x1024, 30 steps at cfg 4.0 with euler and the "
             "simple scheduler. Anima base is an untuned base model, so the positive "
             "prompt opens with the quality tag prefix the model card recommends and the "
             "negative carries the card's own list; a render without them looks "
             "flat. The Load CLIP type stays on stable_diffusion because ComfyUI "
             "picks this family from the detected Qwen3 0.6B encoder and lists no "
             "anima entry, and ComfyUI's class for this model sets the sampling shift, 3.0, so "
             "no model sampling node belongs in this graph. topology=auto runs it on one "
             "Spark and splits it across the pair once a cluster.toml is configured. "
             "Under an FSDP preset the llm_adapter, which ComfyUI runs before the "
             "denoise loop, stays replicated outside the sharded collective; the BF16 "
             "FSDP and cfg2+fsdp tests matched resident renders, and other files and "
             "LoRAs have no FSDP test. " + FSDP_RULES + " " + GATE +
             " Expects anima-base-v1.0.safetensors in models/diffusion_models, "
             "qwen_3_06b_base.safetensors in models/text_encoders, and "
             "qwen_image_vae.safetensors in models/vae. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "anima-base-v1.0.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            # The type widget is inert for this family: comfy/sd.py routes Anima on the
            # detected Qwen3 0.6B encoder without testing clip_type, and the CLIPLoader
            # list holds no `anima` entry. stable_diffusion is what the official Anima
            # workflow ships.
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen_3_06b_base.safetensors",
                         "type": "stable_diffusion"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "masterpiece, best quality, score_7, safe, Anime "
                                 "monochrome cyberpunk front portrait, male figure, "
                                 "sleek skin with delicate mechanical lines, piercing "
                                 "glowing eyes, partial exposed metallic mecha "
                                 "components and light cables, sharp domineering cool "
                                 "style, textured anime brushwork, faint circuit "
                                 "background, high contrast chiaroscuro lighting, "
                                 "immersive cinematic shadows, ultra fine details, 8K "
                                 "high-def render, futuristic dystopian mood"},
             "wire": {"clip": ("clip", 0)}},
            # Anima runs true CFG at 4.0, so the negative is a real encode of the card's
            # recommended negative tags rather than a Conditioning Zero Out. auto does
            # not split that pair across ranks: since 2026-11-10 stock's own 512-row
            # text pad runs before ComfyUI decides to batch, so one GPU folds a pair of
            # at most 512 T5 ids into one batch-2 call, which cfg2's two batch-1 halves
            # do not reproduce, and auto takes uly2 (topology_table row 48). The driver
            # pads no conditioning of its own here: an explicit cfg2 slices that call,
            # and a longer pair whose padded rows differ sends one conditioning to each
            # rank (adapters/anima.py).
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "worst quality, low quality, score_1, score_2, "
                                 "score_3, artist name, blurry, jpeg artifacts, "
                                 "chromatic aberration"},
             "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptyLatentImage", "pos": (2, 3),
             "widgets": {"width": 1024, "height": 1024}},
            # euler and simple are the node defaults and the pair the official Anima
            # workflow ships; the card's own default, er_sde, is a legal one-widget swap
            # that changes no monarch contract.
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 30, "cfg": 4.0},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "qwen_image_vae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_anima"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-boogu-t2i": {
        "title": "Boogu text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "Boogu text to image at 1024x1024 through the base checkpoint: 25 steps "
             "at cfg 4.0, euler on the simple schedule, and no shift node because "
             "ComfyUI's class for this model sets the 3.16 sampling shift. Adding one here would "
             "not restate that value: Model Sampling SD3 (DGX Monarch) takes the "
             "multiplier at its "
             "1000 default and this family declares 1.0, so the patch would hand the "
             "DiT a timestep a thousand times too large and render noise. The node "
             "therefore refuses here (docs/TROUBLESHOOTING.md #128). The negative is "
             "an empty text encode on purpose, because Boogu turns an empty prompt "
             "into its own drop-prompt unconditional, and at cfg 4.0 that pass "
             "reaches the pixels. On a configured pair auto picks cfg2 for an fp8 checkpoint "
             "below 1.2 MP (auto table row 79), which covers this 1024x1024 "
             "canvas, when the prompt and the negative encode to different text "
             "rows, as the shipped ones do; an equal pair takes uly2, as every "
             "canvas from 1.2 MP up and every other precision does. " + CFG2_KEPT_PAIRS + CFG2_PLAIN_PAIRS +
             "cfg2 takes two prompts of different lengths by "
             "sending one to each rank; Campaign K (2026-10-14) read this graph's "
             "unequal pair that way bit-identical to one GPU. "
             "Under uly2 the conditional and unconditional text streams are sharded "
             "separately and their pad rows are dropped from attention: on "
             "2026-10-06 this graph's uly2 render matched the single-GPU output exactly. "
             + GATE + " Expects "
             "boogu_image_base_fp8_scaled.safetensors in models/diffusion_models, "
             "qwen3vl_8b_fp8_scaled.safetensors in models/text_encoders, and the Flux "
             "VAE, ae.safetensors, in models/vae: the text encoder is Qwen3-VL-8B, and "
             "a smaller Qwen VL file in its place fails on a hidden-size mismatch "
             "instead of giving a bad image. Boogu reuses the shared Flux "
             "autoencoder, which the family repack ships as "
             "flux1_vae_bf16.safetensors, so rename a VAE pulled from that repo to "
             "ae.safetensors or pick it from the list under the name it has. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "boogu_image_base_fp8_scaled.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "qwen3vl_8b_fp8_scaled.safetensors",
                         "type": "boogu"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "Abstract close-up portrait of a young man wearing a "
                                 "cream turtleneck, captured with severe horizontal "
                                 "motion blur and double exposure effect that distorts "
                                 "his facial features, rendered in an analog film grain "
                                 "style with muted earthy background tones, framed "
                                 "tightly on his face to emphasize the blur streaks "
                                 "across his eyes, nose, and lips while retaining the "
                                 "texture of the knit collar and soft ambient lighting."},
             "wire": {"clip": ("clip", 0)}},
            # Boogu's base checkpoint runs real CFG, so the negative is evaluated.
            # An empty text encode is the model-intended unconditional: comfy's
            # BooguTokenizer swaps in llama_template_drop when the prompt is blank
            # and no image is attached. Zeroing it out instead discards that branch.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": ""}, "wire": {"clip": ("clip", 0)}},
            {"key": "latent", "type": "EmptySD3LatentImage", "pos": (2, 3),
             "widgets": {"width": 1024, "height": 1024, "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"steps": 25, "cfg": 4.0, "sampler_name": "euler",
                         "scheduler": "simple"},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "ae.safetensors"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_boogu"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-pixeldit-t2i": {
        "title": "PixelDiT text to image",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "PixelDiT text to image at 1024x1024, 30 steps at cfg 4.0 with er_sde "
             "and the simple scheduler. This family denoises pixels instead of a "
             "compressed latent, so the sampler tensor is raw RGB at the output "
             "size: EmptyChromaRadianceLatentImage builds it, Load VAE is "
             "set "
             "to the built-in pixel_space pass-through, which needs no VAE file, "
             "and ComfyUI's class for this model sets the sampling shift, 4.0, the value for 1024, so "
             "no model sampling node belongs here. topology=auto resolves to "
             "uly2: on 2026-08-11 uly2 and ring2 "
             "each matched a dp2 reference exactly across a 20-step 1024 render at "
             "cfg 4.0. Those runs used euler at 20 steps; the 30-step er_sde "
             "recipe here is the vendor default, with a seed-driven noise sampler "
             "every rank shares. cfg2 refuses on this family, because BF16 read "
             "1-step NRMS 0.206 on it, over the 0.10 limit. FSDP output matched "
             "the resident output in its recorded comparison "
             "(docs/VALIDATION.md). " + GATE +
             " Expects pixeldit_1300m_1024px_bf16.safetensors in "
             "models/diffusion_models and gemma_2_2b_it_elm_bf16.safetensors in "
             "models/text_encoders, with gemma_2_2b_it_elm_fp8_scaled.safetensors "
             "as the smaller text encoder swap; the weights are NSCLv1, "
             "non-commercial research or evaluation only. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name": "pixeldit_1300m_1024px_bf16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "gemma_2_2b_it_elm_bf16.safetensors",
                         "type": "pixeldit"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "A surreal architectural scene featuring a woman "
                                 "in a flowing white dress walking away from the "
                                 "viewer through a narrow canyon of smooth, organic "
                                 "beige rock formations. The architecture resembles "
                                 "fluid sandstone or sculpted clay with undulating "
                                 "curves and soft edges. Bright sunlight streams "
                                 "from above, casting sharp shadows on the ground "
                                 "and illuminating the textured surfaces of the "
                                 "walls. The sky is a clear, deep blue visible at "
                                 "the top of the frame. The composition uses "
                                 "leading lines formed by the canyon walls to draw "
                                 "the eye toward the figure in the distance. "
                                 "High-quality photorealistic rendering with 8k "
                                 "resolution, cinematic lighting, dramatic contrast "
                                 "between light and shadow, and a sense of scale "
                                 "emphasizing the grandeur of the environment."},
             "wire": {"clip": ("clip", 0)}},
            # cfg 4.0 is a real CFG split, so the negative is a real encode. The
            # tokenizer pads both prompts to the same fixed 300-token context,
            # which is why this family carries no cfg-padding rule at all.
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": "low quality, worst quality, over-saturated, "
                                 "blurry, deformed, watermark"},
             "wire": {"clip": ("clip", 0)}},
            # PixelDiT's latent format is 3-channel RGB at spacial_downscale_ratio
            # 1, so width and height are the output pixels. 1024 gives a 64x64
            # patch stream of 4096 tokens, which splits evenly at sp=2.
            {"key": "latent", "type": "EmptyChromaRadianceLatentImage", "pos": (2, 3),
             "widgets": {"width": 1024, "height": 1024, "batch_size": 1}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"seed": 42, "steps": 30, "cfg": 4.0,
                         "sampler_name": "er_sde", "scheduler": "simple"},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            # pixel_space is the synthetic identity VAE (see the Z-Image DCT graph).
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "pixel_space"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_pixeldit_t2i"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
    "dgx-monarch-pid-4k": {
        "title": "PiD pixel upscale 1024 to 4096",
        "nodes": [
            {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
             "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
            {"key": "note", "type": "Note", "pos": (0, 1), "note":
             "PiD pixel upscale: one 1024 source image redrawn at 4096x4096 in 4 "
             "distilled steps at cfg 1.0, with lcm and simple. topology=auto runs it "
             "on one Spark and resolves to uly2 across a configured pair, the "
             "topology the PiD leg was measured at; cfg2 refuses on this family, "
             "because PixelDiT BF16 read 1-step NRMS 0.206 on it, over the 0.10 "
             "limit. Point Load "
             "Image at your own picture and rewrite the prompt to describe it, "
             "because the shipped filename and caption are placeholders; the chain "
             "after it scales it to 1024x1024, cropping a picture that is not "
             "square from the centre, encodes through the Flux 1 VAE, and lets "
             "PiD Conditioning attach that 16-channel latent with degrade_sigma 0. "
             "Keep cfg at 1.0: the negative is a Conditioning Zero Out of the raw "
             "text encode, so it carries no source latent, and comfy skips the "
             "unconditional pass only at exactly 1.0, so a higher cfg stops the "
             "render with an error that says 'requires lq_latent'. The sampler latent is raw RGB at the "
             "full output size, a 65536-token patch stream at 4096x4096, so budget "
             "memory for it. " + GATE + " Expects "
             "pid_flux1_1024_to_4096_4step_bf16.safetensors in "
             "models/diffusion_models, gemma_2_2b_it_elm_bf16.safetensors in "
             "models/text_encoders, and ae.safetensors in models/vae for the source "
             "encode; the pixel stage decodes through the built-in pixel_space entry "
             "and needs no VAE file of its own. " + DERIVED},
            {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
             "widgets": {"unet_name":
                         "pid_flux1_1024_to_4096_4step_bf16.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
             "widgets": {"clip_name": "gemma_2_2b_it_elm_bf16.safetensors",
                         "type": "pixeldit"}},
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": "a weathered brass compass resting on a folded "
                                 "nautical chart, low afternoon light raking across "
                                 "the paper, fine engraved detail on the bezel, "
                                 "visible paper fibre and ink texture, sharp focus, "
                                 "photographic"},
             "wire": {"clip": ("clip", 0)}},
            # The negative is the raw encode zeroed out, not the PiD conditioning,
            # so it carries no lq_latent. That is why cfg is pinned to 1.0, the
            # only value at which comfy skips the unconditional pass. lcm is not a
            # cfg_pp sampler, so that skip holds (a cfg_pp sampler would evaluate
            # the negative at 1.0, as in the Krea 2 graph).
            {"key": "neg", "type": "ConditioningZeroOut", "pos": (2, 2),
             "wire": {"conditioning": ("pos", 0)}},
            {"key": "image", "type": "LoadImage", "pos": (0, 3),
             "widgets": {"image": "example.png", "upload": "image"}},
            {"key": "scale", "type": "ImageScale", "pos": (1, 3),
             "widgets": {"upscale_method": "lanczos", "width": 1024, "height": 1024,
                         "crop": "center"},
             "wire": {"image": ("image", 0)}},
            # The Flux 1 autoencoder, not the pixel stage: PiD's lq_proj wants a
            # 16-channel Flux1/SD3 latent and refuses any other channel count.
            {"key": "srcvae", "type": "VAELoader", "pos": (0, 4),
             "widgets": {"vae_name": "ae.safetensors"}},
            {"key": "enc", "type": "VAEEncode", "pos": (1, 4),
             "wire": {"pixels": ("scale", 0), "vae": ("srcvae", 0)}},
            {"key": "pid", "type": "PiDConditioning", "pos": (2, 3),
             "widgets": {"latent_format": "flux", "degrade_sigma": 0.0},
             "wire": {"positive": ("pos", 0), "latent": ("enc", 0)}},
            # PiD's latent format is PixelDiTPixel: 3 channels at full output
            # resolution, so the sampler latent is raw RGB and only the Chroma
            # Radiance empty latent builds it.
            {"key": "latent", "type": "EmptyChromaRadianceLatentImage", "pos": (2, 4),
             "widgets": {"width": 4096, "height": 4096, "batch_size": 1}},
            # Plain KSampler, not the custom sampler trio: it is numerically the
            # same graph as SamplerCustom + KSamplerSelect(lcm) +
            # BasicScheduler(simple, 4, 1.0) at add_noise true, and
            # DGXMonarchBasicScheduler refuses while the Init topology is `auto`
            # (auto resolves at the first render, after the sigmas are needed).
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
             "widgets": {"seed": 42, "steps": 4, "cfg": 1.0, "sampler_name": "lcm",
                         "scheduler": "simple"},
             "wire": {"model": ("unet", 0), "positive": ("pid", 0),
                      "negative": ("neg", 0), "latent_image": ("latent", 0)}},
            # pixel_space, the synthetic identity VAE, decodes the pixel stage.
            {"key": "vae", "type": "VAELoader", "pos": (3, 3),
             "widgets": {"vae_name": "pixel_space"}},
            {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
             "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
            {"key": "save", "type": "SaveImage", "pos": (5, 1),
             "widgets": {"filename_prefix": "dgx_monarch_pid_4k"},
             "wire": {"images": ("dec", 0)}},
        ],
    },
}


def _kroma_template(*, int8: bool = False, upscale: bool = False) -> dict:
    """Krea2-native OPD sampling, including the vendor sample's refinement path."""
    artifact = ("kromaKrea2_opd.safetensors" if int8
                else "kroma-v0.3.1-turbo-opd.safetensors")
    suffix = "_upscale" if upscale else "_int8" if int8 else ""
    title = "Kroma " + ("local INT8" if int8 else "v0.3.1 BF16")
    title += " text to image" + (" with 2x refinement" if upscale else "")
    note = (
        "Kroma is a Krea2-based OPD model. This graph starts at 1024x1024, "
        "8 steps, CFG 1.0, Euler and the simple scheduler. The vendor recommends "
        "8-12 steps and CFG 1.0-1.5; the native Krea2 Flux sampling shift mu=1.15 "
        "is preserved without a model-sampling patch. The negative branch zeros "
        "the positive conditioning, as in the official samples. Plain Euler at "
        "CFG 1.0 skips the unconditional call. Auto selects the existing krea2 "
        "family and Ulysses on a configured pair; BF16 and INT8 do not enable "
        "SAGE automatically. Pure Ulysses on two GPUs matched stock one-GPU "
        "references for BF16 and local INT8 at 1024x1024, plus BF16 2x "
        "refinement. Manual uly2+fsdp at batch 1 also matched for BF16/local INT8 "
        "text-to-image and BF16 2x refinement. Batch-2 dp2+fsdp remains CHECK "
        "for stock fidelity; "
        "keep the default batch 1 and auto topology. LoRA remains untested. "
        "See docs/VALIDATION.md#evidence-kroma for measured scope and limits. "
        "Reference-image conditioning requires single (for a batch of one, with "
        "mode=local and gpus_per_host=1); padded ring and hybrid "
        "retain the Krea2 waiver boundary. "
    )
    if int8:
        note += (
            "This local INT8 ConvRot conversion has unverified upstream version "
            "and provenance. Its filename does not establish that it matches "
            "v0.3.1, or that it is the W8A8 file named by the vendor sample. "
        )
    if upscale:
        note += (
            "The optional second pass decodes the first image, scales it 2x "
            "with Lanczos, re-encodes it with the same VAE, and refines it at "
            "4 steps and denoise 0.2, keeping CFG 1.0 and Euler/simple. This "
            "adapts the vendor's W8A8 sample recipe to BF16. Both BF16 stages "
            "matched the documented stock reference. The default final image "
            "is 2048x2048. Keep this upscale graph at batch 1: native VAE Encode "
            "treats this VAE's IMAGE batch as video frames; two images become "
            "one latent batch item, so dp2+fsdp refuses refinement. Raising the "
            "initial batch widget does not enable independent DP2 refinement. "
        )
    note += (
        "Expects " + artifact + " in models/diffusion_models, "
        "qwen3vl_4b_bf16.safetensors in models/text_encoders (CLIP type krea2), "
        "and qwen_image_vae.safetensors in models/vae. Use detailed natural-language "
        "prompts. The graph uses stock conditioning without a prompt extension. "
        "The first-use identity gate checks its scoped loading paths; it does "
        "not certify output quality or every topology. Pinned model card: "
        "https://huggingface.co/lodestones/Kroma/blob/734ec29814972997fa29a1cd313863a2e5e9921c/README.md . "
        "Sampling and refinement recipe: "
        "https://huggingface.co/lodestones/Kroma/resolve/734ec29814972997fa29a1cd313863a2e5e9921c/samples/output_00001.png"
    )
    nodes = [
        {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
         "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
        {"key": "note", "type": "Note", "pos": (0, 1), "note": note},
        {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
         "widgets": {"unet_name": artifact, "weight_dtype": "default"},
         "wire": {"mesh": ("init", 0)}},
        {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
         "widgets": {"clip_name": "qwen3vl_4b_bf16.safetensors", "type": "krea2"}},
        {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
         "widgets": {"text": "A close-up photograph of a small ceramic teapot on a "
                             "weathered wooden table beside a rain-streaked window. "
                             "The pot has a deep blue glaze with delicate pale "
                             "speckles, a curved handle, and a short rounded spout. "
                             "Soft morning light from the left reveals the uneven "
                             "glaze and the grain of the wood. A linen napkin "
                             "rests beside it. The quiet garden beyond the glass "
                             "falls out of focus. Natural colors, gentle shadows, "
                             "and realistic material textures."},
         "wire": {"clip": ("clip", 0)}},
        {"key": "neg", "type": "ConditioningZeroOut", "pos": (2, 2),
         "wire": {"conditioning": ("pos", 0)}},
        {"key": "latent", "type": "EmptyLatentImage", "pos": (2, 3),
         "widgets": {"width": 1024, "height": 1024, "batch_size": 1}},
        {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
         "widgets": {"steps": 8, "cfg": 1.0, "sampler_name": "euler",
                     "scheduler": "simple", "denoise": 1.0},
         "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                  "negative": ("neg", 0), "latent_image": ("latent", 0)}},
        {"key": "vae", "type": "VAELoader", "pos": (3, 3),
         "widgets": {"vae_name": "qwen_image_vae.safetensors"}},
        {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
         "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
    ]
    if upscale:
        nodes.extend([
            {"key": "scale", "type": "ImageScaleBy", "pos": (5, 1),
             "widgets": {"upscale_method": "lanczos", "scale_by": 2.0},
             "wire": {"image": ("dec", 0)}},
            {"key": "enc", "type": "VAEEncode", "pos": (6, 1),
             "wire": {"pixels": ("scale", 0), "vae": ("vae", 0)}},
            {"key": "refine", "type": "DGXMonarchKSampler", "pos": (7, 1),
             "widgets": {"steps": 4, "cfg": 1.0, "sampler_name": "euler",
                         "scheduler": "simple", "denoise": 0.2},
             "wire": {"model": ("unet", 0), "positive": ("pos", 0),
                      "negative": ("neg", 0), "latent_image": ("enc", 0)}},
            {"key": "final", "type": "VAEDecode", "pos": (8, 1),
             "wire": {"samples": ("refine", 0), "vae": ("vae", 0)}},
        ])
    nodes.append({"key": "save", "type": "SaveImage", "pos": (9 if upscale else 5, 1),
                  "widgets": {"filename_prefix": "dgx_monarch_kroma" + suffix},
                  "wire": {"images": ("final" if upscale else "dec", 0)}})
    return {"title": title, "nodes": nodes}


TEMPLATES["dgx-monarch-kroma-t2i"] = _kroma_template()
TEMPLATES["dgx-monarch-kroma-t2i-int8"] = _kroma_template(int8=True)
TEMPLATES["dgx-monarch-kroma-t2i-upscale"] = _kroma_template(upscale=True)


def _mage_flow_template(*, edit: bool, turbo: bool) -> dict:
    """Native Mage conditioning and sampling, with DGX owning the DiT only."""
    variant = "mage_flow" + ("_edit" if edit else "") + ("_turbo" if turbo else "")
    artifact = variant + ("_int8_convrot.safetensors" if turbo else "_bf16.safetensors")
    title = "Mage-Flow " + ("image editing" if edit else "text to image")
    title += " Turbo" if turbo else " quality"
    steps, cfg = (4, 1.0) if turbo else (30, 5.0)
    note = (f"{title}: {steps} Euler/simple steps at CFG {cfg:g}. "
            "Mage's native model configuration supplies shift 6.0 with multiplier 1; "
            "keep it unchanged. The native conditioning node supplies both branches "
            "and the 128-channel latent. ")
    if edit:
        note += ("Load a reference image and describe the edit you want. Width and "
                 "height 0 keep the reference size, floored to a multiple of 16; set "
                 "both for a different canvas. Add supporting images to the next "
                 "reference sockets. The node resizes VAE references to the output "
                 "canvas and keeps the same references in the negative branch. ")
    else:
        note += "Start at 1024x1024; dimensions must be multiples of 16. "
    evidence_scope = "one-reference Edit" if edit else "quality/Turbo T2I"
    note += (f"Expects {artifact}, mage_qwen3vl_4b_bf16.safetensors (CLIP type mage), "
             "and mage_flow_vae_bf16.safetensors from Comfy-Org/Mage-Flow. That "
             "repository names the encoder qwen3vl_4b_bf16.safetensors; save it "
             "under the name above. "
             "When you change quantization, pick the matching quality, edit or "
             "Turbo file. "
             f"See docs/VALIDATION.md, under Mage Flow, for the named {evidence_scope} "
             "controls. The only FSDP "
             "first-use proof is Base T2I BF16, one step, with no LoRA; other flavors and "
             "quantized FSDP remain unmeasured. Other precision, multi-reference, "
             "LoRA-backed slab, and topology cases remain limited to their own records. "
             + GATE + " " + DERIVED)
    nodes = [
        {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
         "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
        {"key": "note", "type": "Note", "pos": (0, 1), "note": note},
        {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
         "widgets": {"unet_name": artifact}, "wire": {"mesh": ("init", 0)}},
        {"key": "clip", "type": "CLIPLoader", "pos": (0, 3),
         "widgets": {"clip_name": "mage_qwen3vl_4b_bf16.safetensors", "type": "mage"}},
        {"key": "vae", "type": "VAELoader", "pos": (0, 4),
         "widgets": {"vae_name": "mage_flow_vae_bf16.safetensors"}},
    ]
    conditioning = {"clip": ("clip", 0), "vae": ("vae", 0)}
    if edit:
        nodes.append({"key": "reference", "type": "LoadImage", "pos": (1, 4),
                      "widgets": {"image": "reference.png", "upload": "image"}})
        conditioning["images.image_1"] = ("reference", 0)
    nodes.extend([
        {"key": "cond", "type": "TextEncodeMageFlowEdit", "pos": (2, 2),
         "widgets": {"prompt": ("Change the background to a sunlit garden. Preserve "
                                "the subject's identity and pose." if edit else
                                "A small red sailboat reflected in a calm alpine lake, "
                                "pine forest, crisp morning light, natural photograph."),
                     "negative_prompt": "", "width": 0 if edit else 1024,
                     "height": 0 if edit else 1024, "batch_size": 1},
         "wire": conditioning},
        {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
         "widgets": {"seed": 42, "steps": steps, "cfg": cfg,
                     "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0},
         "wire": {"model": ("unet", 0), "positive": ("cond", 0),
                  "negative": ("cond", 1), "latent_image": ("cond", 2)}},
        {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
         "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
        {"key": "save", "type": "SaveImage", "pos": (5, 1),
         "widgets": {"filename_prefix": "dgx_monarch_" + variant},
         "wire": {"images": ("dec", 0)}},
    ])
    return {"title": title, "nodes": nodes}


for _mage_edit in (False, True):
    for _mage_turbo in (False, True):
        _mage_name = "dgx-monarch-mage-flow-" + ("edit" if _mage_edit else "t2i")
        _mage_name += "-turbo" if _mage_turbo else ""
        TEMPLATES[_mage_name] = _mage_flow_template(edit=_mage_edit, turbo=_mage_turbo)


# FLUX.3 Image Klein. Two checkpoints share one family: the step-distilled
# model (the `_sd_` files) runs 16 Euler steps at CFG 1, and the base model 25
# Euler steps at CFG 3.5. Both step counts divide the 10000-row sigma table
# ModelSamplingFlux builds, so the simple scheduler lands on the vendor's own
# schedule.
#
# The vendor's edit graphs feed references through ReferenceMultiLatent, whose
# `resize` choice reveals a nested `resolution.megapixels` widget. The template
# widget canary and the sweep converter read one slot per declared widget, and
# ComfyUI requires that nested input once `resize` is chosen, so no committed
# graph can carry the node with `resize`, and `keep resolution` leaves the
# reference size unbounded. The edit graphs therefore spell it out in stock
# nodes with the same arithmetic: Scale Image to Total Pixels at 1.0 MP with
# lanczos and step 1 rounds each side as ReferenceMultiLatent's resize does,
# VAE Encode encodes the reference, one Set Reference Latent per prompt appends
# it in order, and LatentMultiply at 0.0 is the node's empty_latent output, the
# first reference times zero.
FLUX3_PROMPT = (
    "A color photograph of a white lighthouse on a granite headland at dusk. "
    "Waves break against the dark rocks below it, and the lamp glows amber "
    "against a deep blue sky with thin pink clouds near the horizon. A narrow "
    "stone path climbs from the lower left toward the tower. Wide angle, soft "
    "natural light, fine detail.")
FLUX3_BASE_PROMPT = (
    "A color photograph taken at eye level with a 50 mm lens. A small ceramics "
    "studio in late afternoon: sunlight falls through a tall window on the "
    "left and lights a scarred wooden workbench. On the bench sit three "
    "hand-thrown bowls with a speckled oatmeal glaze, a wire cutting tool and a "
    "folded grey cloth. A potter's wheel stands in soft shadow behind them, its "
    "tray streaked with dried clay. Shelves on the back wall hold rows of "
    "unglazed cups. Warm tones, gentle contrast, shallow depth of field, the "
    "bowls in sharp focus.")
FLUX3_EDIT_PROMPT = (
    "The same photograph as <ref_image_0>, with the background replaced by a "
    "sunlit garden of green hedges and white roses in soft morning light. The "
    "subject, pose, clothing and framing stay exactly as in <ref_image_0>.")
FLUX3_LICENSE = (
    "The FLUX.3 Image Klein weights are under the FLUX Kommunity License v1.0; "
    "read its terms before commercial use. The Qwen3-VL encoder is Apache-2.0.")


# What the hardware tests of 2026-10-15 and 16 showed, keyed by edit.
FLUX3_HW_TESTS = {
    False: ("In the 2026-10-15 hardware tests, uly2 renders of this graph "
            "matched stock ComfyUI on one GPU exactly; see "
            "docs/VALIDATION.md#evidence-flux-3-klein for the scope. "),
    True: ("In the 2026-10-15 hardware tests, uly2 edits with one reference "
           "stayed within the 0.10 one-step NRMS floor against stock ComfyUI "
           "on one GPU but were not identical. After the fused-norm parity "
           "change, which this release holds, the edits tested on 2026-10-16, "
           "in BF16 at one step, matched stock; see "
           "docs/VALIDATION.md#evidence-flux-3-klein for the scope. "),
}


# The vendor renamed its DiT files after the revision the manifest pins: `-base-`
# marks the base model now, and the plain name, which was the base model's, went
# to the step-distilled one. The graphs keep the pinned names; each note says
# what its own file is called now.
FLUX3_RENAMED = {
    True: ("The vendor's repository has since renamed its files. There this file "
           "is now flux3-image-klein-base-bf16.safetensors, and "
           "flux3-image-klein-bf16.safetensors is the step-distilled model, which "
           "these settings do not fit. A copy under the new name has the same "
           "bytes, so you can pick it in the loader. "),
    False: ("The vendor's repository has since renamed its files. There this file "
            "is now flux3-image-klein-bf16.safetensors, and a name with -base- is "
            "the base model, which these settings do not fit. A copy under the new "
            "name has the same bytes, so you can pick it in the loader. "),
}


def _flux3_template(*, base: bool, edit: bool) -> dict:
    """A FLUX.3 Image Klein graph: stock conditioning, DGX Monarch DiT only."""
    artifact = ("flux3_image_klein_bf16.safetensors" if base
                else "flux3_image_klein_sd_bf16.safetensors")
    title = "FLUX.3 Klein " + ("Base " if base else "")
    title += "image editing" if edit else "text to image"
    steps, cfg = (25, 3.5) if base else (16, 1.0)
    # An edit takes its size from the first reference; text to image sets it.
    size = "about 1 MP, sized from the first reference" if edit else "1024x1024"
    if base:
        # ComfyUI's own edit template has 50 steps at CFG 1, so only the text to
        # image note names ComfyUI's template beside the card.
        vendor = ("vendor's model card gives 50 steps" if edit else
                  "vendor's model card and ComfyUI's own template use 50 steps")
        note = (f"{title}: {size}, 25 steps, CFG 3.5, Euler and the simple "
                f"scheduler. 25 is the step count this pack was tested at; the {vendor} "
                "at this CFG, for more detail in about twice the time. 25 and 50 "
                "both divide the sigma table ComfyUI builds, so the schedule "
                "stays on the vendor's. ")
    else:
        note = (f"{title}: {size}, 16 steps, CFG 1, Euler and the simple "
                "scheduler, as the model card and the reference code set them. "
                "The step-distilled model was trained for 4 to 16 steps: never "
                "go above 16, and pick a count that divides 10000 (4, 5, 8, 10 "
                "or 16) so the simple scheduler stays on the vendor's schedule. "
                "Keep Euler: the model reads its next sigma off the schedule, so "
                "a sampler that evaluates between steps leaves what it was "
                "distilled on. ")
    note += "ComfyUI's native shift is the vendor's; add no shift node. "
    if not edit:
        note += ("Dimensions must be multiples of 16, and multiples of 32 keep "
                 "both grid axes even. ")
    if edit:
        note += (
            "Load your reference in Load Image. Scale Image to Total Pixels "
            "sizes it to about 1 MP, VAE Encode turns it into a latent, and "
            "Set Reference Latent adds it to both prompts; LatentMultiply at "
            "0.0 hands the sampler an empty latent of the first reference's "
            "size, so the render takes its size from that reference, cropped "
            "to a multiple of 16. The vendor graph does the same with one Set "
            "Reference Multi Latent node in resize mode; these stock nodes "
            "carry the same arithmetic. Keep the scale node: an unscaled "
            "reference sizes the render from the source file with no limit. "
            "To add a reference, chain another Load Image, scale, encode and "
            "Set Reference Latent on both prompts. Cite references in the "
            "prompt as <ref_image_0>, <ref_image_1> and so on, in chain order, "
            "and describe the target as a full caption of the reference with "
            "the change folded in. The first reference's aspect decides the "
            "image grid, and an odd grid pads the image rows; a later "
            "reference can make the joint stream odd. Either pad renders on "
            "uly2 and single, and padded ring or hybrid refuses unless waived, "
            "so run edits on uly2, or on single with mode=local and "
            "gpus_per_host=1. ")
        note += ("Conditioning Zero Out supplies the negative and carries the "
                 "references, as in the vendor graph; CFG 1 never evaluates it. "
                 if not base else
                 "The negative is an empty prompt carrying the same references, "
                 "as the vendor's reference code builds it. ")
    elif base:
        note += ("The negative is the encoding of an empty prompt, as the "
                 "vendor's reference code uses. FLUX takes no negative prompt: "
                 "describe what you want instead of what to leave out. ")
    else:
        note += "Plain Euler at CFG 1 never evaluates the empty negative. "
    note += (
        "The vendor's prompt guide asks for a full caption of about 100 to 350 "
        "words: medium and style first, then scene, lighting and camera, then "
        "each subject with its colors, materials and place in the frame. "
        "Describe what is there, not what is absent, and put any text to "
        "render in double quotes. The sample prompt is shorter than that "
        "guide asks; write a full caption for your own renders. The vendor's "
        "own graphs run a prompt upsampler by default, "
        "qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors, which "
        "rewrites a short request into such a caption on the driver, and its "
        "model card says to turn that off only when your prompt already is one. "
        "This graph does not wire it. In a graph that runs it, its 9.7 GB file is in "
        "dgx-monarch's driver memory estimate like every text encoder the graph "
        "runs, at 1.15 times its size; a loader that feeds only the side a "
        "switch does not select is not priced, and the room Generate Text takes "
        "while it writes is not priced apart. The stock FLUX 3 Image Layout "
        "Prompt node turns bounding boxes into prompt text. Either can "
        "feed CLIP Text Encode with no change to this graph. "
        "The INT8 ConvRot files pin an approximate attention kernel: a world "
        "of one GPU renders with it as stock ComfyUI does and asks nothing, "
        + ("cfg2 asks for the Sol-Attn waiver, dp2 refuses this graph's batch "
           "of 1 and asks for the waiver at a batch of 2, " if base else
           "dp2 refuses this graph's batch of 1 and asks for the Sol-Attn "
           "waiver at a batch of 2, cfg2 asks for the waiver and then refuses, "
           "as it does with any file, because CFG 1 gives it nothing to split, ")
        + "and uly2 drops the pin. "
        "This graph uses the BF16 files, which ask nothing. Auto picks Ulysses "
        "on a configured pair. " + FLUX3_HW_TESTS[edit]
        + f"Expects {artifact} in models/diffusion_models, "
        "qwen3vl_4b_bf16.safetensors in models/text_encoders (CLIP type flux3) "
        "and flux2-vae.safetensors in models/vae; the vendor's "
        "vae/flux2-vae.safetensors holds the same weights in another key "
        "layout. " + FLUX3_RENAMED[base]
        + "Needs ComfyUI 0.45.0 or newer on the driver and every "
        "Worker. " + FLUX3_LICENSE + " " + GATE + " " + DERIVED)
    nodes = [
        {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
         "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
        {"key": "note", "type": "Note", "pos": (0, 1), "note": note},
        {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
         "widgets": {"unet_name": artifact, "weight_dtype": "default"},
         "wire": {"mesh": ("init", 0)}},
        {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
         "widgets": {"clip_name": "qwen3vl_4b_bf16.safetensors", "type": "flux3",
                     "device": "default"}},
        {"key": "vae", "type": "VAELoader", "pos": (0, 3),
         "widgets": {"vae_name": "flux2-vae.safetensors"}},
        {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
         "widgets": {"text": FLUX3_EDIT_PROMPT if edit
                     else FLUX3_BASE_PROMPT if base else FLUX3_PROMPT},
         "wire": {"clip": ("clip", 0)}},
    ]
    if edit and not base:
        # The vendor order: zero the encoded positive, then add the references.
        nodes.append({"key": "neg", "type": "ConditioningZeroOut", "pos": (1, 3),
                      "wire": {"conditioning": ("pos", 0)}})
    else:
        nodes.append({"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
                      "widgets": {"text": ""}, "wire": {"clip": ("clip", 0)}})
    positive, negative, latent = ("pos", 0), ("neg", 0), ("latent", 0)
    if edit:
        nodes.extend([
            {"key": "reference", "type": "LoadImage", "pos": (0, 4),
             "widgets": {"image": "reference.png", "upload": "image"}},
            {"key": "scale", "type": "ImageScaleToTotalPixels", "pos": (1, 4),
             "widgets": {"upscale_method": "lanczos", "megapixels": 1.0,
                         "resolution_steps": 1},
             "wire": {"image": ("reference", 0)}},
            {"key": "enc", "type": "VAEEncode", "pos": (2, 4),
             "wire": {"pixels": ("scale", 0), "vae": ("vae", 0)}},
            {"key": "refpos", "type": "ReferenceLatent", "pos": (2, 2),
             "wire": {"conditioning": ("pos", 0), "latent": ("enc", 0)}},
            {"key": "refneg", "type": "ReferenceLatent", "pos": (2, 3),
             "wire": {"conditioning": ("neg", 0), "latent": ("enc", 0)}},
            {"key": "latent", "type": "LatentMultiply", "pos": (2, 5),
             "widgets": {"multiplier": 0.0}, "wire": {"samples": ("enc", 0)}},
        ])
        positive, negative = ("refpos", 0), ("refneg", 0)
    else:
        nodes.append({"key": "latent", "type": "EmptyFlux2LatentImage", "pos": (2, 3),
                      "widgets": {"width": 1024, "height": 1024, "batch_size": 1}})
    prefix = "dgx_monarch_flux3_klein" + ("_base" if base else "")
    prefix += "_edit" if edit else ""
    nodes.extend([
        {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
         "widgets": {"seed": 42, "steps": steps, "cfg": cfg, "sampler_name": "euler",
                     "scheduler": "simple", "denoise": 1.0},
         "wire": {"model": ("unet", 0), "positive": positive,
                  "negative": negative, "latent_image": latent}},
        {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
         "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
        {"key": "save", "type": "SaveImage", "pos": (5, 1),
         "widgets": {"filename_prefix": prefix},
         "wire": {"images": ("dec", 0)}},
    ])
    return {"title": title, "nodes": nodes}


for _flux3_base in (False, True):
    for _flux3_edit in (False, True):
        _flux3_name = "dgx-monarch-flux3-klein" + ("-base" if _flux3_base else "")
        _flux3_name += "-edit" if _flux3_edit else "-t2i"
        TEMPLATES[_flux3_name] = _flux3_template(base=_flux3_base, edit=_flux3_edit)


# MOSS-Image: the vendor's SFT and Base checkpoints and the Kromoss full
# fine-tune, all on one ComfyUI class. Stock ComfyUI conditioning and decode, the
# DGX Monarch DiT, and the vendor's layer-22 skip through Skip Layer Guidance
# (DGX Monarch), which applies ComfyUI's own node on every Worker. ComfyUI's
# config already carries the vendor's shift of 5, so no graph places a shift
# node. The prompts avoid `{`, `|` and `//`: CLIP Text Encode marks its text for
# the browser's dynamic prompt pass, which rewrites those on Queue. The layout
# graph therefore keeps its JSON in Text (Multiline), which carries no such flag,
# and wires it to CLIP Text Encode's text socket.
MOSS_PROMPT = (
    "A photograph of a small corner bakery at dawn, seen from across a quiet "
    "cobbled street. A green wooden shopfront with a large window full of "
    "round loaves and braided bread, warm light glowing inside. Above the "
    "door a hand-painted sign reads \"MORNING LOAF\" in cream serif capitals, "
    "and a chalkboard on the pavement says \"FRESH BREAD\nOPEN 6 AM\" in white "
    "chalk on two lines. Soft blue morning light, wet stones reflecting the "
    "window, a bicycle leaning against the wall, 35mm lens, natural colors, "
    "fine detail.")  # the line break is deliberate: real breaks place rendered text
MOSS_BASE_PROMPT = (
    "An editorial studio portrait of an elderly fisherman in a heavy navy wool "
    "sweater, seated on a wooden crate against a seamless warm grey backdrop. "
    "A single large softbox from the left carves deep shadows across his "
    "weathered face and white beard; his hands rest on a coil of rope in his "
    "lap. 85mm lens, shallow depth of field, muted cream and charcoal palette, "
    "subtle film grain.")
KROMOSS_PROMPT = "a tabby cat holding a sign that says KROMOSS"  # the Kromoss card's sample
MOSS_NEGATIVE = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"
# The vendor guide's layout example for a 1024x1024 canvas, compact, as
# ComfyUI's MOSS-Image Layout Prompt node writes its JSON.
MOSS_LAYOUT = json.dumps({
    "summary": {"meta": ["poster"], "canvas": "single",
                "caption": "A minimalist travel poster with a cream background, "
                           "a blue mountain illustration, and the title EXPLORE at the top."},
    "items": [{"label": "text", "caption": "Large dark-blue uppercase title centered at the top.",
               "text": "EXPLORE", "bbox": [-416, -384, -288, 384]},
              {"label": "object", "caption": "A flat blue mountain illustration in the lower center.",
               "bbox": [-192, -288, 384, 288]}],
    "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"},
    ensure_ascii=False, separators=(",", ":"))
MOSS_ARTIFACT = {"sft": "moss_image_sft_bf16.safetensors",
                 "base": "moss_image_base_bf16.safetensors",
                 "kromoss": "kromoss_bf16.safetensors"}
MOSS_TITLE = {"sft": "MOSS-Image", "base": "MOSS-Image Base", "kromoss": "Kromoss"}
MOSS_ENCODER = "qwen3.5_9b_bf16.safetensors"
MOSS_ENCODER_INT8 = "qwen3.5_9b_int8_convrot.safetensors"
MOSS_VAE = "flux2-vae_small.safetensors"
KROMOSS_TURBO_LORA = "kromoss_8-steps-dmd2-lora.safetensors"
KROMOSS_DMD_LORA = "kromoss_8-steps-dmd-lora.safetensors"
MOSS_LICENSE = (
    "MOSS-Image Base and SFT, Kromoss and its two LoRAs, the Qwen3.5-9B text "
    "encoder and the FLUX.2 small decoder are all released under Apache-2.0.")
# What the 2026-10-21 hardware tests showed for each shipped graph. The ladder
# ran every graph on the simple scheduler; the normal scheduler the CFG 3 graphs
# now ship was measured on the SFT text to image graph alone.
MOSS_HW_TESTS = {
    "sft": ("In the 2026-10-21 hardware tests, uly2 renders of this graph "
            "matched one GPU and stock ComfyUI exactly over all 50 steps, on "
            "the normal scheduler and on simple, and ran about 1.5 times as "
            "fast as one GPU with the first Spark capped at 2100 MHz; see "
            "docs/BENCHMARKS.md for the walls and "
            "docs/VALIDATION.md#evidence-moss-image-sft for the scope. "),
    "layout": ("In the 2026-10-21 hardware tests, uly2 renders of this graph "
               "matched stock ComfyUI exactly on the simple scheduler, at one "
               "step and over all 50 steps; the normal scheduler was measured "
               "on the MOSS-Image text to image graph, where uly2 matched too. "
               "See docs/VALIDATION.md#evidence-moss-image-sft for the scope. "),
    "base": ("In the 2026-10-21 hardware tests, uly2 renders of this graph "
             "matched one GPU and stock ComfyUI exactly over all 50 steps on the "
             "simple scheduler and ran about 1.5 times as fast as one GPU with "
             "the first Spark capped at 2100 MHz; the normal scheduler was "
             "measured on the MOSS-Image text to image graph, where uly2 matched "
             "too. See docs/BENCHMARKS.md for the walls and "
             "docs/VALIDATION.md#evidence-moss-image-base for the scope. "),
    "kromoss": ("In the 2026-10-21 hardware tests, uly2 renders of this graph "
                "matched one GPU and stock ComfyUI exactly over all 50 steps on "
                "the simple scheduler and ran about 1.5 times as fast as one "
                "GPU with the first Spark capped at 2100 MHz; the normal "
                "scheduler was measured on the MOSS-Image text to image graph, "
                "where uly2 matched too. See docs/BENCHMARKS.md for the walls and "
                "docs/VALIDATION.md#evidence-kromoss for the scope. "),
    "turbo": ("In the 2026-10-21 hardware tests, uly2 with either LoRA matched "
              "dgx-monarch's own one-GPU render exactly at one step and ran "
              "about 1.5 times as fast as one GPU with the first Spark capped "
              "at 2100 MHz; see docs/BENCHMARKS.md for the walls and "
              "docs/VALIDATION.md#evidence-kromoss for the scope. "),
}
# ring2 as the 2026-10-21 tests left it: measured and never granted on the
# CFG 3 graphs, and not supported on the turbo graph, which always carries a
# LoRA.
MOSS_RING = ("ring2 is measured, not granted: without a LoRA it stayed within "
             "the 0.10 one-step NRMS floor of one GPU without matching it, a "
             "stream with an odd row count asks for the ring-pad waiver first, "
             "and ring2 with a LoRA failed its first-use gate, so that pair is "
             "not supported. ")
MOSS_RING_TURBO = ("ring2 is not supported on this graph: in the 2026-10-21 tests "
                   "ring2 with a LoRA failed its first-use gate, so use uly2. ")
# The testing legs of the four CFG 3 graphs say why they keep simple.
MOSS_TEST_SIMPLE_NOTE = (" It keeps ComfyUI's simple scheduler, on which the "
                         "2026-10-21 sweep ran it, where the shipped graph runs "
                         "normal.")
# The testing legs of the four CFG 3 graphs keep the simple scheduler, on
# which the 2026-10-21 sweep measured them, so each stays the graph it ran.
MOSS_TEST_SIMPLE = {"ks": {"scheduler": "simple"}}


def _moss_note(*, checkpoint: str, turbo: bool, layout: bool) -> str:
    """The Note of one public MOSS-Image graph."""
    artifact, title = MOSS_ARTIFACT[checkpoint], MOSS_TITLE[checkpoint]
    if turbo:
        note = (
            f"{title} Turbo text to image: 1024x1024, 8 steps, CFG 1, Euler and "
            f"the simple scheduler with {KROMOSS_TURBO_LORA} at strength 1.0, the "
            "Kromoss card's ComfyUI recipe; 4 steps also works. The card ships "
            "the file as 8-steps-dmd2-lora.safetensors; save it under the name "
            f"above. {KROMOSS_DMD_LORA}, the plain DMD LoRA, is the other "
            "choice; use one LoRA at a time. Both were distilled from MOSS-Image "
            "Base and also run on it. CFG 1 never evaluates the negative, so "
            "Conditioning Zero Out stands in for it and the graph carries no "
            "skip layer node. The card warns against merging the LoRA into BF16 "
            "weights, because its delta sits close to the BF16 rounding step; "
            "Load LoRA (DGX Monarch) bakes it into the weights with ComfyUI's own "
            "math, so a render can differ from the card's unmerged diffusers run. "
            "It bakes the weight stock ComfyUI's default loader computes when it "
            "applies the LoRA as each weight is cast (docs/TROUBLESHOOTING.md "
            "#145): on 2026-12-27 all 8 steps with the DMD2 LoRA at 1.0 were bytes "
            "equal to ComfyUI's own nodes, on uly2 and on one GPU. The DMD LoRA and "
            "other strengths were not read again. ")
    else:
        note = (
            f"{title}{' layout' if layout else ''} text to image: 1024x1024, Euler "
            "and ComfyUI's normal scheduler at the vendor's 50 steps, CFG 3 and "
            "shift 5. Use at least 50 steps, and raise CFG toward 6 for a short "
            "prompt. The normal scheduler gives the sigmas the vendor's pipeline "
            "computes before it snaps them to its 1000 training steps, so it "
            "lands within 0.0005 of the vendor's schedule; simple lands up to "
            "0.069 away at 50 steps and renders a different image from the same "
            "seed. A render here still does not reproduce the vendor's pipeline "
            "at the same seed, because that pipeline draws its own noise. ")
    note += (
        "ComfyUI's native shift of 5 is the vendor's; add no shift node. Model "
        "Sampling SD3 (DGX Monarch) samples at multiplier 1000, which would "
        "render noise on this model, so it refuses here. ")
    if not turbo:
        note += (
            "Skip Layer Guidance (DGX Monarch) drops block 22 (zero-based) from "
            "the negative pass on every step, the vendor's default; blocks 24 and "
            "26 also help. Clear single_layers to turn it off: the image looks "
            "more realistic, but some details can collapse. cfg2 refuses while "
            "Skip Layer Guidance is on; clear single_layers to use it. ")
    note += (
        "The vendor recommends 1, 1.5 or 2 MP and reports 0.25 to 4 MP working, "
        "with sides in multiples of 16; the model trained at up to about 1 MP. ")
    if not turbo:
        note += ("The negative is the tag list the vendor's guide recommends; the "
                 "model card's default is an empty negative. ")
    if layout:
        note += (
            "The prompt is a JSON layout, the vendor guide's own example for a "
            "1024x1024 canvas. summary.caption describes the whole image. Each "
            "item gives a label (text, object or character), a caption, the text "
            "to render for a text item, and a bbox as [y_min, x_min, y_max, "
            "x_max] in pixels with the origin at the canvas center "
            "(bbox_coord_space abs_centralized, bbox_format yxyx), so a 1024 "
            "canvas runs from -512 to 512 on each axis. Rescale the boxes when "
            "you change the canvas. The JSON sits in Text (Multiline) and "
            "reaches CLIP Text Encode through a link: typed into CLIP Text "
            "Encode's own box, the browser's dynamic prompt pass would strip its "
            "braces. The vendor marks layout prompts experimental. ComfyUI's "
            "Create Bounding Boxes and MOSS-Image Layout Prompt nodes build the "
            "same JSON from boxes drawn on a canvas and can feed the same link. ")
    else:
        note += (
            "English works best and Chinese is supported. The vendor's pipeline "
            "reads up to 4096 tokens after its chat template; ComfyUI sets no such "
            "cap. Describe the finished image, put any text to "
            "render in double quotes, and use real line breaks where its lines "
            "should break. For tag prompts the guide's order is quality, score, "
            "meta, year, character, series, artist, then general tags, with @ "
            "before an artist name. ")
        note += {
            "sft": ("MOSS-Image also reads a JSON layout prompt; the layout graph "
                    "shows how, and the JSON must reach CLIP Text Encode through a "
                    "link. "),
            "base": ("Base has no post-training or CFG distillation, which makes it "
                     "the usual target for LoRA training. "),
            "kromoss": (
                "Kromoss is the lodestones' full fine-tune of MOSS-Image Base at "
                "1024 px. It shares the file layout, encoder and decoder of the "
                "Comfy-Org MOSS-Image files, so it drops in wherever they run. Its "
                "weights have changed under the same "
                "file names; example_workflows/artifacts.toml pins the sha256 this "
                "graph names, and the pinned model card is "
                "https://huggingface.co/lodestones/Kromoss/blob/"
                "7f9bb7b06d7b6c27d294b0bab5a2b3056c379279/README.md . "),
        }[checkpoint]
    note += (
        "Comfy-Org's own MOSS-Image graphs can rewrite a short request into a full "
        "caption with Generate Text on this same encoder; that step runs on "
        "the "
        "driver, where dgx-monarch's driver estimate already prices the encoder "
        "but not the room Generate Text takes while it writes. ")
    if turbo:
        note += (
            "The INT8 ConvRot DiT files cannot be used on this graph, which "
            "always carries a LoRA: with any LoRA they refuse on every topology "
            "(docs/TROUBLESHOOTING.md #129). ")
    else:
        note += (
            "The INT8 ConvRot DiT files pin an approximate attention kernel on "
            "all 42 blocks: a world of one GPU renders with it as stock ComfyUI does and asks "
            "nothing, cfg2 refuses while Skip Layer Guidance is on and asks for the "
            "Sol-Attn waiver without it, dp2 refuses this graph's "
            "batch of 1 and asks for the waiver at a batch of 2, and uly2 drops the "
            "pin. On uly2 they exactly match one GPU running the "
            "same file without its pins: the 2026-10-21 tests measured 0.027 to "
            "0.036 one-step NRMS before that day's INT8 fix and an exact match "
            "after it. With any LoRA they refuse on every topology "
            "(docs/TROUBLESHOOTING.md #129). They also need comfy-kitchen 0.2.39 "
            "or newer. ")
    note += (
        "This graph uses the BF16 file, which asks nothing. Auto picks Ulysses "
        "on a configured pair. "
        + MOSS_HW_TESTS["turbo" if turbo else "layout" if layout else checkpoint]
        + (MOSS_RING_TURBO if turbo else MOSS_RING)
        + f"Expects {artifact} in models/diffusion_models, ")
    if turbo:
        note += f"{KROMOSS_TURBO_LORA} in models/loras, "
    note += (
        f"{MOSS_ENCODER} in models/text_encoders (CLIP type moss_image) and "
        f"{MOSS_VAE} in models/vae, the FLUX.2 small decoder; the larger "
        "flux2-vae.safetensors other FLUX graphs use is a different decoder, and "
        "the file of that name in Comfy-Org's MOSS-Image repository holds other "
        f"bytes again, so never copy it over yours. {MOSS_ENCODER_INT8} is a "
        "smaller drop-in encoder. Needs ComfyUI 0.45.0 or newer on the driver and "
        "every Worker. " + MOSS_LICENSE + " " + GATE + " " + DERIVED)
    return note


def _moss_template(*, checkpoint: str, turbo: bool = False, layout: bool = False) -> dict:
    """A MOSS-Image graph: stock conditioning and decode, DGX Monarch DiT only."""
    artifact = MOSS_ARTIFACT[checkpoint]
    title = MOSS_TITLE[checkpoint] + (" Turbo" if turbo else "")
    title += " layout text to image" if layout else " text to image"
    steps, cfg = (8, 1.0) if turbo else (50, 3.0)
    nodes = [
        {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
         "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
        {"key": "note", "type": "Note", "pos": (0, 1),
         "note": _moss_note(checkpoint=checkpoint, turbo=turbo, layout=layout)},
        {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
         "widgets": {"unet_name": artifact, "weight_dtype": "default"},
         "wire": {"mesh": ("init", 0)}},
        {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
         "widgets": {"clip_name": MOSS_ENCODER, "type": "moss_image",
                     "device": "default"}},
        {"key": "vae", "type": "VAELoader", "pos": (0, 3),
         "widgets": {"vae_name": MOSS_VAE}},
    ]
    if layout:
        nodes += [
            {"key": "layout", "type": "PrimitiveStringMultiline", "pos": (0, 4),
             "widgets": {"value": MOSS_LAYOUT}},
            # `text` is a wired widget: build() gives it a socket after `clip`,
            # and its widgets_values slot stays empty.
            {"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
             "widgets": {"text": ""},
             "wire": {"clip": ("clip", 0), "text": ("layout", 0)}},
        ]
    else:
        text = {"sft": MOSS_PROMPT, "base": MOSS_BASE_PROMPT,
                "kromoss": KROMOSS_PROMPT}[checkpoint]
        nodes.append({"key": "pos", "type": "CLIPTextEncode", "pos": (1, 2),
                      "widgets": {"text": text}, "wire": {"clip": ("clip", 0)}})
    if turbo:
        nodes += [
            # CFG 1 never evaluates the negative, as in the Kroma graphs, and
            # the stock skip node touches only the negative pass, so none here.
            {"key": "neg", "type": "ConditioningZeroOut", "pos": (1, 3),
             "wire": {"conditioning": ("pos", 0)}},
            {"key": "lora", "type": "DGXMonarchLoraLoader", "pos": (2, 0),
             "widgets": {"lora_name": KROMOSS_TURBO_LORA, "strength_model": 1.0},
             "wire": {"model": ("unet", 0)}},
        ]
        model = ("lora", 0)
    else:
        nodes += [
            {"key": "neg", "type": "CLIPTextEncode", "pos": (1, 3),
             "widgets": {"text": MOSS_NEGATIVE}, "wire": {"clip": ("clip", 0)}},
            # The vendor's uncond skip: block 22 on every step.
            {"key": "slg", "type": "DGXMonarchSkipLayerGuidance", "pos": (2, 0),
             "widgets": {"double_layers": "", "single_layers": "22",
                         "start_percent": 0.0, "end_percent": 1.0},
             "wire": {"model": ("unet", 0)}},
        ]
        model = ("slg", 0)
    prefix = "dgx_monarch_" + {"sft": "moss_image", "base": "moss_image_base",
                               "kromoss": "kromoss"}[checkpoint]
    prefix += "_turbo" if turbo else "_layout" if layout else ""
    nodes += [
        {"key": "latent", "type": "EmptyFlux2LatentImage", "pos": (2, 3),
         "widgets": {"width": 1024, "height": 1024, "batch_size": 1}},
        {"key": "ks", "type": "DGXMonarchKSampler", "pos": (3, 1),
         # normal follows the vendor's 50-step schedule; the Kromoss card's
         # turbo recipe names simple.
         "widgets": {"seed": 42, "steps": steps, "cfg": cfg, "sampler_name": "euler",
                     "scheduler": "simple" if turbo else "normal", "denoise": 1.0},
         "wire": {"model": model, "positive": ("pos", 0), "negative": ("neg", 0),
                  "latent_image": ("latent", 0)}},
        {"key": "dec", "type": "VAEDecode", "pos": (4, 1),
         "wire": {"samples": ("ks", 0), "vae": ("vae", 0)}},
        {"key": "save", "type": "SaveImage", "pos": (5, 1),
         "widgets": {"filename_prefix": prefix}, "wire": {"images": ("dec", 0)}},
    ]
    return {"title": title, "nodes": nodes}


TEMPLATES["dgx-monarch-moss-image-t2i"] = _moss_template(checkpoint="sft")
TEMPLATES["dgx-monarch-moss-image-base-t2i"] = _moss_template(checkpoint="base")
TEMPLATES["dgx-monarch-moss-image-layout-t2i"] = _moss_template(checkpoint="sft", layout=True)
TEMPLATES["dgx-monarch-kromoss-t2i"] = _moss_template(checkpoint="kromoss")
TEMPLATES["dgx-monarch-kromoss-t2i-turbo"] = _moss_template(checkpoint="kromoss", turbo=True)


# p-h3-image (PrunaAI, on MiniMax H3; ComfyUI #17506). ComfyUI builds the DiT
# as MiniMaxH3, so the H3 adapter runs it. The graph follows the vendor's own
# text-to-image workflow (PrunaAI/P-H3-Image-Comfy, workflows/): the bf16 files
# beside the W4A8 upsampler (one Spark does not hold them beside the BF16 one),
# ModelSamplingMiniMaxH3 at 1.0 and 1.0, the 8-step sigma grid on Manual Sigmas,
# euler through a Basic Guider at CFG 1, and the prompt upsampler on Generate
# Text behind an If/Else switch. The canvas is the vendor's 8 MP square.
P_H3_DIT = {"bf16": "p-h3-image_bf16.safetensors",
            "int8": "p-h3-image_int8_convrot.safetensors",
            "w4a8": "p-h3-image_w4a8.safetensors"}
P_H3_ENCODER = {"bf16": "p-h3-image_text_encoder_bf16.safetensors",
                "int8": "p-h3-image_text_encoder_int8_convrot.safetensors",
                "w4a8": "p-h3-image_text_encoder_w4a8.safetensors"}
# The VAE ships in bf16 and INT8 ConvRot only.
P_H3_VAE = {"bf16": "p-h3-image_vae_bf16.safetensors",
            "int8": "p-h3-image_vae_int8_convrot.safetensors"}
P_H3_UPSAMPLER = "p-h3-image_prompt_upsampler_w4a8.safetensors"
P_H3_SIGMAS = ("1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, "
               "0.528718, 0.0")
# The upsampler reads two lines: the canvas shape, then a short request.
P_H3_REQUEST = ("Aspect ratio: 1:1\nRequest: a weathered fishing boat pulled up on a "
                "pebble beach at low tide, coiled ropes and lobster pots beside the hull, "
                "morning mist over the water, soft overcast light, photographed on medium "
                "format film")


def _p_h3_image_note() -> str:
    return (
        "p-h3-image text to image at 2912x2912 (8 MP) in 8 steps on the bf16 DiT, text "
        "encoder and VAE and the W4A8 prompt upsampler. ComfyUI builds this DiT as MiniMax H3, so it runs on the "
        "MiniMax H3 adapter: auto asks for sequence-parallel on a configured pair and "
        "single on one box, and at CFG 1 through Basic Guider (DGX Monarch) cfg-parallel "
        "has nothing to split. Write a short request after Request: in the request box "
        "and keep the Aspect ratio: line equal to the canvas. Generate Text runs the "
        "prompt upsampler on the driver and turns the request into the full prompt that "
        "Preview as Text shows. The vendor says the model renders full prompts much "
        "better than short ones, so keep the upsampler on. The If/Else Switch set to false "
        "sends the box to the model as it is, both lines included, so then keep only the "
        "request text in the box. ModelSamplingMiniMaxH3 (DGX Monarch) sets both "
        "MiniMax H3 shifts to 1.0, as the vendor's workflows do; without it the Workers "
        "would sample at H3's defaults, 12.0 and 3.0, so a one-frame latent with no "
        "shift node refuses (docs/TROUBLESHOOTING.md #144). The sigmas are the vendor's "
        "8-step grid, typed into ManualSigmas; more steps do not help. Other "
        "8 MP "
        "sizes: 3360x2496 for 4:3, 3552x2368 for 3:2 and 3872x2176 for 16:9, sides "
        "swapped for portrait, with the Aspect ratio: line to match. For an edit, wire "
        "images to p-h3-image Conditioning: image_1 is the image to edit and the rest "
        "are references; on hardware an edit on uly2 matched the same edit on one rank, "
        "and no edit has been compared with stock yet. The driver holds the text encoder, "
        "the upsampler and the VAE beside a 37.7 GiB DiT, so this graph names the W4A8 "
        "upsampler: with it the graph rendered on one DGX Spark on 2026-11-05. With the "
        "BF16 one, p-h3-image_prompt_upsampler_bf16.safetensors, the loader refused there "
        "before anything loaded. Choose the BF16 upsampler if you take the slab card: "
        "click Load with slab residency on the refusal's card and queue again. On a pair, "
        "topology uly2+fsdp on the Init node also makes the room; its first render runs a "
        "clean-reload proof before it samples. If a Spark with less free memory refuses "
        "this graph as well, the refusal names what fits: that card, "
        + P_H3_DIT["w4a8"] + " in Load Diffusion Model (DGX Monarch), or the If/Else "
        "Switch set to false, which leaves the upsampler unloaded. " + GATE + " "
        "Expects " + P_H3_DIT["bf16"] + " in models/diffusion_models, "
        + P_H3_ENCODER["bf16"] + " and " + P_H3_UPSAMPLER + " in models/text_encoders, "
        "and " + P_H3_VAE["bf16"] + " in models/vae. " + DERIVED)


def _p_h3_image_template() -> dict:
    nodes = [
        {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
         "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
        {"key": "note", "type": "Note", "pos": (0, 1), "note": _p_h3_image_note()},
        {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
         "widgets": {"unet_name": P_H3_DIT["bf16"], "weight_dtype": "default"},
         "wire": {"mesh": ("init", 0)}},
        {"key": "shift", "type": "DGXMonarchModelSamplingMiniMaxH3", "pos": (2, 0),
         "widgets": {"shift_video": 1.0, "shift_audio": 1.0}, "wire": {"model": ("unet", 0)}},
        {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
         "widgets": {"clip_name": P_H3_ENCODER["bf16"], "type": "minimax",
                     "device": "default"}},
        {"key": "upclip", "type": "CLIPLoader", "pos": (0, 3),
         "widgets": {"clip_name": P_H3_UPSAMPLER, "type": "minimax", "device": "default"}},
        {"key": "vae", "type": "VAELoader", "pos": (0, 4),
         "widgets": {"vae_name": P_H3_VAE["bf16"]}},
        {"key": "request", "type": "PrimitiveStringMultiline", "pos": (1, 2),
         "widgets": {"value": P_H3_REQUEST}},
        # Greedy decoding with thinking on, as the vendor's workflow runs it, so
        # one request always gives the same prompt.
        {"key": "upsample", "type": "TextGenerateV2", "pos": (1, 3),
         "widgets": {"prompt": "", "max_length": 2048, "sampling_mode": "off",
                     "thinking": True, "use_default_template": True, "mtp": "auto"},
         "wire": {"clip": ("upclip", 0), "prompt": ("request", 0)}},
        {"key": "switch", "type": "ComfySwitchNode", "pos": (2, 2),
         "widgets": {"switch": True},
         "wire": {"on_false": ("request", 0), "on_true": ("upsample", 0)}},
        # Shows the prompt the model gets, beside the text path rather than on
        # it: an any-typed socket would hide the text from Studio's prompt role.
        {"key": "preview", "type": "PreviewAny", "pos": (2, 3),
         "wire": {"source": ("switch", 0)}},
        {"key": "cond", "type": "PH3ImageConditioning", "pos": (2, 4),
         "widgets": {"prompt": "", "width": 2912, "height": 2912},
         "wire": {"clip": ("clip", 0), "vae": ("vae", 0), "prompt": ("switch", 0)}},
        {"key": "guider", "type": "DGXMonarchBasicGuider", "pos": (3, 0),
         "wire": {"model": ("shift", 0), "conditioning": ("cond", 0)}},
        {"key": "sampler", "type": "KSamplerSelect", "pos": (3, 2),
         "widgets": {"sampler_name": "euler"}},
        {"key": "noise", "type": "RandomNoise", "pos": (3, 3),
         "widgets": {"noise_seed": 42}},
        {"key": "sigmas", "type": "ManualSigmas", "pos": (3, 4),
         "widgets": {"sigmas": P_H3_SIGMAS}},
        {"key": "sc", "type": "DGXMonarchSamplerCustom", "pos": (4, 1),
         "wire": {"noise": ("noise", 0), "guider": ("guider", 0),
                  "sampler": ("sampler", 0), "sigmas": ("sigmas", 0),
                  "latent_image": ("cond", 1)}},
        {"key": "dec", "type": "VAEDecode", "pos": (5, 1),
         "wire": {"samples": ("sc", 0), "vae": ("vae", 0)}},
        {"key": "save", "type": "SaveImage", "pos": (6, 1),
         "widgets": {"filename_prefix": "dgx_monarch_p_h3_image"},
         "wire": {"images": ("dec", 0)}},
    ]
    return {"title": "p-h3-image text to image", "nodes": nodes}


TEMPLATES["dgx-monarch-p-h3-image"] = _p_h3_image_template()


# MiniMax-H3-Image (MiniMax's own image model on the H3 DiT; ComfyUI 0.45.0,
# family minimax_h3_image, its own adapter). Both graphs follow ComfyUI's own
# templates (Comfy-Org/workflow_templates 0.11.105, image_minimax_h3_image_t2i
# and image_minimax_h3_image_edit): the INT8 ConvRot DiT and text encoder, the
# FP16 VAE, KSampler at 6 steps, CFG 1, euler and simple, a zeroed negative,
# the edit's two Resize Image/Mask nodes and Get Image Size, and the prompt
# expander chain as ComfyUI wires it: Replace Text puts the request into a
# task prompt, Generate Text runs the W4A8 expander,
# Extract Text reads the caption out, and an If/Else switch
# picks the caption or the request. Nine things differ, each on purpose.
# Both graphs render at about 4 MP, this project's choice (H3I_CANVAS):
# ComfyUI's templates did so in 0.11.105, which ComfyUI 0.45.0 pins, and take
# 16 MP in 0.11.145, which ComfyUI 0.50.0 pins.
# Generate Text runs with this project's settings (H3I_DECODING, H3I_GENERATE),
# where ComfyUI's templates reason at up to 8192 or 8196 tokens.
# The task prompt and system prompt boxes of the two shipped graphs hold this
# project's OWN texts (tools/expander_prompts/minimax_h3_image), written from
# public research on the model: the text ComfyUI's templates carry there is
# MiniMax's own, and this repository ships none of it. The testing graph
# keeps both boxes empty, so no sweep or identity row can run a sampled
# language model. The switch is off as shipped (H3I_EXPANDER_ON), where
# ComfyUI's two templates ship it on (text to image through its subgraph's
# enable_PE input, whose value wins over the inner node's stored false, the
# edit through a Boolean box). The caption is read by pattern and not as
# strict JSON: ComfyUI's Extract Text from JSON loses a caption that holds a
# raw double quote, and can take an inner object or a cut caption for the
# answer, and the texts here ask for drawn words copied exactly. An answer
# with no caption falls back to the request: Trim Text and Compare Text test
# the caption against the empty text, and an If/Else picks the request when
# it is empty,
# where ComfyUI's graph would render from nothing. An empty request skips the
# expander by the same pattern, keyed on the request, so it starts no
# language-model run. A graph that turns the expander
# on with an empty task prompt refuses (nodes/expander_prompt.py). The text
# to image canvas
# sits on the conditioning node as two numbers, where upstream wires a
# Resolution Selector: the loader's price, the sweep and App Mode read
# numbers, and a wired side reads as none. And Preview as Text sits beside
# the text path, not on it, as in the p-h3-image graph.
H3I_DIT = "minimax_h3_image_pruned_int8_convrot.safetensors"
H3I_ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
H3I_VAE = "minimax_h3_image_vae_fp16.safetensors"
H3I_EXPANDER = "qwen3.5_9b_w4a8_gptq.safetensors"
# The sigma grid every published DiT carries in its config metadata
# (transformer.pdd_sigmas), written out in full so Manual Sigmas parses the
# same float32 values; tests/test_minimax_h3_image_templates.py holds it to
# the header fixture.
H3I_GRID = ("1.0, 0.9675236940383911, 0.8875485062599182, 0.75, "
            "0.5327739119529724, 0.23200887441635132, 0.0")
# The demo requests are this project's own short sentences. The edit's is
# written for the demo picture the pack draws under reference.png
# (tools/gen_demo_inputs.py: a clay vase with a cream band on a studio
# backdrop); the conditioning node presents pictures as Picture 1, Picture 2.
H3I_REQUEST = ("A small mountain weather station at first light, frost on the grass "
               "and snow-covered peaks behind it, photographed with a 35mm lens.")
H3I_EDIT_REQUEST = (
    "Turn the clay vase in <Picture 1> into a glossy cobalt blue ceramic vase with "
    "a thin gold band, and keep its shape, the plain studio backdrop and the "
    "framing as they are.")
# The marker Replace Text fills with the request, as ComfyUI's templates
# write it. It sits in Replace Text's own find box, which ComfyUI does not
# mark for the browser's dynamic prompt pass.
H3I_MARKER = "{input text}"
# The expander's texts, this project's own: one system prompt for both graphs
# and a task prompt each. They are tracked files, read here byte for byte and
# written into the Text (Multiline) boxes by the JSON encoder, so a box holds
# exactly its file (tests/test_minimax_h3_image_templates.py). Each task
# prompt holds the marker once; the system prompt holds none.
H3I_PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "expander_prompts", "minimax_h3_image")
H3I_PROMPT_FILES = {"system": "system_prompt.txt", "t2i": "t2i_task_prompt.txt",
                    "edit": "edit_task_prompt.txt"}


def _h3i_prompt(which: str) -> str:
    with open(os.path.join(H3I_PROMPT_DIR, H3I_PROMPT_FILES[which]),
              encoding="utf-8", newline="") as handle:
        return handle.read()


# Whether the two shipped graphs send the expander's caption to the model.
# This is the one value to change to ship the expander on: the outer switch,
# both Notes and the template test read it. The testing graph stays off.
H3I_EXPANDER_ON = False
# The titles that tell the three If/Else switches apart for a reader.
H3I_SWITCH_TITLE = "If/Else Switch (expander on or off)"
H3I_FALLBACK_TITLE = "If/Else Switch (empty caption: send the request)"
H3I_SKIP_TITLE = "If/Else Switch (empty request: skip the expander)"
# The pattern Extract Text reads the caption by, with dotall on and group 2
# taken. The group runs from the opening quote of the expanded_caption value
# to the quote that closes the answer: the first quote that a closing brace
# follows with no later quote-then-brace in the answer. So a raw double quote
# inside the caption, or a JSON object copied into it, cannot end it early or
# be taken for the answer. Between that quote and the brace the pattern lets
# more keys stand, each a JSON string with a string, a number, true, false
# or null as its value, so a second key after the caption stays out of it.
# The answer's own key is not taken as such a key: an answer that writes it
# twice is read as one caption, and a run of starts of the key cannot make
# the search slow. Group 1 is a backslash
# before the opening quote: some answers escape the quotes around the value,
# and then the closing quote is escaped too and stays out of the caption. An
# empty value or an answer cut short gives no match, and the empty-caption
# fallback sends the request. The widget canary holds a table of answers and
# runs it through ComfyUI's own nodes; tests/test_minimax_h3_image_templates.py
# runs the same table through stand-ins.
# The pattern backtracks. An ordinary answer takes under a millisecond. The
# slowest shape found, a long run of keys with no closing brace, takes about
# 40 ms at 6,000 characters, which is longer than any answer 1024 tokens
# have given.
H3I_CAPTION_PATTERN = (
    r'"expanded_caption\\?"\s*:\s*(\\)?"(.*?)(?(1)\\"\s*"?|")\s*'
    r'(?:,\s*(?!"expanded_caption\\?")"(?:[^"\\]|\\.)*"\s*:\s*'
    r'(?:"(?:[^"\\]|\\.)*"|-?[0-9][0-9.]*(?:[eE][+-]?[0-9]+)?|true|false|null)\s*)*'
    r'\}(?!.*"\s*\})')
# The one decode pass: a backslash before a double quote, a backslash or a
# slash becomes that mark. One pass with a backreference, so an escaped
# backslash before a quote cannot be read twice. Other escapes stay as
# typed: an escaped line break or tab (the texts ask for one line), a \u
# escape, and a raw backslash in a path the request asked to have drawn.
H3I_UNESCAPE = (r'\\(["\\/])', r'\1')
# Where MiniMax publishes its own prompts, which this project does not ship.
H3I_PROMPT_REPO = "MiniMaxAI/MiniMax-H3-Image-PE"
# How Generate Text runs, in one place. These are this project's settings for
# its own texts, not ComfyUI's template values (thinking on, max_length 8192
# or 8196, mtp auto, temperature 1.0, top_p 0.95). The node gives reasoning
# no budget of its own: it spends max_length, and a run cut off while it
# reasons returns no caption. So thinking is off and the texts ask for the
# answer at once. max_length 1024 leaves room for a long caption and
# bounds a run. mtp is off: at auto ComfyUI re-fits the draft tree from
# measured step time and the seeded draws follow the tree, so the text could
# change from run to run at a fixed seed (comfy/text_encoders/qwen35.py at
# 0.45.0, _generate_mtp); off, Generate Text decodes in its plain loop with
# one seeded generator. Temperature 0.7 and top_p 0.8 are the texts' author's
# choice, taken from Qwen's guidance for answers without reasoning. The other
# sampling widgets keep ComfyUI's values, in the option's order.
H3I_DECODING = {
    "sampling_mode": "on", "sampling_mode.temperature": 0.7, "sampling_mode.top_k": 20,
    "sampling_mode.top_p": 0.8, "sampling_mode.min_p": 0.0,
    "sampling_mode.repetition_penalty": 1.0, "sampling_mode.presence_penalty": 0.0,
    "sampling_mode.seed": 0}
H3I_GENERATE = {"max_length": 1024, "thinking": False, "use_default_template": True,
                "mtp": "off"}
# The median text stage of a first hardware probe of these texts and settings
# (2026-11-11, one seed a request), in whole seconds, for the two Notes.
H3I_PROBE_SECONDS = {"t2i": 7, "edit": 13}
H3I_SIZES = ("ComfyUI's template notes say the model works from about 4 MP to 20 MP "
             "and best near 16 MP: 4096x4096, 4736x3552, 5024x3360, 5472x3072 or "
             "6272x2688, sides swapped for portrait.")
H3I_CANVAS = ("4 MP is this project's choice: ComfyUI's template takes 4 MP in 0.45.0 "
              "and 16 MP in 0.50.0, so its times do not compare. ")


def _minimax_h3_image_record(*, edit: bool) -> str:
    """What docs/VALIDATION.md, under MiniMax-H3-Image, records of this graph."""
    shapes = ("edits with one and three pictures at 2048" if edit else
              "text to image at 1024, 2048 and 4096 square")
    return (
        "On 2026-11-11 on hardware, this graph's " + shapes + " on the INT8 ConvRot "
        "DiT matched stock ComfyUI bit for bit at one step: on uly2 against stock "
        "on a copy of the file without its attention pins, and in a world of one "
        "GPU against stock with them; on 2026-11-14 the release test rendered this "
        "graph on the pair at one step. docs/VALIDATION.md, under MiniMax-H3-Image, "
        "lists what is still NOT RUN, among it this graph's full 6-step render as "
        "shipped under auto and in a world of one GPU, and the picture stage with "
        "the expander on.")


def _minimax_h3_image_note(*, edit: bool) -> str:
    if edit:
        head = (
            "MiniMax-H3-Image edit of one picture, at about 4 MP in 6 steps, on the "
            "INT8 ConvRot DiT and text encoder and the FP16 VAE, the files ComfyUI's "
            "own template loads. Load your picture in Load Image. Two Resize "
            "Image/Mask nodes bring it to 4 MP, then to a multiple of 32, "
            "and Get Image Size hands that size to MiniMax H3 "
            "Image Conditioning, so the render keeps its shape. " + H3I_CANVAS + "The "
            "conditioning node shows the picture to the text encoder and, through "
            "the VAE, hands it to the DiT as a reference; call it <Picture 1> in the "
            "request. For more pictures, add a Load Image and the two resize nodes "
            "for each and wire them to image_2, image_3 and so on, and to the next "
            "image input of Generate Text if you turn the expander on; image_1 stays "
            "the picture to edit. " + H3I_SIZES + " A reference of this size adds "
            "about as many rows as the target, so an edit needs more Worker memory "
            "than text to image at the same size. ")
    else:
        head = (
            "MiniMax-H3-Image text to image at 2048x2048 (4 MP) in 6 steps, on the "
            "INT8 ConvRot DiT and text encoder and the FP16 VAE, the files ComfyUI's "
            "own template loads. " + H3I_CANVAS + "Set width and height on MiniMax H3 Image "
            "Conditioning in multiples of 32. " + H3I_SIZES + " ")
    upstream = (
        "ComfyUI's edit template ships its switch true, through a Boolean box, "
        if edit else
        "ComfyUI's text to image template ships its switch true, through its "
        "subgraph's enable_PE input, ") + "with MiniMax's texts in the two boxes. "
    chain = (
        "Replace Text puts the request into the task prompt where it says "
        + H3I_MARKER + ", Generate Text runs the expander model on the driver, with "
        "reasoning off, Extract Text reads the caption out "
        "of its answer, and the switch titled " + H3I_SWITCH_TITLE + " picks that "
        "caption or the request. ")
    cost = (
        "the driver loads the 7.3 GB expander beside the text encoder, and Generate "
        "Text may write up to " + str(H3I_GENERATE["max_length"]) + " tokens before the "
        "render starts, a wait of about "
        + str(H3I_PROBE_SECONDS["edit" if edit else "t2i"])
        + " seconds on a DGX Spark in a first probe")
    if H3I_EXPANDER_ON:
        expander = (
            "A prompt expander rewrites the request before the model sees it: "
            + chain + "As shipped that switch is true, so " + cost + ". Set it to "
            "false to send the request to the model as written. " + upstream)
        memory = "and the 7.3 GB expander, which the switch as shipped loads at the first render"
    else:
        expander = (
            "The request box goes to the model as written. A prompt expander is "
            "wired and off: " + chain + "As shipped that switch is false. " + upstream +
            "Set the switch to true to have the expander write the prompt: then "
            + cost + ". ")
        memory = ("and the 7.3 GB expander from the first render with the switch true "
                  "(as shipped, this graph never loads it)")
    return (
        head + expander +
        "The task prompt and system prompt boxes hold this project's own texts, "
        "written from public research on the model. They are not MiniMax's "
        "prompts, which MiniMax publishes in its Hugging Face repository "
        + H3I_PROMPT_REPO + " under its own licence; nothing of those is in this "
        "graph. You may replace either text with your own: keep " + H3I_MARKER +
        " in the task prompt where the request belongs, and have the answer hold "
        "the caption under the key expanded_caption. Extract Text reads the "
        "caption by pattern, not as strict JSON, so a double quote or a JSON "
        "object inside the caption does not lose it or cut it short; the texts "
        "ask the expander to copy drawn words exactly, and they expect this read. "
        "If the read holds no caption, the switch titled "
        + H3I_FALLBACK_TITLE + " sends the request as written instead. An empty "
        "request skips the expander: no language model runs for it. Preview as "
        "Text shows the text that is rendered "
        "either way. A DGX Monarch loader or sampler refuses a graph whose "
        "expander is on with an empty task prompt, or with one that lacks the "
        "marker (docs/TROUBLESHOOTING.md #" + str(EXPANDER_ENTRY) + "). With the "
        "switch true the prompt is text a language model sampled, at Generate "
        "Text's own seed and not the sampler's, so "
        "compare renders and check identity with the switch false. "
        "Sampling is KSampler at CFG 1 with euler and the simple scheduler, as in "
        "ComfyUI's template. At 6 steps that schedule lands within a thousandth of "
        "the sigma grid the checkpoint carries, and the output head picks its "
        "blocks by the nearest grid point, so keep 6 steps, euler and simple. Add "
        "no shift node: ModelSamplingMiniMaxH3 (DGX Monarch) refuses this family. "
        "auto asks for sequence-parallel (uly2) on a configured pair, and a world "
        "of one GPU runs stock ComfyUI's forward. Every published DiT of this "
        "family pins comfy-kitchen's INT8 attention on all 50 blocks: a world of "
        "one GPU keeps the pins, as stock does, uly2 drops them and runs exact "
        "attention, and the render record says which. The two kernels differ, so a "
        "render on the pair is not bit for bit the render on one GPU. cfg2 and dp2 "
        "refuse, because the DiT takes one sample a call, and a padded ring "
        "refuses. The driver holds the 27.1 GB text encoder and the 1.2 GB VAE, "
        + memory + "; each Worker holds "
        "the 21.0 GB DiT. " + GATE + " This graph samples with KSampler (DGX "
        "Monarch), so where the gate renders, each proof render is two KSampler steps, 1.0 to 0.75 to 0.0 "
        "on this schedule; they span head blocks the 6-step render takes one at a "
        "time, and every proof leg spans them alike. " + _minimax_h3_image_record(edit=edit) +
        " Needs ComfyUI 0.45.0 or newer on the driver and every Worker. "
        "Expects " + H3I_DIT + " in models/diffusion_models, " + H3I_ENCODER +
        " and " + H3I_EXPANDER + " in models/text_encoders (CLIP type minimax), "
        "and " + H3I_VAE + " in models/vae. " + DERIVED)


def _minimax_h3_image_template(*, edit: bool = False, grid: bool = False) -> dict:
    """One MiniMax-H3-Image graph: text to image, the edit, or the grid test.

    ``grid`` swaps KSampler for Sampler Custom on the checkpoint's own sigma
    grid; its note is set where it is registered. The expander chain is wired
    in all three. The two shipped graphs hold this project's texts in the task
    prompt and system prompt boxes and take their switch from H3I_EXPANDER_ON;
    the grid graph keeps both boxes empty and its switch false.
    """
    task = "" if grid else _h3i_prompt("edit" if edit else "t2i")
    system = "" if grid else _h3i_prompt("system")
    nodes = [
        {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
         "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
        {"key": "note", "type": "Note", "pos": (0, 1),
         "note": _minimax_h3_image_note(edit=edit)},
        {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
         "widgets": {"unet_name": H3I_DIT, "weight_dtype": "default"},
         "wire": {"mesh": ("init", 0)}},
        {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
         "widgets": {"clip_name": H3I_ENCODER, "type": "minimax", "device": "default"}},
        {"key": "expclip", "type": "CLIPLoader", "pos": (0, 3),
         "widgets": {"clip_name": H3I_EXPANDER, "type": "minimax", "device": "default"}},
        {"key": "vae", "type": "VAELoader", "pos": (0, 4),
         "widgets": {"vae_name": H3I_VAE}},
        # The three text boxes carry ComfyUI's titles for them, so a reader can
        # tell them apart.
        {"key": "request", "type": "PrimitiveStringMultiline", "pos": (1, 2),
         "title": "Text (user_prompt)",
         "widgets": {"value": H3I_EDIT_REQUEST if edit else H3I_REQUEST}},
        {"key": "task", "type": "PrimitiveStringMultiline", "pos": (1, 3),
         "title": "Text (task_prompt)", "widgets": {"value": task}},
        {"key": "system", "type": "PrimitiveStringMultiline", "pos": (1, 4),
         "title": "Text (system_prompt)", "widgets": {"value": system}},
        {"key": "splice", "type": "StringReplace", "pos": (2, 3),
         "widgets": {"string": "", "find": H3I_MARKER, "replace": ""},
         "wire": {"string": ("task", 0), "replace": ("request", 0)}},
    ]
    expand_wire = {"clip": ("expclip", 0), "system_prompt": ("system", 0),
                   "prompt": ("splice", 0)}
    cond_wire = {"clip": ("clip", 0), "vae": ("vae", 0), "prompt": ("switch", 0)}
    cond_widgets = {"prompt": "", "width": 2048, "height": 2048}
    if edit:
        nodes.extend([
            {"key": "image", "type": "LoadImage", "pos": (0, 5),
             "widgets": {"image": "reference.png", "upload": "image"}},
            # Upstream's two nodes, in upstream's order: area scaling to 4 MP
            # (H3I_CANVAS; upstream takes 16 since), then to a multiple of 32.
            # Each resize_type reveals one child widget (DYNAMIC_WIDGETS).
            {"key": "scale", "type": "ResizeImageMaskNode", "pos": (1, 5),
             "widgets": {"resize_type": "scale total pixels",
                         "resize_type.megapixels": 4.0, "scale_method": "area"},
             "wire": {"input": ("image", 0)}},
            {"key": "multiple", "type": "ResizeImageMaskNode", "pos": (2, 5),
             "widgets": {"resize_type": "scale to multiple",
                         "resize_type.multiple": 32, "scale_method": "area"},
             "wire": {"input": ("scale", 0)}},
            {"key": "size", "type": "GetImageSize", "pos": (3, 5),
             "wire": {"image": ("multiple", 0)}},
        ])
        # The wired sides hold 0, the node's own default, which ComfyUI never
        # reads behind a link.
        cond_widgets = {"prompt": "", "width": 0, "height": 0}
        cond_wire = {"clip": ("clip", 0), "vae": ("vae", 0),
                     "images.image_1": ("multiple", 0), "prompt": ("switch", 0),
                     "width": ("size", 0), "height": ("size", 1)}
        expand_wire = {"clip": ("expclip", 0), "images.image1": ("multiple", 0),
                       "system_prompt": ("system", 0), "prompt": ("splice", 0)}
    nodes.extend([
        # H3I_DECODING and H3I_GENERATE hold this project's settings for the
        # expander: reasoning off, a short max_length, mtp off.
        {"key": "expand", "type": "TextGenerateV2", "pos": (3, 3),
         "widgets": {"prompt": "", **H3I_DECODING, **H3I_GENERATE},
         "wire": expand_wire},
        # Reading the caption. The answer is meant as one JSON object, and a
        # strict JSON read is wrong in three shapes the texts invite by asking
        # for drawn words copied exactly: a raw double quote inside the caption
        # makes the answer invalid; a copied object that itself holds the
        # answer key is the first object that parses, so its value is taken;
        # and a raw quote followed by a closing brace ends the caption early.
        # So Extract Text reads the caption by pattern (H3I_CAPTION_PATTERN):
        # the outermost wrapper, whatever the caption holds. Replace Text
        # (Regex) then turns a backslash before a double quote, a backslash or
        # a slash into that mark, which is what a JSON read would do for the
        # escapes a model writes (H3I_UNESCAPE). One read and no branch.
        {"key": "read", "type": "RegexExtract", "pos": (4, 3),
         "widgets": {"string": "", "regex_pattern": H3I_CAPTION_PATTERN, "mode": "First Group",
                     "case_insensitive": False, "multiline": False, "dotall": True,
                     "group_index": 2},
         "wire": {"string": ("expand", 0)}},
        {"key": "marks", "type": "RegexReplace", "pos": (1, 6),
         "widgets": {"string": "", "regex_pattern": H3I_UNESCAPE[0], "replace": H3I_UNESCAPE[1],
                     "case_insensitive": False, "multiline": False, "dotall": False,
                     "count": 0},
         "wire": {"string": ("read", 0)}},
        # The empty-caption fallback. When the read holds no caption (an
        # answer cut short, plain prose, an empty value), ComfyUI's own graph
        # would render from nothing. Compare Text tests the trimmed caption
        # against the empty text and drives an If/Else, which hands on the
        # request when the caption is empty and the caption as read
        # otherwise. Its switch input is not lazy, so ComfyUI runs the
        # expander for it whichever way it goes.
        {"key": "trim", "type": "StringTrim", "pos": (2, 4),
         "widgets": {"string": "", "mode": "Both"},
         "wire": {"string": ("marks", 0)}},
        {"key": "compare", "type": "StringCompare", "pos": (3, 4),
         "widgets": {"string_a": "", "string_b": "", "mode": "Equal",
                     "case_sensitive": True},
         "wire": {"string_a": ("trim", 0)}},
        {"key": "fallback", "type": "ComfySwitchNode", "pos": (4, 4),
         "title": H3I_FALLBACK_TITLE, "widgets": {"switch": False},
         "wire": {"switch": ("compare", 0), "on_false": ("marks", 0),
                  "on_true": ("request", 0)}},
        # An empty request skips the expander. Compare Text tests the trimmed
        # request against the empty text and drives an If/Else whose on_true
        # is the request and whose on_false is everything above. The If/Else
        # is lazy (comfy_extras/nodes_logic.py: both branches are lazy inputs
        # and check_lazy_status asks for one), so with an empty request
        # ComfyUI never asks for Generate Text: no language-model run, and
        # nothing invented from an empty request.
        {"key": "req_trim", "type": "StringTrim", "pos": (1, 7),
         "widgets": {"string": "", "mode": "Both"},
         "wire": {"string": ("request", 0)}},
        {"key": "req_empty", "type": "StringCompare", "pos": (2, 7),
         "widgets": {"string_a": "", "string_b": "", "mode": "Equal",
                     "case_sensitive": True},
         "wire": {"string_a": ("req_trim", 0)}},
        {"key": "skip", "type": "ComfySwitchNode", "pos": (3, 7),
         "title": H3I_SKIP_TITLE, "widgets": {"switch": False},
         "wire": {"switch": ("req_empty", 0), "on_false": ("fallback", 0),
                  "on_true": ("request", 0)}},
        # The switch a reader sets. The grid graph stays off whatever ships.
        # With it false, the lazy switch asks for none of the nodes above.
        {"key": "switch", "type": "ComfySwitchNode", "pos": (2, 2),
         "title": H3I_SWITCH_TITLE,
         "widgets": {"switch": H3I_EXPANDER_ON and not grid},
         "wire": {"on_false": ("request", 0), "on_true": ("skip", 0)}},
        # Beside the text path, never on it: an any-typed socket would hide
        # the text from Studio's prompt role (the p-h3-image graph says so too).
        # Preview as Text hands a string on unchanged, so the model gets the
        # same text either way.
        {"key": "preview", "type": "PreviewAny", "pos": (3, 2),
         "wire": {"source": ("switch", 0)}},
        {"key": "cond", "type": "MiniMaxH3ImageConditioning", "pos": (4, 2),
         "widgets": cond_widgets, "wire": cond_wire},
    ])
    if grid:
        nodes.extend([
            {"key": "guider", "type": "DGXMonarchBasicGuider", "pos": (5, 0),
             "wire": {"model": ("unet", 0), "conditioning": ("cond", 0)}},
            {"key": "sampler", "type": "KSamplerSelect", "pos": (5, 2),
             "widgets": {"sampler_name": "euler"}},
            {"key": "noise", "type": "RandomNoise", "pos": (5, 3),
             "widgets": {"noise_seed": 42}},
            {"key": "sigmas", "type": "ManualSigmas", "pos": (5, 4),
             "widgets": {"sigmas": H3I_GRID}},
            {"key": "sc", "type": "DGXMonarchSamplerCustom", "pos": (6, 1),
             "wire": {"noise": ("noise", 0), "guider": ("guider", 0),
                      "sampler": ("sampler", 0), "sigmas": ("sigmas", 0),
                      "latent_image": ("cond", 1)}},
        ])
        sampled = "sc"
    else:
        nodes.extend([
            # Zero Out on the positive, as upstream; CFG 1 never evaluates it.
            {"key": "neg", "type": "ConditioningZeroOut", "pos": (5, 2),
             "wire": {"conditioning": ("cond", 0)}},
            {"key": "ks", "type": "DGXMonarchKSampler", "pos": (5, 1),
             "widgets": {"seed": 42, "steps": 6, "cfg": 1.0, "sampler_name": "euler",
                         "scheduler": "simple", "denoise": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("cond", 0),
                      "negative": ("neg", 0), "latent_image": ("cond", 1)}},
        ])
        sampled = "ks"
    prefix = "dgx_monarch_minimax_h3_image" + ("_edit" if edit else "")
    nodes.extend([
        {"key": "dec", "type": "VAEDecode", "pos": (7, 1),
         "wire": {"samples": (sampled, 0), "vae": ("vae", 0)}},
        {"key": "save", "type": "SaveImage", "pos": (8, 1),
         "widgets": {"filename_prefix": prefix},
         "wire": {"images": ("dec", 0)}},
    ])
    title = "MiniMax-H3-Image " + ("image editing" if edit else "text to image")
    return {"title": title, "nodes": nodes}


TEMPLATES["dgx-monarch-minimax-h3-image-t2i"] = _minimax_h3_image_template()
TEMPLATES["dgx-monarch-minimax-h3-image-edit"] = _minimax_h3_image_template(edit=True)


# Ideogram 4.6 dev (ComfyUI 0.48.0, family ideogram4 with reference pictures).
# One model and one pass a step: no unconditional file and no CFG, unlike
# Ideogram 4. The settings are the vendor's only preset, V4_6_TURBO_12, which
# ComfyUI's two templates also carry: 12 steps, euler, mu 1.25, std 2.25 and
# alpha 0.25 (Ideogram 4 Scheduler's own defaults are Ideogram 4's). Magic
# Prompt has the vendor's sampling values and ComfyUI's max_length, and its
# LoRA sits only on the text model that writes: the caption is encoded without
# it. Three things differ from ComfyUI's templates, each on purpose. The files
# are BF16, because the published INT8 file pins ComfyUI's approximate INT8
# attention on 27 of its 34 layers and two Sparks cannot repeat that. The size
# is two numbers, which Studio and App Mode can show, in place of a Resolution
# Selector. And Preview as Text sits beside the text path, not on it, as in the
# p-h3-image graph. The prompts are this project's own.
IG46_DIT = "ideogram_4.6_bf16.safetensors"
IG46_ENCODER = "qwen3vl_8b_fp8_scaled.safetensors"
IG46_LORA = "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
IG46_VAE = "flux2-vae.safetensors"
IG46_SIZE = (1664, 2496)
IG46_SCHEDULE = {"steps": 12, "mu": 1.25, "std": 2.25, "alpha": 0.25}
IG46_MAGIC = {"prompt": "", "seed": 42, "max_length": 8192, "temperature": 0.7, "top_k": 20,
              "top_p": 0.8}
IG46_SNAPBACK = {"change_threshold": 15.0, "blur": 8.0, "feather": 60.0, "shade_match": True}
IG46_SWITCH_TITLE = "If/Else Switch (magic prompt on or off)"
# Written as the vendor and ComfyUI advise: the printed words in quotes with
# their places, two huge words over one short line, and colours as hex codes.
IG46_REQUEST = (
    "Travel poster for a mountain railway. A pine green electric locomotive with two cream "
    "carriages crosses a tall stone viaduct from left to right, seen from slightly below, with "
    "dark forest in the valley and snow-covered peaks behind it in low evening sun. The sky "
    "fills the upper third and holds nothing but the headline. Across the top, two huge words "
    'in bold condensed cream capitals: "SLOW TRAIN". Directly beneath them, one small line in '
    'the same cream: "Over the pass in nine hours, and worth every one". Along the bottom edge '
    'runs a thin cream band with small pine green capitals: "DAILY FROM PLATFORM 4". Flat '
    "screen-print shapes with crisp edges and a fine paper grain. Pine green #1F3D36, cream "
    "#F3EAD7, warm orange #E07A3F, dusk blue #5B7C99.")
# One change, what must stay, and the picture named by its place, as the
# vendor's guide asks. The demo picture is the clay vase of reference.png.
IG46_EDIT_REQUEST = (
    "Change the clay vase in image 1 to glossy cobalt blue ceramic with a thin gold band around "
    "its widest part. Keep its shape, the plain studio backdrop, the light and the framing the "
    "same.")


def _ideogram46_note(*, edit: bool) -> str:
    if edit:
        head = (
            "Ideogram 4.6 dev edit of one picture at the picture's own size, 12 steps without "
            "CFG. Load your picture in Load Image and describe the change in the request box, not "
            "the whole picture: one change a run, what must stay, colours and materials by name, "
            "and printed words in quotes. Use the result as the next picture to go on. Resize "
            "Image/Mask stretches the sides to multiples of 32, Set Reference Multi Latent hands "
            "the picture to the model, and Ideogram 4.6 Snapback puts back every pixel the edit "
            "did not change. An edit that changes the whole picture only a little can be partly "
            "undone by Snapback; then wire VAE Decode to Save Image. For more pictures, add a "
            "Load Image and a Resize Image/Mask for each and wire them to the next image input of "
            "Magic Prompt and of Set Reference Multi Latent, in the same order; Snapback takes "
            "only the picture you edit. Call them image 1, image 2 and so on in the request. Keep "
            "the VAE wired to Set Reference Multi Latent: without it the pictures are ignored and "
            "nothing says so. The model takes at most 4096x4096 pixels and 20480 reference tokens, "
            "which is 20 pictures of 1024x1024, so scale a large photo down first. ")
    else:
        head = (
            f"Ideogram 4.6 dev text to image at {IG46_SIZE[0]}x{IG46_SIZE[1]} (4 MP), 12 steps "
            "without CFG. The two Int nodes titled Width and Height set the size for the latent, "
            "the scheduler and Magic Prompt in one place, so a new size also writes a new caption. "
            "Keep to multiples of 16, each side at least 256, at most 4096x4096 pixels in all and "
            "no longer than 6 to 1. Write the words you want printed in quotes and say where they "
            "sit, and give colours as hex codes; two to four huge words over one short line is "
            "what this model does best. ")
    return (
        head +
        "Ideogram 4.6 Magic Prompt rewrites the request on the driver into the JSON caption the "
        "model was trained on, with a LoRA on the text model; Preview as Text shows it. The "
        "switch titled " + IG46_SWITCH_TITLE + " set to false sends the request box as it is: "
        "do that for a JSON caption of your own or for wording that must not change. The caption "
        "is encoded by the text model without the LoRA. On a DGX Spark a new text to image request "
        "takes Magic Prompt about a minute and an edit about 20 seconds. Its seed is fixed, so a "
        "new picture seed keeps the caption and skips that. The sampler settings are the vendor's "
        "only preset: euler and Ideogram 4 Scheduler at mu 1.25, std 2.25 and alpha 0.25. Its own "
        "defaults are for Ideogram 4, and so is a second, unconditional file: 4.6 runs one model "
        "through Basic Guider (DGX Monarch). auto takes uly2 on a configured pair and one GPU on "
        "one box; cfg2 has nothing to split here. " + GATE + " The BF16 file is the default: the "
        "published INT8 file, ideogram_4.6_int8_convrot.safetensors, pins ComfyUI's approximate "
        "INT8 attention on 27 of 34 layers. One GPU keeps those pins and two drop them, so with "
        "that file the pair gives a slightly different picture. The weights are gated and under "
        "the Ideogram 4.6 Non-Commercial licence, which allows commercial use only below "
        "US$1M of total annual revenue: accept it at ideogram-ai/Ideogram-4.6-dev-Comfy first. "
        "Needs ComfyUI 0.48.0 or newer on the driver and every Worker. Expects " + IG46_DIT +
        " in models/diffusion_models, " + IG46_LORA + " in models/loras, " + IG46_ENCODER +
        " from Comfy-Org/Qwen3-VL in models/text_encoders and " + IG46_VAE +
        " from Comfy-Org/flux2-dev in models/vae. " + DERIVED)


def _ideogram46_template(*, edit: bool = False) -> dict:
    """One Ideogram 4.6 graph: text to image, or the edit of a picture."""
    nodes = [
        {"key": "init", "type": "DGXMonarchInit", "pos": (0, 0),
         "widgets": {"topology": "auto", "mode": "auto", "auto_gate": "first_use"}},
        {"key": "note", "type": "Note", "pos": (0, 1), "note": _ideogram46_note(edit=edit)},
        {"key": "unet", "type": "DGXMonarchUNETLoader", "pos": (1, 0),
         "widgets": {"unet_name": IG46_DIT, "weight_dtype": "default"},
         "wire": {"mesh": ("init", 0)}},
        {"key": "clip", "type": "CLIPLoader", "pos": (0, 2),
         "widgets": {"clip_name": IG46_ENCODER, "type": "ideogram4", "device": "default"}},
        {"key": "vae", "type": "VAELoader", "pos": (0, 4), "widgets": {"vae_name": IG46_VAE}},
        {"key": "writer", "type": "LoadLoraTextEncoder", "pos": (0, 3),
         "widgets": {"loras": 1, "loras.0.lora_name": IG46_LORA, "loras.0.strength": 1.0,
                     "loras.0.enabled": True},
         "wire": {"clip": ("clip", 0)}},
        {"key": "request", "type": "PrimitiveStringMultiline", "pos": (1, 2),
         "widgets": {"value": IG46_EDIT_REQUEST if edit else IG46_REQUEST}},
    ]
    magic = {"clip": ("writer", 0), "prompt": ("request", 0)}
    if edit:
        # ComfyUI's edit template: the picture on the 32 pixel grid is the
        # reference and sets the size; Magic Prompt and Snapback take it as loaded.
        nodes.extend([
            {"key": "image", "type": "LoadImage", "pos": (0, 5),
             "widgets": {"image": "reference.png", "upload": "image"}},
            {"key": "grid", "type": "ResizeImageMaskNode", "pos": (1, 5),
             "widgets": {"resize_type": "stretch to multiple", "resize_type.multiple": 32,
                         "scale_method": "lanczos"},
             "wire": {"input": ("image", 0)}},
            {"key": "size", "type": "GetImageSize", "pos": (2, 5), "wire": {"image": ("grid", 0)}},
        ])
        width, height = ("size", 0), ("size", 1)
    else:
        nodes.extend([
            {"key": "width", "type": "PrimitiveInt", "pos": (0, 5), "title": "Width",
             "idle_seed": True, "widgets": {"value": IG46_SIZE[0]}},
            {"key": "height", "type": "PrimitiveInt", "pos": (1, 5), "title": "Height",
             "idle_seed": True, "widgets": {"value": IG46_SIZE[1]}},
        ])
        width, height = ("width", 0), ("height", 0)
    magic.update(width=width, height=height)
    if edit:
        magic["images.image1"] = ("image", 0)
    nodes.extend([
        {"key": "magic", "type": "Ideogram46MagicPrompt", "pos": (1, 3), "idle_seed": True,
         "widgets": IG46_MAGIC, "wire": magic},
        {"key": "switch", "type": "ComfySwitchNode", "pos": (2, 2), "title": IG46_SWITCH_TITLE,
         "widgets": {"switch": True}, "wire": {"on_false": ("request", 0), "on_true": ("magic", 0)}},
        # Beside the text path, not on it: an any-typed socket would hide the
        # text from Studio's prompt role.
        {"key": "preview", "type": "PreviewAny", "pos": (2, 3), "wire": {"source": ("switch", 0)}},
        {"key": "pos", "type": "CLIPTextEncode", "pos": (3, 2), "widgets": {"text": ""},
         "wire": {"clip": ("clip", 0), "text": ("switch", 0)}},
    ])
    if edit:
        nodes.append(
            {"key": "refs", "type": "ReferenceMultiLatent", "pos": (3, 3),
             "widgets": {"resolution": "keep resolution"},
             "wire": {"positive": ("pos", 0), "vae": ("vae", 0), "images.image0": ("grid", 0)}})
        cond, latent = ("refs", 0), ("refs", 2)
    else:
        nodes.append(
            {"key": "latent", "type": "EmptyFlux2LatentImage", "pos": (3, 3),
             "widgets": {"width": IG46_SIZE[0], "height": IG46_SIZE[1], "batch_size": 1},
             "wire": {"width": width, "height": height}})
        cond, latent = ("pos", 0), ("latent", 0)
    nodes.extend([
        {"key": "guider", "type": "DGXMonarchBasicGuider", "pos": (4, 0),
         "wire": {"model": ("unet", 0), "conditioning": cond}},
        {"key": "sampler", "type": "KSamplerSelect", "pos": (4, 2),
         "widgets": {"sampler_name": "euler"}},
        {"key": "noise", "type": "RandomNoise", "pos": (4, 3), "widgets": {"noise_seed": 42}},
        {"key": "sched", "type": "Ideogram4Scheduler", "pos": (4, 4),
         "widgets": {**IG46_SCHEDULE, "width": IG46_SIZE[0], "height": IG46_SIZE[1]},
         "wire": {"width": width, "height": height}},
        {"key": "sc", "type": "DGXMonarchSamplerCustom", "pos": (5, 1),
         "wire": {"noise": ("noise", 0), "guider": ("guider", 0), "sampler": ("sampler", 0),
                  "sigmas": ("sched", 0), "latent_image": latent}},
        {"key": "dec", "type": "VAEDecode", "pos": (6, 1),
         "wire": {"samples": ("sc", 0), "vae": ("vae", 0)}},
    ])
    picture = ("dec", 0)
    if edit:
        nodes.append(
            {"key": "snapback", "type": "Ideogram46Snapback", "pos": (6, 2),
             "widgets": IG46_SNAPBACK, "wire": {"image": ("dec", 0), "reference": ("image", 0)}})
        picture = ("snapback", 0)
    nodes.append(
        {"key": "save", "type": "SaveImage", "pos": (7, 1),
         "widgets": {"filename_prefix": "dgx_monarch_ideogram46" + ("_edit" if edit else "")},
         "wire": {"images": picture}})
    return {"title": "Ideogram 4.6 " + ("image editing" if edit else "text to image"), "nodes": nodes}


TEMPLATES["dgx-monarch-ideogram46-t2i"] = _ideogram46_template()
TEMPLATES["dgx-monarch-ideogram46-edit"] = _ideogram46_template(edit=True)


# dual-spark-split shares FLUX_STACK, whose latent is 1024. Override it here to
# 1536 so the split has enough tokens to be worth splitting.
TEMPLATES["dgx-monarch-dual-spark-split"]["nodes"] = [
    ({**n, "widgets": {"width": 1536, "height": 1536}}
     if n["key"] == "latent" else n)
    for n in TEMPLATES["dgx-monarch-dual-spark-split"]["nodes"]]


def _minimax_mp4_spec() -> dict:
    """Reuse the MiniMax recipe, changing only the native export tail."""
    nodes = []
    for node in TEMPLATES["dgx-monarch-minimax-h3-t2va"]["nodes"]:
        if node["key"] in {"simg", "saud"}:
            continue
        out = dict(node)
        if node["key"] == "note":
            out["note"] = node["note"].removesuffix(H3_SEPARATE_OUTPUTS) + (
                " Saves one MP4 with H.264 video and AAC audio through ComfyUI's "
                "Create Video and Save Video. Export stays at the model's 24 fps; "
                "changing it changes video timing without retiming the soundtrack. "
                "Use the separate-output MiniMax H3 template for PNG frames and FLAC audio."
            )
        nodes.append(out)
    nodes.extend([
        {"key": "video", "type": "CreateVideo", "pos": (5, 1),
         "widgets": {"fps": 24.0, "bit_depth": 8, "color_space": "sRGB", "codec": "none"},
         "wire": {"images": ("vdec", 0), "audio": ("adec", 0)}},
        {"key": "save", "type": "SaveVideo", "pos": (6, 1),
         "widgets": {"filename_prefix": "video/dgx_monarch_minimax_h3",
                     "format": "mp4", "codec": "h264"},
         "wire": {"video": ("video", 0)}},
    ])
    return {"title": "MiniMax H3 text to video, one MP4 with sound",
            "graph_id": "minimax-h3-mp4-with-sound", "nodes": nodes}


TEMPLATES["dgx-monarch-minimax-h3-mp4"] = _minimax_mp4_spec()


def _wan_animate2_quality_spec() -> dict:
    """The unaccelerated upstream Base recipe, not the Comfy fast-LoRA graph."""
    nodes = []
    for node in TEMPLATES["dgx-monarch-wan-animate2"]["nodes"]:
        if node["key"] in {"lora", "release"}:
            continue
        out = dict(node)
        if "widgets" in node:
            out["widgets"] = dict(node["widgets"])
        if "wire" in node:
            out["wire"] = dict(node["wire"])
        if node["key"] == "note":
            out["note"] = (
                "Wan-Animate 2 Base quality motion transfer: one 81-frame chunk, "
                "with a portrait 480x832 Upscale Image node by default. For a "
                "landscape canvas set that node to 832x480 and use landscape source "
                "media. This "
                "is the unaccelerated upstream Base configuration, not the separate "
                "six-step Comfy LightX2V workflow: no LoRA, Euler/simple, 20 steps, CFG "
                "1.0, and the serialized DGX SD3 shift 5.0. Upstream's "
                "sample_guide_scale 0 disables CFG and keeps the conditional "
                "prediction, while Comfy CFG 0 selects the unconditional one, so CFG 1 "
                "is the matching conditional-only value. The raw driving video, "
                "resized to this canvas by Upscale Image, and the reference image "
                "reach "
                "native Animate2 conditioning with both CLIP Vision encodes and "
                "separate appearance and pose prompts. A clip of another shape is "
                "cropped from the centre. The export uses the loaded "
                "driving video's FPS, so playback speed matches. For a longer clip, "
                "copy WanAnimate2ToVideo, the KSampler, Trim Video Latent and VAE "
                "Decode with their links, wire this chunk's decoded frames to the "
                "copy's continue_motion and this chunk's video_frame_offset output "
                "to the copy's input, take the doubled first frame off the copy's "
                "frames with Get Image from Batch (batch_index 1, length 4096), and "
                "join the parts with Batch Images before the one Create Video. "
                "Native MODEL "
                "cache and patch nodes cannot take DGXM_MODEL, so cache stays off. See "
                "docs/MODELS.md for the measured Base and Distilled BF16 recipes and the "
                "accelerated INT8+LightX2V six-step recipe. Unlisted settings, broader "
                "continuation, cache, first-use LoRA, slab/low-RSS, FSDP, ring, and "
                "background replacement have no passing reference comparison. This template ships slab "
                "and low-RSS off. " + NO_FIRST_USE_GATE + " Expects "
                "wan_animate_2_bf16.safetensors in models/diffusion_models, "
                "umt5_xxl_fp8_e4m3fn_scaled.safetensors in models/text_encoders, "
                "clip_vision_h.safetensors in models/clip_vision, and "
                "Wan2_1_VAE_bf16.safetensors in models/vae. " + DERIVED
            )
        elif node["key"] == "shift":
            out["wire"] = {"model": ("unet", 0)}
        elif node["key"] == "unet":
            out["widgets"]["unet_name"] = "wan_animate_2_bf16.safetensors"
        elif node["key"] == "ks":
            out["widgets"].update({"steps": 20, "cfg": 1.0,
                                   "sampler_name": "euler", "scheduler": "simple"})
        elif node["key"] == "save":
            out["widgets"]["filename_prefix"] = "dgx_monarch_wan_animate2_base_quality"
        if node["key"] == "dec":
            out["wire"]["samples"] = ("trim", 0)
        nodes.append(out)
    return {"title": "Wan-Animate 2 Base quality motion transfer", "nodes": nodes}


TEMPLATES["dgx-monarch-wan-animate2-base-quality"] = _wan_animate2_quality_spec()


def _wan_animate2_memory_saver_spec() -> dict:
    """The explicit BF16 fallback that releases actors before VAE decode."""
    nodes = []
    for node in TEMPLATES["dgx-monarch-wan-animate2"]["nodes"]:
        out = dict(node)
        if "widgets" in node:
            out["widgets"] = dict(node["widgets"])
        if "wire" in node:
            out["wire"] = dict(node["wire"])
        if node["key"] == "note":
            out["note"] = (
                "Wan-Animate 2 memory-saving motion transfer: one 81-frame chunk at "
                "portrait 480x832 by default. This accelerated BF16+LightX2V recipe "
                "uses LCM, six steps, CFG 1.0, and the serialized DGX SD3 shift 5.0. It "
                "releases the client-owned actors after sampling and before VAE decode, "
                "which frees the DiT and LoRA memory and keeps the persistent Worker "
                "services and the driver VAE. Every later render reloads the model, so "
                "use this template only when lower memory use matters more than warm "
                "successive renders. A failed reset blocks decode. At cfg 1.0 "
                "ComfyUI does not evaluate the negative prompt, so its text changes "
                "nothing. The reference "
                "prompt, pose prompt, both CLIP Vision encodes, driving-video FPS and "
                "native Animate2 conditioning match the standard template. Native "
                "MODEL cache and patch nodes cannot take DGXM_MODEL, so cache stays "
                "off. Slab and low-RSS are off. "
                + NO_FIRST_USE_GATE + " Expects "
                "wan_animate_2_bf16.safetensors in models/diffusion_models, "
                "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors in "
                "models/loras, umt5_xxl_fp8_e4m3fn_scaled.safetensors in "
                "models/text_encoders, clip_vision_h.safetensors in models/clip_vision, "
                "and Wan2_1_VAE_bf16.safetensors in models/vae. " + DERIVED
            )
        elif node["key"] == "unet":
            out["widgets"]["unet_name"] = "wan_animate_2_bf16.safetensors"
        elif node["key"] == "dec":
            out["pos"] = (7, 2)
            out["wire"] = {"samples": ("release", 1), "vae": ("vae", 0)}
        elif node["key"] == "video":
            out["pos"] = (8, 2)
        elif node["key"] == "save":
            out["pos"] = (9, 2)
            out["widgets"]["filename_prefix"] = (
                "video/dgx_monarch_wan_animate2_memory_saver"
            )
        nodes.append(out)
        if node["key"] == "trim":
            nodes.append({
                "key": "release", "type": "DGXMonarchClearVRAM", "pos": (6, 2),
                "widgets": {"level": "recycle", "include_driver": False},
                "wire": {"mesh": ("init", 0), "samples": ("trim", 0)},
            })
    return {"title": "Wan-Animate 2 memory-saving motion transfer", "nodes": nodes}


TEMPLATES["dgx-monarch-wan-animate2-memory-saver"] = _wan_animate2_memory_saver_spec()


def _wan_animate2_bf16_warm_spec() -> dict:
    """Warm BF16+LightX2V render that clears unused allocator buffers."""
    nodes = []
    for node in TEMPLATES["dgx-monarch-wan-animate2"]["nodes"]:
        out = dict(node)
        if "widgets" in node:
            out["widgets"] = dict(node["widgets"])
        if "wire" in node:
            out["wire"] = dict(node["wire"])
        if node["key"] == "note":
            out["note"] = (
                "Wan-Animate 2 BF16 warm motion transfer: one 81-frame chunk at portrait "
                "480x832 by default. This accelerated BF16+LightX2V recipe uses LCM, six "
                "steps, CFG 1.0, and the serialized DGX SD3 shift 5.0. At cfg 1.0 "
                "ComfyUI does not evaluate the negative prompt, so its text changes "
                "nothing. Before native VAE "
                "decode, a soft cleanup clears unused worker allocator buffers and "
                "driver caches and keeps the actors and model weights resident for warm "
                "successive renders. The template uses ordinary weight and LoRA "
                "residency, with slab and low-RSS off. "
                + NO_FIRST_USE_GATE + " The standard INT8 template stays the default "
                "accelerated workflow. Native MODEL cache and patch nodes cannot take "
                "DGXM_MODEL, so cache stays off. Expects wan_animate_2_bf16.safetensors in "
                "models/diffusion_models, lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16"
                ".safetensors in models/loras, umt5_xxl_fp8_e4m3fn_scaled.safetensors in "
                "models/text_encoders, clip_vision_h.safetensors in models/clip_vision, and "
                "Wan2_1_VAE_bf16.safetensors in models/vae. " + DERIVED
            )
        elif node["key"] == "unet":
            out["widgets"]["unet_name"] = "wan_animate_2_bf16.safetensors"
        elif node["key"] == "dec":
            out["pos"] = (7, 2)
            out["wire"] = {"samples": ("soft_clear", 1), "vae": ("vae", 0)}
        elif node["key"] == "video":
            out["pos"] = (8, 2)
        elif node["key"] == "save":
            out["pos"] = (9, 2)
            out["widgets"]["filename_prefix"] = "video/dgx_monarch_wan_animate2_bf16_warm"
        nodes.append(out)
        if node["key"] == "trim":
            nodes.append({
                "key": "soft_clear", "type": "DGXMonarchClearVRAM", "pos": (6, 2),
                "widgets": {"level": "soft", "include_driver": True},
                "wire": {"mesh": ("init", 0), "samples": ("trim", 0)},
            })
    return {"title": "Wan-Animate 2 BF16 warm motion transfer", "nodes": nodes}


TEMPLATES["dgx-monarch-wan-animate2-bfloat16-warm"] = _wan_animate2_bf16_warm_spec()


# ComfyUI's own graphs for these families can have a text model rewrite the
# request before it is encoded, behind a switch (comfyui_workflow_templates
# 0.11.106). These graphs leave that prompt enhancer out and wire nothing in
# its place, and each note says so at its end, as the Ernie note does in its
# own words. tests/test_template_note_claims.py holds the list.
_ENHANCER = ("ComfyUI's own {family} graphs can have {node} rewrite the request before "
             "it is encoded; that prompt enhancer is not part of this graph, so write "
             "the full prompt yourself.")
ENHANCER_LEFT_OUT = {
    "dgx-monarch-krea2-t2i": _ENHANCER.format(family="Krea 2", node="Generate Text"),
    **{name: _ENHANCER.format(family="Qwen Image 2.1", node="Generate Text")
       for name in ("dgx-monarch-qwen-image21-t2i", "dgx-monarch-qwen-image21-edit-rgba",
                    "dgx-monarch-qwen-image21-edit-mask-rgba")},
    **{name: _ENHANCER.format(family="LTX 2.3", node="Generate LTX2 Prompt")
       for name in ("dgx-monarch-ltx-t2v", "dgx-monarch-ltx-i2v-av")},
    **{name: _ENHANCER.format(family="LTX 2.5", node="Generate LTX2 Prompt")
       for name in ("dgx-monarch-ltx25-i2v", "dgx-monarch-ltx25-flf2v",
                    "dgx-monarch-ltx25-i2v-guide")},
}
for _name, _sentence in ENHANCER_LEFT_OUT.items():
    _note_node = next(node for node in TEMPLATES[_name]["nodes"] if node["type"] == "Note")
    _note_node["note"] = _note_node["note"].rstrip() + " " + _sentence


# App Mode layouts. ComfyUI keeps a workflow's App Mode in extra.linearData:
# `inputs` lists [node id, widget name] pairs in display order, and `outputs`
# lists the ids of the nodes whose results the app view shows. In
# comfyui_frontend_package 1.57.4, workflowSchema.ts types the block, and the
# App Mode store (src/stores/appModeStore.ts, upgradeAndValidateInput) turns
# each pair into the graphId:nodeId:name identity it saves today, through the
# graph it has just built, so a pair works whatever root ID the browser gives
# the graph. Most of ComfyUI's own templates that carry a layout ship such
# pairs (comfyui_workflow_templates_json 0.1.123). Studio reads the same block
# (src/dgx_monarch/studio/workflows.py): it marks the inputs prominent in this
# order and opens its Inputs tab on them. extra.linearMode stays unset, so
# ComfyUI still opens each template as a graph, and its App Mode view shows
# the layout.
#
# Every shipped template lists, where it has them and in this order: the
# positive prompt, the negative prompt, the seed, the image size, steps, cfg,
# sampler and scheduler, the denoise or strength of an upscale, the input
# image, video or audio, the LoRA strength, and the model file. These roles
# name that order. A graph that samples at CFG 1 lists no negative prompt,
# because the sampler drops that pass there; only a cfg_pp sampler keeps it.
APP_MODE_ROLES = ("prompt", "negative", "seed", "size", "steps", "cfg", "sampler",
                  "strength", "media", "lora", "model")
# These nodes stay under All inputs: the Init settings, the skip layer node and
# the VAE, text encoder and CLIP Vision loaders, whose files each family sets.
APP_MODE_LEFT_OUT = frozenset({
    "DGXMonarchInit", "DGXMonarchSkipLayerGuidance", "VAELoader", "CLIPLoader",
    "DualCLIPLoader", "CLIPVisionLoader",
})


def _app_mode_extra(layout: dict, nodes: list[dict], key_to_id: dict[str, int]) -> dict:
    """The extra block for one layout, after checking each entry against the graph.

    An input must name a widget of its node that no wire feeds: a wired widget
    is a socket, so App Mode shows nothing for it and Studio refuses it. An
    output must name a save node.
    """
    by_key = {node["key"]: node for node in nodes}
    inputs: list[list] = []
    for entry in layout["inputs"]:
        key, _, widget = entry.partition(".")
        node = by_key.get(key)
        if node is None:
            raise KeyError(f"App Mode input {entry!r} names no node")
        if node["type"] in APP_MODE_LEFT_OUT:
            raise ValueError(f"App Mode input {entry!r}: {node['type']} stays under All inputs")
        if widget == CONTROL_WIDGET or widget not in _node_widget_names(
                node["type"], node.get("widgets") or {}):
            raise KeyError(f"App Mode input {entry!r}: {node['type']} has no widget {widget!r}")
        if widget in (node.get("wire") or {}):
            raise ValueError(f"App Mode input {entry!r} is wired, so it holds no value")
        if [key_to_id[key], widget] in inputs:
            raise ValueError(f"App Mode input {entry!r} is listed twice")
        inputs.append([key_to_id[key], widget])
    outputs = []
    for key in layout["outputs"]:
        node = by_key.get(key)
        if node is None or not node["type"].startswith("Save"):
            raise ValueError(f"App Mode output {key!r} is not a save node")
        outputs.append(key_to_id[key])
    if not inputs or not outputs:
        raise ValueError("an App Mode layout needs at least one input and one output")
    return {"linearData": {"inputs": inputs, "outputs": outputs}}


def _layout(*parts: dict, outputs: tuple[str, ...] = ("save",)) -> dict:
    """Join layout parts into one layout.

    Each part maps roles to "<node key>.<widget>" entries. The layout lists the
    roles in APP_MODE_ROLES order, and within a role the entries in part order,
    so the entries of a second sampler stage follow the first's. An unknown
    role raises.
    """
    roles: dict[str, list[str]] = {role: [] for role in APP_MODE_ROLES}
    for part in parts:
        for role, entries in part.items():
            roles[role].extend(entries)
    return {"inputs": [entry for role in APP_MODE_ROLES for entry in roles[role]],
            "outputs": list(outputs)}


def _stage(key: str, *, seed: str | None = "seed") -> dict:
    """One sampler node: its seed, then steps, cfg, sampler and scheduler.

    A stage that adds no noise of its own passes seed=None: its seed never
    reaches the render, so a field for it would change nothing.
    """
    return {"seed": (f"{key}.{seed}",) if seed else (), "steps": (f"{key}.steps",),
            "cfg": (f"{key}.cfg",), "sampler": (f"{key}.sampler_name", f"{key}.scheduler")}


_PROMPT = {"prompt": ("pos.text",)}
_NEGATIVE = {"negative": ("neg.text",)}
_LATENT = {"size": ("latent.width", "latent.height")}
_UNET = {"model": ("unet.unet_name",)}
_KS = _stage("ks")
_LORA = {"lora": ("lora.strength_model",)}
_IMAGE = {"media": ("image.image",)}
_REFERENCE = {"media": ("reference.image",)}
# The common graph. A Conditioning Zero Out negative has no text to edit and
# CFG 1 never reads one, so the second form lists no negative.
_T2I = (_PROMPT, _NEGATIVE, _LATENT, _KS, _UNET)
_T2I_ZERO = (_PROMPT, _LATENT, _KS, _UNET)
# Flux 1 and Flux 2 are guidance distilled: cfg stays at 1.0 and the Flux
# Guidance node sets prompt adherence, so the layout lists it after cfg.
_FLUX_GUIDANCE = {"cfg": ("guid.guidance",)}
# A custom sampler graph spreads one stage over four nodes. Manual Sigmas has
# no step count, so the LTX graphs list no steps.
_CUSTOM = {"seed": ("noise.noise_seed",), "cfg": ("guider.cfg",),
           "sampler": ("sampler.sampler_name",)}
# Basic Guider has no cfg, and Ideogram 4 Scheduler holds the step count.
_IG46 = {"seed": ("noise.noise_seed",), "steps": ("sched.steps",),
         "sampler": ("sampler.sampler_name",)}
# The Wan 2.2 and Bernini-R experts split one schedule over two stages, and
# only the high-noise stage adds noise. Both stages list their steps, cfg,
# sampler and scheduler, side by side, because the two must change together.
# The step where the first stage ends and the second begins stands beside the
# step counts: with new counts and the old split, the low-noise stage gets the
# wrong share of the steps, or none.
_EXPERTS = (_stage("ks_high", seed="noise_seed"), _stage("ks_low", seed=None),
            {"steps": ("ks_high.end_at_step", "ks_low.start_at_step")})
# The Wan 2.2 graphs write the last step as a number, which follows the count.
_LAST_STEP = {"steps": ("ks_low.end_at_step",)}
# A graph with frames and a soundtrack shows both files.
_AV_OUTPUTS = ("simg", "saud")
# The size appears twice in this graph, on the conditioning node and on the
# empty latent, and the two must agree, so both pairs are listed.
_MINIMAX_H3 = ({"prompt": ("cond.prompt",)},
               {"size": ("cond.width", "cond.height", "latent.width", "latent.height")},
               _KS, _UNET)
# The Kandinsky 5 encode node takes the prompt once per encoder.
_KANDINSKY5 = ({"prompt": ("pos.clip_l", "pos.qwen25_7b"),
                "negative": ("neg.clip_l", "neg.qwen25_7b")}, _LATENT, _KS, _UNET)
# These encode nodes hold the prompt, the negative and the size. The Qwen Image
# 2.1 and the Mage-Flow Turbo graphs sample at CFG 1.
_QWEN_IMAGE21 = ({"prompt": ("cond.prompt",), "size": ("cond.resolution",)}, _KS, _UNET)
_MAGE_FLOW_TURBO = ({"prompt": ("cond.prompt",),
                     "size": ("cond.width", "cond.height")}, _KS, _UNET)
_MAGE_FLOW = ({"negative": ("cond.negative_prompt",)}, *_MAGE_FLOW_TURBO)
# The pose prompt is a second positive prompt. The visible scale sets the
# canvas, and Get Image Size passes it to the Animate2 node.
_WAN_ANIMATE2 = ({"prompt": ("pos.text", "pose.text")},
                 {"size": ("driving_scale.width", "driving_scale.height")}, _KS,
                 {"media": ("reference.image", "driving.file")}, _UNET)

# One reviewed layout per shipped template. Frame counts stay under All inputs:
# several video graphs repeat the count on another node that must change with
# it. The edit graphs list no denoise: they sample from an empty latent and
# take the reference through the conditioning, so their denoise is no edit
# strength. The upscale graphs list theirs: the Kroma refine pass's denoise,
# and PiD's degrade_sigma, which says how degraded the source is.
APP_MODE = {
    "dgx-monarch-quickstart": _layout(*_T2I_ZERO),
    "dgx-monarch-lora-low-rss": _layout(
        *_T2I_ZERO, {"lora": ("lora0.strength_model", "lora1.strength_model")}),
    # The fleet sampler takes one prompt per line; pos only feeds the zeroed
    # negative.
    "dgx-monarch-fleet": _layout({"prompt": ("fleet.prompts",)}, _LATENT,
                                 _stage("fleet", seed="noise_seed"), _UNET),
    "dgx-monarch-identity-gate": _layout(
        _PROMPT, _LATENT, _stage("gate", seed="noise_seed"),
        {"lora": ("lora0.strength_model",)}, _UNET),
    "dgx-monarch-dual-spark-split": _layout(*_T2I_ZERO),
    "dgx-monarch-krea2-t2i": _layout(*_T2I),
    "dgx-monarch-minimax-h3-t2va": _layout(*_MINIMAX_H3, outputs=_AV_OUTPUTS),
    "dgx-monarch-minimax-h3-guide": _layout(*_MINIMAX_H3, _IMAGE, outputs=_AV_OUTPUTS),
    "dgx-monarch-minimax-h3-mp4": _layout(*_MINIMAX_H3),
    "dgx-monarch-wan-t2v": _layout(*_T2I),
    "dgx-monarch-wan21-i2v": _layout(_PROMPT, _NEGATIVE,
                                     {"size": ("i2v.width", "i2v.height")}, _KS,
                                     _IMAGE, _UNET),
    "dgx-monarch-wan-animate2": _layout(*_WAN_ANIMATE2, _LORA),
    "dgx-monarch-wan-animate2-distilled": _layout(*_WAN_ANIMATE2),
    "dgx-monarch-wan-animate2-base-quality": _layout(*_WAN_ANIMATE2),
    "dgx-monarch-wan-animate2-memory-saver": _layout(*_WAN_ANIMATE2, _LORA),
    "dgx-monarch-wan-animate2-bfloat16-warm": _layout(*_WAN_ANIMATE2, _LORA),
    "dgx-monarch-wan22-t2v": _layout(_PROMPT, _NEGATIVE, _LATENT, *_EXPERTS, _LAST_STEP,
                                     {"model": ("high.unet_name", "low.unet_name")}),
    "dgx-monarch-wan22-i2v": _layout(
        _PROMPT, _NEGATIVE, {"size": ("cond.width", "cond.height")}, *_EXPERTS,
        _LAST_STEP, _IMAGE, {"model": ("unet_high.unet_name", "unet_low.unet_name")}),
    "dgx-monarch-wan22-ti2v": _layout(*_T2I),
    # The scale sets the canvas the source frames are encoded at. The model
    # starts from the encoded frames and discards the sampler's noise.
    "dgx-monarch-wan-flowrvs": _layout(_PROMPT, {"size": ("scale.width", "scale.height")},
                                       _stage("ks", seed=None), {"media": ("video.file",)}, _UNET),
    "dgx-monarch-wan-bernini": _layout(
        _PROMPT, _NEGATIVE, {"size": ("cond.width", "cond.height")}, *_EXPERTS,
        {"model": ("high.unet_name", "low.unet_name")}),
    "dgx-monarch-wan-scail": _layout(_PROMPT, _NEGATIVE,
                                     {"size": ("scail.width", "scail.height")}, _KS,
                                     _IMAGE, _UNET),
    "dgx-monarch-wan-scail2": _layout(
        _PROMPT, _NEGATIVE, {"size": ("scail.width", "scail.height")}, _KS,
        {"media": ("video.file", "maskvideo.file", "image.image", "maskimage.image")},
        _LORA, _UNET),
    # Two passes, global then local, each with its own prompt, model and
    # sampler. The music decides the motion.
    "dgx-monarch-wandancer": _layout(
        {"prompt": ("gtext.string_a", "posl.text")}, _NEGATIVE,
        {"size": ("gvid.width", "gvid.height", "lvid.width", "lvid.height")},
        _stage("gks"), _stage("lks"), {"media": ("image.image", "audio.audio")},
        {"model": ("gunet.unet_name", "lunet.unet_name")}),
    "dgx-monarch-ltx-t2v": _layout(_PROMPT, _LATENT, _CUSTOM, _UNET),
    "dgx-monarch-ltx-i2v-av": _layout(_PROMPT, {"size": ("i2v.width", "i2v.height")},
                                      _CUSTOM, _IMAGE, _UNET, outputs=_AV_OUTPUTS),
    "dgx-monarch-ltx25-t2v": _layout(_PROMPT, {"size": ("vlatent.width", "vlatent.height")},
                                     _CUSTOM, _UNET, outputs=_AV_OUTPUTS),
    "dgx-monarch-ltx25-i2v": _layout(_PROMPT, {"size": ("i2v.width", "i2v.height")},
                                     _CUSTOM, _IMAGE, _UNET, outputs=_AV_OUTPUTS),
    "dgx-monarch-ltx25-i2v-guide": _layout(
        _PROMPT, {"size": ("vlatent.width", "vlatent.height")}, _CUSTOM, _IMAGE, _UNET,
        outputs=_AV_OUTPUTS),
    "dgx-monarch-ltx25-flf2v": _layout(
        _PROMPT, {"size": ("vlatent.width", "vlatent.height")}, _CUSTOM,
        {"media": ("first.image", "last.image")}, _UNET, outputs=_AV_OUTPUTS),
    "dgx-monarch-hunyuan-image": _layout(*_T2I_ZERO),
    "dgx-monarch-hunyuan-video": _layout(*_T2I),
    "dgx-monarch-kandinsky5-image": _layout(*_KANDINSKY5),
    "dgx-monarch-kandinsky5-video-lite": _layout(*_KANDINSKY5),
    "dgx-monarch-kandinsky5-video-pro": _layout(*_KANDINSKY5),
    "dgx-monarch-cogvideox-t2v": _layout(*_T2I),
    # The source scale and the empty latent hold the same size and must agree.
    "dgx-monarch-cogvideox-i2v": _layout(
        _PROMPT, _NEGATIVE,
        {"size": ("scale.width", "scale.height", "latent.width", "latent.height")},
        _KS, _IMAGE, _UNET),
    "dgx-monarch-flux2-t2i": _layout(*_T2I_ZERO, _FLUX_GUIDANCE),
    # The caption JSON is the prompt; it reaches CLIP Text Encode through a
    # wire. The negative input stays unconnected, so there is no negative
    # prompt. The scheduler builds its sigmas for a size that must equal the
    # latent's, and the second loader holds the unconditional model.
    "dgx-monarch-ideogram4-t2i": _layout(
        {"prompt": ("caption.value",)},
        {"size": ("latent.width", "latent.height", "sched.width", "sched.height"),
         "steps": ("sched.steps",)},
        _CUSTOM, {"model": ("unet.unet_name", "uncond.unet_name")}),
    "dgx-monarch-flux1-t2i": _layout(*_T2I_ZERO, _FLUX_GUIDANCE),
    "dgx-monarch-chroma-t2i": _layout(*_T2I),
    "dgx-monarch-radiance-t2i": _layout(*_T2I_ZERO),
    "dgx-monarch-longcat-t2i": _layout(*_T2I),
    "dgx-monarch-qwen-image-t2i": _layout(*_T2I),
    "dgx-monarch-qwen-image21-t2i": _layout(*_QWEN_IMAGE21),
    "dgx-monarch-qwen-image21-edit-rgba": _layout(
        *_QWEN_IMAGE21, {"media": tuple(f"ref{index}.image" for index in range(1, 11))}),
    "dgx-monarch-qwen-image21-edit-mask-rgba": _layout(
        *_QWEN_IMAGE21, {"media": ("source.image", "mask.image")}),
    "dgx-monarch-ernie-t2i": _layout(*_T2I),
    "dgx-monarch-zimage-t2i": _layout(*_T2I_ZERO),
    "dgx-monarch-zimage-dct-t2i": _layout(*_T2I),
    "dgx-monarch-lens-t2i": _layout(*_T2I),
    "dgx-monarch-omnigen2-t2i": _layout(*_T2I),
    "dgx-monarch-anima-t2i": _layout(*_T2I),
    "dgx-monarch-boogu-t2i": _layout(*_T2I),
    "dgx-monarch-pixeldit-t2i": _layout(*_T2I),
    # The source scale and the output canvas are the two sizes of the upscale.
    "dgx-monarch-pid-4k": _layout(
        _PROMPT, {"size": ("scale.width", "scale.height", "latent.width", "latent.height")},
        _KS, {"strength": ("pid.degrade_sigma",)}, _IMAGE, _UNET),
    "dgx-monarch-kroma-t2i": _layout(*_T2I_ZERO),
    "dgx-monarch-kroma-t2i-int8": _layout(*_T2I_ZERO),
    "dgx-monarch-kroma-t2i-upscale": _layout(*_T2I_ZERO, _stage("refine"),
                                             {"strength": ("refine.denoise",)}),
    "dgx-monarch-mage-flow-t2i": _layout(*_MAGE_FLOW),
    "dgx-monarch-mage-flow-t2i-turbo": _layout(*_MAGE_FLOW_TURBO),
    "dgx-monarch-mage-flow-edit": _layout(*_MAGE_FLOW, _REFERENCE),
    "dgx-monarch-mage-flow-edit-turbo": _layout(*_MAGE_FLOW_TURBO, _REFERENCE),
    "dgx-monarch-flux3-klein-t2i": _layout(*_T2I_ZERO),
    "dgx-monarch-flux3-klein-base-t2i": _layout(*_T2I),
    # An edit takes its size from the reference, so it lists none.
    "dgx-monarch-flux3-klein-edit": _layout(_PROMPT, _KS, _REFERENCE, _UNET),
    "dgx-monarch-flux3-klein-base-edit": _layout(_PROMPT, _NEGATIVE, _KS, _REFERENCE,
                                                 _UNET),
    "dgx-monarch-moss-image-t2i": _layout(*_T2I),
    "dgx-monarch-moss-image-base-t2i": _layout(*_T2I),
    # The layout JSON is the prompt; it reaches CLIP Text Encode through a wire.
    "dgx-monarch-moss-image-layout-t2i": _layout({"prompt": ("layout.value",)},
                                                 _NEGATIVE, _LATENT, _KS, _UNET),
    "dgx-monarch-kromoss-t2i": _layout(*_T2I),
    # The request box feeds the upsampler, so it is the prompt; the size sits
    # on the conditioning node, which also makes the latent.
    "dgx-monarch-p-h3-image": _layout(
        {"prompt": ("request.value",), "seed": ("noise.noise_seed",),
         "size": ("cond.width", "cond.height"), "sampler": ("sampler.sampler_name",)},
        _UNET),
    # The request box is the prompt, whether the expander rewrites it or not;
    # the size sits on the conditioning node, which also makes the latent.
    "dgx-monarch-minimax-h3-image-t2i": _layout(
        {"prompt": ("request.value",), "size": ("cond.width", "cond.height")}, _KS, _UNET),
    # An edit takes its size from the picture, so it lists none.
    "dgx-monarch-minimax-h3-image-edit": _layout(
        {"prompt": ("request.value",)}, _KS, _IMAGE, _UNET),
    # The request box is the prompt, whether Magic Prompt rewrites it or not,
    # and the two Int nodes hold the size. An edit takes its size from the picture.
    "dgx-monarch-ideogram46-t2i": _layout(
        {"prompt": ("request.value",), "size": ("width.value", "height.value")}, _IG46, _UNET),
    "dgx-monarch-ideogram46-edit": _layout(
        {"prompt": ("request.value",)}, _IG46, _IMAGE, _UNET),
    "dgx-monarch-kromoss-t2i-turbo": _layout(*_T2I_ZERO, _LORA),
}
if set(APP_MODE) != set(TEMPLATES):
    raise KeyError("every shipped template needs one App Mode layout in APP_MODE: "
                   f"missing {sorted(set(TEMPLATES) - set(APP_MODE))}, "
                   f"unknown {sorted(set(APP_MODE) - set(TEMPLATES))}")
for _name, _layout_spec in APP_MODE.items():
    TEMPLATES[_name]["app_mode"] = _layout_spec


# Sweep fixtures go to tests/fixtures/workflows/generated/, outside the template
# browser. Each one starts from the shipped spec of its family
# and changes only what its leg needs. Filenames run dgx-monarch-test-<name>.json,
# and a name ending in -lora is the family's LoRA variant
# (tests/test_example_workflows.py reads that suffix).

TESTING_SUBDIR = os.path.join("fixtures", "workflows", "generated")
TEST_LORA_NAME = "test_lora_placeholder.safetensors"
TEST_LORA_STRENGTH = 0.8

# Chroma shards the text stream under sequence parallel, where only Ulysses
# renders an odd count (see the comment on the shipped chroma negative).
# These two count 44 tokens each under comfy's chroma tokenizer (PixArt T5: no
# start token, one end token, no padding, so the stream is the tokenizer's own
# length), so they divide on every topology. The shipped pair counts 100 and
# 28: even too, but unequal, so it takes the cfg2 pad-and-trim path this equal
# pair skips. tools/count_t5_tokens.py counts either set.
CHROMA_EVEN_POSITIVE = (
    "A close-up photograph of a tiger's eye, speckled amber iris ringed by "
    "intricately detailed fur, natural light, subtle shadows, unfiltered "
    "amateur photography")
CHROMA_EVEN_NEGATIVE = (
    "low quality, blurry, watermark, text artifacts, oversaturated colors, "
    "deformed anatomy, noisy background, harsh flash, plastic skin, flat "
    "lighting, banding, heavy film grain")

# These are the synthetic inputs benchmark/sweep/media.py writes into comfy's
# input folder. A shipped template names demo media instead, which
# src/dgx_monarch/demo_inputs.py copies there.
TEST_IMAGE = "dgxm_test_portrait.png"
TEST_IMAGE_MASK = "dgxm_test_portrait_mask.png"
TEST_SCAIL2_IMAGE_MASK = "dgxm_test_scail2_mask.png"
TEST_VIDEO = "dgxm_test_video.mp4"
TEST_VIDEO_MASK = "dgxm_test_mask.mp4"
TEST_AUDIO = "dgxm_test_audio.wav"
# Two 4:3 references for the FLUX.3 edit leg. At about 1 MP each scales to
# 1182x887, which the Flux2 VAE crops to a 73 by 55 grid: an odd grid, where
# the portrait above scales to an even 48 by 84.
TEST_IMAGE_LANDSCAPE = "dgxm_test_landscape.png"
TEST_IMAGE_LANDSCAPE_SMALL = "dgxm_test_landscape_small.png"

# The official two stage LTX 2.5 graph adds this three-step stage 2 schedule
# after the eight-step distilled one the shipped templates already carry.
LTX25_STAGE2_SIGMAS = "0.85, 0.7250, 0.4219, 0.0"

# This prompt names what moves inside the kept region and what the model is
# free to build outside it, so a wrong mask shows up as a wrong picture, not a
# silent no-op.
LTX25_MASK_PROMPT = (
    "Use the provided start image as the first frame. The seated woman at the "
    "cafe table holds her pose and her face stays exactly as shown, lifting "
    "the cup slowly to her lips and setting it down again. Behind her the "
    "street fills with movement the frame does not yet show: a tram slides "
    "past left to right, pedestrians cross in both directions, shop awnings "
    "lift in the wind and late afternoon light rakes along the wet pavement. "
    "The camera holds a static medium shot throughout. Cup and saucer ring "
    "once, the tram bell sounds twice as it passes, footsteps and low crowd "
    "noise sit under a steady wind.")

# The vendor's multishot checklist: two shots inside five seconds, each cut
# named in prose, each new shot re-established, the woman named the same way
# twice, and the score said to carry over.
LTX25_MULTISHOT_PROMPT = (
    "A wide shot frames a rain slicked harbour front at dusk, sodium lamps "
    "doubling in the puddles along the quay. A woman in a mustard oilskin "
    "coat walks toward camera past stacked crab pots, hands deep in her "
    "pockets, while a fishing boat idles at the wall behind her. Low swell "
    "knocks against the stone, a slow piano figure plays under the scene, and "
    "rigging taps in the wind. A hard cut transitions to a medium close-up of "
    "the woman in the mustard oilskin coat under a lamp, rain beading on her "
    "shoulders and the light warm on one side of her face as she looks "
    "off-screen right; the piano figure continues across the cut and the "
    "swell drops back. She says, quietly, \"The tide has turned.\" She lifts "
    "her chin, and the camera holds as a gull crosses behind her and calls "
    "once.")

# The family's structured prompt shape, written so two beats sit where the two
# guides land: 1.7 s and 3.4 s.
H3_TWO_GUIDE_PROMPT = (
    "Realistic live-action cinematic look, workshop short: practical film "
    "photography, a bookbinder's bench under a north window, 40mm lens, "
    "shallow depth of field, cool daylight against a warm desk lamp, fine "
    "film grain.\n\n"
    "Scene overview: a pair of hands sets a stack of folded pages square on "
    "the bench, presses them flat, then lifts the finished block and turns it "
    "to the light.\n\n"
    "Storyboard (each shot its own scene, clean cuts):\n"
    "[0s-1.7s] Shot 1: high over the bench, the hands sliding folded pages "
    "into a neat stack, paper edges catching the window light.\n"
    "[1.7s-3.4s] Shot 2: the stack sits square under the press, one hand flat "
    "on top, the other easing the screw down.\n"
    "[3.4s-5s] Shot 3: the block lifts off the bench and turns toward the "
    "window, the spine folds opening and closing once.\n\n"
    "Camera: shot 1 holds a static overhead, shot 2 drifts in at slow speed, "
    "shot 3 tilts up with the block.\n\n"
    "Audio: paper sliding on paper throughout, the press screw creaking at "
    "1.8s, a soft wooden knock as the block sets down at 3.5s, a low room "
    "tone under all of it.\n\n"
    "No text, subtitles, logos or watermarks, no cartoon or CG rendering, "
    "keep the live-action texture.")

# Cites both references in chain order and stays inside one 80-row text block,
# so the joint stream of the two-reference leg is 4015 + 8030 + 80 rows.
FLUX3_TWO_REFERENCE_PROMPT = (
    "The subject of <ref_image_0> placed in the setting of <ref_image_1>, lit "
    "by the light of that scene and standing in the center of the frame. The "
    "subject's shape, colors and pose stay as in <ref_image_0>.")

_MEDIA_PURPOSE = ("The media widgets name the synthetic files "
                  "benchmark/sweep/media.py writes into comfy's input folder.")
_LORA_PURPOSE = ("Load LoRA (DGX Monarch) connects the model loader to the sampler. "
                 f"Replace {TEST_LORA_NAME} with your LoRA file; the placeholder "
                 f"strength is {TEST_LORA_STRENGTH}.")


def _testing_note(base: str, purpose: str) -> str:
    return ("Testing-only workflow for the sweep harness; hidden from "
            f"the template browser. Based on {base}, with only the changes needed "
            f"for this test. {purpose}")


def _testing_spec(base: str, title: str, purpose: str, *,
                  widgets: dict[str, dict] | None = None,
                  rewire: dict[str, dict] | None = None,
                  add: tuple[dict, ...] = (),
                  lora_after: tuple[str, ...] = (),
                  lora_strength: float = TEST_LORA_STRENGTH) -> dict:
    """The shipped spec of `base` with five edits: its note replaced, widget
    values overridden per node key, wires replaced per node key, nodes appended
    after the base graph, and a LoRA loader spliced into the model edge of each
    named UNET loader. The splice keeps the chain rule: the loader takes the
    model from the UNET loader, and every node that read that model, appended
    or not, reads the loader instead. A spliced loader holds the placeholder
    strength unless `lora_strength` names the one the test compares at, which
    the sweep then keeps (benchmark/sweep/matrix.py GRAPH_LORA_STRENGTH_TEMPLATES).
    An appended node is an ordinary spec node and names the base keys it reads."""
    base_nodes = TEMPLATES[base]["nodes"]
    overrides = widgets or {}
    rewires = rewire or {}
    lora_key = {unet: f"lora_{unet}" for unet in lora_after}
    nodes = []
    for node in base_nodes:
        out = dict(node)
        if node["type"] == "Note":
            out["note"] = _testing_note(base, purpose)
        patch = overrides.get(node["key"])
        if patch:
            out["widgets"] = {**node.get("widgets", {}), **patch}
        if node.get("wire"):
            out["wire"] = {name: (lora_key.get(src, src), slot)
                           for name, (src, slot) in node["wire"].items()}
        moved = rewires.get(node["key"])
        if moved:
            out["wire"] = {**out.get("wire", {}), **moved}
        nodes.append(out)
    for node in add:
        out = dict(node)
        if node.get("wire"):
            out["wire"] = {name: (lora_key.get(src, src), slot)
                           for name, (src, slot) in node["wire"].items()}
        nodes.append(out)
    # A free lane under the whole graph, so a spliced loader covers no node.
    lane = max(node["pos"][1] for node in nodes) + 1
    for offset, unet in enumerate(lora_after):
        column = next(n["pos"][0] for n in base_nodes if n["key"] == unet)
        nodes.append({"key": lora_key[unet], "type": "DGXMonarchLoraLoader",
                      "pos": (column, lane + offset),
                      "widgets": {"lora_name": TEST_LORA_NAME,
                                  "strength_model": lora_strength},
                      "wire": {"model": (unet, 0)}})
    return {"title": title, "nodes": nodes, "testing": True}


def _minimax_h3_image_grid_spec() -> dict:
    """MiniMax-H3-Image through Sampler Custom on the checkpoint's own grid.

    _testing_spec edits a shipped spec in place and cannot swap its sampler,
    so this graph comes from the family's helper and takes a testing note.
    """
    base = "dgx-monarch-minimax-h3-image-t2i"
    spec = _minimax_h3_image_template(grid=True)
    purpose = (
        "Sampler Custom (DGX Monarch) walks the checkpoint's own sigma grid, "
        "typed into ManualSigmas, where the shipped graph's KSampler lands "
        "within a "
        "thousandth of it; euler through Basic Guider (DGX Monarch) at CFG 1. Where "
        "the first-use gate renders, it proves this graph with its own first two steps, 1.0 to "
        "0.9675 to 0.8875, each on one head block as in the render, where the "
        "shipped graph's two-step KSampler proof spans three blocks a step. The "
        "expander is off and its task prompt and system prompt boxes are empty, so "
        "the request reaches the model as written and no row of this graph runs "
        "a language model.")
    nodes = [({**node, "note": _testing_note(base, purpose)}
              if node["type"] == "Note" else node) for node in spec["nodes"]]
    return {"title": "MiniMax-H3-Image on its sigma grid", "nodes": nodes, "testing": True}


TESTING_TEMPLATES = {
    "dgx-monarch-test-chroma-even": _testing_spec(
        "dgx-monarch-chroma-t2i", "Chroma even prompt pair",
        "Both prompts count 44 tokens: an even count the sequence-parallel "
        "shard divides with no pad row, and an equal pair the cfg path needs "
        "no pad for, so this graph reaches uly2 and uly2+fsdp with neither. "
        "The shipped pair is even as well, "
        "at 100 and 28, but unequal, so cfg2 pads the shorter side and each "
        "Worker trims that pad before the model runs.",
        widgets={"pos": {"text": CHROMA_EVEN_POSITIVE},
                 "neg": {"text": CHROMA_EVEN_NEGATIVE}}),
    "dgx-monarch-test-wandancer": _testing_spec(
        "dgx-monarch-wandancer", "WanDancer on synthetic media",
        _MEDIA_PURPOSE + " The audio is five seconds, so the global pass reads "
        "a high frame rate over one segment.",
        widgets={"image": {"image": TEST_IMAGE},
                 "audio": {"audio": TEST_AUDIO}}),
    "dgx-monarch-test-wan-animate2-distilled-int8": _testing_spec(
        "dgx-monarch-wan-animate2-distilled", "Wan-Animate 2 Distilled int8-convrot",
        "Exercises the vendor's native int8-convrot Distilled artifact with its "
        "no-LoRA recipe.",
        widgets={"unet": {"unet_name": "wan_animate_2_distill_int8_convrot.safetensors"}}),
    "dgx-monarch-test-wan-flowrvs": _testing_spec(
        "dgx-monarch-wan-flowrvs", "Wan FlowRVS on a synthetic clip",
        _MEDIA_PURPOSE + " The clip runs 81 frames, past the 17 this graph "
        "cuts.",
        widgets={"video": {"file": TEST_VIDEO}}),
    "dgx-monarch-test-wan-scail2": _testing_spec(
        "dgx-monarch-wan-scail2", "Wan SCAIL-2 on synthetic media",
        _MEDIA_PURPOSE + " All four inputs are synthetic. The shipped DPO LoRA "
        "stays: it is part of the recipe the row was measured on.",
        widgets={"video": {"file": TEST_VIDEO},
                 "maskvideo": {"file": TEST_VIDEO_MASK},
                 "image": {"image": TEST_IMAGE},
                 "maskimage": {"image": TEST_SCAIL2_IMAGE_MASK}}),
    "dgx-monarch-test-flux2-lora": _testing_spec(
        "dgx-monarch-flux2-t2i", "Flux 2 with a LoRA slot", _LORA_PURPOSE,
        lora_after=("unet",)),
    "dgx-monarch-test-chroma-lora": _testing_spec(
        "dgx-monarch-chroma-t2i", "Chroma with a LoRA slot",
        _LORA_PURPOSE + " Both prompts count 44 tokens, so the "
        "sequence-parallel shard divides them with no pad row.",
        widgets={"pos": {"text": CHROMA_EVEN_POSITIVE},
                 "neg": {"text": CHROMA_EVEN_NEGATIVE}},
        lora_after=("unet",)),
    "dgx-monarch-test-krea2-lora": _testing_spec(
        "dgx-monarch-krea2-t2i", "Krea 2 with a LoRA slot", _LORA_PURPOSE,
        lora_after=("unet",)),
    "dgx-monarch-test-ideogram4-lora": _testing_spec(
        "dgx-monarch-ideogram4-t2i", "Ideogram 4 with a LoRA slot",
        _LORA_PURPOSE + " It patches the conditional model only; the "
        "unconditional checkpoint keeps its own weights.",
        lora_after=("unet",)),
    "dgx-monarch-test-zimage-lora": _testing_spec(
        "dgx-monarch-zimage-t2i", "Z-Image with a LoRA slot", _LORA_PURPOSE,
        lora_after=("unet",)),
    "dgx-monarch-test-kandinsky5-image-lora": _testing_spec(
        "dgx-monarch-kandinsky5-image", "Kandinsky 5 image with a LoRA slot",
        _LORA_PURPOSE, lora_after=("unet",)),
    "dgx-monarch-test-kandinsky5-video-lite-lora": _testing_spec(
        "dgx-monarch-kandinsky5-video-lite",
        "Kandinsky 5 Video Lite with a LoRA slot", _LORA_PURPOSE,
        lora_after=("unet",)),
    "dgx-monarch-test-ltx-t2v-lora": _testing_spec(
        "dgx-monarch-ltx-t2v", "LTX 2.3 text to video with a LoRA slot",
        _LORA_PURPOSE, lora_after=("unet",)),
    "dgx-monarch-test-ltx25-t2v-lora": _testing_spec(
        "dgx-monarch-ltx25-t2v", "LTX 2.5 text to video with a LoRA slot",
        _LORA_PURPOSE, lora_after=("unet",)),
    "dgx-monarch-test-minimax-h3-lora": _testing_spec(
        "dgx-monarch-minimax-h3-t2va", "MiniMax H3 with a LoRA slot",
        _LORA_PURPOSE, lora_after=("unet",)),
    "dgx-monarch-test-wan22-i2v-lora": _testing_spec(
        "dgx-monarch-wan22-i2v", "Wan 2.2 image to video with LoRA slots",
        _LORA_PURPOSE + " The mixture of experts takes two: one on the "
        "high-noise model and one on the low-noise model.",
        lora_after=("unet_high", "unet_low")),
    "dgx-monarch-test-qwen-image-lora": _testing_spec(
        "dgx-monarch-qwen-image-t2i", "Qwen-Image with a LoRA slot",
        _LORA_PURPOSE, lora_after=("unet",)),
    "dgx-monarch-test-wan22-t2v-lora": _testing_spec(
        "dgx-monarch-wan22-t2v", "Wan 2.2 text to video with LoRA slots",
        _LORA_PURPOSE + " The mixture of experts takes two: one on the "
        "high-noise model and one on the low-noise model.",
        lora_after=("high", "low")),

    # These five legs, added 2026-08-27, are ones the shipped set cannot
    # express: each is its family's shipped graph plus the nodes that leg needs.
    "dgx-monarch-test-ltx25-guide-mask": _testing_spec(
        "dgx-monarch-ltx25-i2v-guide", "LTX 2.5 guide with a spatial mask",
        "This graph puts a mask on LTXVAddGuide, so the guide frame steers "
        "only "
        "part of the picture. The second Load Image names the mask picture and Convert "
        "Image to Mask reads its red channel: white keeps the guide, black "
        "lets the model invent. A mask, or any strength under 1.0, turns on "
        "the per guide attention bias the base graph leaves off at strength "
        "1.0; uly2 re-expresses that bias and ring refuses it. " + _MEDIA_PURPOSE
        + " The guide and the mask are that pair, one soft shape on each, so a "
        "wrong mask shows up as a wrong picture rather than as nothing at all.",
        widgets={"pos": {"text": LTX25_MASK_PROMPT},
                 "image": {"image": TEST_IMAGE},
                 "simg": {"filename_prefix": "dgx_monarch_ltx25_guide_mask"},
                 "saud": {"filename_prefix":
                          "audio/dgx_monarch_ltx25_guide_mask"}},
        rewire={"guide": {"attention_mask": ("mask", 0)}},
        add=(
            # Load Image's own MASK output is the inverted alpha channel, the
            # wrong sign here, so the red channel is read instead.
            {"key": "maskimg", "type": "LoadImage", "pos": (0, 6),
             "widgets": {"image": TEST_IMAGE_MASK, "upload": "image"}},
            {"key": "mask", "type": "ImageToMask", "pos": (0, 7),
             "widgets": {"channel": "red"},
             "wire": {"image": ("maskimg", 0)}},
        )),
    "dgx-monarch-test-ltx25-multishot": _testing_spec(
        "dgx-monarch-ltx25-t2v", "LTX 2.5 multishot text to video with sound",
        "One render cuts between shots and keeps the same people, room, light "
        "and voice across the cuts. There is no multishot node: the "
        "whole feature lives in the prompt, so the leg needs a template that "
        "carries one. The vendor's rules, which this prompt follows: one "
        "chronological paragraph rather than a shot list, each transition "
        "named in plain words, the new shot re-established after every cut, "
        "the same words for a recurring person, and the soundtrack described "
        "across the cuts. Two to four shots per render is the working range. "
        "Shape, schedule and sampler stay the base graph's.",
        widgets={"pos": {"text": LTX25_MULTISHOT_PROMPT},
                 "simg": {"filename_prefix": "dgx_monarch_ltx25_multishot"},
                 "saud": {"filename_prefix":
                          "audio/dgx_monarch_ltx25_multishot"}}),
    "dgx-monarch-test-ltx25-two-stage": _testing_spec(
        "dgx-monarch-ltx25-t2v", "LTX 2.5 two stage text to video with sound",
        "The shape the official template ships and the base graph leaves out: "
        "sample at half the canvas, double the video latent with the spatial "
        "upscaler, then sample three more steps at the full canvas. The 22B "
        "DiT runs twice, but its first pass has a quarter of the base "
        "graph's rows, so the render costs less than the base: "
        "docs/BENCHMARKS.md reads 80.1 s on one GPU and 68.1 s on the pair, "
        "against 102.3 and 80.1 for the base graph. Separate AV Latent "
        "splits the packed "
        "pair, because the upscaler takes a plain video latent; the audio half "
        "skips the upscaler and re-enters stage 2 beside the upscaled video, "
        "which re-noises and re-samples both. Stage 2 runs the shorter "
        "schedule, "
        "which starts below 1.0 and so refines instead of building from "
        "noise. 640x352 doubles to 1280x704, and both stages keep an even row "
        "count at world 2. Adds "
        "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors in "
        "models/latent_upscale_models.",
        widgets={"vlatent": {"width": 640, "height": 352},
                 "simg": {"filename_prefix": "dgx_monarch_ltx25_two_stage"},
                 "saud": {"filename_prefix":
                          "audio/dgx_monarch_ltx25_two_stage"}},
        rewire={"vdec": {"samples": ("sep2", 0)},
                "adec": {"samples": ("sep2", 1)}},
        add=(
            {"key": "upmodel", "type": "LatentUpscaleModelLoader",
             "pos": (0, 6),
             "widgets": {"model_name":
                         "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0"
                         ".safetensors"}},
            # Slot 0 is the sampled latent, which is what the official graph
            # upscales, not the denoised slot.
            {"key": "sep1", "type": "LTXVSeparateAVLatent", "pos": (6, 0),
             "wire": {"av_latent": ("sc", 0)}},
            {"key": "up", "type": "LTXVLatentUpsampler", "pos": (6, 1),
             "wire": {"samples": ("sep1", 0), "upscale_model": ("upmodel", 0),
                      "vae": ("vvae", 0)}},
            {"key": "latent2", "type": "LTXVConcatAVLatent", "pos": (6, 2),
             "wire": {"video_latent": ("up", 0),
                      "audio_latent": ("sep1", 1)}},
            {"key": "sigmas2", "type": "ManualSigmas", "pos": (6, 3),
             "widgets": {"sigmas": LTX25_STAGE2_SIGMAS}},
            {"key": "sampler2", "type": "KSamplerSelect", "pos": (6, 4),
             "widgets": {"sampler_name": "euler_ancestral"}},
            {"key": "noise2", "type": "RandomNoise", "pos": (6, 5),
             "widgets": {"noise_seed": 42}},
            # A second guider on the same model and the same conditioning,
            # which is how the official graph draws it.
            {"key": "guider2", "type": "DGXMonarchCFGGuider", "pos": (7, 0),
             "widgets": {"cfg": 1.0},
             "wire": {"model": ("unet", 0), "positive": ("ltxc", 0),
                      "negative": ("ltxc", 1)}},
            {"key": "sc2", "type": "DGXMonarchSamplerCustom", "pos": (7, 1),
             "wire": {"noise": ("noise2", 0), "guider": ("guider2", 0),
                      "sampler": ("sampler2", 0), "sigmas": ("sigmas2", 0),
                      "latent_image": ("latent2", 0)}},
            {"key": "sep2", "type": "LTXVSeparateAVLatent", "pos": (8, 0),
             "wire": {"av_latent": ("sc2", 0)}},
        )),
    "dgx-monarch-test-minimax-h3-guides": _testing_spec(
        "dgx-monarch-minimax-h3-guide",
        "MiniMax H3 with two guides in sequence",
        "A second Add Guide for MiniMax H3 reads the first one's positive "
        "output, so two "
        "stills anchor at two frames at once. The node appends to the "
        "keyframe list already on the conditioning, so a third would hold "
        "three, and each guide needs its own Load Image and its own "
        "frame_idx. 41 and 82 are 1.7 s and 3.4 s into a 124 frame clip at 24 "
        "fps, and the prompt puts a described beat at each. Keep every guide "
        "to one frame: on 2026-08-14 the video VAE encode before the guide "
        "took 13.6 GiB for one frame at this canvas and over 94 GiB for five, "
        "and two chained guides run that encode twice.",
        widgets={"cond": {"prompt": H3_TWO_GUIDE_PROMPT},
                 "guide": {"frame_idx": 41},
                 "simg": {"filename_prefix":
                          "dgx_monarch_minimax_h3_guides"},
                 "saud": {"filename_prefix":
                          "audio/dgx_monarch_minimax_h3_guides"}},
        rewire={"ks": {"positive": ("guide2", 0)}},
        add=(
            {"key": "image2", "type": "LoadImage", "pos": (0, 6),
             "widgets": {"image": "example.png", "upload": "image"}},
            # Both guides read the same latent: it is the canvas they resolve
            # frame_idx against, not a value they consume.
            {"key": "guide2", "type": "MiniMaxH3AddGuide", "pos": (2, 5),
             "widgets": {"frame_idx": 82},
             "wire": {"positive": ("guide", 0), "latent": ("latent", 0),
                      "vae": ("vvae", 0), "image": ("image2", 0)}},
        )),
    # p-h3-image: the vendor's other two file sets, and ComfyUI's own route,
    # its LoRA on MiniMax H3's pruned INT8 DiT. Each sends the request to the
    # model as it is, so a cell measures the DiT and not the prompt upsampler.
    "dgx-monarch-test-p-h3-image-int8": _testing_spec(
        "dgx-monarch-p-h3-image", "p-h3-image INT8 ConvRot",
        "The vendor's INT8 ConvRot DiT, text encoder and VAE, with the upsampler "
        "switched off. The DiT pins no attention kernel.",
        widgets={"unet": {"unet_name": P_H3_DIT["int8"]},
                 "clip": {"clip_name": P_H3_ENCODER["int8"]},
                 "vae": {"vae_name": P_H3_VAE["int8"]},
                 "switch": {"switch": False}}),
    "dgx-monarch-test-p-h3-image-w4a8": _testing_spec(
        "dgx-monarch-p-h3-image", "p-h3-image W4A8",
        "The vendor's W4A8 DiT and text encoder beside the INT8 ConvRot VAE, the "
        "vendor's smallest set, with the upsampler switched off. The DiT stores "
        "4-bit weights in grouped asym_w4a8_int8 layers and keeps its most "
        "sensitive layers int8_tensorwise; it reads as w4a8, which FSDP refuses.",
        widgets={"unet": {"unet_name": P_H3_DIT["w4a8"]},
                 "clip": {"clip_name": P_H3_ENCODER["w4a8"]},
                 "vae": {"vae_name": P_H3_VAE["int8"]},
                 "switch": {"switch": False}}),
    "dgx-monarch-test-p-h3-image-lora": _testing_spec(
        "dgx-monarch-p-h3-image", "p-h3-image as a LoRA on MiniMax H3",
        "ComfyUI's own p-h3-image route: the vendor's LoRA at strength 1.0 on "
        "MiniMax H3's pruned INT8 ConvRot FL2VA DiT, with the INT8 ConvRot text "
        "encoder and VAE, and the upsampler switched off. Load LoRA (DGX Monarch) "
        "bakes the LoRA into the weights, and ComfyUI's template applies it "
        "at cast time; the bake computes the same weight, and "
        "docs/VALIDATION.md records the two pixel-identical at one step and "
        "at 8. "
        "Map the slot to p-h3-image_lora_bf16.safetensors. The slot holds 1.0, the "
        "strength ComfyUI's template uses, and the sweep keeps it.",
        widgets={"unet": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors"},
                 "clip": {"clip_name": P_H3_ENCODER["int8"]},
                 "vae": {"vae_name": P_H3_VAE["int8"]},
                 "switch": {"switch": False}},
        lora_after=("unet",), lora_strength=1.0),
    # MiniMax-H3-Image: the custom-sampler route on the exact grid. The sweep
    # hands the shipped text to image graph the BF16 and W4A8 DiTs by stem.
    "dgx-monarch-test-minimax-h3-image-grid": _minimax_h3_image_grid_spec(),
    # FLUX.3 Klein: the vendor's quantized files, an odd grid, and a
    # two-reference edit whose streams pad in both phases.
    "dgx-monarch-test-flux3-klein-int8": _testing_spec(
        "dgx-monarch-flux3-klein-t2i", "FLUX.3 Klein INT8 ConvRot",
        "The vendor's file recipe without the prompt upsampler: the "
        "step-distilled INT8 ConvRot DiT and the INT8 ConvRot text encoder. The "
        "DiT pins comfy-kitchen's INT8 attention on 33 blocks, so a world of one GPU renders "
        "with it as stock ComfyUI does and asks nothing, dp2 refuses this "
        "graph's batch of 1 and asks for the Sol-Attn waiver at a batch of 2, "
        "cfg2 asks for the waiver and then refuses because CFG 1 gives it "
        "nothing to split, and uly2 drops the pins. The text "
        "encoder stores INT8 weights and ComfyUI runs its matmuls at full "
        "precision.",
        widgets={"unet": {"unet_name": "flux3_image_klein_sd_int8_convrot.safetensors"},
                 "clip": {"clip_name": "qwen3vl_4b_int8_convrot.safetensors"}}),
    "dgx-monarch-test-flux3-klein-nvfp4": _testing_spec(
        "dgx-monarch-flux3-klein-t2i", "FLUX.3 Klein NVFP4",
        "The vendor's step-distilled NVFP4 DiT. Every NVFP4 layer carries a "
        "static input scale, so a row shard quantizes each row as one GPU "
        "does; FSDP refuses the block-scaled layout.",
        widgets={"unet": {"unet_name": "flux3_image_klein_sd_nvfp4.safetensors"}}),
    "dgx-monarch-test-flux3-klein-base-int8": _testing_spec(
        "dgx-monarch-flux3-klein-base-t2i", "FLUX.3 Klein Base INT8 ConvRot",
        "The vendor's base INT8 ConvRot DiT at CFG 3.5 with the BF16 text "
        "encoder: the pinned kernel on the model that evaluates the negative.",
        widgets={"unet": {"unet_name": "flux3_image_klein_int8_convrot.safetensors"}}),
    "dgx-monarch-test-flux3-klein-base-nvfp4": _testing_spec(
        "dgx-monarch-flux3-klein-base-t2i", "FLUX.3 Klein Base NVFP4",
        "The vendor's base NVFP4 DiT at CFG 3.5.",
        widgets={"unet": {"unet_name": "flux3_image_klein_nvfp4.safetensors"}}),
    "dgx-monarch-test-flux3-klein-odd": _testing_spec(
        "dgx-monarch-flux3-klein-t2i", "FLUX.3 Klein on an odd grid",
        "1040x1040 is a 65 by 65 grid, 4225 image rows, and with the 80-row "
        "prompt a 4305-row joint stream, so both phases of the sharded forward "
        "pad at uly2.",
        widgets={"latent": {"width": 1040, "height": 1040},
                 "save": {"filename_prefix": "dgx_monarch_flux3_klein_odd"}}),
    "dgx-monarch-test-flux3-klein-edit-2ref": _testing_spec(
        "dgx-monarch-flux3-klein-edit", "FLUX.3 Klein edit with two references",
        "Two 4:3 references, 1600x1200 then 1024x768, each scaled to about "
        "1 MP and cropped to a 73 by 55 grid. The render has 4015 image rows "
        "and a joint stream of 4015 + 8030 + 80 = 12125 rows, so both phases "
        "pad at uly2, the shard boundary falls inside the reference rows, and "
        "the second reference takes the next reference index. "
        + _MEDIA_PURPOSE,
        widgets={"pos": {"text": FLUX3_TWO_REFERENCE_PROMPT},
                 "reference": {"image": TEST_IMAGE_LANDSCAPE},
                 "save": {"filename_prefix": "dgx_monarch_flux3_klein_edit_2ref"}},
        rewire={"ks": {"positive": ("refpos2", 0), "negative": ("refneg2", 0)}},
        add=(
            {"key": "reference2", "type": "LoadImage", "pos": (0, 6),
             "widgets": {"image": TEST_IMAGE_LANDSCAPE_SMALL, "upload": "image"}},
            {"key": "scale2", "type": "ImageScaleToTotalPixels", "pos": (1, 6),
             "widgets": {"upscale_method": "lanczos", "megapixels": 1.0,
                         "resolution_steps": 1},
             "wire": {"image": ("reference2", 0)}},
            {"key": "enc2", "type": "VAEEncode", "pos": (2, 6),
             "wire": {"pixels": ("scale2", 0), "vae": ("vae", 0)}},
            # Chained after the first pair, so each prompt holds both
            # references in order; the render size still follows the first.
            {"key": "refpos2", "type": "ReferenceLatent", "pos": (3, 2),
             "wire": {"conditioning": ("refpos", 0), "latent": ("enc2", 0)}},
            {"key": "refneg2", "type": "ReferenceLatent", "pos": (3, 3),
             "wire": {"conditioning": ("refneg", 0), "latent": ("enc2", 0)}},
        )),
    # MOSS-Image: the quantized files on each checkpoint, an odd grid, the skip
    # off, a large canvas, the second turbo LoRA, the turbo LoRA on Base, and
    # the family's LoRA slot. The legs of the CFG 3 graphs hold the simple
    # scheduler (MOSS_TEST_SIMPLE says why).
    "dgx-monarch-test-moss-image-int8": _testing_spec(
        "dgx-monarch-moss-image-t2i", "MOSS-Image INT8 ConvRot",
        "The vendor's INT8 ConvRot DiT and INT8 ConvRot text encoder. The DiT "
        "pins comfy-kitchen's INT8 attention on all 42 blocks, so a world of one GPU renders "
        "with it as stock ComfyUI does and asks nothing, dp2 refuses this "
        "graph's batch of 1 and asks for the Sol-Attn waiver at a batch of 2, "
        "cfg2 refuses first because the skip is on, "
        "and uly2 drops the pins. ComfyUI runs these files through "
        "comfy-kitchen's fused SiTU input activation, which needs comfy-kitchen "
        "0.2.39 or newer." + MOSS_TEST_SIMPLE_NOTE,
        widgets={**MOSS_TEST_SIMPLE,
                 "unet": {"unet_name": "moss_image_sft_int8_convrot.safetensors"},
                 "clip": {"clip_name": MOSS_ENCODER_INT8}}),
    "dgx-monarch-test-moss-image-base-int8": _testing_spec(
        "dgx-monarch-moss-image-base-t2i", "MOSS-Image Base INT8 ConvRot",
        "The vendor's Base INT8 ConvRot DiT with the BF16 text encoder, at the "
        "shipped Base recipe apart from the scheduler." + MOSS_TEST_SIMPLE_NOTE,
        widgets={**MOSS_TEST_SIMPLE,
                 "unet": {"unet_name": "moss_image_base_int8_convrot.safetensors"}}),
    "dgx-monarch-test-kromoss-int8": _testing_spec(
        "dgx-monarch-kromoss-t2i", "Kromoss INT8 ConvRot",
        "Kromoss's own INT8 ConvRot DiT, made with the recipe of the vendor's "
        "INT8 files, with the BF16 text encoder at the shipped Kromoss recipe "
        "apart from the scheduler." + MOSS_TEST_SIMPLE_NOTE,
        widgets={**MOSS_TEST_SIMPLE,
                 "unet": {"unet_name": "kromoss_int8_convrot.safetensors"}}),
    "dgx-monarch-test-moss-image-odd": _testing_spec(
        "dgx-monarch-moss-image-t2i", "MOSS-Image on an odd grid",
        "1040x1040 is a 65 by 65 grid, 4225 image rows, an odd image block. The "
        "stream is the image rows followed by the prompt's rows, so whether uly2 "
        "pads depends on the total: an even prompt length makes it odd and pads "
        "one row at the tail, an odd one does not." + MOSS_TEST_SIMPLE_NOTE,
        widgets={**MOSS_TEST_SIMPLE, "latent": {"width": 1040, "height": 1040},
                 "save": {"filename_prefix": "dgx_monarch_moss_image_odd"}}),
    "dgx-monarch-test-moss-image-slg-off": _testing_spec(
        "dgx-monarch-moss-image-t2i", "MOSS-Image without skip layer guidance",
        "An empty single_layers turns Skip Layer Guidance off, as the stock node "
        "does, so the negative pass runs every block. The vendor says this looks "
        "more realistic and can collapse some details. With the skip off, cfg2 "
        "can split the two conditionings." + MOSS_TEST_SIMPLE_NOTE,
        widgets={**MOSS_TEST_SIMPLE, "slg": {"single_layers": ""},
                 "save": {"filename_prefix": "dgx_monarch_moss_image_slg_off"}}),
    "dgx-monarch-test-moss-image-1536px": _testing_spec(
        "dgx-monarch-moss-image-t2i", "MOSS-Image at 1536 square",
        "1536x1536 is a 96 by 96 grid, 9216 image rows: a 2.4 MP canvas, past "
        "the vendor's 2 MP recommendation and inside the 4 MP it reports "
        "working." + MOSS_TEST_SIMPLE_NOTE,
        widgets={**MOSS_TEST_SIMPLE, "latent": {"width": 1536, "height": 1536},
                 "save": {"filename_prefix": "dgx_monarch_moss_image_1536"}}),
    "dgx-monarch-test-kromoss-turbo-dmd": _testing_spec(
        "dgx-monarch-kromoss-t2i-turbo", "Kromoss Turbo with the DMD LoRA",
        f"The Kromoss card's other LoRA, {KROMOSS_DMD_LORA} "
        "(8-steps-dmd-lora.safetensors upstream), at the same 8 steps, CFG 1 and "
        "strength 1.0.",
        widgets={"lora": {"lora_name": KROMOSS_DMD_LORA},
                 "save": {"filename_prefix": "dgx_monarch_kromoss_turbo_dmd"}}),
    "dgx-monarch-test-moss-image-base-turbo": _testing_spec(
        "dgx-monarch-kromoss-t2i-turbo", "MOSS-Image Base with the DMD2 LoRA",
        f"{KROMOSS_TURBO_LORA} on MOSS-Image Base, the model it was distilled "
        "from; the Kromoss card scores this pair on PartiPrompts.",
        widgets={"unet": {"unet_name": MOSS_ARTIFACT["base"]},
                 "save": {"filename_prefix": "dgx_monarch_moss_image_base_turbo"}}),
    "dgx-monarch-test-moss-image-lora": _testing_spec(
        "dgx-monarch-moss-image-t2i", "MOSS-Image with a LoRA slot",
        _LORA_PURPOSE + " The loader sits between the model loader and Skip Layer "
        "Guidance (DGX Monarch)." + MOSS_TEST_SIMPLE_NOTE, widgets=MOSS_TEST_SIMPLE,
        lora_after=("unet",)),
    "dgx-monarch-test-hunyuan-image-refiner": _testing_spec(
        "dgx-monarch-hunyuan-image",
        "HunyuanImage 2.1 text to image with the refiner",
        "This graph adds the refiner tail the base note describes. The refiner is a "
        "separate checkpoint with its own VAE and its own latent layout, so "
        "it cannot resample the first stage's latent: the pixels come back "
        "through the 2.1 VAE, go out again through the refiner VAE, and "
        "Hunyuan Latent Refiner writes that encode onto both conditionings "
        "while handing back a fresh 32 channel canvas of zeros for the "
        "refiner to fill. noise_augmentation says how much noise the refiner "
        "is told the input carries, and 0.10 is the node default. 4 steps at "
        "cfg 1.0. Both checkpoints use the Worker's one cond slot, so they "
        "swap: each stage loads its own file, the second load drops the "
        "first, and a queue that starts with the base model again reloads "
        "it. Adds hunyuanimage2.1_refiner_fp8_e4m3fn.safetensors in "
        "models/diffusion_models and "
        "hunyuan_image_refiner_vae_fp16.safetensors in models/vae.",
        widgets={"save": {"filename_prefix":
                          "dgx_monarch_hunyuan_image_refiner"}},
        rewire={"save": {"images": ("rdec", 0)}},
        add=(
            # Second checkpoint, same mesh. A graph that samples the base
            # model twice is not a refiner run.
            {"key": "runet", "type": "DGXMonarchUNETLoader", "pos": (1, 1),
             "widgets": {"unet_name":
                         "hunyuanimage2.1_refiner_fp8_e4m3fn.safetensors"},
             "wire": {"mesh": ("init", 0)}},
            {"key": "rvae", "type": "VAELoader", "pos": (0, 3),
             "widgets": {"vae_name":
                         "hunyuan_image_refiner_vae_fp16.safetensors"}},
            {"key": "renc", "type": "VAEEncode", "pos": (6, 1),
             "wire": {"pixels": ("dec", 0), "vae": ("rvae", 0)}},
            {"key": "rlat", "type": "HunyuanRefinerLatent", "pos": (6, 2),
             "widgets": {"noise_augmentation": 0.10},
             "wire": {"positive": ("pos", 0), "negative": ("neg", 0),
                      "latent": ("renc", 0)}},
            {"key": "rks", "type": "DGXMonarchKSampler", "pos": (7, 1),
             "widgets": {"steps": 4, "cfg": 1.0},
             "wire": {"model": ("runet", 0), "positive": ("rlat", 0),
                      "negative": ("rlat", 1), "latent_image": ("rlat", 2)}},
            {"key": "rdec", "type": "VAEDecode", "pos": (8, 1),
             "wire": {"samples": ("rks", 0), "vae": ("rvae", 0)}},
        )),
}


def _serialized(graph: dict) -> str:
    """The text a template file holds: what main writes, and what --check compares."""
    return json.dumps(graph, indent=1)


def _template_membership_drift(out_dir: str, names, cards: bool = True) -> list[str]:
    # Cards are the browser's tile art. The testing-only set never reaches the
    # browser, so it declares no jpg and any jpg found there is drift.
    expected = {
        ".json": {f"{name}.json" for name in names},
        ".jpg": {f"{name}.jpg" for name in names} if cards else set(),
    }
    try:
        entries = set(os.listdir(out_dir))
    except FileNotFoundError:
        return [f"{out_dir} (missing directory)"]
    drift = []
    for suffix, expected_names in expected.items():
        actual_names = {name for name in entries if name.endswith(suffix)}
        drift.extend(
            f"{os.path.join(out_dir, name)} (missing)"
            for name in sorted(expected_names - actual_names)
        )
        drift.extend(
            f"{os.path.join(out_dir, name)} (unexpected)"
            for name in sorted(actual_names - expected_names)
        )
    return drift


@_with_comfy_stubs
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="fail when committed templates differ; do not write")
    parser.add_argument(
        "--output-dir",
        help="template directory (default: repository example_workflows)",
    )
    parser.add_argument(
        "--fixtures-dir",
        help=("fixture directory (default: tests/fixtures/workflows/generated; "
              "with --output-dir, its fixtures/workflows/generated subdirectory)"),
    )
    args = parser.parse_args(argv)
    out_dir = args.output_dir or os.path.join(
        os.path.dirname(__file__), "..", "example_workflows"
    )
    testing_dir = args.fixtures_dir or os.path.join(
        args.output_dir if args.output_dir else os.path.join(
            os.path.dirname(__file__), "..", "tests"),
        TESTING_SUBDIR,
    )
    sets = ((out_dir, TEMPLATES, True), (testing_dir, TESTING_TEMPLATES, False))
    drift = []
    for directory, specs, cards in sets:
        if args.check:
            drift.extend(_template_membership_drift(directory, specs, cards))
        else:
            os.makedirs(directory, exist_ok=True)
        for name, spec in specs.items():
            path = os.path.join(directory, f"{name}.json")
            generated = _serialized(build(spec))
            if args.check:
                # The written text, not the parsed values: Python's == takes
                # true for 1 and 1 for 1.0, which the browser reads apart.
                try:
                    with open(path, encoding="utf-8") as f:
                        committed = f.read()
                except (OSError, UnicodeDecodeError):
                    committed = None
                if committed != generated:
                    drift.append(path)
                continue
            with open(path, "w", encoding="utf-8") as f:
                f.write(generated)
            print(f"wrote {path}")
    if drift:
        print(
            "template drift; regenerate JSON and reconcile declared JSON/JPEG assets:\n  "
            + "\n  ".join(drift),
            file=sys.stderr,
        )
        return 1
    if args.check:
        print(f"templates in sync ({len(TEMPLATES)} shipped, "
              f"{len(TESTING_TEMPLATES)} testing-only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
