"""Every bundled template opens on a reviewed App Mode layout in Studio and ComfyUI.

tools/gen_templates.py writes each template's layout into extra.linearData as
[node id, widget name] pairs and the ids of its save nodes. This module checks
each layout against its template's own graph, never against the generator's
table. It works out from the nodes and wires which inputs the approved rule asks
for, and the layout must list exactly those, in the approved order, apart from
the reviewed exceptions below, each with its reason. Studio inspects every
template against the recorded driver schema, so each entry must also name an
editable input that exists. A template that uses a node class the recording
lacks skips with a reason naming the class, as the bundled-workflow tests do,
until a new schema is recorded (tests/fixtures/studio/README.md).
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

from dgx_monarch.studio.workflows import binding_id, inspect_workflow
from dgx_monarch.topology import sampler_keeps_uncond_at_cfg1

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = sorted((ROOT / "example_workflows").glob("*.json"))
OBJECT_INFO = json.loads((ROOT / "tests/fixtures/studio/object_info_bundled.json").read_text())
# UI-only nodes, which no recording declares.
VIRTUAL = {"Note", "MarkdownNote", "PrimitiveNode", "Reroute"}

# The approved order: the positive prompt, the negative prompt, the seed, the
# image size, steps, cfg, sampler and scheduler, the denoise or strength of an
# edit or upscale, the input media, the LoRA strength and the model file. At
# CFG 1 the negative prompt stays out, unless a cfg_pp sampler still reads it.
ROLES = ("prompt", "negative", "seed", "size", "steps", "cfg", "sampler", "strength",
         "media", "lora", "model")
# Text inputs whose side, positive or negative, the wires decide.
TEXT = {"text", "clip_l", "qwen25_7b", "value"}
# The switches pass their branches on; which side a branch takes is the switch's.
SWITCHES = {"ComfySwitchNode", "ComfySoftSwitchNode"}
# Flux Guidance's guidance is the scale a guidance distilled model reads in
# place of cfg, so it shares the cfg role.
BY_NAME = {"prompt": "prompt", "prompts": "prompt", "negative_prompt": "negative",
           "seed": "seed", "noise_seed": "seed", "width": "size", "height": "size",
           "resolution": "size", "steps": "steps", "cfg": "cfg", "guidance": "cfg",
           "sampler_name": "sampler", "scheduler": "sampler", "denoise": "strength",
           "degrade_sigma": "strength", "strength_model": "lora", "unet_name": "model"}
# Where a stage of a split schedule starts and ends, each with the value that cuts nothing.
# One that cuts belongs beside the step counts, because it has to change with them.
STEP_LIMITS = {"start_at_step": 0, "end_at_step": 10000}
MEDIA = {("LoadImage", "image"), ("LoadImageMask", "image"), ("LoadVideo", "file"),
         ("LoadAudio", "audio")}
# Their inputs stay under All inputs.
LEFT_OUT_NODES = {"DGXMonarchInit", "DGXMonarchSkipLayerGuidance", "VAELoader", "CLIPLoader",
                  "DualCLIPLoader", "CLIPVisionLoader"}
# A graph that reads or writes one of these makes video or sound, not a still image.
VIDEO_OR_SOUND = {"LoadVideo", "LoadAudio", "SaveVideo", "SaveAudioAdvanced"}
# A sampler that takes an image from one of these edits or refines that image.
IMAGE_SOURCES = {"LoadImage", "LoadImageMask", "VAEEncode"}
# Studio's own rule for text that passes through a node (studio/src/textThrough.ts; the shared
# cases in tests/fixtures/studio/text_through_cases.json run through both). Each stock class with
# a text input and a text or conditioning output has a row naming the inputs that hold content
# (tests/fixtures/studio/stock_text_classes.json lists those classes); a text generator's row is
# empty. A class with no row never passes on an input whose name holds a denied word, and passes
# on linked text and multi-line typed text; a node that makes conditioning passes typed one-line
# text too. An entry that ends in "." names a group of inputs that grows.
TEXT_THROUGH = {
    "AceMusicFlashGenerateABC": (), "AddTextPrefix": ("texts", "prefix"),
    "AddTextSuffix": ("texts", "suffix"), "BranchNode": ("autogrow.",),
    "BriaAddObject": (), "BriaEraseByText": (), "BriaExpandImage": ("prompt", "negative_prompt"),
    "BriaImageEditNode": ("prompt", "negative_prompt", "structured_prompt"),
    "BriaImageGenerate": ("prompt", "structured_prompt"), "BriaReplaceImageBackground": ("background.prompt",),
    "BriaReplaceObject": (), "ByteDance2FirstLastFrameNode": ("model.prompt",),
    "ByteDance2ReferenceNodeV2": ("model.prompt",), "ByteDance2TextToVideoNode": ("model.prompt",),
    "ByteDanceCreateImageAsset": (), "ByteDanceCreateVideoAsset": (), "ByteDanceSeedAudio15": ("prompt",),
    "ByteDanceSeedAudio15VideoToAudio": ("prompt",),
    "ByteDanceSeedAudio15VideoTranslation": ("translation.subtitles",), "ByteDanceSeedNode": (),
    "ByteDanceSeedTTS3": ("text",),
    "CLIPTextEncode": ("text",), "CLIPTextEncodeControlnet": ("conditioning", "text"),
    "CLIPTextEncodeFlux": ("clip_l", "t5xxl"), "CLIPTextEncodeHiDream": ("clip_l", "clip_g", "t5xxl", "llama"),
    "CLIPTextEncodeHunyuanDiT": ("bert", "mt5xl"), "CLIPTextEncodeKandinsky5": ("clip_l", "qwen25_7b"),
    "CLIPTextEncodeLumina2": ("user_prompt",), "CLIPTextEncodePixArtAlpha": ("text",),
    "CLIPTextEncodeSD3": ("clip_l", "clip_g", "t5xxl"), "CLIPTextEncodeSDXL": ("text_g", "text_l"),
    "CLIPTextEncodeSDXLRefiner": ("text",), "CameraAngle": (), "CaseConverter": ("string",), "ClaudeNode": (),
    "ComfySoftSwitchNode": ("on_true", "on_false"), "ComfySwitchNode": ("on_true", "on_false"),
    "ElevenLabsSpeechToText": (), "FishAudioSpeechToText": (), "Flux3LayoutPrompt": ("prompt",),
    "GLIGENTextBoxApply": ("conditioning_to", "text"), "GeminiDecisionChoice": (), "GeminiDecisionYesNo": (),
    "GeminiImage2Node": ("prompt",),
    "GeminiImageNode": ("prompt",), "GeminiNanoBanana2": ("prompt",), "GeminiNanoBanana2V2": ("prompt",),
    "GeminiNanoBanana3": ("prompt",),
    "GeminiNode": (), "GeminiNodeV2": (), "GeminiNodeV3": (), "GeminiVideoOmni": ("model.prompt",),
    "GeminiVideoOmniV2": ("model.prompt",), "HeyGenCreateAvatarNode": ("source.prompt",),
    "HeyGenDecisionChoice": (), "HeyGenDecisionYesNo": (), "Ideogram46MagicPrompt": (),
    "IdeogramPImage": ("prompt",), "IdeogramTextToImageApi": ("model.prompt",), "JsonExtractString": ("json_string",),
    "Kling45ImageToVideoNode": ("model.prompt",), "Kling45TextToVideoNode": ("model.prompt",),
    "KlingImage2VideoNode": ("prompt", "negative_prompt"), "KlingLipSyncTextToVideoNode": ("text",),
    "KlingStartEndFrameNode": ("prompt", "negative_prompt"), "KlingTextToVideoNode": ("prompt", "negative_prompt"),
    "LTXVAddGeneratedKeyframes": (), "LTXVGeneratedKeyframesToGuides": (), "LumaRay32ExtendVideoNode": ("prompt",),
    "LumaRay32ImageToVideoNode": ("prompt",), "LumaRay32KeyframesToVideoNode": ("prompt",),
    "LumaRay32TextToVideoNode": ("prompt",), "LumaRay32VideoEditNode": ("prompt",),
    "LumaRay32VideoReframeNode": ("prompt",), "MOSSImageLayoutPrompt": ("prompt",), "MakeTrainingDataset": ("texts",),
    "MergeTextLists": ("texts",), "MeshyImageToModelNode": ("should_texture.texture_prompt",),
    "MeshyMultiImageToModelNode": ("should_texture.texture_prompt",), "MeshyRefineNode": ("texture_prompt",),
    "MeshyTextToModelNode": ("prompt",), "MeshyTextureNode": ("text_style_prompt",),
    "MiniMaxH3ImageConditioning": ("prompt",), "MiniMaxH3ImageToVideo": ("prompt",),
    "MiniMaxH3ReferenceToVideo": ("prompt",), "MiniMaxMusic3TextEncode": ("caption", "lyrics"),
    "MinimaxH3ImageNode": ("prompt",), "MinimaxHailuo03ContextIRNode": (), "OpenAIChatNode": (),
    "OpenAIChatNodeV2": (),
    "OpenRouterLLMNode": (), "PH3ImageConditioning": ("prompt",), "PatinaMaterialExtractNode": ("prompt",),
    "PatinaMaterialNode": ("prompt",), "PhotoMakerEncode": ("text",), "PrimitiveString": ("value",),
    "PrimitiveStringMultiline": ("value",), "QuiverIconsNode": ("subjects", "style_prompt"),
    "RecraftV4TextToImageNode": ("prompt", "negative_prompt"),
    "RecraftV4TextToVectorNode": ("prompt", "negative_prompt"), "RegexExtract": ("string",),
    "RegexReplace": ("string",), "ReplaceText": ("texts",), "SaveConditioning": ("conditioning",),
    "SaveText": ("text",), "ShuffleImageTextDataset": ("texts",), "ShuffleVideoTextDataset": ("texts",),
    "StringConcatenate": ("string_a", "string_b"), "StringFormat": ("values.",), "StringReplace": ("string",),
    "StringSubstring": ("string",), "StringTrim": ("string",), "StripWhitespace": ("texts",), "TencentHyNode": (),
    "TencentTextToModelNode": ("prompt",),
    "TextEncodeAceMusicFlash": ("caption", "lyrics", "abc", "plan_mode.plan"),
    "TextEncodeAceStepAudio": ("tags", "lyrics"),
    "TextEncodeAceStepAudio1.5": ("tags", "lyrics"), "TextEncodeBooguEdit": ("prompt", "negative_prompt"),
    "TextEncodeFibo2": ("prompt", "negative_prompt"), "TextEncodeHunyuanVideo_ImageToVideo": ("prompt",),
    "TextEncodeJoyImageEdit": ("prompt",), "TextEncodeMOSSImageEdit": ("prompt",),
    "TextEncodeMageFlowEdit": ("prompt", "negative_prompt"), "TextEncodeMingImageEdit": ("prompt",),
    "TextEncodeQwenImage21": ("prompt", "negative_prompt"), "TextEncodeQwenImageEdit": ("prompt",),
    "TextEncodeQwenImageEditPlus": ("prompt",), "TextEncodeZImageOmni": ("prompt",), "TextGenerate": (),
    "TextGenerateLTX2Prompt": (), "TextGenerateV2": (), "TextToLowercase": ("texts",), "TextToUppercase": ("texts",),
    "TripoMeshCompleteNode": (), "TripoP1TextToModelNode": ("prompt", "negative_prompt"), "TripoRetopologyNode": (),
    "TripoSmartSegmentNode": (), "TripoTextToModelNode": ("prompt", "negative_prompt"),
    "TripoTextureNode": ("texture_prompt",), "TruncateText": ("texts",), "TypeSafeJevChoice": (),
    "TypeSafeJevYesNo": (), "WanTrackToVideo": (), "WeVisOneDetect": (),
    "YuE2EncodeAceMusicFlashAudioCodes": ("style", "lyrics"), "YuE2GenerateABC": (), "YuE2GenerateMusic": ("style", "lyrics", "abc"),
}
# Words in an input's name that say it shapes or locates the text; a name splits into words at
# "_", dots, digits and capitals, and the words match whatever their case.
DENIED_WORDS = {"system", "pattern", "regex", "find", "replace", "delimiter", "separator", "instruction",
                "instructions", "path", "file", "filename", "url", "folder", "directory", "dir", "key",
                "format", "template"}
WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
# Guiders that sample one conditioning, on an input named `conditioning`: that is the prompt.
ONE_CONDITIONING_GUIDERS = {"BasicGuider", "DGXMonarchBasicGuider"}
# The types of an input that takes whatever its source gives, as an API prompt declares them.
MATCH_TYPES = {"COMFY_MATCHTYPE_V3", "*"}


def carries(node: dict, name: str, multiline: bool | None = None) -> bool:
    """Whether a node passes the text on one of its inputs on into its own output.

    `multiline` is None for text that arrives by link, and for text typed on the node says
    whether the widget's box is multi-line.
    """
    if node["type"] in TEXT_THROUGH:
        return any(name == entry or (entry.endswith(".") and name.startswith(entry))
                   for entry in TEXT_THROUGH[node["type"]])
    if any(word.lower() in DENIED_WORDS for word in WORDS.findall(name)):
        return False
    return (multiline is None or multiline
            or any(output.get("type") == "CONDITIONING" for output in node.get("outputs") or []))


def multiline(kind: str, name: str) -> bool:
    """Whether the recorded schema gives a class's text input a multi-line box."""
    spec = OBJECT_INFO.get(kind, {}).get("input", {})
    found = {**spec.get("required", {}), **spec.get("optional", {})}.get(name) or [None]
    return bool(len(found) > 1 and isinstance(found[1], dict) and found[1].get("multiline"))
# The length of a node that also sets a width and a height: the clip's frame count.
FRAME_COUNT = "frame count"

# The reviewed exceptions. The rule asks for these inputs, and the layouts
# leave them out on purpose: by kind in every template, or one at a time by
# template, node id and input.
OMITTED_KINDS = {
    FRAME_COUNT: ("Frame counts stay under All inputs: several video graphs repeat the count "
                  "on another node that must change with it, such as the LTX audio latent, "
                  "the MiniMax conditioning node and the WanDancer audio encode."),
}
NOISE_FREE = ("The low-noise stage runs with add_noise disabled and a sampler that draws no "
              "noise, so its seed changes nothing.")
DISCARDED_NOISE = ("FlowRVS samples from the encoded frames: its model sampling discards the "
                   "sampler's noise, so the seed changes nothing.")
EMPTY_LATENT = ("The edit samples from an empty latent and takes the reference through its "
                "conditioning, so a denoise below 1 damages the render instead of weakening "
                "the edit.")
KEPT_CAPTION = ("Magic Prompt's seed is fixed, so a new picture seed keeps the caption it wrote; its "
                "own seed stays under All inputs, as the prompt upsamplers' do.")
OWN_SIZE = ("The picture stays at its own size here; another choice resizes the reference and the "
            "result with it, which Snapback cannot put back on the picture.")
EMPTY_CANVAS = ("PiD samples from an empty canvas, so its denoise has nothing to keep; the "
                "layout lists degrade_sigma instead.")
OMITTED = {
    ("dgx-monarch-wan22-t2v", 12, "noise_seed"): NOISE_FREE,
    ("dgx-monarch-wan22-i2v", 14, "noise_seed"): NOISE_FREE,
    ("dgx-monarch-wan-bernini", 13, "noise_seed"): NOISE_FREE,
    ("dgx-monarch-wan-flowrvs", 13, "seed"): DISCARDED_NOISE,
    ("dgx-monarch-flux3-klein-edit", 14, "denoise"): EMPTY_LATENT,
    ("dgx-monarch-flux3-klein-base-edit", 14, "denoise"): EMPTY_LATENT,
    ("dgx-monarch-mage-flow-edit", 8, "denoise"): EMPTY_LATENT,
    ("dgx-monarch-mage-flow-edit-turbo", 8, "denoise"): EMPTY_LATENT,
    ("dgx-monarch-qwen-image21-edit-rgba", 27, "denoise"): EMPTY_LATENT,
    ("dgx-monarch-qwen-image21-edit-mask-rgba", 10, "denoise"): EMPTY_LATENT,
    # MiniMaxH3ImageConditioning hands the sampler a zeroed latent and the reference through
    # the conditioning (comfy_extras/nodes_minimax_h3.py at 0.45.0).
    ("dgx-monarch-minimax-h3-image-edit", 28, "denoise"): EMPTY_LATENT,
    ("dgx-monarch-pid-4k", 13, "denoise"): EMPTY_CANVAS,
    ("dgx-monarch-ideogram46-t2i", 10, "seed"): KEPT_CAPTION,
    ("dgx-monarch-ideogram46-edit", 11, "seed"): KEPT_CAPTION,
    ("dgx-monarch-ideogram46-edit", 15, "resolution"): OWN_SIZE,
}
# The layouts list these inputs although the rule does not ask for them.
ADDED = {
    ("dgx-monarch-pid-4k", 11, "degrade_sigma"): (
        "PiD's degrade_sigma takes the place of the denoise its empty canvas cannot use: it "
        "sets how degraded PiD takes the source to be, and 0 treats the source as clean."),
}


def side(workflow: dict, node_id: int) -> str | None:
    """Whether a text node feeds a positive or a negative socket.

    Walk the CONDITIONING and STRING wires outward from the node, one hop at a
    time, through the inputs that pass the text on (`carries`). The nearest
    socket whose name says positive or negative, or a one-conditioning guider's
    `conditioning`, decides; a tie, or no such socket, gives None. Conditioning
    Zero Out keeps no text, so the walk ends there: a prompt that reaches the
    sampler only through it, as on the Fleet graph, is no prompt.
    """
    nodes = {node["id"]: node for node in workflow["nodes"]}
    frontier, seen = [node_id], {node_id}
    while frontier:
        sides, following = set(), []
        for _link, origin, _slot, target, target_slot, kind in workflow["links"]:
            if origin not in frontier:
                continue
            # Studio's MATCH_TYPES rule, mirrored: an input of a match type, as a switch's branch in
            # an API prompt, takes only a text wire, and a wire typed as a match type counts when
            # the input it feeds takes text or conditioning.
            declared = nodes[target]["inputs"][target_slot].get("type")
            if declared in MATCH_TYPES and kind != "STRING":
                continue
            if kind not in {"CONDITIONING", "STRING"} and not (
                    kind in MATCH_TYPES and declared in {"CONDITIONING", "STRING"}):
                continue
            if nodes[target]["type"] == "ConditioningZeroOut":
                continue
            name = nodes[target]["inputs"][target_slot]["name"]
            if "negative" in name:
                sides.add("negative")
            elif "positive" in name or (name == "conditioning"
                                        and nodes[target]["type"] in ONE_CONDITIONING_GUIDERS):
                sides.add("prompt")
            elif target not in seen and carries(nodes[target], name):
                seen.add(target)
                following.append(target)
        if sides:
            return sides.pop() if len(sides) == 1 else None
        frontier = following
    return None


def upstream(workflow: dict, node_id: int) -> set[int]:
    """Every node whose output reaches this node through the wires."""
    found: set[int] = set()
    pending = [node_id]
    while pending:
        target = pending.pop()
        for _link, origin, _slot, end, _target_slot, _kind in workflow["links"]:
            if end == target and origin not in found:
                found.add(origin)
                pending.append(origin)
    return found


def role(workflow: dict, node: dict, name: str, inputs: set[str]) -> str | None:
    """The approved role of one input, FRAME_COUNT, or None for an input no layout lists.

    `inputs` holds the names of every typed input of the node, wired or not.
    """
    if node["type"] in LEFT_OUT_NODES:
        return None
    if node["type"] == "PrimitiveInt":
        # One number for several nodes takes the role of the inputs it feeds.
        fed = {next(target for target in workflow["nodes"] if target["id"] == end)["inputs"][slot]["name"]
               for _link, origin, _slot, end, slot, _kind in workflow["links"] if origin == node["id"]}
        roles = {BY_NAME.get(target) for target in fed}
        return roles.pop() if len(roles) == 1 else None
    # A text node's content inputs (its TEXT_THROUGH row) whose names say no
    # role, such as Concatenate Text's two strings, take their side from the
    # wires as an encoder's text does. The switches' branches stay out.
    if name in TEXT or (name not in BY_NAME and node["type"] not in SWITCHES
                        and name in TEXT_THROUGH.get(node["type"], ())):
        return side(workflow, node["id"]) if carries(node, name, multiline(node["type"], name)) else None
    if (node["type"], name) in MEDIA:
        return "media"
    if name == "length" and {"width", "height"} <= inputs:
        return FRAME_COUNT
    if name in STEP_LIMITS:
        return None if node["dgxm_widgets"][name] == STEP_LIMITS[name] else "steps"
    return BY_NAME.get(name)


def negative_is_read(workflow: dict) -> bool:
    """Whether a sampler of this graph evaluates the negative prompt at the shipped settings.

    ComfyUI drops that pass at CFG 1, and only a cfg_pp sampler keeps it
    (topology.sampler_keeps_uncond_at_cfg1).
    """
    values = [node.get("dgxm_widgets") or {} for node in workflow["nodes"]]
    scales = [found["cfg"] for found in values if "cfg" in found]
    names = [value for node in workflow["nodes"] if node["type"] != "Note"
             for value in node.get("widgets_values") or [] if isinstance(value, str)]
    return any(scale != 1.0 for scale in scales) or any(map(sampler_keeps_uncond_at_cfg1, names))


def asked_for(workflow: dict, bindings: list[dict]) -> dict[tuple[int, str], str]:
    """The inputs the approved rule asks a layout to list, each with its role.

    It reads the graph alone. A wired input holds no value to edit, so the rule
    never asks for one. The rule asks for a denoise only where it is the
    strength of an edit or an upscale: on a sampler of a still image graph that
    takes an image the graph loads or encodes. degrade_sigma is no denoise, so
    the rule never asks for it.
    """
    nodes = {node["id"]: node for node in workflow["nodes"]}
    rows = [row for row in bindings if row["node_id"] is not None]
    names: dict[int, set[str]] = {}
    for row in rows:
        names.setdefault(int(row["node_id"]), set()).add(row["input_name"])
    still = (not any(node["type"] in VIDEO_OR_SOUND for node in nodes.values())
             and not any({"length", "width", "height"} <= found for found in names.values()))
    asked = {}
    for row in rows:
        node_id, name = int(row["node_id"]), row["input_name"]
        found = role(workflow, nodes[node_id], name, names[node_id])
        if not row["resolved"] or found is None or (found == "negative" and not negative_is_read(workflow)):
            continue
        if found == "strength" and not (
                name == "denoise" and still
                and {nodes[source]["type"] for source in upstream(workflow, node_id)} & IMAGE_SOURCES):
            continue
        asked[(node_id, name)] = found
    return asked


def layout_problems(stem: str, workflow: dict) -> list[str]:
    """Every way a template's layout departs from the rule; empty when it holds."""
    layout = workflow.get("extra", {}).get("linearData") or {}
    entries = [tuple(entry) for entry in layout.get("inputs", [])]
    outputs = list(layout.get("outputs", []))
    if not entries or not outputs:
        return [f"{stem}: the layout lists no input or no output"]
    nodes = {node["id"]: node for node in workflow["nodes"]}
    inspection = inspect_workflow(workflow, OBJECT_INFO)
    problems = [f"{stem}: {error}" for error in inspection["errors"]]
    rows = [row for row in inspection["bindings"] if row["node_id"] is not None]
    by_key = {(int(row["node_id"]), row["input_name"]): row for row in rows}
    names: dict[int, set[str]] = {}
    for node_id, name in by_key:
        names.setdefault(node_id, set()).add(name)

    # Each entry names an editable input that exists, and Studio shows exactly
    # those entries as prominent, in layout order.
    if len(set(entries)) != len(entries):
        problems.append(f"{stem}: the layout lists an input twice")
    for node_id, name in entries:
        if not by_key.get((node_id, name), {}).get("resolved"):
            problems.append(f"{stem}: {node_id}.{name} is no editable input of the graph")
    expected = [binding_id(workflow["id"], str(node_id), name) for node_id, name in entries]
    prominent = [row["id"] for row in sorted((row for row in inspection["bindings"] if row["prominent"]),
                                             key=lambda row: row["order"])]
    if prominent != expected:
        problems.append(f"{stem}: Studio shows {prominent} as prominent, not the layout's {expected}")

    # Only approved inputs, in the approved order, starting with prompt text.
    roles = [role(workflow, nodes[node_id], name, names.get(node_id, set())) if node_id in nodes else None
             for node_id, name in entries]
    for (node_id, name), found in zip(entries, roles, strict=True):
        if found not in ROLES:
            problems.append(f"{stem}: {node_id}.{name} has no approved role")
    ranks = [ROLES.index(found) for found in roles if found in ROLES]
    if ranks != sorted(ranks):
        problems.append(f"{stem}: the roles run out of order: {roles}")
    first = by_key.get(entries[0], {})
    if roles[0] != "prompt" or (first.get("schema") or {}).get("type") != "STRING":
        problems.append(f"{stem}: the layout does not start with prompt text")

    # Exactly the inputs the rule asks for, apart from the reviewed exceptions.
    asked = asked_for(workflow, rows)
    listed = set(entries)
    omitted = {(node_id, name) for (template, node_id, name) in OMITTED if template == stem}
    omitted |= {key for key, found in asked.items() if found in OMITTED_KINDS}
    added = {(node_id, name) for (template, node_id, name) in ADDED if template == stem}
    for node_id, name in sorted(set(asked) - listed - omitted):
        problems.append(f"{stem}: the rule asks for {nodes[node_id]['type']} input "
                        f"{node_id}.{name}, and the layout leaves it out")
    for node_id, name in sorted(listed - set(asked) - added):
        problems.append(f"{stem}: the layout lists {node_id}.{name}, which the rule does not ask for")
    for node_id, name in sorted(listed & omitted):
        problems.append(f"{stem}: the layout lists {node_id}.{name}, which an exception leaves out")
    for node_id, name in sorted(omitted - set(asked)):
        problems.append(f"{stem}: the exception for {node_id}.{name} names an input the rule does not ask for")
    for node_id, name in sorted(added - listed):
        problems.append(f"{stem}: the layout leaves out {node_id}.{name}, which an exception adds")
    for node_id, name in sorted(added & set(asked)):
        problems.append(f"{stem}: the exception adding {node_id}.{name} names an input the rule asks for")

    # The app view shows every file the template saves, and nothing else.
    saves = sorted(node_id for node_id, node in nodes.items() if node["type"].startswith("Save"))
    if sorted(outputs) != saves:
        problems.append(f"{stem}: the outputs are {sorted(outputs)}, not the save nodes {saves}")
    if not all(row["resolved"] for row in inspection["outputs"]):
        problems.append(f"{stem}: an output does not resolve")
    return problems


def _template(stem: str) -> dict:
    return json.loads((ROOT / "example_workflows" / f"{stem}.json").read_text())


def _skip_unrecorded(stem: str, workflow: dict) -> None:
    """Skip a template whose node classes the recorded schema lacks, naming them."""
    missing = sorted({node["type"] for node in workflow["nodes"]} - set(OBJECT_INFO) - VIRTUAL)
    if missing:
        pytest.skip(f"{stem}: the recorded schema lacks node classes {', '.join(missing)}; record a "
                    "new /object_info and rebuild the fixture as tests/fixtures/studio/README.md "
                    "(Recording a new driver schema) says")


def test_the_template_folder_is_not_empty():
    # The parametrized checks pass on an empty folder, so this one fails on it.
    assert TEMPLATES


@pytest.mark.parametrize("path", TEMPLATES, ids=[path.stem for path in TEMPLATES])
def test_template_opens_on_its_app_mode_layout(path: Path):
    workflow = json.loads(path.read_text())
    _skip_unrecorded(path.stem, workflow)
    assert layout_problems(path.stem, workflow) == []


@pytest.mark.parametrize("path", TEMPLATES, ids=[path.stem for path in TEMPLATES])
def test_dropping_any_entry_fails_the_check(path: Path):
    """Each entry is needed: drop any one, and the check names it.

    This covers a layout that drops its seed, its negative prompt or its input
    image but keeps its positive prompt.
    """
    workflow = json.loads(path.read_text())
    _skip_unrecorded(path.stem, workflow)
    for index, (node_id, name) in enumerate(workflow["extra"]["linearData"]["inputs"]):
        mutated = copy.deepcopy(workflow)
        del mutated["extra"]["linearData"]["inputs"][index]
        problems = layout_problems(path.stem, mutated)
        assert any(f" {node_id}.{name}" in problem for problem in problems), (node_id, name, problems)


@pytest.mark.parametrize(("stem", "entry"), [
    ("dgx-monarch-chroma-t2i", (7, "batch_size")),
    ("dgx-monarch-chroma-t2i", (9, "vae_name")),
    ("dgx-monarch-chroma-t2i", (8, "denoise")),
    ("dgx-monarch-wan-t2v", (8, "length")),
    ("dgx-monarch-lora-low-rss", (9, "lora_name")),
    ("dgx-monarch-wan22-t2v", (12, "noise_seed")),
], ids=["batch-size", "vae-file", "text-to-image-denoise", "frame-count", "lora-file",
        "noise-free-seed"])
def test_listing_an_input_the_rule_leaves_out_fails_the_check(stem: str, entry: tuple[int, str]):
    workflow = _template(stem)
    inputs = workflow["extra"]["linearData"]["inputs"]
    inputs.insert(len(inputs) - 1, list(entry))
    problems = layout_problems(stem, workflow)
    assert any(f" {entry[0]}.{entry[1]}" in problem for problem in problems), problems


def test_every_exception_names_a_template_and_its_reason_holds_in_the_graph():
    # layout_problems checks that each exception names an input of its
    # template; this test checks the template exists and the reason is true.
    stems = {path.stem for path in TEMPLATES}
    for (stem, node_id, _name), reason in {**OMITTED, **ADDED}.items():
        assert stem in stems, stem
        workflow = _template(stem)
        node = next(node for node in workflow["nodes"] if node["id"] == node_id)
        if reason == NOISE_FREE:
            assert node["dgxm_widgets"]["add_noise"] == "disable", (stem, node_id)
            # An ancestral or SDE sampler would draw noise from the seed at each step.
            assert node["dgxm_widgets"]["sampler_name"] in {"euler", "res_multistep"}, (stem, node_id)
        if reason == DISCARDED_NOISE:
            assert node["dgxm_widgets"]["sampler_name"] == "euler", (stem, node_id)
        if reason == KEPT_CAPTION:
            assert node["type"] == "Ideogram46MagicPrompt" and "fixed" in node["widgets_values"], (stem, node_id)
        if reason == OWN_SIZE:
            assert node["widgets_values"] == ["keep resolution"], (stem, node_id)
            assert any(item["type"] == "Ideogram46Snapback" for item in workflow["nodes"]), stem
        if reason in (EMPTY_LATENT, EMPTY_CANVAS):
            # The sampler's latent comes from no VAE Encode, so it holds no image.
            slot = next(index for index, socket in enumerate(node["inputs"])
                        if socket["name"] == "latent_image")
            source = next(origin for _link, origin, _slot, target, target_slot, _kind in workflow["links"]
                          if (target, target_slot) == (node_id, slot))
            latent = next(item for item in workflow["nodes"] if item["id"] == source)
            assert latent["type"] != "VAEEncode", (stem, latent["type"])
            if latent["type"] == "LatentMultiply":
                assert latent["widgets_values"] == [0.0], (stem, latent["widgets_values"])


def test_side_follows_conditioning_wires_to_the_sampler_socket():
    # The Flux 2 prompt reaches the sampler through Flux Guidance, and its
    # Conditioning Zero Out copy is the negative; the walk ends at the zero
    # out, so the text is the positive prompt.
    workflow = _template("dgx-monarch-flux2-t2i")
    by_type = {node["type"]: node["id"] for node in workflow["nodes"]}
    assert side(workflow, by_type["CLIPTextEncode"]) == "prompt"
    wan = _template("dgx-monarch-wan-t2v")
    texts = [node["id"] for node in wan["nodes"] if node["type"] == "CLIPTextEncode"]
    assert [side(wan, node_id) for node_id in texts] == ["prompt", "negative"]
    # The Fleet sampler takes its prompts itself; its text encode only feeds
    # the zeroed negative, so it is no prompt.
    fleet = _template("dgx-monarch-fleet")
    encode = next(node["id"] for node in fleet["nodes"] if node["type"] == "CLIPTextEncode")
    assert side(fleet, encode) is None


@pytest.fixture(scope="module")
def generator():
    original = list(sys.path)
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import gen_templates
    finally:
        sys.path[:] = original
    return gen_templates


def test_every_shipped_template_has_a_layout_and_no_testing_graph_does(generator):
    assert set(generator.APP_MODE) == set(generator.TEMPLATES)
    assert all("app_mode" in spec for spec in generator.TEMPLATES.values())
    assert not any("app_mode" in spec for spec in generator.TESTING_TEMPLATES.values())


@pytest.mark.parametrize(("inputs", "outputs", "error", "message"), [
    (["nope.text"], ["save"], KeyError, "names no node"),
    (["pos.prompt"], ["save"], KeyError, "has no widget 'prompt'"),
    (["ks.control_after_generate"], ["save"], KeyError, "has no widget"),
    (["init.topology"], ["save"], ValueError, "stays under All inputs"),
    (["clip.clip_name1"], ["save"], ValueError, "stays under All inputs"),
    (["pos.text", "pos.text"], ["save"], ValueError, "listed twice"),
    (["pos.text"], ["dec"], ValueError, "not a save node"),
    ([], ["save"], ValueError, "at least one input"),
], ids=["missing-node", "missing-widget", "control-widget", "init", "text-encoder",
        "repeat", "not-a-save", "empty"])
def test_build_refuses_a_layout_the_graph_cannot_show(generator, inputs, outputs, error, message):
    spec = {**generator.TEMPLATES["dgx-monarch-quickstart"],
            "app_mode": {"inputs": inputs, "outputs": outputs}}
    with pytest.raises(error, match=message):
        generator.build(spec)


def test_build_refuses_a_wired_widget_and_an_unknown_role(generator):
    # The MOSS-Image layout graph wires its JSON into CLIP Text Encode's text.
    spec = {**generator.TEMPLATES["dgx-monarch-moss-image-layout-t2i"],
            "app_mode": {"inputs": ["pos.text"], "outputs": ["save"]}}
    with pytest.raises(ValueError, match="is wired"):
        generator.build(spec)
    with pytest.raises(KeyError, match="colour"):
        generator._layout({"colour": ("pos.text",)})


SHARED_CASES = json.loads((ROOT / "tests/fixtures/studio/text_through_cases.json").read_text())


def test_the_text_through_rule_is_studios_own():
    """The walk above follows text as Studio names fields, so the two rules must not drift.

    The rows, quoted class names included, the denied words, the pattern that splits a name into
    words, the guiders and the match types are compared, and the shared cases, which
    studio/src/textThrough.test.ts runs through Studio's `carries`, run through this one.
    """
    source = (ROOT / "studio/src/textThrough.ts").read_text()
    presentation = (ROOT / "studio/src/fieldPresentation.ts").read_text()
    table = re.search(r"const TEXT_THROUGH: Record<string, readonly string\[\]> = \{(.*?)\n\};", source, re.S)
    denied = re.search(r"const DENIED_WORDS = new Set\(\[(.*?)\]\);", source, re.S)
    words = re.search(r"const WORDS = /(.*?)/g;", source)
    guiders = re.search(r"const ONE_CONDITIONING_GUIDERS = new Set\(\[(.*?)\]\);", presentation, re.S)
    matches = re.search(r"const MATCH_TYPES = new Set\(\[(.*?)\]\);", presentation, re.S)
    assert table and denied and words and guiders and matches, \
        "a rule table moved in textThrough.ts or fieldPresentation.ts"
    assert set(re.findall(r"'([^']+)'", matches.group(1))) == MATCH_TYPES
    rows = {key.strip(): tuple(re.findall(r"'([^']+)'", values))
            for key, values in re.findall(r"""['"]?([\w .-]+?)['"]?: \[([^\]]*)\]""", table.group(1))}
    assert len(rows) == table.group(1).count(": ["), "a row the pattern cannot read"
    assert rows == TEXT_THROUGH
    assert set(re.findall(r"'([^']+)'", denied.group(1))) == DENIED_WORDS
    assert len(re.findall(r"'([^']+)'", denied.group(1))) == len(DENIED_WORDS)
    assert words.group(1) == WORDS.pattern
    assert set(re.findall(r"'([^']+)'", guiders.group(1))) == ONE_CONDITIONING_GUIDERS
    cases = SHARED_CASES["cases"]
    assert len(cases) == 71
    for case in cases:
        node = {"type": case["class"], "outputs": [{"type": kind} for kind in case["outputs"]]}
        # A typed box the schema gives no multiline flag is a one-line box here.
        typed = None if "typed" not in case else case["typed"] == "multiline"
        assert carries(node, case["input"], typed) is case["carries"], case


def _reading_graph(nodes: dict) -> dict:
    """One shared reading's graph as a workflow: nodes with named, declared sockets, and links typed
    by the output they leave."""
    graph, links = [], []
    for node_id, (kind, outputs, inputs) in nodes.items():
        sockets = []
        for name, value in inputs.items():
            link, declared = None, "STRING"
            if isinstance(value, list):
                source, slot, declared = value
                link = len(links) + 1
                links.append([link, int(source), slot, int(node_id), len(sockets), nodes[source][1][slot]])
            sockets.append({"name": name, "link": link, "type": declared})
        graph.append({"id": int(node_id), "type": kind, "inputs": sockets,
                      "outputs": [{"type": output} for output in outputs]})
    return {"nodes": graph, "links": links}


def test_the_ruled_readings_hold_in_the_layout_checks_walk():
    """Each ruled reading in the shared file, through `side` and the typed input's `carries`.

    studio/src/textThrough.test.ts runs the same graphs through Studio's graphRoles. The walk
    here has no role named by input, which no reading needs.
    """
    readings = SHARED_CASES["readings"]
    assert [reading["rule"] for reading in readings] == [
        "Soft Switch", "Pack Join Text", "wildcard_text", "positive", "row 5", "P1", "P1b", "P2", "P2b",
        "P3", "P3b", "P4", "P5r", "P6", "P7", "P8", "P10", "P11", "P12", "P13", "encoder system_prompt",
        "X2", "S3", "R1"]
    for reading in readings:
        workflow = _reading_graph(reading["nodes"])
        nodes = {node["id"]: node for node in workflow["nodes"]}
        found = {}
        for node_id, (_kind, _outputs, inputs) in reading["nodes"].items():
            node = nodes[int(node_id)]
            for name, value in inputs.items():
                if isinstance(value, str):
                    passes = carries(node, name, value == "multiline")
                    found[f"{node_id}.{name}"] = side(workflow, node["id"]) if passes else None
        assert found == reading["roles"], reading["rule"]


# Row entries that name no text input: the conditioning a node adds to or passes on, a group of
# inputs that grows, and a switch's branches, whose sockets take any type.
NOT_TEXT = {("CLIPTextEncodeControlnet", "conditioning"), ("GLIGENTextBoxApply", "conditioning_to"),
            ("SaveConditioning", "conditioning"), ("StringFormat", "values."), ("BranchNode", "autogrow."),
            ("ComfySwitchNode", "on_true"), ("ComfySwitchNode", "on_false"),
            ("ComfySoftSwitchNode", "on_true"), ("ComfySoftSwitchNode", "on_false")}


def test_every_stock_text_class_has_a_row():
    """A stock class the recording lists with a text input and a text or conditioning output
    needs a row, read from its source, and a row names only inputs the class has."""
    classes = json.loads((ROOT / "tests/fixtures/studio/stock_text_classes.json").read_text())["classes"]
    assert sorted(set(classes) - set(TEXT_THROUGH)) == []
    for kind, row in TEXT_THROUGH.items():
        for entry in row:
            assert entry in classes.get(kind, {}) or (kind, entry) in NOT_TEXT, (kind, entry)
    # Only the switches and Branch, whose outputs take any type, have a row outside the list.
    assert sorted(set(TEXT_THROUGH) - set(classes)) == ["BranchNode", "ComfySoftSwitchNode", "ComfySwitchNode"]


def test_the_soft_switch_graph_live_lists_passes_its_branches():
    # ComfyUI 0.45.0 does not register ComfySoftSwitchNode; nodes/graph_live.py lists it with the
    # If/Else switch, and both pass on exactly the branches it names.
    from dgx_monarch.nodes.graph_live import BRANCH_INPUTS, SWITCH_CLASSES

    for kind in SWITCH_CLASSES:
        node = {"type": kind, "outputs": [{"type": "STRING"}]}
        assert set(TEXT_THROUGH[kind]) == BRANCH_INPUTS
        assert not carries(node, "switch")
