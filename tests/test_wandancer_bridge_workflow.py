"""Shape pins for the WanDancer global-to-local bridge workflow fixture.

CPU only: valid JSON with the API-format envelope, only allowlisted stock and
Monarch node classes, no `reference_latent` input, and two sampler stages
joined by stock nodes. It never submits the graph or touches hardware.
"""
import json
import os

from workflow_pin_helpers import assert_uses_only_known_node_classes, load_workflow_prompt

HERE = os.path.dirname(os.path.abspath(__file__))
WORKFLOW = os.path.join(
    HERE, "fixtures", "workflows", "wandancer_global_local_uly2_api.json"
)

# Every class_type the fixture may reference: dgx-monarch mesh and sampler
# nodes plus the stock ComfyUI nodes in docs/MODELS.md's WanDancer two-pass
# contract. This is the fixture's allowlist, not a node registry: add a node
# here only when the fixture uses it.
_KNOWN_CLASS_TYPES = frozenset({
    "DGXMonarchInit",
    "DGXMonarchUNETLoader",
    "DGXMonarchKSampler",
    "CLIPLoader",
    "CLIPTextEncode",
    "VAELoader",
    "VAEDecode",
    "LoadAudio",
    "WanDancerEncodeAudio",
    "WanDancerVideo",
    "WanDancerPadKeyframesList",
    "SaveImage",
    # The global prompt and the frame-rate phrase, joined as the shipped
    # template and ComfyUI's own graph join them.
    "StringConcatenate",
    # Required image conditioning (2026-07-28): WanDancer produces
    # non-finite latents without start_image + clip_vision_output.
    "CLIPVisionLoader",
    "LoadImage",
    "CLIPVisionEncode",
})


def _load_prompt() -> dict:
    return load_workflow_prompt(WORKFLOW)


def test_wandancer_bridge_workflow_is_valid_json_with_meta_envelope():
    _load_prompt()


def test_the_global_stage_prompt_carries_the_frame_rate_phrase():
    # The shipped recipe, as ComfyUI's own graph: Concatenate Text joins the
    # global prompt and the global audio encode's fps_string with a space; the
    # local stage's prompt carries no frame rate.
    prompt = _load_prompt()
    by_class = {}
    for key, node in prompt.items():
        by_class.setdefault(node["class_type"], []).append(key)
    global_video, local_video = sorted(by_class["WanDancerVideo"], key=int)
    encode = prompt[global_video]["inputs"]["positive"][0]
    joined, slot = prompt[encode]["inputs"]["text"]
    assert (prompt[joined]["class_type"], slot) == ("StringConcatenate", 0)
    audio = prompt[global_video]["inputs"]["audio_encoder_output"][0]
    assert prompt[joined]["inputs"]["string_b"] == [audio, 1]
    assert prompt[joined]["inputs"]["delimiter"] == " "
    local = prompt[local_video]["inputs"]["positive"][0]
    assert isinstance(prompt[local]["inputs"]["text"], str) and local != encode


def test_the_usage_note_names_every_node_comfy_runs_once_a_segment():
    # ComfyUI runs every node downstream of a list output once per item, so
    # the range the note gives ends at the last of them, the per-segment save.
    with open(WORKFLOW, encoding="utf-8") as fh:
        usage = json.load(fh)["_meta"]["usage"]
    prompt = _load_prompt()
    (pad,) = [key for key, node in prompt.items()
              if node["class_type"] == "WanDancerPadKeyframesList"]
    downstream, frontier = set(), {pad}
    while frontier:
        frontier = {key for key, node in prompt.items() for value in node["inputs"].values()
                    if isinstance(value, list) and value and value[0] in frontier} - downstream
        downstream |= frontier
    ids = sorted(downstream, key=int)
    assert ids == [str(index) for index in range(int(ids[0]), int(ids[-1]) + 1)]
    assert prompt[ids[-1]]["class_type"] == "SaveImage"
    assert f"nodes '{ids[0]}' through '{ids[-1]}' once per emitted segment" in usage


def test_wandancer_bridge_workflow_uses_only_known_node_classes():
    assert_uses_only_known_node_classes(_load_prompt(), _KNOWN_CLASS_TYPES)


def test_wandancer_bridge_workflow_never_wires_reference_latent():
    prompt = _load_prompt()
    for node_id, node in prompt.items():
        assert "reference_latent" not in node["inputs"], (
            f"node {node_id!r} wires reference_latent, which the WanDancer "
            "adapter typed-rejects (src/dgx_monarch/adapters/wan_variants.py)"
        )


def test_wandancer_bridge_workflow_has_two_sampler_stages_bridged_by_stock_nodes():
    prompt = _load_prompt()
    samplers = [
        node_id for node_id, node in prompt.items()
        if node["class_type"] == "DGXMonarchKSampler"
    ]
    assert len(samplers) == 2, "expected one global-stage and one local-stage sampler"

    decodes = [
        node_id for node_id, node in prompt.items()
        if node["class_type"] == "VAEDecode"
    ]
    assert len(decodes) == 2, "expected one decode per sampler stage"

    pad_keyframes = [
        node_id for node_id, node in prompt.items()
        if node["class_type"] == "WanDancerPadKeyframesList"
    ]
    assert len(pad_keyframes) == 1, "expected exactly one keyframe-bridge node"
