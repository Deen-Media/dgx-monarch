"""Shape pins for the WanDancer global-to-local bridge workflow fixture.

CPU only: valid JSON with the API-format envelope, the shipped template's own
graph, only allowlisted stock and Monarch node classes, no `reference_latent`
input, and two sampler stages joined by stock nodes. It never submits the graph
or touches hardware.
"""
import json
import os
import sys
from pathlib import Path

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
    "DGXMonarchModelSamplingSD3",
    "DGXMonarchKSampler",
    "CLIPLoader",
    "CLIPTextEncode",
    "VAELoader",
    "VAEDecode",
    "LoadAudio",
    "WanDancerEncodeAudio",
    "WanDancerVideo",
    "WanDancerPadKeyframesList",
    # One picture a latent frame of the global stage, and the first of a segment.
    "LatentCutToBatch",
    "ImageFromBatch",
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


def test_the_fixture_is_the_shipped_templates_graph():
    """Node for node and link for link. Its own are the preset, the seed, the segment count and the names
    of files that need not exist."""
    root = Path(HERE).parent
    sys.path.insert(0, str(root / "tools"))
    try:
        import gen_templates
    finally:
        sys.path.remove(str(root / "tools"))
    own = {"seed", "num_segments", "image", "audio", "filename_prefix"}
    page_only = {"control_after_generate", "audioUI", "upload"}
    doc = json.loads((root / "example_workflows" / "dgx-monarch-wandancer.json").read_text(encoding="utf-8"))
    links = {link[0]: [str(link[1]), link[2]] for link in doc["links"]}
    prompt = _load_prompt()
    shipped = {str(node["id"]): node for node in doc["nodes"] if node["type"] != "Note"}
    assert set(prompt) == set(shipped)
    for key, node in shipped.items():
        inputs = prompt[key]["inputs"]
        assert prompt[key]["class_type"] == node["type"], key
        wired = {row["name"]: links[row["link"]] for row in node.get("inputs", []) if row.get("link") is not None}
        assert {name: value for name, value in inputs.items() if isinstance(value, list)} == wired, key
        if node["type"] == "DGXMonarchInit":
            assert inputs == {"topology": "uly2", "mode": "cluster"}
            continue
        names = gen_templates._widget_names(node["type"])
        widgets = dict(zip(names, node.get("widgets_values") or [], strict=True))
        assert set(inputs) == (set(widgets) - page_only) | set(wired), key
        for name in set(widgets) - page_only - set(wired) - own:
            assert inputs[name] == widgets[name], (key, name)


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

    # The bridge itself: the global stage's decoded frames become the keyframes the local stage starts from.
    def source(node_id, name):
        return prompt[node_id]["inputs"][name][0]

    (pad,) = pad_keyframes
    cut = source(source(pad, "images"), "samples")
    assert prompt[cut]["class_type"] == "LatentCutToBatch"
    global_sampler = source(cut, "samples")
    (local_sampler,) = set(samplers) - {global_sampler}
    local_video = source(local_sampler, "latent_image")
    assert [prompt[local_video]["inputs"][name] for name in ("start_image", "mask")] == [[pad, 0], [pad, 1]]
    assert source(global_sampler, "latent_image") != local_video
    (save,) = [node_id for node_id, node in prompt.items() if node["class_type"] == "SaveImage"]
    assert source(source(save, "images"), "samples") == local_sampler
    # Each stage samples a checkpoint of its own.
    shifted = source(global_sampler, "model")
    assert "_global_" in prompt[source(shifted, "model")]["inputs"]["unet_name"]
    assert "_local_" in prompt[source(local_sampler, "model")]["inputs"]["unet_name"]
