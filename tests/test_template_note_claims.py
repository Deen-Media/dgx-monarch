"""What a template Note says about the identity gate and FSDP matches the code.

The gate: the first-use gate compares renders on the graph's own mesh and
topology, never a stock single-GPU load (nodes/gate_ceremony.py,
nodes/gate_cross_mode.py). Which renders reach it is set by the two switches
below, AUTO_GATED_KINDS and DUAL_MODEL_AUTO_GATES: since 1.5 every sampler
kind does (auto_gate.auto_gate_context), and a dual-model render proves both of
its models (nodes/gate_dual.py). Each graph's Note must say the sentence for its
own sampler. Since 1.5 a graph the driver proves has nothing to compare
(nodes/gate_nothing_to_gate.py) says so instead, and runs no proof render.

FSDP: the launch contract shards bf16, fp16, fp8 and int8 files and refuses
block-scaled ones (adapters/fsdp.py), a LoRA there needs lora_low_rss and a
file that is not comfy-kitchen quantized (adapters/fsdp_lora_admission.py),
and Anima's llm_adapter stays replicated outside the collective
(adapters/fsdp_islands.py). No Note may say otherwise.

Sizes: a width, height or length a Note names is one the ComfyUI browser keeps
when it is typed, each CogVideoX length gives an even latent count, and a clip's
seconds are its frames over its rate.

Nodes: what a note says about a node the graph leaves out, or about a further
chunk to queue, is what that node and the driver's checks do. CPU only.
"""
from __future__ import annotations

import inspect
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.adapters import fsdp as fsdp_adapter
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.adapters.fsdp_islands import OUTSIDE_FORWARD_MODULE_ATTRS
from dgx_monarch.adapters.fsdp_lora_admission import refuse_unless_fsdp_lora_admits
from dgx_monarch.nodes import auto_gate, common, model_patch_preflight, samplers
from dgx_monarch.nodes.render_validation import validate_render_topology
from dgx_monarch.skip_layer_guidance import skip_layer_guidance_refusal_reason
from dgx_monarch.studio.inventory import load_inventory
from dgx_monarch.topology import topology_from_preset

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = sorted((ROOT / "example_workflows").glob("*.json"))
sys.path.insert(0, str(ROOT / "tools"))
try:
    import gen_templates
finally:
    sys.path.remove(str(ROOT / "tools"))

# The request kind each sampler node sends to run_render; the pin below reads
# it from each node's source.
REQUEST_KIND = {"DGXMonarchKSampler": "ksampler",
                "DGXMonarchKSamplerAdvanced": "ksampler_advanced",
                "DGXMonarchSamplerCustom": "custom"}


def _doc(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _note(doc: dict) -> str:
    return " ".join(str(value) for node in doc["nodes"] if node["type"] == "Note"
                    for value in node.get("widgets_values") or [])


def _samplers(doc: dict) -> set[str]:
    return {node["type"] for node in doc["nodes"]} & set(REQUEST_KIND)


def _dual(doc: dict) -> bool:
    return any(node["type"] == "DGXMonarchUncondUNETLoader" for node in doc["nodes"])


def test_each_sampler_node_sends_the_request_kind_this_table_names():
    for name, kind in REQUEST_KIND.items():
        source = inspect.getsource(getattr(samplers, name).sample)
        assert f'"kind": "{kind}"' in source, name


# ---- Which renders reach the first-use gate -------------------------------
# These two switches hold what the runtime gates, and every claim in this
# section reads them. Since 1.5 both are on: the code pins require the gate to
# reach Sampler Custom and dual-model requests, the eight graphs those used to
# leave out carry GATE, the Identity Gate Note has no Sampler Custom sentence,
# and MODELS.md and TROUBLESHOOTING.md hold none of the lines below.
AUTO_GATED_KINDS = frozenset({"ksampler", "ksampler_advanced", "custom"})
DUAL_MODEL_AUTO_GATES = True
# Doc sentences that hold only while a switch is off, with the switch they follow.
NO_GATE_SENTENCES = (
    ("custom", "example_workflows/dgx-monarch-identity-gate.json",
     "Sampler Custom graphs never do, so this node is how they earn slab and low-RSS residency"),
    ("custom", "docs/TROUBLESHOOTING.md",
     "Single-model custom samplers require the explicit Identity Gate node."),
    ("dual", "docs/TROUBLESHOOTING.md",
     "Dual-model custom requests are always dispatched with both residency optimizations off"),
    ("dual", "docs/MODELS.md", "This dual-model graph runs no identity gate"),
)


def _switch_on(name: str) -> bool:
    return "custom" in AUTO_GATED_KINDS if name == "custom" else DUAL_MODEL_AUTO_GATES


def _auto_gated(doc: dict) -> bool:
    """Whether a render of this graph reaches the first-use gate under the switches above."""
    kinds = {REQUEST_KIND[name] for name in _samplers(doc)}
    return bool(kinds & AUTO_GATED_KINDS) and (DUAL_MODEL_AUTO_GATES or not _dual(doc))


def _gate_rig(monkeypatch):
    """A first_use Init whose levers are risky; ensure_live marks that the kind check passed."""
    class PastTheKindCheck(Exception):
        pass

    def reached(_handle):
        raise PastTheKindCheck

    monkeypatch.setattr(common, "ensure_live", reached)
    mesh = SimpleNamespace(auto_gate="first_use", handle=object(), worker_args={})
    return SimpleNamespace(mesh=mesh, loras=({"name": "lora"},), unet_name="m.safetensors"), PastTheKindCheck


@pytest.mark.parametrize("kind", sorted(REQUEST_KIND.values()))
def test_the_first_use_gate_reaches_exactly_the_switched_kinds(monkeypatch, kind):
    model, past = _gate_rig(monkeypatch)
    if kind in AUTO_GATED_KINDS:
        with pytest.raises(past):
            auto_gate.auto_gate_context(model, kind)
    else:
        assert auto_gate.auto_gate_context(model, kind) is None


def test_a_dual_model_request_follows_its_switch(monkeypatch):
    model, past = _gate_rig(monkeypatch)
    request = {"kind": "custom", "uncond_model": {"unet_name": "u.safetensors"}}
    try:
        verdict = auto_gate.maybe_auto_gate(model, request, {}, 7.0, 20)
    except past:
        verdict = None  # it went on to read the gate context
    if DUAL_MODEL_AUTO_GATES:
        assert verdict != "DUAL_MODEL_STOCK"
    else:
        assert verdict == "DUAL_MODEL_STOCK"


@pytest.mark.parametrize("path", SHIPPED, ids=lambda path: path.stem)
def test_a_note_states_the_gate_its_own_sampler_gets(path):
    doc = _doc(path)
    note = _note(doc)
    custom = getattr(gen_templates, "GATE_CUSTOM", None)
    dual = getattr(gen_templates, "GATE_DUAL", None)
    kinds = {REQUEST_KIND[name] for name in _samplers(doc)}
    if _auto_gated(doc) or not kinds:
        # Gated, or no listed sampler (Fleet, the Identity Gate graph): neither sentence.
        assert not [text for text in (custom, dual) if text and text in note]
    elif _dual(doc):
        assert dual and dual in note
        assert gen_templates.GATE not in note and not (custom and custom in note)
    else:
        assert custom and custom in note
        assert gen_templates.GATE not in note
    # The automatic gate is promised only where a render reaches it.
    if ("runs the identity gate" in note or gen_templates.GATE in note
            or gen_templates.GATE_NOTHING in note):
        assert _auto_gated(doc)


def test_the_nothing_to_compare_marks_name_every_slab_vouched_family():
    """GATE_NOTHING stands only where nodes/gate_nothing_to_gate.py skips the proof renders."""
    from dgx_monarch.capacity_fit import SLAB_VOUCHED_FAMILIES

    assert set(gen_templates.VOUCHED_CHECKPOINT_MARKS) == set(SLAB_VOUCHED_FAMILIES)
    sentence = gen_templates.GATE_NOTHING
    assert "nothing to compare" in sentence and "no proof render" in sentence
    assert "runs the identity gate" not in sentence


def test_every_shipped_graph_the_driver_reads_as_nothing_to_compare_says_so():
    """The converse: no qualifying graph still promises proof renders."""
    stale = []
    for name, spec in gen_templates.TEMPLATES.items():
        if not gen_templates._nothing_to_compare(spec):
            continue
        note = _note(_doc(ROOT / "example_workflows" / f"{name}.json"))
        if gen_templates.GATE in note or "runs the identity gate" in note:
            stale.append(name)
    assert stale == []


def test_the_krea2_note_ties_only_the_latent_check_to_no_vae():
    # Two identical latents decode alike through any one VAE, so a cross-rank
    # latent check holds whatever VAE is loaded; the published NRMS figures
    # compare decoded pixels (benchmark/sweep/compare.py), so they hold for the
    # VAE they decoded with.
    note = " ".join(_note(_doc(ROOT / "example_workflows" / "dgx-monarch-krea2-t2i.json")).split())
    assert "no cross-rank or NRMS result depends on which VAE" not in note
    assert "the cross-rank latent check does not depend on which VAE is used" in note
    assert "NRMS figures compare decoded pixels" in note


# Templates whose vendor graph can rewrite the request with a prompt enhancer
# this graph leaves out, with the node that does it there. Ernie's note says so
# in its own words; the others take gen_templates.ENHANCER_LEFT_OUT.
ENHANCER_LEFT_OUT = {
    "dgx-monarch-krea2-t2i": "Generate Text",
    "dgx-monarch-qwen-image21-t2i": "Generate Text",
    "dgx-monarch-qwen-image21-edit-rgba": "Generate Text",
    "dgx-monarch-qwen-image21-edit-mask-rgba": "Generate Text",
    "dgx-monarch-ltx-t2v": "Generate LTX2 Prompt",
    "dgx-monarch-ltx-i2v-av": "Generate LTX2 Prompt",
    "dgx-monarch-ltx25-i2v": "Generate LTX2 Prompt",
    "dgx-monarch-ltx25-flf2v": "Generate LTX2 Prompt",
    "dgx-monarch-ltx25-i2v-guide": "Generate LTX2 Prompt",
}


@pytest.mark.parametrize("name", sorted(ENHANCER_LEFT_OUT))
def test_a_note_says_the_vendors_prompt_enhancer_is_left_out(name):
    doc = _doc(ROOT / "example_workflows" / f"{name}.json")
    note = " ".join(_note(doc).split())
    assert ENHANCER_LEFT_OUT[name] in note and "is not part of this graph" in note
    # Left out, not wired: no node of the graph rewrites the prompt.
    assert not {node["type"] for node in doc["nodes"]} & {
        "TextGenerate", "TextGenerateV2", "TextGenerateLTX2Prompt"}


def test_every_testing_only_spec_carries_its_flag_and_no_shipped_spec_does():
    """build() keeps the demo-input sentence out of a graph the browser hides by this flag.

    A testing spec without it would gain that sentence the day it loads a
    shipped demo file, so the flag holds for every testing spec, however it is
    built.
    """
    unflagged = sorted(name for name, spec in gen_templates.TESTING_TEMPLATES.items()
                       if spec.get("testing") is not True)
    assert unflagged == []
    flagged = sorted(name for name, spec in gen_templates.TEMPLATES.items() if "testing" in spec)
    assert flagged == []


@pytest.mark.parametrize("path", SHIPPED, ids=lambda path: path.stem)
def test_a_nothing_to_compare_note_stands_on_a_graph_the_driver_skips(path):
    doc = _doc(path)
    note = _note(doc)
    if gen_templates.GATE_NOTHING not in note:
        return
    assert gen_templates.GATE not in note and _auto_gated(doc)
    kinds = {node["type"] for node in doc["nodes"]}
    assert not kinds & {"DGXMonarchLoraLoader", "DGXMonarchUncondUNETLoader",
                        "DGXMonarchIdentityGate"}
    unets = [str(value).lower() for node in doc["nodes"]
             if node["type"] == "DGXMonarchUNETLoader"
             for value in node.get("widgets_values") or [] if isinstance(value, str)
             and value.endswith((".safetensors", ".sft", ".gguf"))]
    assert unets
    marks = [mark for group in gen_templates.VOUCHED_CHECKPOINT_MARKS.values() for mark in group]
    assert not [unet for unet in unets if any(mark in unet for mark in marks)]


@pytest.mark.parametrize(("switch", "name", "sentence"), NO_GATE_SENTENCES,
                         ids=lambda value: str(value)[:24])
def test_a_no_gate_sentence_stands_only_while_its_switch_is_off(switch, name, sentence):
    text = (ROOT / name).read_text(encoding="utf-8")
    if name.endswith(".json"):
        text = _note(json.loads(text))
    # Blockquote markers would split a sentence that wraps inside one.
    text = " ".join(line.lstrip("> ") for line in text.split("\n"))
    present = sentence in " ".join(text.split())
    assert present is not _switch_on(switch), (name, sentence)


def test_the_dual_graph_names_the_placements_its_proof_cannot_run_on():
    """cfg2 renders stock and *+fsdp refuses under first_use (nodes/gate_dual.py)."""
    from dgx_monarch.nodes import gate_dual
    from dgx_monarch.topology import Topology

    sentence = gen_templates.GATE_DUAL_PLACEMENTS
    assert gate_dual.skip_reason(Topology(cfg=2, world=2), {}) == gate_dual.CFG_PARALLEL_REASON
    assert "cfg2" in sentence and "stock residency" in sentence
    assert gate_dual.skip_reason(Topology(ulysses=2, fsdp=True, world=2), {}) == gate_dual.FSDP_REASON
    assert "*+fsdp preset refuses" in sentence
    assert gate_dual.skip_reason(Topology(ulysses=2, world=2), {}) is None
    for path in SHIPPED:
        doc = _doc(path)
        assert (sentence in _note(doc)) is _dual(doc), path.stem


# ---- What the gate compares --------------------------------------------------
@pytest.mark.parametrize("path", SHIPPED, ids=lambda path: path.stem)
def test_no_note_describes_the_gate_as_a_single_gpu_comparison_or_unbounded(path):
    note = _note(_doc(path))
    assert "single-GPU load" not in note
    assert not re.search(r"as conclusive(ly)? as", note)


def test_the_gate_node_tooltip_keeps_the_check_finite():
    # The generated inventory reads the tooltip from the node's source, as Studio shows it.
    (row,) = [row for row in load_inventory()["rows"]
              if row["id"] == "node.input.DGXMonarchIdentityGate.steps"]
    assert row["default"] == 2
    assert "conclusive" not in row["applicability"]
    assert "finite check" in row["applicability"]


def test_the_fsdp_precision_sentence_matches_the_launch_contract():
    sentence = gen_templates.FSDP_RULES
    for kind in ("bf16", "fp16", "fp8", "int8"):
        assert kind in sentence
        fsdp_adapter.validate_fsdp_launch_quant(kind)
    for kind in ("mxfp8", "nvfp4"):
        assert kind in sentence
        with pytest.raises(UnsupportedModelError):
            fsdp_adapter.validate_fsdp_launch_quant(kind)
    assert "fp8 weight_dtype" in sentence
    with pytest.raises(UnsupportedModelError):
        fsdp_adapter.refuse_fsdp_live_cast("fp8_e4m3fn")
    # The LoRA half: low-RSS on, and no comfy-kitchen quantized file.
    assert "lora_low_rss" in sentence
    with pytest.raises(UnsupportedModelError):
        fsdp_adapter.validate_fsdp_launch_loras([{"name": "l"}], lora_low_rss=False)
    with pytest.raises(UnsupportedModelError):
        refuse_unless_fsdp_lora_admits(SimpleNamespace(quantized_shards=True))
    refuse_unless_fsdp_lora_admits(SimpleNamespace(quantized_shards=False))


# Sentences an earlier launch contract made true. Each now contradicts the code.
_STALE_FSDP = (
    r"refuses every\s+quantized file",
    r"takes bf16 only",
    r"refuses fp8, int8",
    r"FP8 FSDP\s+each refuse",
    r"FP8\s+with FSDP is out of scope",
    r"llm_adapter never joins",
    r"FSDP preset typed-refuses",
)


@pytest.mark.parametrize("path", SHIPPED, ids=lambda path: path.stem)
def test_no_note_keeps_a_retired_fsdp_refusal(path):
    note = _note(_doc(path))
    for pattern in _STALE_FSDP:
        assert not re.search(pattern, note), (path.stem, pattern)


def test_anima_keeps_its_adapter_replicated_and_its_note_says_so():
    assert "llm_adapter" in OUTSIDE_FORWARD_MODULE_ATTRS["Anima"]
    note = _note(_doc(ROOT / "example_workflows" / "dgx-monarch-anima-t2i.json"))
    assert "llm_adapter" in note and "replicated" in note
    assert gen_templates.FSDP_RULES in note


@pytest.mark.parametrize("name", ["dgx-monarch-flux2-t2i", "dgx-monarch-kandinsky5-video-pro",
                                  "dgx-monarch-anima-t2i"])
def test_the_fsdp_guidance_notes_carry_the_launch_rules(name):
    assert gen_templates.FSDP_RULES in _note(_doc(ROOT / "example_workflows" / f"{name}.json"))


@pytest.mark.parametrize("name", ["dgx-monarch-wan-scail", "dgx-monarch-wan21-i2v"])
def test_a_wan_bf16_file_under_fsdp_is_told_to_load_as_bf16(name):
    # ComfyUI runs the Wan 2.1 family in fp16 by default, so a bf16 file loads
    # as fp16 and FSDP's launch check reads that kind, not the file's, and
    # refuses the mismatch (docs/TROUBLESHOOTING.md #17).
    from dgx_monarch.actor.store_detect import _combine_checkpoint_and_live_kinds

    assert _combine_checkpoint_and_live_kinds("bf16", "fp16") == "fp16"
    assert _combine_checkpoint_and_live_kinds("bf16", "bf16") == "bf16"
    note = " ".join(_note(_doc(ROOT / "example_workflows" / f"{name}.json")).split())
    assert re.search(r"weight_dtype (set )?to bf16 on (the )?loader", note)


# ---- Sizes and lengths a note tells the reader to type ----------------------
# A number box in the ComfyUI browser moves a typed value to the nearest step
# counted from the input's minimum. The steps come from the recorded /object_info.
NODE_INFO = json.loads((ROOT / "tests" / "fixtures" / "studio" / "object_info_bundled.json")
                       .read_text(encoding="utf-8"))
# Vendor sizes a note quotes to say the graph's own size gives the same latent.
QUOTED_VENDOR_SIZES = {("dgx-monarch-ltx-t2v", "height", 720),
                       ("dgx-monarch-ltx25-t2v", "height", 720)}


def _box(class_type: str, name: str) -> dict | None:
    """The options of a node's whole number input, or None where it has no such input."""
    inputs = NODE_INFO.get(class_type, {}).get("input", {}).get("required", {})
    kind, *options = inputs.get(name) or (None,)
    return options[0] if kind == "INT" else None


def _typed(box: dict, value: int) -> int:
    """What the browser's number box holds after this value is typed."""
    step = box.get("step", 1)
    offset = box.get("min", 0) % step
    return (value - offset + step // 2) // step * step + offset


def _named_sizes(note: str) -> set[tuple[str, int]]:
    sizes = {(name, int(value)) for pair in re.findall(r"\b(\d{3,4})x(\d{3,4})\b", note)
             for name, value in zip(("width", "height"), pair, strict=True)}
    sizes |= {("width", int(value)) for value in re.findall(r"\b(\d{3,4}) square\b", note)}
    return sizes | {("length", int(value)) for value in
                    re.findall(r"\b(\d+)[- ](?:decoded )?frames?\b", note)}


def test_every_size_a_note_names_is_one_the_box_keeps():
    moved, checked = set(), set()
    for path in SHIPPED:
        doc = _doc(path)
        for name, value in _named_sizes(_note(doc)):
            for box in filter(None, (_box(node["type"], name) for node in doc["nodes"])):
                checked.add(name)
                if _typed(box, value) != value:
                    moved.add((path.stem, name, value))
    assert checked == {"width", "height", "length"}
    assert moved == QUOTED_VENDOR_SIZES


# The sentence of each CogVideoX note that lists the lengths to use.
COGVIDEOX_LENGTHS = {
    "dgx-monarch-cogvideox-t2v": r"pick (\d+(?:(?:, | or )\d+)+)",
    "dgx-monarch-cogvideox-i2v": r"(\d+(?:(?:, | and )\d+)+) are the longer safe lengths",
}


@pytest.mark.parametrize("name", sorted(COGVIDEOX_LENGTHS))
def test_a_cogvideox_note_lists_lengths_with_an_even_latent_count(name):
    """CogVideoX 1.5 patches latent frames in pairs and ComfyUI wraps frame 0 onto an odd count."""
    doc = _doc(ROOT / "example_workflows" / f"{name}.json")
    (listed,) = re.findall(COGVIDEOX_LENGTHS[name], _note(doc))
    (latent,) = [node for node in doc["nodes"] if node["type"] == "EmptyHunyuanLatentVideo"]
    box, shipped = _box(latent["type"], "length"), latent["widgets_values"][2]
    wrong = {}
    for asked in {shipped, *map(int, re.findall(r"\d+", listed))}:
        length = _typed(box, asked)
        latent_frames = (length - 1) // 4 + 1
        if length != asked or latent_frames % 2:
            wrong[asked] = (length, latent_frames)
    assert wrong == {}


CLIP_TIME = re.compile(r"(\d+) frames \(about ([\d.]+) s at (\d+) fps")
# CogVideoX 1.0 is the 8 fps model; the 1.5 model card gives 16 frames a second.
COGVIDEOX_15_FPS = 16


@pytest.mark.parametrize("path", SHIPPED, ids=lambda path: path.stem)
def test_a_note_gives_the_clip_time_of_its_own_length_and_rate(path):
    doc = _doc(path)
    for frames, seconds, fps in CLIP_TIME.findall(_note(doc)):
        assert int(frames) in {value for node in doc["nodes"]
                               for value in node.get("widgets_values") or []
                               if type(value) is int}
        assert float(seconds) == pytest.approx(int(frames) / int(fps), abs=0.2)


@pytest.mark.parametrize("name", sorted(COGVIDEOX_LENGTHS))
def test_a_cogvideox_note_gives_the_rate_of_version_1_5(name):
    ((_, _, fps),) = CLIP_TIME.findall(_note(_doc(ROOT / "example_workflows" / f"{name}.json")))
    assert int(fps) == COGVIDEOX_15_FPS


# ---- Nodes a graph leaves out, and chunks it leaves to the reader -----------
def _shipped_note(name: str) -> str:
    return " ".join(_note(_doc(ROOT / "example_workflows" / f"{name}.json")).split())


def test_the_boogu_note_says_the_shift_node_refuses():
    """preflight_shift_node stops it: tests/test_skip_layer_guidance_comfy.py runs it on Boogu's config."""
    note = _shipped_note("dgx-monarch-boogu-t2i")
    assert "instead of refusing" not in note
    assert "The node therefore refuses here (docs/TROUBLESHOOTING.md #128)" in note


def test_the_wandancer_note_offers_the_skip_only_where_it_renders():
    note = _shipped_note("dgx-monarch-wandancer")
    assert "cannot be wired here" not in note
    assert "Skip Layer Guidance (DGX Monarch) after the shift node" in note
    assert "only on one GPU: set mode local and gpus_per_host 1" in note
    assert "uly2, which auto picks, and cfg2 refuse the skip (docs/TROUBLESHOOTING.md #126)" in note
    assert "single and dp2 need an even batch" in note

    def refused(preset: str, world: int) -> str | None:
        """Why this graph, whose latent node always makes one video, cannot run the skip there."""
        topo = topology_from_preset(preset, world)
        reason = skip_layer_guidance_refusal_reason(
            cfg=topo.cfg, sp=topo.sequence_parallel, family="wan_dancer", dual_model=False,
            family_honours="wan_dancer" in model_patch_preflight.honouring_families())
        if reason is not None:
            return "skip"
        model = SimpleNamespace(mesh=SimpleNamespace(topology_preset=preset))
        try:
            validate_render_topology(model, topo, SimpleNamespace(shape=(1, 16, 38, 104, 60)))
        except ValueError as exc:
            assert "latent batch 1 is not divisible by 2" in str(exc)
            return "batch"
        return None

    assert "batch_size" not in NODE_INFO["WanDancerVideo"]["input"]["required"]
    assert {preset: refused(preset, 2) for preset in ("uly2", "cfg2", "single", "dp2")} == {
        "uly2": "skip", "cfg2": "skip", "single": "batch", "dp2": "batch"}
    assert refused("single", 1) is None


def _driving_frames_followed(total: int, presses: int, length: int, overlap: int) -> int:
    """How many driving frames this many SCAIL-2 chunks follow.

    WanSCAILToVideo's rule (comfy_extras/nodes_scail.py): a chunk after the first
    starts the overlap before the frame the last one ended on, and takes what is
    left of the clip, up to its length, cut to 4k+1 frames.
    """
    followed = offset = 0
    for press in range(presses):
        start = offset - (overlap if press else 0)
        taken = min(total - start, length)
        if taken > 0:
            followed = max(followed, start + (taken - 1) // 4 * 4 + 1)
        offset = start + length
    return followed


def test_the_scail2_note_counts_the_queue_presses_a_longer_clip_takes():
    note = _shipped_note("dgx-monarch-wan-scail2")
    doc = _doc(ROOT / "example_workflows" / "dgx-monarch-wan-scail2.json")
    (node,) = [node for node in doc["nodes"] if node["type"] == "WanSCAILToVideo"]
    widgets = dict(zip(gen_templates.STOCK["WanSCAILToVideo"], node["widgets_values"], strict=True))
    length, overlap = widgets["length"], widgets["previous_frame_count"]
    counted = re.findall(r"1 \+ ceil\(\(total_frames - (\d+)\) / (\d+)\) Queue presses in all", note)
    assert counted == [(str(length), str(length - overlap))]
    assert "driving clip's length rounded down to the 4k+1 grid" in note
    assert f"repeats {overlap} frames and adds {length - overlap}" in note
    wrong = []
    for total in range(length, 1000):
        rounded = (total - 1) // 4 * 4 + 1
        presses = 1 + math.ceil((rounded - length) / (length - overlap))
        # Enough to follow the whole clip, and one press fewer is not.
        if (_driving_frames_followed(total, presses, length, overlap) != rounded
                or _driving_frames_followed(total, presses - 1, length, overlap) >= rounded):
            wrong.append((total, presses))
    assert wrong == []


def test_the_flowrvs_note_does_not_rule_out_the_tiled_decode():
    """ComfyUI spreads the mask VAE's one channel over the tiled decode's three (comfy/utils.py)."""
    note = _shipped_note("dgx-monarch-wan-flowrvs")
    assert "tiled decode cannot read" not in note
    assert "VAE Decode (Tiled) reads this file too" in note
