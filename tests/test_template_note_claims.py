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
# leave out carry GATE, or GATE_NOTHING where nothing is compared, the Identity
# Gate Note has no Sampler Custom sentence, and MODELS.md and TROUBLESHOOTING.md
# hold none of the lines below.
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


# The Kroma graphs' note is written in words of its own.
KROMA_GATE = "The first-use identity gate checks its scoped loading paths"


def _driver_checks(monkeypatch, doc: dict) -> bool:
    """Whether the driver's own function goes on to look for a verdict before this graph's first render."""
    from dgx_monarch.adapters import sol_attention
    from dgx_monarch.nodes.init import DGXMonarchInit

    class LooksForAVerdict(Exception):
        pass

    def looks(_attention):  # the first thing it asks once a lever or a preset needs a verdict
        raise LooksForAVerdict

    monkeypatch.setattr(common, "ensure_live", lambda handle: handle)
    monkeypatch.setattr(sol_attention, "sol_ceremony_skip_reason", looks)
    (init,) = [node for node in doc["nodes"] if node["type"] == "DGXMonarchInit"]
    fields = DGXMonarchInit.INPUT_TYPES()
    widgets = dict(zip([*fields["required"], *fields["optional"]], init["widgets_values"], strict=True))
    mesh = SimpleNamespace(
        auto_gate=widgets["auto_gate"], topology_preset=widgets["topology"], attention=widgets["attention"],
        handle=SimpleNamespace(world=2),
        worker_args={name: False for name in ("slab_weights", "lora_low_rss") if widgets[name] == "off"})
    loras = tuple({"name": "lora"} for node in doc["nodes"] if node["type"] == "DGXMonarchLoraLoader")
    model = SimpleNamespace(mesh=mesh, loras=loras, unet_name="m.safetensors")
    try:
        for name in _samplers(doc):
            auto_gate.auto_gate_context(model, REQUEST_KIND[name],
                                        uncond_model={"unet_name": "u.safetensors"} if _dual(doc) else None)
    except LooksForAVerdict:
        return True
    return False


@pytest.mark.parametrize("path", SHIPPED, ids=lambda path: path.stem)
def test_a_note_states_the_gate_its_own_sampler_gets(monkeypatch, path):
    doc = _doc(path)
    note = _note(doc)
    checks = _driver_checks(monkeypatch, doc)
    said = [text for text in (gen_templates.GATE, gen_templates.GATE_NOTHING, KROMA_GATE) if text in note]
    assert len(said) == (1 if checks else 0), said
    assert ("runs the identity gate" in note) <= checks
    # A graph with every lever off says that; Fleet and the Identity Gate graph have no sampler to speak of.
    assert (gen_templates.NO_FIRST_USE_GATE in note) == (bool(_samplers(doc)) and not checks)
    assert (gen_templates.GATE_DUAL_PLACEMENTS in note) == _dual(doc)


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


def test_the_krea2_note_ties_only_the_pixel_figures_to_a_vae():
    # Two identical latents decode alike through any one VAE, so a cross-rank
    # latent check holds whatever VAE is loaded. Some published NRMS figures compare
    # latents (benchmark/run_matrix.py) and hold for any VAE too; the others compare
    # decoded pixels (benchmark/sweep/compare.py) and hold for the VAE they decoded with.
    note = " ".join(_note(_doc(ROOT / "example_workflows" / "dgx-monarch-krea2-t2i.json")).split())
    assert "no cross-rank or NRMS result depends on which VAE" not in note
    assert "the cross-rank latent check does not depend on which VAE is used" in note
    assert "A published NRMS figure that compares decoded pixels holds for the VAE" in note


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


# ComfyUI's model class sets a family's sampling shift (sampling_settings in
# comfy/supported_models.py); no checkpoint file holds one.
SHIFT_IN_THE_FILE = ("inside the checkpoint", "in the checkpoint", "in the model config",
                     "checkpoint carries", "checkpoint default", "checkpoint already defaults",
                     "checkpoint's own setting")


@pytest.mark.parametrize("path", SHIPPED, ids=lambda path: path.stem)
def test_no_note_says_the_checkpoint_holds_the_sampling_shift(path):
    # A decimal point does not end a sentence.
    sentences = re.sub(r"(\d)\.(\d)", r"\1,\2", " ".join(_note(_doc(path)).split())).split(".")
    assert [text for text in sentences if "shift" in text
            and any(phrase in text for phrase in SHIFT_IN_THE_FILE)] == []


def test_the_ltx_note_keeps_its_rdma_statement_to_its_own_model():
    """Native return has run on another model (docs/DESIGN.md 5.6); docs/MODELS.md holds what LTX 2.3 lacks."""
    claim = "native RDMA has not been run for LTX 2.3 (NOT RUN / HOLD in docs/MODELS.md and docs/VALIDATION.md)"
    assert claim in _shipped_note("dgx-monarch-ltx-t2v")
    section = (ROOT / "docs" / "MODELS.md").read_text().split("### LTX 2.3 (t2v)", 1)[1].split("<a id=", 1)[0]
    assert "Native latent RDMA remains NOT RUN / HOLD" in section
    assert [path.stem for path in SHIPPED if "NOT RUN / HOLD" in _note(_doc(path))] == ["dgx-monarch-ltx-t2v"]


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


# ---- What a note says was tested ------------------------------------------
# (template, words of its Note, the document, the document's words for the same
# result, a sentence that calls the result missing or gives an older one). A
# change of the record turns the pin red, so the Note is read again with it.
RECORDED = (
    ("pixeldit-t2i", "cfg2 refuses on this family, because BF16 read 1-step NRMS 0.206 on it",
     "VALIDATION.md", "BF16 cfg2 read 0.206", "cfg2 never applies"),
    ("pixeldit-t2i", "FSDP output matched the resident output in its recorded comparison",
     "VALIDATION.md", "PixelDiT FSDP matched resident output in the recorded comparison",
     "FSDP stays unclaimed"),
    ("pid-4k", "cfg2 refuses on this family, because PixelDiT BF16 read 1-step NRMS 0.206 on it",
     "VALIDATION.md", "BF16 cfg2 read 0.206", "cfg-parallel never applies"),
    ("wan-flowrvs", "its one-step latent was bytes equal to one GPU's",
     "MODELS.md", "that graph's one-step uly2 latent was bytes equal to one GPU's",
     "The graph as it now ships, real-media"),
    ("wan22-i2v", "whose 81 decoded one-step frames matched a local reference",
     "VALIDATION.md", "matched a local reference on all 81 decoded one-step frames",
     "this 20-step default is outside it"),
    ("hunyuan-image", "read bytes equal to one GPU that way, with the FP8 file at 1024 square and 2 steps",
     "VALIDATION.md", "HunyuanImage 2.1 FP8, 1024 square | A long prompt against a short negative",
     "no hardware reading"),
    ("hunyuan-video", "with the FP16 file at 832x480, 33 frames and 2 steps",
     "VALIDATION.md", "HunyuanVideo 1.5 FP16, 832x480, 33 frames", "no hardware reading"),
    ("cogvideox-i2v", "close to ComfyUI's own nodes on one GPU but not equal, NRMS 0.0014",
     "MODELS.md", "close to ComfyUI's own nodes on one GPU but not equal, NRMS 0.0014", "HW-scoped"),
    ("flux1-t2i", "BF16 uly2 matched the dp2 latents exactly at 1024 and 1448 pixels a side",
     "VALIDATION.md", "BF16 Ulysses matched DP2 latents exactly at 1024 and 1448",
     "1-step NRMS 0.006 on the padded image stream"),
    ("chroma-t2i", "an fp8 file, which runs SAGE there, read 1-step NRMS 0.072037",
     "VALIDATION.md", "The 1536 FP8-mixed SAGE_AUTO probe read 0.072037",
     "for streams that divide the sequence-parallel degree exactly"),
    ("zimage-t2i", "equal-token cfg2 at NRMS 0.028",
     "VALIDATION.md", "Equal-token cfg2 measured 0.028", "the only scope this family has hardware evidence for"),
    ("flux3-klein-edit", "the edits tested on 2026-10-16, in BF16 at one step, matched stock",
     "MODELS.md", "after it the five edits tested on 2026-10-16 matched stock",
     "were not identical; see docs/VALIDATION.md"),
    ("flux3-klein-base-edit", "the edits tested on 2026-10-16, in BF16 at one step, matched stock",
     "MODELS.md", "the edits tested on hardware on 2026-10-16 matched stock",
     "were not identical; see docs/VALIDATION.md"),
)


@pytest.mark.parametrize("name, says, document, record, outdated", RECORDED)
def test_a_note_says_what_the_record_says(name, says, document, record, outdated):
    note = " ".join(_note(_doc(ROOT / "example_workflows" / f"dgx-monarch-{name}.json")).split())
    text = " ".join((ROOT / "docs" / document).read_text(encoding="utf-8").split())
    assert record in text
    assert says in note
    assert outdated not in note


def test_a_note_on_a_cfg2_row_for_unequal_pairs_gives_that_condition():
    from dgx_monarch.topology_cfg_evidence import CFG2_EVIDENCE

    graphs = {15: "krea2-t2i", 19: "chroma-t2i", 20: "chroma-t2i", 68: "qwen-image-t2i",
              79: "boogu-t2i", 81: "omnigen2-t2i"}
    assert set(graphs) == {row for row, item in CFG2_EVIDENCE.items() if item.pairs == "unequal"}
    for row, name in graphs.items():
        note = _note(_doc(ROOT / "example_workflows" / f"dgx-monarch-{name}.json"))
        assert "encode to different text rows" in note, (row, name)
        assert gen_templates.CFG2_PLAIN_PAIRS in note, (row, name)


@pytest.mark.parametrize("path", [p for p in SHIPPED if "wan-animate2" in p.stem], ids=lambda p: p.stem)
def test_an_animate2_note_names_the_node_that_resizes_the_driving_clip(path):
    doc = _doc(path)
    nodes = {node["id"]: node for node in doc["nodes"]}
    source = {link[0]: nodes[link[1]] for link in doc["links"]}
    link = next(item["link"] for node in doc["nodes"] for item in node.get("inputs") or []
                if item["name"] == "pose_video")
    scale = source[link]
    assert scale["type"] == "ImageScale" and scale["widgets_values"][-1] == "center"
    note = _note(doc)
    for wrong in ("native conditioner resizes", "native node resizes", "The node resizes driving"):
        assert wrong not in note
    assert "ImageScale" not in note and "stretches a clip" not in note
    if "resize" in note:
        assert "Upscale Image" in note and "clip of another shape" in note and "from the centre" in note
    # One press renders every chunk: the copy's first frame repeats the last one of the chunk before.
    assert "each Queue press" not in note
    if "longer clip" in note:
        for step in ("continue_motion", "video_frame_offset", "Get Image from Batch (batch_index 1, length 4096)",
                     "Batch Images", "the one Create Video"):
            assert step in note


def test_the_fleet_note_hands_out_jobs_as_the_node_does():
    from dgx_monarch.nodes import fleet

    # Read from the source: building the node's inputs asks ComfyUI for its samplers.
    source = re.sub(r'"\s+"', "", inspect.getsource(fleet.DGXMonarchFleetKSampler))
    turn = "Jobs go to the GPUs in turn, one per GPU per wave"
    note = _note(_doc(ROOT / "example_workflows" / "dgx-monarch-fleet.json"))
    assert turn in source and "if len(pending) == world" in source
    assert turn in note and "next free GPU" not in note


# ---- Topologies a note offers ----------------------------------------------
@pytest.mark.parametrize("path", SHIPPED, ids=lambda path: path.stem)
def test_no_note_offers_packed_video_with_sound_a_topology_the_driver_refuses(path):
    """nodes/render_validation.py refuses a packed latent under cfg and under dp, which `single` on two Sparks is."""
    doc = _doc(path)
    note = " ".join(_note(doc).split())
    assert "runs on every topology" not in note
    if {"LTXVConcatAVLatent", "LTXVAddGuide"} <= {node["type"] for node in doc["nodes"]}:
        assert "cfg2, dp2 and, on two Sparks, single refuse it at any strength" in note
        assert "take it too" not in note


@pytest.mark.parametrize("name", ["omnigen2-t2i", "flux3-klein-edit", "flux3-klein-base-edit", "kroma-t2i"])
def test_a_note_that_sends_a_reader_to_single_names_the_one_gpu_run(name):
    # On two Sparks `single` alone is dp2 and refuses a batch of one (docs/TROUBLESHOOTING.md #16).
    note = " ".join(_note(_doc(ROOT / "example_workflows" / f"dgx-monarch-{name}.json")).split())
    assert "mode=local and gpus_per_host=1" in note
    assert "on uly2 or single" not in note and "or run topology=single" not in note


# ---- Notes that repeat a record --------------------------------------------
GENERATED = ROOT / "tests" / "fixtures" / "workflows" / "generated"


def _words(name: str) -> str:
    folder = GENERATED if name.startswith("test-") else ROOT / "example_workflows"
    return " ".join(_note(_doc(folder / f"dgx-monarch-{name}.json")).split())


@pytest.mark.parametrize("name", ["qwen-image21-t2i", "qwen-image21-edit-rgba", "qwen-image21-edit-mask-rgba"])
def test_a_qwen_image21_note_gives_what_the_prefix_cache_changes(name):
    record = " ".join((ROOT / "docs" / "VALIDATION.md").read_text(encoding="utf-8").split())
    reading = "read NRMS 0.0200 and 0.0461 against the same renders without it"
    note = _words(name)
    assert reading in record and reading in note and "lossless" not in note


def test_the_two_stage_note_gives_the_benchmark_rows():
    rows = [re.split(r"\s*\|\s*", line)[1:4] for line in
            (ROOT / "docs" / "BENCHMARKS.md").read_text(encoding="utf-8").splitlines() if line.startswith("| LTX 2.5 ")]
    (base,) = [row[1:] for row in rows if row[0].startswith("LTX 2.5 T2V int8_convrot, 1280x704")][:1]
    (both,) = [row[1:] for row in rows if row[0].startswith("LTX 2.5 two-stage int8_convrot")][:1]
    assert (f"reads {both[0]} s on one GPU and {both[1]} s on the pair, against {base[0]} and {base[1]} "
            "for the base graph") in _words("test-ltx25-two-stage")


@pytest.mark.parametrize(("name", "says", "never"), [
    ("radiance-t2i", "sets the flow shift to 1.0 with ModelSamplingAuraFlow", "close but not identical"),
    ("wan-scail", "Render 3D Body Pose at render_style scail", "no stock node draws one"),
    ("ltx-i2v-av", "LTXV Preprocess at img_compression 18 and holds it at strength 0.7", "gemma_3_12B_it_fp8_scaled"),
    ("ltx25-i2v-guide", "returns eight extra frames", "one extra frame"),
    ("ltx25-t2v", "14.3 GiB", "15 GiB"),
    ("mage-flow-edit", "docs/VALIDATION.md, under Mage Flow, for the named one-reference Edit", "See docs/MODELS.md"),
    ("test-hunyuan-image-refiner", "one cond slot, so they swap", "two 17B class models at once"),
    ("test-p-h3-image-lora", "pixel-identical at one step and at 8", "how far apart the two are"),
    ("flux3-klein-t2i", "dp2 refuses this graph's batch of 1", "cfg2 and dp2 ask"),
    ("flux3-klein-edit", "then refuses, as it does with any file, because CFG 1", "cfg2 and dp2 ask"),
    ("test-flux3-klein-int8", "then refuses because CFG 1", "cfg2 and dp2 ask"),
    ("flux3-klein-base-t2i", "dp2 refuses this graph's batch of 1", "then refuses"),
])
def test_a_note_states_what_the_code_or_a_record_shows(name, says, never):
    note = _words(name)
    assert says in note and never not in note


def test_the_first_and_last_frame_inputs_carry_their_own_titles():
    doc = _doc(ROOT / "example_workflows" / "dgx-monarch-ltx25-flf2v.json")
    titles = {node.get("title") for node in doc["nodes"] if node["type"] == "LoadImage"}
    assert titles == {"Load Image (first frame)", "Load Image (last frame)"}


def test_a_manifest_row_that_repeats_a_file_names_the_other_row():
    import tomllib

    rows = tomllib.loads((ROOT / "example_workflows" / "artifacts.toml").read_text(encoding="utf-8"))["artifact"]
    first: dict[str, str] = {}
    for row in sorted((row for row in rows if row.get("sha256")), key=lambda row: "note" in row):
        same = first.setdefault(row["sha256"], row["file"])
        assert same == row["file"] or same in row.get("note", ""), f"{row['file']} is {same} under another name"
