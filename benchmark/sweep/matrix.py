"""Derive and label sweep cells from templates, artifacts, and runtime guards.

Call runtime guards instead of copying their rules. Each cell records a label
and its basis:

* ``guard``: a runtime refusal;
* ``disk``: a missing checkpoint or unidentified family;
* ``name-token``: block-scaled layout inferred from the filename;
* ``header``: checkpoint and LoRA metadata, the attention pins among them;
* ``config``: a template excluded by configuration;
* ``token-count`` or ``token-count-unavailable``: prompt divisibility;
* ``per-cond-dispatch`` or ``cond-fold-unknown``: the expected CFG path for
  unequal prompts;
* ``open-defect``: a known runtime defect (see OPEN_DEFECT).

Block-scaled layouts need filename inference because their runtime kind is
available only after loading the model.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import re
import socket
import sys
import tomllib
import urllib.parse
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from dgx_monarch import attention_pins, attention_pins_source, upstream_gate  # noqa: E402
from dgx_monarch.adapters import (  # noqa: E402
    ADAPTERS,
    DUAL_MODEL_CFG_FAMILIES,
    attention_capability,
    cfg_cond_padding_for,
    minimax_h3,
    minimax_h3_image,
    omnigen2,
    pixeldit,
    quant_activation_scale,
    sol_attention,
    wan_variants,
)
from dgx_monarch.adapters.cfg_parallel import (  # noqa: E402
    assert_cfg_parallel_supported,
    assert_sp_quant_supported,
    cfg_dispatches_per_cond,
)
from dgx_monarch.adapters.detect import (  # noqa: E402
    fsdp_lora_admission_property,
    sniff_checkpoint_for_topology,
    sniff_fsdp_launch_quant,
)
from dgx_monarch.adapters.flux3_packing import refuse_indivisible_heads  # noqa: E402
from dgx_monarch.adapters.fsdp import validate_fsdp_launch_loras, validate_fsdp_launch_quant  # noqa: E402
from dgx_monarch.adapters.fsdp_lora_admission import refuse_fsdp_lora_checkpoint_property  # noqa: E402
from dgx_monarch.capacity_lora_bake import patched_base_keys  # noqa: E402
from dgx_monarch.config_schema import ClusterConfigError, home_path  # noqa: E402
from dgx_monarch.latent_scale import spatial_megapixels  # noqa: E402
from dgx_monarch.lora_quant_guard import lora_refused  # noqa: E402
from dgx_monarch.mesh_runtime import ATTACH_INIT_WAIT_S  # noqa: E402
from dgx_monarch.mesh_safety import REF_POSE_TOKEN_FAMILIES  # noqa: E402
from dgx_monarch.nodes import auto_streams  # noqa: E402
from dgx_monarch.nodes.common import resolve_sample_attention  # noqa: E402
from dgx_monarch.nodes.render_validation import (  # noqa: E402
    indivisible_batch_refusal,
    preflight_graph_batch_divides_dp,
)
from dgx_monarch.refusal import parse_refusal_tag  # noqa: E402
from dgx_monarch.safetensors_header import read_safetensors_header  # noqa: E402
from dgx_monarch.skip_layer_guidance import (  # noqa: E402
    skip_layer_guidance_active,
    skip_layer_guidance_refusal_reason,
)
from dgx_monarch.topology import (  # noqa: E402
    Topology,
    choose_auto_topology,
    sampler_keeps_uncond_at_cfg1,
    topology_from_preset,
)
from dgx_monarch.topology_cfg_evidence import (  # noqa: E402
    BLOCK_SCALED_FP8,
    sniffed_checkpoint_variant,
)

from .convert import PROBE_SAMPLER, blind_samplers, probe_support  # noqa: E402
from .records import lora_stand_ins, names_replacer, surviving_names, whole_name  # noqa: E402

UNET_CLASSES = ("DGXMonarchUNETLoader", "DGXMonarchUncondUNETLoader")
# The driver node that carries ComfyUI's Skip Layer Guidance to the Workers,
# and its four widgets in the order the wire carries them.
SKIP_LAYER_GUIDANCE_CLASS = "DGXMonarchSkipLayerGuidance"
SKIP_LAYER_GUIDANCE_WIDGETS = ("double_layers", "single_layers", "start_percent",
                               "end_percent")
# The nodes that render with the mesh model, by the inputs they take it on. The
# driver preflight reads the skip off the model the render holds and off a
# two-checkpoint guider's second model (nodes/model_patch_preflight.py), and the
# Worker belt reads the same request (actor/guidance_render.py), so only a
# carrier on a chain into one of these inputs changes a render. Every node that
# passes the model on takes it on an input named model.
# test_the_render_model_inputs_name_every_node_that_takes_the_model pins both.
RENDER_MODEL_INPUTS: dict[str, tuple[str, ...]] = {
    "DGXMonarchKSampler": ("model",), "DGXMonarchKSamplerAdvanced": ("model",),
    "DGXMonarchKSamplerPipeline": ("model",), "DGXMonarchIdentityGate": ("model",),
    "DGXMonarchFleetKSampler": ("model",), "DGXMonarchBasicGuider": ("model",),
    "DGXMonarchCFGGuider": ("model",),
    "DGXMonarchDualModelGuider": ("model", "model_negative"),
}
# The nodes that take the mesh model and never render with it: the scheduler
# reads only the model's sampling for its sigmas.
MODEL_READ_ONLY_CLASSES = frozenset({"DGXMonarchBasicScheduler"})
LORA_CLASS, INIT_CLASS = "DGXMonarchLoraLoader", "DGXMonarchInit"
PACKED_CLASSES = frozenset({"LTXVConcatAVLatent", "EmptyMiniMaxH3LatentAV",
                            "MiniMaxH3ImageToVideo", "MiniMaxH3AddGuide"})
LENGTH_WIDGETS = ("length", "video_frames", "frames_number")
# The nodes that tag the latent with the sampler's cfg++ answer at runtime
# (nodes/render_preflight.sampler_latent, called with the sampler name). Auto
# reads only that tag, so a cfg++ name on any other node, such as the stock
# KSamplerSelect feeding Sampler Custom (DGX Monarch), leaves the CFG-1 skip
# on. test_the_auto_tagging_samplers_match_the_nodes_that_tag pins the set.
UNCOND_TAGGING_SAMPLERS = frozenset({
    "DGXMonarchKSampler", "DGXMonarchKSamplerAdvanced",
    "DGXMonarchKSamplerPipeline", "DGXMonarchIdentityGate"})
RESIDENCY_TOGGLES = frozenset({"slab_weights", "lora_low_rss", "comfy_managed"})
# The stock CLIP loaders and the widgets on each that name a text-encoder file.
# test_text_encoder_loader_classes_pin_against_the_artifact_manifest_widgets
# pins them against tools/check_artifacts.py LOADER_WIDGETS, which also names
# the "text_encoders" models subfolder both resolve against; the seam "loader
# model folders" in tests/canary/comfy_seam_contracts.py pins that folder to comfy.
TEXT_ENCODER_LOADER_CLASSES: dict[str, tuple[str, ...]] = {
    "CLIPLoader": ("clip_name",),
    "DualCLIPLoader": ("clip_name1", "clip_name2"),
}
# The bar a comparison of two full warm renders is scored at. The step-nrms
# floor was calibrated for a one-step probe and does not apply to a full
# render: ideogram4 bf16 uly2 read 0.198 as a full render and 0.000 at one step
# (2026-09-03). A full render carries no floor, so the number is measured and
# reported and never scored.
FULL_RENDER_BAR = "full-render-nrms"
# The bar a cell running a kernel the runtime already knows to be wrong is
# recorded at. A sol kernel is an approximation the class K waiver admits, so
# its deviation from the reference render is the deliverable rather than a
# doubt: the number carries no floor and is never scored.
WAIVED_BAR = "waived-nrms"
# A token comes before every token it contains, so a shorter match never takes
# part of a longer one.
QUANT_TOKENS = ("convrot_int8mixed", "convrot_int8", "int8_convrot", "fp8_e4m3fn",
                "fp8_scaled", "nvfp4_mixed", "int8mixed", "fp8mixed", "mxfp8",
                "nvfp4", "w4a8", "bf16", "fp16", "fp32", "int8", "fp8")
# A block-scaled file under FSDP refuses at one of two sites, by whether the
# file is uniform, and both answer class P. Every one of these headers sniffs
# fp8 at launch, so the live detector decides: it reports the kind of the first
# quantized module it meets (actor/store_detect.py). A uniform file names its
# own block-scaled kind, which the launch contract refuses (adapters/fsdp.py
# validate_fsdp_launch_quant). A mixed file names the admitted fp8 and meets
# the shard-layout check (adapters/fsdp_quant.py wrap_quantized_parameters).
# The test is a substring, so nvfp4_mixed stays ahead of nvfp4: the two meet
# different refusal sites.
BLOCK_SCALED = {"nvfp4_mixed": "refuse:P", "nvfp4": "refuse:P", "mxfp8": "refuse:P"}
# The strength a LoRA-on cell runs each loader at; the templates' placeholder
# loaders read the same. A template listed below keeps its own loader's
# strength instead, because its purpose is a comparison at that strength:
# dgx-monarch-test-p-h3-image-lora measures the vendor LoRA against ComfyUI's
# own p-h3-image template, which loads it at 1.0.
LORA_CELL_STRENGTH = 0.8
GRAPH_LORA_STRENGTH_TEMPLATES = frozenset({"dgx-monarch-test-p-h3-image-lora"})
# The families whose DiT takes one sample a call, each with the sentence the
# driver refuses cfg and dp topologies with before dispatch.
H3_BATCH_CAPPED = {
    "minimax_h3": minimax_h3.MINIMAX_H3_BATCH_CAPPED_MESSAGE,
    minimax_h3_image.FAMILY: minimax_h3_image.MINIMAX_H3_IMAGE_BATCH_CAPPED_MESSAGE,
}
# Words that name neither the model nor its precision; a stem keeping one
# lands in its own base and never meets its sibling quants.
RESIDUE_TOKENS = ("transformer_only", "defaultloader", "hybrid_large",
                  "comfy", "simple", "final")
RESIDUE_PATTERNS = (r"rev\d+",)
ADAPTER_BY_FAMILY = {adapter.family: adapter for adapter in ADAPTERS}
# A checkpoint this large can meet the stock-load capacity preflight before
# any sample-time guard the matrix models, so its cell is flagged rather than
# scored against the guard that would have answered on a smaller file.
CAPACITY_RISK_GIB = 50.0
# The 33.0 GiB Flux2 fp8mixed file is a separate measured rig boundary, flagged
# 2026-09-11. The constant is that file's size after the sweep's one-decimal
# rounding, not an estimate of the host's live memory: capacity answered before
# the cfg2 class-P guard, and the same artifact also exhausted the stock rung
# under auto. A changed file size, quant, or family needs its own evidence
# before it earns the flag.
FLUX2_FP8MIXED_CAPACITY_BOUNDARY_GIB = 33.0
# Families whose fp32-stored weights comfy casts to bf16 at load, so a LoRA that
# patches one meets the in-bake dtype refusal under FSDP. Measured: krea2
# (krea2_raw_bf16 + its turbo LoRA, 15 such keys, debt re-run 2026-09-29).
# A family whose fp32 weights stay fp32 live bakes fine, so it joins only with
# its own evidence.
FSDP_LORA_LIVE_CAST_FAMILIES = frozenset({"krea2"})
# uly2 and ring2 are measured too: the 2026-09-29 debt re-run (comfy a7169322)
# met the same partial_load_divergence refusal on six flux2 LoRA cells there.
FLUX2_FP8MIXED_CAPACITY_PRESETS = frozenset({"auto", "cfg2", "ring2", "uly2", "uly2+fsdp"})

# Families whose USP forward shards the text stream and the image stream apart,
# so their sequence-parallel label is the prompt's token count, which the graph
# does not carry. Which of them refuses a divisibility pad row is the adapter's
# own probe attribute, never a name written here: without a probe the shard
# refuses class P (docs/TROUBLESHOOTING.md entry 77), and with one the pad rows
# are excluded before every kernel (chroma since 2026-09-03; flux, flux2 and
# longcat since 2026-09-09), which is exact under pure ulysses and has no
# full-sequence point under ring.
_FLUX_FAMILY = tuple(adapter for adapter in ADAPTERS
                     if type(adapter).__module__.endswith("flux_family"))
SP_EXACT_TEXT_FAMILIES = frozenset(
    adapter.family for adapter in _FLUX_FAMILY
    if adapter.usp_pad_exclusion_probe is None)
SP_PAD_VOUCHED_FAMILIES = frozenset(
    adapter.family for adapter in _FLUX_FAMILY
    if adapter.usp_pad_exclusion_probe is not None)
COND_SLOTS = ("positive", "negative")
TEXT_WIDGETS = ("text", "prompt")
# comfy splits a prompt carrying weight or embedding syntax into segments and
# tokenizes each apart, which this reader does not do, so a prompt carrying
# either is left uncounted rather than counted wrong.
WEIGHT_SYNTAX = re.compile(r"[()\[\]]|embedding:")

# The tensor ComfyUI reads one attention module's pin from, by the runtime's own
# names for it (canary seam 39 holds both against the tree).
PIN_CONFIG_SUFFIX = f".{attention_pins.PIN_MODULE}.{attention_pins.CONFIG_ATTR}"
# ComfyUI writes a pin config as uint8 JSON bytes, a few dozen of them. No
# config it writes comes near this bound, which only keeps a mislabelled weight
# off the read; a tensor past it is pruned rather than read (PinConfigError).
PIN_CONFIG_DTYPE = "U8"
PIN_CONFIG_MAX_BYTES = 16 * 1024 * 1024

# The basis for a known runtime defect the matrix carries until its fix lands.
# No rule uses it. A rule that does names the defect, and is deleted when the
# fix lands.
OPEN_DEFECT = "open-defect"


class TextStream(NamedTuple):
    """The tokenizer file for one family's text stream and its pad floor.

    ``floor`` is comfy's own ``min_length`` for that stream: a shorter prompt
    reaches the model padded up to it, so the floor is the length the adapter
    sees. ``file`` is relative to the tokenizer directory in the sweep config.
    """

    file: str
    floor: int


T5_TOKENIZER = "t5_tokenizer/tokenizer.json"
# The stream whose length decides a label, per family, with the comfy
# tokenizer that builds it. Only families whose tokenizer comfy ships as a
# `tokenizers` file are here; every other family counts nothing and keeps the
# label its guards give. For Anima the T5 ids are the whole answer since
# 2026-11-10: a Worker pads the text to max(ids, 512) rows before the batching
# decision, as stock does, so the ids alone decide whether a pair folds, and
# its qwen3 stream, whose tokenizer comfy ships as vocab and merges files this
# reader cannot load, decides nothing.
TEXT_STREAMS = {
    "chroma": TextStream(T5_TOKENIZER, 1),     # text_encoders/pixart_t5.py
    "anima": TextStream(T5_TOKENIZER, 1),      # text_encoders/anima.py
    "cogvideo": TextStream(T5_TOKENIZER, 226),  # text_encoders/cogvideo.py
    "flux": TextStream(T5_TOKENIZER, 256),     # text_encoders/flux.py
}

DEFAULTS: dict = {
    "driver": "http://127.0.0.1:8191", "sibling": "", "comfy_dir": "~/ComfyUI",
    "out_dir": "~/dgx-monarch-sweep", "world": 2, "exclude": [],
    "template_dirs": ["example_workflows"],
    "image_presets": ["auto", "uly2", "cfg2", "ring2", "dp2",
                      "uly2+fsdp", "cfg2+fsdp", "ring2+fsdp"],
    "video_presets": ["auto", "uly2", "ring2", "uly2+fsdp"],
    "image_attention": ["TORCH_FLASH", "TORCH_CUDNN", "SAGE_AUTO"],
    "video_attention": ["TORCH_FLASH"], "video_attention_full": {},
    "sol_kernels": ["SOL_ATTN_TAU0.7"], "sol_families": ["minimax_h3"],
    "toggles": {}, "toggle_presets": {}, "toggle_combos": [],
    # Levers the runtime schedules work with and never changes a number by.
    # They are held to the pixel against the auto cell, so any difference is a
    # finding.
    "inert_levers": ["pipeline_depth", "sync_ulysses"],
    "loras": {}, "lora_off": {}, "artifact_groups": {},
    "reference": {"probe_steps": 1, "nrms_floor": 0.10}, "mem_floor_gib": 60.0,
    "cooldown_s": 20.0,
    "image_timeout_s": 3600, "video_timeout_s": 7200,
    # Templates the current ComfyUI admits and the adapter cannot run. Their
    # cells are derived and labelled skip:upstream-gated.
    "upstream_gated": [],
    # Empty derives it from comfy_dir, which is where comfy keeps the files.
    "tokenizer_dir": "",
    # Seconds to hold after a fleet replacement before the next attach.
    # 0 follows monarch's own attach budget; see attach_pace_default.
    "attach_pace_s": 0.0,
}

log = logging.getLogger(__name__)


def tokenizer_dir(config: dict) -> Path:
    """Where the comfy tokenizer files live for this rig."""
    named = config.get("tokenizer_dir") or ""
    return home_path(named, "tokenizer_dir") if named \
        else Path(config["comfy_dir"]) / "comfy" / "text_encoders"


ATTACH_TIMEOUT_ENV = "HYPERACTOR_MESH_ATTACH_CONFIG_TIMEOUT"


def attach_pace_default() -> float:
    """Return the minimum delay between fleet replacement and the next attach.

    Use the larger of HYPERACTOR_MESH_ATTACH_CONFIG_TIMEOUT and the runtime's
    ATTACH_INIT_WAIT_S (that timeout plus 10 s, with a 70 s minimum). The package
    default of 60 s gives 70 s; the sweep driver's 180 s setting gives 190 s.
    Read the runner's environment, so export the setting there as well as on the
    driver. A shorter delay could expire during monarch's attach budget.
    """
    named = os.environ.get(ATTACH_TIMEOUT_ENV, "")
    try:
        return max(float(ATTACH_INIT_WAIT_S), float(named.strip().rstrip("s")))
    except ValueError:
        if named:
            log.warning("%s=%r is not a number of seconds, so the attach pace "
                        "stays at %s s", ATTACH_TIMEOUT_ENV, named, ATTACH_INIT_WAIT_S)
        return float(ATTACH_INIT_WAIT_S)


def load_config(path: Path) -> dict:
    config = dict(DEFAULTS)
    config.update(tomllib.loads(path.read_text()))
    for name in ("comfy_dir", "out_dir"):
        config[name] = home_path(config[name], name)
    dirs = [home_path(entry, "template_dirs") for entry in config["template_dirs"]]
    config["template_dirs"] = [d if d.is_absolute() else REPO / d for d in dirs]
    config["model_dir"] = config["comfy_dir"] / "models" / "diffusion_models"
    config["tokenizer_dir"] = tokenizer_dir(config)
    config["attach_pace_s"] = float(config["attach_pace_s"]) or attach_pace_default()
    return config


def read_config(parser: argparse.ArgumentParser, path: str) -> dict:
    """``load_config`` for a command: a folder of an account that is not here ends it as a usage error."""
    try:
        return load_config(Path(path))
    except ClusterConfigError as exc:
        parser.error(f"{path}: {exc}")


class TokenCounter:
    """Count a prompt the way comfy's tokenizer for this family counts it.

    comfy drops the tokenizer's own end token from each word it tokenizes and
    appends exactly one at the end of the stream, then pads up to that
    stream's floor (comfy/sd1_clip.py SDTokenizer.tokenize_with_weights). The
    tokenizer file comfy ships appends the same end token to a whole prompt, so
    the count is that length raised to the floor. Calibration: the chroma
    prompt the runtime refused at uly2 counts 101 here, which is the length
    that refusal named (2026-09-02).

    A count nobody can read is not guessed. A family with no shipped tokenizer
    file, a missing file, and a prompt carrying comfy's weight syntax all
    answer None, and the caller keeps the label its guards gave.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self._tokenizers: dict[str, object] = {}

    def __call__(self, family: str, text: str) -> int | None:
        stream = TEXT_STREAMS.get(family)
        if stream is None or WEIGHT_SYNTAX.search(text):
            return None
        tokenizer = self._tokenizer(stream.file)
        if tokenizer is None:
            return None
        return max(len(tokenizer.encode(text).ids), stream.floor)

    def _tokenizer(self, name: str):
        """The loaded tokenizer, or None, said once per file rather than per cell."""
        if name not in self._tokenizers:
            path = self.directory / name
            try:
                from tokenizers import Tokenizer

                self._tokenizers[name] = Tokenizer.from_file(str(path))
            except Exception as exc:  # tokenizers raises a bare Exception
                log.warning("token counts unavailable for %s: %s", path, exc)
                self._tokenizers[name] = None
        return self._tokenizers[name]


def split_quant(stem: str) -> tuple[str, str]:
    """Split a checkpoint stem into its artifact base and its quant tokens.

    Separators normalise first, so ``int8-convrot`` meets the ``int8_convrot``
    token, and residue words drop after, so ``-comfy-`` in one sibling's name
    does not file it away from the other."""
    low = re.sub(r"[^a-z0-9]+", "_", stem.lower())
    tokens: list[str] = []
    while True:
        for candidate in QUANT_TOKENS:
            if candidate in low:
                tokens.append(candidate)
                low = low.replace(candidate, "", 1)
                break
        else:
            break
    for word in RESIDUE_TOKENS:
        low = low.replace(word, "")
    for pattern in RESIDUE_PATTERNS:
        low = re.sub(pattern, "", low)
    return re.sub(r"[^a-z0-9]+", "", low), "+".join(tokens)


def sampler_keeps_uncond(sampler_name: str) -> bool:
    """Whether this sampler still runs the unconditional pass at CFG 1.0.

    The runtime's rule (topology.sampler_keeps_uncond_at_cfg1) is the one
    home, so a sweep label and the render it predicts read the same sampler
    the same way. Keeping the pass means comfy folds cond and uncond into one
    call of batch 2, which a cfg topology splits across its two ranks (krea2
    at cfg2, 2026-09-02).
    """
    return sampler_keeps_uncond_at_cfg1(sampler_name)


def _prompt_behind(graph: dict, link: object, seen: frozenset = frozenset()) -> str | None:
    """The prompt one conditioning link carries, or None when the walk ends.

    A slot may link through a conditioning node (guides, image conditioning,
    an LTX shot list), which returns each stream on the slot it took it from,
    so the walk follows the input named for the output slot it arrived on.
    Following any input instead would hand the negative slot the positive
    prompt on every template that carries one of those nodes.
    """
    if not (isinstance(link, list) and len(link) == 2 and str(link[0]) in graph):
        return None
    node_id, slot = str(link[0]), link[1]
    if node_id in seen:
        return None
    inputs = graph[node_id]["inputs"]
    for name in TEXT_WIDGETS:
        if isinstance(inputs.get(name), str):
            return inputs[name]
    if set(COND_SLOTS) <= set(inputs) and isinstance(slot, int) and slot < len(COND_SLOTS):
        return _prompt_behind(graph, inputs[COND_SLOTS[slot]], seen | {node_id})
    links = [value for value in inputs.values() if isinstance(value, list)]
    return _prompt_behind(graph, links[0], seen | {node_id}) if len(links) == 1 else None


def prompt_texts(graph: dict) -> dict[str, str]:
    """The prompt each conditioning slot of the first sampler resolves to.

    Only a sampler of this pack's own carries the pair under test; the
    conditioning nodes above it carry the same slot names. A second sampler
    stage renders the same pair, so the first one answers for the graph. A pair
    the walk cannot resolve is no pair at all: counting one side twice would
    say two streams match when nothing was read.
    """
    samplers = [node_id for node_id, node in graph.items()
                if node["class_type"].startswith("DGXMonarch")
                and set(COND_SLOTS) <= set(node["inputs"])]
    if not samplers:
        return {}
    sampler = min(samplers, key=int)
    found = {slot: _prompt_behind(graph, graph[sampler]["inputs"][slot])
             for slot in COND_SLOTS}
    return {} if any(text is None for text in found.values()) else found


# Families whose counted stream (TEXT_STREAMS) is not the conditioning tensor
# the runtime's pair tag reads: Anima's count is its T5 ids, the tag its Qwen3
# rows, so the texts stand in and the predicted tag stays the runtime's. Since
# 2026-11-10 no Anima row reads the tag (row 47 was withdrawn), so for Anima the
# prediction decides nothing.
_COUNT_IS_NOT_THE_TAGGED_ROWS = frozenset({"anima"})


def auto_pair_differs(facts: dict, cell: dict | None = None) -> bool:
    """The runtime's pair tag for this graph, predicted (cfg_pair.text_rows_differ).

    The runtime reads the encoded text rows, which the graph does not hold.
    Where the cell carries a token count for both prompts of a stream the tag
    reads, the counts decide, so two texts of equal rows read as equal.
    Otherwise two different texts stand in for different rows, which holds on
    every shipped template; two texts of equal rows would then read true here
    and false at render time, where the pair-scoped cfg rows (Krea2 15 on
    BF16, Chroma 20, Chroma 19 on BF16 and INT8, Qwen-Image 68 and Boogu 79 on
    FP8 storage) give way to Ulysses.
    """
    counts = (cell or {}).get("text_tokens") or {}
    if len(counts) > 1 and (cell or {}).get("family") not in _COUNT_IS_NOT_THE_TAGGED_ROWS:
        return len(set(counts.values())) > 1
    return len(set(facts.get("prompts", {}).values())) > 1


def cfg_pair_refused(facts: dict, cell: dict) -> bool:
    """Whether the Worker refuses this prompt pair on every cfg topology (nodes/auto_streams.py).

    Only a pixel-space grid does: the pad mask of an unequal pair has no latent
    grid to land on there. The graph shows that grid by the node that builds it.
    """
    channels = 3 if facts.get("pixel_space") else 4
    return auto_streams.cfg_pair_refused(cfg_cond_padding_for(cell["family"]), (1, channels, 8, 8),
                                         auto_pair_differs(facts, cell), None)


def auto_tags(facts: dict, cell: dict) -> dict:
    """What auto reads beside the family, the quant, the size and the world (nodes/common.resolve_topology)."""
    return {"cfg_value": facts["cfg"], "batch_size": cell["batch"],
            "keeps_uncond": bool(facts.get("auto_keeps_uncond")), "variant": cell.get("variant"),
            "pair_differs": auto_pair_differs(facts, cell), "pair_kind": auto_pair_kind(cell),
            "cfg_refused": cfg_pair_refused(facts, cell)}


def auto_pair_kind(cell: dict) -> str | None:
    """The runtime's pair-scope kind for this cell (topology_cfg_evidence.pair_kind).

    The runtime reads it from the header: an MXFP8 or NVFP4 file, mixed or
    uniform, reads apart from an FP8 one there, so a pair-scoped cfg row keeps
    its equal pair. The cell names the artifact's format from its file name.
    """
    artifact = cell.get("artifact_quant") or ""
    return BLOCK_SCALED_FP8 if any(kind in artifact for kind in BLOCK_SCALED) else None


def text_token_counts(prompts: dict[str, str], family: str, count_tokens) -> dict[str, int]:
    """Token count per prompt, or {} when any one of them cannot be counted."""
    counts = {slot: count_tokens(family, text) for slot, text in prompts.items()}
    return {} if not counts or any(count is None for count in counts.values()) else counts


# The stock load nodes that name a file in comfy's input folder, by the input
# the converted graph carries it on. Comfy's own validation rejects a template
# naming media the rig does not have, cell after cell, so the matrix prunes it
# and says which files are missing.
MEDIA_INPUTS = {"LoadImage": "image", "LoadImageMask": "image",
                "LoadVideo": "file", "LoadAudio": "audio"}
# Comfy annotates a file picked from another folder, and reads the file from
# the folder the annotation names (folder_paths.get_annotated_filepath); a
# plain name is the input folder's. A subfolder path resolves under that folder.
MEDIA_ANNOTATIONS = {" [input]": "input", " [output]": "output", " [temp]": "temp"}


def missing_media(graph: dict, input_dir: Path) -> list[str]:
    """The media files this graph names that ComfyUI's folders do not hold.

    The output and temp folders sit beside ``input_dir`` under ComfyUI's root,
    where the runner reads every leg's output too. A missing file from another
    folder keeps its annotation in the answer. An input converted to a link
    carries a list rather than a name, so it claims nothing here: the file it
    resolves to is not in the graph. A folder that does not exist answers
    nothing either, since every name would read as missing and the whole video
    half of the sweep would prune itself.
    """
    roots = {"input": input_dir, "output": input_dir.parent / "output",
             "temp": input_dir.parent / "temp"}
    missing = []
    for node in graph.values():
        widget = MEDIA_INPUTS.get(node.get("class_type", ""))
        name = node.get("inputs", {}).get(widget) if widget else None
        if not isinstance(name, str) or not name:
            continue
        folder = "input"
        for annotation, where in MEDIA_ANNOTATIONS.items():
            if name.endswith(annotation):
                name, folder = name[:-len(annotation)], where
                break
        root = roots[folder]
        if root.is_dir() and not (root / name).exists():
            missing.append(name if folder == "input" else f"{name} [{folder}]")
    return sorted(set(missing))


def render_model_chain(graph: dict) -> set[str]:
    """Every node on a model chain a render reads, from each render node up to its loader.

    The walk follows each input RENDER_MODEL_INPUTS names, then the input
    named model on every node above it, so a node wired nowhere, or only into
    the scheduler, is on no chain.
    """
    links = [node["inputs"].get(name) for node in graph.values()
             for name in RENDER_MODEL_INPUTS.get(node["class_type"], ())]
    chain: set[str] = set()
    while links:
        link = links.pop()
        if not (isinstance(link, list) and len(link) == 2 and str(link[0]) in graph):
            continue
        node_id = str(link[0])
        if node_id not in chain:
            chain.add(node_id)
            links.append(graph[node_id]["inputs"].get("model"))
    return chain


def skip_layer_guidance_on(graph: dict) -> bool:
    """Whether a Skip Layer Guidance (DGX Monarch) node on a render's model chain skips a layer.

    The runtime reads the skip off the model a render holds, so a node off
    every render_model_chain claims nothing. One active node on a chain makes
    the render's skip active: a later node with empty lists keeps it and a
    later active one replaces it, as stock's chained nodes do. The runtime's
    own predicate decides, so layer lists that hold no digit read off, as the
    node freezes them to no skip at all. A node whose widgets the graph wires
    instead of writing makes no claim here.
    """
    for node_id in render_model_chain(graph):
        node = graph[node_id]
        if node["class_type"] != SKIP_LAYER_GUIDANCE_CLASS:
            continue
        try:
            if skip_layer_guidance_active(
                    {name: node["inputs"].get(name) for name in SKIP_LAYER_GUIDANCE_WIDGETS}):
                return True
        except ValueError:
            continue
    return False


def graph_facts(graph: dict) -> dict:
    """What the matrix needs to know about one API graph."""
    unets = {nid: node["inputs"]["unet_name"] for nid, node in graph.items()
             if node["class_type"] in UNET_CLASSES and "unet_name" in node["inputs"]}
    loras = [nid for nid, node in graph.items() if node["class_type"] == LORA_CLASS]
    classes = {node["class_type"] for node in graph.values()}
    width = height = 0
    cfg, batch, video = None, 1, False
    batch_node, sampler, sampler_class = "", "", ""
    for node_id, node in graph.items():
        inputs = node["inputs"]
        if isinstance(inputs.get("sampler_name"), str):
            sampler, sampler_class = inputs["sampler_name"], node["class_type"]
        if isinstance(inputs.get("width"), int) and isinstance(inputs.get("height"), int) \
                and inputs["width"] * inputs["height"] > width * height:
            width, height = inputs["width"], inputs["height"]
        if isinstance(inputs.get("cfg"), (int, float)):
            cfg = float(inputs["cfg"])
        if isinstance(inputs.get("batch_size"), int) and not batch_node:
            batch, batch_node = inputs["batch_size"], node_id
        video = video or any(name in inputs for name in LENGTH_WIDGETS)
    # The probe rewrite decides the probe leg, not a class-name prefix: the
    # step count of an ideogram4 or LTX graph lives in a scheduler node of the
    # family's own, and a staged graph gets one step per stage.
    probe, probe_reason = probe_support(graph)
    # The graph's pixel size through the runtime's own megapixel definition:
    # the driver reads the latent grid times comfy's ratio for the model, the
    # same number wherever the latent node divides by that ratio.
    return {
        "unets": unets, "cond_node": min(unets, key=int) if unets else "",
        "loras": sorted(loras, key=int), "megapixels": spatial_megapixels(height, width),
        "dual_model": any(graph[nid]["class_type"] == UNET_CLASSES[1] for nid in unets),
        "skip_layer_guidance": skip_layer_guidance_on(graph),
        "packed": bool(classes & PACKED_CLASSES), "audio": "SaveAudioAdvanced" in classes,
        "cfg": cfg, "batch": batch, "probe": probe, "probe_reason": probe_reason,
        "sampler": sampler, "sampler_keeps_uncond": sampler_keeps_uncond(sampler),
        # What auto reads: the runtime tags the latent only from a sampler
        # node that names the sampler (UNCOND_TAGGING_SAMPLERS). The refuse:P
        # rule keeps the raw fact, since comfy keeps the pass on every path.
        "auto_keeps_uncond": (sampler_keeps_uncond(sampler)
                              and sampler_class in UNCOND_TAGGING_SAMPLERS),
        "batch_node": batch_node, "batch_widget": bool(batch_node),
        "klass": "video" if video else "image",
        "pixel_space": "EmptyChromaRadianceLatentImage" in classes,
        "prompts": prompt_texts(graph),
        # The graph itself, for the rules that hand it to a runtime check
        # rather than restate what the check would read. It rides in the facts
        # and never in a cell: a cell is an identity and a label, not a copy of
        # the template.
        "graph": graph,
    }


def resident_text_encoder_gib(graph: dict, comfy_dir: Path) -> float:
    """On-disk GiB of every text-encoder file this graph's CLIP loaders place.

    Local mode runs the driver and the worker on the same box (docs/SWEEP.md
    section 1), so a stock DiT load there competes against whatever the CLIP
    loader already put in MemAvailable, not against an empty one. Only
    models/text_encoders is read: a name that is not a file there, even one
    comfy finds in its legacy models/clip folder, prices as absent.
    """
    te_dir = comfy_dir / "models" / "text_encoders"
    total = 0
    for node in graph.values():
        widgets = TEXT_ENCODER_LOADER_CLASSES.get(node.get("class_type", ""))
        if not widgets:
            continue
        for widget in widgets:
            name = (node.get("inputs") or {}).get(widget)
            path = te_dir / name if isinstance(name, str) else None
            if path is not None and path.is_file():
                total += path.stat().st_size
    return round(total / 2**30, 1)


def artifact_sets(unets: dict[str, str], files: list[Path],
                  extras: dict[str, list[str]]) -> tuple[list[dict[str, str]], list[str]]:
    """One artifact set per quant every loader in the graph can supply.

    ``extras`` names the loader it extends: a key is the checkpoint that loader
    ships, and the files under it join that loader's pool whatever they are
    called. A key no loader carries is reported rather than dropped."""
    by_base: dict[str, dict[str, str]] = {}
    for path in files:
        base, quant = split_quant(path.stem)
        by_base.setdefault(base, {})[quant] = path.name
    loader_base = {nid: split_quant(Path(name).stem)[0] for nid, name in unets.items()}
    extra_pruned: list[str] = []
    for stem, names in (extras or {}).items():
        owner = split_quant(Path(stem).stem)[0]
        if owner not in set(loader_base.values()):
            extra_pruned.append(f"artifact_groups key {stem!r} names no loader in this graph")
            continue
        for extra in names:
            by_base.setdefault(owner, {})[split_quant(Path(extra).stem)[1]] = extra
    shared: set[str] | None = None
    for base in loader_base.values():
        available = set(by_base.get(base, {}))
        shared = available if shared is None else (shared & available)
    pruned = extra_pruned + [
        f"{by_base[base][quant]} (not every loader in this graph has this quant)"
        for base in sorted(set(loader_base.values()))
        for quant in sorted(set(by_base.get(base, {})) - (shared or set()))]
    sets = [{nid: by_base[loader_base[nid]][quant] for nid in unets}
            for quant in sorted(shared or set())]
    return sets, pruned


class ConfigError(Exception):
    """The sweep TOML says something this harness cannot read."""


def lora_stack(template: str, facts: dict, lora_names: list[str]) -> list[dict]:
    """The LoRA-on arm's stack: one entry per loader, in node-id order.

    Every loader runs at LORA_CELL_STRENGTH, whatever its graph says, except in
    a template of GRAPH_LORA_STRENGTH_TEMPLATES, which keeps the strength its
    loader names because that strength is what the template compares.
    """
    if not (facts["loras"] and lora_names):
        return []

    def strength(node_id: str) -> float:
        if template in GRAPH_LORA_STRENGTH_TEMPLATES:
            value = facts["graph"][node_id]["inputs"].get("strength_model")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
        return LORA_CELL_STRENGTH

    return [{"node": nid, "name": name, "strength": strength(nid)}
            for nid, name in zip(facts["loras"], lora_names, strict=True)]


def template_extras(config: dict, template: str, facts: dict) -> dict[str, list[str]]:
    """The artifact_groups entry for one template, in the dict form. An array
    names extras for the base loader; the table keys each loader's checkpoint."""
    extras = config["artifact_groups"].get(template, {})
    if isinstance(extras, dict):
        return extras
    if isinstance(extras, list):
        return {facts["unets"][facts["cond_node"]]: list(extras)}
    raise ConfigError(f"artifact_groups.{template!r} is a {type(extras).__name__}; write an "
                      "array of extras for the base loader, or a table keyed by each "
                      "loader's own checkpoint")


def refusal_label(text: str) -> str | None:
    """The refusal class a message carries, or None when it carries no lone tag."""
    tag = parse_refusal_tag(text)
    return f"refuse:{tag.refusal_class.value}" if tag else None


def _label_from(exc: BaseException) -> str:
    return refusal_label(str(exc)) or "refuse:untyped"


def _guard(call, *args, **kwargs) -> str | None:
    try:
        call(*args, **kwargs)
    except Exception as exc:
        return _label_from(exc)
    return None


class PinConfigError(ValueError):
    """A checkpoint pin config whose load the matrix cannot predict, by file and key."""


def _config_hits_spark(config: object) -> bool:
    """Whether ComfyUI's walk reaches a spark entry ahead of any non-object or non-spark kernel."""
    for entry in config if isinstance(config, list) else [config]:
        if not isinstance(entry, dict):
            return False
        method = entry.get("attention")
        if isinstance(method, str) and method in attention_pins.KNOWN_KERNELS:
            return method == attention_pins.SPARK
    return False


def _comfy_load_fails(config: object, *, binds_spark: bool | None = True) -> bool:
    """Whether ComfyUI's own walk over this decoded config raises at load for the target tree.

    ``ComfyAttention._load_from_state_dict`` (comfy/ldm/modules/attention.py)
    calls ``.get`` on each entry in order and stops at the first kernel it
    binds. Sol and INT8 bind on the GB10 this harness drives, and so does spark
    from ComfyUI 0.48.0 on (``binds_spark=True``), which raises there on a spark
    entry whose ``keep_percent`` is not a number between 0 and 100. ComfyUI 0.45
    to 0.47 (``binds_spark=False``) do not know spark: they log it as an unknown
    method and continue walking to the next entry. When target spark capability
    is unavailable (``binds_spark=None``), a config reaching a spark entry cannot
    be predicted and returns True. An entry that is not an object before the
    bound kernel raises, and so does a config that is not an object or a list at
    all. An ``attention`` value that is not a string fails nothing: ComfyUI logs
    it as an unknown method and reads the next entry, and ``attention_pins._declared``
    skips it too.
    """
    for entry in config if isinstance(config, list) else [config]:
        if not isinstance(entry, dict):
            return True
        method = entry.get("attention")
        if isinstance(method, str) and method in attention_pins.KNOWN_KERNELS:
            if method != attention_pins.SPARK:
                return False
            if binds_spark is False:
                continue
            if binds_spark is None:
                return True
            # ComfyUI 834c9a9f raises unless 0 < keep_percent < 100 (or on a share that is not a
            # number). Its comparison takes a JSON true for 1, so that file loads at one percent.
            keep = entry.get("keep_percent", 20.0)
            return not (isinstance(keep, (int, float)) and 0 < keep < 100)
    return False


def _pin_config(handle, path: Path, key: str, tensor,
                *, binds_spark: bool | None = None) -> object:
    """One config tensor decoded as ComfyUI decodes it, or PinConfigError."""
    where = f"{path.name}: {key}"
    if tensor.dtype != PIN_CONFIG_DTYPE:
        raise PinConfigError(f"{where} is {tensor.dtype}, not the uint8 JSON ComfyUI writes")
    if tensor.nbytes > PIN_CONFIG_MAX_BYTES:
        raise PinConfigError(f"{where} holds {tensor.nbytes} bytes, past the "
                             f"{PIN_CONFIG_MAX_BYTES} the matrix reads")
    handle.seek(tensor.start)
    try:
        config = json.loads(handle.read(tensor.nbytes))
    except ValueError:
        raise PinConfigError(f"{where} is not JSON, so ComfyUI's load fails on it") from None
    if binds_spark is None and _config_hits_spark(config):
        raise PinConfigError(f"{where} names {attention_pins.SPARK}, and target ComfyUI spark "
                             "support is unavailable, so the matrix cannot predict its load")
    if _comfy_load_fails(config, binds_spark=binds_spark):
        raise PinConfigError(f"{where} holds an entry that is not an object ahead of "
                             "every kernel ComfyUI binds, or a spark share not between 0 and 100, "
                             "so ComfyUI's load fails on it")
    return config


def checkpoint_pins(paths: Iterable[Path], *, comfy_dir: Path | str | None = None,
                    binds_spark: bool | None = None) -> dict[str, attention_pins.BlockPin]:
    """The attention pins these checkpoint files declare, read from their headers.

    ComfyUI decodes each ``<module>.comfy_attention.config`` tensor's bytes as
    JSON when the checkpoint loads (comfy/ldm/modules/attention.py,
    ``ComfyAttention._load_from_state_dict``), and binds a config only on that
    module, the one ``ConfigurableModule`` it builds. The runtime's own reader
    (``attention_pins.block_pin``) turns that JSON into the kernel it names, so
    a config naming no kernel ComfyUI knows pins nothing here either.

    Spark capability comes from ``binds_spark`` or from inspecting
    ``comfy/ldm/modules/attention.py`` under ``comfy_dir``
    (``attention_pins.comfy_supports_spark``). On ComfyUI 0.45 to 0.47 spark
    entries are ignored and loading falls through to the next entry or none; on
    0.48.0 and later spark validates ``0 < keep_percent < 100`` and binds. When
    neither ``binds_spark`` nor a readable ``comfy_dir`` establishes spark
    support, a config reaching spark raises ``PinConfigError`` rather than
    assuming modern support; non-spark configs still resolve normally.
    """
    spark_support = (binds_spark if binds_spark is not None
                     else attention_pins.comfy_supports_spark(comfy_dir))
    pins: dict[str, attention_pins.BlockPin] = {}
    for path in paths:
        try:
            tensors = read_safetensors_header(str(path)).tensors
        except (OSError, ValueError):
            continue
        wanted = sorted((key, tensor) for key, tensor in tensors.items()
                        if key.endswith(PIN_CONFIG_SUFFIX))
        if not wanted:
            continue
        try:
            with open(path, "rb") as handle:
                for key, tensor in wanted:
                    config = _pin_config(handle, path, key, tensor, binds_spark=spark_support)
                    pin = attention_pins.block_pin(SimpleNamespace(config=config),
                                                   binds_spark=spark_support)
                    if pin is not None:
                        pins[f"{path.name}:{key}"] = replace(pin, bound=True)
        except OSError:
            continue
    return pins


def pinning_loras(config: dict, lora_names: list[str]) -> list[str]:
    """The named LoRA files whose ``comfy_attention`` configs ComfyUI stages, from headers only.

    ComfyUI turns such a key into an object patch that re-pins or unpins the
    module at a nonzero strength (comfy/lora.py, comfy/model_patcher.py), and
    the runtime guard reads those patches (``attention_pins.effective_pins``).
    The matrix reads checkpoint pins only, so build_cells drops a LoRA arm that
    carries one rather than label it. Which keys count is the runtime's own
    question (``attention_pins_source.lora_pin_paths``): one that names no module
    path ComfyUI resolves pins nothing, so its LoRA keeps the arm. A config that
    names no kernel still counts, because it takes a checkpoint's pin away.
    """
    loras = config["comfy_dir"] / "models" / "loras"
    found = []
    for name in lora_names:
        try:
            tensors = read_safetensors_header(str(loras / name)).tensors
        except (OSError, ValueError):
            continue
        if attention_pins_source.lora_pin_paths(tensors):
            found.append(name)
    return found


def pin_summary(pins: dict[str, attention_pins.BlockPin] | None,
                topo: Topology, launch_quant: str | None = None) -> attention_pins.PinSummary | None:
    """What one rank of this topology renders of these pins, by the runtime's summary.

    ``attention_pins.summarize`` decides which pins run: sequence parallelism
    drops every one. The stand-in carries the pins where the load scan caches
    them on a loaded model, and they are the checkpoint's own by construction
    (build_cells drops a LoRA arm that pins), so in a world of one GPU they ask
    nothing, as the runtime's ``checkpoint_only`` reads them. That attribute's
    name is private to attention_pins (``_SCAN_ATTR``), and the harness reads
    it on purpose so the src tree stays untouched: a rename there breaks the
    pinned tests here at once, with an AttributeError.

    Under FSDP a bf16 or fp16 file (``launch_quant``) takes the shard build,
    which reloads the weights through ``load_state_dict`` without the config
    keys, so ComfyAttention clears every pin and the record says dropped
    (``attention_pins.note_injected``). The launch check does not count the
    uint8 config tensors (``fsdp_islands.proof_bytes_by_dtype``), so a pinned
    header reaches that build. A checkpoint ComfyUI loads as quantized tensors
    takes the direct wrap, which keeps its pins (adapters/fsdp.py). The runtime
    picks the path by that, not by the launch kind; an fp8 file whose weights
    load as plain float8 tensors would take the shard build, and no listed fp8
    file pins.
    """
    if not pins:
        return None
    if topo.fsdp and launch_quant in ("bf16", "fp16"):
        pins = {key: replace(pin, cleared=True, bound=False) for key, pin in pins.items()}
    loaded = SimpleNamespace(model=SimpleNamespace(**{attention_pins._SCAN_ATTR: dict(pins)}))
    return attention_pins.summarize([loaded], sequence_parallel=topo.sequence_parallel > 1,
                                    checkpoint_only=True)


def pin_refusal(pins: dict[str, attention_pins.BlockPin] | None, topo: Topology,
                family: str, world: int, launch_quant: str | None = None) -> BaseException | None:
    """The refusal the pin guard raises for these pins on this topology, or None.

    The worker's own call (actor/sample_protocol.py): the guard reads the
    running pins when a rank renders alone, at world below 2, and the live
    ones on every other topology.
    """
    try:
        attention_pins.assert_waived(pin_summary(pins, topo, launch_quant), asdict(topo),
                                     family=family, alone=world < 2)
    except Exception as exc:
        return exc
    return None


def loader_mesh(preset: str, world: int) -> SimpleNamespace:
    """What the loader node's own preflight reads off a live mesh.

    The preset and the world are the whole of it: the check resolves the
    topology from the two and makes no claim on an auto preset or a handle
    that names no world.
    """
    return SimpleNamespace(topology_preset=preset,
                           handle=SimpleNamespace(world=world, defunct=False))


def batch_graph(cell: dict, facts: dict) -> dict:
    """The graph as the runner queues it, for a check that reads the batch.

    ``run.patch_graph`` writes a toggled batch into the one node the matrix
    read it from, so a cell the batch toggle made runs a graph the file on disk
    does not carry. A check handed that file would read the old literal and
    answer for a cell nobody runs.
    """
    node, graph = cell.get("batch_node") or "", facts["graph"]
    if not cell.get("batch_toggled") or node not in graph:
        return graph
    inputs = {**graph[node]["inputs"], "batch_size": cell["batch"]}
    return {**graph, node: {**graph[node], "inputs": inputs}}


def label_cell(cell: dict, facts: dict, world: int) -> tuple[str, str, bool, list[str]]:
    """Return (label, basis, waiver, waivable guards), cheapest fatal rule first."""
    if cell.get("upstream_refusal"):
        # This is the loader's actual header predicate, ahead of every
        # topology and capacity question. A Z-Image family word does not
        # decide it: only the L2P layout (local_decoder and no dec_net), or a
        # weight scale ComfyUI would drop, does.
        return "refuse:P", "guard", False, []
    if cell.get("upstream_gated"):
        # The adapter cannot run this artifact and the current comfy admits it
        # anyway, so a render here thrashes the host rather than refusing. No
        # cell of this template runs until upstream lands.
        return "skip:upstream-gated", "config", False, []
    if not cell["unets"]:
        return "skip:no-artifact", "disk", False, []
    family, quant, levers = cell["family"], cell["quant"], cell["levers"]
    if family == "unknown":
        # No family means no family gate armed. A render here proves nothing.
        return "skip:unknown-family", "disk", False, []
    adapter = ADAPTER_BY_FAMILY.get(family)
    if levers.get("comfy_managed") == "on" and (levers.get("slab_weights") == "on"
                                                or levers.get("lora_low_rss") == "on"):
        return "refuse:untyped", "guard", False, []
    try:
        topo = (choose_auto_topology(family, quant, facts["megapixels"], world,
                                     **auto_tags(facts, cell)).topology
                if cell["preset"] == "auto" else topology_from_preset(cell["preset"], world))
    except Exception as exc:
        return _label_from(exc), "guard", False, []
    # ring_pad is waivable and fires on token counts only the driver knows.
    guards = ["ring_pad"] if topo.ring > 1 else []
    # The dual_model_cfg grant in actor/worker.py _inject_for_topology, clause
    # for clause. It reads the adapter flag and never the graph, so the uncond
    # loader is a separate question below.
    dual = (family in DUAL_MODEL_CFG_FAMILIES
            and topo.cfg == 2 and topo.ulysses * topo.ring == 1
            and world == 2 and not topo.fsdp)
    # actor/sample_protocol.py dual_model_cfg2_slot: one checkpoint per rank,
    # so the split guider needs the second loader this graph did not place.
    if dual and not facts["dual_model"]:
        return "refuse:P", "guard", False, guards
    # Load order first, sample order after. The header check runs on the driver
    # at the loader node; the worker then refuses comfy-managed residency before
    # it reads a weight, reads the live quant and the LoRA stack, and binds the
    # adapter last (nodes/loaders.py, actor/store_fsdp.py, actor/worker.py).
    #
    # The batch check is the first of them. nodes/loaders.py runs it above the
    # footprint card and above every residency policy, because no budget and
    # no consent can change an indivisible batch. It reads the literal batch out
    # of the graph the way the driver does, so a latent source the driver
    # cannot price makes no claim here either (2026-09-04: cell 2b172a2d45c8
    # scored FINDING for its label while the runtime answered class P). Each
    # loader node passes its own id, so the check prices only its samplers.
    graph = batch_graph(cell, facts)
    loaders = [key for key, node in graph.items() if node.get("class_type") in UNET_CLASSES]
    if topo.dp > 1 and (found := next(filter(None, (
            _guard(preflight_graph_batch_divides_dp, loader_mesh(cell["preset"], world), graph, key)
            for key in loaders)), None)):
        return found, "guard", False, guards
    if topo.fsdp and (found := _guard(validate_fsdp_launch_quant,
                                      cell["launch_quant"] or "unknown")):
        return found, "guard", False, guards
    if levers.get("comfy_managed") == "on" and (cell["loras"] or topo.fsdp or facts["dual_model"]):
        return "refuse:P", "guard", False, guards
    if topo.fsdp:
        if found := next((label for token, label in BLOCK_SCALED.items()
                          if token in cell["artifact_quant"]), ""):
            return found, "name-token", False, guards
        # On an explicit FSDP preset the LoRA loader's driver-side preflight
        # (nodes/loaders.py _preflight_fsdp_lora_checkpoint_property) refuses a
        # stack on a comfy-kitchen quantized checkpoint (scaled fp8, fp8mixed,
        # int8, with or without convrot) before dispatch, whatever
        # lora_low_rss is set to. An auto preset skips that preflight, and the
        # worker backstop (fsdp_lora_admission.refuse_unless_fsdp_lora_admits,
        # called from adapters/fsdp.apply_fsdp_capacity_mode) answers the same
        # class from live evidence. Either way the label is class P.
        if cell["loras"] and cell.get("fsdp_lora_admission") and (
                found := _guard(refuse_fsdp_lora_checkpoint_property,
                                cell["fsdp_lora_admission"])):
            return found, "guard", False, guards
        # nodes/gate_identity.py authorize_normal_render authorizes every
        # dual-model dispatch with both residency levers off, so its LoRA stack
        # meets the worker check at lora_low_rss False whatever the lever asked.
        low_rss = False if facts["dual_model"] else \
            {"on": True, "off": False}.get(levers.get("lora_low_rss"))
        if found := _guard(validate_fsdp_launch_loras, cell["loras"], low_rss):
            return found, "guard", False, guards
        # actor/fsdp_lora.py's in-bake dtype check refuses class P when a patched
        # weight is stored fp32 but runs bf16. Whether comfy casts it is family
        # model code the header cannot show, so only a family measured to cast
        # takes the label (FSDP_LORA_LIVE_CAST_FAMILIES); the low-RSS guard above
        # answers first.
        if (cell["loras"] and cell.get("fsdp_lora_f32_patched")
                and family in FSDP_LORA_LIVE_CAST_FAMILIES):
            return "refuse:P", "header", False, guards
    if family == "omnigen2":
        if found := _guard(omnigen2._assert_ring_only_topology, topo.ulysses):
            return found, "guard", False, guards
    if family == "wan_scail":
        # The Worker reads the degrees it initialized at injection; the cell's
        # topology carries the same ring degree and sequence-parallel world.
        if found := _guard(wan_variants.assert_scail_ring_degree,
                           topo.ring, topo.ulysses * topo.ring):
            return found, "guard", False, guards
    if family == "ideogram4":
        # The adapter refuses a Ulysses degree that does not divide comfy's 18
        # Ideogram4 heads at injection (adapters/pixeldit.py, #137).
        if found := _guard(refuse_indivisible_heads, pixeldit.IDEOGRAM4_HEADS, topo.ulysses,
                           family="ideogram4", divisors=pixeldit.IDEOGRAM4_DIVISORS):
            return found, "guard", False, guards
    if adapter is not None:
        if found := (_guard(assert_cfg_parallel_supported, adapter, topo.cfg, dual)
                     or _guard(assert_sp_quant_supported, adapter,
                               topo.ulysses * topo.ring, quant)):
            return found, "guard", False, guards
    # The worker proves the kernel carries this family's head dimension before it
    # binds the sharded forward, substituting one that does where the table
    # offers it and refusing class P where nothing carries it.
    # ``resolved_kernel`` has already applied the substitution, so this asks the
    # published-limit half about the kernel that will run, and restates nothing.
    if adapter is not None and topo.ulysses * topo.ring > 1 and (
            found := _guard(attention_capability.assert_static_capability,
                            resolved_kernel(cell, facts, world), family,
                            adapter.attention_head_dim)):
        return found, "guard", False, guards
    # Sample time from here: nothing below is read until the sampler runs.
    # The driver's cfg and dp preflight answers first, for MiniMax H3 and for
    # MiniMax-H3-Image alike: one predicate, each family's own sentence
    # (nodes/render_preflight.py preflight_minimax_h3_topology). It runs before
    # any Worker call, so it answers ahead of the pin guard below, which every
    # MiniMax-H3-Image file would otherwise meet on cfg2.
    capped = H3_BATCH_CAPPED.get(family)
    if capped and minimax_h3.minimax_h3_topology_would_reject(topo.cfg, topo.dp):
        return _label_from(RuntimeError(capped)), "guard", False, guards
    # The driver's Skip Layer Guidance preflight runs at the render submit right
    # after the MiniMax one, once the topology resolves and before any Worker
    # call (nodes/model_patch_preflight.py), so it answers ahead of every rule
    # below. The reason is the runtime's own function. Its two-checkpoint arm
    # reads the graph's second loader, the guider request the driver reads; the
    # local `dual` above is the dm-cfg2 grant, a different question.
    if facts.get("skip_layer_guidance") and skip_layer_guidance_refusal_reason(
            cfg=topo.cfg, sp=topo.ulysses * topo.ring, family=family,
            family_honours=bool(getattr(adapter, "sp_honours_block_replace", False)),
            dual_model=bool(facts["dual_model"])) is not None:
        return "refuse:P", "guard", False, guards
    # The same preflight then refuses a LoRA on a quantized file whose cluster
    # bake renders wrong, on every topology and session, with the runtime's own
    # predicate (lora_quant_guard.py, TROUBLESHOOTING #129). It reads the
    # header's quantization kind, which equals the topology kind here for every
    # kind it refuses.
    if lora_refused(family, quant, cell["loras"]):
        return "refuse:P", "guard", False, guards
    if facts["packed"] and (topo.cfg > 1 or topo.dp > 1):
        return "refuse:P", "guard", False, guards
    if topo.dp > 1 and cell["batch"] % topo.dp:
        # The graph named no literal the loader node could read, so the answer
        # arrives at the render submit instead, with the real tensor in hand
        # (nodes/render_validation.py validate_render_topology). Both sites
        # build one refusal, so the class is the same and the load is the only
        # difference.
        return _label_from(indivisible_batch_refusal(cell["preset"], topo, cell["batch"])), \
            "guard", False, guards
    # The sharded nvfp4 activation bar (adapters/quant_activation_scale.py). It
    # is read on the sample path before the sampler runs, so it answers ahead of
    # every wrapper below, and it reads the family's measurement rather than the
    # hook's coverage: a family in that table refuses on every topology the
    # shared scale reduces across, which is sp or cfg and never dp or dm-cfg2.
    # The guard name comes from the runtime's own table, so a second measured
    # family needs no edit here.
    #
    # The checkpoint's attention pins are read right after that bar on the same
    # sample path (actor/sample_protocol.py). The pins come from the header and
    # the verdict from the guard: an approximate pin that runs on this topology
    # refuses class K under the Sol-Attn waiver, and one that sequence
    # parallelism drops asks nothing. A sol kernel without sequence parallelism
    # never reaches the guard: the worker configures the render's kernel before
    # any load, and sol_attention.make_sol_usp_attention refuses class P there,
    # which the sol block below answers.
    sol_first = sol_attention.is_sol_kernel(cell["attention"]) and topo.ulysses * topo.ring < 2
    exc = None if sol_first else pin_refusal(facts.get("pins"), topo, family, world,
                                             cell.get("launch_quant"))
    shard_quant_guard = quant_activation_scale.SHARD_QUANT_GUARDS.get(family)
    if shard_quant_guard and "nvfp4" in cell["artifact_quant"] \
            and quant_activation_scale.plan_for_topology(
                {"ulysses": topo.ulysses, "ring": topo.ring, "cfg": topo.cfg},
                dual_model_cfg=dual):
        if exc is not None:
            # A grant clears this bar and no other, and the runner grants one
            # card and retries once (benchmark/sweep/run.py), so the waived leg
            # would meet the pin guard and file a finding: the cell carries no
            # waiver. Only cfg2 reaches this return: sequence parallelism drops
            # the pins, dp and dm-cfg2 take no bar, and the FSDP launch contract
            # refuses an nvfp4 file first.
            return "refuse:K", "guard", False, guards
        return "refuse:K", "guard", True, [*guards, shard_quant_guard]
    if exc is not None:
        tag = parse_refusal_tag(str(exc))
        if tag is None or not tag.waivable or tag.guard is None:
            return _label_from(exc), "header", False, guards
        if topo.fsdp and cell["auto_gate"] == "first_use":
            # A render on an FSDP preset needs a Gate PASS here, and the
            # first-use ceremony that would earn one carries no waiver, so it
            # ends on this guard and the grant cannot clear it
            # (docs/ADAPTERS.md, the pin waiver section). Listing the guard
            # would have the runner grant a card that changes nothing.
            return _label_from(exc), "header", False, guards
        if label_cell(cell, {**facts, "pins": None}, world)[0] != "render":
            # A grant clears this guard and no other, so the cell is waivable
            # only where the same cell without the pins renders. Where a later
            # rule refuses (cfg 1.0 on a cfg topology, say), the waived leg
            # meets that refusal, and a grant would only file a finding.
            return _label_from(exc), "header", False, guards
        return _label_from(exc), "header", True, [*guards, tag.guard]
    # A dual-model render under FSDP at auto_gate=first_use runs no ceremony
    # (nodes/auto_gate.py maybe_auto_gate), and the render submit's
    # authorization refuses it untagged (nodes/gate_identity.py
    # authorize_normal_render) before the sampler runs, so it answers ahead of
    # the sample-time cfg rule below.
    if topo.fsdp and facts["dual_model"] and not cell["loras"] \
            and cell["auto_gate"] == "first_use":
        return "refuse:untyped", "guard", False, guards
    # At cfg 1.0 comfy runs no uncond pass, so the batched wrapper a cfg
    # topology installs never gets the two slices it splits, and it refuses
    # class P (adapters/cfg_parallel.py). A cfg++ sampler keeps the pass
    # (sampler_keeps_uncond), so both ranks work. FSDP keeps the class. At
    # auto_gate=first_use the auto gate finds no FSDP PASS and runs the
    # clean-reload proof, whose own render meets this guard first. The ceremony
    # passes a settled typed refusal through with its class and withdraws its
    # provisional denial (nodes/gate_ceremony.py, nodes/gate_abort.py
    # close_aborted_proof), so a later cell meets the same guard. At
    # auto_gate=off no proof runs and the render meets the guard directly
    # (2026-10-16: FLUX.3 Klein cfg2+fsdp cell 2d2d694eef15 answered class P
    # where this rule had labelled it untyped).
    if topo.cfg > 1 and not dual and facts["cfg"] is not None \
            and abs(facts["cfg"] - 1.0) < 1e-6 and not facts["sampler_keeps_uncond"]:
        return "refuse:P", "guard", False, guards
    if topo.cfg > 1 and cfg_pair_refused(facts, cell):
        return "refuse:P", "guard", False, guards
    # One rule reads the encoded prompt, which the graph does not carry: a
    # family that shards its text stream apart from its image stream needs
    # every text stream to divide the SP degree. It refuses typed, under FSDP
    # as well: the clean-reload proof settles a typed refusal inside itself, so
    # a cell at auto_gate first_use answers on attempt 1 the class it answers
    # at auto_gate off (2026-09-04: anima cfg2+fsdp cell ac07102eaf6e scored
    # FINDING for an untyped label). Where this rule sits against the sol block
    # below is unexercised: no family that shards text exactly takes a sol
    # kernel under the shipped sol_families.
    #
    # No other cfg cell refuses for two prompts of different length. On a family that
    # pads no conditioning comfy can make two model calls of batch 1
    # (resolved_cfg_path says when), which the slice cannot cut, and the
    # per-cond dispatch (adapters/cfg_dispatch.py) catches that pair on every
    # family. Only the basis below says which path the cell was expected to take.
    basis = "guard"
    counts = sorted((cell.get("text_tokens") or {}).values())
    vouched = family in SP_PAD_VOUCHED_FAMILIES
    sp_rule = ((family in SP_EXACT_TEXT_FAMILIES or vouched)
               and topo.ulysses * topo.ring > 1)
    if topo.cfg > 1 and family not in DUAL_MODEL_CFG_FAMILIES and adapter is not None \
            and len(set(facts["prompts"].values())) > 1:
        # Two texts that differ. A family publishing the real caption length as
        # a per-cond constant is certain to dispatch; without one the cell
        # renders either way and the matrix cannot tell which path
        # (resolved_cfg_path says why).
        basis = ("per-cond-dispatch" if cfg_dispatches_per_cond(adapter)
                 else "cond-fold-unknown")
    if sp_rule:
        if not counts:
            # Nothing here could count the prompts (no tokenizer file for the
            # stream, weight syntax, or a prompt pair the walk could not
            # resolve), so the label stays what the other rules gave and the
            # basis says why.
            basis = "token-count-unavailable"
        else:
            basis = "token-count"
            padded = any(length % (topo.ulysses * topo.ring) for length in counts)
            if padded and not vouched:
                return "refuse:P", basis, False, guards
            if padded and topo.ring > 1:
                # The exclusion is a full-sequence point ulysses has and ring
                # does not, so a padded stream there takes the same waivable
                # card base.assert_ulysses_only_padding raises (guard ring_pad).
                return "refuse:K", basis, True, guards
    if sol_attention.is_sol_kernel(cell["attention"]):
        if topo.ulysses * topo.ring < 2 or topo.ring > 1:
            return "refuse:P", "guard", False, guards
        if found := _guard(sol_attention.assert_family_supported, family):
            return found, "guard", False, guards
        if not sol_attention.tau_is_vouched(family, sol_attention.parse_sol_tau(cell["attention"])):
            # The card names the guard, so the runner can match it.
            return "refuse:K", "guard", True, [*guards, "sol_attn"]
    return "render", basis, False, guards


ID_KEYS = ("template", "session", "preset", "mode", "gpus_per_host", "attention",
           "unets", "loras", "levers", "batch", "auto_gate")


def fp32_patched_count(cond: Path, config: dict, lora_names: list[str]) -> int | None:
    """fp32-stored checkpoint weights the named LoRA files patch, from headers only.

    None where a LoRA file cannot be read or its header does not say what it
    patches (LoKr, LoHa and the like). The label then stands on the other
    rules, and a class P refusal of the bake is the Worker's own finding.
    """
    if not lora_names or not cond.is_file():
        return 0
    loras = config["comfy_dir"] / "models" / "loras"
    try:
        tensors = read_safetensors_header(str(cond)).tensors
    except Exception:
        return 0
    keys = patched_base_keys(tensors, [str(loras / name) for name in lora_names])
    return None if keys is None else sum(tensors[key].dtype == "F32" for key in keys)


def capacity_risk_basis_for(family: str, checkpoint_gib: float,
                            artifact_quant: str = "", *, session: str = "",
                            world: int = 0, auto_gate: str = "", preset: str = "",
                            resident_te_gib: float = 0.0) -> str | None:
    """Identify empirical capacity rules that invalidate an earlier verdict.

    The ref-pose and 50 GiB rules set no basis, preserving existing resumability.
    The Flux2 fp8mixed boundary and local text-encoder overhead do set one, so
    records predating those rules rerun. Local mode shares a host between driver
    and worker: resident CLIP weights reduce memory available for the DiT. Cluster
    mode places the encoder on the driver and is excluded from that adjustment.

    These rules apply only to the recorded artifact, precision and run mode. They
    do not predict live free memory. See the 2026-09-28 local-memory record.
    """
    if (family == "flux2" and artifact_quant == "fp8mixed"
            and checkpoint_gib == FLUX2_FP8MIXED_CAPACITY_BOUNDARY_GIB
            and session == "cluster" and world == 2 and auto_gate == "first_use"
            and preset in FLUX2_FP8MIXED_CAPACITY_PRESETS):
        return "flux2-fp8mixed-33gib-observed"
    if (session == "local" and resident_te_gib > 0
            and checkpoint_gib < CAPACITY_RISK_GIB <= checkpoint_gib + resident_te_gib):
        return "local-stock-load-priced-with-resident-text-encoder"
    return None


def capacity_risk_for(family: str, checkpoint_gib: float,
                      artifact_quant: str = "", *, session: str = "",
                      resident_te_gib: float = 0.0, **context: object) -> bool:
    """Whether a capacity boundary may answer before the guard the label reads.

    The ref-pose rule reads the runtime's own family table
    (mesh_safety.REF_POSE_TOKEN_FAMILIES); the 50 GiB rule reads the file size
    (CAPACITY_RISK_GIB). The Flux2 and local text-encoder branches are observed
    boundaries and cannot price live memory beyond the bytes named.
    ``resident_te_gib`` prices into the 50 GiB line only for a local cell
    (capacity_risk_basis_for says why).
    """
    priced_te = resident_te_gib if session == "local" else 0.0
    return bool(family in REF_POSE_TOKEN_FAMILIES
                or checkpoint_gib + priced_te >= CAPACITY_RISK_GIB
                or capacity_risk_basis_for(family, checkpoint_gib, artifact_quant,
                                           session=session, resident_te_gib=resident_te_gib,
                                           **context))


def cell_id(cell: dict) -> str:
    payload = json.dumps({key: cell[key] for key in ID_KEYS}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def resolved_kernel(cell: dict, facts: dict, world: int) -> str:
    """Return the attention kernel after the runtime's two substitutions.

    First, an auto row with SAGE enabled replaces non-sol kernels with SAGE_AUTO
    (nodes/common.resolve_sample_attention). Explicit presets have no auto row.
    Then sharded attention replaces a kernel that cannot handle the family's head
    dimension (adapters/attention_capability.effective_kernel). CFG and single
    modes keep stock per-rank attention and skip the second substitution.
    """
    sage, topo = False, None
    try:
        if cell["preset"] == "auto":
            row = choose_auto_topology(cell["family"], cell["quant"], facts["megapixels"],
                                       world, **auto_tags(facts, cell))
            sage, topo = row.sage, row.topology
        else:
            topo = topology_from_preset(cell["preset"], world)
    except Exception:  # a row or preset that refuses; label_cell already scored it
        pass
    resolved = resolve_sample_attention(cell["attention"], sage)
    if topo is None or topo.ulysses * topo.ring < 2:
        return resolved
    adapter = ADAPTER_BY_FAMILY.get(cell["family"])
    return attention_capability.effective_kernel(
        resolved, cell["family"], getattr(adapter, "attention_head_dim", None))


def resolved_cfg_degree(cell: dict, facts: dict, world: int) -> int:
    """The cfg degree this cell runs, not the one its preset names.

    An "auto" row resolves against the family, the quant and the graph; an
    explicit preset is literal. A row that refuses resolves to 1, because
    label_cell already scored that refusal and no wall will be measured.
    """
    try:
        topo = (choose_auto_topology(cell["family"], cell["quant"], facts["megapixels"],
                                     world, **auto_tags(facts, cell)).topology
                if cell["preset"] == "auto" else topology_from_preset(cell["preset"], world))
    except Exception:
        return 1
    return int(topo.cfg)


def resolved_cfg_path(cell: dict, facts: dict, world: int) -> str:
    """Predict ``slice``, ``dispatch``, ``either``, or ``none`` for CFG execution.

    ``slice`` splits one batched cond/uncond call across ranks; ``dispatch`` sends
    one non-concatenating conditioning to each rank. ``none`` means CFG degree is
    below two. ``either`` means the graph cannot establish the runtime path.

    Identical prompt text has matching shape. Different text proves dispatch only
    when the family exposes differing caption lengths as a per-cond constant.
    Otherwise ComfyUI may concatenate: CONDCrossAttn repeats unequal lengths when
    their LCM is at most four times the shorter, and padding families equalize
    lengths first. The runtime decides per step using the actual cond objects.
    """
    if int(cell.get("resolved_cfg") or 1) < 2:
        return "none"
    if len(set(facts["prompts"].values())) < 2:
        return "slice"
    adapter = ADAPTER_BY_FAMILY.get(cell["family"])
    if adapter is not None and cfg_dispatches_per_cond(adapter):
        return "dispatch"
    return "either"


def collapse_twins(cells: list[dict]) -> tuple[list[dict], int]:
    """Keep one cell per resolved kernel and move the references onto it.

    Two cells of one id are one cell too: a toggle that repeats the row's own
    value derives the row's cell again.
    """
    groups: dict[str, list[dict]] = {}
    for cell in cells:
        groups.setdefault(json.dumps({**{name: cell[name] for name in ID_KEYS},
                                      "attention": cell["resolved_attention"]},
                                     sort_keys=True), []).append(cell)
    keep, moved = set(), {}
    for group in groups.values():
        # Never a sampled-out survivor: the run would skip the whole group.
        winner = next((cell for cell in group if not cell["sampled_out"]), group[0])
        keep.add(id(winner))
        moved.update({cell["id"]: winner["id"] for cell in group if cell["id"] != winner["id"]})
    kept = [cell for cell in cells if id(cell) in keep]
    for cell in kept:
        # Only where a reference names one: a resident-leg spec carries no cell
        # key, and writing one would hand the runner a null to compare against.
        if cell["reference"].get("cell") in moved:
            cell["reference"]["cell"] = moved[cell["reference"]["cell"]]
    return kept, len(cells) - len(kept)


def _make(template: str, facts: dict, unets: dict[str, str], attention: str,
          preset: str, session: str, config: dict, **over) -> dict:
    # auto_gate is an Init widget the runtime reads and a field label_cell
    # reads, so it resolves once here rather than staying among the levers.
    levers = dict(over.pop("levers", {}))
    batch = over.pop("batch", facts["batch"])
    cell = {
        "template": template, "session": session, "preset": preset, "attention": attention,
        "mode": "local" if session == "local" else "cluster",
        "gpus_per_host": 1 if session == "local" else 0, "unets": unets,
        "loras": over.pop("loras", []), "levers": levers, "batch": batch,
        "auto_gate": levers.pop("auto_gate", over.pop("auto_gate", "first_use")),
        "klass": facts["klass"], "audio": facts["audio"], "probe": facts["probe"],
        # Why this cell has no probe leg, so the finding that scores its full
        # render says what it could not be measured against.
        "probe_reason": facts["probe_reason"],
        "batch_node": facts["batch_node"], "batch_toggled": batch != facts["batch"],
        "timeout_s": config["video_timeout_s"] if facts["klass"] == "video"
        else config["image_timeout_s"],
    }
    cell.update(over)
    capacity_context = {
        "session": cell["session"], "world": int(config.get("world") or 0),
        "auto_gate": cell["auto_gate"], "preset": cell["preset"],
        # Priced only for a local cell (capacity_risk_basis_for says why).
        "resident_te_gib": float(cell.get("resident_te_gib") or 0.0),
    }
    cell["capacity_risk_basis"] = capacity_risk_basis_for(
        cell["family"], float(cell.get("checkpoint_gib") or 0.0),
        cell.get("artifact_quant") or "", **capacity_context)
    cell["capacity_risk"] = capacity_risk_for(
        cell["family"], float(cell.get("checkpoint_gib") or 0.0),
        cell.get("artifact_quant") or "", **capacity_context)
    cell["id"] = cell_id(cell)
    return cell


def known_wrong_kernel(cell: dict) -> bool:
    """Whether this cell runs a kernel the runtime already knows to be wrong.

    Two readings of the same cell, because the name and the label can part. The
    declared kernel is a sol kernel, or the matrix labelled the cell for the
    class K sol-attn waiver, which is the guard that admits an approximate
    attention. A kernel that earns that waiver under some later name is still
    caught by the second reading.
    """
    return bool(sol_attention.is_sol_kernel(cell["attention"])
                or "sol_attn" in (cell.get("waiver_guards") or []))


def known_wrong_reference(reference_cell: dict | None) -> bool:
    """Whether the cell this one is scored against renders a pinned approximate kernel.

    The second reading beside ``known_wrong_kernel``, of the other side of the
    comparison. Either the reference refuses class K under the checkpoint pin
    guard and renders only under that waiver, or it is a one-GPU cell, where the
    checkpoint's own pins run as stock runs them and ask nothing. Both run the
    pinned kernel. A cell of the same checkpoint on uly2 or ring2 drops the pins
    and runs the Init widget's kernel instead, so the two differ however exact
    this cell is.
    """
    if not reference_cell:
        return False
    if attention_pins.SOL_ATTN_PIN_GUARD in (reference_cell.get("waiver_guards") or []):
        return True
    pinned = attention_pins._approximate(reference_cell.get("checkpoint_pins") or {})
    return bool(pinned) and reference_cell.get("session") == "local" \
        and reference_cell.get("label") == "render"


def _numeric_bar(cell: dict, steps: int, reference_cell: dict | None = None) -> str:
    """The bar for a comparison whose two sides may hold different numbers.

    ``reference_cell`` is the labelled cell this one is compared against,
    where the matrix has it.
    """
    if known_wrong_kernel(cell) or known_wrong_reference(reference_cell):
        # The waiver admits the deviation, so measuring it is the whole cell.
        return WAIVED_BAR
    # A template the probe rewrite cannot cut renders a full trajectory, which
    # the one-step floor does not answer for (FULL_RENDER_BAR).
    return "step-nrms" if steps else FULL_RENDER_BAR


def _reference(cell: dict, auto_id: str, local_id: str, probe_steps: int,
               inert: frozenset = frozenset(), labelled: dict | None = None) -> dict:
    """What this cell is scored against, and at which bar.

    The bar follows what the comparison can prove, and every lever cell earns
    one it can PASS: a bar no cell can pass reports no verdict.

    A residency toggle moves where the weights live, and an inert scheduling
    lever moves when the work runs. Neither changes an arithmetic result, so
    both are held to ``bit-identical`` on the full warm render against the auto
    cell, and a difference there is the finding the wave is looking for.

    Every other lever changes the arithmetic, so it is scored the way a
    cross-topology cell is: this cell's one-step probe leg against the auto
    cell's, at the floor the null A/B calibrated for one step. A cell holding
    both kinds takes that numeric bar; ``bit-identical`` needs every lever it
    holds to be inert or residency. Where a numeric bar applies, a sol kernel
    takes WAIVED_BAR, and so does a cell whose reference renders a pinned
    approximate kernel. ``labelled`` maps a cell id to every cell labelled so
    far, the reference among them.
    """
    steps = probe_steps if cell["probe"] else 0
    labelled = labelled or {}
    if "+fsdp" in cell["preset"]:
        return {"kind": "resident-leg", "preset": cell["preset"].replace("+fsdp", ""),
                "bar": "bit-identical"}
    if cell["levers"]:
        if set(cell["levers"]) <= (RESIDENCY_TOGGLES | inert):
            # Held to the pixel, so no probe leg: the full warm render is the
            # comparison, and one step would prove less of it.
            return {"kind": "cell", "cell": auto_id, "bar": "bit-identical"}
        return {"kind": "cell", "cell": auto_id,
                "bar": _numeric_bar(cell, steps, labelled.get(auto_id)), "probe_steps": steps}
    if cell["batch_toggled"]:
        # No cell renders the same frame count, so there is nothing to score.
        return {"kind": "none", "bar": "reference"}
    if cell["session"] == "local":
        # The reference renders the probe leg the cluster cells compare to.
        return {"kind": "none", "bar": "reference", "probe_steps": steps}
    return {"kind": "cell", "cell": local_id,
            "bar": _numeric_bar(cell, steps, labelled.get(local_id)), "probe_steps": steps}


def build_cells(config: dict, count_tokens=None) -> tuple[list[dict], list[str], list[str]]:
    """Cells, pruned notes, and the checkpoint files no template claims.

    ``count_tokens`` is the prompt counter, so a caller with no tokenizer file
    on the box can hand its own.
    """
    graph_dir = config["out_dir"] / "graphs"
    model_dir = config["model_dir"]
    files = sorted(model_dir.glob("*.safetensors")) if model_dir.is_dir() else []
    count_tokens = count_tokens or TokenCounter(tokenizer_dir(config))
    cells: list[dict] = []
    pruned: list[str] = []
    claimed: set[str] = set()
    world = int(config["world"])
    probe_steps = int(config["reference"].get("probe_steps", 1))
    inert = frozenset(config["inert_levers"])
    shadowed: dict[tuple[str, str], list[str]] = {}
    # Every cell labelled so far, by id, so a cell's bar can read the label of
    # the reference it is scored against: the local and auto cells label first
    # in their batch, and a sol cell's anchor in an earlier kernel's batch.
    labelled: dict[str, dict] = {}
    for path in files:
        shadowed.setdefault(split_quant(path.stem), []).append(path.name)
    pruned += [f"{names[-1]} shadows {', '.join(names[:-1])} at the same base and quant"
               for names in shadowed.values() if len(names) > 1]
    for path in sorted(graph_dir.glob("*.json")):
        template = path.stem
        if template in config["exclude"]:
            continue
        graph = json.loads(path.read_text())
        facts = graph_facts(graph)
        if not facts["unets"]:
            pruned.append(f"{template}: no diffusion-model loader")
            continue
        te_gib = resident_text_encoder_gib(graph, config["comfy_dir"])
        absent = missing_media(graph, config["comfy_dir"] / "input")
        if absent:
            pruned.append(f"{template}: names media the input folder does not hold, or "
                          "the output or temp folder its annotation names "
                          f"({', '.join(absent)}), so comfy rejects the graph and none "
                          "of its cells can run; add the files to those folders, or "
                          "use its testing-only twin on synthetic media if it has one")
            continue
        sets, dropped = artifact_sets(facts["unets"], files,
                                      template_extras(config, template, facts))
        pruned.extend(f"{template}: {line}" for line in dropped)
        if not sets:
            sets = [{}]
        for names in sets:
            claimed.update(names.values())
        candidates = [config["model_dir"] / names[facts["cond_node"]] for names in sets if names]
        candidates.append(config["model_dir"] / facts["unets"][facts["cond_node"]])
        family = next((sniff_checkpoint_for_topology(path)[0]
                       for path in candidates if path.is_file()), "unknown")
        if family == "unknown":
            pruned.append(f"{template}: the header sniff names no family, so every "
                          "family gate stays off; the row is skipped")
        gated = template in config["upstream_gated"]
        if gated:
            pruned.append(f"{template}: upstream-gated by the sweep config, so its "
                          "cells are skipped; the adapter cannot run this artifact "
                          "and comfy admits it anyway")
        text_tokens = text_token_counts(facts["prompts"], family, count_tokens)
        if not facts["probe"]:
            # The reason names the node type, so the next template that lands
            # a scheduler of its own says which one to add to STEP_WIDGETS.
            pruned.append(f"{template}: no one-step probe leg, so the cross-topology score "
                          f"is two full warm renders at the {FULL_RENDER_BAR} bar; "
                          f"{facts['probe_reason']}")
        elif probe_steps == 1 and (blind := blind_samplers(graph)):
            pruned.append(f"{template}: the one-step probe leg samples with {PROBE_SAMPLER}, "
                          f"since one step of {', '.join(blind)} returns the starting noise "
                          "whatever the model answers")
        # Every kernel is derived; the ones outside `wanted` ride as sampled_out
        # rather than vanishing from the count.
        kernels = list(config["image_attention"])
        wanted = list(config["video_attention_full"].get(template)
                      or config["video_attention"]) if facts["klass"] == "video" else list(kernels)
        if family in config["sol_families"]:
            kernels += list(config["sol_kernels"])
            wanted += list(config["sol_kernels"])
        kernels += [kernel for kernel in wanted if kernel not in kernels]
        presets = config["video_presets"] if facts["klass"] == "video" \
            else config["image_presets"]
        lora_names = config["loras"].get(template, [])
        if lora_names and len(lora_names) != len(facts["loras"]):
            # A short list would drop loaders out of the graph and score the row
            # as a stack the template never places.
            pruned.append(f"{template}: {len(facts['loras'])} LoRA loader(s) against "
                          f"{len(lora_names)} configured name(s), so the lora-on arm "
                          "is dropped: " + ", ".join(lora_names))
            lora_names = []
        if pinning := pinning_loras(config, lora_names):
            # The pin rule reads checkpoint headers only, so a stack that pins
            # or unpins an attention kernel would be labelled as if it did not.
            pruned.append(f"{template}: {', '.join(pinning)} pins attention kernels "
                          "through comfy_attention config keys, which the matrix does "
                          "not model, so the lora-on arm is dropped")
            lora_names = []
        stack = lora_stack(template, facts, lora_names)
        # A "-lora" template is its family's shipped graph plus LoRA loaders, so
        # its lora-off arm renders what the shipped graph's row already renders.
        # dgx-monarch-test-chroma-lora sets the 44-token prompt pair instead, so
        # its lora-off arm renders what the dgx-monarch-test-chroma-even row
        # already renders. The [lora_off] table keeps an arm on request.
        keep_off = config["lora_off"].get(template, not template.endswith("-lora"))
        lora_options: list[list[dict]] = [[]] if keep_off or not stack else []
        if stack:
            lora_options.append(stack)
        if stack and not keep_off:
            pruned.append(f"{template}: lora-off arm dropped by the [lora_off] table or, "
                          "for a -lora template, by default; set the template true in "
                          "[lora_off] to keep it")
        for names in sets:
            cond = config["model_dir"] / names.get(facts["cond_node"], "")
            row = dict(facts)
            # Every checkpoint the graph loads, as the worker summarizes the
            # conditional and unconditional models together. The pins ride in
            # the row, beside the graph, and the cell keeps their counts.
            try:
                row["pins"] = checkpoint_pins(
                    (config["model_dir"] / name for name in sorted(set(names.values()))),
                    comfy_dir=config["comfy_dir"])
            except PinConfigError as exc:
                pruned.append(f"{template}: {exc}; the matrix cannot say what that load "
                              "answers, so the set is dropped")
                continue
            common = {
                "family": family,
                "quant": sniff_checkpoint_for_topology(cond)[1] if cond.is_file() else "bf16",
                "launch_quant": sniff_fsdp_launch_quant(cond) if cond.is_file() else None,
                "artifact_quant": split_quant(cond.stem)[1] if names else "",
                # The size the load-time capacity preflight prices, not a label:
                # it is out of ID_KEYS, so no cell id moves when a file is swapped.
                "checkpoint_gib": round(cond.stat().st_size / 2**30, 1)
                if cond.is_file() else 0.0,
                # The resident CLIP loader's GiB, priced into a local cell's
                # capacity risk alongside checkpoint_gib; one figure per
                # template, so it rides beside every artifact set the same way.
                "resident_te_gib": te_gib,
                # The header-only property that keeps a LoRA stack off this
                # checkpoint under FSDP
                # (adapters/detect.fsdp_lora_admission_property), or None when
                # admitted. Read once per artifact set so label_cell restates
                # no marker of its own.
                "fsdp_lora_admission": fsdp_lora_admission_property(cond)
                if cond.is_file() else None,
                # The checkpoint variant a cfg record can exclude, read from
                # the header the way auto resolution reads it on the driver
                # (nodes/common.resolve_topology), so the three auto sites
                # resolve the row the runtime takes. Out of ID_KEYS too.
                "variant": sniffed_checkpoint_variant(str(cond), family)
                if cond.is_file() else None,
                # How many fp32-stored weights the template's LoRA stack patches:
                # the worker's in-bake check refuses those class P under FSDP.
                "fsdp_lora_f32_patched": fp32_patched_count(cond, config, lora_names),
                # The attention modules the checkpoints pin, by kernel, which
                # the pin rule in label_cell reads in full from the row. Out of
                # ID_KEYS too.
                "checkpoint_pins": dict(Counter(pin.label for pin in row["pins"].values())),
                # Also out of ID_KEYS, so a new count moves no settled cell id.
                "text_tokens": text_tokens,
                # Read the exact header predicate the loader calls, for the
                # ComfyUI checkout the driver runs. Retain only its boolean
                # answer in the journal: local model paths do not belong in
                # sweep records.
                "upstream_refusal": upstream_gate.refusal_for(
                    str(cond), comfy_dir=config["comfy_dir"]) is not None,
                "upstream_gated": gated,
            }
            # The reference of a sol cell: a stock kernel this template runs,
            # since a sampled-out cell renders nothing to compare against.
            stock = next((kernel for kernel in kernels if kernel in wanted
                          and not sol_attention.is_sol_kernel(kernel)), kernels[0])
            base_local = [_make(template, row, names, stock, "single", "local",
                                config, loras=loras, **common)["id"]
                          for loras in lora_options]
            for attention in kernels:
                sampled = attention not in wanted
                for index, loras in enumerate(lora_options):
                    local = _make(template, row, names, attention, "single", "local",
                                  config, loras=loras, **common)
                    auto = _make(template, row, names, attention, "auto", "cluster",
                                 config, loras=loras, **common)
                    batch = [local, auto]
                    batch += [_make(template, row, names, attention, preset, "cluster",
                                    config, loras=loras, **common)
                              for preset in presets if preset != "auto"]
                    for name, values in config["toggles"].items():
                        if name == "batch_size" and not facts["batch_widget"]:
                            continue
                        # A lever rides "auto" unless the config names the
                        # presets it belongs on. Auto never selects FSDP
                        # (nodes/common.py), so the FSDP rules fire only on a
                        # preset that names it.
                        for over in config["toggle_presets"].get(name, ["auto"]):
                            if over != "auto" and over not in presets:
                                continue
                            batch += [_make(template, row, names, attention, over, "cluster",
                                            config, loras=loras, **common,
                                            **({"batch": value} if name == "batch_size"
                                               else {"levers": {name: value}}))
                                      for value in values]
                    batch += [_make(template, row, names, attention,
                                    combo.get("preset", "auto"), "cluster", config,
                                    loras=loras, **common,
                                    levers={key: value for key, value in combo.items()
                                            if key != "preset"})
                              for combo in config["toggle_combos"]
                              if combo.get("preset", "auto") in ("auto", *presets)]
                    # A sol kernel refuses at world 1, so a sol cell takes the
                    # base-kernel local render as its reference.
                    anchor = base_local[index] if sol_attention.is_sol_kernel(attention) else local["id"]
                    for cell in batch:
                        cell["sampled_out"] = sampled
                        world_here = 1 if cell["session"] == "local" else world
                        cell["label"], cell["basis"], cell["waiver"], \
                            cell["waiver_guards"] = label_cell(cell, row, world_here)
                        labelled[cell["id"]] = cell
                        cell["reference"] = _reference(cell, auto["id"], anchor,
                                                       probe_steps, inert, labelled)
                        cell["resolved_attention"] = resolved_kernel(cell, row, world_here)
                        cell["resolved_cfg"] = resolved_cfg_degree(cell, row, world_here)
                        cell["cfg_path"] = resolved_cfg_path(cell, row, world_here)
                    cells.extend(batch)
    cells, collapsed = collapse_twins(cells)
    if collapsed:
        pruned.append(f"{collapsed} cells collapsed onto a twin: the auto row's sage "
                      "flag, or a head dimension the declared kernel cannot "
                      "carry, resolves their declared kernels to one, or a toggle "
                      "repeats the value the row already has")
    unmatched = sorted({path.name for path in files} - claimed)
    return cells, pruned, unmatched


def run_matrix_module():
    """The committed redactor, loaded by path so it parses no argv of ours."""
    spec = importlib.util.spec_from_file_location(
        "dgxm_sweep_run_matrix", REPO / "benchmark" / "run_matrix.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HOST_REDACTED = "[host redacted]"
# Names that point back at the machine reading them, so they identify no rig.
LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1?[0-9]{1,2})"
# The private IPv4 ranges a rig's addresses come from: RFC 1918, carrier-grade
# NAT (Tailscale among its users) and link-local. Loopback is not among them.
PRIVATE_IPV4 = re.compile(
    r"(?<![0-9.])(?:10\." + _OCTET + r"|192\.168|172\.(?:1[6-9]|2[0-9]|3[01])"
    r"|100\.(?:6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])|169\.254)"
    r"\." + _OCTET + r"\." + _OCTET + r"(?![0-9])(?!\.[0-9])")
# The private IPv6 blocks: unique local fc00::/7 (Tailscale's fd7a: among them)
# and link-local fe80::/10, with a zone such as %enp1s0. At least two colons,
# so a word that starts like one is not an address. Loopback ::1 is not here.
# Matched without regard to case, as tools print either.
PRIVATE_IPV6 = re.compile(
    r"(?<![0-9a-z:.])(?:f[cd][0-9a-f]{2}|fe[89ab][0-9a-f])"
    r"(?::(?:[0-9a-f]{1,4})?){2,7}(?:%[a-z0-9_.-]+)?(?![0-9a-z])", re.IGNORECASE)


def private_addresses(text: str) -> list[str]:
    """Every private IPv4 and IPv6 address in ``text``."""
    return sorted({match.group(0) for pattern in (PRIVATE_IPV4, PRIVATE_IPV6)
                   for match in pattern.finditer(text)})


def rig_identities(config: dict, drivers: Iterable[str] = ()) -> list[str]:
    """The rig's own names a shared file must not carry, longest first.

    This box's host name, the driver's and the sibling's hosts as the config
    names them (an ssh target's account too), and each driver ``drivers``
    names: the records' own pins, which another config may have written.
    Loopback names no machine, so it stays.
    """
    hostname = socket.gethostname()
    names = {hostname, hostname.split(".")[0]}
    for url in (config.get("driver"), *drivers):
        driver = str(url or "").strip().rstrip("/")
        parts = urllib.parse.urlsplit(driver)
        if parts.hostname and parts.hostname not in LOOPBACK:
            names.update({driver, parts.netloc, parts.hostname})
    sibling = str(config.get("sibling") or "").strip()
    if sibling:
        account, _, host = sibling.rpartition("@")
        names.update({sibling, host, account})
    names = {name for name in names if name and name.lower() not in LOOPBACK}
    return sorted(names, key=lambda name: (-len(name), name))


def redact_rig(value: object, identities: list[str], loras: Mapping[str, str] | None = None) -> object:
    """A copy with every rig name, private address and LoRA name in a string replaced.

    Keys keep their words: ``report.render`` reads the rows by them.
    """
    if isinstance(value, dict):
        return {key: redact_rig(item, identities, loras) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_rig(item, identities, loras) for item in value]
    if not isinstance(value, str):
        return value
    value = names_replacer(loras or {})(value)
    for name in identities:
        value = whole_name(name).sub(HOST_REDACTED, value)
    return PRIVATE_IPV6.sub(HOST_REDACTED, PRIVATE_IPV4.sub(HOST_REDACTED, value))


def shareable(payload: dict, config: dict, drivers: Iterable[str] = (),
              loras: Iterable[str] = ()) -> tuple[dict, Callable[..., list[str]]]:
    """The payload as a shared file may carry it, and the check every file must pass.

    The matrix runner's redactor takes private paths and host keys; this rig's
    names (``rig_identities``, with the records' own ``drivers``) and private
    addresses go too, and a LoRA the config names, or a record (``loras``),
    reads ``lora_N``: numbered by the config first, so every file of one sweep
    gives it the same number. The check returns what survives in one serialized
    file, read the way each was redacted: a private path as a substring, a rig
    or LoRA name as a whole name in any case, and any private IPv4 or IPv6 address. Each
    caller runs it on every file before writing any: the sweep report's two
    files and the counts table. With ``written_from``, LoRA names are looked for
    in that payload's values, since a file can be named like a column.
    """
    run_matrix = run_matrix_module()
    identities = rig_identities(config, drivers)
    path_secrets = list(run_matrix.private_path_secrets(payload))
    configured = config.get("loras") or {}
    stand_ins = lora_stand_ins([*(name for template in sorted(configured) for name in configured[template]),
                                *sorted(set(loras))])

    def survivors(text: str, written_from: object = None) -> list[str]:
        values = text if written_from is None else "\n".join(run_matrix.string_values(written_from))
        return [*run_matrix.leaked_secrets(text, path_secrets),
                *(name for name in identities if whole_name(name).search(text)),
                *surviving_names(values, stand_ins), *private_addresses(text)]

    # The LoRA names go first: a name in a folder would else be cut as a private path.
    return (redact_rig(run_matrix.sanitize_report(redact_rig(payload, [], stand_ins)), identities),
            survivors)


def counts_table(cells: list[dict]) -> str:
    lines = []
    for axis in ("label", "klass", "family"):
        lines += [f"\n### by {axis}\n", "| value | cells |", "|---|--:|"]
        lines += [f"| {value} | {count} |" for value, count
                  in sorted(Counter(str(cell[axis]) for cell in cells).items())]
    lines.append(f"\ntotal {len(cells)} cells, "
                 f"{sum(1 for cell in cells if cell['sampled_out'])} sampled out\n")
    return "\n".join(lines)


@contextmanager
def quiet_pack_logs() -> Iterator[None]:
    """Raise the node pack's loggers to WARNING for one call, then put each level back.

    Auto resolution logs a row per call, thousands of times over a matrix. main
    also runs inside other interpreters (a test session, a caller's script), so
    it hands back the levels it found rather than leave them raised for the
    rest of that process, on a refusal as on a return.
    """
    raised = {}
    for name, logger in list(logging.root.manager.loggerDict.items()):
        if name.startswith("dgx_monarch") and isinstance(logger, logging.Logger):
            raised[logger] = logger.level
            logger.setLevel(logging.WARNING)
    try:
        yield
    finally:
        for logger, level in raised.items():
            logger.setLevel(level)


def main(argv: list[str] | None = None) -> int:
    with quiet_pack_logs():
        return _main(argv)


def _main(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmark.sweep.matrix",
        description="Derive and label the sweep cells. Writes cells.jsonl and a counts table.")
    parser.add_argument("--config", required=True, help="sweep TOML (see sweep.example.toml)")
    parser.add_argument("--dry-run", action="store_true", help="derive from the graphs on disk and print the counts only")
    parser.add_argument("--convert", action="store_true", help="convert the templates first (driver if up, repo widget map if not)")
    args = parser.parse_args(argv)
    config = read_config(parser, args.config)
    if args.convert:
        from .convert import convert_dir, widget_source

        names, source = widget_source(config["driver"])
        graphs, failed = convert_dir(config["template_dirs"], config["out_dir"] / "graphs", names)
        print(f"converted {len(graphs)} templates with the {source} widget map")
        if failed:
            # The matrix would derive a campaign without these templates, or
            # from a graph they no longer match, so it stops here.
            print("".join(f"not converted: {line}\n" for line in failed)
                  + "no cells derived: fix or remove these templates and convert again",
                  file=sys.stderr)
            return 1
    try:
        cells, pruned, unmatched = build_cells(config)
    except ConfigError as exc:
        parser.error(str(exc))
    table = counts_table(cells)
    table += f"\n### pruned ({len(pruned)})\n\n" + "\n".join(f"- {line}" for line in pruned)
    table += (f"\n\n### unmatched checkpoint files ({len(unmatched)})\n\n"
              + "\n".join(f"- {name}" for name in unmatched) + "\n")
    print(table)
    if args.dry_run:
        return 0
    (out := config["out_dir"]).mkdir(parents=True, exist_ok=True)
    with open(out / "cells.jsonl", "w") as handle:
        for cell in cells:
            handle.write(json.dumps(cell, sort_keys=True) + "\n")
    # The counts table is text an operator pastes elsewhere, so it passes the
    # report's redactors, and the write refuses when a private value survives.
    payload = {"model_dir": str(config["model_dir"]), "out_dir": str(out),
               "comfy_dir": str(config["comfy_dir"]), "driver": config["driver"],
               "sibling": config["sibling"], "table": table}
    sanitized, survivors = shareable(payload, config)
    table = sanitized["table"]
    if leaked := survivors(table):
        parser.error(f"{len(leaked)} private value(s) survive in the counts table")
    (out / "cells_counts.md").write_text(table)
    print(f"wrote {out / 'cells.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
