"""An installed host, for the driver's or the Worker's process: the launcher's options, this pack's own start and node packs.

``driver`` and ``worker`` leave their process as ``scripts/comfy-driver.sh``
and a Worker's setup do on a GPU that shares the host's memory, with the two
node packs of ``write_packs`` loaded by each side's own loader. Nothing takes
that back, so both belong in a test module with a ComfyUI and a Worker of its own.
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).parents[1]
# What node packs do to ComfyUI as they load: one replaces a function of the sampler, builds on ComfyUI's layers and
# registers a route; the other builds on its VAE classes and keeps a decoder's function under a name of its own.
PACKS = {
    "changes_a_sampler": '''
import comfy.model_sampling
import comfy.ops
import torch
from server import PromptServer

stock = comfy.model_sampling.time_snr_shift


def time_snr_shift(alpha, t):
    return stock(alpha, t)


comfy.model_sampling.time_snr_shift = time_snr_shift


class Layer(comfy.ops.disable_weight_init.Linear):
    def forward(self, value):
        return super().forward(value) * 2


@PromptServer.instance.routes.get("/changes_a_sampler")
async def answer(_request):
    return None


class Node:
    RETURN_TYPES, FUNCTION, CATEGORY = ("LATENT",), "run", "test"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}


NODE_CLASS_MAPPINGS = {"ChangesASampler": Node}
''',
    "own_vae_nodes": '''
import comfy.ldm.modules.attention
import comfy.ldm.wan.vae
import comfy.sd
from nodes import VAELoader

decode = comfy.ldm.wan.vae.WanVAE.decode
attention = comfy.ldm.modules.attention.optimized_attention


class Decoder(comfy.ldm.wan.vae.Decoder3d):
    def forward(self, *args, **kwargs):
        return super().forward(*args, **kwargs)


class Loader(VAELoader):
    CATEGORY = "test"


NODE_CLASS_MAPPINGS = {"OwnVAELoader": Loader}
''',
}


def write_packs(folder):
    for name, text in PACKS.items():
        (folder / name).mkdir(parents=True)
        (folder / name / "__init__.py").write_text(text, encoding="utf-8")


def launcher_options():
    """The options ``scripts/comfy-driver.sh`` starts ComfyUI with, at its default address."""
    script = (ROOT / "scripts" / "comfy-driver.sh").read_text(encoding="utf-8")
    block = re.search(r"^ARGS=\(\n(.*?)^\)", script, re.MULTILINE | re.DOTALL)[1]
    words = shlex.split(block.replace("$RESERVE_VRAM", "2").replace("$LISTEN", "127.0.0.1").replace("$PORT", "8188"))
    assert "--bf16-vae" in words and "--dont-upcast-attention" in words
    return words


def _on_unified_memory(start):
    """Run a part of the pack's start that asks for the GPU of a DGX Spark."""
    import comfy.model_management as management

    found = SimpleNamespace(name="NVIDIA GB10", major=12, minor=1, multi_processor_count=48, is_integrated=1,
                            total_memory=120 << 30)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "get_device_properties", lambda *_device: found)
        patch.setattr(management, "get_torch_device", lambda: torch.device("cuda", 0))
        return start()


def driver(packs):
    """ComfyUI's process. Its options are set after its import, so what the import takes from them is set beside them."""
    import comfy.cli_args
    import comfy.model_management as management
    import nodes

    from dgx_monarch.actor.server_stub import ensure_prompt_server_stub

    parser, args = comfy.cli_args.parser, comfy.cli_args.args
    plain, wanted = vars(parser.parse_args([])), vars(parser.parse_args(launcher_options()))
    for name in wanted:
        if wanted[name] != plain[name]:
            setattr(args, name, wanted[name])
    management.EXTRA_RESERVED_VRAM = int(args.reserve_vram * 1024**3)
    management.DISABLE_PINNED_MEMORY = args.disable_pinned_memory

    assert ensure_prompt_server_stub()  # ComfyUI's server for the packs' routes, which main.py starts
    loaded = [asyncio.run(nodes.load_custom_node(str(packs / name), module_parent="custom_nodes")) for name in PACKS]

    def start():
        spec = importlib.util.spec_from_file_location("dgxm_as_installed", ROOT / "__init__.py")
        spec.loader.exec_module(importlib.util.module_from_spec(spec))

    _on_unified_memory(start)
    return loaded


def worker(packs):
    """A Worker's process after its setup, which left out both parts: the setup here names no pack and finds no GPU."""
    import folder_paths

    from dgx_monarch.actor import comfy_bridge

    folder_paths.folder_names_and_paths["custom_nodes"] = ([packs], set())
    comfy_bridge._load_custom_node_modules()
    _on_unified_memory(comfy_bridge._patch_uma_free_memory)


def state():
    """What this process holds of all that."""
    import comfy.model_management as management
    import comfy.model_sampling

    from dgx_monarch.driver_uma_memory import ACTOR_MARK, DRIVER_MARK

    packs = [name for name, module in sys.modules.items() if (getattr(module, "__file__", None) or "").endswith("__init__.py")
             and Path(module.__file__).parent.name in PACKS]
    return {"packs": len(packs), "sampler": comfy.model_sampling.time_snr_shift.__module__ != "comfy.model_sampling",
            "free memory": any(hasattr(management.get_free_memory, mark) for mark in (ACTOR_MARK, DRIVER_MARK)),
            "options": management.args.bf16_vae, "process": os.getpid()}
