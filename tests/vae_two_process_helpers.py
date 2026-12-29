"""A driver inside a running prompt, and a Worker in a process of its own.

Both processes hold settings that only one of them has: ComfyUI's start and
its executor set some in the driver, and the pack's start sets others in a
Worker. Tests that play both sides in one process cannot see a difference.
"""
from __future__ import annotations

import ast
import ctypes
import inspect
import json
import mmap
import multiprocessing
import pickle
import re
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_vae_decode_coverage import _model
from vae_dynamic_loader_helpers import DEVICE, dynamic_patcher, native

# What the pack gives a Worker on a GPU that shares the host's memory (comfy_bridge._uma_memory_defaults).
UNIFIED = {"disable_pinned_memory": True, "disable_async_offload": True, "disable_smart_memory": True,
           "reserve_vram_gb": 8.0, "safetensors_backend": "pread", "disable_custom_nodes": True}


class MappedFile:
    """comfy_aimdo's mapping of a file, which ComfyUI reads weights from under DynamicVRAM."""

    def __init__(self, path):
        self.file = open(path, "rb")
        self.map = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_COPY)

    def get(self):
        return ctypes.addressof(ctypes.c_char.from_buffer(self.map))

    def get_file_handle(self):
        return self.file.fileno()


# How a driver may be started: which dtype its VAE computes in.
VAE_FLAGS = {"default": None, "--bf16-vae": "bf16_vae", "--fp16-vae": "fp16_vae", "--fp32-vae": "fp32_vae"}


def as_served(monkeypatch, dynamic=True, flag="default", streams=2):
    """Leave this process as ComfyUI's start on a CUDA GPU and an earlier node leave a driver.

    ``flag`` is one of ``VAE_FLAGS``. Without it a GPU takes the first dtype
    of the family's list. Without ``dynamic``, ComfyUI was started with
    ``--disable-dynamic-vram``, and without ``streams`` with
    ``--disable-async-offload``.
    """
    import comfy.cli_args
    import comfy.memory_management
    import comfy.model_management as management
    import comfy.model_patcher
    import comfy_aimdo.model_mmap

    native(monkeypatch)
    monkeypatch.setattr(comfy_aimdo.model_mmap, "ModelMMAP", MappedFile)
    if dynamic:
        monkeypatch.setattr(comfy.model_patcher, "CoreModelPatcher", dynamic_patcher)
        monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(comfy.cli_args.args, "cuda_malloc", True)
    if VAE_FLAGS[flag] is not None:
        monkeypatch.setattr(comfy.cli_args.args, VAE_FLAGS[flag], True)
    monkeypatch.setattr(management, "NUM_STREAMS", streams)
    if streams:
        monkeypatch.setitem(management.STREAMS, torch.device("cuda", 0), [object()] * streams)
        monkeypatch.setitem(management.stream_counters, torch.device("cuda", 0), 1)


_HOST = pytest.MonkeyPatch()


def gpu_host():
    """Leave ComfyUI and comfy-kitchen in this process as their imports do on a CUDA GPU, until ``cpu_host``.

    ComfyUI then takes torch's attention, inside a function of its own that
    hands torch a list of kernels, and offers comfy-kitchen's INT8 attention. comfy-kitchen has three backends, and
    ComfyUI itself has switched the one that needs triton off. A call on the
    CPU still ends in the eager backend, since the others take only a GPU's.
    """
    import comfy.model_management as management
    import comfy.ops
    from comfy.ldm.modules import attention
    from comfy_kitchen.backends import cuda, triton
    from comfy_kitchen.registry import registry

    # The statement of ComfyUI's own file that asks for a GPU, run once more with one.
    file, space = comfy.ops.__file__, vars(comfy.ops)
    before = dict(space)
    choice = [part for part in ast.parse(Path(file).read_bytes()).body if type(part) is ast.Try
              and any(type(name) is ast.Name and name.id == "SDPA_BACKEND_PRIORITY" for name in ast.walk(part))]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        exec(compile(ast.Module(choice, []), file, "exec", dont_inherit=True), space)  # noqa: S102 - ComfyUI's own code
    made = {name: value for name, value in space.items() if name not in before or before[name] is not value}
    assert {"SDPA_BACKEND_PRIORITY", "scaled_dot_product_attention"} <= made.keys()
    space.clear()
    space.update(before)
    for name, value in made.items():
        _HOST.setitem(space, name, value)

    _HOST.setattr(management, "ENABLE_PYTORCH_ATTENTION", True)
    _HOST.setattr(attention, "SDP_BATCH_LIMIT", 2**15)
    for module in [held for name, held in sys.modules.items() if name.startswith("comfy.")]:
        for name, value in (("optimized_attention", attention.attention_pytorch),
                            ("optimized_attention_masked", attention.attention_pytorch),
                            ("COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE", True)):
            if name in vars(module):
                _HOST.setattr(module, name, value)
    if hasattr(attention, "attention_comfy_kitchen_int8"):
        _HOST.setitem(attention.REGISTERED_ATTENTION_FUNCTIONS, "comfy_kitchen_int8",
                      attention.attention_comfy_kitchen_int8)

    assert "triton" in registry._disabled
    _HOST.setattr(registry, "_disabled", {"triton"})
    if "na3d" not in vars(triton):  # triton is not installed here; it comes with torch's CUDA build
        _HOST.setattr(triton, "na3d", lambda *_args, **_kwargs: None, raising=False)
    for name, module in (("cuda", cuda), ("triton", triton)):
        # comfy-kitchen can build triton's limits only where triton is installed. Nothing reads them while it is off.
        limits = module._build_constraints() if name == "cuda" else {}
        _HOST.setitem(registry._backends, name, module)
        _HOST.setitem(registry._capabilities, name, set(limits))
        for function, limit in limits.items():
            _HOST.setitem(registry._constraints, (name, function), limit)


def cpu_host():
    _HOST.undo()


class _Server:
    """The parts of ComfyUI's server that its executor calls."""

    client_id = last_node_id = last_prompt_id = None
    sockets_metadata: dict = {}

    def __getattr__(self, _name):
        return lambda *_args, **_kwargs: None


def in_prompt(work):
    """Run ``work`` as the node of a prompt, in ComfyUI's own executor and its default cache mode."""
    import comfy.memory_management as memory
    import comfy.model_management as management
    import execution
    import nodes

    results, faults = [], []

    class Node:
        RETURN_TYPES, FUNCTION, OUTPUT_NODE, CATEGORY = (), "run", True, "test"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def run(self):
            assert memory.extra_ram_release_callback is not None and memory.RAM_CACHE_HEADROOM > 0
            try:
                results.append(work())
            except Exception as exc:  # the executor would only log it
                faults.append(exc)
            return {"ui": {}}

    # As main.py's prompt_worker does it.
    ram = min(10.0, max(2.0, management.total_ram * 0.10 / 1024.0))
    options = {"cache_type": execution.CacheType.RAM_PRESSURE,
               "cache_args": {"lru": 0, "ram": ram, "ram_inactive": 128.0}}
    if "asset_manager" in inspect.signature(execution.PromptExecutor.__init__).parameters:
        options["asset_manager"] = None
    nodes.NODE_CLASS_MAPPINGS["TwoProcessTest"] = Node
    try:
        execution.PromptExecutor(_Server(), **options).execute(
            {"1": {"class_type": "TwoProcessTest", "inputs": {}}}, "prompt", {}, ["1"])
    finally:
        del nodes.NODE_CLASS_MAPPINGS["TwoProcessTest"]
    if faults:
        raise faults[0]
    assert len(results) == 1, "the prompt did not run its node"
    return results[0]


# What the header of each family's published VAE file lists: its dtypes and names, with "#" for the index of a block,
# and how many sizes each entry has.
PUBLISHED = json.loads((Path(__file__).parent / "vae_published_files.json").read_text())
_DTYPES = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}


def published(family):
    """``{name: (dtype, number of sizes)}`` of the family's published file."""
    return {name: (_DTYPES[dtype], sizes) for dtype, names in PUBLISHED[family]["entries"].items()
            for name, sizes in names.items()}


def as_published(name):
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "#", name)


def missing(family, model):
    """The entries of ``model`` that the family's published file does not list, by their published names."""
    return {as_published(key) for key in model.state_dict()} - published(family).keys()


def _save(family, model, path, metadata=None):
    """Random weights for ``model``, in a file like the family's published one.

    An entry has the published dtype. One that the published file lacks is
    missing here too, and one that ComfyUI builds nothing for is added.
    """
    from safetensors.torch import save_file

    generator, entries, state = torch.Generator().manual_seed(11), published(family), {}
    for key, value in model.state_dict().items():
        dtype, sizes = entries.get(as_published(key), (None, None))
        if dtype is not None:
            assert value.is_floating_point() and value.dim() == sizes, key
            state[key] = (torch.randn(value.shape, generator=generator) * 0.05).to(dtype)
    held = {as_published(key) for key in model.state_dict()}
    state.update({name: torch.randn([4] * sizes, generator=generator).to(dtype)
                  for name, (dtype, sizes) in entries.items() if name not in held and "#" not in name})
    save_file(state, str(path), metadata)


def save_family(family, path):
    """A file of small random weights for ``family``. Call it before ``as_served``, which builds without weights."""
    _save(family, _model(family)[0], path)


def model_for_load_vae(family):
    """``(model, latent channels, metadata)`` of a small ``family`` that ComfyUI's Load VAE node recognizes.

    Load VAE reads the size of some families from the file or its metadata, and
    ``small_sizes`` gives the others theirs.
    """
    if family == "minimax_h3":
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

        model, channels, config = MiniMaxH3VideoVAE(encoder_kept_blocks=set(), num_layers=1), 24, None
    elif family == "wan21":
        from comfy.ldm.wan.vae import WanVAE

        model, channels, config = WanVAE(dim=16, z_dim=16, temperal_downsample=[False, True, True]), 16, None
    elif family == "ltx":
        from comfy.ldm.lightricks.vae.causal_video_autoencoder import VideoVAE

        # Three halvings and patches of 4, for the ratio of 32 that ComfyUI gives every LTX file.
        config = {"dims": 3, "latent_channels": 128,
                  "encoder_blocks": [["res_x", 1], *[["compress_all_res", {"multiplier": 1}], ["res_x", 1]] * 3],
                  "decoder_blocks": [["res_x", 1], *[["compress_all", 1], ["res_x", 1]] * 3],
                  "norm_layer": "pixel_norm", "patch_size": 4, "encoder_base_channels": 32, "decoder_base_channels": 32}
        model, channels = VideoVAE(config=config), 128
    else:
        model, channels = _model(family)
        config = getattr(model, "config", None) if family == "ltx_na" else None
    return model, channels, None if config is None else {"config": json.dumps({"vae": config})}


def save_for_load_vae(family, path):
    """A small file of ``family`` for the Load VAE node; returns the latent channels."""
    model, channels, metadata = model_for_load_vae(family)
    _save(family, model, path, metadata)
    return channels


@contextmanager
def small_sizes():
    """Load the families that ComfyUI builds at one fixed size at the size of ``_model``, and leave no trace."""
    import comfy.ldm.wan.vae2_2 as wan22
    import comfy.sd

    wan, kl, engine = wan22.WanVAE, comfy.sd.AutoencoderKL, comfy.sd.AutoencodingEngine

    def small(part):
        return {**part, "params": {**part["params"], "block_out_channels": [32] * 5, "num_res_blocks": 1}}

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(wan22, "WanVAE", lambda **config: wan(**{**config, "dim": 16, "dec_dim": 16, "num_res_blocks": 1}))
        patch.setattr(comfy.sd, "AutoencoderKL", lambda ddconfig, embed_dim: kl(
            ddconfig={**ddconfig, "ch": 32, "ch_mult": [1] * 4, "num_res_blocks": 1}, embed_dim=embed_dim))
        patch.setattr(comfy.sd, "AutoencodingEngine", lambda **config: engine(**{
            key: small(part) if key in ("encoder_config", "decoder_config") else part for key, part in config.items()}))
        yield


@contextmanager
def gpu_defaults():
    """Load a VAE in the dtype a GPU gives it. ComfyUI gives every VAE on a CPU float32."""
    import comfy.model_management as management

    with pytest.MonkeyPatch.context() as patch:
        for name in ("should_use_fp16", "should_use_bf16"):
            patch.setattr(management, name, lambda *_args, **_kwargs: True)
        yield


def family_vae(family, path):
    """A small VAE of ``family``, built, filled and placed as ``comfy.sd.VAE`` and this process's loader do it."""
    import comfy.model_management as management
    import comfy.model_patcher
    import comfy.sd
    import comfy.utils

    vae = object.__new__(comfy.sd.VAE)
    model, vae.latent_channels = _model(family)
    vae.first_stage_model, vae.vae_dtype, vae.device = model.eval(), torch.bfloat16, management.vae_device()
    model.to(vae.vae_dtype)
    management.archive_model_dtypes(model)
    vae.patcher = comfy.model_patcher.CoreModelPatcher(
        model, load_device=vae.device, offload_device=management.vae_offload_device())
    model.current_patcher = vae.patcher
    dynamic = vae.patcher.is_dynamic()
    model.load_state_dict(comfy.utils.load_torch_file(str(path)), strict=False, assign=dynamic)
    if dynamic:
        vae.patcher.load(DEVICE)
    else:
        model.to(vae.vae_dtype)
        vae.patcher.patch_model(device_to=vae.device, lowvram_model_memory=0, load_weights=True)
    return vae


def look(family, path):
    """The census and the environment of ``family_vae`` in this process."""
    from dgx_monarch.vae_decode_census import census
    from dgx_monarch.vae_decode_env import describe

    with torch.inference_mode():
        vae = family_vae(family, path)
        return census(vae), describe(vae)


def _serve(line, comfy_dir):
    """The Worker's process: the pack's own start, then one call after another."""
    sys.path.insert(0, comfy_dir)
    sys.argv = ["worker", "--cpu"]
    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.cli_args

    from dgx_monarch.actor import comfy_bridge, vae_decode

    comfy_bridge.ensure_comfy(comfy_dir, UNIFIED)
    native(pytest.MonkeyPatch())  # one stand-in for the native library on both sides
    import folder_paths

    vae_decode._available_bytes = lambda: 1 << 40
    load = vae_decode._load

    def small_load(worker, spec):
        with small_sizes():
            return load(worker, spec)

    vae_decode._load = small_load
    worker = SimpleNamespace(rank=1, world=2, _setup_key=("topology",), _active_worker_args={}, uma_reserve_gb=0.0)

    def folder(path):
        folder_paths.folder_names_and_paths["vae"] = ([path], {".safetensors"})

    calls = {"look": look, "folder": folder, "decode": lambda request: vae_decode.run(worker, request),
             "call": lambda function, *args: function(*args), "drop": lambda: vae_decode.drop_resident(worker)}
    while True:
        try:
            number, name, args = pickle.loads(line.recv_bytes())  # noqa: S301 - the test process it was started by
        except EOFError:
            return
        try:
            reply = number, True, calls[name](*args)
        except Exception as exc:
            reply = number, False, f"{type(exc).__name__}: {exc}"
        line.send_bytes(pickle.dumps(reply))


class WorkerProcess:
    """A Worker's own process. ``ask`` runs one call in it."""

    def __init__(self, comfy_dir):
        context = multiprocessing.get_context("spawn")
        self._line, theirs = context.Pipe()
        self._process = context.Process(target=_serve, args=(theirs, str(comfy_dir)), daemon=True)
        self._process.start()
        theirs.close()
        self._lock = threading.Lock()
        self._asked = 0

    def ask(self, name, *args):
        with self._lock:
            self._asked += 1
            self._line.send_bytes(pickle.dumps((self._asked, name, args)))
            number = None
            while number != self._asked:  # a late answer to a call that ran out of time is not this one's
                if not self._line.poll(300):
                    raise TimeoutError(f"the Worker's process did not answer {name}")
                number, done, value = pickle.loads(self._line.recv_bytes())  # noqa: S301 - its own child
        if not done:
            raise RuntimeError(f"the Worker's process failed: {value}")
        return value

    def close(self):
        self._line.close()
        self._process.join(30)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
