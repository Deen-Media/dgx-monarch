"""Torch's process-wide settings that change what a decode computes, by name.

The driver sends them with a split VAE decode. A Worker sets them for the
length of a unit, reads each one back and declines when one did not take
(vae_decode_env.adopted). ``machine`` names what no process can take over from
another: the GPU, its driver, the cuDNN and cuBLAS libraries, the kernels torch
replaced at its import and the variables that torch or its libraries read. A
Worker where one of them differs declines. ``sized_by_free_memory`` names a
start option of ComfyUI under which nothing is split. Leaf module: torch is
imported inside each function.
"""
from __future__ import annotations

import contextlib
import ctypes
import functools
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

PRECISION = "float32_matmul_precision"
# torch.use_deterministic_algorithms as one number: 0 off, 1 warn only, 2 error. ComfyUI's --deterministic sets 1.
DETERMINISTIC = "deterministic_debug_mode"
_DTYPE = "default_dtype"
_NVIDIA_DRIVER = Path("/proc/driver/nvidia/version")
_LOADED = Path("/proc/self/maps")
# By NVIDIA's documentation NVIDIA_TF32_OVERRIDE=0 turns TF32 off in all its libraries, whatever torch's
# settings say. Other names were found in the libraries themselves, so all that begin like these are compared,
# except those that only write a log, state a release or name a folder of the whole library, as NVIDIA's container
# images and build scripts set them, and one that only repeats torch's default. The second group picks torch's own way
# to a product or oneDNN's precision.
# A Worker starts without them (cli/worker_process_env.py lets CUBLAS_WORKSPACE_CONFIG through).
# TORCH_BLAS_PREFER_CUBLASLT is not among them: it only gives a setting its start value, which _libraries() sends.
_LIBRARY_VARIABLE = re.compile(
    r"(?!.*_(LOG|NVTX|DEBUG|VERBOSE|VERSION$)|(CUBLAS|CUDNN)_(PATH|HOME|ROOT|LIB|LIBRARY|INCLUDE)(_DIR|_PATH)?$"
    r"|TORCH_CUDNN_V8_API_ENABLED$)(CUBLAS|(TORCH_)?CUDNN|TORCH_CUBLAS|NVIDIA_TF32|CUDA_\w+_PTX_JIT"
    r"|DISABLE_ADDMM_CUDA_LT|TORCH_LINEAR_FLATTEN_3D|PYTORCH_TUNABLEOP|(ONEDNN|DNNL)_DEFAULT_FPMATH_MODE)")
_KERNEL_PACKAGES = {"cutedsl": "nvidia-cutlass-dsl", "triton": "triton"}


@functools.cache
def _kernels() -> dict[str, tuple[Callable[[], Any], Callable[[Any], Any] | None]]:
    """How to read and set which of torch's attention kernels may run and in which order.

    ``scaled_dot_product_attention`` takes the first kernel that is on and fits the call, and the kernels
    round differently. ComfyUI sets the order itself only for large inputs. torch keeps these settings in
    ``torch._C``. One without a setter reads back unchanged, so a Worker that needs it declines.
    """
    import torch

    out = {}
    for name in dir(torch._C):
        if name.startswith("_get_") and "sdp" in name:
            kernel = name.removeprefix("_get_")
            put = getattr(torch._C, f"_set_{kernel}", None) or getattr(
                torch._C, f"_set_sdp_use_{kernel.removesuffix('_sdp_enabled')}", None)
            if kernel.startswith(("fa3", "fa4")):
                put = None  # these two say that this process registered such a kernel, which no switch can do for it
            out[f"attention.{kernel}"] = (getattr(torch._C, name), put)
    return out


@functools.cache
def _libraries() -> dict[str, tuple[Callable[[], Any], Callable[[Any], Any]]]:
    """How to read and set which library multiplies matrices and which kernel a depthwise convolution takes.

    A torch without one of them has no such choice. The variable TORCH_BLAS_PREFER_CUBLASLT gives the first
    one its start value in each process. That one is an enum, which travels by its name.
    """
    import torch

    compiled: Any = torch._C  # whose type stubs lack a part of these names
    out: dict[str, tuple[Callable[[], Any], Callable[[Any], Any]]] = {}
    for name in ("cublaslt_prefer_grouped_gemm", "cudnn_depthwise_kernel"):
        if hasattr(compiled, f"_get_{name}"):
            out[f"library.{name}"] = getattr(compiled, f"_get_{name}"), getattr(compiled, f"_set_{name}")
    if hasattr(compiled, "_get_blas_preferred_backend"):
        out["library.blas_preferred_backend"] = (
            lambda: compiled._get_blas_preferred_backend().name,
            lambda value: compiled._set_blas_preferred_backend(compiled._BlasBackend.__members__[value]))
    return out


def _replaced_kernels() -> str:
    """The compiled GPU kernels that torch replaced by ones written in Python, with the package that builds each.

    torch does so at its import for the packages and releases it knows, such as its norm with NVIDIA's CUTLASS, and
    a variable or ``torch.backends.python_native`` can stop it. A torch without these replacements has none.
    """
    from importlib import metadata

    registry = sys.modules.get("torch._native.registry")
    try:
        nodes = [node for graph in registry._graphs.values() for node in graph if node.active] if registry else []
        built = {node.dsl_name: metadata.version(_KERNEL_PACKAGES[node.dsl_name]) if node.dsl_name in _KERNEL_PACKAGES
                 else "" for node in nodes}
        return ", ".join(sorted({f"{node.op_symbol} by {node.dsl_name} {built[node.dsl_name]}".rstrip()
                                 for node in nodes})) or "none"
    except (AttributeError, metadata.PackageNotFoundError):
        return "unreadable"  # by another torch release, which is compared too


def chosen() -> dict[str, str]:
    """What this process now lets torch and its libraries pick by, which a Worker compares and never sets.

    cuBLASLt takes no algorithm that needs more than its workspace, whose size torch gives in bytes. Code in the
    process can change the size, the replaced kernels and the variables after a VAE is loaded, so a Worker reads them at
    every unit.
    """
    import torch

    size = getattr(torch._C, "_cuda_getCublasLtWorkspaceSize", None)
    return {"cublaslt_workspace_size": str(size()) if size else "none", "replaced_kernels": _replaced_kernels(),
            "variables": " ".join(f"{name}={value}" for name, value in sorted(os.environ.items())
                                  if _LIBRARY_VARIABLE.match(name)) or "none"}


@functools.cache
def _cublas() -> str:
    """The version and size of the cuBLAS files torch loaded, which choose the kernels of a matrix product.

    They are a pip package of their own, over which another release can be installed, or an installed CUDA supplies
    them. The version function leaves out the last number of the release, so the sizes stand beside it. cuBLAS
    compiles some kernels as it runs, with nvrtc, which is another package. Another package can load a cuBLAS for
    another CUDA release into this process, which torch does not use.
    """
    from importlib import metadata

    import torch

    release = str(torch.version.cuda).partition(".")[0]
    files = sorted({Path(name) for name in re.findall(rf"\s(/.*/libcublas(?:Lt)?\.so\.{release}(?!\d)[^/\n]*)$",
                                                      _LOADED.read_text(encoding="utf-8"), re.MULTILINE)},
                   key=lambda file: ("Lt" in file.name, file.stat().st_size))
    if not files:
        return "none"
    if not (versioned := [str(file) for file in files if "Lt" in file.name]):
        raise OSError(f"{files[0].name} is loaded without libcublasLt, which gives its version")
    version = ctypes.CDLL(versioned[0], mode=os.RTLD_NOLOAD | os.RTLD_LAZY).cublasLtGetVersion
    version.restype = ctypes.c_size_t
    number = version()
    # Neither the folder nor the file's name counts: an installed CUDA calls libcublas.so.13 by its whole version.
    held = [f"{'cublasLt' if 'Lt' in file.name else 'cublas'} {file.stat().st_size} bytes" for file in files]
    with contextlib.suppress(metadata.PackageNotFoundError):  # an installed CUDA brings both libraries
        held.append(f"nvrtc {metadata.version('nvidia-cuda-nvrtc')}")
    return f"{number // 10000}.{number // 100 % 100}.{number % 100} ({', '.join(held)})"


def machine(device: Any) -> dict[str, str]:
    """The GPU a VAE decodes on, the NVIDIA driver, the libraries torch loaded and what ``chosen`` reads."""
    import torch

    gpu = "none"
    if device is not None and torch.device(device).type == "cuda":
        found = torch.cuda.get_device_properties(device)
        # LTX's decoder sizes its steps by the GPU's memory, up to 24 GiB (ComfyUI's get_max_chunk_size).
        memory = min(found.total_memory, 24 << 30) >> 20
        gpu = f"{found.name} {found.major}.{found.minor} with {found.multi_processor_count} units and {memory} MiB"
    try:
        kernel_module = re.search(r"Kernel Module.*?\s(\d+\.[\d.]+)", _NVIDIA_DRIVER.read_text(encoding="utf-8"))
    except OSError:
        kernel_module = None
    return {"gpu": gpu, "nvidia_driver": kernel_module[1] if kernel_module else "unreadable",
            "cudnn": str(torch.backends.cudnn.version()), "cublas": _cublas(), **chosen()}


def sized_by_free_memory() -> str:
    """Why this driver splits no decode, or nothing: the start options under which attention goes by free memory.

    The option counts, not the function in use: ComfyUI on a CPU takes the same functions without any option. It counts
    for every family, also for a decoder without that attention.
    """
    args = getattr(sys.modules.get("comfy.cli_args"), "args", None)
    for option in ("--use-split-cross-attention", "--use-quad-cross-attention"):
        if getattr(args, option[2:].replace("-", "_"), False):
            return (f"this driver's ComfyUI runs with {option}. ComfyUI's attention then sizes its steps by free memory, "
                    "and DGX Monarch splits no decode")
    return ""


def backend_flags() -> dict[str, Any]:
    """Each setting's value now."""
    import torch

    matmul = torch.backends.cuda.matmul
    flags: dict[str, Any] = {
        PRECISION: torch.get_float32_matmul_precision(),
        "cudnn.allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn.benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn.deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn.enabled": bool(torch.backends.cudnn.enabled),
        DETERMINISTIC: torch.get_deterministic_debug_mode(),
        _DTYPE: str(torch.get_default_dtype()),
        **{name: read() for name, (read, _put) in {**_kernels(), **_libraries()}.items()},
    }
    for name in ("allow_tf32", "allow_fp16_reduced_precision_reduction",
                 "allow_bf16_reduced_precision_reduction", "allow_fp16_accumulation"):
        if hasattr(matmul, name):
            flags[f"cuda.matmul.{name}"] = getattr(matmul, name)
    return flags


def set_flag(name: str, value: Any) -> None:
    """Set one of them. The caller reads it back."""
    import torch

    if name == PRECISION:
        torch.set_float32_matmul_precision(value)
    elif name == DETERMINISTIC:
        torch.set_deterministic_debug_mode(value)
    elif name == _DTYPE:
        torch.set_default_dtype(getattr(torch, value.removeprefix("torch.")))
    elif name.startswith("cudnn."):
        setattr(torch.backends.cudnn, name.split(".", 1)[1], value)
    elif name.startswith("cuda.matmul."):
        setattr(torch.backends.cuda.matmul, name.rsplit(".", 1)[1], value)
    elif (put := {**_kernels(), **_libraries()}.get(name, (None, None))[1]) is not None:
        put(value)
