"""Torch's process-wide settings that change what a decode computes, by name.

The driver sends them with a split VAE decode. A Worker sets them for the
length of a unit, reads each one back and declines when one did not take
(vae_decode_env.adopted). ``machine`` names what no process can take over from
another: the GPU, its driver, the cuDNN library and the variables NVIDIA's
libraries read. A Worker where one of them differs declines. Leaf module: torch is imported inside each function.
"""
from __future__ import annotations

import functools
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

PRECISION = "float32_matmul_precision"
# torch.use_deterministic_algorithms as one number: 0 off, 1 warn only, 2 error. ComfyUI's --deterministic sets 1.
DETERMINISTIC = "deterministic_debug_mode"
_DTYPE = "default_dtype"
_NVIDIA_DRIVER = Path("/proc/driver/nvidia/version")
# By NVIDIA's documentation NVIDIA_TF32_OVERRIDE=0 turns TF32 off in all its libraries, whatever torch's
# settings say. Other names were found in the libraries themselves, so all that begin like these are compared,
# except those that only write a log. A Worker starts without them (cli/worker_process_env.py lets CUBLAS_WORKSPACE_CONFIG through).
_LIBRARY_VARIABLE = re.compile(r"(?!.*_(LOG|NVTX|DEBUG))(CUBLAS|(TORCH_)?CUDNN|TORCH_CUBLAS|NVIDIA_TF32|CUDA_\w+_PTX_JIT)")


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


def machine(device: Any) -> dict[str, str]:
    """The GPU a VAE decodes on, the NVIDIA driver, the cuDNN library torch loaded and the libraries' variables.

    The two libraries of a matrix product come with the torch build, which is compared by its version.
    """
    import torch

    gpu = "none"
    if device is not None and torch.device(device).type == "cuda":
        found = torch.cuda.get_device_properties(device)
        gpu = f"{found.name} {found.major}.{found.minor} with {found.multi_processor_count} units"
    try:
        kernel_module = re.search(r"Kernel Module.*?\s(\d+\.[\d.]+)", _NVIDIA_DRIVER.read_text(encoding="utf-8"))
    except OSError:
        kernel_module = None
    return {"gpu": gpu, "nvidia_driver": kernel_module[1] if kernel_module else "unreadable",
            "cudnn": str(torch.backends.cudnn.version()),
            "variables": " ".join(f"{name}={value}" for name, value in sorted(os.environ.items())
                                  if _LIBRARY_VARIABLE.match(name)) or "none"}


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
