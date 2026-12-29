"""Helpers shared by the actor and driver tensor-transfer paths."""
from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import torch

from .error_utils import (
    failure_summary,
    failure_text,
    prefer_error,
    raise_with_distinct_cause,
    reconcile_error,
    safe_call,
    safe_note,
)

__all__ = [
    "failure_summary",
    "failure_text",
    "prefer_error",
    "raise_with_distinct_cause",
    "reconcile_error",
    "safe_call",
    "safe_note",
]


def return_threshold(mode: str, min_bytes: int | None) -> int:
    from .constants import DEFAULT_RDMA_MIN_BYTES

    if mode not in ("message", "rdma"):
        raise ValueError(f"unknown latent return mode {mode!r}")
    if mode == "rdma":
        from .actor import comfy_dynamic  # lazy: the driver has no actor stack

        comfy_dynamic.assert_rdma_compatible()
    if min_bytes is None:
        min_bytes = int(os.environ.get("DGXM_RDMA_MIN_BYTES", DEFAULT_RDMA_MIN_BYTES))
    return max(1, int(min_bytes))


def native_rdma_buffer(tensor: torch.Tensor) -> Any:
    """Construct monarch.rdma's RDMABuffer, importing it on first use.

    Node registration imports transfer.py. A module-level Monarch import there
    loads the native runtime before prepare_driver installs the transport
    policy and OTLP endpoint, so both native names resolve here, at call time.
    """
    from monarch.rdma import RDMABuffer

    return RDMABuffer(tensor)


def ibverbs_available() -> bool:
    """monarch.rdma.is_ibverbs_available, imported on first use like native_rdma_buffer."""
    from monarch.rdma import is_ibverbs_available

    return bool(is_ibverbs_available())


def native_policy_ready(log: Any) -> bool:
    from .monarch_policy import verify_native_policy

    try:
        verify_native_policy()
    except Exception:
        safe_call(log.error, "RDMA policy readback unavailable; using messaging before registration")
        return False
    return True


def rdma_drop_phase():
    from .runtime_diagnostics import phase

    return phase("rdma_drop", return_mode="rdma")


def drop_rdma_buffer(buffer: Any, timeout: float) -> None:
    """Release a Worker's RDMA buffer, or skip it once the driver is exiting.

    A best-effort send, as the cancel is: Monarch's exit step stops the actor
    that holds the buffer, which frees it, so nothing new is sent (driver_exit).
    """
    from . import driver_exit

    if driver_exit.exiting():
        return
    buffer.drop().get(timeout=timeout)


def rdma_register_phase():
    from .runtime_diagnostics import phase

    return phase("rdma_register", return_mode="rdma")


def qp_split() -> int:
    from .monarch_policy import application_chunks

    admitted = application_chunks()
    if admitted is not None:
        return admitted
    try:
        return max(1, min(8, int(os.environ.get("DGXM_RDMA_QP_SPLIT", "1"))))
    except ValueError:
        return 1


def native_rdma_preflight() -> bool:
    """Probe native registration in a child so a native abort stays isolated.

    The child is a fresh interpreter that applies the policy, imports Torch and
    Monarch, then registers and drops a 4 KiB buffer. This call times the
    child's wall time as the ``rdma_preflight`` phase (return_phases); a child
    that runs past its 15 s bound records the phase as a timeout.
    """
    from .runtime_diagnostics import phase

    code = (
        "import os\n"
        "from dgx_monarch.monarch_policy import POLICY_ENV, policy_from_token, apply_policy, verify_native_policy\n"
        "apply_policy(policy_from_token(os.environ[POLICY_ENV]), role='preflight', native_enabled=True)\n"
        "verify_native_policy()\n"
        "import torch\n"
        "from monarch._rust_bindings import rdma as native_rdma\n"
        "from monarch.rdma import RDMABuffer, is_ibverbs_available\n"
        "assert is_ibverbs_available()\n"
        "buffer = RDMABuffer(torch.zeros(4096, dtype=torch.uint8))\n"
        "buffer.drop().get(timeout=5)\n"
    )
    try:
        with phase("rdma_preflight", return_mode="rdma"):
            try:
                result = subprocess.run(
                    [sys.executable, "-c", code], stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=15, check=False)
            except subprocess.TimeoutExpired as expired:
                # TimeoutExpired is not a TimeoutError, which the phase records
                # as a timeout. TimeoutError is an OSError, so it still returns False.
                raise TimeoutError("native RDMA preflight timed out") from expired
            if result.returncode != 0:
                raise ChildProcessError  # an OSError: the phase records an error
    except (OSError, subprocess.SubprocessError):
        return False
    return True


def rdma_outer_timeout(
    desc: dict, read_timeout: float, get_margin: float,
    ack_timeout: float, ack_attempts: int, outer_margin: float,
) -> float:
    ack_budget = ack_timeout * ack_attempts if (
        desc.get("owner_token") is not None
        or desc.get("setup_generation") is not None
    ) else 0.0
    return read_timeout * (len(desc["parts"]) + 1) + get_margin + ack_budget + outer_margin


def byte_split(nbytes: int, count: int) -> list[tuple[int, int]]:
    count = max(1, min(count, nbytes))
    base = nbytes // count
    ranges, offset = [], 0
    for index in range(count):
        size = nbytes - offset if index == count - 1 else base
        ranges.append((offset, size))
        offset += size
    return ranges


def _require_buffer_size(idx: int, buffer: Any, nbytes: int) -> None:
    """Refuse a part whose buffer does not hold exactly its declared bytes.

    ``RDMABuffer.read_into`` fills ``size()`` bytes at the front of its
    destination, so a buffer shorter than its part leaves the rest of the
    tensor unwritten, and a longer one refuses the read. Monarch's size is the
    registered slice's byte length. A buffer with no ``size`` (a test stand-in)
    is taken at its part's word.
    """
    size = getattr(buffer, "size", None)
    if not callable(size):
        return
    try:
        held = size()
    except Exception as exc:
        raise ValueError(f"RDMA part {idx} buffer could not report its size: {exc!r}") from exc
    if type(held) is not int or held != nbytes:
        raise ValueError(f"RDMA part {idx} buffer holds {held!r} bytes, not the {nbytes} the part declares")


def validate_rdma_descriptor(desc: Any, parts: Any) -> tuple[torch.dtype, tuple[int, ...], int]:
    """Validate RDMA descriptor dtype, shape, and exact partition coverage."""
    if not isinstance(desc, dict):
        raise ValueError("RDMA descriptor must be a mapping")
    dtype_name = desc.get("dtype")
    if not isinstance(dtype_name, str):
        raise ValueError(f"RDMA descriptor names invalid dtype {dtype_name!r}")
    dtype = getattr(torch, dtype_name)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"RDMA descriptor names invalid dtype {dtype_name!r}")
    raw_shape = desc.get("shape")
    if not isinstance(raw_shape, (list, tuple)) or not raw_shape:
        raise ValueError(f"RDMA descriptor has invalid shape {raw_shape!r}")
    shape: list[int] = []
    numel = 1
    for dim in raw_shape:
        if type(dim) is not int or dim < 0:
            raise ValueError(f"RDMA descriptor has invalid dimension {dim!r}")
        shape.append(dim)
        numel *= dim
    total_bytes = numel * dtype.itemsize
    if not isinstance(parts, list) or not parts:
        raise ValueError("RDMA descriptor has no parts")
    cursor = 0
    for idx in range(len(parts)):
        part = parts[idx]
        if not isinstance(part, dict) or part.get("buffer") is None:
            raise ValueError(f"RDMA part {idx} is malformed")
        # The sender writes both on every part (transfer._register_parts); a part
        # without them claims no size, and a lone one would be read over the
        # whole tensor with no evidence its buffer covers it.
        offset = part.get("offset")
        nbytes = part.get("nbytes")
        if type(offset) is not int or type(nbytes) is not int:
            raise ValueError(f"RDMA part {idx} offset/nbytes must be ints")
        if offset < 0 or nbytes <= 0 or offset + nbytes > total_bytes:
            raise ValueError(f"RDMA part {idx} range [{offset}, {offset + nbytes}) out of bounds for {total_bytes}")
        if offset != cursor:
            raise ValueError(f"RDMA part {idx} starts at {offset}, expected contiguous offset {cursor}")
        _require_buffer_size(idx, part["buffer"], nbytes)
        cursor += nbytes
    if cursor != total_bytes:
        raise ValueError(f"RDMA parts cover {cursor} bytes, expected {total_bytes}")
    return dtype, tuple(shape), total_bytes


def read_parts_concurrent(
    parts: list[dict], out_bytes: torch.Tensor, timeout: float, margin: float
) -> None:
    def read_one(part: dict) -> None:
        from .runtime_diagnostics import phase

        offset, size = part["offset"], part["nbytes"]
        with phase("rdma_read", return_mode="rdma"):
            part["buffer"].read_into(
                out_bytes[offset:offset + size], timeout=timeout
            ).get(timeout=timeout + margin)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(parts)) as executor:
        for future in [executor.submit(read_one, part) for part in parts]:
            future.result()


def is_nested_tensor(value: Any) -> bool:
    return type(value).__name__ == "NestedTensor" and hasattr(value, "unbind")


def _plain(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to("cpu", copy=False).contiguous()


def _as_it_lies(tensor: torch.Tensor) -> torch.Tensor:
    """The tensor on the CPU in the memory order it has, with a storage of its own.

    torch picks a convolution's kernel by that order, and one GPU reads an upscaled or permuted
    reference in its own. A pickle carries the strides, and the whole storage behind a slice, so a
    slice is copied. ``Tensor.to`` keeps the order, as it does on the way to one GPU.
    """
    if type(tensor) not in (torch.Tensor, torch.nn.Parameter) or tensor.layout != torch.strided:
        return _plain(tensor)
    held = tensor.detach().to("cpu", copy=False)
    return held if held.untyped_storage().nbytes() == held.nbytes else held.to(copy=True)


def _tree(value: Any, leaf: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        return leaf(value)
    if is_nested_tensor(value):
        return type(value)(tuple(_tree(t, leaf) for t in value.unbind()))
    if isinstance(value, dict):
        return {key: _tree(item, leaf) for key, item in value.items()}
    if isinstance(value, list):
        return [_tree(item, leaf) for item in value]
    if isinstance(value, tuple):
        return tuple(_tree(item, leaf) for item in value)
    return value


def tree_to_cpu(value: Any) -> Any:
    """A result on its way to the driver, whose checks and RDMA read want plain memory order."""
    return _tree(value, _plain)


def pack_conditioning(conds: Any) -> Any:
    return _tree(conds, _as_it_lies)


def pack_latent(latent: dict) -> dict:
    return _tree(latent, _as_it_lies)
