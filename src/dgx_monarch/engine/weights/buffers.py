"""Memory that direct reads can fill and that the GPU can address without a copy.

On a machine with shared memory there are three ways to get it:

``registered``  ordinary anonymous memory in large pages, made known to CUDA; the drive slots' default
``system``      the same memory without that, for programs without a GPU; a GPU walks the host's page tables
``pinned``      memory that CUDA allocates

They differ in what the GPU's cache does with them. The expert kernels read packed
weights again for every tile of rows, and what comes from pinned memory is not kept,
so each of these reads goes out to memory. So whoever reads weights more than once
refuses pinned slots (``refuse_pinned``). A pass that reads every byte once, as in
``kernels/unpack.py``, may take them.
"""
from __future__ import annotations

import ctypes
import mmap
from typing import Any

ALIGN = 4096  # what O_DIRECT asks of addresses, offsets and lengths
LARGE_PAGE = 2 << 20
MEMORY_KINDS = ("registered", "system", "pinned")
SLOT_MEMORY = "registered"  # what drive slots are made of unless somebody asks for another kind

_MADV_POPULATE_WRITE = 23  # Linux 5.14; the mmap module has no name for it
_PAGEABLE_ACCESS = 88  # CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS
_DL_CPU, _DL_CUDA, _DL_UINT = 1, 2, 1
_PINNED: dict[int, int] = {}  # address and length of every pinned buffer that is not freed yet


class BufferMemoryError(RuntimeError):
    """This kind of memory cannot be had, or the GPU cannot address it."""


def round_up(value: int, unit: int = ALIGN) -> int:
    """Return the next multiple of ``unit``."""
    return -(-value // unit) * unit


class HostBuffer:
    """One buffer of ``nbytes``, aligned for direct reads. Free it after the GPU has finished with it."""

    def __init__(self, nbytes: int, memory: str = SLOT_MEMORY) -> None:
        if memory not in MEMORY_KINDS:
            raise ValueError(f"memory is one of {', '.join(MEMORY_KINDS)}, not {memory!r}")
        if nbytes <= 0:
            raise ValueError("a buffer needs at least one byte")
        self.nbytes, self.memory = nbytes, memory
        self.address = 0
        self._map: mmap.mmap | None = None
        self._pinned: Any = None
        self._registered = False
        if memory == "pinned":
            self._allocate_pinned()
            _PINNED[self.address] = nbytes
        else:
            self._allocate_mapped()
        if memory == "registered":
            self._register()

    def view(self) -> memoryview:
        """Return the bytes for the host to fill."""
        self._check_open()
        raw = (ctypes.c_ubyte * self.nbytes).from_address(self.address)
        return memoryview(raw).cast("B")

    def tensor(self, device: str = "cpu") -> Any:
        """Return the same bytes as a uint8 tensor on ``device``. It is valid until ``free``."""
        self._check_open()
        on_gpu = device.startswith("cuda")
        if on_gpu and self.memory != "pinned" and not gpu_reads_system_memory():
            # Registered memory would have a second address for such a GPU, and the host's is no use to it.
            raise BufferMemoryError("this GPU cannot address ordinary memory by the host's address; use pinned")
        index = int(device.partition(":")[2] or 0) if on_gpu else 0
        return _tensor_at(self.address, self.nbytes, _DL_CUDA if on_gpu else _DL_CPU, index)

    def free(self) -> None:
        """Give the memory back. Calling it twice is harmless."""
        if self._registered:
            from torch.cuda._pin_memory_utils import unpin_memory

            unpin_memory(self.address)
            self._registered = False
        if self._map is not None:
            self._map.close()
            self._map = None
        _PINNED.pop(self.address, None)
        self._pinned = None
        self.address = 0

    def _check_open(self) -> None:
        if not self.address:
            raise BufferMemoryError("the buffer was freed")

    def _allocate_mapped(self) -> None:
        size = round_up(self.nbytes, LARGE_PAGE)
        try:
            self._map = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        except OSError as error:
            raise BufferMemoryError(f"{size} bytes of memory cannot be had: {error.strerror}") from error
        anchor = ctypes.c_ubyte.from_buffer(self._map)
        self.address = ctypes.addressof(anchor)
        del anchor  # it would keep the map from closing
        try:
            self._map.madvise(mmap.MADV_HUGEPAGE)
        except OSError:
            pass  # large pages are a help, not a need
        failed = "could not be kept from child processes"
        try:
            # A child process must not get these pages. If one is started during a direct read, private memory
            # may otherwise be damaged in both (open(2), O_DIRECT).
            self._map.madvise(mmap.MADV_DONTFORK)
            failed = "could not be backed by memory"
            self._map.madvise(_MADV_POPULATE_WRITE)
        except OSError as error:
            self.free()
            raise BufferMemoryError(f"{size} bytes {failed}: {error}") from error

    def _allocate_pinned(self) -> None:
        import torch

        try:
            self._pinned = torch.empty(self.nbytes + ALIGN, dtype=torch.uint8, pin_memory=True)
        except RuntimeError as error:
            raise BufferMemoryError(f"CUDA gives no {self.nbytes} bytes of pinned memory: {error}") from error
        self.address = round_up(self._pinned.data_ptr())

    def _register(self) -> None:
        from torch.cuda._pin_memory_utils import pin_memory

        try:
            pin_memory(self.address, round_up(self.nbytes, LARGE_PAGE))
        except BaseException as error:
            self.free()
            if isinstance(error, RuntimeError):
                raise BufferMemoryError(f"CUDA does not take {self.nbytes} bytes of ours: {error}") from error
            raise
        self._registered = True


def pinned_refusal(reader: str) -> BufferMemoryError:
    """The error that says why ``reader`` may not get its weights from pinned slots."""
    return BufferMemoryError(
        f"{reader} reads its weights again for every tile of rows, and the GPU's cache does not keep what it reads "
        "from pinned memory, so every read would go out to memory. Use registered slots, or unpack the weights into "
        "GPU memory in a pass of their own first")


def refuse_pinned(reader: str, *weights: Any) -> None:
    """Refuse weights that lie in a pinned buffer of this module. For kernels that read them repeatedly."""
    for tensor in weights if _PINNED else ():
        if tensor is None:
            continue
        place = tensor.data_ptr()
        if any(start <= place < start + nbytes for start, nbytes in _PINNED.items()):
            raise pinned_refusal(reader)


def gpu_reads_system_memory() -> bool:
    """Return whether the first GPU can address memory that CUDA was never told about."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    device, answer = ctypes.c_int(), ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), 0):
        return False
    return cuda.cuDeviceGetAttribute(ctypes.byref(answer), _PAGEABLE_ACCESS, device) == 0 and answer.value == 1


class _DLDevice(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_int32), ("index", ctypes.c_int32)]


class _DLType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p), ("device", _DLDevice), ("ndim", ctypes.c_int32), ("dtype", _DLType),
        ("shape", ctypes.POINTER(ctypes.c_int64)), ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [("tensor", _DLTensor), ("context", ctypes.c_void_p), ("deleter", ctypes.c_void_p)]


_CAPSULE_NAME = b"dltensor"
# Torch looks into these small records when it drops a tensor, so they are never freed.
_KEPT: list[Any] = []


def _tensor_at(address: int, nbytes: int, device_kind: int, device_index: int) -> Any:
    """Wrap memory we own as a tensor, through DLPack: the one public way that takes a bare GPU address."""
    from torch.utils.dlpack import from_dlpack

    shape, strides = (ctypes.c_int64 * 1)(nbytes), (ctypes.c_int64 * 1)(1)
    record = _DLManagedTensor(
        _DLTensor(address, _DLDevice(device_kind, device_index), 1, _DLType(_DL_UINT, 8, 1),
                  ctypes.cast(shape, ctypes.POINTER(ctypes.c_int64)),
                  ctypes.cast(strides, ctypes.POINTER(ctypes.c_int64)), 0),
        None, None,
    )
    _KEPT.append((record, shape, strides))
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype, new_capsule.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return from_dlpack(new_capsule(ctypes.addressof(record), _CAPSULE_NAME, None))
