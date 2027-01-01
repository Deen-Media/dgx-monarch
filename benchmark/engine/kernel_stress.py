"""The kernels A9 and A10 repeat, a second stream that keeps the GPU busy, and overwritten memory."""
from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from types import TracebackType

import torch
from torch import Tensor

from dgx_monarch.engine.kernels import attention_bf16, attention_int8
from dgx_monarch.engine.kernels.expert_groups import Grouping

from . import kernel_cases as cases
from .expert_layer import FORMS, GROUPED, Layer, LayerCase

ATTENTION = {"attention-16-bit": attention_bf16.attend, "attention-8-bit": attention_int8.attend}
IN_GROUPS = "-in-groups"  # unpacked a few experts at a time, with two buffers and so with two streams
NAMES = (*ATTENTION, *(f"experts-{form}" for form in FORMS), *(f"experts-{form}{IN_GROUPS}" for form in GROUPED))
GIB = 1 << 30


@dataclass(frozen=True)
class Subject:
    """One kernel with fixed inputs.

    ``slot`` are the tensors the engine would read into a slot, ``written`` the
    buffers that live between two runs and that every run has to fill again.
    """

    name: str
    run: Callable[[], tuple[Tensor, ...]]
    slot: tuple[Tensor, ...]
    written: tuple[Tensor, ...] = field(default=())


def layer_case(name: str, tokens: int, seed: int = 0) -> LayerCase:
    """The layer of experts that a name stands for, with one head a piece and the uneven load."""
    form = name.removeprefix("experts-")
    return LayerCase(form.removesuffix(IN_GROUPS), tokens, 1, "uneven", seed,
                     groups=Grouping(buffers=2) if form.endswith(IN_GROUPS) else None)


def planned_bytes(name: str, tokens: int, rows: int) -> float:
    """Memory of a subject with its result, one copy of the result, and the slot's master copy."""
    if name in ATTENTION:
        return 2.5 * cases.attention_bytes(rows, tokens)
    memory = layer_case(name, tokens).memory()
    return sum(memory.values()) + memory["weights"] + 2 * memory["results"]


def free_block_bytes(name: str, tokens: int, rows: int) -> int:
    """Size of the block that holds everything a run allocates for itself: results, rounded copies, sorting."""
    if name in ATTENTION:
        return round(1.5 * cases.attention_bytes(rows, tokens)) + GIB // 4
    return layer_case(name, tokens).memory()["sorting"] + GIB


def expected_seconds(name: str, tokens: int, rows: int) -> float:
    """A cautious guess at one run with another stream at work, for the time limit only."""
    if name in ATTENTION:
        flop = attention_bf16.attention_flop(rows, tokens, cases.QUERY_HEADS, cases.HEAD_SIZE)
        return 0.2 + flop / (70e12 if name.endswith("8-bit") else 35e12)
    return 0.5 + layer_case(name, tokens).rows * 6.291e6 / 35e12


def subject(name: str, tokens: int, rows: int, seed: int, device: str) -> Subject:
    """Build a subject: attention of ``rows`` over ``tokens`` keys, or one layer of experts with an uneven load."""
    if name in ATTENTION:
        attend = ATTENTION[name]
        inputs = cases.attention_inputs(rows, tokens, seed, device)
        return Subject(name, lambda: attend(*inputs.rows(0, rows)), (inputs.key, inputs.value))
    return layer_subject(layer_case(name, tokens, seed), device)


def layer_subject(case: LayerCase, device: str) -> Subject:
    """One layer of experts as a subject."""
    layer = Layer(case, device)
    return Subject(f"experts-{case.form}", lambda: (layer(),), tuple(layer.packed.tensors.values()), layer.written())


PATTERNS = (0x2D, 0x3B)  # repeated, each is a wrong but finite number in every type


def garbage(tensors: tuple[Tensor, ...], pattern: int = PATTERNS[0]) -> None:
    """Overwrite every byte on the current stream."""
    for tensor in tensors:
        tensor.view(torch.uint8).fill_(pattern)


def overwrite_free_memory(device: str, size: int, pattern: int) -> None:
    """Make one overwritten block the only free memory torch holds, so that the next run is given it.

    Without emptying the cache first, a run would get back the very block that held its last, right result.
    """
    if not device.startswith("cuda"):
        return
    torch.cuda.empty_cache()
    block = torch.empty(size, dtype=torch.uint8, device=device)
    block.fill_(pattern)
    del block


def forget(chosen: Subject, device: str, free_block: int, number: int) -> None:
    """Overwrite all that run ``number`` has to write, in turn with one and with another pattern.

    A stage that did not run then leaves the pattern and not the last result. Because the pattern changes,
    a place that no run ever writes shows as well.
    """
    pattern = PATTERNS[number % len(PATTERNS)]
    garbage(chosen.written, pattern)
    overwrite_free_memory(device, free_block, pattern)


class BusyStream:
    """A second thread that keeps a second GPU stream working: products and large copies in turn."""

    def __init__(self, device: str, size: int = GIB // 2) -> None:
        self._device, self._size = device, size
        self._over = threading.Event()
        self._thread = threading.Thread(target=self._work, name="busy-stream", daemon=True)
        self.rounds = 0
        self.error: BaseException | None = None

    def __enter__(self) -> BusyStream:
        self._thread.start()
        return self

    def __exit__(self, kind: type[BaseException] | None, value: BaseException | None,
                 trace: TracebackType | None) -> None:
        self._over.set()
        self._thread.join(timeout=60)
        if self.error is not None and value is None:
            raise RuntimeError("the busy stream failed") from self.error

    def _work(self) -> None:
        try:
            stream = torch.cuda.Stream(device=self._device)
            with torch.no_grad(), torch.cuda.stream(stream):
                first = torch.ones(self._size, dtype=torch.uint8, device=self._device)
                second = torch.empty_like(first)
                square = torch.randn(4096, 4096, dtype=torch.bfloat16, device=self._device)
                while not self._over.is_set():
                    for _ in range(4):
                        second.copy_(first)
                        first.copy_(second)
                        square @ square
                    stream.synchronize()  # bounds the queue
                    self.rounds += 1
        except BaseException as error:  # handed to the measuring thread
            self.error = error
