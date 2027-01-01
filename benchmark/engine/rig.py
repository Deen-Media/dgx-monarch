"""The Layer Rig: one Spark's share of a step, with real buffers, reading and cable traffic.

Every layer mixes the residual streams, runs its dense products, gathers keys
and values and runs attention. An expert layer then swaps heads, runs its
experts a few whole heads at a time from a slot or from memory, and swaps back.
The numbers are random and mean nothing; the amounts of work and memory are real.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from dgx_monarch.engine.weights.buffers import SLOT_MEMORY, HostBuffer
from dgx_monarch.engine.weights.reader import Backend, DirectFile, LayerStream
from dgx_monarch.engine.weights.slots import SlotPool, record_cuda_event

from .kernel_table import RigKernel, layer_weights, result_scales
from .lanes import layer_pieces, no_kernel_event
from .loads import make_choice, make_share
from .shapes import WAITING, RigShape

MIX_ROWS, DENSE_ROWS = 4096, 4096  # rows per call
TAKE_TIMEOUT_S = 600.0


@dataclass(frozen=True)
class RigSetting:
    """What can be changed between two runs of one shape."""

    attention: RigKernel
    experts: RigKernel
    load: str = "uneven"
    heads_per_piece: int = 1
    memory: str = SLOT_MEMORY
    drive: bool = True
    seed: int = 1


class NoCable:
    """Stands in for the other Spark when the cable is off: right shapes, zeros in the other's place."""

    def __init__(self, rank: int) -> None:
        self.rank, self.world = rank, 2

    def gather_rows(self, mine: Tensor, rows: Sequence[int]) -> Tensor:
        """Return all rows, of which only ours are real."""
        whole = mine.new_zeros((sum(rows), *mine.shape[1:]))
        whole[self._part(rows)] = mine
        return whole

    def swap_heads(self, mine: Tensor, rows: Sequence[int], heads: Sequence[int], back: bool = False) -> Tensor:
        """Return the swapped shape, of which only our block is real."""
        if back:
            whole = mine.new_zeros((rows[self.rank], sum(heads), *mine.shape[2:]))
            whole[:, self._part(heads)] = mine[self._part(rows)]
        else:
            whole = mine.new_zeros((sum(rows), heads[self.rank], *mine.shape[2:]))
            whole[self._part(rows)] = mine[:, self._part(heads)]
        return whole

    def most(self, value: int) -> int:
        """Return the value: there is nobody to ask."""
        return value

    def _part(self, parts: Sequence[int]) -> slice:
        start = sum(parts[:self.rank])
        return slice(start, start + parts[self.rank])


class PartClock:
    """Times the parts of a step on the GPU's own clock, without making the host wait between them."""

    def __init__(self, device: torch.device) -> None:
        self._on_gpu = device.type == "cuda"
        self._marks: list[tuple[str, Any]] = []

    def mark(self, part: str) -> None:
        """Say that everything queued from here on belongs to ``part``."""
        if self._on_gpu:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self._marks.append((part, event))
        else:
            self._marks.append((part, time.perf_counter()))

    def read(self) -> dict[str, float]:
        """Return the seconds of each part and start afresh. Call it once the GPU is idle."""
        self.mark("end")
        if self._on_gpu:
            torch.cuda.current_stream().synchronize()
        sums: dict[str, float] = {}
        for (part, start), (_, end) in zip(self._marks, self._marks[1:], strict=False):
            seconds = start.elapsed_time(end) / 1000 if self._on_gpu else end - start
            sums[part] = sums.get(part, 0.0) + seconds
        self._marks = []
        return sums


class LayerRig:
    """Holds every buffer of one Spark's share and runs steps with them."""

    def __init__(self, shape: RigShape, setting: RigSetting, link: Any, file: DirectFile, backend: Backend,
                 device: str = "cuda", layers: int | None = None) -> None:
        if shape.heads_each % setting.heads_per_piece:
            raise ValueError(f"{setting.heads_per_piece} heads per piece do not divide {shape.heads_each} heads")
        setting.experts.card.check_slots(setting.memory)
        self.shape, self.setting, self.link = shape, setting, link
        self.device = torch.device(device)
        self.layers = layers or shape.layers
        self._plan = shape.expert_plan()
        # A shortened step reads only the layers it runs, or the reader would wait at another one.
        used = sum(place is not None for layer, place in self._plan.items() if layer < self.layers)
        self._pieces = layer_pieces(file.nbytes, shape.layer_bytes, used, again=True) if used else []
        self._file, self._backend = file, backend
        self._buffers: list[HostBuffer] = []
        self._stream: LayerStream | None = None
        try:
            self._allocate()
        except BaseException:
            self.close()
            raise

    def _allocate(self) -> None:
        shape, device, setting = self.shape, self.device, self.setting
        torch.manual_seed(setting.seed)
        own = shape.rows[self.link.rank]
        half = torch.bfloat16
        product = shape.inner * shape.width * 2
        self._dense = [torch.empty((shape.inner, shape.width), dtype=half, device=device)
                       .normal_(0.0, shape.width ** -0.5) for _ in range(math.ceil(shape.dense_bytes / product))]
        self._resident = {layer: self._random_bytes(shape.layer_bytes)
                          for layer, place in self._plan.items() if place is None}
        for _ in range(shape.slots):  # one by one, so that ``close`` frees those that were had before an error
            self._buffers.append(HostBuffer(shape.layer_bytes, setting.memory))
        self._on_gpu = {buffer.address: buffer.tensor(str(device)) for buffer in self._buffers}
        self._streams = torch.randn((shape.streams, own, shape.width), dtype=torch.float32, device=device)
        self._turn = torch.linalg.qr(torch.randn(shape.streams, shape.streams))[0].to(device)
        self._middle = torch.zeros((4, own, shape.inner), dtype=half, device=device)
        self._summed = torch.zeros((shape.tokens, shape.heads_each, shape.expert_width), dtype=torch.float32,
                                   device=device)
        self._sink = torch.randn(shape.query_heads, device=device)
        self._router = torch.randn((shape.experts_per_head, shape.expert_width), device=device).to(half)
        self._scales = result_scales(shape, device)
        self._choice = make_choice(setting.load, shape.heads_each, shape.tokens, shape.experts_per_head,
                                   shape.chosen, setting.seed, device)
        self._share = make_share(self._choice, setting.seed)
        self._attention: Callable[..., Tensor] = setting.attention.build(shape, setting.heads_per_piece,
                                                                             device)
        self._experts: Callable[..., Tensor] = setting.experts.build(shape, setting.heads_per_piece, device)
        if setting.drive and self._pieces:
            events = record_cuda_event if device.type == "cuda" else no_kernel_event
            self._stream = LayerStream(self._file, self._backend, SlotPool(self._buffers, events), self._pieces)
            self._stream.start()
        else:
            for buffer, piece in zip(self._buffers, self._pieces, strict=False):
                self._backend.read(self._file, piece.offset, buffer.address, piece.nbytes)

    def _random_bytes(self, count: int) -> Tensor:
        return torch.empty(count, dtype=torch.uint8, device=self.device).random_(0, 256)

    def step(self) -> dict[str, Any]:
        """Run one step. Returns its wall time, the GPU time of each part, and how long Python waited for reads.

        The part ``WAITING`` lies between two GPU events with no work between them. It is the time in which the
        GPU stood still for a read. While the GPU is behind Python it is about zero, however long Python waits.
        """
        clock, waited, before = PartClock(self.device), 0.0, time.perf_counter()
        for layer in range(self.layers):
            self._attention_half(layer, clock)
            if layer in self._plan:
                waited += self._expert_half(layer, clock)
        parts = clock.read()
        wall = time.perf_counter() - before
        return {"seconds": wall, "parts": parts, "host_waited_for_reads": waited}

    def _attention_half(self, layer: int, clock: PartClock) -> None:
        shape, rows = self.shape, self.shape.rows
        clock.mark("streams")
        source = self._mix(0)
        clock.mark("dense")
        for number in range(shape.products_per_layer // 2):
            self._product(source, layer * shape.products_per_layer + number, self._middle[number % 4])
        own = source.shape[0]
        query = self._middle[0].view(own, shape.query_heads, shape.head_size)
        wide = shape.key_heads * shape.head_size
        key, value = (self._middle[1][:, start:start + wide].reshape(own, shape.key_heads, shape.head_size)
                      for start in (0, wide))
        clock.mark("cable")
        key, value = self.link.gather_rows(key, rows), self.link.gather_rows(value, rows)
        clock.mark("attention")
        result = self._attention(query, key, value, self._sink)
        clock.mark("dense")
        source = result.reshape(own, shape.inner)[:, :shape.width]
        for number in range(shape.products_per_layer // 2, shape.products_per_layer):
            self._product(source, layer * shape.products_per_layer + number, self._middle[number % 4])

    def _expert_half(self, layer: int, clock: PartClock) -> float:
        shape, rows = self.shape, self.shape.rows
        heads = (shape.heads_each, shape.heads_each)
        clock.mark("streams")
        self._mix(1)
        own = rows[self.link.rank]
        mine = self._middle[2].view(own, shape.expert_heads, shape.expert_width)
        clock.mark("cable")
        whole = self.link.swap_heads(mine, rows, heads)
        clock.mark(WAITING)
        before = time.perf_counter()
        data, give_back = self._weights_of(layer)
        waited = time.perf_counter() - before
        clock.mark("experts")
        weights = layer_weights(shape, data, self._scales)
        step = self.setting.heads_per_piece
        for head in range(0, shape.heads_each, step):
            inputs = whole[:, head:head + step].transpose(0, 1).contiguous()
            self._route(inputs)
            result = self._experts(inputs, self._choice[head:head + step], self._share[head:head + step],
                                   weights.part(head * shape.experts_per_head, step * shape.experts_per_head))
            self._summed[:, head:head + step] = result.transpose(0, 1)
        give_back()
        rounded = self._summed.to(torch.bfloat16)
        clock.mark("cable")
        returned = self.link.swap_heads(rounded, rows, heads, back=True)
        clock.mark("streams")
        self._streams[1].mul_(0.5).add_(returned.reshape(own, shape.inner)[:, :shape.width], alpha=0.5)
        return waited

    def _weights_of(self, layer: int) -> tuple[Tensor, Callable[[], None]]:
        """Return a layer's bytes, and what to call once its last kernel is queued."""
        place = self._plan[layer]
        if place is None:
            return self._resident[layer], lambda: None
        if self._stream is None:
            return self._on_gpu[self._buffers[place % len(self._buffers)].address], lambda: None
        stream = self._stream
        lease = stream.take(self._pieces[place].key, TAKE_TIMEOUT_S)
        queue = torch.cuda.current_stream() if self.device.type == "cuda" else None
        return self._on_gpu[stream.buffer(lease).address], lambda: stream.release(lease, queue)

    def _mix(self, source: int) -> Tensor:
        """Turn the residual streams into each other in FP32, and return one of them in BF16."""
        for start in range(0, self._streams.shape[1], MIX_ROWS):
            part = self._streams[:, start:start + MIX_ROWS]
            part.copy_(torch.tensordot(self._turn, part, dims=1))
        return self._streams[source].to(torch.bfloat16)

    def _product(self, source: Tensor, number: int, out: Tensor) -> None:
        weight = self._dense[number % len(self._dense)]
        for start in range(0, source.shape[0], DENSE_ROWS):
            torch.matmul(source[start:start + DENSE_ROWS], weight.T, out=out[start:start + DENSE_ROWS])

    def _route(self, inputs: Tensor) -> None:
        """Do a router's work. The choices it finds are dropped, because the load is given."""
        for head in inputs:
            torch.softmax((head @ self._router.T).float().topk(self.shape.chosen, dim=-1).values, dim=-1)

    def reads(self) -> list[Any]:
        """Return every layer read so far."""
        return list(self._stream.samples) if self._stream is not None else []

    def raise_error(self) -> None:
        """Raise what ended the reading early. A read ahead that failed is otherwise told by the next step only."""
        if self._stream is not None:
            self._stream.raise_error()

    def close(self) -> None:
        """Stop reading, wait for the GPU, and free the slots."""
        if self._stream is not None:
            self._stream.stop()
            self._stream = None
        if self.device.type == "cuda" and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        self._on_gpu = {}
        for buffer in self._buffers:
            buffer.free()
        self._buffers = []
