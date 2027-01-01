"""Experts of a real published 4-bit file for A14: direct reads into a slot, and the other ways to hand them to a kernel."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from dgx_monarch.engine.kernels.bank_views import weights_of
from dgx_monarch.engine.kernels.expert_groups import GroupedWeights
from dgx_monarch.engine.kernels.experts_bf16 import Weights
from dgx_monarch.engine.kernels.unpack import Pass
from dgx_monarch.engine.weights.buffers import ALIGN, HostBuffer, round_up
from dgx_monarch.engine.weights.reader import Backend, DirectFile
from dgx_monarch.safetensors_header import TensorDescriptor, read_safetensors_header

from .kernel_cases import PUBLISHED, free_unfinished, from_published

BANKS = {"gate_up": ".W_gate_up", "down": ".W_down"}
PARTS = {"": (".weight", "U8"), "_scale": (".weight_scale", "F8_E4M3")}
FACTOR = ".weight_scale_2"


@dataclass
class Bank:
    """Some heads of a bank: planes ``[experts, rows, bytes]`` and factors ``[heads, experts]``, as ``weights_of`` takes them.

    ``form`` is the byte order of the planes, ``buffer`` the slot they lie in.
    """

    form: str
    planes: dict[str, Tensor]
    factors: dict[str, Tensor]
    buffer: HostBuffer | None = None

    def head(self, number: int) -> Weights:
        """What the kernels take for one head."""
        if self.form == PUBLISHED:
            return weights_of(self.form, self.planes, self.factors, number)
        experts = self.factors["down"].shape[1]
        own = {name: plane[number * experts:(number + 1) * experts] for name, plane in self.planes.items()}
        rows = {name: factor[number][:, None].repeat(1, own[name].shape[1]) for name, factor in self.factors.items()}
        return Weights(self.form, own["gate_up"], rows["gate_up"], own["down"], rows["down"], own["gate_up_scale"],
                       own["down_scale"])

    def starts(self) -> dict[str, int]:
        """How many bytes after a multiple of 16 each plane begins."""
        return {name: plane.data_ptr() % 16 for name, plane in self.planes.items()}

    def nbytes(self) -> int:
        """Bytes of all planes."""
        return sum(plane.numel() for plane in self.planes.values())

    def on_cpu(self) -> dict[str, Tensor]:
        """The same bytes as the CPU sees them, for the slow reader."""
        if self.buffer is None:
            return {name: plane.cpu() for name, plane in self.planes.items()}
        every = self.buffer.tensor("cpu")
        return {name: every[plane.data_ptr() - self.buffer.address:][:plane.numel()].view(plane.shape)
                for name, plane in self.planes.items()}


def find_bank(tensors: Mapping[str, TensorDescriptor]) -> dict[str, TensorDescriptor]:
    """The four planes and two factors of the one expert bank in a file's header."""
    found = {}
    for name, bank in BANKS.items():
        for part, (ending, kind) in {**PARTS, FACTOR: (FACTOR, "F32")}.items():
            own = [one for full, one in tensors.items() if full.endswith(bank + ending)]
            if len(own) != 1 or own[0].dtype != kind:
                raise ValueError(f"the file needs one tensor {bank}{ending} of {kind}; give a file with an expert layer "
                                 "of a published 4-bit set whose scales lie in tiles")
            found[name + part] = own[0]
    return found


def read_bank(path: Path, first_head: int, heads: int, experts: int, backend: Backend, memory: str,
              device: str) -> Bank:
    """Read some heads with direct reads into one slot. Every plane keeps the start within a block that it has in the file."""
    header = read_safetensors_header(path)
    found = find_bank(header.tensors)
    cuts, size = {}, 0
    for name in (name + part for name in BANKS for part in PARTS):
        whole = found[name]
        each = whole.nbytes // whole.shape[0]
        start, length = whole.start + first_head * experts * each, heads * experts * each
        before = start % ALIGN
        block, nbytes = start - before, round_up(before + length)
        cuts[name] = (block, nbytes, size, before, length, (heads * experts, *whole.shape[1:]))
        size += nbytes
    buffer = HostBuffer(size, memory)
    planes = {}
    try:
        with DirectFile(path) as file:
            for name, (block, nbytes, at, before, length, shape) in cuts.items():
                end = min(nbytes, file.nbytes // ALIGN * ALIGN - block)
                if end < before + length:
                    raise ValueError(f"{name} ends in the last part of the file, which a direct read of whole blocks "
                                     "does not reach; take other heads")
                backend.read(file, block, buffer.address + at, end)
                planes[name] = buffer.tensor(device)[at + before:at + before + length].view(shape)
        factors = {}
        with open(path, "rb") as plain:
            for name in BANKS:
                plain.seek(found[name + FACTOR].start)
                every = torch.frombuffer(bytearray(plain.read(found[name + FACTOR].nbytes)), dtype=torch.float32)
                factors[name] = every.view(-1, experts)[first_head:first_head + heads].to(device)
    except BaseException:
        buffer.free()
        raise
    return Bank(PUBLISHED, planes, factors, buffer)


def aligned(bank: Bank, form: str, memory: str | None, device: str) -> Bank:
    """A copy whose planes begin at multiples of 4096: in a slot, or in the GPU's own memory without ``memory``.

    In the form ``fp4`` the numbers are put in the order that the kernels read before they knew published files.
    A slot that cannot be filled is freed here, because the caller never gets it.
    """
    sizes = [round_up(plane.numel()) for plane in bank.planes.values()]
    buffer = None if memory is None else HostBuffer(sum(sizes), memory)
    try:
        room = (torch.empty(sum(sizes) + ALIGN, dtype=torch.uint8, device=device) if buffer is None else
                buffer.tensor(device))
        return Bank(form, _copied(bank, form, room, sizes), bank.factors, buffer)
    except BaseException:
        free_unfinished([] if buffer is None else [buffer], device)
        raise


def _copied(bank: Bank, form: str, room: Tensor, sizes: Sequence[int]) -> dict[str, Tensor]:
    """The planes of ``bank`` in ``room``, one after the other, each at a multiple of 4096 bytes."""
    at, planes = -room.data_ptr() % ALIGN, {}
    for (name, plane), size in zip(bank.planes.items(), sizes, strict=True):
        planes[name] = room[at:at + plane.numel()].view(plane.shape)
        at += size
    for first in range(0, len(planes["down"]), 64):  # a few experts at a time, since the way there needs room
        part = slice(first, first + 64)
        for name in BANKS:
            pair = bank.planes[name][part], bank.planes[f"{name}_scale"][part]
            codes, scales = pair if form == bank.form else from_published(*pair)
            planes[name][part].copy_(codes)
            planes[f"{name}_scale"][part].copy_(scales)
    return planes


@dataclass(frozen=True)
class CopiedFirst(GroupedWeights):
    """Every group is copied to an aligned GPU buffer on the stream that unpacks it, and unpacked from there."""

    def opening(self, weights: Tensor, blocks: Tensor | None, levels: Tensor | None, scale: Tensor, place: Tensor,
                new_scale: Tensor) -> Pass:
        """The usual pass over the copy, with the copy in front of each start."""
        if blocks is None:
            raise ValueError("only 4-bit weights with block scales are copied first")
        rows = place.shape[0]
        sources = weights.view(-1, weights.shape[-1]), blocks.view(-1, blocks.shape[-1])
        copies = tuple(torch.empty(rows, one.shape[1], dtype=one.dtype, device=one.device) for one in sources)
        inner = super().opening(*copies, levels, scale[:0].new_ones(rows), place, new_scale)
        return _CopyPass(inner.kernel, inner.arguments, inner.options, inner.rows, inner.across,
                         sources=sources, copies=copies)


@dataclass(frozen=True)
class _CopyPass(Pass):
    sources: tuple[Tensor, ...] = ()
    copies: tuple[Tensor, ...] = ()

    def bound(self) -> Any:
        unpack = super().bound()

        def start(blocks: int, first: int, stream: Any = None) -> None:
            rows = blocks // self.across * self.rows
            with torch.cuda.stream(stream):
                for source, copy in zip(self.sources, self.copies, strict=True):
                    copy[:rows].copy_(source[first:first + rows], non_blocking=True)
            unpack(blocks, 0, stream=stream)

        return start
