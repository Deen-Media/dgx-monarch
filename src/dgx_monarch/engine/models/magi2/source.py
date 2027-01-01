"""The weights of a published set as a ``BankSource``: tensors by name, and the experts of some heads as one bank.

Two sources give the same weights and have the same identity, so a clip may go on
with either.

``StreamedBanks``  reads the banks ahead of the GPU into slots, in the order of a plan. The GPU gets the bytes where the
                   drive put them.
``AskedBanks``     reads each bank when it is asked for. It is slow, takes every format that has a reader, and is there
                   to find out whether a wrong clip comes from the slots.

A tensor got by name stays in memory to the end, in both. The plan counts it.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import torch

from ...api.plan import MachinePlan
from ...loop.contract import FusedExpertHead
from ...maths.contract import ExpertBank
from ...planner.reading import fill_order, kept_fills
from ...weights.buffers import SLOT_MEMORY, HostBuffer
from ...weights.fill_stream import FillCounts, FillStream
from ...weights.fills import Fill, fill_of
from ...weights.reader import make_backend
from ...weights.slots import GpuEvent, SlotPool, record_cuda_event
from .published import PublishedWeights
from .published_set import Found, Place, PublishedSet
from .sheet import Magi2Sheet
from .stored_banks import (
    NAMES,
    PLANES,
    SCALE_PLACES,
    LentBank,
    StoredBank,
    decode,
    in_place,
    read_bytes,
    why_not,
)
from .tensors import LAYER, TensorFacts, layer_name, tensor_table

BACKEND = "threads-8"


class PublishedBanks(ABC):
    """What both sources share: the tensors by name, the facts about the banks, and the counters. One thread uses it.

    It implements ``BankSource`` and ``OpenWeights``.
    """

    def __init__(self, folder: str | os.PathLike[str], sheet: Magi2Sheet | None, device: str | torch.device) -> None:
        """Open and check the set. This reads headers and no weight, and may refuse."""
        self._sheet, self._device = sheet or Magi2Sheet(), torch.device(device)
        self._table = tensor_table(self._sheet)
        self._plain = PublishedWeights(folder, self._sheet, self._device)
        self._files: PublishedSet = self._plain.files
        self._named: dict[str, torch.Tensor] = {}
        self._layers: dict[int, StoredBank] = {}
        self._given = 0
        self._closed = False

    @property
    def identity(self) -> str:
        """Which weights these are, whatever way they are read."""
        return self._plain.identity

    @property
    def forms(self) -> Mapping[str, str]:
        """The format of every tensor, by name."""
        return self._plain.forms

    @property
    def held_bytes(self) -> int:
        """What is in memory now: the tensors got by name, and the factors of the experts."""
        factors = (factor for layer in self._layers.values() for factor in layer.factors.values())
        return sum(tensor.nbytes for tensor in (*self._named.values(), *factors))

    @property
    def given_bytes(self) -> int:
        """The bytes of every tensor and every bank that was asked for, each time it was. A bank counts as it is stored."""
        return self._given

    def __getitem__(self, name: str) -> torch.Tensor:
        """Return a tensor that is not part of an expert bank. It is read once and stays.

        A matrix of a layer comes as [1 or classes, width out, width in] and a norm as [1 or classes, width]. Every
        other tensor has the shape that it has in the file, and so has the router, which has a row for each expert.
        """
        self._need_open()
        if name not in self._named:
            self._named[name] = self._plain[name].reshape(_asked(name, self._table[name]))
        found = self._named[name]
        self._given += found.nbytes
        return found

    @abstractmethod
    def bank(self, layer: int, heads: range) -> AbstractContextManager[ExpertBank]:
        """Lend the experts of some neighbouring heads for a ``with`` block. The kernels are queued inside it."""

    def close(self) -> None:
        """Let go of the files and of the memory. A second call does nothing."""
        self._closed = True
        self._named.clear()
        self._layers.clear()
        self._plain.close()

    def _need_open(self) -> None:
        if self._closed:
            raise ValueError("these weights are closed; open them again for another clip")

    def _expert_layers(self) -> list[int]:
        return [layer for layer in range(self._sheet.layers) if not self._sheet.is_dense(layer)]

    def _experts_of(self, layer: int) -> dict[str, Found]:
        if layer not in range(self._sheet.layers) or self._sheet.is_dense(layer):
            raise ValueError(f"layer {layer} has no experts; the layers with experts are {self._expert_layers()}")
        return {name: self._files.tensors[layer_name(layer, f"mlp.moe_mlp.W_{name}")] for name in NAMES}

    def _need_unchanged(self, path: Path) -> None:
        """Refuse a file that is no longer the one whose header was read: its weights would lie in other places."""
        header = self._files.headers[path]
        try:
            now = os.stat(path)
            same = (now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns) == (
                header.file_dev, header.file_ino, header.file_size, header.file_mtime_ns)
        except OSError:
            same = False
        if not same:
            raise ValueError(f"{path.name} has changed since these weights were opened. Open them again and start the "
                             "clip from the beginning")


class StreamedBanks(PublishedBanks):
    """Banks from slots that a ``FillStream`` fills in the order of a plan.

    Slots, factors and the layers that stay live as long as this object, and serve
    one clip after the other. ``start`` begins each clip, also one that goes on
    after a saved step or after a cancel. Then the banks are asked for as
    ``plan`` orders them: every layer with experts in every step, and in it every
    part of this machine's heads, the lowest first.
    """

    def __init__(self, folder: str | os.PathLike[str], sheet: Magi2Sheet | None, device: str | torch.device,
                 plan: MachinePlan, backend: str = BACKEND) -> None:
        """Open the set, read the factors and take the memory of every slot. What cannot be streamed is refused here."""
        super().__init__(folder, sheet, device)
        self._buffers: list[HostBuffer] = []
        self._views: list[torch.Tensor] = []
        self._stream: FillStream | None = None
        self._lent = 0
        try:
            for layer in self._expert_layers():
                self._layers[layer] = in_place(layer, self._experts_of(layer), self._sheet, self._device)
            self._take_plan(plan)
            gpu = self._device.type == "cuda"
            size = max(fill.slot_bytes for fill in self._fills.values())
            for _ in range(plan.slots + len(kept_fills(plan))):
                self._buffers.append(HostBuffer(size, SLOT_MEMORY if gpu else "system"))
                self._views.append(self._buffers[-1].tensor(str(self._device)))
            self._stream = FillStream(make_backend(backend),
                                      SlotPool(self._buffers, record_cuda_event if gpu else _done_already))
        except BaseException:
            self.close()
            raise

    @property
    def held_bytes(self) -> int:
        """The tensors got by name, the factors, and every slot, filled or not."""
        return super().held_bytes + sum(buffer.nbytes for buffer in self._buffers)

    @property
    def counts(self) -> FillCounts:
        """What the reading of the clip that was started last came to."""
        return self._open_stream().counts

    def start(self, steps: int, plan: MachinePlan | None = None) -> None:
        """Begin to read for a clip that has ``steps`` runs of the network before it, without those that it has done.

        Another ``plan`` may give this machine other heads or keep other layers, as long as it fits into the slots
        that are there. What stays and was read already is not read again.
        """
        stream = self._open_stream()
        if steps < 0:
            raise ValueError(f"a clip has no {steps} steps before it")
        if self._lent:
            raise ValueError("the clip before still uses a bank; leave its with block before the next clip starts")
        if plan is not None:
            self._take_plan(plan)
        fills = self._fills
        stream.start((fills[key] for key in fill_order(self._plan, steps)), kept_fills(self._plan))
        # From here on the stream itself notices every change, so a look now leaves no gap behind the look at the headers.
        try:
            for path in self._files.headers:
                self._need_unchanged(path)
        except ValueError:
            self.close()
            raise

    @contextmanager
    def bank(self, layer: int, heads: range) -> Iterator[ExpertBank]:
        """Lend one fill: wait until it is there, and give its slot back when the block ends, also by an error.

        The slot is free again when the GPU has done all that was queued on the
        caller's stream by then. That stream must have waited for every other one
        that read the slot, as ``Maths.experts`` promises. After an error nobody
        knows whether it has, so the whole GPU is waited for.
        """
        stream, part = self._open_stream(), self._part_of(layer, heads)
        lease = stream.take(layer, part)
        self._lent += 1
        bank = None
        try:
            bank = self._bank_in(self._views[lease.slot], self._fills[layer, part], heads)
            self._given += sum(cut.nbytes for cut in self._fills[layer, part].cuts)
            yield bank
        except BaseException:
            self._wait_for_gpu()
            raise
        finally:
            if bank is not None:
                bank.end()
            self._lent -= 1
            stream.release(lease, torch.cuda.current_stream(self._device) if self._device.type == "cuda" else "CPU")

    def close(self) -> None:
        """End the reading, wait for the GPU and free the slots. A second call does nothing."""
        if self._closed:
            return
        if self._lent:
            raise ValueError("a bank is still in use; leave its with block before the weights are closed")
        if self._stream is not None:
            self._stream.stop()
            self._wait_for_gpu()
        self._views.clear()
        for buffer in self._buffers:
            buffer.free()
        self._buffers.clear()
        super().close()

    def _take_plan(self, plan: MachinePlan) -> None:
        """Make the fills of a plan, and refuse one that cannot be read or that the slots cannot hold."""
        layers, heads = self._expert_layers(), range(plan.first_part, plan.first_part + plan.parts)
        if sorted(plan.resident_layers + plan.streamed_layers) != layers:
            raise ValueError(f"the plan reads the layers {sorted(plan.resident_layers + plan.streamed_layers)}, and the "
                             f"layers with experts are {layers}")
        if heads.stop > self._sheet.expert_heads:
            raise ValueError(f"the plan gives this machine the heads {heads.start} to {heads.stop - 1}, and a layer has "
                             f"{self._sheet.expert_heads}")
        each = plan.parts_per_read or plan.parts
        parts = {heads[first:first + each]: part for part, first in enumerate(range(0, len(heads), each))}
        fills = {(layer, part): self._fill(layer, part, some) for layer in layers for some, part in parts.items()}
        kept = kept_fills(plan)
        room = (len(self._buffers) or plan.slots + len(kept)) - len(kept)  # slots for the fills that take turns
        turning = len(fills) - len(kept)
        if room < min(1, turning):
            raise ValueError(f"{len(kept)} fills stay and {turning} take turns, which needs {len(kept) + 1} slots or more, "
                             f"and there are {len(kept) + room}. Keep fewer layers, or open the weights with this plan")
        if 0 < turning < room:
            raise ValueError(f"{turning} fills cannot take turns in {room} slots: a fill would be due again before its "
                             f"slot is free. Plan at most {turning} slots, or keep every layer")
        if self._buffers and (size := max(fill.slot_bytes for fill in fills.values())) > self._buffers[0].nbytes:
            raise ValueError(f"a fill of this plan needs a slot of {size} bytes, and the slots have "
                             f"{self._buffers[0].nbytes}. Open the weights with this plan")
        self._plan, self._parts, self._fills = plan, parts, fills

    def _fill(self, layer: int, part: int, heads: range) -> Fill:
        cuts = self._layers[layer].places(heads, self._sheet.experts).values()
        return fill_of(layer, part, [(place.file, start, count) for place, start, count in cuts], SCALE_PLACES)

    def _part_of(self, layer: int, heads: range) -> int:
        self._experts_of(layer)
        if heads not in self._parts:
            raise ValueError(f"the heads {heads.start} to {heads.stop - 1} are no fill of this plan. Its fills have the "
                             f"heads {', '.join(f'{some.start} to {some.stop - 1}' for some in self._parts)}")
        return self._parts[heads]

    def _bank_in(self, slot: torch.Tensor, fill: Fill, heads: range) -> LentBank:
        """The views of one fill. Each keeps the odd start that it has in the file."""
        layer = self._layers[fill.layer]
        planes = {}
        for (plane, (name, part)), cut in zip(PLANES.items(), fill.cuts, strict=True):
            shape = (len(heads) * self._sheet.experts, *layer.found[name].parts[part].entry.shape[1:])
            planes[plane] = slot[cut.at:cut.at + cut.nbytes].view(shape)
        factors = {name: factor[heads.start:heads.stop] for name, factor in layer.factors.items()}
        return LentBank(fill.layer, heads, layer.form, factors, lambda: planes,
                        partial(decode, layer.found, planes, factors, self._device))

    def _open_stream(self) -> FillStream:
        self._need_open()
        if self._stream is None:
            raise ValueError("these weights were not opened to their end")
        return self._stream

    def _wait_for_gpu(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)


class AskedBanks(PublishedBanks):
    """Banks that are read when they are asked for, in any order and for any neighbouring heads.

    ``plain`` unpacks a head with ``PublishedWeights``. ``planes`` are read with
    ordinary reads into memory of their own. So neither shares a step with the
    slots but the headers.
    """

    def __init__(self, folder: str | os.PathLike[str], sheet: Magi2Sheet | None = None,
                 device: str | torch.device = "cpu") -> None:
        """Open the set, and read the factors of the banks that the kernels could read in place."""
        super().__init__(folder, sheet, device)
        try:
            for layer in self._expert_layers():
                found = self._experts_of(layer)
                if why_not(layer, found) is None:
                    self._layers[layer] = in_place(layer, found, self._sheet, self._device)
        except BaseException:
            self.close()
            raise

    @contextmanager
    def bank(self, layer: int, heads: range) -> Iterator[ExpertBank]:
        """Lend the experts of some neighbouring heads. Nothing is read before ``plain`` or ``planes`` is asked for."""
        self._need_open()
        found, known = self._experts_of(layer), self._layers.get(layer)
        if not 0 <= heads.start < heads.stop <= self._sheet.expert_heads or heads.step != 1:
            raise ValueError(f"{heads} are no neighbouring heads of the {self._sheet.expert_heads} of a layer")

        def plain(head: int) -> FusedExpertHead:  # never given back: its memory goes when the caller lets go of it
            return self._plain.fused_expert_head(layer, heads[head])

        def planes() -> dict[str, torch.Tensor]:
            if known is None:
                return {}  # no kernel reads such a bank where it lies, and the plain maths need no planes
            return {name: self._plane(place, start, count)
                    for name, (place, start, count) in known.places(heads, self._sheet.experts).items()}

        factors = {} if known is None else {
            name: factor[heads.start:heads.stop] for name, factor in known.factors.items()}
        bank = LentBank(layer, heads, known.form if known else "unpacked", factors, planes, plain)
        self._given += (sum(count for _, _, count in known.places(heads, self._sheet.experts).values()) if known else
                        sum(place.entry.nbytes for each in found.values() for place in each.parts.values())
                        * len(heads) // self._sheet.expert_heads)
        try:
            yield bank
        finally:
            bank.end()

    def _plane(self, place: Place, start: int, count: int) -> torch.Tensor:
        self._need_unchanged(place.file)
        return read_bytes(place.file, start, count).view(-1, *place.entry.shape[1:]).to(self._device)


def _asked(name: str, facts: TensorFacts) -> tuple[int, ...]:
    """The shape in which a forward pass takes a tensor: the matrices and norms of a layer with the classes in front."""
    if facts.part != LAYER or not name.endswith(".weight") or name.endswith("router.weight"):
        return facts.shape
    first, *rest = facts.shape
    return (facts.blocks, first // facts.blocks, *rest)


class _Passed:
    """The event of a stream that is done with each work before the next is asked for."""

    def query(self) -> bool:
        return True


def _done_already(stream: Any) -> GpuEvent:
    return _Passed()
