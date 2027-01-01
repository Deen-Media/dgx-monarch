"""The link over torch.distributed with gloo, for tests and machines without a GPU."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist

from .base import Link, LinkError, WorldSizeError, swap_pieces


class CpuLink(Link):
    """Several CPU processes. Everything travels as bytes, so any dtype arrives unchanged.

    A rank that fails or ends in the middle of an exchange shows as a
    ``LinkError`` on the others, at the latest after the timeout.
    """

    def __init__(self, rank: int, world: int, meeting_point: str, timeout_s: float = 120.0) -> None:
        """Join ``world`` processes at ``meeting_point``, a torch.distributed init_method URL.

        A rank that does not answer within ``timeout_s`` ends the call with an error.
        """
        super().__init__(rank, world)
        if dist.is_initialized():
            raise LinkError("this process already belongs to a group of ranks")
        try:
            dist.init_process_group(
                "gloo", init_method=meeting_point, rank=rank, world_size=world, timeout=timedelta(seconds=timeout_s)
            )
        except RuntimeError as error:
            raise LinkError(f"{world} ranks did not meet within {timeout_s:g} seconds: {error}") from error
        try:
            self._check_everyone_agrees()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Leave the group."""
        if dist.is_initialized():
            dist.destroy_process_group()

    def gather_notes(self, mine: bytes) -> list[bytes]:
        """Exchange the lengths first, then the notes, filled up to the longest."""
        size = torch.tensor([len(mine)], dtype=torch.int64)
        sizes = [torch.zeros_like(size) for _ in range(self.world)]
        with self._named_failure():
            dist.all_gather(sizes, size)
        longest = max(1, *(int(each) for each in sizes))
        note = torch.frombuffer(bytearray(mine.ljust(longest, b"\0")), dtype=torch.uint8)
        notes = [torch.empty_like(note) for _ in range(self.world)]
        with self._named_failure():
            dist.all_gather(notes, note)
        return [each.numpy().tobytes()[: int(length)] for each, length in zip(notes, sizes, strict=True)]

    def _check_everyone_agrees(self) -> None:
        """Meet once, so a missing rank shows here and not in the first layer."""
        seen = torch.ones(1, dtype=torch.int64)
        with self._named_failure():
            dist.all_reduce(seen)
        if int(seen) != self.world:
            raise WorldSizeError(f"{int(seen)} ranks answered, {self.world} were expected")

    @contextmanager
    def _named_failure(self) -> Iterator[None]:
        """Turn whatever gloo raises in the middle of an exchange into a ``LinkError``."""
        try:
            yield
        except RuntimeError as error:
            raise LinkError(f"rank {self.rank} lost the exchange with the other ranks: {error}") from error

    def _gather(self, mine: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
        whole = mine.new_empty((sum(rows), *mine.shape[1:]))
        for source, part in enumerate(whole.split(list(rows))):
            if source == self.rank:
                part.copy_(mine)
            if part.numel():
                with self._named_failure():
                    dist.broadcast(_as_bytes(part), src=source)
                self.received_bytes += part.nbytes if source != self.rank else 0
        return whole

    def _swap(self, mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int], back: bool) -> torch.Tensor:
        send = [piece.contiguous() for piece in swap_pieces(mine, rows, heads, back)]
        row_counts = [rows[self.rank]] * self.world if back else list(rows)
        head_counts = list(heads) if back else [heads[self.rank]] * self.world
        receive = [
            mine.new_empty((row_count, head_count, *mine.shape[2:]))
            for row_count, head_count in zip(row_counts, head_counts, strict=True)
        ]
        arrived = torch.empty(sum(piece.nbytes for piece in receive), dtype=torch.uint8)
        with self._named_failure():
            dist.all_to_all_single(
                arrived,
                torch.cat([_as_bytes(piece) for piece in send]),
                output_split_sizes=[piece.nbytes for piece in receive],
                input_split_sizes=[piece.nbytes for piece in send],
            )
        for piece, data in zip(receive, arrived.split([piece.nbytes for piece in receive]), strict=True):
            _as_bytes(piece).copy_(data)
        self.received_bytes += arrived.nbytes - receive[self.rank].nbytes
        return torch.cat(receive, dim=1 if back else 0)


def _as_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """View a contiguous tensor as its raw bytes, sharing the memory."""
    if tensor.numel() == 0:
        return torch.empty(0, dtype=torch.uint8)
    return tensor.reshape(-1).view(torch.uint8)
