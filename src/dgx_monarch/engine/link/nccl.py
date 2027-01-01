"""The link over NCCL: gather rows and swap heads between GPUs, with unequal parts.

Both calls queue their work and return at once. The result may be used by
kernels on the stream that was current at the call; the host must not read it
before that stream has been synchronized.

Two routes carry a gather. ``pairs`` sends each part straight into its place.
``collective`` pads the parts to one size and uses NCCL's own gather, which
spreads over both rails by itself. The cable measurement times both.
"""
from __future__ import annotations

import fcntl
import ipaddress
import os
import socket
import struct
from collections.abc import Callable, Mapping, Sequence
from datetime import timedelta
from types import TracebackType
from typing import Any

import torch
import torch.distributed as dist

from ...config import FABRIC_PROFILES, fixup_fabric_ifaces
from ...fabric_rails import detect_roce_rails
from .peers import PeerWatch, meet

ROUTES = ("pairs", "collective")
PROFILE = "dgx-spark-pair"
_SIOCGIFADDR, _SIOCGIFNETMASK = 0x8915, 0x891B


class CableError(RuntimeError):
    """The ranks could not meet, or were asked for parts that do not fit."""


def part_slice(parts: Sequence[int], rank: int) -> slice:
    """Return the slice of the whole that ``rank`` holds."""
    start = sum(parts[:rank])
    return slice(start, start + parts[rank])


def rail_environment(sys_root: str = "/sys", rails: int = 2) -> dict[str, str]:
    """Return NCCL's settings for this machine; refuse if fewer than ``rails`` of the named rails are up."""
    settings, _ = fixup_fabric_ifaces(dict(FABRIC_PROFILES[PROFILE]), sys_root)
    up = {adapter for _, adapter in detect_roce_rails(sys_root)}
    named = [name for name in settings.get("NCCL_IB_HCA", "").split(",") if name]
    working = [name for name in named if name in up]
    if len(working) < rails:
        raise CableError(f"{len(working)} of the {len(named)} rails are up and {rails} are needed")
    return settings


def interface_network(name: str) -> ipaddress.IPv4Network:
    """Return the IPv4 network of a network interface."""
    found = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as asker:
        for question in (_SIOCGIFADDR, _SIOCGIFNETMASK):
            try:
                answer = fcntl.ioctl(asker, question, struct.pack("256s", name.encode()[:15]))
            except OSError as error:
                raise CableError(f"the interface {name} has no IPv4 address: {error.strerror}") from error
            found.append(socket.inet_ntoa(answer[20:24]))
    return ipaddress.IPv4Network("/".join(found), strict=False)


def check_on_cable(address: str, interface: str) -> None:
    """Refuse an address that is not reached over ``interface``, such as one of the ordinary network."""
    try:
        number = ipaddress.IPv4Address(socket.gethostbyname(address))
    except OSError as error:
        raise CableError("the address of rank 0 is not known") from error
    if number not in interface_network(interface):
        raise CableError(f"the address of rank 0 is not on the cable: {interface} has another network")


def listen_on(address: str, port: int) -> socket.socket:
    """Open rank 0's port on this one address. The store by itself would open it on every interface."""
    opened = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        opened.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        opened.bind((address, port))
        opened.listen(128)
    except OSError as error:
        opened.close()
        raise CableError(f"rank 0 cannot open port {port} on the given address: {error.strerror}") from error
    return opened


def serve_store(listener: socket.socket, address: str, port: int, world: int | None,
                patience: timedelta) -> dist.TCPStore:
    """Start the store behind a port that is already open. It does not wait for the other ranks.

    The store closes the socket when it ends. If it cannot start, it has sometimes closed
    the socket and sometimes not, and it does not say which. So the socket is closed here only
    if its number still stands for it: by then the number may belong to another file.
    """
    opened = os.fstat(listener.fileno())
    number = listener.detach()
    try:
        return dist.TCPStore(address, port, world, True, timeout=patience, wait_for_workers=False,
                             master_listen_fd=number)
    except BaseException:
        try:
            still_ours = os.path.samestat(os.fstat(number), opened)
        except OSError:
            still_ours = False
        if still_ours:
            os.close(number)
        raise


class NcclLink:
    """One process per GPU, joined at an address and port that rank 0 opens."""

    def __init__(self, rank: int, world: int, address: str, port: int, *, timeout_s: float = 120.0,
                 meet_s: float | None = None, route: str = "collective", settings: Mapping[str, str] | None = None,
                 backend: str = "nccl", gone: Callable[[str], None] | None = None) -> None:
        """Join the group. ``settings`` go into this process only; ``gloo`` as backend is for tests on a CPU.

        ``meet_s`` is how long the ranks wait for each other at the start and in
        ``meet``, ``timeout_s`` the limit of one exchange. NCCL counts from the moment
        an exchange is queued, and Python runs ahead of the GPU, so it must cover the
        work that is queued before it. ``gone`` is called on another thread when
        another rank has disappeared.
        """
        if not 0 <= rank < world:
            raise CableError(f"rank {rank} of {world} ranks does not exist")
        if route not in ROUTES:
            raise ValueError(f"a route is one of {', '.join(ROUTES)}, not {route!r}")
        if dist.is_initialized():
            raise CableError("this process already belongs to a group of ranks")
        self.rank, self.world, self.route = rank, world, route
        self.device = torch.device("cpu") if backend == "gloo" else torch.device("cuda", 0)
        self._meet_s = timeout_s if meet_s is None else meet_s
        self._watch: PeerWatch | None = None
        chosen = dict(rail_environment() if settings is None and backend == "nccl" else settings or {})
        interface = chosen.get("NCCL_SOCKET_IFNAME", "")
        if interface:
            check_on_cable(address, interface)
        os.environ.update(chosen)
        try:
            patience = timedelta(seconds=self._meet_s)
            listener = listen_on(address, port) if rank == 0 else None
            try:  # without waiting for the others, because ``meet`` says how many came
                self._store = (dist.TCPStore(address, port, world, False, timeout=patience, wait_for_workers=False)
                               if listener is None else serve_store(listener, address, port, world, patience))
            except dist.DistError as error:
                raise CableError(f"rank 0 did not answer at port {port} within {self._meet_s:.0f} s") from error
            self.meet("the start")
            dist.init_process_group(backend, store=self._store, rank=rank, world_size=world,
                                    timeout=timedelta(seconds=timeout_s),
                                    device_id=None if backend == "gloo" else self.device)
            if self.most(1) != 1:
                raise CableError("the ranks do not answer each other")
            if gone is not None:
                own = dist.TCPStore(address, port, None, False, timeout=timedelta(seconds=10), wait_for_workers=False)
                self._watch = PeerWatch(dist.PrefixStore("peers", own), rank, world, gone)
                self._watch.start()
        except BaseException:
            self.close()
            raise

    def gather_rows(self, mine: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
        """Return the rows of all ranks in rank order; ``rows`` names how many each rank holds."""
        self._check_world(rows)
        if mine.shape[0] != rows[self.rank]:
            raise CableError(f"rank {self.rank} holds {mine.shape[0]} rows, the parts say {rows[self.rank]}")
        sent = self._on_device(mine)
        whole = self._gather_padded(sent, rows) if self.route == "collective" else self._gather_pairs(sent, rows)
        return whole.to(mine.device)

    def swap_heads(self, mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int],
                   back: bool = False) -> torch.Tensor:
        """Turn [my rows, all heads, ...] into [all rows, my heads, ...], or ``back`` again."""
        self._check_world(rows)
        self._check_world(heads)
        wanted = (sum(rows), heads[self.rank]) if back else (rows[self.rank], sum(heads))
        if tuple(mine.shape[:2]) != wanted:
            raise CableError(f"rank {self.rank} holds {tuple(mine.shape[:2])} rows and heads, the parts say {wanted}")
        sent = self._on_device(mine)
        if back:
            pieces = [sent[part_slice(rows, rank)] for rank in range(self.world)]
            result = sent.new_empty((rows[self.rank], sum(heads), *sent.shape[2:]))
            places = [result[:, part_slice(heads, rank)] for rank in range(self.world)]
        else:
            pieces = [sent[:, part_slice(heads, rank)] for rank in range(self.world)]
            result = sent.new_empty((sum(rows), heads[self.rank], *sent.shape[2:]))
            places = [result[part_slice(rows, rank)] for rank in range(self.world)]
        self._trade(pieces, places)
        return result.to(mine.device)

    def most(self, value: int) -> int:
        """Return the largest ``value`` of all ranks. It waits for the GPU, so use it between steps only."""
        seen = torch.tensor([value], dtype=torch.int64, device=self.device)
        dist.all_reduce(seen, op=dist.ReduceOp.MAX)
        return int(seen.item())

    def meet(self, name: str) -> None:
        """Wait on the host until every rank is here. Use it after work whose length differs, such as filling memory."""
        try:
            meet(self._store, name, self.world, self._meet_s)
        except TimeoutError as error:
            raise CableError(str(error)) from error

    def close(self) -> None:
        """Leave the group."""
        if self._watch is not None:
            self._watch.stop()
            self._watch = None
        if dist.is_initialized():
            dist.destroy_process_group()

    def __enter__(self) -> NcclLink:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 trace: TracebackType | None) -> None:
        self.close()

    def _check_world(self, parts: Sequence[int]) -> None:
        if len(parts) != self.world:
            raise CableError(f"the work is laid out for {len(parts)} ranks, but {self.world} are running")
        if min(parts) < 0:
            raise CableError(f"a part cannot be smaller than nothing: {tuple(parts)}")

    def _on_device(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor if tensor.device.type == self.device.type else tensor.to(self.device)

    def _gather_pairs(self, mine: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
        whole = mine.new_empty((sum(rows), *mine.shape[1:]))
        self._trade([mine] * self.world, [whole[part_slice(rows, rank)] for rank in range(self.world)])
        return whole

    def _gather_padded(self, mine: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
        longest = max(rows)
        if mine.shape[0] < longest:
            padded = mine.new_zeros((longest, *mine.shape[1:]))
            padded[:mine.shape[0]] = mine
        else:
            padded = mine.contiguous()
        whole = mine.new_empty((longest * self.world, *mine.shape[1:]))
        dist.all_gather_into_tensor(_as_bytes(whole), _as_bytes(padded))
        if all(part == longest for part in rows[:-1]):
            return whole[:sum(rows)]  # only the last part is short, so the rows already lie together
        return torch.cat([whole[rank * longest:rank * longest + part] for rank, part in enumerate(rows)])

    def _trade(self, pieces: Sequence[torch.Tensor], places: Sequence[torch.Tensor]) -> None:
        """Send piece r to rank r and fill place r from it. Places that are not in one run get a buffer."""
        places[self.rank].copy_(pieces[self.rank])
        operations: list[Any] = []
        late: list[tuple[torch.Tensor, torch.Tensor]] = []
        for other in range(self.world):
            if other == self.rank:
                continue
            if pieces[other].numel():
                operations.append(dist.P2POp(dist.isend, _as_bytes(pieces[other].contiguous()), other))
            if places[other].numel():
                arrived = places[other]
                if not arrived.is_contiguous():
                    arrived = torch.empty_like(arrived, memory_format=torch.contiguous_format)
                    late.append((places[other], arrived))
                operations.append(dist.P2POp(dist.irecv, _as_bytes(arrived), other))
        if operations:
            for work in dist.batch_isend_irecv(operations):
                work.wait()
        for place, arrived in late:
            place.copy_(arrived)


def _as_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """View a contiguous tensor as its raw bytes, so that every dtype travels unchanged."""
    return tensor.reshape(-1).view(torch.uint8)
