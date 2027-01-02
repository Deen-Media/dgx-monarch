"""The link over NCCL: gather rows and swap heads between GPUs, with unequal parts.

Every exchange has a form that only starts it. It returns an ``Exchange`` at once,
and its ``wait`` makes the stream that is current there wait, never the host. The
blocking forms do both, so their result may be used by kernels on the current
stream; the host must not read it before that stream has been synchronized. Any
number of exchanges may be on their way. Every rank starts the same ones in the
same order.

Two routes carry a gather. ``pairs`` sends each part straight into its place. It is
the one that is used unless another is named, because it was the quicker one over
the cable. ``collective`` pads the parts to one size and uses NCCL's own gather,
which spreads over both rails by itself. The cable measurement times both. A swap
always goes in pairs.
"""
from __future__ import annotations

import fcntl
import ipaddress
import os
import socket
import struct
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import timedelta
from types import TracebackType
from typing import Any

import torch
import torch.distributed as dist

from ...config import FABRIC_PROFILES, fixup_fabric_ifaces
from ...fabric_rails import detect_roce_rails
from .exchange import Exchange, HostLane, OnItsWay, StreamLane
from .peers import ANSWER_S, EVERY_S, SILENT_S, PeerWatch, meet

ROUTES = ("pairs", "collective")
ROUTE = ROUTES[0]  # unless a caller names another
PROFILE = "dgx-spark-pair"
# torch's own answer to a fault of NCCL is to abort the process at once, before anyone could write down why.
# With ``gone`` this link watches by itself, and ``gone`` ends the process. Waiting must never hold up the host.
OWN_WATCH = {"TORCH_NCCL_ASYNC_ERROR_HANDLING": "0"}
WAIT_ON_STREAM = {"TORCH_NCCL_BLOCKING_WAIT": "0"}
_SIOCGIFADDR, _SIOCGIFNETMASK = 0x8915, 0x891B


class CableError(RuntimeError):
    """The ranks could not meet or lost each other, or were asked for parts that do not fit."""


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
                 meet_s: float | None = None, route: str = ROUTE, settings: Mapping[str, str] | None = None,
                 backend: str = "nccl", gone: Callable[[str], None] | None = None,
                 silent_s: float = SILENT_S) -> None:
        """Join the group. ``settings`` go into this process only; ``gloo`` as backend is for tests on a CPU.

        ``meet_s`` is how long the ranks wait for each other at the start and in
        ``meet``, ``timeout_s`` the limit of one exchange. NCCL counts from the moment
        an exchange is queued, and Python runs ahead of the GPU, so it must cover the
        work that is queued before it. ``gone`` is called on another thread, once, when
        another rank has said nothing for ``silent_s``, the store of rank 0 has not
        answered for as long, or the start or an exchange is over its limit. The main
        thread may hang inside CUDA or in the store by then and never come back, so
        ``gone`` writes down what it must and ends the process. It is not called when
        a call of this link has already raised for the same loss. Without ``gone``
        nobody watches, and torch aborts the process when NCCL fails.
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
        self._timeout_s, self._silent_s, self._gone = timeout_s, silent_s, gone
        self._address, self._port = address, port
        self._watch: PeerWatch | None = None
        self._limit_watch: threading.Thread | None = None
        self._over = threading.Event()
        self._lock = threading.Lock()
        self._open: list[OnItsWay] = []
        self._calls = 0
        self.lost: str | None = None  # why this link can carry nothing any more
        self._lane: HostLane | StreamLane = HostLane() if backend == "gloo" else StreamLane(self.device)
        chosen = dict(rail_environment() if settings is None and backend == "nccl" else settings or {})
        interface = chosen.get("NCCL_SOCKET_IFNAME", "")
        if interface:
            check_on_cable(address, interface)
        if backend == "nccl":
            chosen |= WAIT_ON_STREAM | (OWN_WATCH if gone is not None else {})
        os.environ.update(chosen)
        if gone is not None:  # from the first moment, because the start can hang too
            self._open = [OnItsWay("meeting the other ranks", (), time.monotonic(), 2 * self._meet_s + ANSWER_S)]
            self._limit_watch = threading.Thread(target=self._watch_limits, name="engine-limit-watch", daemon=True)
            self._limit_watch.start()
        try:
            patience = timedelta(seconds=self._meet_s)
            listener = listen_on(address, port) if rank == 0 else None
            try:  # without waiting for the others, because ``meet`` says how many came
                self._store = (dist.TCPStore(address, port, world, False, timeout=patience, wait_for_workers=False)
                               if listener is None else serve_store(listener, address, port, world, patience))
            except dist.DistError as error:
                raise CableError(f"rank 0 did not answer at port {port} within {self._meet_s:.0f} s") from error
            self.meet("the start")
            if gone is not None:  # before the group, because a rank can also be lost while that is made
                self._watch = PeerWatch(self.client("peers"), rank, world, self._tell, silent_s=silent_s)
                self._watch.start()
                self._open = [OnItsWay("making the group", (), time.monotonic(), timeout_s + ANSWER_S)]
            dist.init_process_group(backend, store=self._store, rank=rank, world_size=world,
                                    timeout=timedelta(seconds=timeout_s),
                                    device_id=None if backend == "gloo" else self.device)
            self._open = []
            if self.most(1) != 1:
                raise CableError("the ranks do not answer each other")
        except BaseException:
            self._open = []
            self.close()
            raise

    def gather_rows(self, mine: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
        """Return the rows of all ranks in rank order; ``rows`` names how many each rank holds."""
        return self.start_gather(mine, rows).wait()

    def swap_heads(self, mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int],
                   back: bool = False) -> torch.Tensor:
        """Turn [my rows, all heads, ...] into [all rows, my heads, ...], or ``back`` again."""
        return self.start_swap(mine, rows, heads, back).wait()

    def start_gather(self, mine: torch.Tensor, rows: Sequence[int]) -> Exchange:
        """Start ``gather_rows``."""
        self._check_world(rows)
        if mine.shape[0] != rows[self.rank]:
            raise CableError(f"rank {self.rank} holds {mine.shape[0]} rows, the parts say {rows[self.rank]}")
        sent = self._on_device(mine)
        if self.route == "collective":
            return self._gather_padded(sent, rows, mine.device)
        whole = sent.new_empty((sum(rows), *sent.shape[1:]))
        places = [whole[part_slice(rows, rank)] for rank in range(self.world)]
        return self._trade("gather", [sent] * self.world, places, whole, mine.device)

    def start_swap(self, mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int],
                   back: bool = False) -> Exchange:
        """Start ``swap_heads``."""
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
        return self._trade("swap back" if back else "swap", pieces, places, result, mine.device)

    def most(self, value: int) -> int:
        """Return the largest ``value`` of all ranks. It waits for the GPU, so use it between steps only."""
        seen = torch.tensor([value], dtype=torch.int64, device=self.device)

        def start() -> list[Any]:
            return [dist.all_reduce(seen, op=dist.ReduceOp.MAX, async_op=True)]

        return int(self._start("agreement", start, _nothing, seen, (seen,), self.device).wait().item())

    def meet(self, name: str) -> None:
        """Wait on the host until every rank is here. Use it after work whose length differs, such as filling memory."""
        if self.lost is not None:
            raise CableError(f"the link was lost before {name!r}: {self.lost}")
        try:
            meet(self._store, name, self.world, self._meet_s)
        except (TimeoutError, dist.DistError) as error:
            raise CableError(str(error)) from error

    def client(self, prefix: str) -> dist.Store:
        """Return a connection of its own to the store of rank 0. One that waits for a key keeps all others waiting."""
        own = dist.TCPStore(self._address, self._port, None, False, timeout=timedelta(seconds=10),
                            wait_for_workers=False)
        return dist.PrefixStore(prefix, own)

    def has_ended(self, rank: int) -> bool:
        """Return whether another rank has closed its link in good order. Only a rank with ``gone`` says so."""
        return bool(dist.PrefixStore("peers", self._store).add(f"ended/{rank}", 0))

    def lose(self, reason: str) -> bool:
        """Note why nothing more can cross. Returns False if that was known before."""
        with self._lock:
            first = self.lost is None
            if first:
                self.lost = reason
        return first

    def close(self) -> None:
        """Leave the group and close the port, once the GPU is done with every exchange that was started.

        NCCL may still hang on the GPU in a link that was lost, and leaving its group
        could then wait for ever. So that is left to the end of the process. The same
        holds for a link with an exchange that does not end within some seconds, as
        after a fault on one rank only. Nothing can be started on a closed link.
        """
        if self._over.is_set():
            return
        self._over.set()
        if self._limit_watch is not None:
            self._limit_watch.join(timeout=10)
            self._limit_watch = None
        if self._watch is not None:
            self._watch.stop()  # first of all, so that the others do not wait for this rank any longer
            self._watch = None
        unfinished = self._unfinished()
        if unfinished is not None:
            self.lose(f"it was closed before {unfinished} was over")
        if dist.is_initialized() and (self.lost is None or self.device.type == "cpu"):
            dist.destroy_process_group()
            self._open = []
        self.lose("it was closed")
        vars(self).pop("_store", None)  # with rank 0's goes the port

    def __enter__(self) -> NcclLink:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 trace: TracebackType | None) -> None:
        self.close()

    def _unfinished(self) -> str | None:
        """Give open exchanges a few seconds, and return the name of one that is not over by then."""
        until = time.monotonic() + ANSWER_S
        while self.lost is None:
            try:
                late = [state.what for state in self._open if not state.passed()]
            except RuntimeError as error:
                return f"an exchange that failed ({error})"
            if not late:
                return None
            if time.monotonic() >= until:
                return late[0]
            time.sleep(0.01)
        return None

    def _check_world(self, parts: Sequence[int]) -> None:
        if len(parts) != self.world:
            raise CableError(f"the work is laid out for {len(parts)} ranks, but {self.world} are running")
        if min(parts) < 0:
            raise CableError(f"a part cannot be smaller than nothing: {tuple(parts)}")

    def _on_device(self, tensor: torch.Tensor) -> torch.Tensor:
        self._lane.used_here(tensor)
        return tensor if tensor.device.type == self.device.type else tensor.to(self.device)

    @contextmanager
    def _named_failure(self, what: str) -> Iterator[None]:
        """Turn what torch raises inside an exchange into a ``CableError``. After a loss nothing starts or arrives."""
        if self.lost is not None:
            raise CableError(f"the link was lost before {what}: {self.lost}")
        try:
            yield
        except torch.OutOfMemoryError:  # torch may have taken the work or not, so the ranks may be out of step
            self.lose(f"memory ran out in {what}")
            raise
        except RuntimeError as error:
            self.lose(f"{what} failed: {error}")
            raise CableError(f"lost the exchange with the other ranks in {what}: {error}") from error

    def _tell(self, reason: str) -> None:
        """Pass a loss on from a watching thread, unless it is known already."""
        if self.lose(reason) and self._gone is not None:
            self._gone(reason)

    def _watch_limits(self) -> None:
        """Look every second for an exchange that is over its limit, and for a store that does not answer.

        It counts its own looks at the store and not the time, so a moment in which all threads
        stood still is not taken for a store that is gone.
        """
        asked, unanswered = None, 0
        while not self._over.wait(EVERY_S):
            asking = None if self._watch is None else self._watch.asking
            unanswered = unanswered + 1 if asking is not None and asking == asked else 0
            asked = asking
            if unanswered * EVERY_S > self._silent_s:
                self._tell(f"the store of rank 0 has not answered for {self._silent_s:.0f} s")
                return
            for state in self._open:  # other threads replace this list and never change it
                try:
                    late = time.monotonic() - state.since > state.limit_s and not state.passed()
                except RuntimeError as error:
                    self._tell(f"{state.what} failed on the GPU: {error}")
                    return
                if late:
                    self._tell(f"{state.what} was not over {state.limit_s:g} s after its start")
                    return

    def _start(self, what: str, start: Callable[[], list[Any]], finish: Callable[[], None], result: torch.Tensor,
               held: Sequence[torch.Tensor], home: torch.device) -> Exchange:
        """Call ``start``, which hands the work to torch, and keep ``held`` alive until it cannot be in use any more."""
        with self._lock:  # a measurement may have a lane of its own on this link
            self._calls += 1
            state = OnItsWay(f"{what} {self._calls}", (*held, result), time.monotonic(), self._timeout_s)
        with self._named_failure(state.what):
            with self._lock:  # It is in the list before torch has it, because that call can hang too.
                self._open = [each for each in self._open if not each.passed()] + [state]
            state.event = self._lane.after(start(), finish)
        return Exchange(state, state.event, self._lane, self._named_failure, result, home)

    def _gather_padded(self, mine: torch.Tensor, rows: Sequence[int], home: torch.device) -> Exchange:
        longest = max(rows)
        padded = mine.contiguous()
        if mine.shape[0] < longest:
            padded = mine.new_empty((longest, *mine.shape[1:]))
            padded[:mine.shape[0]] = mine
            padded[mine.shape[0]:] = 0
        whole = mine.new_empty((longest * self.world, *mine.shape[1:]))

        def start() -> list[Any]:
            return [dist.all_gather_into_tensor(_as_bytes(whole), _as_bytes(padded), async_op=True)] if whole.numel() else []

        if all(part == longest for part in rows[:-1]):  # only the last part is short, so the rows already lie together
            return self._start("gather", start, _nothing, whole[:sum(rows)], (padded, whole), home)
        result = mine.new_empty((sum(rows), *mine.shape[1:]))

        def finish() -> None:
            for rank, part in enumerate(rows):
                result[part_slice(rows, rank)] = whole[rank * longest:rank * longest + part]

        return self._start("gather", start, finish, result, (padded, whole), home)

    def _trade(self, what: str, pieces: Sequence[torch.Tensor], places: Sequence[torch.Tensor], result: torch.Tensor,
               home: torch.device) -> Exchange:
        """Send piece r to rank r and fill place r of ``result``. Places that are not in one run get a buffer."""
        places[self.rank].copy_(pieces[self.rank])
        crossing: list[tuple[Callable[..., Any], torch.Tensor, int]] = []
        held: list[torch.Tensor] = []
        late: list[tuple[torch.Tensor, torch.Tensor]] = []
        for other in range(self.world):
            if other == self.rank:
                continue
            if pieces[other].numel():
                held.append(pieces[other].contiguous())
                crossing.append((dist.isend, held[-1], other))
            if places[other].numel():
                arrived = places[other]
                if not arrived.is_contiguous():
                    arrived = torch.empty_like(arrived, memory_format=torch.contiguous_format)
                    late.append((places[other], arrived))
                held.append(arrived)
                crossing.append((dist.irecv, arrived, other))

        def start() -> list[Any]:  # torch asks for the group as soon as it gets an operation, and a closed link has none
            operations = [dist.P2POp(act, _as_bytes(tensor), other) for act, tensor, other in crossing]
            return dist.batch_isend_irecv(operations) if operations else []

        def finish() -> None:
            for place, arrived in late:
                place.copy_(arrived)

        return self._start(what, start, finish, result, held, home)


def _nothing() -> None:
    """The end of an exchange that is complete as it arrives."""


def _as_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """View a contiguous tensor as its raw bytes, so that every dtype travels unchanged."""
    return tensor.reshape(-1).view(torch.uint8)
