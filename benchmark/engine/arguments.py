"""Arguments that several measurements share. Kept apart from the lanes, because the watcher must not load torch."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from dgx_monarch.engine.weights.buffers import MEMORY_KINDS, SLOT_MEMORY


def add_drive_arguments(parser: argparse.ArgumentParser, backend: str | None = "threads-8") -> None:
    """Add the arguments of every script that reads the test file."""
    parser.add_argument("--file", type=Path, required=True, help="the random test file")
    parser.add_argument("--memory", choices=MEMORY_KINDS, default=SLOT_MEMORY,
                        help="what the slots are made of; kernels that read weights repeatedly refuse pinned ones")
    parser.add_argument("--chunk-mib", type=int, default=4, help="size of one read")
    if backend is not None:
        parser.add_argument("--backend", default=backend, help="threads-N or queue-N; take the best of a01")


def add_link_arguments(parser: argparse.ArgumentParser, world: int) -> None:
    """Add the arguments with which two Sparks find each other."""
    parser.add_argument("--world", type=int, choices=(1, 2), default=world, help="how many Sparks take part")
    parser.add_argument("--rank", type=int, choices=(0, 1), default=0, help="0 opens the port, 1 connects to it")
    parser.add_argument("--address", help="address of rank 0 on the direct cable")
    parser.add_argument("--port", type=int, default=29_611)
    parser.add_argument("--route", choices=("collective", "pairs"), default="collective")


def check_link_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse a pair without an address before anything is started."""
    if args.world == 2 and not args.address:
        parser.error("--world 2 needs --address, the address of rank 0 on the cable")


MEET_S = 600.0  # filling the memory takes minutes, and the two Sparks do not start in the same second
EXCHANGE_S = 300.0  # counted from queueing, and Python may be a part of a step ahead of the GPU


def _other_spark_gone(reason: str) -> None:
    """End this process at once: its main thread may be stuck in an exchange. The watcher then cleans up."""
    from .guard import ENDED

    print(f"ended: {reason}. Check both Sparks before the next run.", file=sys.stderr, flush=True)
    os._exit(ENDED)


def open_link(args: argparse.Namespace) -> Any:
    """Join the other Spark. Returns None for a run on one."""
    if args.world == 1:
        return None
    from dgx_monarch.engine.link.nccl import NcclLink

    return NcclLink(args.rank, args.world, args.address, args.port, route=args.route, timeout_s=EXCHANGE_S,
                    meet_s=MEET_S, gone=_other_spark_gone)


def group_options(parser: argparse.ArgumentParser) -> None:
    """The options that unpack the weights a few experts at a time."""
    parser.add_argument("--groups", nargs=2, type=int, choices=range(1, 257), metavar=("GATE_UP", "DOWN"),
                        help="unpack so many experts at a time for gate and up and for down, into the same small buffer")
    parser.add_argument("--buffers", type=int, choices=(1, 2), default=1,
                        help="with --groups: one small buffer, or two that two streams fill and read side by side")
