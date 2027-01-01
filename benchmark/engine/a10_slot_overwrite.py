"""A10: is a kernel really done when its stream's event has passed?

The engine frees a read slot when the event recorded after the slot's last
kernel has passed. A kernel that starts on another stream than the caller's would
still be reading. So each round does this:

1. fill the slot with the right bytes and give the default stream long work, so
   that a kernel that wrongly lands there comes late;
2. run the kernel on a stream of its own and record that stream's event;
3. on a third stream, wait for the event only, then overwrite the slot;
4. compare the result with the one from a run that waited for everything.

For attention the slot holds keys and values, for the experts the weights.

A test that sees nothing proves nothing, so control rounds commit the fault on
purpose: the kernel runs on the default stream, behind the long work, while the
event is recorded on the other one. Each must give other bytes, or there is no
verdict. One more round overwrites without waiting. It is for information,
because that overwrite may also come too late to matter.

The experiment is about SageAttention at one commit. ``make_env.sh`` writes that
commit into the environment; without it there is no verdict on 8-bit attention.
"""
from __future__ import annotations

import time
from collections.abc import Sequence

import torch
from torch import Tensor

from . import kernel_bench as kb
from . import kernel_cases as cases
from . import machine
from .kernel_stress import NAMES, Subject, expected_seconds, garbage, planned_bytes, subject

USUAL = ("attention-8-bit", "attention-16-bit", "experts-int8-inside", "experts-fast")
CONTROLS = 3


def no_verdict(name: str, commit: str | None, controls_seen: Sequence[bool]) -> str | None:
    """Return why the rounds of a kernel prove nothing, or None."""
    if name == "attention-8-bit" and commit is None:
        return "the commit of SageAttention is not recorded; build the environment with make_env.sh"
    if not controls_seen or not all(controls_seen):
        return (f"only {sum(controls_seen)} of {len(controls_seen)} control rounds on the wrong stream gave other bytes, "
                "so a fault could stay hidden; raise --copies")
    return None


class Streams:
    """The three streams of a round and the long work on the default one."""

    def __init__(self, device: str) -> None:
        self.default = torch.cuda.default_stream(device)
        self.kernel = torch.cuda.Stream(device=device)
        self.writer = torch.cuda.Stream(device=device)
        self._block = torch.ones(1 << 29, dtype=torch.uint8, device=device)
        self._other = torch.empty_like(self._block)

    def hold_default(self, copies: int) -> None:
        """Queue copies of half a GiB on the default stream."""
        with torch.cuda.stream(self.default):
            for _ in range(copies):
                self._other.copy_(self._block)


def one_round(chosen: Subject, master: tuple[Tensor, ...], streams: Streams, copies: int, wait: bool = True,
              wrong_stream: bool = False) -> tuple[Tensor, ...]:
    """Steps 1 to 3; returns the kernel's result once everything has finished.

    With ``wrong_stream`` the kernel runs on the default stream, as a faulty one would.
    """
    for target, source in zip(chosen.slot, master, strict=True):
        target.copy_(source)
    torch.cuda.synchronize()
    streams.hold_default(copies)
    with torch.cuda.stream(streams.default if wrong_stream else streams.kernel):
        result = chosen.run()
    event = streams.kernel.record_event()
    with torch.cuda.stream(streams.writer):
        if wait:
            streams.writer.wait_event(event)
        garbage(chosen.slot)
    torch.cuda.synchronize()
    return result


def slot_case(bench: kb.Bench, name: str, clip: cases.Clip, rounds: int, copies: int, seed: int) -> None:
    """All rounds of one kernel."""
    started = time.time()
    chosen = subject(name, clip.tokens, clip.first_rows, seed, bench.device)
    master = tuple(part.clone() for part in chosen.slot)
    right = tuple(part.clone() for part in chosen.run())
    streams = Streams(bench.device)

    def wrong(wait: bool = True, wrong_stream: bool = False) -> bool:
        result = one_round(chosen, master, streams, copies, wait, wrong_stream)
        return not all(kb.same_bytes(one, other) for one, other in zip(right, result, strict=True))

    controls = [wrong(wrong_stream=True) for _ in range(CONTROLS)]
    bad = [number for number in range(rounds) if wrong()]
    seen, commit = wrong(wait=False), machine.sage_commit()
    bench.result(f"slot {name} {clip.name}", {"tokens": clip.tokens, "query_rows": clip.first_rows, "rounds": rounds,
                                  "copies_on_the_default_stream": copies, "sageattention_commit": commit or "not recorded"},
                 [kb.Mark("rounds with other bytes", 0, len(bad), "")], started=started, samples=bad,
                 notes={"digest": kb.digest(*right), "controls_that_saw_the_fault": controls,
                        "fault_seen_without_waiting": seen}, no_verdict=no_verdict(name, commit, controls))


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a10", __doc__)
    parser.add_argument("--kernels", nargs="+", choices=NAMES, default=list(USUAL))
    cases.size_options(parser, cases.HEADLINE)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--copies", type=int, default=100, help="half-GiB copies that hold the default stream")
    args = parser.parse_args(argv)
    runs = [(name, clip) for clip in cases.chosen_clips(args) for name in args.kernels]

    def body(bench: kb.Bench) -> None:
        for name, clip in runs:
            slot_case(bench, name, clip, args.rounds, args.copies, args.seed)
            bench.clean()

    memory = max(planned_bytes(name, clip.tokens, clip.first_rows) for name, clip in runs) + 4 * kb.GIB
    # A round is one run, and half-GiB copies at 50 GB/s or more.
    seconds = (args.rounds + CONTROLS + 2) * sum(
        expected_seconds(name, clip.tokens, clip.first_rows) + args.copies / 50 for name, clip in runs)
    return kb.run("benchmark.engine.a10_slot_overwrite", args, argv, memory,
                  seconds / 60 + len(runs) / 2, body)


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
