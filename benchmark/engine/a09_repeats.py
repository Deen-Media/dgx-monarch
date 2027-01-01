"""A9: 200 repeats of every kernel of A3 to A6 while a second stream keeps the GPU busy.

Before each repeat every buffer the kernel writes, and the memory it will be
given, are overwritten. So a kernel that did not write a result, or had not yet
written it, cannot show the right bytes of the repeat before. Every repeat is
compared byte for byte with the first, so there is one digest or the kernel is
out. Experts run with the uneven load. The forms with a level table (w4a8) run on
request, with ``--kernels``. So do the forms that unpack a few experts at a time, whose names
end in ``-in-groups``: they use two streams of their own, and an order that is not kept shows here.
"""
from __future__ import annotations

import time
from collections.abc import Sequence

import torch
from torch import Tensor

from . import kernel_bench as kb
from . import kernel_cases as cases
from .kernel_stress import (
    NAMES,
    BusyStream,
    Subject,
    expected_seconds,
    forget,
    free_block_bytes,
    planned_bytes,
    subject,
)

USUAL = ("attention-16-bit", "attention-8-bit", "experts-fp4-pass", "experts-fp4-inside", "experts-int8-pass",
         "experts-int8-inside", "experts-fast", "experts-fast-turned")


def first_run(bench: kb.Bench, chosen: Subject, free_block: int) -> tuple[Tensor, ...]:
    """Run once on overwritten memory and keep the result."""
    forget(chosen, bench.device, free_block, 0)
    first = tuple(part.clone() for part in chosen.run())
    bench.wait()
    return first


def repeat(bench: kb.Bench, chosen: Subject, first: tuple[Tensor, ...], repeats: int,
           free_block: int) -> tuple[list[int], list[float]]:
    """Return which repeats gave other bytes than ``first``, and the milliseconds of each."""
    wrong, samples = [], []
    for number in range(repeats):
        forget(chosen, bench.device, free_block, number + 1)
        bench.wait_for_own_stream()
        begin = time.perf_counter()
        result = chosen.run()
        bench.wait_for_own_stream()
        samples.append((time.perf_counter() - begin) * 1000)
        if not all(kb.same_bytes(one, other) for one, other in zip(first, result, strict=True)):
            wrong.append(number)
        del result
    return wrong, samples


def repeat_case(bench: kb.Bench, name: str, clip: cases.Clip, repeats: int, seed: int) -> None:
    """Repeat one kernel and count the runs whose bytes differ from the first."""
    started, rows = time.time(), clip.first_rows
    chosen, free_block = subject(name, clip.tokens, rows, seed, bench.device), free_block_bytes(name, clip.tokens, rows)
    first = first_run(bench, chosen, free_block)
    with BusyStream(bench.device) as busy:
        wrong, samples = repeat(bench, chosen, first, repeats, free_block)
    bench.result(f"repeats {name} {clip.name}", {"tokens": clip.tokens, "query_rows": rows, "repeats": repeats},
                 [kb.Mark("repeats with other bytes", 0, len(wrong), ""),
                  kb.Mark("rounds of the busy stream", 1, busy.rounds, "", at_least=True)],
                 started=started, samples=samples, notes={"digest": kb.digest(*first), "wrong_repeats": wrong})
    del chosen, first
    bench.clean()


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a09", __doc__)
    parser.add_argument("--kernels", nargs="+", choices=NAMES, default=list(USUAL))
    cases.size_options(parser, cases.HEADLINE)
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args(argv)
    clips = cases.chosen_clips(args)
    runs = [(name, clip) for clip in clips for name in args.kernels]

    def body(bench: kb.Bench) -> None:
        for name, clip in runs:
            repeat_case(bench, name, clip, args.repeats, args.seed)

    # Beside the kernel: the overwritten block, and the busy stream's two halves of a GiB and its products.
    memory = max(planned_bytes(name, clip.tokens, clip.first_rows) + free_block_bytes(name, clip.tokens, clip.first_rows)
                 for name, clip in runs) + 3 * kb.GIB
    seconds = args.repeats * sum(expected_seconds(name, clip.tokens, clip.first_rows) for name, clip in runs)
    return kb.run("benchmark.engine.a09_repeats", args, argv, memory, seconds / 60 + len(runs) / 2, body)


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
