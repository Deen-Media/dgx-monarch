"""A4: the time of 16-bit and 8-bit attention with sinks, in the sizes of one Spark's share.

The marks are those of the plan: 1,235 ms at 720p for 6 s and 221 ms at 540p in
16 bits, which is 70 TFLOPS, and 617 and 111 ms in 8 bits. The two sizes at 25
frames a second have no mark. The time includes the FP32 sink factor. In 16 bits,
calls with fixed blocks of query rows are timed too, because A3 may need them.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from dgx_monarch.engine.kernels import attention_bf16, attention_int8

from . import kernel_bench as kb
from . import kernel_cases as cases

BITS = ("16-bit", "8-bit")
MARKS_MS = {("540p", "16-bit"): 221.0, ("720p6s", "16-bit"): 1235.0, ("540p", "8-bit"): 111.0, ("720p6s", "8-bit"): 617.0}


def mark_ms(clip: cases.Clip, bits: str, rows_per_call: int | None) -> float | None:
    """The plan's mark for one call of this size, or None."""
    return None if rows_per_call else MARKS_MS.get((clip.name, bits))


def speed_case(bench: kb.Bench, clip: cases.Clip, bits: str, rows_per_call: int | None, seed: int) -> None:
    """Time one size in one precision, as one call or in fixed blocks."""
    inputs = cases.attention_inputs(clip.first_rows, clip.tokens, seed, bench.device)

    def work() -> tuple[Tensor, Tensor]:
        given = inputs.rows(0, clip.first_rows)
        if bits == "8-bit":
            return attention_int8.attend(*given)
        return attention_bf16.attend(*given, rows_per_call=rows_per_call)

    timing = bench.timed(work)
    flop = attention_bf16.attention_flop(clip.first_rows, clip.tokens, cases.QUERY_HEADS, cases.HEAD_SIZE)
    limit, rate = mark_ms(clip, bits, rows_per_call), flop / timing.spread["median"] / 1e9
    marks = [] if limit is None else [kb.Mark("median", limit, timing.spread["median"], "ms")]
    form = f"blocks of {rows_per_call}" if rows_per_call else "one call"
    bench.result(f"{clip.name} {bits} {form}", {"query_rows": clip.first_rows, "key_rows": clip.tokens, "bits": bits,
                                                "rows_per_call": rows_per_call}, marks, timing,
                 notes={"tflops": rate}, remark=f"{rate:.1f} TFLOPS")


def cases_of(clips: Sequence[cases.Clip], bits: Sequence[str], blocks: Sequence[int],
             run: Callable[[cases.Clip, str, int | None], None]) -> None:
    """Call ``run`` for every size, precision and block size. Only the 16-bit path runs in blocks."""
    for clip in clips:
        for one in bits:
            for rows in (None, *(blocks if one == "16-bit" else ())):
                run(clip, one, rows)


def body(bench: kb.Bench) -> None:
    """Every chosen size, precision and block size."""
    args = bench.run.args

    def one(clip: cases.Clip, bits: str, rows: int | None) -> None:
        speed_case(bench, clip, bits, rows, args.seed)
        bench.clean()

    cases_of(cases.chosen_clips(args), args.bits, args.blocks, one)


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a04", __doc__)
    cases.size_options(parser, (*cases.HEADLINE, *cases.COMPARISON))
    parser.add_argument("--bits", nargs="+", choices=BITS, default=list(BITS))
    parser.add_argument("--blocks", nargs="*", type=int, default=[1024, 4096],
                        help="fixed query rows for each call, in 16 bits")
    args = parser.parse_args(argv)
    clips, runs = cases.chosen_clips(args), []
    cases_of(clips, args.bits, args.blocks, lambda clip, bits, rows: runs.append(rows))
    largest = max(clips, key=lambda clip: clip.tokens)
    # 8-bit calls also hold the rounded queries, keys and values.
    memory = 1.5 * cases.attention_bytes(largest.first_rows, largest.tokens) + 3 * kb.GIB
    return kb.run("benchmark.engine.a04_attention_speed", args, argv, memory, len(runs) * (args.seconds / 60 + 0.5), body)


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
