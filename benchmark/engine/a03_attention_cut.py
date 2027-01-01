"""A3: does cutting the query rows between two Sparks keep the bytes?

Runs every query row in one call, then the two parts that two Sparks would run,
each against all keys, and compares output and log-sum-exp byte by byte, in 16
and in 8 bits. Further results:

* a cut 64 rows off the grid of 128, for information: 8-bit should differ there;
* the fallback with fixed blocks of query rows;
* both paths against FP32 mathematics at 2,048 rows, sinks from minus 10 to 10;
* one whole layer with random numbers (products, attention, experts), once as
  one Spark would run it and once as two would.

Both parts run on this Spark, one after the other. The cable is not involved.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict

import torch
from torch import Tensor

from dgx_monarch.engine.kernels import attention_bf16, attention_int8
from dgx_monarch.engine.kernels.expert_layout import cut_rows
from dgx_monarch.engine.kernels.plain import attention_plain, snr_db

from . import kernel_bench as kb
from . import kernel_cases as cases
from . import stream_cases
from .layer_path import PathCase, run_path

FIXED_ROWS = (1024, 4096)
ACCURACY_ROWS = 2048
Attend = Callable[[Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]
PATHS: dict[str, Attend] = {"16-bit": attention_bf16.attend, "8-bit": attention_int8.attend}


def parts_equal(attend: Attend, inputs: cases.AttentionInputs, cut: int,
                whole: tuple[Tensor, Tensor]) -> tuple[bool, bool, int]:
    """Whether output and log-sum-exp of the two parts equal the whole, and how many rows differ."""
    same_output, same_sum, different = True, True, 0
    for start, stop in ((0, cut), (cut, inputs.query.shape[0])):
        output, log_sum = attend(*inputs.rows(start, stop))
        same_output &= kb.same_bytes(output, whole[0][start:stop])
        same_sum &= kb.same_bytes(log_sum, whole[1][:, start:stop])
        different += int((output != whole[0][start:stop]).flatten(1).any(dim=1).sum())
    return same_output, same_sum, different


def cut_case(bench: kb.Bench, bits: str, clip: cases.Clip, seed: int) -> None:
    """One clip size in one precision: the cut, the cut off the grid, and fixed blocks."""
    attend = PATHS[bits]
    inputs = cases.attention_inputs(clip.tokens, clip.tokens, seed, bench.device)
    whole = attend(*inputs.rows(0, clip.tokens))
    facts = {"tokens": clip.tokens, "bits": bits}
    output, log_sum, rows = parts_equal(attend, inputs, clip.first_rows, whole)
    bench.result(f"cut {bits} {clip.name}", {**facts, "cut": clip.first_rows},
                 [kb.equal_mark("equal output", output), kb.equal_mark("equal log-sum-exp", log_sum)],
                 notes={"rows_that_differ": rows, "digest": kb.digest(*whole)})
    output, log_sum, rows = parts_equal(attend, inputs, clip.first_rows + 64, whole)
    bench.result(f"cut off the grid {bits} {clip.name}", {**facts, "cut": clip.first_rows + 64}, [],
                 notes={"equal_output": output, "equal_log_sum_exp": log_sum, "rows_that_differ": rows})
    del whole
    if bits == "16-bit":
        for block in FIXED_ROWS:
            def fixed(query: Tensor, key: Tensor, value: Tensor, sink: Tensor,
                      size: int = block) -> tuple[Tensor, Tensor]:
                return attention_bf16.attend(query, key, value, sink, rows_per_call=size)
            cut = cut_rows(clip.tokens, block)
            output, log_sum, rows = parts_equal(fixed, inputs, cut, fixed(*inputs.rows(0, clip.tokens)))
            bench.result(f"fixed blocks of {block} {bits} {clip.name}", {**facts, "cut": cut, "rows_per_call": block},
                         [kb.equal_mark("equal output", output), kb.equal_mark("equal log-sum-exp", log_sum)],
                         notes={"rows_that_differ": rows})
    del inputs
    bench.clean()


def accuracy_case(bench: kb.Bench, bits: str, seed: int) -> None:
    """Compare with FP32 mathematics at a size where that is quick."""
    inputs = cases.attention_inputs(ACCURACY_ROWS, ACCURACY_ROWS, seed, bench.device)
    output, log_sum = PATHS[bits](*inputs.rows(0, ACCURACY_ROWS))
    true_output, true_sum = attention_plain(*inputs.rows(0, ACCURACY_ROWS))
    worst = float((log_sum - true_sum).abs().max())
    marks = [kb.Mark("log-sum-exp error", 1e-4 if bits == "16-bit" else 0.08, worst, "")]
    ratio = snr_db(output, true_output)
    if bits == "16-bit":
        marks.append(kb.Mark("signal to error", 50.0, ratio, "dB", at_least=True))
    bench.result(f"accuracy {bits}", {"tokens": ACCURACY_ROWS, "bits": bits}, marks, notes={"snr_db": ratio})
    bench.clean()


def body(bench: kb.Bench) -> None:
    """Every chosen part of the experiment."""
    args = bench.run.args
    for bits in args.bits:
        accuracy_case(bench, bits, args.seed)
        for clip in cases.chosen_clips(args):
            cut_case(bench, bits, clip, args.seed)
    if not args.no_path:
        for bits in args.bits:
            case = PathCase(tokens=args.path_tokens, seed=args.seed)
            kernel = stream_cases.KERNELS[args.streams] if args.streams else None
            one, two = (run_path(case, PATHS[bits], sparks, bench.device, streams=kernel) for sparks in (1, 2))
            bench.result(f"whole path {bits}", {"tokens": case.tokens, "bits": bits, "streams": args.streams or "one stream",
                                                  "recipe": asdict(case.recipe()) if args.streams else None,
                                                  **case.settings()},
                         [kb.equal_mark("equal bytes", kb.same_bytes(one, two))], notes={"digest": kb.digest(one)})
            del one, two
            bench.clean()


def planned_bytes(args: argparse.Namespace) -> float:
    """The largest case: inputs, the whole result, and one call of it running."""
    tokens = max(clip.tokens for clip in cases.chosen_clips(args))
    attention = cases.attention_bytes(tokens, tokens) + 4 * tokens * cases.QUERY_HEADS * cases.HEAD_SIZE
    # 8-bit calls also hold the rounded queries, keys and values.
    path = 0 if args.no_path else PathCase(tokens=args.path_tokens, seed=0).planned_bytes(args.streams is not None)
    return max(1.5 * attention, path) + 2 * kb.GIB


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a03", __doc__)
    cases.size_options(parser, (*cases.HEADLINE, "540p", "720p6s"))
    parser.add_argument("--bits", nargs="+", choices=tuple(PATHS), default=list(PATHS))
    parser.add_argument("--path-tokens", type=int, default=cases.CLIPS["540p-25fps"].tokens,
                        help="tokens of the whole path")
    parser.add_argument("--streams", choices=tuple(stream_cases.KERNELS),
                        help="give the path several streams and this kernel for them (default: one stream)")
    parser.add_argument("--no-path", action="store_true", help="leave the whole path out")
    args = parser.parse_args(argv)
    return kb.run("benchmark.engine.a03_attention_cut", args, argv, planned_bytes(args),
                  4.0 * len(cases.chosen_clips(args)) * len(args.bits), body)


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
