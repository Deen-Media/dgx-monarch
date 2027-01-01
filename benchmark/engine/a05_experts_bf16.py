"""A5: BF16 experts in pieces of 1, 2 and 4 heads, with unpacking before or inside the kernel.

Sizes: 540p and 720p at 25 frames a second first (3,687,488 and 7,390,272 rows),
without marks; then 4,643,008 rows at 720p for 6 s and 1,967,168 at 540p. Forms:

* ``-pass``: 4-bit or turned INT8 weights are widened to BF16 first;
* ``-inside``: the kernel widens them itself (turned INT8 with turned inputs);
* ``w4a8``: 4-bit codes with a level table become turned INT8, in a pass of their
  own or inside the kernel. Only on request, with ``--forms``, and without marks;
* ``bf16``: nothing to unpack.

Loads: even, and one expert at 31 times the mean with some at 0 and 1 row. A
captured load can be added once one exists. Marks: 700 ms at 720p and 360 at
540p with the separate pass, 525 and 225 with unpacking inside; the uneven load at
most 1.25 times the even one; piece memory within the plan's working memory.
``--groups`` unpacks a few experts at a time into one small buffer, or two with ``--buffers 2``, in place
of a whole head. The bytes stay the same, and each record also says what the CPU needs to queue the work.
The separate passes are also timed alone, and turning INT8 back against plain
widening gives the cost of the turn.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

from dgx_monarch.engine.kernels import unpack
from dgx_monarch.engine.kernels.expert_layout import ExpertShape

from . import kernel_bench as kb
from . import kernel_cases as cases
from .expert_runs import Target, can_group, change_of, check_forms, even_first, grid_options, planned, run_grid

MARKS_MS = {("720p6s", "int8-pass"): 700.0, ("720p6s", "int8-inside"): 525.0,
            ("540p", "fp4-pass"): 360.0, ("540p", "fp4-inside"): 225.0}
TURN_ALLOWANCE_MS = 43.0
# The separate passes that are timed alone, and the kind of weights each one reads.
ALONE = (("widen 4-bit", "fp4"), ("level table to INT8", "w4a8"), ("widen INT8, no turn", "int8"),
         ("turn INT8 back", "int8"))


def unpack_alone(bench: kb.Bench, seed: int) -> None:
    """The separate passes for a whole layer of 8 heads, and what the turn costs in them."""
    shape = ExpertShape()
    found: dict[str, float] = {}
    for name, kind in ALONE:
        wide = cases.WideBuffers.allocate(kind, shape, shape.experts_per_head, bench.device)
        packed = cases.packed_heads(kind, shape, shape.heads, seed, bench.device)

        def layer(packed: cases.PackedHeads = packed, wide: cases.WideBuffers = wide,
                  turning: bool = name != "widen INT8, no turn") -> None:
            for head in range(shape.heads):
                part = packed.part(head * shape.experts_per_head, shape.experts_per_head)
                if turning:
                    wide.fill(part)
                else:
                    unpack.widen(part.gate_up, None, wide.gate_up)
                    unpack.widen(part.down, None, wide.down)
        timing = bench.timed(layer)
        found[name] = timing.spread["median"]
        bench.result(f"alone {name}", {"heads": shape.heads, "experts": shape.heads * shape.experts_per_head}, [],
                     timing)
        del packed, wide, layer
        bench.clean()
    bench.result("the turn alone", {"heads": shape.heads},
                 [kb.Mark("turning back less plain widening", TURN_ALLOWANCE_MS,
                          found["turn INT8 back"] - found["widen INT8, no turn"], "ms")])


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a05", __doc__)
    grid_options(parser, (*cases.HEADLINE, *cases.COMPARISON))
    parser.add_argument("--forms", nargs="+", choices=cases.FORMS,
                        help="forms for every clip size (default: turned INT8 at 720p, 4-bit at 540p)")
    args = parser.parse_args(argv)
    targets = [Target(clip, form, MARKS_MS.get((clip.name, form))) for clip in cases.chosen_clips(args)
               for form in cases.FORMS if (form in args.forms if args.forms else
                                         form.startswith(clip.weights) and can_group(args, form))]

    def body(bench: kb.Bench) -> None:
        check_forms(bench, sorted({target.form for target in targets}), args.every_tile, args.seed,
                    change_of(args))
        unpack_alone(bench, args.seed)
        run_grid(bench, targets, args.pieces, even_first(args.loads), args.every_tile, args.seed, change_of(args))

    memory, minutes = planned(targets, args, lambda: len(ALONE) * (args.seconds / 60 + 0.4))
    return kb.run("benchmark.engine.a05_experts_bf16", args, argv, memory, minutes, body)


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
