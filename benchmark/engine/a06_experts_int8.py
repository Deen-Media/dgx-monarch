"""A6: the fused INT8 experts in the same pieces and loads as A5.

Marks: 365 ms at 720p for 6 s and 165 ms at 540p, routing included, for weights
that need no turning. The sizes at 25 frames a second have none. Further forms have no mark of their own in the plan:

* ``fast-turned``: a turned weight file, with inputs and middle result turned;
* ``fast-from-fp4``: 4-bit weights rounded to INT8 first, one piece at a time. At
  540p the 8-bit level stops paying at about 300 ms with this included;
* ``fast-w4a8-pass`` and ``fast-w4a8-inside``: 4-bit codes with a level table, which
  are the INT8 numbers of a turned file, made in a pass of their own or inside the
  kernel. Only on request, with ``--forms``.

``--groups`` and ``--buffers`` are those of A5. ``fast`` and ``fast-turned`` have nothing to
unpack; their bytes are then copied into the small buffer, so that each is read once from its slot.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

from . import kernel_bench as kb
from . import kernel_cases as cases
from .expert_runs import Target, change_of, check_forms, even_first, grid_options, planned, run_grid

FORMS = ("fast", "fast-turned", "fast-from-fp4", "fast-w4a8-pass", "fast-w4a8-inside")
MARKS_MS = {("720p6s", "fast"): 365.0, ("540p", "fast"): 165.0, ("540p", "fast-from-fp4"): 300.0}


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a06", __doc__)
    grid_options(parser, (*cases.HEADLINE, *cases.COMPARISON))
    parser.add_argument("--forms", nargs="+", choices=FORMS,
                        help="forms for every clip size (default: fast at both, turned at 720p, from 4-bit at 540p)")
    args = parser.parse_args(argv)
    usual = {"fp4": ("fast", "fast-from-fp4"), "int8": ("fast", "fast-turned")}
    targets = [Target(clip, form, MARKS_MS.get((clip.name, form)))
               for clip in cases.chosen_clips(args) for form in args.forms or usual[clip.weights]]

    def body(bench: kb.Bench) -> None:
        # The 4-bit form runs the plain INT8 kernel, whose numbers "fast" checks.
        check_forms(bench, sorted({target.form for target in targets} - {"fast-from-fp4"} | {"fast"}),
                    args.every_tile, args.seed, change_of(args))
        run_grid(bench, targets, args.pieces, even_first(args.loads), args.every_tile, args.seed, change_of(args))

    memory, minutes = planned(targets, args)
    return kb.run("benchmark.engine.a06_experts_int8", args, argv, memory, minutes, body)


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
