"""What A5 and A6 share: the grid of cases, its marks, and the check of the numbers."""
from __future__ import annotations

import argparse
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from dgx_monarch.engine.kernels import experts_bf16, experts_int8, packing
from dgx_monarch.engine.kernels.expert_groups import GroupedWeights, Grouping
from dgx_monarch.engine.kernels.expert_layout import Tile
from dgx_monarch.engine.kernels.plain import cosine, expert_int8_plain, expert_plain, snr_db

from . import gathered_rows, loads
from . import kernel_bench as kb
from . import kernel_cases as cases
from .arguments import group_options
from .expert_layer import FORMS, GROUPED, Layer, LayerCase, candidates, first_form, half_step, stage_times
from .expert_probes import HeldQueue

# GiB for a piece at the sizes the plan has a table for: its line for one head plus what it leaves over.
PIECE_LIMIT_GIB = {"540p": 1.4 + 6.9, "720p6s": 3.3 + 6.6, "720p8s": 4.3 + 5.6}
# The plan allows 21 ns a row for routing and sorting. In its source the router is 85.74 of 134.04 ms of that.
PLAN_ROUTER_NS = 21.0 * 85.74 / 134.04
UNEVEN_LIMIT = 1.25
EDGE_ROWS = (0, 1, 127, 128, 129, 0, 1000, 64)
SAME_COSINE = 0.999999
QUEUE_RUNS = 5
Change = Callable[[LayerCase], LayerCase]


@dataclass(frozen=True)
class Target:
    """The time mark of one clip size and form."""

    clip: cases.Clip
    form: str
    limit_ms: float | None


def check_numbers(bench: kb.Bench, form: str, tile: Tile, down: Tile, seed: int, gathered: bool = False,
                  groups: Grouping | None = None) -> None:
    """Experts with 0, 1, 127, 128, 129 and more rows against the plain twin of the same format."""
    shape = replace(cases.EXPERTS, experts_per_head=len(EDGE_ROWS), chosen=1, heads=1)
    tokens, device = sum(EDGE_ROWS), bench.device
    choice = torch.repeat_interleave(torch.arange(len(EDGE_ROWS)), torch.tensor(EDGE_ROWS))
    choice = choice[torch.randperm(tokens, generator=torch.Generator().manual_seed(seed))].to(device)
    inputs = cases.expert_inputs(shape, 1, tokens, seed, device)
    gate_up, down_dense = cases.dense_experts(shape, len(EDGE_ROWS), seed + 1, device)
    out = torch.empty(1, tokens, shape.width, dtype=torch.float32, device=device)
    share = torch.ones(1, tokens, 1, device=device)
    spare = max(tile.rows, down.rows)
    given = choice[None, :, None]
    room = LayerCase(form, tokens, 1, "even", seed, shape=shape, groups=groups).room(len(EDGE_ROWS), device)
    if FORMS[form][1]:
        whole = cases.whole_from_dense(form.replace("pass", "inside") if room else form, gate_up, down_dense)
        plain = cases.whole_from_dense(form.replace("inside", "pass"), gate_up, down_dense)
        buffers = experts_int8.Int8Buffers.allocate(shape, tokens, 1, spare, tile.cols, device)
        buffers = gathered_rows.GatheredInt8(buffers) if gathered else buffers
        start = packing.turn(inputs, table=whole.turn).to(torch.bfloat16)
        weights_given = whole if room is None else GroupedWeights(experts_bf16.Weights(whole.form, **vars(whole)), room)
        experts_int8.run_piece(start, given, share, weights_given, buffers, out, tile, down, shape=shape,
                               setting=cases.GATE)

        def twin(rows: Tensor, number: int) -> Tensor:
            result = expert_int8_plain(packing.turn(rows, table=plain.turn).to(torch.bfloat16), plain.gate_up[number],
                                       plain.gate_up_scale[number], plain.down[number], plain.down_scale[number],
                                       tile.cols, plain.turn, cases.GATE)
            return result.to(torch.bfloat16).float()  # as the kernel stores its rows
    else:
        packed = cases.weights_from_dense(form.replace("pass", "inside") if room else form, gate_up, down_dense)
        weights = packed if room is None else GroupedWeights(packed, room)
        wide = cases.weights_from_dense(form.replace("inside", "pass"), gate_up, down_dense)
        piece = experts_bf16.PieceBuffers.allocate(shape, tokens, spare, device)
        piece = gathered_rows.GatheredPiece(piece) if gathered else piece
        start = packing.turn(inputs, table=weights.turn).to(torch.bfloat16)
        experts_bf16.run_piece(start, given, share, weights, piece, out, tile, down, shape=shape, setting=cases.GATE)
        used = packed if form == "int8-inside" else wide  # turned INT8 runs as it is and has no wide twin

        def twin(rows: Tensor, number: int) -> Tensor:
            return expert_plain(packing.turn(rows, table=used.turn).to(torch.bfloat16),
                                used.gate_up[number].float() * used.gate_up_scale[number][:, None],
                                used.down[number].float() * used.down_scale[number][:, None],
                                cases.GATE, turn=used.turn, rounded=True)
    expected, truth = torch.empty_like(out[0]), torch.empty_like(out[0])
    for number in range(len(EDGE_ROWS)):
        mine = choice == number
        if mine.any():
            expected[mine] = twin(inputs[0, mine], number)
            truth[mine] = expert_plain(inputs[0, mine], gate_up[number], down_dense[number], cases.GATE)
    bench.result(f"numbers {form} {tile.label()} {down.label()}{' gathered' if gathered else ''}"
                 f"{f' groups of {groups.label()}' if groups else ''}", {"form": form, "rows_of_the_experts": EDGE_ROWS},
                 [kb.Mark("cosine with the plain twin", SAME_COSINE, cosine(out[0], expected), "", at_least=True)],
                 notes={"snr_db_against_the_twin": snr_db(out[0], expected),
                        "snr_db_against_unrounded_weights": snr_db(out[0], truth)})
    bench.clean()


def queueing(layer: Layer, device: str) -> dict[str, float | int | bool]:
    """What the CPU needs to queue one piece, while products keep the GPU busy so that it never waits for work.

    ``kept_ahead`` says whether the GPU was still busy when the last kernel was queued. If not,
    the time is right all the same, but the kernels may have run with gaps. The driver may hold
    up a caller whose queue is full; its length is not documented, and the time would then be too long.
    """
    case = layer.case
    inputs = layer.inputs if layer.turned is None else layer.turned
    queue, pieces = HeldQueue(device), case.shape.heads // case.heads_per_piece
    spent = [queue([lambda: layer.piece(0, inputs)]) for _ in range(QUEUE_RUNS)]
    piece_ms = statistics.median(one.queue_ms for one in spent)
    found: dict[str, float | int | bool] = {"cpu_ms_a_piece": piece_ms, "cpu_ms_a_layer": pieces * piece_ms,
                                            "kept_ahead": all(one.kept_ahead for one in spent)}
    if case.groups is not None:
        found["group_launches"] = case.groups.launches(case.heads_per_piece * case.shape.experts_per_head) * pieces
    return found


def with_plan_router(median_ms: float, route_ms: float, rows: int) -> float:
    """The median with the made-up router's own time replaced by what the plan allows a real one."""
    return median_ms - route_ms + rows * PLAN_ROUTER_NS / 1e6


def marks_of(clip: cases.Clip, limit_ms: float | None, median: float, even_ms: float | None,
             piece_gib: float) -> list[kb.Mark]:
    """The plan's marks for one timed case; none for a size that is only reported."""
    if not clip.judged:
        return []
    marks = [] if limit_ms is None or even_ms is not None else [kb.Mark("median", limit_ms, median, "ms")]
    if even_ms is not None:
        marks.append(kb.Mark("time over the even load", UNEVEN_LIMIT, median / even_ms, "times"))
    if clip.name in PIECE_LIMIT_GIB:
        marks.append(kb.Mark("memory of the piece", PIECE_LIMIT_GIB[clip.name], piece_gib, "GiB"))
    return marks


def time_case(bench: kb.Bench, case: LayerCase, clip: cases.Clip, limit_ms: float | None,
              even_ms: float | None) -> tuple[float, str]:
    """Time one layer setting; returns its median and the digest of its result."""
    layer = Layer(case, bench.device)
    memory = case.memory()
    timing = bench.timed(layer)
    median = timing.spread["median"]
    found = kb.digest(layer.out)
    planned = sum(memory.values()) / kb.GIB
    standing = sum(memory[name] for name in ("weights", "inputs", "results", "choice and share")) / kb.GIB
    used = bench.peak() - standing
    stages = stage_times(layer)
    queued = queueing(layer, bench.device) if case.groups is not None else None
    fair, rate = with_plan_router(median, stages["route"], case.rows), case.rows * case.shape.flop_per_row / median / 1e9
    counts = loads.rows_per_expert(layer.choice, case.shape.experts_per_head)
    bench.result(f"{clip.name} {case.form} {case.load} {case.heads_per_piece} heads {case.tiles[0].label()} "
                 f"{case.tiles[1].label()}{' gathered' if case.gathered else ''}"
                 f"{f' groups of {case.groups.label()}' if case.groups else ''}", case.settings(),
                 marks_of(clip, limit_ms, median, even_ms, used), timing,
                 notes={"tflops": rate, "digest": found, "stages_ms": stages, "planned_gib": planned,
                        "piece_gib": used, "times_over_the_even_load": median / even_ms if even_ms else None,
                        "ms_with_the_plans_router": fair,
                        "router": "a stand-in: one product and a top 8. Its time says nothing about a real router",
                        "bytes_of_each_buffer": memory, "queueing": queued, "rows_per_expert":
                            {"least": int(counts.min()), "mean": float(counts.float().mean()),
                             "most": int(counts.max())}},
                 remark=f"{rate:.1f} TFLOPS; {fair:.1f} ms with the plan's allowance for a real router")
    del layer
    bench.clean()
    return median, found


def check_twins(bench: kb.Bench, target: Target, digests: dict[tuple[str, int], str],
                twins: dict[tuple[str, str, str, int], str]) -> None:
    """Codes with a level table must give equal bytes from a pass and from inside the kernel, if both were run.

    Not so for the other forms. For turned INT8 the pass turns the weights back, and inside the inputs are
    turned. 4-bit weights with block scales get the same values both ways, but the sums take the input columns
    in other groups (``Compiled.k_widths`` in ``compile_kernels.py``) and so round in another order.
    """
    family, _, way = target.form.rpartition("-")
    if way not in ("pass", "inside") or not family.endswith("w4a8"):
        return
    shared = [(found, twins[key]) for (load, heads), found in digests.items()
              if (key := (target.clip.name, family, load, heads)) in twins]
    twins.update({(target.clip.name, family, *case): found for case, found in digests.items()})
    if shared:
        bench.result(f"{target.clip.name} {family} bytes of pass and inside", {"cases": len(shared)},
                     [kb.equal_mark("equal bytes", all(one == other for one, other in shared))])


def run_grid(bench: kb.Bench, targets: Sequence[Target], pieces: Sequence[int], kinds: Sequence[str],
             every_tile: bool, seed: int, change: Change = lambda case: case) -> None:
    """Every clip size and form at every piece size and load, then the byte comparisons across them.

    ``change`` turns each case into the one to time, for example with other tiles.
    """
    twins: dict[tuple[str, str, str, int], str] = {}
    for target in targets:
        tokens = target.clip.tokens
        digests: dict[tuple[str, int], str] = {}
        even: dict[int, float] = {}
        for load in kinds:
            for heads in pieces:
                case = change(LayerCase(target.form, tokens, heads, load, seed))
                median, found = time_case(bench, case, target.clip, target.limit_ms, even.get(heads))
                if load == "even":
                    even[heads] = median
                digests[load, heads] = found
        for load in kinds:
            same = {digests[load, heads] for heads in pieces}
            if len(pieces) > 1:
                bench.result(f"{target.clip.name} {target.form} {load} bytes by piece size", {"pieces": list(pieces)},
                             [kb.equal_mark("equal bytes for every piece size", len(same) == 1)])
        check_twins(bench, target, digests, twins)
        if every_tile:
            for case in candidates(change(LayerCase(target.form, tokens, pieces[0], "even", seed))):
                time_case(bench, case, target.clip, None, None)


def check_forms(bench: kb.Bench, forms: Sequence[str], every_tile: bool, seed: int,
                change: Change = lambda case: case) -> None:
    """``check_numbers`` for each form, with the engine's tiles or with every candidate."""
    for form in forms:
        case = change(LayerCase(form, 1, 1, "even", seed))
        for one in candidates(case) if every_tile else [case]:
            check_numbers(bench, form, *one.tiles, seed, one.gathered, one.groups)


def grid_options(parser: argparse.ArgumentParser, clips: Sequence[str]) -> None:
    """The options A5 and A6 have in common."""
    cases.size_options(parser, clips)
    parser.add_argument("--pieces", nargs="+", type=int, choices=(1, 2, 4, 8), default=[1, 2, 4],
                        help="whole heads in one piece; the plan starts with one")
    parser.add_argument("--loads", nargs="+", choices=loads.LOADS, default=list(loads.LOADS))
    parser.add_argument("--every-tile", action="store_true", help="also time and check every candidate tile")
    parser.add_argument("--tiles", choices=("engine", "first", "half-step"), default="engine",
                        help="the engine's tiles for each form, the first candidates of every list, or those with half "
                             "the inputs at each step")
    parser.add_argument("--gathered", action="store_true",
                        help="make a sorted copy of the rows first, as the engine did before it read them by number")
    group_options(parser)


def grouping_of(args: argparse.Namespace) -> Grouping | None:
    """What ``--groups`` and ``--buffers`` ask for."""
    return None if args.groups is None else Grouping(args.groups[0], args.groups[1], args.buffers)


def can_group(args: argparse.Namespace, form: str) -> bool:
    """Whether a form that nobody named can run with these options."""
    return args.groups is None or form in GROUPED


def change_of(args: argparse.Namespace) -> Change:
    """What ``--tiles``, ``--gathered`` and ``--groups`` make of a case."""
    def change(case: LayerCase) -> LayerCase:
        case = {"engine": lambda same: same, "first": first_form, "half-step": half_step}[args.tiles](case)
        return replace(case, gathered=args.gathered, groups=grouping_of(args))

    return change


def planned(targets: Sequence[Target], args: argparse.Namespace, extra: Callable[[], float] = lambda: 0.0
            ) -> tuple[float, float]:
    """Bytes of the largest case with room for the sort and the allocator, and minutes for all cases."""
    change = change_of(args)
    most = max(sum(change(LayerCase(target.form, target.clip.tokens, max(args.pieces), "even", 0)).memory().values())
               for target in targets)
    runs = len(targets) * len(args.pieces) * len(args.loads)
    if args.every_tile:
        runs += sum(len(candidates(change(LayerCase(target.form, 1, 1, "even", 0)))) for target in targets)
    return 1.1 * most + 2 * kb.GIB, runs * (args.seconds / 60 + 0.4) + 2 + extra()


def even_first(kinds: Sequence[str]) -> list[str]:
    """The loads with the even one first, because the uneven mark is relative to it."""
    return sorted(kinds, key=loads.LOADS.index)

