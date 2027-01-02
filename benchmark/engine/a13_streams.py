"""A13: the pass over the streams between two sublayers, in three designs, against plain torch and the plain twin.

First the numbers, on a few rows with hard ones among them: every tile against
the plain twin. Then, for each shape, with the rows of the Spark that has more:

* equal bytes for rows in another order, for the rows cut into very uneven shares, and for a second run;
* the distance to the plain twin;
* the time of the stand-in in plain torch and of every tile, for a layer whose classes share one matrix;
* for the quickest tile also a layer with a matrix for each class, both half passes, and the small work that
  makes tables and gains of the numbers.

There are no marks for time yet. Each timing says how many bytes the design
moves, the speed that follows, and what 80 passes cost in a step.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

import torch
from torch import Tensor

from dgx_monarch.engine.kernels import streams
from dgx_monarch.engine.kernels.streams import StreamRoom, StreamTile
from dgx_monarch.engine.kernels.streams_plain import StreamRecipe

from . import kernel_bench as kb
from . import stream_cases as cases
from .shapes import SHAPES

USUAL = ("540p-standard", "540p-25fps", "720p6s-high")
STAND_IN = "stand-in in plain torch"
NUMBER_ROWS = 259  # not a multiple of any tile
# Against the plain twin: how many of the normed values may round to another BF16 number, and how far one may lie if it
# is more than two steps away. A normed row has the size 1. And how far a row's numbers may lie from FP64.
VALUES_ALLOWED, FAR_ALLOWED, NUMBERS_ALLOWED = 1e-3, 1e-4, 1e-5
TIMED_BESIDE = 5  # timings of a shape beside one for each tile


def row_bytes(recipe: StreamRecipe, design: str, rows_per_block: int, write: bool = True, read: bool = True
              ) -> dict[str, int]:
    """Bytes that one row moves, by plain counting. ``from cache at best`` is the second reading of ``again``.

    The matrix is read whole by every block. All blocks share it, so it comes from the shared cache.
    """
    state, one = 2 * recipe.row, 2 * recipe.width
    swept = read and design in ("again", "two")
    return {"from memory": state + write * one + (swept and design == "two") * state,
            "to memory": write * state + read * one,
            "from cache at best": (swept and design == "again") * state,
            "matrix": 4 * recipe.numbers * recipe.row // rows_per_block if read else 0}


def chosen_tiles(args: Any) -> list[StreamTile]:
    """The tiles of the chosen designs."""
    return [tile for design in args.designs for tile in streams.TILES[design]]


def case_of(recipe: StreamRecipe, rows: int) -> dict[str, Any]:
    """What every record says of its pass. The recipe names all that changes the bytes, also the form of the tables."""
    return {"rows": rows, "recipe": asdict(recipe)}


def about(recipe: StreamRecipe, tile: StreamTile, rows: int) -> dict[str, Any]:
    """What a record says of a tile: its pass, its own sizes, and the card of its design."""
    return {**case_of(recipe, rows), "tile": tile.label(), "card": streams.CARDS[tile.design].to_json()}


def check_numbers(bench: kb.Bench, recipe: StreamRecipe, tiles: Sequence[StreamTile], seed: int) -> None:
    """Every tile against the plain twin on the CPU, with one matrix and with one for each class, hard rows apart."""
    for blocks in (1, cases.CLASSES):
        case = cases.make_case(recipe, NUMBER_ROWS, blocks, seed, bench.device)
        cases.make_hard(case)
        beside, hard = case.on_cpu(), len(cases.HARD_ROWS)
        wanted = cases.run_case(beside, cases.plain_pass, True)
        true = cases.true_numbers(beside, wanted["state"])
        for tile in tiles:
            found = {name: part.cpu() for name, part in cases.run_case(case, cases.tile_pass(tile), True).items()}
            apart = float((found["numbers"].double() - true)[hard:].abs().max())
            usual, rest = (cases.distances({name: part[rows] for name, part in found.items()},
                                           {name: part[rows] for name, part in wanted.items()})
                           for rows in (slice(hard, None), slice(0, hard)))
            marks = [kb.equal_mark("same state as the plain twin", cases.same_values(found["state"], wanted["state"])),
                     kb.Mark("normed values that differ", VALUES_ALLOWED, usual["normed differs in"], "of all"),
                     kb.Mark("difference beyond two steps", FAR_ALLOWED,
                             usual["normed largest difference beyond two steps"], ""),
                     kb.Mark("numbers from FP64", NUMBERS_ALLOWED, apart, ""),
                     kb.Mark("values finite in one only", 0.0, usual["not finite in one only"]
                             + rest["not finite in one only"], "values")]
            bench.result(f"numbers {tile.label()} {blocks} matrices", {**about(recipe, tile, NUMBER_ROWS), "matrices": blocks},
                         marks, notes={"usual_rows": usual, "hard_rows": rest, "hard_row_names": cases.HARD_ROWS})
        del case, beside, wanted
        bench.clean()


def check_bytes(bench: kb.Bench, shape: str, case: cases.StreamCase, tiles: Sequence[StreamTile], seed: int) -> None:
    """Shuffled rows, uneven shares and a second run must give the same bytes. The distance to the twin is told."""
    rows = case.state.shape[0]
    order = torch.randperm(rows, generator=torch.Generator().manual_seed(seed)).to(case.state.device)
    shares = cases.uneven_cuts(rows, seed)
    plain = cases.run_case(case, cases.plain_pass, False)
    for tile in tiles:
        run = cases.tile_pass(tile)
        whole = cases.run_case(case, run, False)
        said = cases.distances(whole, plain)
        again = all_equal(cases.run_case(case, run, False), whole, slice(None))
        mixed = all_equal(cases.run_case(case.rows(order), run, False), whole, order)
        cut = all(all_equal(cases.run_case(case.rows(slice(*share)), run, False), whole, slice(*share))
                  for share in shares)
        bench.result(f"bytes {shape} {tile.label()}", {**about(case.recipe, tile, rows), "shares": [b - a for a, b in shares]},
                     [kb.equal_mark("equal bytes in a second run", again),
                      kb.equal_mark("equal bytes for shuffled rows", mixed),
                      kb.equal_mark("equal bytes for uneven shares", cut)],
                     notes={"digest": kb.digest(*whole.values()), "distance_to_the_plain_twin": said})
        del whole
        bench.clean()


def all_equal(found: dict[str, Tensor], whole: dict[str, Tensor], rows: Tensor | slice) -> bool:
    """Whether every result has the bytes of these rows of the whole."""
    return all(kb.same_bytes(part, whole[name][rows]) for name, part in found.items())


def time_shape(bench: kb.Bench, shape: str, case: cases.StreamCase, tiles: Sequence[StreamTile], seed: int) -> None:
    """Times for one shape. The state is written again and again, which changes its numbers and not the work."""
    recipe, rows = case.recipe, case.state.shape[0]
    room = StreamRoom.allocate(recipe, rows, False, case.state.device)

    def timed(name: str, run: cases.Pass, moved: dict[str, int] | None, tile: StreamTile | None = None,
              write: bool = True, read: bool = True, wanted: Any = None) -> float:
        def work() -> None:
            run(recipe, case.state, case.classes, room, case.written if write else None,
                (wanted or case.wanted) if read else None)
        return report(bench, f"time {shape} {name}", about(recipe, tile, rows) if tile else case_of(recipe, rows),
                      work, moved)

    found = {STAND_IN: timed(STAND_IN, cases.stand_in_pass, None)}
    for tile in tiles:
        found[tile.label()] = timed(tile.label(), cases.tile_pass(tile), row_bytes(recipe, tile.design, tile.rows),
                                    tile)
    best = min(tiles, key=lambda tile: found[tile.label()])
    run, name = cases.tile_pass(best), best.label()
    source = torch.Generator(case.state.device).manual_seed(seed + 1)
    timed(f"{name}, a matrix for each class", run, None, best,
          wanted=cases.wanted_by(recipe, cases.CLASSES, source))
    timed(f"{name}, read half", run, row_bytes(recipe, best.design, best.rows, write=False), best,
          write=False)
    timed("write half", run, row_bytes(recipe, "held", 1, read=False), read=False)
    report(bench, f"time {shape} tables and gains", case_of(recipe, rows),
           lambda: streams.coefficients(recipe, room.numbers, streams.run_balance), None)
    bench.result(f"choice {shape}", case_of(recipe, rows), [], notes={
        "median_ms": found, "quickest": name, "times_the_stand_in": found[STAND_IN] / found[name],
        "step_s_with_80_passes": {each: 80 * value / 1000 for each, value in found.items()}},
        remark=f"{name} is {found[STAND_IN] / found[name]:.2f} times as fast as the stand-in")


def report(bench: kb.Bench, case: str, settings: dict[str, Any], work: Callable[[], object],
           moved: dict[str, int] | None) -> float:
    """Time one piece of work and write its record. Returns the median in milliseconds."""
    timing = bench.timed(work)
    median = timing.spread["median"]
    notes: dict[str, Any] = {"step_s_with_80_passes": 80 * median / 1000}
    remark = f"80 in a step take {80 * median / 1000:.2f} s"
    if moved is not None:
        memory = settings["rows"] * (moved["from memory"] + moved["to memory"])
        notes |= {"bytes_per_row": moved, "memory_bytes": memory, "memory_gb_per_s": memory / median / 1e6}
        remark += f"; {memory / 1e9:.2f} GB of memory traffic, {memory / median / 1e6:.0f} GB/s"
    bench.result(case, settings, [], timing, notes=notes, remark=remark)
    return median


def measure(bench: kb.Bench, recipe: StreamRecipe, rows: dict[str, int], tiles: Sequence[StreamTile],
            seed: int) -> None:
    """Numbers first, then each shape with its rows."""
    check_numbers(bench, recipe, tiles, seed)
    for shape, count in rows.items():
        case = cases.make_case(recipe, count, 1, seed, bench.device)
        check_bytes(bench, shape, case, tiles, seed)
        time_shape(bench, shape, case, tiles, seed)
        del case
        bench.clean()


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry."""
    parser = kb.parser("a13", __doc__)
    parser.add_argument("--shapes", nargs="+", choices=tuple(SHAPES), default=list(USUAL))
    parser.add_argument("--designs", nargs="+", choices=streams.DESIGNS, default=list(streams.DESIGNS))
    parser.set_defaults(seconds=3.0)
    args = parser.parse_args(argv)
    tiles, rows = chosen_tiles(args), {name: max(SHAPES[name].rows) for name in args.shapes}
    timings = len(rows) * (len(tiles) + TIMED_BESIDE)
    memory = cases.case_bytes(cases.RECIPE, max(rows.values())) + 3 * kb.GIB
    return kb.run("benchmark.engine.a13_streams", args, argv, memory, min(2.5, timings * (args.seconds + 1.0) / 60),
                  lambda bench: measure(bench, cases.RECIPE, rows, tiles, args.seed))


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
