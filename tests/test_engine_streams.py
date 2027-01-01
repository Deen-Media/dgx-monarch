"""The stream pass: joined across sublayers, in plain operations and as kernels run by Triton's interpreter."""
from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
import torch
from benchmark.engine import a08_layer_rig, a13_streams, guard, kernel_bench
from benchmark.engine import stream_cases as cases
from benchmark.engine.kernel_bench import same_bytes

from dgx_monarch.engine.kernels import streams
from dgx_monarch.engine.kernels.streams import StreamRoom, StreamTile
from dgx_monarch.engine.kernels.streams_plain import (
    MIXINGS,
    Crossed,
    StreamRecipe,
    Wanted,
    Written,
    balance_plain,
    coefficients_plain,
    cross_plain,
)
from dgx_monarch.engine.models.magi2 import Magi2Sheet
from dgx_monarch.engine.models.magi2.choices import Choices
from dgx_monarch.engine.models.magi2.sublayers import split_coefficients
from engine_interpreter_helpers import interpret
from engine_magi2_helpers import REFERENCES, RICH, Clip, gap, make_clip, run
from engine_stream_helpers import recipe_of, run_joined

LITTLE = replace(cases.RECIPE, width=96)
TILES = {"held 1": StreamTile("held", 1, 0, 4, 1, 0), "held 2": StreamTile("held", 2, 0, 2, 1, 0),
         "again": StreamTile("again", 4, 8, 0, 1, 0), "two": StreamTile("two", 8, 16, 0, 1, 1)}
VARIANTS = {
    "first": {},
    "other order": {"coefficient_order": "mix read write", "mixing_direction": "column is output"},
    "other rounding": {"coefficient_type": "BF16", "mixing_first": "rows", "norm_small": 1e-5},
    "rounds alone": {"mixing_form": "rounds"},
    "softmax alone": {"mixing_form": "softmax"},
    "stored scales": {"attention_norm": "stored", "mlp_norm": "stored",
                      "projection_factor": "one over the root of the state width"},
}


@pytest.fixture(scope="module")
def rich() -> Clip:
    return make_clip(RICH, REFERENCES)


@pytest.fixture
def interpreted(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    pytest.importorskip("triton")
    from dgx_monarch.engine.kernels import stream_kernels

    yield from interpret(monkeypatch, (stream_kernels.kernels,))


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_joined_network_gives_the_bytes_of_the_plain_one(rich: Clip, variant: str) -> None:
    choices = Choices(**VARIANTS[variant])  # type: ignore[arg-type]
    assert same_bytes(run_joined(rich, choices, cross_plain), run(rich, choices))


def _kernel_crossing(tile: StreamTile) -> Any:
    def crossing(recipe: StreamRecipe, state: torch.Tensor, classes: torch.Tensor, written: Written | None,
                 wanted: Wanted | None) -> Crossed:
        state, room = state.clone(), StreamRoom.allocate(recipe, len(state), True, "cpu")
        streams.run_pass(recipe, state, classes.int(), room, tile, written, wanted)
        return Crossed(state, *((room.numbers, room.source, room.normed) if wanted else (None,) * 3))
    return crossing


def test_the_small_network_runs_on_the_kernels(interpreted: None, rich: Clip) -> None:
    """Classes in the clip's own order, dense and expert layers, both halves. Rounding may turn a few expert choices."""
    straight = run(rich)
    for name in ("held 2", "two"):
        found = run_joined(rich, Choices(), _kernel_crossing(replace(TILES[name], channels=8)))
        apart = (found - straight).norm(dim=1) / straight.norm(dim=1).clamp(min=1e-9)
        assert apart.median() < 0.02 and gap(found, straight) < 1, name


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("blocks", (1, 3))
def test_each_design_agrees_with_the_plain_twin(interpreted: None, tile: str, blocks: int) -> None:
    case = cases.make_case(LITTLE, 37, blocks, 5, "cpu")
    case.classes[:9] = torch.tensor([0, 1, 2, 2, 1, 0, 0, 2, 1], dtype=torch.int32)
    found = cases.run_case(case, cases.tile_pass(TILES[tile]), True)
    wanted = cases.run_case(case, cases.plain_pass, True)
    assert same_bytes(found["state"], wanted["state"])  # the same coefficients, so the same bytes
    said = cases.distances(found, wanted)
    assert said["numbers largest difference"] < 5e-6 and said["not finite in one only"] == 0
    assert said["source most steps"] <= 1 and said["normed most steps"] <= 1
    assert said["source differs in"] < 1e-3 and said["normed differs in"] < 1e-3


@pytest.mark.parametrize("tile", TILES)
def test_hard_rows_stay_right_and_what_is_not_finite_stays_visible(interpreted: None, tile: str) -> None:
    case = cases.make_case(LITTLE, 24, 3, 6, "cpu")
    cases.make_hard(case)
    found, wanted = (cases.run_case(case, run_, True) for run_ in (cases.tile_pass(TILES[tile]), cases.plain_pass))
    assert same_bytes(found["state"], wanted["state"])
    said = cases.distances(found, wanted)
    assert said["not finite in one only"] == 0
    assert (found["numbers"][0] == case.wanted.bias).all() and (found["normed"][0] == 0).all()
    for row, name in enumerate(cases.HARD_ROWS[7:], 7):
        assert not found["numbers"][row].isfinite().any() and not found["normed"][row].isfinite().any(), name
    others = torch.arange(len(case.state)) > 8
    assert all(part[others].isfinite().all() for part in found.values())
    # A sum that cancels may end some steps away. Then the distance is small beside the terms of the sum.
    terms = wanted["state"].float().abs().unflatten(1, (LITTLE.streams, LITTLE.width)).sum(1)
    apart = (found["source"].float() - wanted["source"].float()).abs()
    step = wanted["source"].float().abs() * 2**-7 + 1e-40
    finite = wanted["source"].isfinite() & terms.isfinite()
    assert (apart <= step + 1e-6 * terms)[finite].all()


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("blocks", (1, 3))
def test_a_row_has_the_same_bytes_in_any_place_and_any_share(interpreted: None, tile: str, blocks: int) -> None:
    case = cases.make_case(LITTLE, 29, blocks, 7, "cpu")
    case.classes[:] = torch.randint(0, 3, (29,), generator=torch.Generator().manual_seed(1))
    run_ = cases.tile_pass(TILES[tile])
    whole = cases.run_case(case, run_, True)
    order = torch.randperm(29, generator=torch.Generator().manual_seed(2))
    mixed = cases.run_case(case.rows(order), run_, True)
    assert all(same_bytes(mixed[name], whole[name][order]) for name in whole)
    shares = cases.uneven_cuts(29, 3)
    assert len(shares) > 2
    parts = [cases.run_case(case.rows(slice(*share)), run_, True) for share in shares]
    assert all(same_bytes(torch.cat([part[name] for part in parts]), whole[name]) for name in whole)


@pytest.mark.parametrize("tile", TILES)
def test_the_halves_together_are_the_whole_pass(interpreted: None, tile: str) -> None:
    """The first sublayer only reads and the last one only writes. The answer may lie in a wider buffer."""
    case, run_ = cases.make_case(LITTLE, 11, 3, 8, "cpu"), cases.tile_pass(TILES[tile])
    whole = cases.run_case(case, run_, False)
    state, room = case.state.clone(), StreamRoom.allocate(LITTLE, 11, False, "cpu")
    wide = torch.full((11, LITTLE.width + 5), 9.0, dtype=torch.bfloat16)
    wide[:, :LITTLE.width] = case.written.answer
    run_(LITTLE, state, case.classes, None, replace(case.written, answer=wide[:, :LITTLE.width]), None)
    assert same_bytes(state, whole["state"])
    run_(LITTLE, state, case.classes, room, None, case.wanted)
    assert same_bytes(state, whole["state"])
    assert same_bytes(room.numbers, whole["numbers"]) and same_bytes(room.normed, whole["normed"])


@pytest.mark.parametrize("tile", TILES)
def test_nothing_is_written_behind_the_last_row(interpreted: None, tile: str) -> None:
    case, rows = cases.make_case(LITTLE, 5, 1, 9, "cpu"), 5
    state = torch.full((rows + 16, LITTLE.row), 7.0, dtype=torch.bfloat16)
    state[:rows] = case.state
    big = StreamRoom.allocate(LITTLE, rows + 16, True, "cpu")
    for part in (big.numbers, big.normed, big.source):
        part.fill_(7.0)  # type: ignore[union-attr]
    room = StreamRoom(big.numbers[:rows], big.normed[:rows], big.source[:rows])  # type: ignore[index]
    streams.run_pass(LITTLE, state[:rows], case.classes, room, TILES[tile], case.written, case.wanted)
    for part in (state, big.numbers, big.normed, big.source):
        assert (part[rows:] == 7).all() and (part[:rows] != 7).any(dim=1).all()  # type: ignore[index]


# The table of the model's specification, and what it says each form makes of row 2.
CHECKED = torch.eye(4) * 3
CHECKED[2, 1] = 1.0
ROW_2 = {"rounds": [0.036535, 0.083731, 0.843200, 0.036535], "softmax": [0.040316, 0.109591, 0.809776, 0.040316]}


@pytest.mark.parametrize("mixing", MIXINGS)
def test_the_small_kernel_makes_tables_like_the_plain_twin(interpreted: None, mixing: str) -> None:
    raw = torch.randn(37, 4, 4, generator=torch.Generator().manual_seed(3)) * 3
    raw[0], raw[1], raw[2] = 0.0, torch.eye(4) * 60, float("nan")
    raw[3] += torch.tensor([200.0, -200.0, 0.0, 90.0])[:, None]  # the exponential of the table itself is no number
    for rows_first in (False, True):
        recipe = replace(LITTLE, mixing=mixing, rows_first=rows_first)
        found, wanted = streams.run_balance(recipe, raw), balance_plain(recipe, raw)
        assert torch.allclose(found, wanted, rtol=0, atol=5e-7, equal_nan=True)
        assert torch.allclose(cases.balance_torch(recipe, raw), wanted, rtol=0, atol=5e-7, equal_nan=True)
        assert same_bytes(streams.run_balance(recipe, raw[20:]), found[20:])
        assert found[3].isfinite().all()
        # The number of rounds and the small number reach the kernel, each far from its usual value.
        usual = found
        for change in ({"rounds": 2}, {"round_small": 0.1}):
            other = replace(recipe, **change)  # type: ignore[arg-type]
            found = streams.run_balance(other, raw)
            assert torch.allclose(found, balance_plain(other, raw), rtol=0, atol=5e-7, equal_nan=True)
            assert (float((found - usual).nan_to_num(0.0).abs().max()) > 0.01) is (mixing != "softmax")
    if mixing in ROW_2:
        row = streams.run_balance(replace(LITTLE, mixing=mixing), CHECKED[None])[0, 2]
        assert row.tolist() == pytest.approx(ROW_2[mixing], abs=2e-6)
    numbers = torch.randn(9, 24, generator=torch.Generator().manual_seed(4))
    for recipe in (LITTLE, replace(LITTLE, rounded=True, turned=True, read_at=16, write_at=20, mix_at=0)):
        recipe = replace(recipe, mixing=mixing)
        for fast, slow in zip(cases.next_coefficients(recipe, numbers, True),
                              cases.next_coefficients(recipe, numbers, False), strict=True):
            assert fast.is_contiguous() and torch.allclose(fast, slow, rtol=0, atol=0.005 if recipe.rounded else 1e-6)


def test_the_forms_of_the_mixing_table_by_their_formulas() -> None:
    """In FP64 from the words: the softmax of a row, and the rounds on its shares without another exponential."""
    raw = torch.randn(50, 4, 4, generator=torch.Generator().manual_seed(8)) * 2
    shares = torch.softmax(raw.double(), dim=2)
    few = {name: balance_plain(replace(LITTLE, mixing=name, rounds=1), raw).double() for name in MIXINGS}
    assert torch.allclose(few["softmax"], shares, rtol=0, atol=3e-7)
    evened = shares / shares.sum(1, keepdim=True)
    evened = evened / evened.sum(2, keepdim=True)
    assert torch.allclose(few["softmax-rounds"], evened, rtol=0, atol=3e-7)
    # After one round the three forms differ. Dividing a row by any number leaves the end of the rounds where it was,
    # so after many rounds the two forms with rounds meet, and only the softmax alone stays apart.
    assert min(float((few[one] - few[two]).abs().max()) for one, two in itertools.combinations(MIXINGS, 2)) > 0.01
    many = {name: balance_plain(replace(LITTLE, mixing=name, rounds=500), raw) for name in MIXINGS}
    assert torch.allclose(many["rounds"], many["softmax-rounds"], rtol=0, atol=1e-5)
    assert float((many["softmax"] - many["rounds"]).abs().max()) > 0.1


def test_the_benchmark_measures_the_pass_of_the_model() -> None:
    """Sizes, places, small numbers and the form of the table: a choice that changes in one place only is found here."""
    assert recipe_of(Choices(), Magi2Sheet()) == cases.RECIPE


@pytest.mark.parametrize("mixing", MIXINGS)
def test_model_twin_stand_in_and_kernel_make_one_table(interpreted: None, mixing: str) -> None:
    """One table with rows and columns that differ, against FP64 numbers worked out one by one."""
    raw = [[0.7, -1.3, 2.1, 0.4], [3.0, 0.2, -0.9, 1.1], [-2.2, 0.5, 0.6, 4.0], [1.5, 1.4, -3.0, 0.0]]
    table = [[math.exp(value) for value in row] for row in raw]
    if mixing != "rounds":
        table = [[value / sum(row) for value in row] for row in table]
    for _ in range(0 if mixing == "softmax" else 20):
        sums = [sum(column) for column in zip(*table, strict=True)]
        table = [[value / total for value, total in zip(row, sums, strict=True)] for row in table]
        table = [[value / sum(row) for value in row] for row in table]
    numbers = torch.cat([torch.zeros(1, 8), torch.tensor(raw).view(1, 16)], dim=1)
    recipe = replace(cases.RECIPE, mixing=mixing)
    found = {"model": split_coefficients(Magi2Sheet(), Choices(mixing_form=mixing), numbers)[2],
             "twin": coefficients_plain(recipe, numbers)[0],
             "stand-in": streams.coefficients(recipe, numbers, cases.balance_torch)[0],
             "kernel": streams.coefficients(recipe, numbers, streams.run_balance)[0]}
    for name, got in found.items():
        assert torch.allclose(got[0].double(), torch.tensor(table, dtype=torch.float64), rtol=0, atol=3e-7), name


def test_the_stand_in_does_the_same_work() -> None:
    for blocks in (1, 3):
        case = cases.make_case(LITTLE, 21, blocks, 10, "cpu")
        said = cases.distances(cases.run_case(case, cases.stand_in_pass, True),
                               cases.run_case(case, cases.plain_pass, True))
        assert said["numbers largest difference"] < 5e-6 and said["state most steps"] <= 1


def test_wrong_tensors_and_settings_are_refused() -> None:
    case = cases.make_case(LITTLE, 6, 3, 11, "cpu")
    room, tile = StreamRoom.allocate(LITTLE, 6, False, "cpu"), TILES["two"]
    good = {"state": case.state, "classes": case.classes, "room": room, "written": case.written,
            "wanted": case.wanted}
    for change, word in (
            ({"state": case.state.float()}, "state"), ({"state": case.state[:, 1:]}, "state"),
            ({"classes": case.classes.long()}, "classes"), ({"room": None}, "room"),
            ({"written": None, "wanted": None}, "writes, reads"),
            ({"written": replace(case.written, answer=case.written.answer[:5])}, "answer"),
            ({"written": replace(case.written, mix=case.written.mix.transpose(1, 2))}, "mix"),
            ({"wanted": replace(case.wanted, scales=case.wanted.scales[:, 1:])}, "scales"),
            ({"wanted": replace(case.wanted, matrices=case.wanted.matrices.bfloat16())}, "matrices")):
        given: dict[str, Any] = {**good, **change}
        with pytest.raises(ValueError, match=word):
            streams.run_pass(LITTLE, given["state"], given["classes"], given["room"], tile, given["written"],
                             given["wanted"])
    with pytest.raises(ValueError, match="outside 0 to 1"):
        streams.check_classes(torch.tensor([0, 2]), 2)
    with pytest.raises(ValueError, match="powers of two"):
        StreamTile("held", 3, 0, 4, 16, 0)
    with pytest.raises(ValueError, match="unknown design"):
        StreamTile("other", 2, 0, 4, 16, 0)
    with pytest.raises(ValueError, match="in groups"):
        StreamTile("two", 16, 64, 256, 16, 8)
    with pytest.raises(ValueError, match="no steps to load ahead"):
        StreamTile("held", 1, 0, 4, 16, 0, stages=3)
    with pytest.raises(ValueError, match="one after the other"):
        replace(LITTLE, mix_at=9)
    with pytest.raises(ValueError, match="unknown mixing 'sinkhorn'"):
        replace(LITTLE, mixing="sinkhorn")
    with pytest.raises(ValueError, match="called softmax"):
        replace(LITTLE, rounds=0)


def test_the_whole_measurement_on_little_sizes(interpreted: None, tmp_path: Path) -> None:
    """The code of A13 from end to end. The times of an interpreter mean nothing."""
    args = kernel_bench.parser("a13", "A test.").parse_args(["--role", "worker", "--out", str(tmp_path / "out")])
    (tmp_path / "out").mkdir()
    run = guard.Run(args, args.role, args.out, tmp_path, tmp_path / "watch.jsonl")
    bench = kernel_bench.Bench(run, device="cpu", seconds=0.0, least_samples=1)
    tiles = [TILES["held 1"], TILES["again"], TILES["two"]]
    a13_streams.measure(bench, LITTLE, {"little": 37}, tiles, 5)
    records = [json.loads(path.read_text()) for path in sorted((tmp_path / "out").glob("*.json"))]
    assert bench.missed == [] and bench.written == len(records)
    assert len(records) == 2 * 3 + 3 + 1 + 3 + 4 + 1
    # A digest stands for a pass only together with every setting that changes its bytes.
    assert all(record["settings"]["recipe"] == asdict(LITTLE) for record in records)
    choice = next(record for record in records if "times_the_stand_in" in json.dumps(record))
    assert "stand-in in plain torch" in json.dumps(choice)


def test_the_bytes_of_a_row_by_plain_counting() -> None:
    held, again, two = (a13_streams.row_bytes(cases.RECIPE, design, 8) for design in ("held", "again", "two"))
    assert (held["from memory"], held["to memory"]) == (again["from memory"], again["to memory"]) == (61_440, 61_440)
    assert again["from cache at best"] == 49_152 and two["from memory"] == 61_440 + 49_152
    assert held["matrix"] == 24 * 24_576 * 4 // 8


def test_the_chosen_design_stands_first_and_the_rig_takes_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    asked: list[Any] = []
    monkeypatch.setattr(guard, "run", lambda module, args, argv, need, measure: asked.append(args) or 0)
    a08_layer_rig.main(["--role", "worker", "--out", str(tmp_path), "--file", "x", "--lanes", "maths"])
    assert list(streams.TILES) == list(streams.DESIGNS) == list(streams.CARDS)
    assert asked[0].streams == streams.CARDS[next(iter(streams.TILES))].name
