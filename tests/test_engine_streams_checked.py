"""The stream pass against a version written apart from it, and everything a wrong kernel could do to memory."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
from benchmark.engine import compile_kernels
from benchmark.engine import stream_cases as cases
from benchmark.engine.kernel_bench import same_bytes

import engine_stream_reference as reference
from dgx_monarch.engine.kernels import streams
from dgx_monarch.engine.kernels.streams import StreamRoom, StreamTile
from dgx_monarch.engine.kernels.streams_plain import MIXINGS, Wanted, Written
from engine_interpreter_helpers import interpret

LITTLE = replace(cases.RECIPE, width=96)
TILES = {"held 1": StreamTile("held", 1, 0, 4, 1, 0), "held 2": StreamTile("held", 2, 0, 8, 1, 0),
         "again": StreamTile("again", 4, 8, 0, 1, 0), "two": StreamTile("two", 8, 16, 0, 1, 1)}


@pytest.fixture
def interpreted(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    pytest.importorskip("triton")
    from dgx_monarch.engine.kernels import stream_kernels

    yield from interpret(monkeypatch, (stream_kernels.kernels,))


def _wide(tensor: torch.Tensor) -> Any:
    return tensor.double().numpy()


@pytest.mark.parametrize("blocks", (1, 3))
def test_every_design_follows_the_formulas(interpreted: None, blocks: int) -> None:
    """From the numbers of one read to everything that the next sublayer gets, against FP64, row by row."""
    source, rows = torch.Generator().manual_seed(21), 21
    case = cases.make_case(LITTLE, rows, blocks, 22, "cpu")
    case.classes[:] = torch.tensor([2, 0, 1, 1, 2, 0, 0, 2, 1, 1, 0, 2, 2, 2, 0, 1, 0, 1, 2, 0, 1])
    for row, size in enumerate((0.0, 1e-38, 1e-20, 1e-3, 1e3, 1e10, 1e17)):
        case.state[row] = (case.state[row].float() * size).bfloat16()
        case.written.answer[row] = (case.written.answer[row].float() * size).bfloat16()
    case.state[7], case.state[8] = 0, 1
    case.state[7, -1], case.written.answer[7] = 5, 0
    before = torch.randn(rows, 24, generator=source) * 1.5
    before[9] = 20 * before[9].sign()
    case = replace(case, written=Written(case.written.answer, *cases.next_coefficients(LITTLE, before, True)),
                   wanted=Wanted(case.wanted.matrices, case.wanted.bias,
                                 torch.randn(3, LITTLE.width, generator=source) * 3))
    for name, tile in TILES.items():
        found = {part: _wide(values) for part, values in
                 cases.run_case(case, cases.tile_pass(tile), True).items()}
        for row, kind in enumerate(case.classes.tolist()):
            said = f"{name}, row {row}"
            new, terms = reference.write(_wide(case.state[row]), _wide(case.written.answer[row]), _wide(before[row]))
            # One BF16 step beside the value, and the noise of FP32 beside what the sum adds up.
            assert (abs(found["state"][row] - new) <= 2.0**-7 * abs(new) + 1e-6 * terms + 1e-40).all(), said
            # The read starts from what was stored: a value that fell the other way is no fault of the read.
            new = found["state"][row]
            numbers, read, normed = reference.read(new, _wide(case.wanted.matrices[kind if blocks > 1 else 0]),
                                                   _wide(case.wanted.bias), _wide(case.wanted.scales[kind]))
            assert abs(found["numbers"][row] - numbers).max() < 3e-6, said
            size = abs(new).reshape(4, -1).sum(0)
            assert (abs(found["source"][row] - read) <= 2.0**-7 * abs(read) + 4e-6 * size + 1e-40).all(), said
            noise = 4e-6 * size / np.sqrt(np.mean(read**2) + 1e-6) * 9
            assert (abs(found["normed"][row] - normed) <= 2.0**-6 * abs(normed) + noise).all(), said


@pytest.mark.parametrize("tile", TILES)
def test_any_number_of_rows_gives_the_rows_of_the_whole(interpreted: None, tile: str) -> None:
    """Also none, a single one, and one more or less than fills the blocks."""
    case, run = cases.make_case(LITTLE, 17, 3, 23, "cpu"), cases.tile_pass(TILES[tile])
    case.classes[:] = torch.arange(17) % 3
    whole = cases.run_case(case, run, True)
    for count in (0, 1, 2, 7, 8, 9, 16):
        for first in (0, 17 - count):
            own = slice(first, first + count)
            found = cases.run_case(case.rows(own), run, True)
            assert all(same_bytes(found[name], whole[name][own]) for name in whole), (count, first)


@pytest.mark.parametrize("tile", TILES)
def test_a_row_does_not_feel_its_neighbours(interpreted: None, tile: str) -> None:
    """Whatever else a block holds: other classes, sizes and answers, and numbers that are not finite."""
    case, run, kept = cases.make_case(LITTLE, 16, 3, 24, "cpu"), cases.tile_pass(TILES[tile]), torch.arange(0, 16, 3)
    case.classes[:] = torch.arange(16) % 3
    before = cases.run_case(case, run, True)
    others = torch.ones(16, dtype=torch.bool)
    others[kept] = False
    for bad in (float("inf"), float("nan"), 1e30):
        case.state[others], case.written.answer[others] = bad, -bad
        case.written.mix[others], case.written.gains[others] = bad, bad
        case.classes[others] = (case.classes[others] + 1) % 3
        after = cases.run_case(case, run, True)
        assert all(same_bytes(after[name][kept], before[name][kept]) for name in before), bad
    assert not after["numbers"][others].isfinite().any()


@pytest.mark.parametrize("tile", TILES)
def test_a_broken_matrix_spoils_the_rows_of_its_own_class_only(interpreted: None, tile: str) -> None:
    case, run = cases.make_case(LITTLE, 16, 3, 30, "cpu"), cases.tile_pass(TILES[tile])
    case.classes[:] = torch.arange(16) % 3
    before = cases.run_case(case, run, True)
    for broken, bad in ((0, float("nan")), (1, float("inf")), (2, float("inf"))):
        matrices = case.wanted.matrices.clone()
        matrices[broken, :, 5] = bad
        after = cases.run_case(replace(case, wanted=replace(case.wanted, matrices=matrices)), run, True)
        own = case.classes == broken
        assert all(same_bytes(after[name][~own], before[name][~own]) for name in before), (broken, bad)
        assert not after["numbers"][own].isfinite().any()


class _Seen:
    """The interpreter's way to memory, with a list of every address that is really read or written."""

    def __init__(self, real: Any) -> None:
        self._real, self.read, self.written = real, Counter[tuple[int, int]](), Counter[tuple[int, int]]()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def load(self, places: Any, mask: Any, other: Any, kind: Any) -> Any:
        self.read.update((int(place), np.dtype(kind).itemsize) for place in np.unique(places[mask]))
        return self._real.load(places, mask, other, kind)

    def store(self, places: Any, values: Any, mask: Any) -> Any:
        self.written.update((int(place), values.dtype.itemsize) for place in places[mask].ravel())
        return self._real.store(places, values, mask)


def _places(tensor: torch.Tensor) -> set[tuple[int, int]]:
    """The address and size of every element."""
    steps = torch.zeros(tuple(tensor.shape), dtype=torch.int64)
    for dim, step in enumerate(tensor.stride()):
        steps += (torch.arange(tensor.shape[dim]) * step).reshape(-1, *[1] * (tensor.dim() - dim - 1))
    size = tensor.element_size()
    return {(tensor.data_ptr() + size * int(step), size) for step in steps.ravel()}


@pytest.mark.parametrize("half", ("both", "read", "write"))
@pytest.mark.parametrize("tile", TILES)
def test_a_pass_touches_its_own_elements_and_writes_each_once(
        interpreted: None, monkeypatch: pytest.MonkeyPatch, tile: str, half: str) -> None:
    """No read and no write beside the tensors, no element left out, and none written twice."""
    from triton.runtime import interpreter

    recipe, rows = replace(LITTLE, width=32), 5
    case, room = cases.make_case(recipe, rows, 3, 25, "cpu"), StreamRoom.allocate(recipe, rows, True, "cpu")
    case.classes[:] = torch.tensor([0, 2, 2, 1, 0])
    assert room.source is not None
    answer = torch.randn(rows, 40).bfloat16()[:, :32]  # a part of a wider buffer
    written = None if half == "read" else replace(case.written, answer=answer)
    wanted = None if half == "write" else case.wanted
    seen = _Seen(interpreter._interpreter)
    monkeypatch.setattr(interpreter, "_interpreter", seen)
    streams.run_pass(recipe, case.state, case.classes, room, TILES[tile], written, wanted)
    results = [] if wanted is None else [room.numbers, room.source, room.normed]
    changed = [*results, *([] if written is None else [case.state])]
    assert seen.written == Counter(place for tensor in changed for place in _places(tensor))
    given = [case.state, *([] if written is None else [answer, written.mix, written.gains])]
    given += [] if wanted is None else [case.classes, wanted.matrices, wanted.bias, wanted.scales]
    needed = {place for tensor in given for place in _places(tensor)}
    again = _places(room.numbers) if wanted is not None else set()  # a second reading takes the numbers from there
    assert needed <= set(seen.read) <= needed | again


def test_the_balance_writes_each_table_once(interpreted: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from triton.runtime import interpreter

    seen, raw = _Seen(interpreter._interpreter), torch.randn(19, 4, 4)
    monkeypatch.setattr(interpreter, "_interpreter", seen)
    tables = streams.run_balance(replace(LITTLE, rounds=2), raw)
    assert set(seen.read) == _places(raw) and seen.written == Counter(dict.fromkeys(_places(tables), 1))


def test_the_second_reading_waits_for_every_thread(interpreted: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """``again`` reads the state that other threads of its block have written, which is safe behind a barrier only.

    The interpreter has no threads and would not notice, so this looks at the order of events.
    """
    from triton.runtime import interpreter

    case, room, seen = cases.make_case(LITTLE, 4, 1, 28, "cpu"), StreamRoom.allocate(LITTLE, 4, False, "cpu"), []
    state = _places(case.state)

    class Ordered(_Seen):
        def load(self, places: Any, mask: Any, other: Any, kind: Any) -> Any:
            seen.extend(["read"] if (int(places.ravel()[0]), 2) in state else [])
            return super().load(places, mask, other, kind)

        def store(self, places: Any, values: Any, mask: Any) -> Any:
            seen.extend(["write"] if (int(places.ravel()[0]), 2) in state else [])
            return super().store(places, values, mask)

    monkeypatch.setattr(interpreter, "_interpreter", Ordered(interpreter._interpreter))
    monkeypatch.setattr(interpreter.InterpreterBuilder, "create_barrier", lambda *_: seen.append("wait"))
    streams.run_pass(LITTLE, case.state, case.classes, room, TILES["again"], case.written, case.wanted)
    assert seen.count("wait") == 1
    behind = seen[seen.index("wait"):]
    assert "write" not in behind and behind.count("read") >= 4 * LITTLE.streams


@pytest.mark.parametrize("tile", ("again", "two"))
def test_each_further_class_reads_the_rows_behind_a_barrier(
        interpreted: None, monkeypatch: pytest.MonkeyPatch, tile: str) -> None:
    """A block writes its rows once and reads them again for every other class in it, and only for those."""
    from triton.runtime import interpreter

    seen: list[str] = []
    monkeypatch.setattr(interpreter.InterpreterBuilder, "create_barrier", lambda *_: seen.append("wait"))
    steps, rows = LITTLE.width // TILES[tile].channels, TILES[tile].rows
    for kinds, rounds in (([1], 1), ([0, 2], 2), ([1, 2], 2), ([2, 1, 0], 3)):
        case, room = cases.make_case(LITTLE, rows, 3, 29, "cpu"), StreamRoom.allocate(LITTLE, rows, False, "cpu")
        case.classes[:] = torch.tensor(kinds * rows)[:rows]
        state = {place for place, _ in _places(case.state)}

        class Ordered(_Seen):
            def load(self, places: Any, mask: Any, other: Any, kind: Any) -> Any:
                seen.extend(["read"] if int(places.ravel()[0]) in state else [])  # noqa: B023
                return super().load(places, mask, other, kind)

            def store(self, places: Any, values: Any, mask: Any) -> Any:
                seen.extend(["write"] if int(places.ravel()[0]) in state else [])  # noqa: B023
                return super().store(places, values, mask)

        with monkeypatch.context() as patch:
            patch.setattr(interpreter, "_interpreter", Ordered(interpreter._interpreter))
            seen.clear()
            streams.run_pass(LITTLE, case.state, case.classes, room, TILES[tile], case.written, case.wanted)
        assert seen.count("write") == steps * LITTLE.streams
        swept = seen.count("read") - rows * LITTLE.streams * 3  # the second reading takes each row in three pieces
        assert swept == steps * LITTLE.streams * rounds
        if rounds > 1 or tile == "again":
            assert seen[len(seen) - seen[::-1].index("write")] == "wait"  # the first event behind the last write


def test_results_that_share_memory_are_refused() -> None:
    case, room = cases.make_case(LITTLE, 6, 1, 26, "cpu"), StreamRoom.allocate(LITTLE, 6, True, "cpu")
    numbers = room.numbers
    for change, word in (
            ({"room": replace(room, normed=case.written.answer)}, "normed and answer"),
            ({"room": replace(room, source=room.normed)}, "normed and source"),
            ({"room": replace(room, normed=case.state.view(-1, 96)[1:7])}, "state and normed"),
            ({"written": replace(case.written, mix=numbers.view(-1)[:96].view(6, 4, 4))}, "numbers and mix"),
            ({"written": replace(case.written, answer=case.state[:, 96:192])}, "state and answer")):
        given = {"room": room, "written": case.written, **change}
        with pytest.raises(ValueError, match=f"{word} share memory"):
            streams.run_pass(LITTLE, case.state, case.classes, given["room"], TILES["two"], given["written"],
                             case.wanted)
    # Tensors that only touch each other are apart, as are the rows of two Sparks in one tensor.
    both = torch.randn(6, 2 * 96).bfloat16()
    streams.check_pass(LITTLE, case.state, case.classes, room, replace(case.written, answer=both[:, :96]), case.wanted)


def test_what_is_compiled_is_what_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every start of a timed tile has the settings of a build in ``compile_kernels``, loop stages included."""
    pytest.importorskip("triton")
    builds = {(build.kernel.__name__, build.warps, build.stages, build.fused, *sorted(build.values.items()))
              for build in compile_kernels.builds("streams ")}
    started: list[tuple[Any, ...]] = []

    def launch(kernel: Any, blocks: int, *args: Any, num_warps: int, num_stages: int, fused: bool, **values: Any
               ) -> None:
        assert len(args) == len(kernel.arg_names) - len(values)
        started.append((kernel.__name__, num_warps, num_stages, fused, *sorted(values.items())))
        rows[kernel.__name__].append(blocks * values.get("BM", 1))

    monkeypatch.setattr(streams, "launch", launch)
    count = 1000
    state, room = torch.empty(count, 24_576).bfloat16(), StreamRoom.allocate(cases.RECIPE, count, False, "cpu")
    written = Written(torch.empty(count, 6144).bfloat16(), torch.empty(count, 4, 4), torch.empty(count, 4))
    for blocks in (1, 3):
        wanted = Wanted(torch.empty(blocks, 24, 24_576), torch.empty(24), torch.empty(3, 6144))
        for tile in (tile for tiles in streams.TILES.values() for tile in tiles):
            for before in (written, None) if blocks == 1 else (written,):
                rows: dict[str, list[int]] = {"held": [], "swept": [], "gather": []}
                streams.run_pass(cases.RECIPE, state, torch.zeros(count, dtype=torch.int32), room, tile, before,
                                 wanted)
                first = rows["held"] + rows["swept"]
                assert count <= sum(first) < count + tile.rows
                assert sum(rows["gather"]) == (count if tile.design == "two" else 0)
                assert len(first) == 1
        streams.run_pass(cases.RECIPE, state, torch.zeros(count, dtype=torch.int32), None, tile, written, None)
    rows = {"balance": []}
    for mixing in MIXINGS:
        streams.run_balance(replace(cases.RECIPE, mixing=mixing), torch.empty(count, 4, 4))
    assert rows["balance"] == [1008] * 3
    assert set(started) <= builds and len(set(started)) == len(builds)


def test_a_nan_of_the_gpu_is_the_nan_of_the_cpu() -> None:
    """The chip writes 7FFF where the CPU writes 7FC0. In A13 that is no other state; any other bit is."""
    said, other = (torch.tensor([bits, 0x3F80, 0], dtype=torch.int16).view(torch.bfloat16) for bits in (0x7FC0, 0x7FFF))
    assert not same_bytes(said, other) and cases.same_values(said, other)
    for place, value in ((0, 1.0), (1, float("nan")), (1, 1.0078125), (2, -0.0)):
        changed = other.clone()
        changed[place] = value
        assert not cases.same_values(said, changed)


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("change", ({"factor": 0.25}, {"rounded": True}, {"small": 0.5},
                                    {"mix_at": 0, "write_at": 16, "read_at": 20}), ids=lambda change: next(iter(change)))
def test_every_setting_of_the_recipe_reaches_the_kernel(interpreted: None, tile: str, change: dict[str, Any]) -> None:
    """Each setting alone, far from the usual value: the kernel follows the plain twin and leaves the usual result."""
    case = cases.make_case(LITTLE, 9, 3, 27, "cpu")
    changed = replace(case, recipe=replace(LITTLE, **change))
    run = cases.tile_pass(TILES[tile])
    found, wanted = cases.run_case(changed, run, True), cases.run_case(changed, cases.plain_pass, True)
    said = cases.distances(found, wanted)
    assert said["numbers largest difference"] < 5e-6 and said["source most steps"] <= 1
    # A rounded weight that falls the other way moves the whole read row, so this counts exactly.
    assert said["source differs in"] < 2e-3 and said["normed differs in"] < 2e-3
    assert cases.distances(found, cases.run_case(case, run, True))["source differs in"] > 0.02
