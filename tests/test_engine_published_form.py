"""Published 4-bit files as they lie in a slot, read by the real kernels in Triton's interpreter.

The truth is the slow reader of the format, in ``formats/nvfp4.py``. Values and indices are shown here, and that no
load leaves the slot. Equal bytes on the chip need a run there (``benchmark/engine/a14_published_form.py``).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import pytest
import torch

pytest.importorskip("triton")
from benchmark.engine import kernel_cases as cases
from benchmark.engine.kernel_bench import same_bytes

from dgx_monarch.engine.formats import nvfp4
from dgx_monarch.engine.kernels import experts_bf16, experts_int8, packing, plain, unpack
from dgx_monarch.engine.kernels.bank_views import weights_of
from dgx_monarch.engine.kernels.expert_groups import GroupedWeights, Grouping, GroupRoom
from dgx_monarch.engine.kernels.expert_layout import DOWN_HALF_STEP, GATE_UP_HALF_STEP, ExpertShape
from dgx_monarch.engine.kernels.packing import BYTE_ORDERS, words_around
from engine_interpreter_helpers import interpreted  # noqa: F401 (every test here runs in it)

MATRICES = {"gate and up": (4096, 512), "down": (512, 2048)}
SMALL = ExpertShape(width=256, hidden=256, experts_per_head=5, chosen=1, heads=2)
TOKENS = 60


def in_slot(plane: torch.Tensor, start: int, spare: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """A plane that begins ``start`` bytes into a slot, and the slot. With no ``spare`` it ends with the last word."""
    memory = torch.full((-(-(start + plane.numel()) // 4) * 4 + spare,), 0x5A, dtype=torch.uint8)
    assert memory.data_ptr() % 4 == 0
    own = memory[start:start + plane.numel()].view(plane.shape)
    own.copy_(plane)
    return own, memory


def made_up(experts: int, rows: int, width: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random codes and every scale byte that is a number: zero, those below the normal ones, the largest, and minus."""
    source = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 256, (experts, rows, width // 2), generator=source, dtype=torch.uint8)
    numbers = torch.tensor([byte for byte in range(256) if byte & 127 != 127], dtype=torch.uint8)
    scales = numbers[torch.randint(0, 254, (experts, rows, width // 16), generator=source)]
    assert set(codes.unique().tolist()) == set(range(256)) and scales.unique().numel() == 254
    return codes, scales


def slowly(form: str, codes: torch.Tensor, scales: torch.Tensor, factors: torch.Tensor | None = None) -> Any:
    """What the slow reader of the format makes of these planes."""
    every = range(len(codes))
    if form == "nvfp4_parts":
        return nvfp4.slow_parts({"qweight": codes, "scales_swizzled": scales.flatten(1)}, every)
    reader = {"nvfp4_tiled": nvfp4.slow_tiled, "nvfp4_plain": nvfp4.slow_plain}[form]
    return reader({"weight": codes, "weight_scale": scales,
                   "weight_scale_2": torch.ones(len(codes)) if factors is None else factors}, every)


@pytest.mark.parametrize("start", range(4))
@pytest.mark.parametrize("matrix", MATRICES)
@pytest.mark.parametrize("form", BYTE_ORDERS)
def test_two_experts_come_out_as_the_slow_reader_reads_them(form: str, matrix: str, start: int) -> None:
    """Bit for bit: every place of a tile, both halves, every start, and two experts next to each other."""
    rows, width = MATRICES[matrix]
    codes, scales = made_up(2, rows, width, start)
    wanted = slowly(form, codes, scales).numbers
    (codes, _), (scales, _) = in_slot(codes, start), in_slot(scales, (4 - start) % 4)
    assert same_bytes(unpack.widen(form, codes, scales, torch.empty_like(wanted)), wanted)


@pytest.mark.parametrize("start", (1, 3))
def test_an_expert_that_is_read_alone_finds_its_own_scales(start: int) -> None:
    """A group starts at a row in the middle of the plane, as in ``expert_groups.py``."""
    codes, scales = made_up(3, 256, 512, 7)
    wanted = slowly("nvfp4_tiled", codes, scales).numbers
    out = torch.zeros(256, 512, dtype=torch.bfloat16)
    one = unpack.opening("nvfp4_tiled", in_slot(codes, start)[0], scales, None, "none", torch.empty(0), out,
                         torch.empty(0))
    start_at = one.bound()
    for expert in (2, 0, 1):
        start_at(one.blocks(256), expert * 256)
        assert same_bytes(out, wanted[expert])


@pytest.mark.parametrize(("name", "first_row", "seen"), (("gate_up", 0, False), ("gate_up", 256, False), ("down", 0, True)))
def test_a_scale_byte_that_is_no_number_can_go_unseen_in_gate_and_up(name: str, first_row: int, seen: bool) -> None:
    """Why the bytes must be looked at before a kernel gets them: the clamps turn what is no number into their limit."""
    bank, shape = small_bank(), replace(SMALL, heads=1)
    place = nvfp4.place(*bank.planes[f"{name}_scale"].shape[1:])[first_row, 0]
    bank.planes[f"{name}_scale"][0].view(-1)[place] = 0x7F
    inputs, choice = cases.expert_inputs(shape, 1, TOKENS, 0, "cpu"), torch.zeros(1, TOKENS, 1, dtype=torch.int64)
    out, buffers = torch.empty(1, TOKENS, shape.width), experts_bf16.PieceBuffers.allocate(shape, TOKENS, 128, "cpu")
    experts_bf16.run_piece(inputs, choice, torch.ones(1, TOKENS, 1), weights_of("nvfp4_tiled", bank.planes, bank.factors, 0),
                           buffers, out, shape=shape, setting=cases.GATE)
    assert bool(out.isnan().any()) == seen


def test_a_scale_byte_that_is_no_number_gives_no_number() -> None:
    """The slow reader refuses such a file. A kernel cannot, so the unpacked weights must show the fault."""
    codes, scales = made_up(1, 128, 256, 3)
    scales[0, 5, 2], scales[0, 77, 9] = 0x7F, 0xFF
    found = unpack.widen("nvfp4_tiled", codes, scales, torch.empty(1, 128, 256, dtype=torch.bfloat16))
    assert int(found.isnan().sum()) == 32


@pytest.mark.parametrize("width", (512, 2048))
def test_rounding_to_int8_reads_the_file_and_keeps_the_factors(width: int) -> None:
    codes, scales = made_up(1, 128, width, 11)
    exact, factor = slowly("nvfp4_tiled", codes, scales).numbers, torch.linspace(0.01, 3.0, 128)
    whole, scale = torch.empty(1, 128, width, dtype=torch.int8), torch.empty(128)
    unpack.round_fp4("nvfp4_tiled", in_slot(codes, 3)[0], scales, factor, whole, scale)
    wanted, wanted_scale = packing.to_int8_rows(exact[0])
    assert torch.equal(whole[0], wanted) and torch.equal(scale, wanted_scale * factor)


class Bank(NamedTuple):
    """A whole small bank: the planes in slots, the factors, and the weights that the slow reader gives."""

    planes: dict[str, torch.Tensor]
    factors: dict[str, torch.Tensor]
    truth: dict[str, torch.Tensor]


def small_bank(form: str = "nvfp4_tiled", starts: tuple[int, int] = (3, 0), spare: int = 64) -> Bank:
    """Near dense weights, so that the results have the size of real ones. No two experts have the same factor."""
    experts = SMALL.heads * SMALL.experts_per_head
    planes, factors, truth = {}, {}, {}
    for number, (name, dense) in enumerate(zip(("gate_up", "down"), cases.dense_experts(SMALL, experts, 5, "cpu"),
                                               strict=True)):
        factor = torch.linspace(0.3, 2.9, experts).roll(number)
        codes, scales = cases.to_published(*cases.pack_fp4(dense / factor[:, None, None]))
        truth[name] = slowly(form, codes, scales, factor).weight()
        planes[name] = in_slot(codes, starts[0], spare)[0]
        planes[f"{name}_scale"] = in_slot(scales, starts[1], spare)[0]
        factors[name] = factor.view(SMALL.heads, -1)
    return Bank(planes, factors, truth)


def decibels(bank: Bank, way: str = "groups", form: str = "nvfp4_tiled") -> float:
    """The worst expert of both heads: signal to error against the slow reader and plain maths."""
    worst = float("inf")
    shape, tokens = replace(SMALL, heads=1), TOKENS
    for head in range(SMALL.heads):
        weights: Any = weights_of(form, bank.planes, bank.factors, head)
        inputs = cases.expert_inputs(shape, 1, tokens, head, "cpu")
        choice = (torch.arange(tokens) % SMALL.experts_per_head)[None, :, None]
        given, out = (inputs, choice, torch.ones(1, tokens, 1)), torch.empty(1, tokens, shape.width)
        if way == "rounded":
            tiles = experts_int8.layout.tiles_int8("none")
            room = GroupRoom.allocate(Grouping(2, 4, 2), shape, shape.experts_per_head, torch.int8, "cpu", rounds=True)
            whole = experts_int8.Int8Buffers.allocate(shape, tokens, 1, 128, tiles[0].cols, "cpu")
            experts_int8.run_piece(*given, GroupedWeights(weights, room), whole, out, shape=shape, setting=cases.GATE)
        else:
            tiles = (GATE_UP_HALF_STEP, DOWN_HALF_STEP) if way == "inside by 32" else (None, None)
            if way == "groups":
                room = GroupRoom.allocate(Grouping(2, 4, 2), shape, shape.experts_per_head, torch.bfloat16, "cpu")
                weights = GroupedWeights(weights, room)
            buffers = experts_bf16.PieceBuffers.allocate(shape, tokens, 128, "cpu")
            experts_bf16.run_piece(*given, weights, buffers, out, *tiles, shape=shape, setting=cases.GATE)
        own = slice(head * shape.experts_per_head, (head + 1) * shape.experts_per_head)
        truth = plain.piece_plain(*given, bank.truth["gate_up"][own], bank.truth["down"][own], cases.GATE)
        for expert in range(shape.experts_per_head):
            mine = choice[0, :, 0] == expert
            worst = min(worst, plain.snr_db(out[0, mine], truth[0, mine]))
    return worst


@pytest.mark.parametrize(("way", "least"), (("groups", 42), ("inside", 42), ("inside by 32", 42), ("rounded", 25)))
def test_the_experts_of_a_bank_give_the_numbers_of_the_slow_reader_and_plain_maths(way: str, least: float) -> None:
    assert decibels(small_bank(), way) > least


@pytest.mark.parametrize("starts", ((0, 0), (1, 2), (2, 1)))
def test_the_start_of_a_plane_changes_no_result(starts: tuple[int, int]) -> None:
    assert decibels(small_bank(starts=starts)) == decibels(small_bank())


def other_order(half_first: str, scale_place: str) -> Any:
    def spoil(patch: pytest.MonkeyPatch, bank: Bank) -> None:
        patch.setitem(packing.BYTE_ORDERS, "nvfp4_tiled", (half_first, scale_place))
    return spoil


def other_start(by: int) -> Any:
    def spoil(patch: pytest.MonkeyPatch, bank: Bank) -> None:
        right = packing.words_around

        def wrong(plane: torch.Tensor) -> tuple[torch.Tensor, int]:
            words, start = right(plane)
            return words, start + by if start else 0  # the scales begin at a word and stay right
        patch.setattr(packing, "words_around", wrong)
    return spoil


def other_factor(name: str, change: float | None) -> Any:
    def spoil(patch: pytest.MonkeyPatch, bank: Bank) -> None:
        factors = bank.factors[name]
        factors[1, 2] = 1.0 if change is None else factors[1, 2] * change
    return spoil


FAULTS = {
    "the halves of a byte are swapped": other_order("low", "tiled"),
    "the scales are read row by row": other_order("high", "rows"),
    "the start is one byte too low": other_start(-1),
    "one factor of gate and up is missing": other_factor("gate_up", None),
    "one factor of down is missing": other_factor("down", None),
    "one factor of gate and up is doubled": other_factor("gate_up", 2.0),
    "one factor of down is doubled": other_factor("down", 2.0),
}


@pytest.mark.parametrize("way", ("groups", "inside"))
@pytest.mark.parametrize("fault", FAULTS)
def test_a_wrong_reading_is_noticed(fault: str, way: str, monkeypatch: pytest.MonkeyPatch) -> None:
    bank = small_bank()
    FAULTS[fault](monkeypatch, bank)
    assert decibels(bank, way) < 15


def test_a_start_that_is_one_byte_too_high_is_noticed(monkeypatch: pytest.MonkeyPatch) -> None:
    """From byte 2, so that the wrong start is still inside a word."""
    bank = small_bank(starts=(2, 0))
    other_start(1)(monkeypatch, bank)
    assert decibels(bank) < 15


@pytest.mark.parametrize("start", range(4))
def test_the_kernels_load_the_words_of_a_plane_and_no_other(start: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The slots begin with the word of the first byte and end with that of the last, so one word more would be outside."""
    import numpy as np
    import triton.language as tl
    from triton.runtime import interpreter

    loaded: list[Any] = []
    original = interpreter.InterpreterBuilder.create_masked_load

    def load(self: Any, pointers: Any, mask: Any, *rest: Any) -> Any:
        if pointers.get_element_ty() == tl.uint32:
            loaded.append(np.unique(pointers.data))
        return original(self, pointers, mask, *rest)

    monkeypatch.setattr(interpreter.InterpreterBuilder, "create_masked_load", load)
    codes, scales = made_up(1, 128, 256, 1)
    (codes, slot), (scales, scale_slot) = in_slot(codes, start), in_slot(scales, 3 - start)
    unpack.widen("nvfp4_tiled", codes, scales, torch.empty(1, 128, 256, dtype=torch.bfloat16))
    wanted = [place for each in (slot, scale_slot) for place in range(each.data_ptr(), each.data_ptr() + len(each), 4)]
    assert sorted(wanted) == np.unique(np.concatenate(loaded)).tolist()


def test_a_plane_with_a_word_outside_its_memory_is_refused() -> None:
    memory = torch.zeros(4096, dtype=torch.uint8)
    for first, last, words, start in ((0, 4096, 1024, 0), (3, 4095, 1024, 3), (1, 5, 2, 1), (4093 - 4, 4093, 2, 1)):
        found, shift = words_around(memory[first:last])
        assert (found.numel(), shift) == (words, start) and found.data_ptr() == memory.data_ptr() + first - start
    with pytest.raises(ValueError, match="slot of whole blocks"):
        words_around(torch.zeros(4095, dtype=torch.uint8)[3:])
    for odd in (memory[:4095], memory[:64].view(8, 8).T, memory[:4].expand(2, 4)):
        with pytest.raises(ValueError, match="one run of bytes, a multiple of 4"):
            words_around(odd)
    # Memory that begins at an odd address itself has no words that torch can count from its start.
    with pytest.raises(ValueError, match="slot of whole blocks"):
        words_around(torch.frombuffer(bytearray(64), dtype=torch.uint8, offset=1, count=60)[4:12])


def test_a_bank_is_viewed_and_never_copied() -> None:
    bank = small_bank()
    for head in range(2):
        found = weights_of("nvfp4_tiled", bank.planes, bank.factors, head)
        first = head * SMALL.experts_per_head
        for name, view in (("gate_up", found.gate_up), ("gate_up_scale", found.gate_up_blocks),
                           ("down", found.down), ("down_scale", found.down_blocks)):
            assert view is not None and view.data_ptr() == bank.planes[name][first].data_ptr()
        for name, rows in (("gate_up", found.gate_up_scale), ("down", found.down_scale)):
            assert torch.equal(rows, bank.factors[name][head][:, None].expand(rows.shape))


@pytest.mark.parametrize(("change", "words"), [
    ({"form": "int8"}, "cannot be read in place"),
    ({"form": "nvfp4"}, "there are nvfp4_tiled"),
    ({"head": 2}, "head 2 is not among the 2 heads"),
    ({"head": -1}, "head -1 is not among"),
    ({"planes": {"down": None}}, "has the planes gate_up, gate_up_scale, down, down_scale"),
    ({"planes": {"gate_up": torch.zeros(9, 512, 128, dtype=torch.uint8)}}, "gate_up must be bytes of 10 experts"),
    ({"planes": {"down": torch.zeros(10, 256, 128)}}, "down must be bytes"),
    ({"planes": {"down_scale": torch.zeros(10, 256, 15, dtype=torch.uint8)}}, "one byte for 16 codes of down|multiple of 4"),
    ({"factors": {"down": torch.ones(2, 4)}}, "the factors of down must be FP32"),
    ({"factors": {"down": torch.ones(2, 5, dtype=torch.float64)}}, "the factors of down must be FP32"),
    ({"factors": {"up": torch.ones(2, 5)}}, "has the factors gate_up, down"),
])
def test_a_bank_that_the_kernels_could_misread_is_refused(change: dict[str, Any], words: str) -> None:
    bank = small_bank()
    given: dict[str, Any] = {"form": "nvfp4_tiled", "planes": dict(bank.planes), "factors": dict(bank.factors), "head": 0}
    for name, value in change.items():
        if isinstance(value, dict):
            given[name] = {key: part for key, part in {**given[name], **value}.items() if part is not None}
        else:
            given[name] = value
    with pytest.raises(ValueError, match=words):
        weights_of(**given)


def test_scales_in_half_a_tile_are_refused() -> None:
    codes, scales = torch.zeros(1, 64, 256, dtype=torch.uint8), torch.zeros(1, 64, 32, dtype=torch.uint8)
    with pytest.raises(ValueError, match="whole tiles of 128 rows"):
        unpack.widen("nvfp4_tiled", codes, scales, torch.empty(1, 64, 512, dtype=torch.bfloat16))
    unpack.widen("nvfp4_plain", codes, scales, torch.empty(1, 64, 512, dtype=torch.bfloat16))


@pytest.mark.parametrize("form", ("nvfp4_tiled", "nvfp4_parts"))
def test_experts_of_half_a_tile_are_refused_even_if_two_of_them_fill_one(form: str) -> None:
    """Each expert is tiled alone. Taken together, the second would get the scales of the first."""
    codes, scales = made_up(2, 64, 512, 1)
    for start in (lambda: unpack.widen(form, codes, scales, torch.empty(2, 64, 512, dtype=torch.bfloat16)),
                  lambda: unpack.round_fp4(form, codes, scales, torch.ones(128), torch.empty(2, 64, 512, dtype=torch.int8),
                                           torch.empty(128))):
        with pytest.raises(ValueError, match="whole tiles of 128 rows"):
            start()
    factors = {"gate_up": torch.ones(1, 2), "down": torch.ones(1, 2)}
    whole = made_up(2, 256, 512, 2)
    for gate_up, down in (((codes, scales), whole), (whole, (codes, scales)), (whole, made_up(2, 2048, 32, 3))):
        planes = {"gate_up": gate_up[0], "gate_up_scale": gate_up[1], "down": down[0], "down_scale": down[1]}
        with pytest.raises(ValueError, match="whole tiles of 128 rows"):
            weights_of(form, planes, factors, 0)


def test_codes_of_another_width_are_refused() -> None:
    """As many bytes as the output asks for, but cut into other rows."""
    codes, scales = made_up(1, 256, 256, 1)
    with pytest.raises(ValueError, match="for 512 columns do not fit"):
        unpack.widen("nvfp4_tiled", codes, scales.view(1, 128, 32), torch.empty(1, 128, 512, dtype=torch.bfloat16))


def test_the_bench_turns_made_up_weights_into_a_published_file_and_back() -> None:
    codes, blocks = made_up(2, 256, 512, 4)
    there = cases.to_published(codes, blocks)
    assert all(torch.equal(one, other) for one, other in zip(cases.from_published(*there), (codes, blocks), strict=True))
    assert same_bytes(slowly("nvfp4_tiled", *there).numbers, slowly("nvfp4_plain", codes, blocks).numbers)
