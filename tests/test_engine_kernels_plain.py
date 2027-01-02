"""The plain truth, the packed formats and the kernel card, on the CPU."""
from __future__ import annotations

import dataclasses
import re

import pytest
import torch

from dgx_monarch.engine import ops
from dgx_monarch.engine.kernels import (
    attention_bf16,
    attention_int8,
    card,
    experts_bf16,
    experts_int8,
    packing,
    plain,
    route,
    small_passes,
    turned_heads,
)

GATE = plain.ClampedGate(slope=1.702, limit=7.0)


def normal(*size: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(*size, generator=torch.Generator().manual_seed(seed))


def test_bit_placement_gives_every_fp4_and_fp8_number() -> None:
    codes = torch.arange(16)
    assert torch.equal(packing.fp4_from_bits(codes), packing.fp4_from_table(codes))
    scales = torch.arange(128)
    assert torch.equal(packing.fp8_from_bits(scales), packing.fp8_from_formula(scales))
    for read in (packing.fp8_from_bits, packing.fp8_from_formula):  # the top bit is ignored
        assert torch.equal(read(scales + 128), read(scales))
    assert packing.fp8_from_formula(torch.tensor([126])).item() == 448.0


def test_every_fp4_times_fp8_product_is_exact_in_bf16() -> None:
    products = packing.fp4_from_table(torch.arange(16))[:, None] * packing.fp8_from_formula(torch.arange(127))[None]
    assert torch.equal(products.to(torch.bfloat16).float(), products)


def test_codes_survive_packing() -> None:
    codes = torch.randint(0, 16, (3, 5, 32), generator=torch.Generator().manual_seed(2), dtype=torch.uint8)
    packed = packing.join_codes(codes)
    assert packed.shape == (3, 5, 16)
    assert packed[0, 0, 0] == codes[0, 0, 0] + 16 * codes[0, 0, 1]
    assert torch.equal(packing.split_codes(packed), codes)


def sign_matrix(table: str, size: int = 256) -> torch.Tensor:
    """A sign table straight from its rule, one cell at a time."""
    def minus(row: int, column: int) -> int:
        if table == "sylvester":  # places where both have a 1 bit
            return sum((row >> bit) & (column >> bit) & 1 for bit in range(8))
        return sum((row // 4**place) % 4 + (column // 4**place) % 4 == 3 for place in range(4))  # digits that make 3

    return torch.tensor([[(-1.0) ** minus(row, column) for column in range(size)] for row in range(size)])


TABLES = ("regular", "sylvester")


@pytest.mark.parametrize("table", TABLES)
def test_a_sign_table_follows_its_rule_and_undoes_itself(table: str) -> None:
    signs = sign_matrix(table)
    assert torch.equal(signs, signs.T)
    assert torch.equal(signs @ signs, 256 * torch.eye(256))
    assert torch.equal(packing.turn_signs(256, table, signs.device), signs)
    small = sign_matrix(table, 16)
    assert torch.equal(packing.turn_signs(16, table, signs.device), small)
    assert torch.equal(torch.kron(small, small), signs)
    assert (signs.sum(1) == 16).all() == (table == "regular")


@pytest.mark.parametrize("table", TABLES)
def test_the_turn_is_the_sign_matrix_and_its_own_inverse(table: str) -> None:
    values = normal(7, 512)
    by_matrix = (values.reshape(7, 2, 256) @ sign_matrix(table) / 16).reshape(7, 512)
    for turn in (packing.turn, packing.turn_fp16):
        assert plain.snr_db(turn(values, table=table), by_matrix) > 60
    assert torch.allclose(packing.turn(packing.turn(values, table=table), table=table), values, atol=1e-5)
    other = TABLES[1 - TABLES.index(table)]
    assert plain.snr_db(packing.turn(packing.turn(values, table=table), table=other), values) < 3
    with pytest.raises(ValueError, match="multiple"):
        packing.turn(normal(2, 100), table=table)


def test_no_turn_changes_nothing_and_an_unknown_one_is_refused() -> None:
    values = normal(2, 256)
    assert torch.equal(packing.turn(values, table="none"), values)
    assert torch.equal(packing.turn_fp16(values, "none"), values)
    assert torch.equal(packing.turn(values), packing.turn(values, table="regular"))  # what a file has
    with pytest.raises(KeyError):
        packing.turn(values, table="hadamard")
    with pytest.raises(ValueError, match="nothing to turn back"):
        packing.turn_back(values.to(torch.int8), torch.ones(2), "none")


@pytest.mark.parametrize("table", TABLES)
def test_the_turn_splits_into_two_products_of_sixteen(table: str) -> None:
    """The arithmetic of ``triton_parts.turn_tile``, with its FP16 steps, is exact for whole numbers."""
    signs = sign_matrix(table, 16)
    whole = torch.randint(-127, 128, (4, 256), generator=torch.Generator().manual_seed(3)).float()
    whole[0], whole[1] = 127.0, -127.0
    low = whole.reshape(64, 16) @ signs
    assert torch.equal(low.to(torch.float16).float(), low)
    mixed = low.reshape(4, 16, 16).transpose(1, 2).reshape(64, 16)
    back = (mixed @ signs).reshape(4, 16, 16).transpose(1, 2).reshape(4, 256)
    assert torch.equal(back, packing.turn(whole, 1.0, table))


@pytest.mark.parametrize("table", TABLES)
def test_turned_weights_come_back_and_turned_inputs_give_the_same_product(table: str) -> None:
    weights, rows = normal(24, 512, seed=4), normal(9, 512, seed=5)
    whole, scale = packing.turned_int8(weights, table)
    assert whole.dtype == torch.int8 and scale.shape == (24,)
    back, out_scale = packing.turn_back(whole, scale, table)
    restored = back.float() * out_scale[:, None]
    assert plain.snr_db(restored, weights) > 35
    other, other_scale = packing.turn_back(whole, scale, TABLES[1 - TABLES.index(table)])
    assert plain.snr_db(other.float() * other_scale[:, None], weights) < 3
    by_weights = rows @ (packing.turn(whole.float(), table=table) * scale[:, None]).T
    by_inputs = packing.turn(rows, table=table) @ (whole.float() * scale[:, None]).T
    assert plain.snr_db(by_inputs, by_weights) > 100


def test_the_kernels_way_to_turn_equals_the_exact_one_up_to_fp16() -> None:
    values = normal(7, 512)
    assert plain.snr_db(packing.turn_fp16(values), packing.turn(values)) > 60
    whole = torch.randint(-127, 128, (5, 256)).float()
    assert torch.equal(packing.turn_fp16(whole), packing.turn(whole))


def test_level_codes_become_whole_numbers_as_the_format_says() -> None:
    """One weight at a time: low half first, level times block scale, ties to even, limits, one table for some rows."""
    source = torch.Generator().manual_seed(11)
    packed = torch.randint(0, 256, (2, 4, 16), generator=source, dtype=torch.uint8)
    blocks = torch.randint(0, 127, (2, 4, 2), generator=source, dtype=torch.uint8)
    levels = torch.randn(4, 16, generator=source) * 4
    blocks[0, 0], blocks[0, 1] = 56, 64  # scales 1 and 2
    blocks[:, 1:] |= torch.randint(0, 2, (2, 3, 2), generator=source, dtype=torch.uint8) << 7  # means nothing
    assert blocks.max() >= 128
    levels[0] = torch.arange(16) - 7.5  # every product with 1 is a tie
    levels[0, 15] = 99.0
    packed[0, 0, :8] = torch.arange(0, 16, 2, dtype=torch.uint8) + 16 * torch.arange(1, 16, 2, dtype=torch.uint8)
    packed[0, 1, 0] = 0xFF
    whole = packing.whole_from_levels(packed, blocks, levels)
    assert whole.shape == (2, 4, 32) and whole.dtype == torch.int8
    assert whole[0, 0, :16].tolist() == [-8, -6, -6, -4, -4, -2, -2, 0, 0, 2, 2, 4, 4, 6, 6, 99]
    assert whole[0, 1, :2].tolist() == [127, 127]
    scales = packing.fp8_from_formula(blocks & 127)
    for expert in range(2):
        for row in range(4):
            for column in range(32):
                byte = int(packed[expert, row, column // 2])
                code = byte >> 4 if column % 2 else byte & 15
                level = levels[(expert * 4 + row) // 2, code] * scales[expert, row, column // 16]
                assert int(whole[expert, row, column]) == max(-127, min(127, round(level.item())))
    # The header may call the bytes signed; they are not.
    assert torch.equal(packing.whole_from_levels(packed.view(torch.int8), blocks, levels), whole)
    with pytest.raises(ValueError, match="share"):
        packing.whole_from_levels(packed, blocks, levels[:3])


def test_rounding_to_int8_keeps_empty_rows_and_the_limits() -> None:
    values = torch.tensor([[0.0, 0.0], [1.0, -2.0], [127.0, 0.5]])
    whole, scale = packing.to_int8_rows(values)
    assert whole.tolist() == [[0, 0], [64, -127], [127, 0]]
    assert scale[0] == 0 and torch.isfinite(scale).all()


def test_clamped_gate_follows_its_formula() -> None:
    gate, up = torch.tensor([-3.0, 0.5, 9.0, 9.0]), torch.tensor([1.0, -9.0, 9.0, 0.0])
    held = torch.tensor([-3.0, 0.5, 7.0, 7.0])
    wanted = held / (1 + torch.exp(-1.702 * held)) * (torch.tensor([1.0, -7.0, 7.0, 0.0]) + 1)
    assert torch.allclose(plain.clamped_gate(gate, up, GATE), wanted)


def test_the_sink_factor_equals_a_softmax_with_one_more_score() -> None:
    query, key, value = normal(40, 8, 16), normal(56, 2, 16, seed=2), normal(56, 2, 16, seed=3)
    sink = torch.linspace(-10, 10, 8)
    with_sink, log_sum = plain.attention_plain(query, key, value, sink, rows_per_call=16)
    without, same_sum = plain.attention_plain(query, key, value, torch.full((8,), -1e30))
    assert torch.allclose(log_sum, same_sum)
    out = torch.empty_like(without)
    attention_bf16.apply_sink(without, log_sum, sink, out)
    assert torch.allclose(out, with_sink, atol=1e-6)
    keys, values = (part.repeat_interleave(4, 1).transpose(0, 1) for part in (key, value))
    each = torch.nn.functional.scaled_dot_product_attention(query.transpose(0, 1), keys, values)
    assert torch.allclose(without, each.transpose(0, 1), atol=1e-5)


def test_the_sink_does_not_depend_on_the_block_size(monkeypatch: pytest.MonkeyPatch) -> None:
    output, log_sum, sink = normal(300, 4, 8).to(torch.bfloat16), normal(4, 300), torch.linspace(-2, 2, 4)
    results = []
    for rows in (64, 4096):
        monkeypatch.setattr(attention_bf16, "SINK_ROWS", rows)
        out = torch.empty_like(output)
        attention_bf16.apply_sink(output, log_sum, sink, out)
        results.append(out)
    assert torch.equal(*results)


def test_call_edges_cover_all_rows_and_refuse_odd_blocks() -> None:
    assert attention_bf16.call_edges(300, None) == [(0, 300)]
    assert attention_bf16.call_edges(300, 128) == [(0, 128), (128, 256), (256, 300)]
    for bad in (0, 100):
        with pytest.raises(ValueError):
            attention_bf16.call_edges(300, bad)


def test_torch_accepts_the_attention_call() -> None:
    """Shapes and arguments against the installed torch, with fake tensors and no kernel run."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        query = torch.empty(256, 64, 128, dtype=torch.bfloat16)
        key = torch.empty(300, 8, 128, dtype=torch.bfloat16)
        output, log_sum = attention_bf16.attend(query, key, key, torch.empty(64), rows_per_call=128)
    assert output.shape == query.shape and output.dtype == torch.bfloat16
    assert log_sum.shape == (64, 256) and log_sum.dtype == torch.float32


def test_attention_refuses_wrong_inputs() -> None:
    query = torch.zeros(4, 2, 8)
    with pytest.raises(ValueError, match="BF16"):
        attention_bf16.attend(query, query, query, torch.zeros(2))
    half = query.to(torch.bfloat16)
    with pytest.raises(ValueError, match="sink"):
        attention_bf16.attend(half, half, half, torch.zeros(3))


@pytest.mark.parametrize("module", (attention_bf16, attention_int8))
def test_both_attentions_refuse_sizes_that_do_not_belong_together(module) -> None:
    """Checked before the kernel's library is asked for, so this runs without SageAttention and without a GPU."""
    query, key, sink = (torch.zeros(*size, dtype=torch.bfloat16) for size in ((5, 4, 128), (6, 2, 128), (4,)))
    for given, word in (((query, key, key, sink[:1]), "one sink per query head"),
                        ((query, key, key[:4], sink), "belong together"),
                        ((query[:, :3], key, key, sink[:3]), "belong together"),
                        ((query[..., :64], key, key, sink), "belong together"),
                        ((query.float(), key, key, sink), "BF16")):
        with pytest.raises(ValueError, match=word):
            module.attend(*given)


def test_the_int8_expert_stays_close_to_the_truth_turned_or_not() -> None:
    rows, gate_up, down = normal(33, 256), normal(1024, 256, seed=2) * 0.19, normal(256, 512, seed=3) * 0.044
    truth = plain.expert_plain(rows, gate_up, down, GATE)
    for table in packing.TURNS:
        weights = (*packing.turned_int8(gate_up, table), *packing.turned_int8(down, table))
        for fed in packing.TURNS:
            for undone in packing.TURNS:  # only the file's own table works, for the inputs and for the middle result
                result = plain.expert_int8_plain(packing.turn(rows, table=fed), *weights, 256, undone, GATE)
                decibel = plain.snr_db(result, truth)
                assert decibel > 25 if fed == undone == table else decibel < 3


def test_cards_read_back_and_are_not_proven_yet() -> None:
    table = card.card_table([attention_bf16.CARD, attention_int8.CARD, experts_bf16.CARD_PASS,
                             experts_bf16.CARD_INSIDE, experts_int8.CARD, experts_int8.CARD_TURNED])
    assert len(table) == 6
    for one in table.values():
        assert card.KernelCard.from_json(one.to_json()) == one
        assert not one.proven and not one.runs_on({})
        assert one.turn == ("regular" if one.part == "experts" and one is not experts_int8.CARD else "none")
    with pytest.raises(ValueError, match="two cards"):
        card.card_table([attention_bf16.CARD, attention_bf16.CARD])
    with pytest.raises(ValueError, match="turn must be"):
        dataclasses.replace(experts_bf16.CARD_PASS, turn="hadamard")
    with pytest.raises(ValueError, match="version"):  # a card from before the tables had names
        card.KernelCard.from_json(experts_bf16.CARD_PASS.to_json().replace('"card_version": 3', '"card_version": 1'))


def test_every_small_pass_has_a_card_without_a_record_and_a_twin_that_is_there() -> None:
    cards = (turned_heads.CARD, turned_heads.CARD_GATES, small_passes.CARD_GATED, small_passes.CARD_ADD_UP, route.CARD)
    assert [one.part for one in cards] == ["turned", "gate_heads", "gated", "add_up", "choose"]
    for one in card.card_table(cards).values():
        assert card.KernelCard.from_json(one.to_json()) == one
        assert not one.proven and not one.speeds and not one.versions
        assert one.row_multiple == 1  # a row has the same bytes in any share of the rows
        named = re.findall(r"ops\.(\w+)", one.twin)
        assert all(callable(getattr(ops, name)) for name in named) and bool(named) == (one.part != "add_up")


def test_a_proven_card_names_its_versions() -> None:
    with pytest.raises(ValueError, match="versions"):
        dataclasses.replace(experts_bf16.CARD_PASS, record="a05.json")
    proven = dataclasses.replace(experts_bf16.CARD_PASS, record="a05.json", versions={"torch": "1"},
                                 speeds=(card.Speed("540p", "head", 1.0, 2.0),))
    assert proven.runs_on({"torch": "1", "other": "2"}) and not proven.runs_on({"torch": "2"})
    assert card.KernelCard.from_json(proven.to_json()) == proven
