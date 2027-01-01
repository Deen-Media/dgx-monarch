"""The plain truth, the packed formats and the kernel card, on the CPU."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from dgx_monarch.engine.kernels import (  # noqa: E402
    attention_bf16,
    attention_int8,
    card,
    experts_bf16,
    experts_int8,
    packing,
    plain,
)


def normal(*size: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(*size, generator=torch.Generator().manual_seed(seed))


def test_bit_placement_gives_every_fp4_and_fp8_number() -> None:
    codes = torch.arange(16)
    assert torch.equal(packing.fp4_from_bits(codes), packing.fp4_from_table(codes))
    scales = torch.arange(128)
    assert torch.equal(packing.fp8_from_bits(scales), packing.fp8_from_formula(scales))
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


def sign_matrix() -> torch.Tensor:
    signs = torch.ones(1, 1)
    for _ in range(8):
        signs = torch.cat((torch.cat((signs, signs), 1), torch.cat((signs, -signs), 1)), 0)
    return signs


def test_the_turn_is_the_sign_matrix_and_its_own_inverse() -> None:
    values = normal(7, 512)
    by_matrix = (values.reshape(7, 2, 256) @ sign_matrix() / 16).reshape(7, 512)
    assert torch.allclose(packing.turn(values), by_matrix, atol=1e-5)
    assert torch.allclose(packing.turn(packing.turn(values)), values, atol=1e-5)
    with pytest.raises(ValueError):
        packing.turn(normal(2, 100))


def test_the_turn_splits_into_two_products_of_sixteen() -> None:
    """The arithmetic of ``triton_parts.turn_tile``, with its FP16 steps, is exact for whole numbers."""
    line = torch.arange(16)
    both = line[:, None] & line[None, :]
    both = both ^ (both >> 2)
    signs = (1 - 2 * ((both ^ (both >> 1)) & 1)).float()
    whole = torch.randint(-127, 128, (4, 256), generator=torch.Generator().manual_seed(3)).float()
    whole[0], whole[1] = 127.0, -127.0
    low = whole.reshape(64, 16) @ signs
    assert torch.equal(low.to(torch.float16).float(), low)
    mixed = low.reshape(4, 16, 16).transpose(1, 2).reshape(64, 16)
    back = (mixed @ signs).reshape(4, 16, 16).transpose(1, 2).reshape(4, 256)
    assert torch.equal(back, packing.turn(whole, factor=1.0))


def test_turned_weights_come_back_and_turned_inputs_give_the_same_product() -> None:
    weights, rows = normal(24, 512, seed=4), normal(9, 512, seed=5)
    whole, scale = packing.turned_int8(weights)
    assert whole.dtype == torch.int8 and scale.shape == (24,)
    back, out_scale = packing.turn_back(whole, scale)
    restored = back.float() * out_scale[:, None]
    assert plain.snr_db(restored, weights) > 35
    by_weights = rows @ (packing.turn(whole.float()) * scale[:, None]).T
    by_inputs = packing.turn(rows) @ (whole.float() * scale[:, None]).T
    assert plain.snr_db(by_inputs, by_weights) > 100


def test_the_kernels_way_to_turn_equals_the_exact_one_up_to_fp16() -> None:
    values = normal(7, 512)
    assert plain.snr_db(packing.turn_fp16(values), packing.turn(values)) > 60
    whole = torch.randint(-127, 128, (5, 256)).float()
    assert torch.equal(packing.turn_fp16(whole), packing.turn(whole))


def test_rounding_to_int8_keeps_empty_rows_and_the_limits() -> None:
    values = torch.tensor([[0.0, 0.0], [1.0, -2.0], [127.0, 0.5]])
    whole, scale = packing.to_int8_rows(values)
    assert whole.tolist() == [[0, 0], [64, -127], [127, 0]]
    assert scale[0] == 0 and torch.isfinite(scale).all()


def test_clamped_gate_follows_its_formula() -> None:
    gate, up = torch.tensor([-3.0, 0.5, 9.0, 9.0]), torch.tensor([1.0, -9.0, 9.0, 0.0])
    held = torch.tensor([-3.0, 0.5, 7.0, 7.0])
    wanted = held / (1 + torch.exp(-1.702 * held)) * (torch.tensor([1.0, -7.0, 7.0, 0.0]) + 1)
    assert torch.allclose(plain.clamped_gate(gate, up), wanted)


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
    pytest.importorskip("torch.nn.attention.varlen")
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


def test_the_int8_expert_stays_close_to_the_truth_turned_or_not() -> None:
    rows, gate_up, down = normal(33, 256), normal(1024, 256, seed=2) * 0.19, normal(256, 512, seed=3) * 0.044
    truth = plain.expert_plain(rows, gate_up, down)
    for turned in (False, True):
        low, high = ((packing.turn(w) if turned else w) for w in (gate_up, down))
        (gate, gate_scale), (small, small_scale) = packing.to_int8_rows(low), packing.to_int8_rows(high)
        fed = packing.turn(rows) if turned else rows
        result = plain.expert_int8_plain(fed, gate, gate_scale, small, small_scale, 256, turned)
        assert plain.snr_db(result, truth) > 25
        if turned:  # a kernel that forgets the turn is not close at all
            wrong = plain.expert_int8_plain(fed, gate, gate_scale, small, small_scale, 256, False)
            assert plain.snr_db(wrong, truth) < 3


def test_cards_read_back_and_are_not_proven_yet() -> None:
    table = card.card_table([attention_bf16.CARD, attention_int8.CARD, experts_bf16.CARD, experts_int8.CARD])
    assert len(table) == 4
    for one in table.values():
        assert card.KernelCard.from_json(one.to_json()) == one
        assert not one.proven and not one.runs_on({})
    with pytest.raises(ValueError, match="two cards"):
        card.card_table([attention_bf16.CARD, attention_bf16.CARD])


def test_a_proven_card_names_its_versions() -> None:
    import dataclasses
    with pytest.raises(ValueError, match="versions"):
        dataclasses.replace(experts_bf16.CARD, record="a05.json")
    proven = dataclasses.replace(experts_bf16.CARD, record="a05.json", versions={"torch": "1"},
                                 speeds=(card.Speed("540p", "head", 1.0, 2.0),))
    assert proven.runs_on({"torch": "1", "other": "2"}) and not proven.runs_on({"torch": "2"})
    assert card.KernelCard.from_json(proven.to_json()) == proven
