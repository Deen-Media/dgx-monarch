"""The engine's operations for rows with classes, fused experts and streams of their own, each against a second version.

The rule numbers are those of the specification of MAGI-2, the first model that needs these operations.
"""
from __future__ import annotations

import math
from itertools import pairwise

import pytest
import torch

from dgx_monarch.engine import ops

FP32, BF16 = torch.float32, torch.bfloat16
REAL = ops.Activation(7.0, 1.702, 1.0)
PLAIN = ops.Activation(math.inf, 1.0, 0.0)


def _random(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _close(got: torch.Tensor, wanted: torch.Tensor, rtol: float = 1e-4, atol: float = 1e-5) -> None:
    torch.testing.assert_close(got.double(), wanted.double(), rtol=rtol, atol=atol)


def _classes(count: int) -> torch.Tensor:
    """Classes in runs and in turns, so that some blocks hold one class and others all three."""
    mixed = torch.randint(0, 3, (count,), generator=torch.Generator().manual_seed(9))
    return torch.where(torch.arange(count) < 150, torch.zeros_like(mixed), mixed)


def test_every_class_sees_whole_blocks_and_only_where_it_is() -> None:
    """S-SEQ-2 without the sorting: a row keeps its place, and an absent class costs no call."""
    calls: list[tuple[int, int]] = []

    def function(index: int):
        return lambda block: (calls.append((index, len(block))), block * (index + 1))[1]

    classes = torch.tensor([0] * 128 + [1] * 60 + [2] * 68 + [1] * 3)
    rows = _random(259, 4)
    got = ops.in_blocks_by_class([function(index) for index in range(3)], classes, rows)
    assert torch.equal(got, rows * (classes + 1)[:, None])
    assert calls == [(0, 128), (1, 128), (2, 128), (1, 128)]
    assert ops.in_blocks_by_class([function(0)], classes[:0], rows[:0]).shape == (0, 4)
    with pytest.raises(ValueError, match="class lies outside"):
        ops.in_blocks_by_class([function(0), function(1)], classes, rows)


def test_products_and_norms_take_the_block_of_the_row() -> None:
    """S-LIN-1, S-NORM-1 and S-NORM-3."""
    rows, classes, weights, scales = _random(300, 9), _classes(300), _random(3, 5, 9, seed=1), _random(3, 9, seed=2)
    products, norms = ops.linear_by_class(rows, weights, classes), ops.rms_norm_by_class(rows, scales, classes, 0.25)
    heads = ops.rms_norm_by_class(rows[:, None].expand(300, 2, 9), scales, classes, 0.25)
    for n in range(0, 300, 7):
        x, block = rows[n].double(), classes[n]
        _close(products[n], weights[block].double() @ x)
        wanted = x / math.sqrt(sum(float(v) ** 2 for v in x) / 9 + 0.25) * scales[block].double()
        _close(norms[n], wanted)
        _close(heads[n, 1], wanted)


@pytest.mark.parametrize("eps", [0.5, None])
def test_the_product_of_a_row_over_its_own_size(eps: float | None) -> None:
    """S-HC-1 with its bias, and S-OUT-1 without them."""
    rows, classes, weights, bias = _random(200, 12) * 3, _classes(200), _random(3, 4, 12, seed=1), _random(4, seed=2)
    got = ops.rms_linear_by_class(rows, weights, classes, bias, eps)
    bare = ops.rms_linear_by_class(rows.to(BF16), weights, classes, None, eps)
    for n in (0, 149, 151, 199):
        x = rows[n].double()
        size = 1.0 if eps is None else math.sqrt(float(x @ x) / 12 + eps)
        _close(got[n], weights[classes[n]].double() @ x / size + bias.double())
        _close(bare[n], weights[classes[n]].double() @ rows[n].to(BF16).double() / (
            1.0 if eps is None else math.sqrt(float(rows[n].to(BF16).double().square().mean()) + eps)))


def test_the_activation_by_the_printed_values() -> None:
    """S-ACT-1."""
    gate, up = torch.tensor([1, -1, 0.5, 2, 9, -20]), torch.tensor([1, 0.5, 0, -3, 9, 1])
    wanted = [1.691592, -0.231306, 0.350388, -3.871317, 55.999625]
    got = ops.clamped_gate(gate, up, REAL)
    assert got[:5].tolist() == pytest.approx(wanted, abs=5e-6)
    assert float(got[5]) == pytest.approx(-6.6e-14, rel=0.02)
    assert ops.clamped_gate(torch.tensor([30.0]), torch.tensor([-30.0]), REAL).item() == pytest.approx(7 * -6, rel=1e-4)


def test_the_plain_gated_unit_is_the_same_function_with_other_numbers() -> None:
    """S-ACT-2, its variant."""
    gate, up = 9 * _random(500), 9 * _random(500, seed=1)
    _close(ops.clamped_gate(gate, up, PLAIN), torch.nn.functional.silu(gate.double()) * up.double())


def test_the_two_layouts_of_a_fused_matrix() -> None:
    """S-ACT-3, on the numbers 0 to 7."""
    row = torch.arange(8)[None]
    wanted = {
        "gate half first": ([0, 1, 2, 3], [4, 5, 6, 7]), "up half first": ([4, 5, 6, 7], [0, 1, 2, 3]),
    }
    for layout, (gate, up) in wanted.items():
        found = ops.split_fused(row, layout)
        assert (found[0][0].tolist(), found[1][0].tolist()) == (gate, up)
    for bad in ("halves", "even rows gate"):
        with pytest.raises(ValueError, match="unknown layout"):
            ops.split_fused(row, bad)
    with pytest.raises(ValueError, match="do not split"):
        ops.split_fused(row[:, :7], "gate half first")


def test_the_dense_product_of_each_class_and_its_roundings() -> None:
    """S-DENSE-1, S-EXP-6 and S-EXP-7: the hidden values and the answer are BF16, the products FP32."""
    rows, classes = _random(200, 6).to(BF16), _classes(200)
    both, down = _random(3, 20, 6, seed=1).to(BF16), _random(3, 6, 10, seed=2).to(BF16)
    got = ops.fused_dense_by_class(rows, both, down, classes, "up half first", REAL, BF16)
    assert got.dtype == BF16
    exact = ops.fused_dense_by_class(rows, both, down, classes, "up half first", REAL, FP32)
    for n in (3, 150, 152, 199):
        product = both[classes[n]].double() @ rows[n].double()
        low, held = product[10:].clamp(max=7), product[:10].clamp(-7, 7)
        hidden = low * torch.special.expit(1.702 * low) * (held + 1)
        _close(exact[n], down[classes[n]].double() @ hidden)
        rounded = down[classes[n]].double() @ hidden.float().to(BF16).double()
        assert (got[n].double() - rounded).abs().max() <= rounded.abs().max() * 2**-8


def test_both_forms_of_the_scored_sink_agree() -> None:
    """S-ATT-6, S-ATT-7 and S-CHECK-2: the sink as one more key, against a factor made from the log of the sum."""
    queries, keys, values = _random(140, 6, 8, seed=1), _random(200, 3, 8, seed=2), _random(200, 3, 8, seed=3)
    sinks = torch.tensor([-10.0, 0.0, 10.0, 1.0, -1.0, 3.0])
    got = ops.scored_sink_attention(queries, keys, values, sinks)
    for head in range(6):
        scores = queries[:, head].double() @ keys[:, head // 2].double().T / math.sqrt(8)
        plain = torch.softmax(scores, -1) @ values[:, head // 2].double()
        _close(got[:, head], plain * torch.sigmoid(torch.logsumexp(scores, -1) - sinks[head])[:, None])


@pytest.mark.parametrize("count", [1, 2, 7, 200, 641])
def test_more_heads_in_a_call_change_no_byte(count: int) -> None:
    """The sink's own row of zeros keeps a single key from turning the product into one of a matrix and a vector."""
    queries, keys, values = _random(300, 24, 32, seed=1), _random(count, 3, 32, seed=2), _random(count, 3, 32, seed=3)
    sinks, one = _random(24, seed=4), ops.BLOCK_ROWS * (count + 1)
    alone = ops.scored_sink_attention(queries, keys, values, sinks, 1)
    for heads in (2, 5, 8, 24, 100):
        assert torch.equal(ops.scored_sink_attention(queries, keys, values, sinks, heads * one), alone), heads


def test_the_sink_by_hand() -> None:
    """S-ATT-7: a log of the sum of 2 and a sink of 1 give the factor 0.731059. Two equal keys make the 2."""
    score = (2 - math.log(2)) * math.sqrt(4)
    query, keys = torch.tensor([[[1.0, 0, 0, 0]]]), torch.tensor([[[score, 0, 0, 0]], [[score, 0, 0, 0]]])
    got = ops.scored_sink_attention(query, keys, torch.ones(2, 1, 4), torch.tensor([1.0]))
    assert got[0, 0].tolist() == pytest.approx([0.731059] * 4, abs=1e-6)
    none = ops.scored_sink_attention(query, keys[:0], torch.ones(0, 1, 4), torch.tensor([1.0]))
    assert not none.any()


def test_the_scored_sink_refuses_what_does_not_fit() -> None:
    rows = _random(3, 2, 4)
    with pytest.raises(ValueError, match="do not fit together"):
        ops.scored_sink_attention(rows, rows, rows[:2], torch.zeros(2))
    three = _random(3, 3, 4)
    for keys, sinks in ((rows, 3), (three, 2), (rows[:, :0], 2)):
        with pytest.raises(ValueError, match="do not group"):
            ops.scored_sink_attention(rows, keys, keys, torch.zeros(sinks))


def test_a_gate_scales_its_whole_head() -> None:
    """S-ATT-8."""
    rows, gates = _random(130, 3, 4), _random(130, 3, seed=1)
    _close(ops.gate_heads(rows.to(BF16), gates), rows.to(BF16).double() / (1 + torch.exp(-gates.double()))[..., None])


def test_the_share_of_two_experts_by_hand() -> None:
    """S-ROUTE-3: logits 1 and 0 and the factor 5.16 give 3.064243 and 2.095757."""
    experts, shares = ops.route_by_logistic(
        torch.ones(1, 1, 1), torch.tensor([[[1.0], [0.0]]]), torch.zeros(1, 2), 2, 5.16, 1e-12, False)
    assert experts.tolist() == [[[0, 1]]]
    assert shares[0, 0].tolist() == pytest.approx([3.064243, 2.095757], abs=1e-6)


def test_the_floor_holds_when_every_score_is_nothing() -> None:
    """S-ROUTE-3: scores near exp(-60) stay small in place of summing to the factor."""
    _, shares = ops.route_by_logistic(
        torch.ones(1, 1, 1), torch.full((1, 4, 1), -60.0), torch.zeros(1, 4), 2, 5.16, 1e-12, False)
    assert shares[0, 0].tolist() == pytest.approx([5.16 * math.exp(-60) / 1e-12] * 2, rel=1e-4)


@pytest.mark.parametrize("on_logit", [False, True])
def test_routing_matches_a_written_out_choice(on_logit: bool) -> None:
    """S-ROUTE-1 to S-ROUTE-3: every head alone, the bias in the choice only, eight shares that sum to 5.16."""
    rows, router, bias = _random(150, 4, 6), 2 * _random(4, 20, 6, seed=1), _random(4, 20, seed=2)
    experts, shares = ops.route_by_logistic(rows, router, bias, 8, 5.16, 1e-12, on_logit)
    _close(shares.sum(-1), torch.full((150, 4), 5.16))
    for n in range(0, 150, 3):
        for head in range(4):
            logits = [sum(float(a) * float(b) for a, b in zip(line, rows[n, head], strict=True)) for line in router[head]]
            scores = [1 / (1 + math.exp(-logit)) for logit in logits]
            ranks = [(logits[e] if on_logit else scores[e]) + float(bias[head, e]) for e in range(20)]
            chosen = sorted(range(20), key=lambda e, ranks=ranks: (-ranks[e], e))[:8]
            assert experts[n, head].tolist() == chosen
            _close(shares[n, head], torch.tensor([5.16 * scores[e] / sum(scores[c] for c in chosen) for e in chosen]))


def test_a_tie_goes_to_the_lower_expert_and_the_bias_can_break_it() -> None:
    """S-ROUTE-2."""
    def choose(bias: torch.Tensor) -> tuple[list[int], list[float]]:
        experts, shares = ops.route_by_logistic(torch.ones(1, 1, 3), torch.zeros(1, 9, 3), bias, 3, 5.16, 1e-12, False)
        return experts[0, 0].tolist(), shares[0, 0].tolist()

    assert choose(torch.zeros(1, 9))[0] == [0, 1, 2]
    pushed = torch.zeros(1, 9)
    pushed[0, 7] = 0.1
    chosen, shares = choose(pushed)
    assert chosen == [7, 0, 1] and shares == pytest.approx([1.72] * 3)
    with pytest.raises(ValueError, match="do not fit together"):
        ops.route_by_logistic(torch.ones(1, 1, 3), torch.zeros(1, 9, 3), torch.zeros(1, 8), 3, 5.16, 1e-12, False)


def test_fused_experts_match_one_row_at_a_time() -> None:
    """S-EXP-3 and S-EXP-4."""
    rows, router = _random(150, 3, 5), _random(3, 10, 5, seed=1)
    both, down = _random(3, 10, 8, 5, seed=2).to(BF16), _random(3, 10, 5, 4, seed=3).to(BF16)
    experts, shares = ops.route_by_logistic(rows, router, torch.zeros(3, 10), 4, 5.16, 1e-12, False)
    done = ops.grouped_fused_experts(rows, experts, shares, both, down, "gate half first", REAL, FP32)
    for n in (0, 77, 149):
        for head in range(3):
            wanted = torch.zeros(5, dtype=torch.float64)
            for expert, share in zip(experts[n, head], shares[n, head], strict=True):
                gate, up = (both[head, expert].double() @ rows[n, head].double()).split(4)
                gate = gate.clamp(max=7)
                wanted += float(share) * (down[head, expert].double() @ (
                    gate * torch.special.expit(1.702 * gate) * (up.clamp(-7, 7) + 1)))
            _close(done.rows[n, head], wanted)
    assert int(done.loads.sum()) == 150 * 3 * 4


def test_the_answers_of_the_experts_are_added_in_rising_order_and_not_rounded() -> None:
    """S-EXP-4 and S-TYPE-1: each answer is BF16, the sum FP32, whatever the order of the choice."""
    both, down = _random(1, 6, 8, 5, seed=2).to(BF16), _random(1, 6, 5, 4, seed=3).to(BF16)
    rows, shares = _random(40, 1, 5).to(BF16), torch.rand(40, 1, 3, generator=torch.Generator().manual_seed(1))
    numbers = ("gate half first", REAL, BF16)
    chosen = torch.tensor([4, 0, 2]).expand(40, 1, 3)
    got = ops.grouped_fused_experts(rows, chosen, shares, both, down, *numbers).rows[:, 0]
    wanted = torch.zeros(40, 5)
    for slot in (1, 2, 0):  # experts 0, 2, 4
        expert = int(chosen[0, 0, slot])
        answer = ops.in_blocks(ops.fused_product(both[0, expert], down[0, expert], *numbers), rows[:, 0])
        assert answer.dtype == BF16
        wanted = wanted + answer.float() * shares[:, 0, slot, None]
    assert torch.equal(got, wanted)
    assert not torch.equal(got, got.to(BF16).float())


def test_the_mixing_table_by_the_printed_values() -> None:
    """S-HC-4."""
    table = 3 * torch.eye(4)
    table[2, 1] = 1
    wanted = torch.tensor([
        [0.870343, 0.036534, 0.049791, 0.043332], [0.049792, 0.843202, 0.057214, 0.049792],
        [0.036535, 0.083731, 0.843200, 0.036535], [0.043332, 0.036534, 0.049791, 0.870343]])
    _close(ops.balanced(table[None], 20, 1e-12, False)[0], wanted, rtol=0, atol=2e-6)


def test_the_second_form_of_the_mixing_table_by_the_printed_values() -> None:
    """S-HC-4, O60: each row sums to one, the columns need not, and a large entry does no harm."""
    table = 3 * torch.eye(4)
    table[2, 1] = 1
    wanted = torch.full((4, 4), 0.043317) + (0.870049 - 0.043317) * torch.eye(4)
    wanted[2] = torch.tensor([0.040316, 0.109591, 0.809776, 0.040316])
    got = ops.row_shares(torch.stack([table, table + 500]))
    _close(got, wanted.expand(2, 4, 4), rtol=0, atol=1e-6)
    _close(got.sum(-1), torch.ones(2, 4))


def test_twenty_rounds_do_not_wash_out_how_they_start() -> None:
    """S-HC-4, O60. In trained tables two new streams copy one old stream, each with a gap of about thirty.

    When every row starts as a softmax, twenty rounds leave such a pair alone. Without that start they part it, and a
    number added to a whole row changes the answer. No such number was ever trained.
    """
    table = torch.tensor([[20.9, -5.9, -9.5, -8.2], [-8.4, 1.3, 0.4, -0.1], [-6.7, -3.2, 2.6, 2.6], [21.7, -6.1, -8.6, -8.7]])
    shifted = table + torch.tensor([[0.0], [20.0], [20.0], [0.0]])
    started, plain = (ops.balanced(given, 20, 1e-12, False) for given in (ops.row_logs(table[None]), table[None]))
    assert started[0, [0, 3], 0].min() > 0.98
    _close(ops.balanced(ops.row_logs(shifted[None]), 20, 1e-12, False), started, rtol=0, atol=1e-5)
    assert plain[0, [0, 3], 0].max() < 0.65
    assert (ops.balanced(shifted[None], 20, 1e-12, False) - plain).abs().max() > 0.1
    _close(ops.row_logs(table[None]).exp(), ops.row_shares(table[None]))


def test_a_mixing_table_sums_to_one_both_ways() -> None:
    """S-HC-4 and S-CHECK-2, with the order of the two divisions and the largest entry taken off."""
    tables = _random(140, 4, 4)
    for rows_first, last in ((False, -1), (True, -2)):
        shares = ops.balanced(tables, 20, 1e-12, rows_first)
        _close(shares.sum(last), torch.ones(140, 4), rtol=0, atol=1e-6)
        _close(shares.sum(-3 - last), torch.ones(140, 4), rtol=0, atol=0.02)
        _close(ops.balanced(tables + 500, 20, 1e-12, rows_first), shares)
    _close(ops.balanced(tables.transpose(1, 2), 20, 1e-12, True), ops.balanced(tables, 20, 1e-12, False).transpose(1, 2))
    once = torch.exp(tables[0].double() - tables[0].max())
    once = once / (once.sum(0) + 0.5)
    _close(ops.balanced(tables[:1], 1, 0.5, False)[0], once / (once.sum(1, keepdim=True) + 0.5))


def test_streams_with_weights_of_each_row_match_the_matrix_form() -> None:
    """S-HC-3 and S-HC-5: read shares are not divided by their sum, and row i of the table makes new stream i."""
    state, answer = _random(135, 4, 9, seed=1), _random(135, 9, seed=2)
    read, mix, write = _random(135, 4, seed=3), _random(135, 4, 4, seed=4), _random(135, 4, seed=5)
    _close(ops.read_streams_by_row(state, read, FP32), torch.einsum("ns,nsw->nw", read, state))
    wanted = torch.einsum("nij,njw->niw", mix, state) + write[..., None] * answer[:, None]
    _close(ops.write_streams_by_row(state, answer, mix, write, FP32), wanted)
    for function, given in ((ops.read_streams_by_row, (state, read)), (ops.write_streams_by_row, (state, answer, mix, write))):
        assert torch.equal(function(*given, BF16), function(*given, FP32).to(BF16))  # one rounding, at the end
    with pytest.raises(ValueError, match="do not fit the streams"):
        ops.read_streams_by_row(state, read[:, :3], FP32)
    with pytest.raises(ValueError, match="do not fit the streams"):
        ops.write_streams_by_row(state, answer, mix[:, :3], write, FP32)


def test_the_logistic_function_with_a_gain() -> None:
    """S-HC-2."""
    assert ops.logistic(torch.tensor([[0.0, 1.0]]), 2.0)[0].tolist() == pytest.approx([1.0, 1.462117])


def _waves(value: float, **more) -> torch.Tensor:
    given = {"scale": 1000.0, "base": 10000.0, "sine_first": False, "alternating": False} | more
    return ops.waves(torch.tensor([0.0, value], dtype=torch.float64), 32, **given)


def test_the_time_feature_by_the_printed_values() -> None:
    """S-TIME-2."""
    zero, half = _waves(0.5)
    assert zero.tolist() == [1.0] * 32 + [0.0] * 32
    assert half[[0, 1, 2, 32, 33]].tolist() == pytest.approx(
        [-0.883849, -0.455753, -0.001880, -0.467772, -0.890107], abs=1e-6)


def test_the_forms_of_the_time_feature() -> None:
    """S-TIME-2, its variants: each against the sine and cosine of one angle at its own place."""
    for scale in (1000.0, 1.0):
        for base in (10000.0, 100.0):
            for sine_first in (False, True):
                for alternating in (False, True):
                    got = _waves(0.37, scale=scale, base=base, sine_first=sine_first, alternating=alternating)[1]
                    for pair in (0, 5, 31):
                        turn = 0.37 * scale / base ** (pair / 32)
                        first, second = (2 * pair, 2 * pair + 1) if alternating else (pair, pair + 32)
                        cosine, sine = (second, first) if sine_first else (first, second)
                        assert float(got[cosine]) == pytest.approx(math.cos(turn), abs=1e-6)
                        assert float(got[sine]) == pytest.approx(math.sin(turn), abs=1e-6)


def test_angles_from_named_bands_and_any_pairing() -> None:
    """S-ROPE-3 and S-ROPE-4: the axis slowest, the band fastest, and channels that no pair names left alone."""
    places = torch.tensor([[2.0, -1.5], [0.0, 0.25]], dtype=torch.float64)
    angles = ops.band_angles(places, [[1.0, 0.5], [3.0, 0.1]])
    _close(angles, torch.tensor([[2.0, 1.0, -4.5, -0.15], [0, 0, 0.75, 0.025]]))
    rows = _random(2, 3, 10)
    first, second = [7, 0, 2, 9], [1, 5, 3, 8]
    got = ops.rotate_pairs(rows, angles, first, second)
    assert torch.equal(got[..., [4, 6]], rows[..., [4, 6]])
    for n in range(2):
        for pair, (a, b) in enumerate(zip(first, second, strict=True)):
            cos, sin = math.cos(float(angles[n, pair])), math.sin(float(angles[n, pair]))
            _close(got[n, :, a], rows[n, :, a].double() * cos - rows[n, :, b].double() * sin)
            _close(got[n, :, b], rows[n, :, b].double() * cos + rows[n, :, a].double() * sin)
    with pytest.raises(ValueError, match="different channels"):
        ops.rotate_pairs(rows, angles, first, [1, 5, 3, 7])
    with pytest.raises(ValueError, match="different channels"):
        ops.rotate_pairs(rows, angles, first, [1, 5, 3, 10])
    with pytest.raises(ValueError, match="4 angles"):
        ops.rotate_pairs(rows, angles, first[:3], second[:3])
    with pytest.raises(ValueError, match="position columns"):
        ops.band_angles(places, [[1.0]])


@pytest.mark.parametrize("edges", [(0, 128, 641), (0, 384, 512, 640, 641)])
def test_rows_cut_on_block_edges_give_equal_bytes(edges: tuple[int, ...]) -> None:
    rows, classes, scales = _random(641, 4, 16, seed=1), _classes(641), _random(3, 16, seed=2)
    keys, tables = _random(641, 2, 16, seed=3), _random(641, 4, 4, seed=4)
    both, down = _random(3, 24, 16, seed=5), _random(3, 16, 12, seed=6)
    functions = (
        lambda part: ops.linear_by_class(rows[part, 0], both, classes[part]),
        lambda part: ops.rms_norm_by_class(rows[part], scales, classes[part], 1e-6),
        lambda part: ops.rms_linear_by_class(rows[part, 0], both, classes[part], None, 1e-6),
        lambda part: ops.fused_dense_by_class(rows[part, 0], both, down, classes[part], "up half first", REAL, BF16),
        lambda part: ops.scored_sink_attention(rows[part], keys, keys, scales[0, :4]),
        lambda part: ops.gate_heads(rows[part], tables[part, 0]),
        lambda part: ops.balanced(tables[part], 20, 1e-12, False),
        lambda part: ops.row_shares(tables[part]),
        lambda part: ops.row_logs(tables[part]),
        lambda part: ops.logistic(tables[part], 2.0),
        lambda part: ops.read_streams_by_row(rows[part], tables[part, 0], BF16),
        lambda part: ops.write_streams_by_row(rows[part], rows[part, 1], tables[part], tables[part, 1], BF16),
        lambda part: ops.waves(rows[part, 0, 0], 32, 1000.0, 10000.0, False, False),
        lambda part: ops.rotate_pairs(rows[part], tables[part].flatten(1)[:, :8], range(8), range(8, 16)),
        lambda part: ops.route_by_logistic(rows[part], both[:1].expand(4, 24, 16), tables[:4, 0].repeat(1, 6), 8, 5.16,
                                           1e-12, False)[1],
    )
    for function in functions:
        pieces = [function(slice(a, b)) for a, b in pairwise(edges)]
        assert torch.equal(torch.cat(pieces), function(slice(0, 641)))
