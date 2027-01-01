"""The text encoder's layers against a second calculation: one row at a time, in FP64, written from the rules."""
from __future__ import annotations

import cmath
import math
import weakref
from collections.abc import Callable
from dataclasses import replace

import pytest
import torch
from torch.autograd.profiler import profile

from dgx_monarch.engine.parts.qwen import costs, memory_rule, published, rotary
from dgx_monarch.engine.parts.qwen.layers import (
    FullState,
    LinearState,
    Turns,
    full_attention,
    linear_attention,
    rms_norm,
    scaled_norm,
)
from dgx_monarch.engine.parts.qwen.sizes import FULL, LINEAR, TextSizes
from dgx_monarch.engine.parts.qwen.text import ROOT, Manner, run_layers, token_rows
from dgx_monarch.engine.parts.weights import HeldTensors

SIZES = TextSizes(
    width=12, inner=20, kinds=(LINEAR, LINEAR, FULL, LINEAR), query_heads=4, key_heads=2, head_width=12, turned=8,
    base=1000.0, sections=(2, 1, 1), linear_key_heads=2, linear_value_heads=6, linear_key_width=6,
    linear_value_width=4, kernel=4, eps=1e-6)
PLAIN = Manner(block=8, at_once=5, state=torch.float32, joined=False)


def _random(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _shapes(sizes: TextSizes) -> dict[str, tuple[int, ...]]:
    width, heads = sizes.width, sizes.linear_value_heads
    queries, keys = sizes.query_heads * sizes.head_width, sizes.key_heads * sizes.head_width
    found: dict[str, tuple[int, ...]] = {"embed_tokens.weight": (30, width)}
    for layer, kind in enumerate(sizes.kinds):
        mine: dict[str, tuple[int, ...]] = {
            "input_layernorm.weight": (width,), "post_attention_layernorm.weight": (width,),
            "mlp.gate_proj.weight": (sizes.inner, width), "mlp.up_proj.weight": (sizes.inner, width),
            "mlp.down_proj.weight": (width, sizes.inner)}
        if kind == LINEAR:
            mine |= {f"linear_attn.{name}": shape for name, shape in {
                "in_proj_qkv.weight": (sizes.asked_width, width), "in_proj_z.weight": (sizes.linear_out, width),
                "in_proj_a.weight": (heads, width), "in_proj_b.weight": (heads, width),
                "conv1d.weight": (sizes.asked_width, 1, sizes.kernel), "A_log": (heads,), "dt_bias": (heads,),
                "norm.weight": (sizes.linear_value_width,), "out_proj.weight": (width, sizes.linear_out)}.items()}
        else:
            mine |= {f"self_attn.{name}.weight": shape for name, shape in {
                "q_proj": (2 * queries, width), "k_proj": (keys, width), "v_proj": (keys, width),
                "o_proj": (width, queries), "q_norm": (sizes.head_width,), "k_norm": (sizes.head_width,)}.items()}
        found |= {f"layers.{layer}.{name}": shape for name, shape in mine.items()}
    return {ROOT + name: shape for name, shape in found.items()}


class Watched(HeldTensors):
    """Random weights that note who asked for what."""

    def __init__(self, sizes: TextSizes = SIZES, kind: torch.dtype = torch.float32) -> None:
        made = {name: _random(*shape, seed=at) * (0.5 if len(shape) > 1 else 0.2)
                for at, (name, shape) in enumerate(_shapes(sizes).items())}
        super().__init__({name: value if name.endswith(("A_log", "attn.norm.weight")) else value.to(kind)
                          for name, value in made.items()})
        self.asked: list[str] = []

    def __getitem__(self, name: str) -> torch.Tensor:
        self.asked.append(name)
        return super().__getitem__(name)


def _run(rows: torch.Tensor, manner: Manner = PLAIN, weights: HeldTensors | None = None, **more: object) -> torch.Tensor:
    positions = torch.arange(rows.shape[0]).expand(3, -1)
    return run_layers(rows, positions, weights or Watched(), SIZES, manner, range(len(SIZES.kinds)), **more)  # type: ignore[arg-type]


def _far(got: torch.Tensor, wanted: torch.Tensor) -> float:
    return float((got.double() - wanted.double()).norm() / wanted.double().norm())


# The second calculation: lists and loops in FP64.

def _logistic(value: float) -> float:
    return 1 / (1 + math.exp(-value))


def _silu(rows: torch.Tensor) -> torch.Tensor:
    return rows * torch.sigmoid(rows)


def _norm(row: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return row / (row.pow(2).mean() + 1e-6) ** 0.5 * scale


def _turned(head: torch.Tensor, position: int) -> torch.Tensor:
    half = SIZES.turned // 2
    out = head.clone()
    for m in range(half):
        number = complex(head[m], head[m + half]) * cmath.exp(1j * position * SIZES.base ** (-m / half))
        out[m], out[m + half] = number.real, number.imag
    return out


def _second_linear(rows: torch.Tensor, take: dict[str, torch.Tensor]) -> torch.Tensor:
    asked = [take["linear_attn.in_proj_qkv.weight"] @ row for row in rows]
    kernel = take["linear_attn.conv1d.weight"][:, 0]
    keys = SIZES.linear_key_heads * SIZES.linear_key_width
    memory = torch.zeros(6, 6, 4, dtype=torch.float64)
    done = []
    for at, row in enumerate(rows):
        mixed = sum((kernel[:, 3 - back] * asked[at - back] for back in range(min(at, 3) + 1)), torch.zeros(1).double())
        mixed = _silu(mixed)
        gate = _silu(take["linear_attn.in_proj_z.weight"] @ row)
        answers = []
        for head in range(6):
            own = head // 3
            query, key = (part[own * 6 : own * 6 + 6] for part in (mixed[:keys], mixed[keys : 2 * keys]))
            query, key = (part / (part.pow(2).sum() + 1e-6) ** 0.5 for part in (query, key))
            value = mixed[2 * keys + 4 * head : 2 * keys + 4 * head + 4]
            raised = float(take["linear_attn.in_proj_a.weight"][head] @ row + take["linear_attn.dt_bias"][head])
            fade = math.exp(-math.exp(take["linear_attn.A_log"][head]) * math.log1p(math.exp(raised)))
            strength = _logistic(float(take["linear_attn.in_proj_b.weight"][head] @ row))
            memory[head] *= fade
            memory[head] += strength * torch.outer(key, value - key @ memory[head])
            answer = (query / 6**0.5) @ memory[head]
            answers.append(_norm(answer, take["linear_attn.norm.weight"]) * gate[4 * head : 4 * head + 4])
        done.append(take["linear_attn.out_proj.weight"] @ torch.cat(answers))
    return torch.stack(done)


def _second_full(rows: torch.Tensor, take: dict[str, torch.Tensor]) -> torch.Tensor:
    keys, values, done = [], [], []
    for at, row in enumerate(rows):
        keys.append([_turned(_norm(part, 1 + take["self_attn.k_norm.weight"]), at)
                     for part in (take["self_attn.k_proj.weight"] @ row).split(12)])
        values.append((take["self_attn.v_proj.weight"] @ row).split(12))
        answers = []
        for head, both in enumerate((take["self_attn.q_proj.weight"] @ row).split(24)):
            query = _turned(_norm(both[:12], 1 + take["self_attn.q_norm.weight"]), at)
            powers = [math.exp(float(query @ key[head // 2]) / 12**0.5) for key in keys]
            mixed = sum((power / sum(powers) * value[head // 2] for power, value in zip(powers, values, strict=True)),
                        torch.zeros(1).double())
            answers.append(mixed * torch.sigmoid(both[12:]))
        done.append(take["self_attn.o_proj.weight"] @ torch.cat(answers))
    return torch.stack(done)


def _second(rows: torch.Tensor, weights: HeldTensors) -> list[torch.Tensor]:
    rows, after = rows.double(), []
    for layer, kind in enumerate(SIZES.kinds):
        front = f"{ROOT}layers.{layer}."
        take = {name.removeprefix(front): weights[name].double() for name in _shapes(SIZES) if name.startswith(front)}
        normed = torch.stack([_norm(row, 1 + take["input_layernorm.weight"]) for row in rows])
        rows = rows + (_second_linear if kind == LINEAR else _second_full)(normed, take)
        for at, row in enumerate(rows.clone()):
            inner = _norm(row, 1 + take["post_attention_layernorm.weight"])
            opened = _silu(take["mlp.gate_proj.weight"] @ inner) * (take["mlp.up_proj.weight"] @ inner)
            rows[at] = row + take["mlp.down_proj.weight"] @ opened
        after.append(rows.clone())
    return after


@pytest.mark.parametrize("joined", [False, True])
def test_every_layer_matches_the_second_calculation(joined: bool) -> None:
    rows, seen = _random(21, 12, seed=90), []
    _run(rows, replace(PLAIN, joined=joined), after_layer=lambda layer, out: seen.append(out))
    wanted = _second(rows, Watched())
    assert len(seen) == len(wanted) == 4
    assert all(_far(own, right) < 5e-6 for own, right in zip(seen, wanted, strict=True))


@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("state", [torch.float32, torch.bfloat16])
def test_pieces_and_separate_calls_give_the_rows_of_one_pass(state: torch.dtype, joined: bool) -> None:
    """Rounding may differ, and no more than that."""
    rows, manner = _random(43, 12, seed=91), replace(PLAIN, state=state, joined=joined)
    limit = 5e-6 if state == torch.float32 else 3e-2
    whole = _run(rows, manner)
    assert whole.dtype == state
    assert _far(_run(rows, replace(manner, piece=16)), whole) < limit
    states: dict = {}
    positions = torch.arange(43).expand(3, -1)
    parts = [run_layers(rows[a:b], positions[:, a:b], Watched(), SIZES, manner, range(4), states=states)
             for a, b in ((0, 1), (1, 3), (3, 19), (19, 43))]
    assert _far(torch.cat(parts), whole) < limit
    half = run_layers(rows, positions, Watched(), SIZES, manner, range(2))
    assert torch.equal(run_layers(half, positions, Watched(), SIZES, manner, range(2, 4)), whole)


@pytest.mark.parametrize("known", [0, 9])
@pytest.mark.parametrize("fault", ["stopped", "unreadable"])
@pytest.mark.parametrize("layer", range(4))
def test_a_call_that_fails_leaves_the_states_as_they_were(known: int, fault: str, layer: int) -> None:
    """So the same rows can be sent again, and no layer reads them twice."""
    rows, positions, states = _random(20, 12, seed=98), torch.arange(20).expand(3, -1), {}

    class Broken(Watched):
        def __getitem__(self, name: str) -> torch.Tensor:
            if fault == "unreadable" and name == f"{ROOT}layers.{layer}.mlp.down_proj.weight":
                raise OSError("unreadable")
            return super().__getitem__(name)

    def stop(done: int, _: torch.Tensor) -> None:
        if fault == "stopped" and done == layer:
            raise OSError("stopped")

    if known:
        run_layers(rows[:known], positions[:, :known], Watched(), SIZES, PLAIN, range(4), states=states)
    before = {at: [part.clone() for part in state] for at, state in states.items()}
    right = dict(states)
    wanted = run_layers(rows[known:], positions[:, known:], Watched(), SIZES, PLAIN, range(4), states=right)
    with pytest.raises(OSError, match=fault):
        run_layers(rows[known:], positions[:, known:], Broken(), SIZES, PLAIN, range(4), states=states, after_layer=stop)
    assert states.keys() == before.keys()
    assert all(torch.equal(part, old) for at in before for part, old in zip(states[at], before[at], strict=True))
    again = run_layers(rows[known:], positions[:, known:], Watched(), SIZES, PLAIN, range(4), states=states)
    assert torch.equal(again, wanted) and states.keys() == right.keys()
    assert all(torch.equal(part, old) for at in right for part, old in zip(states[at], right[at], strict=True))


def test_no_row_sees_a_later_one() -> None:
    rows = _random(30, 12, seed=92)
    other = rows.clone()
    other[17] += 1
    one, two = _run(rows, replace(PLAIN, at_once=1)), _run(other, replace(PLAIN, at_once=1))
    assert _far(one[:17], two[:17]) < 5e-6
    assert (one[17:] != two[17:]).any(dim=1).all()


@pytest.mark.parametrize("piece", [None, 8])
def test_weights_are_asked_for_once_and_layer_by_layer(piece: int | None) -> None:
    weights = Watched()
    _run(_random(20, 12, seed=93), replace(PLAIN, piece=piece), weights)
    assert sorted(weights.asked) == sorted(name for name in _shapes(SIZES) if "layers." in name)
    layers = [int(name.removeprefix(ROOT).split(".")[1]) for name in weights.asked]
    assert layers == sorted(layers)


@pytest.mark.parametrize("piece", [None, 8])
def test_a_layer_is_let_go_before_the_next_one_is_asked_for(piece: int | None) -> None:
    alive: set[str] = set()

    class Lent(Watched):
        """Hands out a copy of each tensor and sees when nobody holds it any more."""

        def __getitem__(self, name: str) -> torch.Tensor:
            layer = name.split(".")[3]
            assert all(other.split(".")[3] == layer for other in alive), f"{alive} are still held at {name}"
            if ".mlp." in name:
                assert not [other for other in alive if "attn" in other]
            copy = super().__getitem__(name).clone()
            alive.add(name)
            weakref.finalize(copy.untyped_storage(), alive.discard, name)
            return copy

    _run(_random(20, 12, seed=97), replace(PLAIN, piece=piece), Lent())
    assert not alive


def test_the_token_table_is_read_by_rows() -> None:
    weights = Watched()
    ids = torch.tensor([3, 29, 3])
    assert torch.equal(token_rows(ids, weights, torch.float32), _random(30, 12, seed=0)[ids] * 0.5)
    assert weights.asked == []


def test_the_small_vectors_can_stay_as_they_are_stored() -> None:
    rows, weights = _random(20, 12, seed=94), Watched(kind=torch.bfloat16)
    manner = replace(PLAIN, state=torch.bfloat16)
    rounded = HeldTensors({name: weights[name].bfloat16() for name in _shapes(SIZES)})
    usual, kept = _run(rows, manner, weights), _run(rows, replace(manner, keep_small=True), weights)
    assert torch.equal(usual, _run(rows, manner, rounded))
    assert not torch.equal(usual, kept)


def test_a_scale_in_fp32_is_not_rounded_before_the_gate() -> None:
    rows, scale = _random(4, 8, seed=95).bfloat16(), torch.full((8,), 0.3)
    assert scaled_norm(rows, scale, 1e-6).dtype == torch.float32
    assert scaled_norm(rows, scale.bfloat16(), 1e-6).dtype == torch.bfloat16
    assert torch.equal(rms_norm(rows, torch.zeros(8), 1e-6), scaled_norm(rows, torch.ones(8).bfloat16(), 1e-6))


def _rounded(rows: torch.Tensor) -> torch.Tensor:
    """One step of the table of number types: calculated in FP32, then rounded to BF16."""
    return rows.float().bfloat16()


def _short(rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _rounded(rows.float() @ weight.float().T)


def _even(rows: torch.Tensor) -> torch.Tensor:
    return rows.float() / (rows.float().square().mean(-1, keepdim=True) + 1e-6).sqrt()


def _bf16_case(layer: int, front: str) -> tuple[torch.Tensor, Callable[[str], torch.Tensor]]:
    weights = Watched(kind=torch.bfloat16)
    return _random(40, 12, seed=96).bfloat16() * 3, lambda name: weights[f"{ROOT}layers.{layer}.{front}{name}"]


@pytest.mark.parametrize("keep_small", [False, True])
def test_linear_attention_rounds_where_the_published_model_rounds(keep_small: bool) -> None:
    rows, take = _bf16_case(0, "")
    own = {name: take(f"linear_attn.{name}.weight") for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")}
    small = [take(f"linear_attn.{name}").to(torch.float32 if keep_small else torch.bfloat16) for name in ("A_log", "norm.weight")]
    kernel = take("linear_attn.conv1d.weight").float()[:, 0]
    whole = torch.cat([torch.zeros(3, SIZES.asked_width), _short(rows, own["in_proj_qkv"]).float()])
    mixed = _rounded(torch.stack([(whole[at : at + 4] * kernel.T).sum(0) for at in range(40)]))
    mixed = _rounded(_silu(mixed.float()))
    query, key, value = mixed[:, :12].view(40, 2, 6), mixed[:, 12:24].view(40, 2, 6), mixed[:, 24:].view(40, 6, 4)
    raised = _short(rows, own["in_proj_a"]).float() + take("linear_attn.dt_bias").float()
    answers, _ = memory_rule.by_rows(memory_rule.Asked(
        memory_rule.unit_query(query, 1e-6)[:, [0, 0, 0, 1, 1, 1]], memory_rule.unit(key, 1e-6)[:, [0, 0, 0, 1, 1, 1]],
        value.float(), -small[0].float().exp() * (1 + raised.exp()).log(),
        _rounded(_short(rows, own["in_proj_b"]).float().sigmoid()).float()), torch.zeros(6, 6, 4))
    even = _rounded(_even(_rounded(answers))).float() * small[1].float()
    opened = (even if keep_small else _rounded(even).float()).flatten(1) * _silu(_short(rows, own["in_proj_z"]).float())
    wanted = _short(_rounded(opened), own["out_proj"])
    got, state = linear_attention(
        rows, LinearState(torch.zeros(3, SIZES.asked_width).bfloat16(), torch.zeros(6, 6, 4)), take, SIZES,
        block=8, at_once=5, keep_small=keep_small)
    assert got.dtype == torch.bfloat16 and state.memory.dtype == torch.float32
    assert _far(got, wanted) < 5e-4


def test_full_attention_rounds_where_the_published_model_rounds() -> None:
    rows, take = _bf16_case(2, "")
    own = {name: take(f"self_attn.{name}.weight") for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")}
    turns = Turns(*rotary.text_turns(torch.arange(40).expand(3, -1), 8, 1000.0, (2, 1, 1), torch.bfloat16))
    assert turns.cos.dtype == torch.bfloat16

    def turned(head: torch.Tensor) -> torch.Tensor:
        one, two, cos, sin = head[:, :4].float(), head[:, 4:8].float(), turns.cos.float(), turns.sin.float()
        return torch.cat([_rounded(_rounded(one * cos).float() - _rounded(two * sin).float()),
                          _rounded(_rounded(two * cos).float() + _rounded(one * sin).float()), head[:, 8:]], dim=1)

    both, key, value = (_short(rows, own[name]) for name in ("q_proj", "k_proj", "v_proj"))
    heads = []
    for head in range(4):
        mine, shared = both[:, 24 * head : 24 * head + 24], slice(12 * (head // 2), 12 * (head // 2) + 12)
        ask, told = (turned(_rounded(_even(part) * (1 + own[name].float())))
                     for part, name in ((mine[:, :12], "q_norm"), (key[:, shared], "k_norm")))
        scores = _rounded(_short(ask, told).float() / 12**0.5).float()
        shares = _rounded(scores.masked_fill(torch.ones(40, 40).triu(1) > 0, -math.inf).softmax(-1))
        heads.append(_rounded(_short(shares, value[:, shared].T).float() * _rounded(mine[:, 12:].float().sigmoid()).float()))
    wanted = _short(torch.cat(heads, dim=1), own["o_proj"])
    nothing = torch.zeros(0, 2, 12).bfloat16()
    got, _ = full_attention(rows, turns, FullState(nothing, nothing), take, SIZES, at_once=7, joined=False)
    assert _far(got, wanted) < 5e-4


def _memory_case(count: int) -> tuple[memory_rule.Asked, torch.Tensor]:
    query, key = (_random(count, 3, 5, seed=seed) for seed in (1, 2))
    return memory_rule.Asked(
        memory_rule.unit_query(query, 1e-6), memory_rule.unit(key, 1e-6), _random(count, 3, 4, seed=3),
        -_random(count, 3, seed=4).exp(), _random(count, 3, seed=5).sigmoid()), _random(3, 5, 4, seed=6)


@pytest.mark.parametrize(("count", "block"), [(1, 8), (8, 8), (37, 8), (37, 1), (37, 64)])
def test_blocks_of_the_memory_rule_match_one_row_after_the_other(count: int, block: int) -> None:
    asked, memory = _memory_case(count)
    answers, after = memory_rule.by_blocks(asked, memory, block)
    right, right_after = memory_rule.by_rows(memory_rule.Asked(*(part.double() for part in asked)), memory.double())
    assert _far(answers, right) < 2e-6 and _far(after, right_after) < 2e-6


def test_a_row_of_zeros_has_no_direction_and_a_faint_one_stays_faint() -> None:
    """The small number stands inside the root: it decides where a row is near zero."""
    rows = torch.tensor([[0.0, 0.0], [1e-3, 0.0], [3.0, 4.0]])
    wanted = torch.tensor([[0.0, 0.0], [0.5**0.5, 0.0], [0.6, 0.8]])
    torch.testing.assert_close(memory_rule.unit(rows, 1e-6), wanted)
    torch.testing.assert_close(memory_rule.unit_query(rows, 1e-6), wanted / 2**0.5)
    torch.testing.assert_close(rms_norm(rows[:2], torch.ones(2), 1e-6), torch.tensor([[0.0, 0.0], [2 / 1.5**0.5, 0.0]]))


def test_a_memory_that_is_wiped_out_does_not_overflow() -> None:
    """Decays this strong make exp of the differences above the diagonal infinite, and the factors zero."""
    asked, memory = _memory_case(20)
    asked = asked._replace(log_decay=torch.full((20, 3), -500.0))
    answers, after = memory_rule.by_blocks(asked, memory, 8)
    right, right_after = memory_rule.by_rows(asked, memory)
    assert answers.isfinite().all() and after.isfinite().all()
    assert _far(answers, right) < 2e-6 and _far(after, right_after) < 2e-6


def test_no_rows_leave_the_memory_alone() -> None:
    asked, memory = _memory_case(0)
    for answers, after in (memory_rule.by_rows(asked, memory), memory_rule.by_blocks(asked, memory, 8)):
        assert answers.shape == (0, 3, 4) and torch.equal(after, memory)


def test_speeds_are_dealt_to_time_height_and_width_in_turn() -> None:
    cos, _ = rotary.text_turns(torch.tensor([[1], [0], [0]]), 64, 1e7, (11, 11, 10), torch.float32)
    time = (cos[0] != 1).nonzero().flatten().tolist()
    assert time and all(m % 3 == 0 for m in time)
    _, sin = rotary.text_turns(torch.tensor([[1], [2], [3]]), 64, 1e7, (11, 11, 10), torch.float32)
    wanted = [math.sin((1 + m % 3) * 1e7 ** (-m / 32)) for m in range(32)]
    torch.testing.assert_close(sin[0], torch.tensor(wanted))
    with pytest.raises(ValueError, match="dealt out"):
        rotary.text_turns(torch.zeros(3, 1), 64, 1e7, (10, 11, 11), torch.float32)


def test_a_piece_may_not_cut_a_block() -> None:
    with pytest.raises(ValueError, match="multiple"):
        Manner(block=8, at_once=5, piece=12)
    with pytest.raises(ValueError, match="positive"):
        Manner(block=8, at_once=5, piece=0)
    with pytest.raises(ValueError, match="BF16 or FP32"):
        Manner(block=8, at_once=5, state=torch.float16)


def test_wrong_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="positions"):
        run_layers(_random(4, 12, seed=1), torch.zeros(3, 5), Watched(), SIZES, PLAIN, range(1))
    with pytest.raises(ValueError, match="neighbouring"):
        run_layers(_random(4, 12, seed=1), torch.zeros(3, 4), Watched(), SIZES, PLAIN, range(5))
    with pytest.raises(ValueError, match="no rows"):
        run_layers(torch.zeros(0, 12), torch.zeros(3, 0), Watched(), SIZES, PLAIN, range(1))


def most_bytes(run: Callable[[], object]) -> int:
    """The most bytes that torch's allocator had given out at once while ``run`` ran."""
    with profile(profile_memory=True) as seen:
        run()
    now = most = 0
    for event in sorted((e for e in seen.kineto_results.events() if e.name() == "[memory]"), key=lambda e: e.start_ns()):
        now += event.nbytes()
        most = max(most, now)
    return most


@pytest.mark.parametrize("piece", [None, 64])
@pytest.mark.parametrize("kind", [LINEAR, FULL])
def test_the_planned_peak_holds(kind: str, piece: int | None) -> None:
    """With the scores written out: torch's joined kernel has scratch space that is large beside tiny rows."""
    sizes = replace(SIZES, kinds=(kind,))
    manner = Manner(block=8, at_once=32, piece=piece, joined=False)
    weights = Watched(sizes, torch.bfloat16)

    def run() -> None:
        rows = torch.ones(256, 12, dtype=torch.bfloat16)
        run_layers(rows, torch.arange(256).expand(3, -1), weights, sizes, manner, range(1))

    planned = costs.text_peak(sizes, 1, 256, costs.Reading(8, 32, piece, False, 2)).work
    assert 0.6 * planned < most_bytes(run) < 1.1 * planned


def test_sizes_and_costs_come_from_the_configuration() -> None:
    """The numbers on the right were read from the published files or worked out by hand from them."""
    text = {
        "hidden_size": 5120, "intermediate_size": 17408, "layer_types": ([LINEAR] * 3 + [FULL]) * 16,
        "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256, "linear_num_key_heads": 16,
        "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6, "rope_parameters": {
            "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10_000_000}}
    sizes = TextSizes.from_config({"text_config": text})
    assert (sizes.turned, sizes.asked_width, sizes.linear_out) == (64, 10240, 6144)
    assert costs.layer_numbers(sizes, LINEAR) == 5120 * (10240 + 3 * 17408 + 2 * 6144 + 2 * 48) + 40960
    assert costs.layer_numbers(sizes, FULL) == 5120 * (12288 + 2 * 1024 + 6144 + 3 * 17408)
    memories = 47 * (3_145_728 + 3 * 10240 * 2)
    assert costs.handed_on(sizes, 62, 0, 2) == memories
    assert costs.handed_on(sizes, 62, 100, 2) == memories + 100 * 61_440
    one, two = (costs.text_work(sizes, 62, rows, published.MEMORY_BLOCK) for rows in (100, 200))
    assert two - 2 * one == 15 * 2 * 100**2 * 6144
    with pytest.raises(ValueError, match="hidden_act"):
        TextSizes.from_config({"text_config": text | {"hidden_act": "gelu"}})
