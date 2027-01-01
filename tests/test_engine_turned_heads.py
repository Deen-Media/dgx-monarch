"""Norm and turn of queries and keys, and the head gates: the kernel's real code in Triton's interpreter."""
from __future__ import annotations

from typing import Any

import pytest
import torch

pytest.importorskip("triton")

from benchmark.engine.a18_small_passes import distance
from benchmark.engine.kernel_bench import same_bytes

from dgx_monarch.engine import ops
from dgx_monarch.engine.kernels.turned_heads import gate_heads, turned
from dgx_monarch.engine.maths.contract import TurnRule
from engine_small_helpers import interpreted, small_kernels, watch_memory  # noqa: F401 (every test here runs in them)

WIDTH, SMALL = 16, 1e-6
RULES = {"two halves": TurnRule(6, 6), "neighbours": TurnRule(6, 1), "inside each axis": TurnRule(6, 2),
         "the whole width": TurnRule(8, 8)}


def make(rows: int, heads: int, rule: TurnRule, classes: int, seed: int = 1, beside: int = 0) -> dict[str, Any]:
    """Random heads as a part of a product that holds ``beside`` more numbers in each row."""
    source = torch.Generator().manual_seed(seed)
    product = torch.randn(rows, heads * WIDTH + beside, generator=source).to(torch.bfloat16)
    return {"heads": product[:, :heads * WIDTH].unflatten(1, (heads, WIDTH)),
            "scales": 1.0 + 0.1 * torch.randn(classes, WIDTH, generator=source),
            "classes": torch.randint(0, classes, (rows,), generator=source, dtype=torch.int32),
            "angles": 40.0 * torch.randn(rows, rule.pairs, generator=source)}


def run(case: dict[str, Any], rule: TurnRule) -> torch.Tensor:
    return turned(case["heads"], case["scales"], case["classes"], SMALL, case["angles"], *rule)


def in_fp64(case: dict[str, Any], rule: TurnRule) -> torch.Tensor:
    """The formulas of the norm and the turn, one pair after the other."""
    value, answer = case["heads"].double(), torch.empty(case["heads"].shape, dtype=torch.float64)
    value = value / (value.square().sum(-1, keepdim=True) / WIDTH + SMALL).sqrt()
    value = value * case["scales"].double()[case["classes"].long()][:, None]
    answer[:] = value
    for pair in range(rule.pairs):
        one = pair // rule.apart * 2 * rule.apart + pair % rule.apart
        cos, sin = (turn(case["angles"][:, pair].double())[:, None] for turn in (torch.cos, torch.sin))
        answer[..., one] = value[..., one] * cos - value[..., one + rule.apart] * sin
        answer[..., one + rule.apart] = value[..., one + rule.apart] * cos + value[..., one] * sin
    return answer


@pytest.mark.parametrize("name", RULES)
@pytest.mark.parametrize(("heads", "classes"), ((8, 1), (64, 3), (8, 2), (3, 3)))
def test_the_kernel_follows_the_formulas_and_the_plain_operations(name: str, heads: int, classes: int) -> None:
    rule = RULES[name]
    case = make(21, heads, rule, classes, beside=32)
    found = run(case, rule)
    normed = ops.rms_norm_by_class(case["heads"], case["scales"], case["classes"].long(), SMALL)
    plain = ops.rotate_pairs(normed, case["angles"], *rule.channels()).to(torch.bfloat16)
    for other in (in_fp64(case, rule).to(torch.bfloat16), plain):
        said = distance(found, other)
        assert said["differs in"] < 1e-3 and said["far"] < 1e-5 and said["finite in one only"] == 0


def test_a_quarter_turn_moves_the_second_channel_into_the_first_with_the_other_sign() -> None:
    """The turn by hand: first = A cos - B sin, second = B cos + A sin, and what has no partner stays."""
    first, second = 3, 9
    heads = torch.zeros(4, 1, WIDTH, dtype=torch.bfloat16)
    heads[:, 0, first], heads[:, 0, second], heads[:, 0, 14] = 1.0, 2.0, 3.0
    angles = torch.zeros(4, 6)
    angles[:, 3] = torch.tensor([0.0, torch.pi / 2, -torch.pi / 2, torch.pi])
    found = turned(heads, torch.ones(1, WIDTH), torch.zeros(4, dtype=torch.int32), SMALL, angles, 6, 6)[:, 0]
    over = (14.0 / WIDTH) ** -0.5
    wanted = torch.zeros(4, WIDTH)
    wanted[:, first] = over * torch.tensor([1.0, -2.0, 2.0, -1.0])
    wanted[:, second] = over * torch.tensor([2.0, 1.0, -1.0, -2.0])
    wanted[:, 14] = over * 3.0
    assert torch.allclose(found.float(), wanted, rtol=2.0**-8, atol=1e-6)


@pytest.mark.parametrize("size", (1e-30, 1e-20, 1e-7, 1e-3, 1e5, 1e15))
def test_very_small_and_very_large_heads_and_one_huge_channel_follow_the_formulas(size: float) -> None:
    """Small heads stay small because of the number added below the root. None may leave FP32 on the way."""
    rule = RULES["two halves"]
    case = make(5, 8, rule, 3, seed=6)
    case["heads"] = (case["heads"].float() * size).to(torch.bfloat16)
    case["heads"][4, :, 2] = 1e18
    said = distance(run(case, rule), in_fp64(case, rule).to(torch.bfloat16))
    assert said["differs in"] < 1e-2 and said["far"] < 1e-5 and said["finite in one only"] == 0


def test_a_row_has_the_same_bytes_in_any_place_and_any_share() -> None:
    rule = RULES["two halves"]
    case = make(37, 8, rule, 3, seed=2)
    whole = run(case, rule)

    def part(which: Any) -> torch.Tensor:
        return run({name: tensor if name == "scales" else tensor[which] for name, tensor in case.items()}, rule)

    order = torch.randperm(37, generator=torch.Generator().manual_seed(3))
    assert same_bytes(part(order), whole[order])
    assert same_bytes(torch.cat([part(slice(0, 1)), part(slice(1, 30)), part(slice(30, 37))]), whole)
    assert part(slice(0, 0)).shape == (0, 8, WIDTH)


def test_zeros_stay_zeros_and_what_is_no_number_spoils_its_own_head_only() -> None:
    rule = RULES["two halves"]
    case = make(3, 8, rule, 1, seed=4)
    clean = run(case, rule)
    case["heads"][0, 2] = 0.0
    case["heads"][1, 5, 3], case["heads"][2, 7, 1] = float("nan"), float("inf")
    found = run(case, rule)
    assert (found[0, 2] == 0).all() and found[1, 5].isnan().all() and not found[2, 7].isfinite().all()
    others = torch.ones(3, 8, dtype=torch.bool)
    others[0, 2] = others[1, 5] = others[2, 7] = False
    assert same_bytes(found[others], clean[others])


def test_the_kernel_stays_inside_its_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Also between the rows of a part of a wider product, and without a look at the classes when one scale serves all."""
    rule = RULES["inside each axis"]
    for classes in (1, 3):
        case = make(5, 8, rule, classes, beside=16)
        with monkeypatch.context() as patch:
            watch_memory(patch, *(tensor for name, tensor in case.items() if classes > 1 or name != "classes"))
            run(case, rule)


@pytest.mark.parametrize(("change", "words"), (
    ({"heads": torch.zeros(4, 8, WIDTH)}, "heads must be"),
    ({"heads": torch.zeros(4, 8, 12, dtype=torch.bfloat16)}, "power of two"),
    ({"heads": torch.zeros(4, WIDTH, 8, dtype=torch.bfloat16).transpose(1, 2)}, "heads must be"),
    ({"scales": torch.ones(3, 8)}, "scales must be"), ({"scales": torch.ones(0, WIDTH)}, "scales must be"),
    ({"classes": torch.zeros(4, dtype=torch.int64)}, "classes must be"), ({"classes": torch.zeros(3, dtype=torch.int32)}, "classes"),
    ({"angles": torch.zeros(4, 5)}, "angles must be")))
def test_tensors_that_do_not_fit_are_refused(change: dict[str, torch.Tensor], words: str) -> None:
    with pytest.raises(ValueError, match=words):
        run({**make(4, 8, RULES["two halves"], 3), **change}, RULES["two halves"])


@pytest.mark.parametrize("rule", (TurnRule(6, 4), TurnRule(9, 9), TurnRule(6, 0), TurnRule(0, 1)))
def test_pairs_that_do_not_fit_the_width_are_refused(rule: TurnRule) -> None:
    with pytest.raises(ValueError, match="do not fit a width"):
        run(make(4, 8, rule, 1), rule)


def test_the_head_gates_give_the_bytes_of_the_plain_operation() -> None:
    source = torch.Generator().manual_seed(5)
    heads, gates = torch.randn(300, 4, 128, generator=source).to(torch.bfloat16), 3.0 * torch.randn(300, 4, generator=source)
    heads[1, 1, 1], gates[2, 2], gates[3] = float("inf"), float("nan"), torch.tensor([200.0, -200.0, 0.0, -90.0])
    found = gate_heads(heads, gates)
    assert found.dtype == torch.bfloat16 and same_bytes(found, ops.gate_heads(heads, gates).to(torch.bfloat16))
    assert same_bytes(gate_heads(heads[128:], gates[128:]), found[128:])
    for wrong in ((heads.float(), gates), (heads, gates.to(torch.bfloat16)), (heads, gates[:, :3]), (heads[:, 0], gates)):
        with pytest.raises(ValueError, match="gates FP32"):
            gate_heads(*wrong)
