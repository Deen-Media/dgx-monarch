"""The gated activation and the sum of three parts: the kernels' real code in Triton's interpreter."""
from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton")

from benchmark.engine.a18_small_passes import distance
from benchmark.engine.kernel_bench import same_bytes

from dgx_monarch.engine import ops
from dgx_monarch.engine.kernels.small_passes import LAYOUTS, add_up, gated, tile_of
from engine_small_helpers import interpreted, small_kernels, watch_memory  # noqa: F401 (every test here runs in them)

NUMBERS = ops.Activation(limit=7.0, slope=1.702, shift=1.0)
BF16 = torch.bfloat16


def product_of(rows: int, hidden: int, seed: int = 1) -> torch.Tensor:
    return (5.0 * torch.randn(rows, 2 * hidden, generator=torch.Generator().manual_seed(seed))).to(BF16)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("numbers", (NUMBERS, ops.Activation(float("inf"), 1.0, 0.0)), ids=("clamped", "plain"))
def test_the_kernel_gives_the_numbers_of_the_plain_operation(layout: str, numbers: ops.Activation) -> None:
    """A width of 4,096 takes two tiles a row, and one of 48 is no power of two."""
    for hidden in (4096, 48):
        product = product_of(5, hidden)
        plain = ops.clamped_gate(*ops.split_fused(product, layout), numbers).to(BF16)
        said = distance(gated(product, layout, *numbers), plain)
        assert said["differs in"] < 1e-3 and said["far"] < 1e-5 and said["finite in one only"] == 0


def test_the_limits_hold_and_what_is_no_number_stays_visible() -> None:
    """One pair of gate and up in each row. Triton's own minimum would turn the missing numbers into the limit."""
    lost = float("nan")
    pairs = torch.tensor([[100.0, 100.0], [7.0, 7.0], [-3.0, -100.0], [1.0, 0.0], [0.0, 5.0], [lost, 1.0], [1.0, lost]])
    found = gated(pairs.to(BF16), "gate half first", *NUMBERS)[:, 0]
    assert found[0] == found[1] == 56.0 and found[4] == 0.0 and found[5:].isnan().all()
    wanted = ops.clamped_gate(pairs[2:4, 0], pairs[2:4, 1], NUMBERS).to(BF16)
    assert same_bytes(found[2:4], wanted)


def test_the_activation_gives_the_check_values_of_the_rule() -> None:
    """Worked out by hand from g * logistic(1.702 g) * (u + 1), with g at most 7 and u between -7 and 7."""
    pairs = torch.tensor([[1.0, 1.0], [-1.0, 0.5], [0.5, 0.0], [2.0, -3.0], [9.0, 9.0], [-20.0, 1.0]])
    found = gated(pairs.to(BF16), "gate half first", *NUMBERS)[:, 0].float().tolist()
    assert found == pytest.approx([1.691592, -0.231306, 0.350388, -3.871317, 55.999625, -6.6e-14], rel=2.0**-8, abs=1e-12)


def test_a_row_of_hidden_values_has_the_same_bytes_in_any_place_and_any_share() -> None:
    product = product_of(37, 64, seed=2)
    whole = gated(product, "gate half first", *NUMBERS)
    order = torch.randperm(37, generator=torch.Generator().manual_seed(3))
    assert same_bytes(gated(product[order], "gate half first", *NUMBERS), whole[order])
    parts = [gated(product[part], "gate half first", *NUMBERS) for part in (slice(0, 1), slice(1, 30), slice(30, 37))]
    assert same_bytes(torch.cat(parts), whole)
    assert gated(product[:0], "gate half first", *NUMBERS).shape == (0, 64)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_kernel_stays_inside_its_tensors(layout: str, monkeypatch: pytest.MonkeyPatch) -> None:
    product = product_of(3, 96)
    watch_memory(monkeypatch, product)
    gated(product, layout, *NUMBERS)


def test_products_that_do_not_fit_are_refused() -> None:
    product = product_of(4, 8)
    for unknown in ("gate last", "even rows gate"):  # the plain operation does not know them either
        with pytest.raises(ValueError, match="there are gate half first, up half first"):
            gated(product, unknown, *NUMBERS)
    for wrong, words in ((product[:, :15], "2 hidden"), (product[0], "2 hidden"), (product[:, :0], "2 hidden"),
                         (product.float(), "of torch.bfloat16"), (product[:, :8], "in one run")):
        with pytest.raises(ValueError, match=words):
            gated(wrong, "gate half first", *NUMBERS)


def test_a_tile_divides_the_width() -> None:
    assert [tile_of(width, 2048) for width in (16_384, 2048, 6144, 96, 7)] == [2048, 2048, 2048, 32, 1]


@pytest.mark.parametrize("width", (6144, 24))
def test_the_sum_gives_the_bytes_of_the_plain_sum_for_any_share_of_the_rows(width: int) -> None:
    source, ones = torch.Generator().manual_seed(4), (1.0, 1.0, 1.0)
    parts = [torch.randn(7, width, generator=source).to(BF16) for _ in ones]
    parts[1][3, 5] = float("nan")
    found = add_up(parts, ones)
    assert same_bytes(found, (parts[0].float() + parts[1].float() + parts[2].float()).to(BF16))
    assert found[3, 5].isnan() and found.isnan().sum() == 1
    shares = (slice(0, 2), slice(2, 7))
    assert same_bytes(torch.cat([add_up([part[share] for part in parts], ones) for share in shares]), found)
    assert add_up([part[:0] for part in parts], ones).shape == (0, width)


def test_the_sum_stays_inside_its_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    parts = [torch.ones(3, 96, dtype=BF16) for _ in range(3)]
    watch_memory(monkeypatch, *parts)
    add_up(parts, (1.0, 1.0, 1.0))


def test_every_factor_reaches_its_own_part_and_the_sum_is_rounded_once() -> None:
    parts = [torch.full((3, 4), value, dtype=BF16) for value in (1.0, 2.0, 4.0)]
    assert (add_up(parts, (3.0, 0.5, 0.25)) == 5.0).all() and all((part == 2.0**at).all() for at, part in enumerate(parts))
    # Half a step and a quarter more. Rounded after each sum, both would vanish.
    small = [torch.full((1, 2), value, dtype=BF16) for value in (1.0, 2.0**-8, 2.0**-9)]
    assert (add_up(small, (1.0, 1.0, 1.0)) == 1.0 + 2.0**-7).all()


def test_parts_that_do_not_fit_are_refused() -> None:
    part, ones = torch.zeros(4, 8, dtype=BF16), [1.0, 1.0, 1.0]
    for parts, factors, words in (([part] * 2, [1.0] * 2, "adds 3 parts"), ([part] * 3, [1.0] * 2, "adds 3 parts"),
                                  ([part, part, part[:3]], ones, "part 2 must be"), ([part[0]] * 3, ones, "rows, width"),
                                  ([part, part.float(), part], ones, "part 1 must be"),
                                  ([part, part, part.T.contiguous().T], ones, "part 2 must be")):
        with pytest.raises(ValueError, match=words):
            add_up(parts, factors)
