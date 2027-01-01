"""Faults of the picture coders that no finished picture would show: rounding, tables, lifetimes, wrong partners."""
from __future__ import annotations

import weakref
from math import prod, sqrt

import pytest
import torch

from dgx_monarch.engine.parts.picture import chain, coder, costs, frames, geometry, published, window_decoder
from dgx_monarch.engine.parts.picture.latents import undo
from dgx_monarch.engine.parts.picture.layers import Kernel, Manner, spread
from dgx_monarch.engine.parts.picture.sizes import CoderSizes, Statistics, WindowSizes
from dgx_monarch.engine.parts.picture.windows import deal, windows

CODER = CoderSizes(colours=3, latent=4, patch=2, encoder_base=4, decoder_base=4, multiples=(1, 2, 4, 4), blocks=2,
                   halves_time=(False, True, True), floor=1e-12)
WINDOW = WindowSizes(
    colours=3, latent=4, patch=2, middle_blocks=3, widths=(8, 6, 4, 4), blocks=(3, 2, 2, 2),
    doubles_time=(True, True, False, False), doubles_space=(True, True, True, False), window=7, eps=1e-8, side_eps=1e-6)
STATISTICS = Statistics((0.513, -1.07, 0.031, 0.257), (0.517, 1.93, 1.13, 0.31))
CPU = torch.device("cpu")
NARROW = torch.bfloat16


def _how(kind: torch.dtype = torch.float32, at_once: int | None = None) -> Manner:
    return Manner(kind, CPU, at_once)


def _random(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _made(shapes: chain.Shapes) -> dict[str, torch.Tensor]:
    return {name: _random(*shape, seed=at) / (1 if name.endswith("gamma") else sqrt(prod(shape[1:]) or 1))
            for at, (name, shape) in enumerate(shapes.items())}


def test_the_published_numbers_are_the_ones_of_the_table():
    """A mistyped digit changes a clip a little and is never seen. The sums were taken from the written table."""
    for numbers, wanted in ((published.STATISTICS.means, -76_248), (published.STATISTICS.deviations, 7_908_891)):
        assert len(numbers) == 48
        assert sum(at * round(number * 10_000) for at, number in enumerate(numbers, 1)) == wanted
    assert (published.WINDOW_EPS, published.CODER.floor) == (1e-8, 1e-12)


def test_the_latent_is_rounded_once_behind_the_statistics():
    weights, normalized = _made(chain.window_tensors(WINDOW)), _random(4, 7, 2, 2, seed=1)
    cut = windows(7, 7, 4)[0]

    def run(latent: torch.Tensor) -> torch.Tensor:
        made = window_decoder.decode_slices(weights, latent, True, WINDOW, _how(NARROW))
        return spread(torch.stack(made, dim=1).float(), 2)

    found = window_decoder.decode_window(weights, normalized, cut, WINDOW, STATISTICS, _how(NARROW))
    assert torch.equal(found, run(undo(normalized, STATISTICS)))
    assert not torch.equal(found, run(undo(normalized.to(NARROW), STATISTICS)))


def test_the_learned_norm_takes_length_and_quotient_in_full_width():
    rows, gamma = (_random(40, 5, 6, seed=2) * 20).to(NARROW), _random(40, 1, 1, seed=3).to(NARROW)
    wide = rows.double()
    even = (wide / wide.square().sum(0, keepdim=True).sqrt()).to(NARROW)
    wanted = (even * sqrt(40)).to(NARROW) * gamma
    assert torch.equal(coder.unit_length(rows, gamma, 1e-12), wanted)


def test_attention_scores_are_in_full_width():
    """Equal to a loop over single positions in FP64, rounded once. Scores in 16 bits are not."""
    width, (height, wide) = 16, (3, 5)
    rows = (_random(width, height, wide, seed=4) * 3).to(NARROW)
    ask = Kernel(torch.cat([torch.eye(width)] * 3).to(NARROW)[..., None, None], torch.zeros(3 * width, dtype=NARROW), 1)
    out = Kernel(torch.eye(width, dtype=NARROW)[..., None, None], torch.zeros(width, dtype=NARROW), 1)
    flat = rows.double().flatten(1)
    answer = torch.empty_like(flat)
    for place in range(height * wide):
        share = torch.softmax(flat.mT @ flat[:, place] / sqrt(width), dim=0)
        answer[:, place] = flat @ share
    wanted = answer.reshape(rows.shape).to(NARROW) + rows
    assert torch.equal(coder._look(rows, rows, ask, out), wanted)


def test_a_covering_size_is_rounded_and_not_cut_off():
    # 600 x 896 / 1007 = 533.9 lines
    assert geometry.cover((600, 1007), (512, 896)) == geometry.Placing(534, 896, 11, 0)


class Fresh:
    """Makes a new tensor for each question, and checks that those of earlier layers are gone by then."""

    def __init__(self, layers: tuple[chain.Layer, ...], shapes) -> None:
        self.owner = {name: at for at, layer in enumerate(layers) for name in shapes(layer)}
        self.stored = _made({name: shape for layer in layers for name, shape in shapes(layer).items()})
        self.alive: list[tuple[int, weakref.ref]] = []
        self.asked = 0

    def __getitem__(self, name: str) -> torch.Tensor:
        at = self.owner[name]
        self.alive = [(owner, tensor) for owner, tensor in self.alive if tensor() is not None]
        assert all(owner == at for owner, _ in self.alive), f"an earlier layer is still held when {name} is asked for"
        found = self.stored[name].clone()
        self.alive.append((at, weakref.ref(found)))
        self.asked += 1
        return found


def test_a_layer_is_let_go_before_the_next_one_is_asked_for():
    source = Fresh(chain.encoder_chain(CODER), chain.layer_shapes)
    coder.encode(source, torch.zeros(3, 9, 16, 16), CODER, _how(at_once=2))
    assert source.asked == 2 * len(source.stored)
    source = Fresh(chain.decoder_chain(CODER), chain.layer_shapes)
    for part in coder.decode(source, torch.zeros(4, 3, 1, 1), CODER, _how(at_once=1)):
        assert not any(tensor() is not None for _, tensor in source.alive), "a group holds weights after its end"
        del part
    assert source.asked == 3 * len(source.stored)
    source = Fresh(chain.window_chain(WINDOW), chain.window_layer_shapes)
    for window in windows(8, 7, 4):
        window_decoder.decode_window(source, torch.zeros(4, 8, 1, 1), window, WINDOW, STATISTICS, _how())
    assert source.asked == 2 * len(source.stored)


@pytest.mark.parametrize(("slices", "shares"), [(1, [1, 0]), (15, [2, 1]), (29, [3, 2])])
def test_two_machines_with_uneven_shares_fill_every_frame(slices, shares):
    weights, normalized = _made(chain.window_tensors(WINDOW)), _random(4, slices, 3, 1, seed=5)
    alone = torch.cat(list(window_decoder.decode(weights, normalized, WINDOW, STATISTICS, _how(NARROW))), dim=1)
    hands = deal(windows(slices, 7, 4), 2)
    assert [len(hand) for hand in hands] == shares
    joined, filled = torch.zeros_like(alone), torch.zeros(alone.shape[1], dtype=torch.int32)
    for window in (*hands[1], *hands[0]):
        place = slice(window.at, window.at + window.keep)
        joined[:, place] = window_decoder.decode_window(weights, normalized, window, WINDOW, STATISTICS, _how(NARROW))
        filled[place] += 1
    assert alone.shape == (3, 4 * slices - 3, 48, 16)
    assert torch.equal(filled, torch.ones_like(filled)) and torch.equal(joined, alone)


def test_a_window_of_a_longer_clip_is_refused():
    """Its missing slices would all become copies of the last one."""
    weights, short = _made(chain.window_tensors(WINDOW)), torch.zeros(4, 8, 1, 1)
    with pytest.raises(ValueError, match="only 8 slices"):
        window_decoder.decode_window(weights, short, windows(63, 7, 4)[8], WINDOW, STATISTICS, _how())
    with pytest.raises(ValueError, match="only 8 slices"):
        window_decoder.decode_window(weights, short, windows(9, 7, 4)[1], WINDOW, STATISTICS, _how())


@pytest.mark.parametrize("name", ["encoder.conv1.weight", "conv1.weight"])
def test_a_weight_with_too_many_channels_is_refused(name):
    """A single picture uses the last time place only, and that cut must not take half of a wrong weight."""
    weights = _made(chain.coder_tensors(CODER))
    weights[name] = torch.cat([weights[name]] * 2, dim=1)
    with pytest.raises(ValueError, match="channels met a slice"):
        coder.encode(weights, torch.zeros(3, 1, 16, 16), CODER, _how())


def test_what_the_coder_refuses_has_no_cost_either():
    with pytest.raises(ValueError, match="pieces of 0"):
        costs.decoder_cost(CODER, 5, 32, 32, 4, 0)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_broken_pixels_do_not_turn_black_in_silence(value):
    with pytest.raises(ValueError, match="not finite"):
        frames.levels(torch.tensor([0.0, value]), nearest_level=False)
