"""Both picture coders against a second calculation: whole clips in FP64 with 3D convolutions, written from the rules."""
from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator
from dataclasses import replace
from math import prod, sqrt

import pytest
import torch
from torch.nn import functional
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from dgx_monarch.engine.parts.picture import chain, coder, costs, names, published, tiles, window_decoder
from dgx_monarch.engine.parts.picture.latents import normalize, undo
from dgx_monarch.engine.parts.picture.layers import Manner, fold, spread
from dgx_monarch.engine.parts.picture.sizes import CoderSizes, Statistics, WindowSizes
from dgx_monarch.engine.parts.picture.windows import Window, deal, windows
from dgx_monarch.engine.parts.weights import Renamed

CODER = CoderSizes(colours=3, latent=5, patch=2, encoder_base=6, decoder_base=4, multiples=(1, 2, 4, 4), blocks=2,
                   halves_time=(False, True, True), floor=1e-12)
CONFIG = {
    "decoder_block_out_channels": [4, 6, 8, 10], "decoder_causal": False, "latent_channels": 5,
    "decoder_layers_per_block": [2, 2, 2, 3, 3], "out_channels": 3, "patch_size": 2, "patch_size_t": 1,
    "resnet_norm_eps": 1e-2, "decoder_spatio_temporal_scaling": [False, True, True, True],
    "decoder_spatio_only": [False, True, False, False], "decoder_is_dw_conv": [False] * 5,
    "spatial_compression_ratio": 16, "temporal_compression_ratio": 4, "first_chunk_size": 7, "step_size": 7,
    "use_unpatchify": True}
WINDOW = WindowSizes.from_config(CONFIG, eps=1e-8)
STATISTICS = Statistics((0.5, -1.0, 0.0, 0.25, 2.0), (0.5, 2.0, 1.0, 0.3, 1.5))
CPU = torch.device("cpu")
Weights = dict[str, torch.Tensor]


def _how(kind: torch.dtype = torch.float32, at_once: int | None = None) -> Manner:
    return Manner(kind, CPU, at_once)


def _random(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _made(shapes: chain.Shapes) -> Weights:
    return {name: _random(*shape, seed=at) * (1 if name.endswith("gamma") else 1 / sqrt(prod(shape[1:]) or 1))
            for at, (name, shape) in enumerate(shapes.items())}


CODER_WEIGHTS, WINDOW_WEIGHTS = _made(chain.coder_tensors(CODER)), _made(chain.window_tensors(WINDOW))


# The second calculation. A clip is [channels, time, height, width] and goes through each rule as a whole.

def _conv(w: Weights, name: str, x: torch.Tensor, pad: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    weight = w[f"{name}.weight"].double()
    if weight.dim() == 4:
        weight = weight[:, :, None]
    side = weight.shape[-1] // 2
    return functional.conv3d(pad(x) if weight.shape[2] == 3 else x, weight, w[f"{name}.bias"].double(),
                             padding=(0, side, side))


def _zeros_before(x: torch.Tensor) -> torch.Tensor:
    return functional.pad(x, (0, 0, 0, 0, 2, 0))


def _edges(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x[:, :1], x, x[:, -1:]], dim=1)


def _gamma_norm(w: Weights, name: str, x: torch.Tensor) -> torch.Tensor:
    gamma = w[f"{name}.gamma"].double().reshape(-1, 1, 1, 1)
    return functional.normalize(x, dim=0, eps=1e-12) * sqrt(x.shape[0]) * gamma


def _silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def _block(w: Weights, name: str, x: torch.Tensor) -> torch.Tensor:
    main = _conv(w, f"{name}.residual.2", _silu(_gamma_norm(w, f"{name}.residual.0", x)), _zeros_before)
    main = _conv(w, f"{name}.residual.6", _silu(_gamma_norm(w, f"{name}.residual.3", main)), _zeros_before)
    return main + (_conv(w, f"{name}.shortcut", x, _zeros_before) if f"{name}.shortcut.weight" in w else x)


def _middle(w: Weights, name: str, x: torch.Tensor) -> torch.Tensor:
    x = _block(w, f"{name}.middle.0", x)
    width, count, height, wide = x.shape
    asked = _conv(w, f"{name}.middle.1.to_qkv", _gamma_norm(w, f"{name}.middle.1.norm", x), _zeros_before)
    q, k, v = asked.reshape(3, width, count, height * wide)
    share = torch.einsum("cti,ctj->tij", q, k).div(sqrt(width)).exp()
    answer = torch.einsum("tij,ctj->cti", share / share.sum(-1, keepdim=True), v).reshape(x.shape)
    return _block(w, f"{name}.middle.2", x + _conv(w, f"{name}.middle.1.proj", answer, _zeros_before))


def _plain_encode(w: Weights, pixels: torch.Tensor) -> torch.Tensor:
    frames, height, width = pixels.shape[1:]
    x = torch.zeros(12, frames, height // 2, width // 2, dtype=torch.float64)
    for channel in range(12):
        colour, column, row = channel // 4, channel // 2 % 2, channel % 2
        x[channel] = pixels[colour, :, row::2, column::2]
    x = _conv(w, "encoder.conv1", x, _zeros_before)
    for stage in range(4):
        name, start = f"encoder.downsamples.{stage}", x
        for block in range(2):
            x = _block(w, f"{name}.downsamples.{block}", x)
        if stage == 3:
            x = x + start
            continue
        x = functional.conv3d(functional.pad(x, (0, 1, 0, 1)), w[f"{name}.downsamples.2.resample.1.weight"].double()[:, :, None],
                              w[f"{name}.downsamples.2.resample.1.bias"].double(), stride=(1, 2, 2))
        side = functional.avg_pool3d(start, (1, 2, 2))
        if stage:
            part = functional.conv3d(x, w[f"{name}.downsamples.2.time_conv.weight"].double(),
                                     w[f"{name}.downsamples.2.time_conv.bias"].double(), stride=(2, 1, 1)) if frames > 1 else x[:, 1:]
            x = torch.cat([x[:, :1], part], dim=1)
            # Two slices in even and odd channels; nothing stands in front of slice 0.
            side = torch.cat([torch.zeros_like(side[:, :1]), side], dim=1)
            side = torch.stack([side[:, 0::2], side[:, 1::2]], dim=1).flatten(0, 1)
        x = x + side
    x = _silu(_gamma_norm(w, "encoder.head.0", _middle(w, "encoder", x)))
    return _conv(w, "conv1", _conv(w, "encoder.head.2", x, _zeros_before), _zeros_before)[:CODER.latent]


def _plain_decode(w: Weights, latent: torch.Tensor) -> torch.Tensor:
    x = _conv(w, "decoder.conv1", _conv(w, "conv2", latent.double(), _zeros_before), _zeros_before)
    x = _middle(w, "decoder", x)
    for stage in range(4):
        name, start = f"decoder.upsamples.{stage}", x
        for block in range(3):
            x = _block(w, f"{name}.upsamples.{block}", x)
        if stage == 3:
            continue
        if stage < 2:
            both = _conv(w, f"{name}.upsamples.3.time_conv", x[:, 1:], _zeros_before) if x.shape[1] > 1 else None
            later = [] if both is None else [torch.stack(both.chunk(2), dim=2).flatten(1, 2)]
            x = torch.cat([x[:, :1], *later], dim=1)
            side = torch.cat([start[:, :1], start[:, 1:].repeat_interleave(2, dim=1)], dim=1)
            side = functional.interpolate(side[None], scale_factor=(1, 2, 2))[0]
        else:
            side = torch.zeros(x.shape[0], x.shape[1], 2 * x.shape[2], 2 * x.shape[3], dtype=torch.float64)
            for row in range(2):
                for column in range(2):
                    side[:, :, row::2, column::2] = start[row::2]
        x = _conv(w, f"{name}.upsamples.3.resample.1", functional.interpolate(x[None], scale_factor=(1, 2, 2))[0], _zeros_before)
        x = x + side
    return _unfold(_conv(w, "decoder.head.2", _silu(_gamma_norm(w, "decoder.head.0", x)), _zeros_before)).clamp(-1, 1)


def _unfold(x: torch.Tensor) -> torch.Tensor:
    found = torch.zeros(3, x.shape[1], 2 * x.shape[2], 2 * x.shape[3], dtype=torch.float64)
    for channel in range(12):
        found[channel // 4, :, channel % 2::2, channel // 2 % 2::2] = x[channel]
    return found


def _plain_window(w: Weights, latent: torch.Tensor, first: bool) -> torch.Tensor:
    def norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        return x / (x.square().mean(0, keepdim=True) + eps).sqrt()

    def block(name: str, x: torch.Tensor, act: Callable[[torch.Tensor], torch.Tensor] = _silu) -> torch.Tensor:
        main = _conv(w, f"{name}.conv1.conv", act(norm(x)), _edges)
        main = _conv(w, f"{name}.conv2.conv", _silu(norm(main)), _edges)
        side = f"{name}.conv_shortcut.conv"
        return main + (_conv(w, side, norm(x, 1e-2), _edges) if f"{side}.weight" in w else x)

    x = _conv(w, "decoder.conv_in.conv", latent.double(), _edges)
    for number in range(3):
        x = block(f"decoder.mid_block.resnets.{number}", x)
    for stage, blocks in enumerate((3, 2, 2, 2)):
        name = f"decoder.up_blocks.{stage}"
        x = block(f"{name}.conv_in", x) if stage else x
        if stage < 2:
            x = torch.stack(_conv(w, f"{name}.upsamplers.0.time_conv.conv", x, _edges).chunk(2), dim=2).flatten(1, 2)
            x = x[:, 1:] if first else x
        if stage < 3:
            x = _conv(w, f"{name}.upsamplers.0.resample.1", functional.interpolate(x[None], scale_factor=(1, 2, 2))[0], _edges)
        for number in range(blocks):
            x = block(f"{name}.resnets.{number}", x, torch.relu if stage < 3 else _silu)
    return _unfold(_conv(w, "decoder.conv_out.conv", _silu(norm(x)), _edges))


def _near(found: torch.Tensor, wanted: torch.Tensor, limit: float = 2e-5) -> None:
    assert found.dtype == torch.float32 and found.shape == wanted.shape
    assert (found - wanted).norm() <= limit * wanted.norm()


@pytest.mark.parametrize("frames", [1, 5, 9])
def test_the_encoder_follows_the_rules(frames):
    pixels = _random(3, frames, 32, 48, seed=1).clamp(-1, 1)
    _near(coder.encode(CODER_WEIGHTS, pixels, CODER, _how()), _plain_encode(CODER_WEIGHTS, pixels))


@pytest.mark.parametrize("slices", [1, 2, 4])
def test_the_slow_decoder_follows_the_rules(slices):
    latent = _random(5, slices, 2, 3, seed=2)
    found = torch.cat(list(coder.decode(CODER_WEIGHTS, latent, CODER, _how())), dim=1)
    assert found.shape == (3, 4 * slices - 3, 32, 48)
    _near(found, _plain_decode(CODER_WEIGHTS, latent))


@pytest.mark.parametrize("first", [True, False])
def test_a_window_follows_the_rules(first):
    latent = _random(5, 3, 2, 3, seed=3)
    found = torch.stack(window_decoder.decode_slices(WINDOW_WEIGHTS, latent, first, WINDOW, _how()), dim=1)
    assert found.shape[1] == (9 if first else 12)
    _near(spread(found, 2), _plain_window(WINDOW_WEIGHTS, latent, first))


@pytest.mark.parametrize("kind", [torch.float32, torch.bfloat16])
def test_a_cut_in_time_changes_no_bit(kind):
    pixels, latent = _random(3, 17, 32, 32, seed=4), _random(5, 5, 2, 2, seed=5)
    whole = coder.encode(CODER_WEIGHTS, pixels, CODER, _how(kind))
    frames = torch.cat(list(coder.decode(CODER_WEIGHTS, latent, CODER, _how(kind))), dim=1)
    for at_once in (1, 2, 3):
        assert torch.equal(coder.encode(CODER_WEIGHTS, pixels, CODER, _how(kind, at_once)), whole)
        parts = list(coder.decode(CODER_WEIGHTS, latent, CODER, _how(kind, at_once)))
        assert torch.equal(torch.cat(parts, dim=1), frames)
    assert torch.equal(coder.encode(CODER_WEIGHTS, pixels[:, :1], CODER, _how(kind)), whole[:, :1])


@pytest.mark.parametrize(("slices", "wanted", "filling"), [
    (1, [7], 6), (7, [7], 0), (8, [8, 8], 6), (17, [8, 9, 8], 4), (20, [8, 9, 8], 1), (32, [8, 9, 9, 9, 8], 3),
    (63, [8, *[9] * 7, 8], 0)])
def test_the_windows_are_those_of_the_table(slices, wanted, filling):
    cut = windows(slices, 7, 4)
    assert [window.slices for window in cut] == wanted
    assert cut[-1].stop - slices == filling
    assert [window.first for window in cut] == [True] + [False] * (len(cut) - 1)
    at = 0
    for window in cut:
        assert (window.at, window.skip) == (at, 0 if window.first else 4)
        at += window.keep
    assert at == 4 * slices - 3


def test_windows_join_as_the_rule_says():
    normalized = _random(5, 15, 2, 2, seed=6)
    full = undo(torch.cat([normalized, normalized[:, -1:].expand(-1, 6, -1, -1)], dim=1), STATISTICS)
    parts = [_plain_window(WINDOW_WEIGHTS, full[:, :8], True)[:, :25],
             _plain_window(WINDOW_WEIGHTS, full[:, 6:15], False)[:, 4:32],
             _plain_window(WINDOW_WEIGHTS, full[:, 13:21], False)[:, 4:]]
    found = torch.cat(list(window_decoder.decode(WINDOW_WEIGHTS, normalized, WINDOW, STATISTICS, _how())), dim=1)
    _near(found, torch.cat(parts, dim=1)[:, :57])


@pytest.mark.parametrize("kind", [torch.float32, torch.bfloat16])
def test_two_machines_give_the_bytes_of_one(kind):
    """Each hand gets the latent and its windows only, and the second starts at its far end."""
    normalized = _random(5, 22, 2, 2, seed=7)
    alone = torch.cat(list(window_decoder.decode(WINDOW_WEIGHTS, normalized, WINDOW, STATISTICS, _how(kind))), dim=1)
    joined = torch.full_like(alone, float("nan"))
    hands = deal(windows(22, 7, 4), 2)
    assert [len(hand) for hand in hands] == [2, 2]
    for hand in (hands[0], hands[1][::-1]):
        for window in hand:
            joined[:, window.at:window.at + window.keep] = window_decoder.decode_window(
                dict(WINDOW_WEIGHTS), normalized.clone(), window, WINDOW, STATISTICS, _how(kind))
    assert torch.equal(joined, alone)


class Asked(dict):
    """Weights that note who was asked for."""

    def __init__(self, weights: Weights) -> None:
        super().__init__(weights)
        self.order: list[str] = []

    def __getitem__(self, name: str) -> torch.Tensor:
        self.order.append(name)
        return super().__getitem__(name)


def test_each_weight_is_asked_for_once_a_pass_and_in_order():
    weights = Asked(CODER_WEIGHTS)
    encoder = [name for layer in chain.encoder_chain(CODER) for name in chain.layer_shapes(layer)]
    decoder = [name for layer in chain.decoder_chain(CODER) for name in chain.layer_shapes(layer)]
    coder.encode(weights, torch.zeros(3, 9, 16, 16), CODER, _how(at_once=2))
    assert weights.order == encoder * 2
    weights.order.clear()
    list(coder.decode(weights, torch.zeros(5, 2, 1, 1), CODER, _how()))
    assert weights.order == decoder
    fast = Asked(WINDOW_WEIGHTS)
    list(window_decoder.decode(fast, torch.zeros(5, 8, 1, 1), WINDOW, STATISTICS, _how()))
    assert fast.order == list(chain.window_tensors(WINDOW)) * 2


def test_the_published_sizes_give_the_published_files():
    table = chain.coder_tensors(published.CODER)
    assert (len(table), sum(map(prod, table.values()))) == (196, 704_688_668)
    assert table["decoder.upsamples.0.upsamples.3.time_conv.weight"] == (2048, 1024, 3, 1, 1)
    fast = chain.window_tensors(WindowSizes.from_config(
        CONFIG | {"decoder_block_out_channels": [64, 128, 256, 512], "latent_channels": 48}, eps=published.WINDOW_EPS))
    assert (len(fast), 4 * sum(map(prod, fast.values())) + 9_600 + 8) == (80, 428_501_176)
    assert len(published.STATISTICS.means) == published.CODER.latent
    assert (published.CODER.grain, published.CODER.frames_a_slice) == (16, 4)


def test_a_file_with_the_second_set_of_names_gives_the_same_latent():
    assert [names.library_name(f"{name}.weight") for name in (
        "conv1", "encoder.head.2", "encoder.downsamples.1.downsamples.2.time_conv", "decoder.middle.2.residual.6",
        "decoder.middle.1.to_qkv", "decoder.upsamples.2.upsamples.0.shortcut",
        "decoder.upsamples.0.upsamples.3.resample.1")] == [f"{name}.weight" for name in (
            "quant_conv", "encoder.conv_out", "encoder.down_blocks.1.downsampler.time_conv",
            "decoder.mid_block.resnets.1.conv2", "decoder.mid_block.attentions.0.to_qkv",
            "decoder.up_blocks.2.resnets.0.conv_shortcut", "decoder.up_blocks.0.upsampler.resample.1")]
    stored = {names.library_name(name): value for name, value in CODER_WEIGHTS.items()}
    assert len(stored) == len(CODER_WEIGHTS)
    pixels = _random(3, 1, 16, 16, seed=8)
    shapes = {name: tuple(value.shape) for name, value in stored.items()}
    renamed = Renamed(stored, names.name_table(CODER, shapes))
    assert torch.equal(coder.encode(renamed, pixels, CODER, _how()), coder.encode(CODER_WEIGHTS, pixels, CODER, _how()))
    with pytest.raises(ValueError, match=r"conv1\.bias has the shape \(1,\)"):
        names.name_table(CODER, shapes | {"quant_conv.bias": (1,)})
    del shapes["quant_conv.bias"]
    with pytest.raises(ValueError, match="neither set of names"):
        names.name_table(CODER, shapes)


def test_a_norm_rounds_its_product_once():
    rows = (_random(6, 4, 5, seed=9) * 30).to(torch.bfloat16)
    wide = rows.double()
    exact = wide / (wide.square().mean(0, keepdim=True) + 1e-6).sqrt()
    assert torch.equal(window_decoder.even_norm(rows, 1e-6), exact.float().to(torch.bfloat16))


def test_a_position_of_zeros_stays_finite_in_16_bits():
    found = coder.unit_length(torch.zeros(4, 1, 1, dtype=torch.float16), torch.ones(4, 1, 1, dtype=torch.float16), 1e-12)
    assert torch.equal(found, torch.zeros(4, 1, 1, dtype=torch.float16))


def test_the_column_counts_more_than_the_row_inside_a_square():
    pixels = torch.arange(3 * 2 * 4 * 6).reshape(3, 2, 4, 6)
    channels = fold(pixels, 2)
    assert channels[4 * 2 + 2 * 1 + 0, 1, 1, 2] == pixels[2, 1, 2, 5]
    assert channels[4 * 1 + 2 * 0 + 1, 0, 0, 1] == pixels[1, 0, 1, 2]
    assert torch.equal(spread(channels, 2), pixels)


def test_statistics_go_on_and_off():
    latent = _random(5, 2, 3, 4, seed=10)
    normalized = normalize(latent, STATISTICS)
    assert torch.allclose(normalized[1], (latent[1] + 1) / 2)
    assert torch.allclose(undo(normalized, STATISTICS), latent, atol=1e-6)
    with pytest.raises(ValueError, match="4 channels"):
        undo(latent[:4], STATISTICS)


def test_tiles_fade_from_the_earlier_one():
    numbers = iter([10.0, 20.0, 40.0])
    found = tiles.in_tiles(lambda part: torch.full_like(part, next(numbers)), torch.zeros(1, 1, 4, 10), 8, 4)
    # A tile of 4 places over an overlap of 4: 20 fades in over places 4 to 7, 40 over 8 and 9, where both end.
    assert found[0, 0, 0].tolist() == [10.0] * 4 + [10.0, 12.5, 15.0, 17.5] + [20.0, 30.0]
    whole = _random(2, 1, 9, 11, seed=11)
    assert torch.allclose(tiles.in_tiles(lambda part: part.clone(), whole, 4, 2), whole)


@pytest.mark.parametrize(("pixels", "message"), [
    (torch.zeros(3, 1, 24, 16), "multiples of 16"), (torch.zeros(3, 3, 16, 16), "multiple of 4, plus 1"),
    (torch.zeros(1, 16, 16), "expected"), (torch.zeros(3, 1, 16, 16, dtype=torch.uint8), "fractions")])
def test_the_encoder_refuses_what_it_would_drop_or_misread(pixels, message):
    with pytest.raises(ValueError, match=message):
        coder.encode(CODER_WEIGHTS, pixels, CODER, _how())


def test_settings_without_code_are_refused():
    for change in ({"decoder_causal": True}, {"decoder_is_dw_conv": [True] * 5}, {"first_chunk_size": 5},
                   {"temporal_compression_ratio": 8}):
        with pytest.raises(ValueError):
            WindowSizes.from_config(CONFIG | change, eps=1e-8)
    with pytest.raises(ValueError, match="halves time"):
        replace(CODER, multiples=(1, 2, 2, 4))


class Live(TorchDispatchMode):
    """Counts the bytes of all tensors made while it is on, and remembers the most."""

    def __init__(self) -> None:
        super().__init__()
        self.now = self.most = 0
        self.sizes: dict[int, int] = {}

    def _gone(self, key: int) -> None:
        self.now -= self.sizes.pop(key)

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        given = {part.untyped_storage()._cdata for part in tree_leaves((args, kwargs)) if isinstance(part, torch.Tensor)}
        result = function(*args, **(kwargs or {}))
        for part in tree_leaves(result):
            if isinstance(part, torch.Tensor):
                storage = part.untyped_storage()
                key = storage._cdata
                if key not in given and key not in self.sizes:
                    self.sizes[key] = storage.nbytes()
                    self.now += storage.nbytes()
                    weakref.finalize(storage, self._gone, key)
        self.most = max(self.most, self.now)
        return result


def _dropped(parts: Iterator[torch.Tensor]) -> None:
    for part in parts:
        del part


@pytest.mark.parametrize("kind", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("at_once", [None, 1, 2])
def test_the_peak_of_the_slow_coder_is_the_one_that_its_formula_names(kind, at_once):
    sizes = replace(CODER, encoder_base=16, decoder_base=16)
    weights = {name: torch.zeros(shape, dtype=kind) for name, shape in chain.coder_tensors(sizes).items()}
    pixels, latent = torch.zeros(3, 17, 64, 96), torch.zeros(5, 5, 4, 6)
    for run, cost in (
        (lambda: coder.encode(weights, pixels, sizes, _how(kind, at_once)),
         costs.encoder_cost(sizes, 17, 64, 96, kind.itemsize, at_once)),
        (lambda: _dropped(coder.decode_patched(weights, latent, sizes, _how(kind, at_once))),
         costs.decoder_cost(sizes, 5, 64, 96, kind.itemsize, at_once))):
        with Live() as live:
            run()
        assert 0.98 * live.most <= cost.peak <= 1.25 * live.most


@pytest.mark.parametrize("kind", [torch.float32, torch.bfloat16])
def test_the_peak_of_a_window_is_the_one_that_its_formula_names(kind):
    sizes = replace(WINDOW, widths=(128, 64, 32, 16))
    weights = {name: torch.zeros(shape, dtype=kind) for name, shape in chain.window_tensors(sizes).items()}
    for window in windows(15, 7, 4):
        with Live() as live:
            window_decoder.decode_window(weights, torch.zeros(5, 15, 4, 6), window, sizes, STATISTICS, _how(kind))
        assert 0.98 * live.most <= costs.window_cost(sizes, [window], 64, 96, kind.itemsize).peak <= 1.25 * live.most


def _counted(run: Callable[[], object]) -> int:
    """Multiplications of all matrix products and convolutions, counted by torch."""
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as counter:
        run()
    return counter.get_total_flops() // 2


def test_the_work_is_the_one_that_torch_counts():
    for frames in (1, 9):
        assert costs.encoder_cost(CODER, frames, 32, 48, 4, None).multiplications == _counted(
            lambda count=frames: coder.encode(CODER_WEIGHTS, torch.zeros(3, count, 32, 48), CODER, _how()))
    for slices in (1, 4):
        cost = costs.decoder_cost(CODER, slices, 32, 48, 4, 1)
        assert cost.multiplications == _counted(
            lambda count=slices: list(coder.decode(CODER_WEIGHTS, torch.zeros(5, count, 2, 3), CODER, _how(at_once=1))))
        assert cost.passes == slices
    cut = windows(8, 7, 4)
    cost = costs.window_cost(WINDOW, cut, 32, 48, 4)
    assert cost.multiplications == _counted(
        lambda: list(window_decoder.decode(WINDOW_WEIGHTS, torch.zeros(5, 8, 2, 3), WINDOW, STATISTICS, _how())))
    assert (cost.passes, cost.read) == (2, sum(map(prod, chain.window_tensors(WINDOW).values())))
    hands = [costs.window_cost(WINDOW, hand, 32, 48, 4) for hand in deal(cut, 2)]
    assert sum(hand.multiplications for hand in hands) == cost.multiplications
    assert costs.window_cost(WINDOW, deal(cut, 3)[2], 32, 48, 4).peak == 0


def test_the_first_of_all_windows_starts_at_the_first_slice():
    assert windows(1, 7, 4) == (Window(start=0, stop=7, first=True, skip=0, keep=1, at=0),)
    with pytest.raises(ValueError, match="0 slices"):
        windows(0, 7, 4)
