"""The sound coder on small random weights, against the same sums written out number by number."""
from __future__ import annotations

import math
import weakref
from dataclasses import replace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from dgx_monarch.engine.ops import half_speeds
from dgx_monarch.engine.parts.sound import checks, coder, costs, published, rows, sizes, waves
from dgx_monarch.engine.parts.sound.published import EAR_44K, HELD_NUMBERS
from dgx_monarch.engine.parts.sound.sizes import Kind, Stage

SMALL = replace(EAR_44K, latent=8, wave=(2, 2, 3, 4), strides=(2, 2, 4), head=4, inner=6)
WHOLE = coder.Manner(held=10**9, piece=10**9)


def _random(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _weights(like: sizes.SoundSizes = SMALL) -> dict[str, torch.Tensor]:
    """A whole random file, with the values that are fixed in the published one."""
    found = {name: _random(*shape, seed=at) * 0.4 for at, (name, shape) in enumerate(sizes.stored_shapes(like).items())}
    for name in found:
        if name.endswith("norm.beta"):
            found[name] = torch.zeros_like(found[name])
        if ".layers.2.alpha" in name or ".layers.2.beta" in name:
            first = name.replace(".layers.2.alpha", ".layers.0.alpha").replace(".layers.2.beta", ".layers.0.beta")
            found[name] = found[first]
    found["transformers.rotary_pos_emb.inv_freq"] = half_speeds(like.head // 2, like.turn_base, torch.device("cpu"))
    return found


class Asked:
    """Weights that note which names were asked for, in order."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self.tensors, self.names = tensors, []

    def __getitem__(self, name: str) -> torch.Tensor:
        self.names.append(name)
        return self.tensors[name]


def _by_hand(stage: Stage, weights: dict[str, torch.Tensor], x: list[list[float]]) -> list[list[float]]:
    """One stage in Python numbers. A position outside the sound counts as zero."""
    if stage.kind is Kind.UNIT:
        inner = x
        for part in stage.parts():
            inner = _by_hand(part, weights, inner)
        return [[a + b for a, b in zip(*pair, strict=True)] for pair in zip(x, inner, strict=True)]
    if stage.kind is Kind.SNAKE:
        speed, size = (weights[f"{stage.name}.{part}"].tolist() for part in ("alpha", "beta"))
        return [[value + math.sin(math.exp(a) * value) ** 2 / (math.exp(b) + 1e-9) for value in line]
                for line, a, b in zip(x, speed, size, strict=True)]
    gain, direction = weights[f"{stage.name}.weight_g"].tolist(), weights[f"{stage.name}.weight_v"].tolist()
    weight = [[[g[0][0] * v / math.sqrt(sum(w * w for row in block for w in row)) for v in line] for line in block]
              for g, block in zip(gain, direction, strict=True)]
    bias = weights[f"{stage.name}.bias"].tolist() if stage.bias else [0.0] * stage.given
    length = len(x[0])
    out = [[bias[to]] * stage.length(length) for to in range(stage.given)]
    for to, line in enumerate(out):
        for at in range(len(line)):
            for source in range(stage.taken):
                for k in range(stage.kernel):
                    if stage.kind is Kind.CONV:
                        place = at * stage.stride - stage.padding + k * stage.dilation
                        if 0 <= place < length:
                            line[at] += weight[to][source][k] * x[source][place]
                    elif (at + stage.padding - k) % stage.stride == 0:
                        place = (at + stage.padding - k) // stage.stride
                        if 0 <= place < length:
                            line[at] += weight[source][to][k] * x[source][place]
    return out


def _close(got: torch.Tensor, wanted: object) -> None:
    torch.testing.assert_close(got.double(), torch.as_tensor(wanted, dtype=torch.float64), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("stage", [
    Stage(Kind.SNAKE, "s", 3, 3), Stage(Kind.CONV, "s", 3, 2, 7, 1, 1, 3), Stage(Kind.CONV, "s", 2, 3, 7, 1, 9, 27),
    Stage(Kind.CONV, "s", 2, 4, 8, 4, 1, 2), Stage(Kind.CONV, "s", 2, 3, 7, padding=3, bias=False),
    Stage(Kind.RISE, "s", 3, 2, 8, 4, 1, 2), Stage(Kind.RISE, "s", 2, 3, 4, 2, 1, 1),
    Stage(Kind.UNIT, "s", 3, 3, 7, 1, 3, 9)], ids=lambda stage: f"{stage.kind}-{stage.kernel}-{stage.stride}-{stage.dilation}")
def test_each_kind_of_stage_gives_the_written_out_sum(stage):
    weights = {name: _random(*shape, seed=at) for at, (name, shape) in enumerate(stage.shapes().items())}
    for name in ("alpha", "beta"):
        if stage.kind is Kind.UNIT:
            weights[f"s.layers.2.{name}"] = weights[f"s.layers.0.{name}"]
    x = _random(1, stage.taken, 20, seed=9)
    got = waves.load_stage(stage, weights, x.device, 1e-9)(x.clone())
    assert got.shape[-1] == stage.length(20)
    _close(got[0], _by_hand(stage, weights, x[0].tolist()))


def test_the_transformer_layer_gives_the_written_out_sum():
    weights, x = _weights(), _random(7, SMALL.latent, seed=5)
    name, heads = "transformers.layers.0", SMALL.latent // SMALL.head

    def part(which: str) -> torch.Tensor:
        return weights[f"{name}.{which}"].double()

    def normed(row: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        row = row - row.sum() / len(row)
        return row / math.sqrt(float((row * row).sum()) / len(row) + 1e-5) * gain

    state = x.double()
    asked = [(part("self_attn.to_qkv.weight") @ normed(row, part("pre_norm.gamma"))).view(3, heads, -1) for row in state]
    pairs = SMALL.head // 2

    def turned(vector: torch.Tensor, at: int) -> torch.Tensor:
        found = vector.clone()
        for i in range(pairs):
            angle = at * 10_000.0 ** (-i / pairs)
            a, b = float(vector[i]), float(vector[i + pairs])
            found[i], found[i + pairs] = a * math.cos(angle) - b * math.sin(angle), b * math.cos(angle) + a * math.sin(angle)
        return found

    after = []
    for at, row in enumerate(state):
        answer = []
        for head in range(heads):
            query = turned(asked[at][0, head], at)
            scores = [math.exp(float(query @ turned(asked[to][1, head], to)) / math.sqrt(SMALL.head)) for to in range(7)]
            answer.append(sum(score / sum(scores) * asked[to][2, head] for to, score in enumerate(scores)))
        row = row + part("self_attn.to_out.weight") @ torch.cat(answer)
        wide = part("ff.ff.0.proj.weight") @ normed(row, part("ff_norm.gamma")) + part("ff.ff.0.proj.bias")
        value, gate = wide[:SMALL.inner], wide[SMALL.inner:]
        after.append(row + part("ff.ff.2.weight") @ (value * gate / (1 + torch.exp(-gate))) + part("ff.ff.2.bias"))
    _close(rows.run_layer(x[None], name, weights, SMALL)[0], torch.stack(after))


@pytest.mark.parametrize(("held", "piece"), [(0, 1), (60, 3), (200, 4), (10**9, 5)])
def test_cutting_a_sound_changes_nothing(held, piece):
    weights, how = _weights(), coder.Manner(held, piece)
    latent, sound = _random(2, SMALL.latent, 23), _random(2, 2, 23 * SMALL.hop + 5) * 0.3
    torch.testing.assert_close(coder.decode(weights, latent, SMALL, how), coder.decode(weights, latent, SMALL, WHOLE),
                               rtol=1e-5, atol=1e-5)
    raw = coder.encode_raw(weights, sound, SMALL, how)
    assert raw.shape == (2, 2 * SMALL.latent, 23)
    torch.testing.assert_close(raw, coder.encode_raw(weights, sound, SMALL, WHOLE), rtol=1e-5, atol=1e-5)


def test_a_piece_too_long_for_the_cpu_kernel_is_refused(monkeypatch):
    """Past the limit the kernel returns wrong numbers and no error, so the part has to know the limit itself."""
    weights, latent = _weights(), _random(1, SMALL.latent, 64)
    wide = [stage for stage in sizes.decoder_stages(SMALL) if stage.kind is Kind.UNIT and stage.dilation > 1]
    most = 4 * wide[-1].kernel * wide[-1].taken * 64 * SMALL.hop
    monkeypatch.setattr(waves, "CPU_UNFOLD_LIMIT", most)
    coder.decode(weights, latent, SMALL, WHOLE)
    monkeypatch.setattr(waves, "CPU_UNFOLD_LIMIT", most - 1)
    with pytest.raises(ValueError, match="shorter pieces"):
        coder.decode(weights, latent, SMALL, WHOLE)
    coder.decode(weights, latent, SMALL, coder.Manner(10**9, 8))


def test_the_margins_are_as_small_as_they_can_be():
    """The reach of S-EAR-12 follows from the table of layers, and a real change outside it does nothing."""
    assert sizes.reach(sizes.encoder_stages(EAR_44K), 1024, 1) == (8293, 8293)
    assert [group.margin for group in sizes.decoder_groups(EAR_44K, 10**9)] == [11]
    assert [group.margin for group in sizes.encoder_groups(EAR_44K, 10**9)] == [9]
    # Positive weights, no bias and a silent sound: whatever reaches a latent makes it larger than zero.
    weights = {name: tensor.abs() + 0.1 for name, tensor in _weights().items()}
    weights |= {name: torch.zeros_like(tensor) for name, tensor in weights.items() if name.endswith("bias")}
    before, after = sizes.reach(sizes.encoder_stages(SMALL), SMALL.hop, 1)
    at = 20
    for place, reached in ((at * SMALL.hop - before - 1, False), (at * SMALL.hop - before, True),
                           ((at + 1) * SMALL.hop - 1 + after, True), ((at + 1) * SMALL.hop + after, False)):
        sound = torch.zeros(1, 2, 60 * SMALL.hop)
        sound[..., place] = 1
        assert bool(coder.encode_raw(weights, sound, SMALL, WHOLE)[..., at].any()) is reached


@pytest.mark.parametrize("held", [0, 100, 10**9])
def test_each_weight_is_asked_for_once_and_in_order(held):
    weights, how = Asked(_weights()), coder.Manner(held, 2)
    coder.decode(weights, _random(1, SMALL.latent, 9), SMALL, how)
    coder.encode_raw(weights, _random(1, 2, 9 * SMALL.hop), SMALL, how)
    unread = ("norm.beta", "inv_freq", ".layers.2.alpha", ".layers.2.beta")
    wanted = [name for name in sizes.stored_shapes(SMALL) if not name.endswith(unread)]
    half = [name for name in wanted if name.startswith("encoder.")]
    other = [name for name in wanted if not name.startswith("encoder.")]
    assert sorted(weights.names) == sorted(wanted)
    assert [name.rsplit(".", 1)[0] for name in weights.names if "transformers" not in name] == [
        name.rsplit(".", 1)[0] for name in [*other, *half] if "transformers" not in name]


class Tally(TorchDispatchMode):
    """Counts the bytes of all tensors alive that were made while it runs."""

    def __init__(self) -> None:
        super().__init__()
        self.now = self.most = 0
        self.known: set[int] = set()

    def _gone(self, key: int, size: int) -> None:
        self.known.discard(key)
        self.now -= size

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        before = {leaf.untyped_storage()._cdata for leaf in tree_leaves((args, kwargs)) if isinstance(leaf, torch.Tensor)}
        result = func(*args, **(kwargs or {}))
        for leaf in tree_leaves(result):
            if isinstance(leaf, torch.Tensor):
                storage = leaf.untyped_storage()
                key = storage._cdata
                if key not in before and key not in self.known:
                    self.known.add(key)
                    self.now += storage.nbytes()
                    weakref.finalize(storage, self._gone, key, storage.nbytes())
        self.most = max(self.most, self.now)
        return result


class Fresh:
    """Weights that are made anew at each request, as a reader of files gives them."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self.tensors = tensors

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.tensors[name].clone()


@pytest.mark.parametrize(("held", "piece"), [(0, 4), (3000, 8), (10**9, 8), (10**9, 10**9)])
def test_the_memory_formula_is_near_what_a_pass_holds(held, piece):
    like = replace(SMALL, wave=(8, 8, 16, 32))
    weights, how = Fresh(_weights(like)), coder.Manner(held, piece)
    latent, sound = _random(1, like.latent, 60), _random(1, 2, 60 * like.hop)
    for run, given, cost in (
            (coder.decode, latent, costs.decode_cost(like, 60, held, piece)),
            (coder.encode_raw, sound, costs.encode_cost(like, 60 * like.hop, held, piece))):
        with Tally() as tally:
            run(weights, given, like, how)
        measured = tally.most + given.nbytes
        assert 0.8 * cost.peak_bytes <= measured <= 1.02 * cost.peak_bytes, run.__name__


def test_the_work_formula_counts_each_product():
    """Counted for one convolution by hand, then for the cut: a margin is paid for at each inner edge."""
    whole, cut = (costs.decode_cost(SMALL, 100, 10**9, piece).multiplications for piece in (10**9, 25))
    margin = sizes.decoder_groups(SMALL, 10**9)[0].margin
    table = SMALL.depth * (100 * (4 * 64 + 3 * 8 * 6) + 2 * 100 * 100 * 8)
    assert margin < 25 and (cut - table) * 100 == (whole - table) * (100 + 6 * margin)
    single = [sizes.Group((Stage(Kind.CONV, "s", 3, 2, 7, padding=3),), 1, 1, 3)]
    one = costs._wave_cost(single, 3, 50, 100)
    assert one.multiplications == 50 * 3 * 2 * 7
    assert one.cpu_peak_bytes == one.peak_bytes + 4 * (50 * 3 + 50 * 2 + 3 * 2 * 7)
    assert costs.encode_cost(EAR_44K, 1024, HELD_NUMBERS, 1).read_bytes > 4 * 73_000_000


def test_the_scale_goes_both_ways():
    scale = coder.read_scale({"mean": _random(8), "std": _random(8).abs() + 0.1})
    latent = _random(1, 8, 5, seed=3)
    _close(scale.normalized(latent)[0, 2, 1], (float(latent[0, 2, 1]) - float(scale.mean[2])) / float(scale.std[2]))
    _close(scale.undone(scale.normalized(latent)), latent)
    with pytest.raises(ValueError, match="does not fit"):
        scale.normalized(latent.transpose(1, 2))
    with pytest.raises(ValueError, match="above zero"):
        coder.read_scale({"mean": torch.zeros(3), "std": torch.tensor([1.0, 0.0, 1.0])})


def test_a_sample_is_the_mean_plus_the_spread_times_noise():
    encoded = coder.encode(_weights(), _random(1, 2, 4 * SMALL.hop), SMALL, WHOLE)
    assert encoded.mean.shape == encoded.raw_spread.shape == (1, SMALL.latent, 4)
    noise = _random(1, SMALL.latent, 4, seed=8)
    spread = math.log(1 + math.exp(float(encoded.raw_spread[0, 1, 2])))
    _close(coder.drawn(encoded, noise)[0, 1, 2], float(encoded.mean[0, 1, 2]) + spread * float(noise[0, 1, 2]))


def test_a_file_with_other_names_or_values_is_refused():
    weights = _weights()
    shapes = {name: tuple(tensor.shape) for name, tensor in weights.items()}
    checks.check_file(shapes, weights, SMALL)
    gone = dict(shapes)
    del gone["decoder.layers.0.bias"]
    with pytest.raises(ValueError, match=r"decoder\.layers\.0\.bias' is missing"):
        checks.check_file(gone, weights, SMALL)
    with pytest.raises(ValueError, match="'extra' is unknown"):
        checks.check_file(shapes | {"extra": (1,)}, weights, SMALL)
    with pytest.raises(ValueError, match="has the shape"):
        checks.check_file(shapes | {"decoder.layers.0.bias": (1,)}, weights, SMALL)
    for name, words in (("transformers.layers.1.ff_norm.beta", "no offset"),
                        ("transformers.rotary_pos_emb.inv_freq", "turning speeds"),
                        ("encoder.layers.1.layers.1.layers.2.beta", "two snakes")):
        with pytest.raises(ValueError, match=words):
            checks.check_file(shapes, weights | {name: weights[name] + 1}, SMALL)


def test_the_published_sizes_give_the_published_file():
    shapes = sizes.stored_shapes(EAR_44K)
    shared = sum(math.prod(shape) for name, shape in shapes.items()
                 if name.startswith(("encoder.", "decoder.")) and name.endswith((".layers.2.alpha", ".layers.2.beta")))
    assert len(shapes) == 386
    assert sum(math.prod(shape) for shape in shapes.values()) - shared == 147_832_082
    assert EAR_44K.hop == 1024


def test_the_published_numbers_are_those_of_the_rules():
    """Written here a second time: a changed digit gives a sound that nobody hears as wrong."""
    assert sizes.SoundSizes(
        2, 64, (128, 128, 256, 512, 1024, 2048), (2, 4, 4, 4, 8), (1, 3, 9), 7, 3, 2, 32, 256, 1e4, 1e-5, 1e-9) == EAR_44K
    assert (published.RATE, published.CROSSINGS, published.ROLLOFF, published.FILE_BYTES) == (44_100, 6, 0.99, 591_453_838)
    assert published.FILE_SHA256 == "0362dc7e96566869747dbe079b0a6d71c090b0a3a5d5077779e7be17c096d9d5"


def test_the_small_numbers_below_the_line_count_where_a_sound_is_nearly_still():
    """Ordinary numbers hide them, so these two rows are chosen to show them."""
    row = torch.tensor([[1e-3, -1e-3, 1e-3, -1e-3], [5.0, 5.0, 5.0, 5.0]])
    wanted = 1e-3 / math.sqrt(1e-6 + 1e-5) * torch.tensor([1.0, -1.0, 1.0, -1.0])
    _close(rows.norm(row, torch.ones(4), EAR_44K.norm_eps), torch.stack([wanted, torch.zeros(4)]))
    # exp(-21) is 7.6e-10, so 1e-9 is the larger part of the sum.
    weights = {"s.alpha": torch.zeros(1), "s.beta": torch.full((1,), -21.0)}
    x = torch.full((1, 1, 1), 1e-5)
    got = waves.load_stage(Stage(Kind.SNAKE, "s", 1, 1), weights, x.device, EAR_44K.snake_eps)(x)
    _close(got, torch.full((1, 1, 1), 1e-5 + math.sin(1e-5) ** 2 / (math.exp(-21) + 1e-9)))


def test_the_first_half_of_the_encoder_is_the_mean():
    weights, sound = _weights(), _random(1, 2, 3 * SMALL.hop)
    raw = coder.encode_raw(weights, sound, SMALL, WHOLE)
    mean, spread = coder.encode(weights, sound, SMALL, WHOLE)
    assert torch.equal(mean, raw[:, :SMALL.latent]) and torch.equal(spread, raw[:, SMALL.latent:])


def test_silence_and_a_very_loud_sound_stay_finite_and_the_input_is_not_changed():
    weights = _weights()
    for level in (0.0, 1.0, 1000.0):
        sound = _random(1, 2, 6 * SMALL.hop) * level
        before = sound.clone()
        mean = coder.encode(weights, sound, SMALL, coder.Manner(0, 2)).mean
        latent = mean.clone()
        assert coder.decode(weights, mean, SMALL, coder.Manner(0, 2)).isfinite().all()
        assert torch.equal(sound, before) and torch.equal(mean, latent) and mean.isfinite().all()


def test_a_stored_weight_is_gone_before_the_next_layer_is_asked_for():
    stored = _weights()
    owners = [stage.name for stage in (*sizes.encoder_stages(SMALL), *sizes.decoder_stages(SMALL))]
    owners += [f"transformers.layers.{at}" for at in range(SMALL.depth)]
    alive: list[str] = []

    def owner(name: str) -> str:
        return next(found for found in owners if name.startswith(f"{found}."))

    class Watched:
        def __getitem__(self, name: str) -> torch.Tensor:
            assert {owner(other) for other in alive} <= {owner(name)}
            fresh = stored[name].clone()
            alive.append(name)
            weakref.finalize(fresh.untyped_storage(), alive.remove, name)
            return fresh

    coder.decode(Watched(), _random(1, SMALL.latent, 5), SMALL, coder.Manner(0, 2))
    coder.encode_raw(Watched(), _random(1, 2, 5 * SMALL.hop), SMALL, coder.Manner(0, 2))
    assert not alive


def test_wrong_shapes_are_refused_in_words():
    weights = _weights()
    for bad in (torch.zeros(1, 7, 3), torch.zeros(8, 3), torch.zeros(1, 8, 0)):
        with pytest.raises(ValueError, match="sound decoder takes"):
            coder.decode(weights, bad, SMALL, WHOLE)
    for bad in (torch.zeros(1, 1, 64), torch.zeros(1, 2, SMALL.hop - 1)):
        with pytest.raises(ValueError, match="sound encoder takes"):
            coder.encode_raw(weights, bad, SMALL, WHOLE)
    with pytest.raises(ValueError, match="pieces of 0"):
        coder.decode(weights, torch.zeros(1, 8, 3), SMALL, coder.Manner(0, 0))
    with pytest.raises(ValueError, match="stride"):
        replace(SMALL, strides=(2, 3, 4))
