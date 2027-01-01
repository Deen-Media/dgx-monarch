"""The base of the format readers on made up data: cards, registry, refusals, tail, error rule."""

from __future__ import annotations

import dataclasses
import math
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import torch

from dgx_monarch.engine.formats import bf16, judge, refusals, registry
from dgx_monarch.engine.formats.cards import Form, Proof
from dgx_monarch.engine.formats.number_types import e2m1, e4m3, e8m0, nibbles
from dgx_monarch.engine.formats.reader import Landing, Part, Reader, Stored, turn, turn_table
from dgx_monarch.engine.models.magi2.weight_sets import WEIGHT_SETS
from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag


class Entry(NamedTuple):
    dtype: str
    shape: tuple[int, ...]


def noise(*shape: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def raw(*values: int) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.uint8)


# Cards and weight sets

def test_a_card_claims_real_bytes_only_with_a_record() -> None:
    with pytest.raises(ValueError, match="go together"):
        dataclasses.replace(bf16.CARD, proof_record="")
    with pytest.raises(ValueError, match="go together"):
        dataclasses.replace(bf16.CARD, proof=Proof.ARITHMETIC)


def test_every_weight_set_is_pinned_and_points_at_known_sets() -> None:
    for key, card in WEIGHT_SETS.items():
        assert card.key == key and len(card.revision) == 40
        for other in (card.same_as, card.missing_from):
            assert other == "" or other in WEIGHT_SETS
        assert not (card.closed and card.may_fetch)
    with pytest.raises(ValueError, match="full revision"):
        dataclasses.replace(WEIGHT_SETS["A"], revision="95c0f349")


# Registry

def stored(**parts: Part) -> Stored:
    return Stored("layer.W_down", parts, file="part.safetensors")


def test_registry_finds_the_bf16_reader() -> None:
    assert registry.identify(stored(weight=Part("BF16", (4, 8, 16)))).card is bf16.CARD


def test_registry_asks_every_module_that_has_readers() -> None:
    folder = Path(registry.__file__).parent
    with_readers = {path.stem for path in folder.glob("*.py") if "\nREADERS = " in path.read_text()}
    assert {module.__name__.rpartition(".")[2] for module in registry.MODULES} == with_readers


def test_a_format_of_the_models_makers_needs_the_word_of_the_model() -> None:
    """The word comes from the model folder. Without it, or with another one, the format is not theirs."""
    lone = stored(weight=Part("BF16", (4, 8)))
    for word, text, rest in (("made", "made-up-v1", "up-v1"), ("", "made-up-v1", ""), ("", "-up-v1", ""),
                             ("made", "other-up-v1", ""), ("made", "madeup-v1", ""), ("made", None, "")):
        assert dataclasses.replace(lone, model=word).own_format(text) == rest


def test_registry_refuses_an_unknown_format_by_its_marker() -> None:
    odd = dataclasses.replace(stored(weight=Part("U8", (4, 8, 16))), marker={"format": "made_up"})
    with pytest.raises(refusals.FormatRefusalError) as caught:
        registry.identify(odd)
    assert caught.value.code == "unknown_weight_format"
    tag = parse_leading_refusal_tag(str(caught.value))
    assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS
    for word in ("part.safetensors", "layer.W_down", "made_up", "Nothing was loaded", "bf16"):
        assert word in str(caught.value)


def test_registry_refuses_when_two_readers_say_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    twin = Reader(dataclasses.replace(bf16.CARD, name="other"), lambda _: True, bf16.slow)
    monkeypatch.setattr(registry, "readers", lambda: {"bf16": bf16.READERS[0], "other": twin})
    with pytest.raises(refusals.FormatRefusalError, match="2 ways") as caught:
        registry.identify(stored(weight=Part("BF16", (8, 16))))
    assert caught.value.code == "unclear_weight_format"


def test_collect_reads_both_ways_of_naming_parts() -> None:
    tensors = {"a.W": Entry("U8", (2, 4)), "a.W_scale": Entry("F32", (2, 1)), "a.Wide": Entry("F32", (1,)),
               "b.W.weight": Entry("U8", (2, 4)), "b.W.weight_scale": Entry("F32", (2,))}
    assert set(Stored.collect("a.W", tensors).parts) == {"weight", "weight_scale"}
    assert set(Stored.collect("b.W", tensors).parts) == {"weight", "weight_scale"}


def test_collect_refuses_two_tensors_for_one_part() -> None:
    """Both ways of naming in one header: the later tensor would hide the other."""
    tensors = {"b.W.weight": Entry("U8", (2, 4)), "b.W.weight_scale": Entry("F32", (2,)), "b.W_scale": Entry("F32", (2, 1))}
    with pytest.raises(refusals.FormatRefusalError, match=r"b\.W_scale") as caught:
        Stored.collect("b.W", tensors, file="part.safetensors")
    assert caught.value.code == "damaged_weight_file" and "part.safetensors" in str(caught.value)


@pytest.mark.parametrize("marker", [
    *({"format": name} for name in ("sn_lm_gate_up", "sn_lm_down", "sn_qtip_l12", "fitq2", "swiglu_53_convrot",
                                    "lm5_bp_convrot", "nvfp4", "int8_tensorwise")),
    {"format": "sn_lm_down", "tier_widths": 512, "tier_bits": 5, "n_dim": 512, "num_experts": 4},
    {"format": "sn_qtip_l12", "role": "down", "tier_widths": [512], "num_experts": 4},
    {"format": "fitq2", "version": "2.0", "code": ["fq2"]},
])
def test_a_marker_that_cannot_be_taken_apart_is_damage_and_no_crash(marker: dict[str, Any]) -> None:
    """A missing entry or one of another type gets the refusal a user can read, with the name of the file."""
    for parts in ({"weight": Part("U8", (4, 64))},
                  {"weight": Part("U8", (4, 64)), "weight_luts": Part("I8", (64,)), "weight_scale": Part("F16", (4, 64))},
                  {"weight": Part("U8", (4, 64)), "weight_lut_v1": Part("I8", (4096,)),
                   "weight_lut_v2": Part("I8", (4096, 2)), "weight_scale": Part("F32", (4, 64))},
                  {"streams": Part("I32", (4, 1, 512)), "s_row": Part("F32", (4, 16)), "sign_in": Part("I32", (16,))}):
        with pytest.raises(refusals.FormatRefusalError) as caught:
            registry.identify(dataclasses.replace(stored(**parts), marker=marker))
        assert caught.value.code == "damaged_weight_file" and "part.safetensors" in str(caught.value)


REFUSALS = [
    ("unknown_weight_format", lambda: refusals.refuse_unknown("t", ["bf16"], dtype="U8", shape=(2, 3))),
    ("unclear_weight_format", lambda: refusals.refuse_unclear("t", ["a", "b"], "A marker would decide.")),
    ("format_not_proven", lambda: refusals.refuse_unproven("x", "the bit order.", "check x")),
    ("other_version", lambda: refusals.refuse_other_version("some/set", ["1", "2"], "3")),
    ("damaged_weight_file", lambda: refusals.refuse_damaged("t", "16 entries", "15")),
    ("missing_companion_file", lambda: refusals.refuse_missing_companion(
        "gains.json", "a gain for each tier", "pictures look plausible and are wrong")),
    ("closed_weight_format", lambda: refusals.refuse_closed("some/set", "A runtime image.", "other/set")),
    ("closed_weight_format", lambda: refusals.refuse_closed("some/set", "A runtime image.")),
]


@pytest.mark.parametrize(("code", "refuse"), REFUSALS)
def test_every_refusal_opens_with_its_class_and_names_what_works(code: str, refuse: Callable[[], None]) -> None:
    """Class P: no consent makes an unread file right, so the text says what to use."""
    with pytest.raises(refusals.FormatRefusalError) as caught:
        refuse()
    error, again = caught.value, pickle.loads(pickle.dumps(caught.value))  # noqa: S301
    assert error.code == again.code == code and str(error) == str(again)
    tag = parse_leading_refusal_tag(str(error))
    assert tag is not None and (tag.refusal_class, tag.guard, tag.waivable) == (RefusalClass.PHYSICS, None, False)
    assert refusals.NOTHING in str(error) and "Use " in str(error)


def test_every_code_has_a_refusal_and_no_other_code_is_taken() -> None:
    assert {code for code, _ in REFUSALS} == refusals.CODES
    with pytest.raises(ValueError, match="made_up"):
        refusals.FormatRefusalError("text", "made_up")


# BF16

def test_bf16_reads_bytes_and_keeps_every_number() -> None:
    weight = torch.frombuffer(bytearray(b"\x80\x3f\xc0\xbf"), dtype=torch.bfloat16).reshape(1, 1, 2)
    landing = bf16.slow({"weight": weight}, [0])
    assert landing.weight().tolist() == [[[1.0, -1.5]]]
    bank = noise(3, 4, 8).to(torch.bfloat16)
    assert torch.equal(bf16.slow({"weight": bank}, [2, 0]).bf16(), bank[[2, 0]])


def test_bf16_does_not_claim_scaled_or_marked_tensors() -> None:
    lone = stored(weight=Part("BF16", (4, 8, 16)))
    assert bf16.matches(lone)
    assert not bf16.matches(stored(weight=Part("BF16", (4, 8)), weight_scale=Part("F32", (4,))))
    assert not bf16.matches(dataclasses.replace(lone, marker={"format": "nvfp4"}))
    assert not bf16.matches(stored(weight=Part("U8", (4, 8))))
    with pytest.raises(refusals.FormatRefusalError) as caught:
        bf16.matches(stored(weight=Part("BF16", (8,))))
    assert caught.value.code == "damaged_weight_file"


# The shared tail

def test_regular_table_has_the_properties_of_the_rule() -> None:
    table = turn_table("regular", 256)
    assert torch.equal(table, table.T) and torch.equal(table.sum(1), torch.full((256,), 16.0))
    assert torch.equal(table @ table, 256 * torch.eye(256))
    x = torch.arange(256)[:, None] ^ torch.arange(256)[None, :]
    bits = x & (x >> 1) & 0x55
    odd = torch.stack([bits >> place & 1 for place in range(0, 8, 2)]).sum(0) % 2
    assert torch.equal(table < 0, odd == 1)


def test_sylvester_table_and_sizes() -> None:
    assert turn_table("sylvester", 4).tolist() == [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    with pytest.raises(ValueError, match="no regular table"):
        turn_table("regular", 32)
    with pytest.raises(ValueError, match="no whole groups"):
        turn(noise(2, 100), "sylvester", 64)


def test_landing_undoes_turns_and_factors_in_order() -> None:
    weight, into, out = noise(2, 128, 256), noise(2, 256, seed=2).abs() + 1, noise(2, 128, seed=3).abs() + 1
    inside = turn((weight / out[:, :, None]).mT, "sylvester", 128).mT
    inside = turn(inside / into[:, None, :], "sylvester", 128)
    landing = Landing(Form.BF16_ROW, inside, torch.ones(2, 128, 1), ("sylvester", 128), into, ("sylvester", 128), out)
    assert judge.relative_error(landing.weight(), weight) < 1e-3


def test_landing_repeats_group_scales_and_refuses_bad_shapes() -> None:
    numbers = torch.ones(1, 1, 128, dtype=torch.int8)
    scale = torch.tensor([[[2.0, 3.0]]])
    assert Landing(Form.INT8_GROUP, numbers, scale).weight()[0, 0, [0, 63, 64, 127]].tolist() == [2, 2, 3, 3]
    for form, values, scales in ((Form.INT8_ROW, numbers, scale), (Form.BF16_ROW, numbers, scale[..., :1]),
                                 (Form.INT8_GROUP, numbers, torch.ones(1, 1, 3)),
                                 (Form.INT8_ROW, numbers, torch.ones(1, 2, 1))):
        with pytest.raises(ValueError):
            Landing(form, values, scales)


def test_landing_refuses_numbers_that_are_not_finite() -> None:
    """One bad scale or factor would spread over a whole row, or over a whole turn group, without an error."""
    numbers, good = torch.ones(1, 2, 256, dtype=torch.int8), torch.ones(1, 2, 1)
    bad = torch.tensor([[[1.0], [math.nan]]])
    for build in (lambda: Landing(Form.INT8_ROW, numbers, bad),
                  lambda: Landing(Form.BF16_ROW, numbers * bad, good),
                  lambda: Landing(Form.INT8_ROW, numbers, good, input_factor=torch.full((1, 256), math.inf)),
                  lambda: Landing(Form.INT8_ROW, numbers, good, output_factor=bad[:, :, 0]),
                  lambda: Landing(Form.INT8_ROW, 2 * numbers, good * 3e38).weight()):
        with pytest.raises(refusals.FormatRefusalError, match=r"finite|FP32 can hold") as caught:
            build()
        assert caught.value.code == "damaged_weight_file"


def test_landing_refuses_factors_of_another_length() -> None:
    """A factor for one input, or for other experts, would be spread over all of them."""
    numbers, scale = torch.ones(2, 4, 256, dtype=torch.int8), torch.ones(2, 4, 1)
    for more in ({"input_factor": torch.ones(1, 1)}, {"input_factor": torch.ones(3, 256)},
                 {"output_factor": torch.ones(1, 1)}, {"output_factor": torch.ones(256)}):
        with pytest.raises(ValueError, match="do not fit"):
            Landing(Form.INT8_ROW, numbers, scale, **more)


def test_rounding_to_bf16_is_ties_to_even() -> None:
    values = torch.tensor([[[1 + 2.0**-8, 1 + 3 * 2.0**-8]]])
    landing = Landing(Form.BF16_ROW, values, torch.ones(1, 1, 1))
    assert landing.bf16().float().tolist() == [[[1.0, 1 + 2.0**-6]]]


# Number types

def test_e4m3_golden_values() -> None:
    values = e4m3(raw(0x00, 0x01, 0x08, 0x38, 0x3C, 0x7E, 0xB8))
    assert values.tolist() == [0, 2.0**-9, 2.0**-6, 1, 1.5, 448, -1]
    for byte in (0x7F, 0xFF):
        with pytest.raises(refusals.FormatRefusalError, match="7F or FF"):
            e4m3(raw(byte))


def test_e4m3_equals_the_public_type_of_torch() -> None:
    every = torch.tensor([b for b in range(256) if b & 127 != 127], dtype=torch.uint8)
    assert torch.equal(e4m3(every), every.view(torch.float8_e4m3fn).float())


def test_small_types_and_nibble_order() -> None:
    assert e2m1(torch.arange(16, dtype=torch.uint8)).tolist() == [
        0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    assert e8m0(raw(126, 127, 130)).tolist() == [0.5, 1, 8]
    assert e8m0(raw(0)).item() == 2.0**-127
    assert nibbles(raw(0x21), "low").tolist() == [1, 2] and nibbles(raw(0x21), "high").tolist() == [2, 1]
    with pytest.raises(refusals.FormatRefusalError):
        e8m0(raw(255))
    with pytest.raises(refusals.FormatRefusalError):
        e2m1(raw(16))


# The error rule

def test_errors_gain_and_refused_input() -> None:
    weight = noise(64, 64)
    assert judge.relative_error(weight * 1.05, weight) == pytest.approx(5, abs=1e-3)
    assert judge.gain(weight / 35, weight) == pytest.approx(35, rel=1e-5)
    assert judge.relative_error(weight, weight) == 0
    for bad in (weight[:32], weight * math.nan):
        with pytest.raises(ValueError):
            judge.relative_error(bad, weight)


def test_error_by_position_shows_a_wrong_edge_on_either_axis() -> None:
    weight = noise(512, 512)
    good = weight + 0.39 * noise(512, 512, seed=2)
    edge = good.clone()
    edge.unflatten(1, (-1, 64))[:, :, :4] = noise(512, 8, 4, seed=3)
    assert judge.unevenness(judge.error_by_position(good, weight, 64)) < 1.25
    assert judge.unevenness(judge.error_by_position(edge, weight, 64)) > 3
    assert judge.unevenness(judge.error_by_position(edge.T, weight.T, 64, axis=0)) > 3


def test_weak_columns_do_not_look_like_a_wrong_edge() -> None:
    weight = noise(512, 512)
    weight[:, 7::64] *= 0.3
    good = weight + 0.01 * noise(512, 512, seed=2)
    assert judge.unevenness(judge.error_by_position(good, weight, 64)) < 1.25


@pytest.mark.parametrize(("errors", "band", "state"), [
    ({"a": 9.0, "b": 140.0}, "4", "proven"),
    ({"a": 9.0}, "4", "proven"),
    ({"a": 9.0, "b": 17.9}, "4", "not_proven"),
    ({"a": 35.0, "b": 140.0}, "4", "wrong_rule"),
    ({"a": 2.0, "b": 140.0}, "4", "wrong_rule"),
    ({"a": 0.0, "b": 0.0}, "16", "not_proven"),
])
def test_acceptance_rule(errors: dict[str, float], band: str, state: str) -> None:
    verdict = judge.judge(errors, band)
    assert verdict.state.value == state and verdict.winner == "a"


def readings() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """One bit a weight with one scale per row: the original, the right reading and two close rivals."""
    original = noise(128, 512) * torch.linspace(0.5, 2, 128)[:, None]
    numbers, scale = original.sign(), original.abs().mean(1, keepdim=True)
    return original, {"rule": numbers * scale, "next row": numbers * scale.roll(-1, 0),
                      "one higher": (numbers + 0.1) * scale}


def judged(original: torch.Tensor, read: dict[str, torch.Tensor], band: str | tuple[float, float]) -> judge.Verdict:
    errors = {name: judge.relative_error(weight, original) for name, weight in read.items()}
    best = min(errors, key=lambda name: errors[name])
    pulls = {name: judge.pull(read[best], weight, original) for name, weight in read.items() if name != best}
    return judge.judge(errors, band, pulls, judge.gain(read[best], original), judge.bend(read[best], original))


def test_pull_tells_close_readings_apart_at_one_bit() -> None:
    original, read = readings()
    for band in ("1", (70.0, 80.0)):
        verdict = judged(original, read, band)
        assert verdict.state.value == "proven" and verdict.winner == "rule" and not verdict.by_error
    assert judge.pull(read["rule"], read["next row"], original) < 0.05
    assert judge.pull(read["next row"], read["rule"], original) > 0.95
    assert judge.judge(dict(verdict.errors), "1").state.value == "not_proven"


def test_readings_that_are_wrong_in_the_same_way_are_not_proven() -> None:
    original, _ = readings()
    numbers, scale = original.sign(), original.abs().mean(1, keepdim=True)
    order = [torch.randperm(128, generator=torch.Generator().manual_seed(seed)) for seed in (1, 2)]
    wrong = {str(n): numbers * scale[rows] for n, rows in enumerate(order)}
    assert judge.pull(wrong["0"], wrong["1"], original) == pytest.approx(0.5, abs=0.1)
    assert judged(original, wrong, (10.0, 200.0)).state.value == "not_proven"
    assert judged(original, wrong, "1").state.value == "wrong_rule"


def test_pull_is_not_asked_when_factor_or_line_are_off() -> None:
    original, read = readings()
    weak = {name: weight * 1.4 for name, weight in read.items()}
    assert judged(original, weak, "4").state.value == "wrong_rule"
    fine = (original * 20).round() / 20
    cut = {"cut": fine.clamp(-1, 1), "next row": (fine + 0.02).clamp(-1, 1)}
    assert judge.bend(fine, original) < 0.02 and judge.bend(cut["cut"], original) > judge.BEND
    assert judged(original, cut, "int8").state.value == "wrong_rule"


def test_a_rival_that_is_the_winner_times_a_number_has_no_pull() -> None:
    original, read = readings()
    assert math.isnan(judge.pull(read["rule"], 3 * read["rule"], original))
    assert judged(original, {"rule": read["rule"], "tripled": 3 * read["rule"]}, (70.0, 80.0)).state.value == "proven"


def test_judge_refuses_missing_numbers() -> None:
    calls: list[tuple[dict[str, float], dict[str, Any]]] = [
        ({}, {}), ({"a": math.nan}, {}), ({"a": 9.0}, {"pulls": {"b": 0.0}})]
    for errors, more in calls:
        with pytest.raises(ValueError):
            judge.judge(errors, "4", **more)
