"""MAGI-2's forward pass on a small copy: against a second version, its variants, and equal bytes on every split.

Rule numbers such as S-ATT-7 are those of the model's specification.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dgx_monarch.engine import ops
from dgx_monarch.engine.models.magi2 import feed_forward, network, sublayers
from dgx_monarch.engine.models.magi2.choices import FIRST, Choices, open_choices
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
from engine_magi2_helpers import LONG, REFERENCES, RICH, Clip, EditedWeights, gap, make_clip, run, run_fine
from engine_magi2_reference import velocity
from engine_rank_helpers import run_ranks, seeded


@pytest.fixture(scope="module")
def rich() -> Clip:
    return make_clip(RICH, REFERENCES)


@pytest.fixture(scope="module")
def second(rich: Clip) -> torch.Tensor:
    return velocity(RandomWeights(SMALL, 1), *rich)


def test_the_forward_matches_one_written_row_by_row_in_fp64(
    rich: Clip, second: torch.Tensor, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-IN-1, S-TIME-2 and 3, S-ROPE-1 to 5, S-NORM-1 to 3, S-LIN-1, S-ATT-1 to 10, S-ACT-1 to 3, S-DENSE-1,
    S-EXP-1 to 8, S-ROUTE-1 to 3, S-HC-0 to 5, S-OUT-1 to 3 and the order of chapter 3, all first candidates."""
    assert gap(run_fine(monkeypatch, rich), second) < 1e-4


def test_bf16_on_the_way_costs_little_unless_it_changes_a_choice_of_experts(
    rich: Clip, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-TYPE-1: rounding turns some expert choices, and a row with another expert is another row. The rest stays close."""
    choices: list[torch.Tensor] = []
    straight = ops.route_by_logistic

    def noted(*given):
        experts, shares = straight(*given)
        choices.append(experts.sort(-1).values)
        return experts, shares

    monkeypatch.setattr(ops, "route_by_logistic", noted)
    fine, fine_choices = run_fine(monkeypatch, rich), torch.cat(choices, 1)
    choices.clear()
    real, real_choices = run(rich), torch.cat(choices, 1)
    turned = (fine_choices != real_choices).any(-1)
    assert turned.shape == (len(rich.features), 16 * 2) and turned.double().mean() < 0.1
    steady = (rich.rows.heads < 2) & ~turned.any(1)
    assert int(steady.sum()) > 20
    assert ((real - fine).norm(dim=1) / fine.norm(dim=1))[steady].max() < 0.05


def _reorder(size: int, order: list[int]):
    """Put the rows of every block of ``size`` rows into ``order``: new row n is old row order[n]."""
    return lambda tensor: tensor.unflatten(0, (-1, size))[:, order].flatten(0, 1)


def _gate_up_order(layout: str, half: int) -> list[int]:
    gate, up = list(range(half)), list(range(half, 2 * half))
    if layout == "up half first":
        return up + gate
    pairs = zip(gate, up, strict=True) if layout == "even rows gate" else zip(up, gate, strict=True)
    return [row for pair in pairs for row in pair]


def _head_channels(order: list[int]) -> dict:
    """Edits that put the channels of every query and key head into ``order``."""
    width, turning = SMALL.head_width, SMALL.query_heads + SMALL.key_heads
    rest = list(range(turning * width, (turning + SMALL.key_heads) * width))
    rows = [head * width + channel for head in range(turning) for channel in order] + rest
    return {"linear_qkv.weight": _reorder(len(rows), rows),
            "q_norm.weight": _reorder(width, order), "k_norm.weight": _reorder(width, order)}


def _rewritten() -> dict[str, tuple[dict, dict]]:
    """Variants with the edit of the weights that undoes them: a name, the choices, the edits."""
    found: dict[str, tuple[dict, dict]] = {}
    for field, end in (("attention_norm", "attention.pre_norm.weight"), ("query_norm", "q_norm.weight"),
                       ("key_norm", "k_norm.weight"), ("mlp_norm", "mlp.pre_norm.weight")):
        found[f"O1 {field}"] = ({field: "stored"}, {end: lambda weight: weight + 1})
    for order in open_choices()["class_order"].options[1:]:
        blocks = [("picture", "sound", "text").index(kind) for kind in str(order).split()]
        found[f"O2 {order}"] = ({"class_order": order}, {"class blocks": lambda whole, blocks=blocks: whole[blocks]})
    for field, end, half in (("dense_layout", "mlp.gate_up_proj.weight", SMALL.dense_hidden),
                             ("shared_layout", "shared_gate_up_proj.weight", SMALL.shared_hidden),
                             ("class_layout", "modality_gate_up_proj.weight", SMALL.class_hidden)):
        for layout in open_choices()[field].options[1:]:
            found[f"O3 {field} {layout}"] = (
                {field: layout}, {end: _reorder(2 * half, _gate_up_order(str(layout), half))})
    for layout in open_choices()["expert_layout"].options[1:]:
        rows = _gate_up_order(str(layout), SMALL.expert_hidden)
        found[f"O3 expert_layout {layout}"] = (
            {"expert_layout": layout}, {"W_gate_up": lambda bank, rows=rows: bank[:, rows]})
    root = SMALL.state_width**0.5
    found["O4"] = ({"projection_factor": "one over the root of the state width"},
                   {"proj.weight": lambda weight: weight * root if weight.shape[1] == SMALL.state_width else weight})
    read, write, mix = list(range(4)), list(range(4, 8)), list(range(8, 24))
    for name, rows in (("write read mix", write + read + mix), ("mix read write", mix + read + write)):
        found[f"O7 {name}"] = ({"coefficient_order": name},
                               {"mhc_attn.proj.weight": _reorder(24, rows), "mhc_mlp.proj.weight": _reorder(24, rows),
                                "mhc_attn.bias": _reorder(24, rows), "mhc_mlp.bias": _reorder(24, rows)})
    queries, keys = SMALL.query_width, SMALL.key_width
    swapped = [*range(queries), *range(queries + keys, queries + 2 * keys), *range(queries, queries + keys)]
    found["O8"] = ({"fused_order": "values first"}, {"linear_qkv.weight": _reorder(len(swapped), swapped)})
    group, width = SMALL.query_heads // SMALL.key_heads, SMALL.head_width
    heads = [new % SMALL.key_heads * group + new // SMALL.key_heads for new in range(SMALL.query_heads)]
    channels = [head * width + channel for head in heads for channel in range(width)]
    found["O9"] = ({"query_groups": "every eighth"}, {
        "linear_qkv.weight": _reorder(queries + 2 * keys, [*channels, *range(queries, queries + 2 * keys)]),
        "sinks": lambda sinks: sinks[heads], "linear_g.weight": _reorder(SMALL.query_heads, heads),
        "linear_proj.weight": lambda weight: weight[:, channels]})
    by_expert = lambda rows: rows.unflatten(0, (SMALL.expert_heads, -1)).transpose(0, 1).flatten(0, 1)  # noqa: E731
    found["O15"] = ({"router_rows": "expert by expert"}, {"router.weight": by_expert, "expert_bias": by_expert})
    pairs, bands, rest = SMALL.turned_pairs, SMALL.turned_pairs // 4, list(range(2 * SMALL.turned_pairs, width))
    found["O17 neighbours"] = ({"pairing": "neighbours"}, _head_channels(
        [channel for pair in range(pairs) for channel in (pair, pair + pairs)] + rest))
    found["O17 inside"] = ({"pairing": "inside each axis"}, _head_channels(
        [axis * bands + side * pairs + band for axis in range(4) for side in (0, 1) for band in range(bands)] + rest))
    found["O17 sign"] = ({"turn": "backward"}, _head_channels([*range(pairs, 2 * pairs), *range(pairs), *rest]))
    for order in ("word time height width", "height word width time"):
        at = [("time", "height", "width", "word").index(axis) * bands + band for axis in order.split() for band in range(bands)]
        found[f"O18 {order}"] = ({"axis_order": order}, _head_channels(at + [pair + pairs for pair in at] + rest))
    turned = [*range(8), *(8 + 4 * column + row for row in range(4) for column in range(4))]
    found["O24 with rows first"] = ({"mixing_direction": "column is output", "mixing_first": "rows"}, {
        "mhc_attn.proj.weight": _reorder(24, turned), "mhc_mlp.proj.weight": _reorder(24, turned),
        "mhc_attn.bias": _reorder(24, turned), "mhc_mlp.bias": _reorder(24, turned)})
    for reach, factor in (("whole sum", 1 / 5.16), ("shared and class averaged", 2.0)):
        scaled = lambda weight, factor=factor: weight.float() * factor  # noqa: E731
        found[f"O25 {reach}"] = (
            {"factor_reach": reach}, {"shared_down_proj.weight": scaled, "modality_down_proj.weight": scaled})
    found["O13"] = ({"velocity": "clean minus noise"},
                    {"linear_video.weight": torch.neg, "linear_audio.weight": torch.neg})
    return found


@pytest.mark.parametrize("name", sorted(_rewritten()))
def test_a_variant_on_rewritten_weights_is_the_first_candidate(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A variant that only reads the stored numbers in another order, sign or size can be undone in the weights."""
    chosen, edits = _rewritten()[name]
    choices = Choices(**chosen)
    wanted = run_fine(monkeypatch, make_clip(RICH, REFERENCES))
    clip = make_clip(RICH, REFERENCES, choices)
    assert gap(run_fine(monkeypatch, clip, choices, EditedWeights(edits)), wanted) < 1e-4
    assert gap(run_fine(monkeypatch, clip, choices), wanted) > 1e-3


# Small by nature: a number far below the others, an order and a start that twenty rounds even out, a rounding.
QUIET = {"norm_small", "mixing_first", "coefficient_type", "mixing_form rounds"}


@pytest.mark.parametrize("name", sorted(set(open_choices()) - {"mixing_small"}))
def test_every_variant_changes_the_result(name: str, rich: Clip, monkeypatch: pytest.MonkeyPatch) -> None:
    made = rich.rows.heads < 2
    first = run_fine(monkeypatch, rich)[made]
    for option in open_choices()[name].options[1:]:
        choices = replace(FIRST, **{name: option})
        clip = make_clip(RICH, REFERENCES, choices)
        got = run_fine(monkeypatch, clip, choices)[clip.rows.heads < 2]
        assert torch.isfinite(got).all()
        assert gap(got, first) > (0 if {name, f"{name} {option}"} & QUIET else 1e-3), option


def test_the_routed_experts_keep_the_settled_activation(rich: Clip, monkeypatch: pytest.MonkeyPatch) -> None:
    """S-ACT-1 and S-ACT-2: O11 is open for the dense layers and for the shared and class experts, never for these."""
    routed, straight = [], ops.grouped_fused_experts
    monkeypatch.setattr(ops, "grouped_fused_experts", lambda *given: (routed.append(given[6]), straight(*given))[1])
    run(rich, Choices(dense_activation="plain", shared_activation="plain"))
    assert routed and set(routed) == {ops.Activation(7.0, 1.702, 1.0)}


def test_the_small_number_of_the_mixing_rounds_hardly_matters() -> None:
    """O55 for S-HC-4. One round shows it in an almost empty column; twenty rounds even it out below FP32's last digits."""
    numbers = torch.zeros(1, 24)
    numbers[0, 8 + 3 :: 4] = -28.0  # exp(-28) is 7e-13
    for rounds, least, most in ((1, 0.1, 1.0), (20, 0.0, 1e-5)):
        sheet = replace(SMALL, mixing_rounds=rounds)
        tables = [
            sublayers.split_coefficients(sheet, Choices(mixing_small=small, mixing_first="rows"), numbers)[2]
            for small in (1e-12, 0.0, 1e-8)]
        for one, other in ((0, 1), (0, 2), (1, 2)):
            assert least <= float((tables[one] - tables[other]).abs().max()) <= most


def _here(choices: Choices, weights, rows, classes: torch.Tensor) -> sublayers.Pass:
    from engine_magi2_helpers import WholeWork

    return sublayers.Pass(SMALL, choices, weights, WholeWork(), classes, network.turning_angles(SMALL, rows, choices))


def test_streams_channel_by_channel_are_the_same_layer_on_reordered_channels(monkeypatch: pytest.MonkeyPatch) -> None:
    """S-HC-0 and O10: channel i of stream s lies at place 4 i + s. The time feature keeps its places, so one layer only."""
    monkeypatch.setattr(sublayers, "STATE", torch.float32)
    monkeypatch.setattr(feed_forward, "STATE", torch.float32)
    wide = [stream * SMALL.width + channel for channel in range(SMALL.width) for stream in range(SMALL.streams)]
    state, classes = seeded(4, 30, SMALL.state_width), torch.arange(30) % 3
    places = seeded(5, 30, 4).double()
    edits = {f"mhc_{part}.proj.weight": lambda weight: weight[:, wide] for part in ("attn", "mlp")}
    choices = Choices(stream_layout="channel by channel")
    for layer, feed in ((0, feed_forward.dense), (1, feed_forward.expert_layer)):
        for part, sublayer in (("mhc_attn", sublayers.attention), ("mhc_mlp", feed)):
            first = sublayers.connect(_here(FIRST, RandomWeights(SMALL, 1), places, classes), layer, part, state, sublayer)
            other = sublayers.connect(
                _here(choices, EditedWeights(edits), places, classes), layer, part, state[:, wide], sublayer)
            assert gap(other, first[:, wide]) < 1e-4
    numbered = torch.arange(SMALL.state_width)[None]
    assert sublayers.to_streams(SMALL, choices, numbered)[0, 2, :3].tolist() == [2, 6, 10]
    assert sublayers.to_streams(SMALL, FIRST, numbered)[0, 2, :2].tolist() == [2 * SMALL.width, 2 * SMALL.width + 1]


@pytest.mark.parametrize("gate_input", open_choices()["gate_input"].options)
def test_the_attention_gate_reads_the_row_that_its_rule_names(
    gate_input: str, rich: Clip, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-ATT-1, O23."""
    read, norms, straight = [], [], sublayers.Pass.linear
    monkeypatch.setattr(sublayers.Pass, "linear", lambda here, layer, name, rows: (
        (read if "linear_g" in name else norms).append(rows), straight(here, layer, name, rows))[1])
    rows = seeded(6, len(rich.features), SMALL.width).to(torch.bfloat16)
    here = _here(Choices(gate_input=gate_input), RandomWeights(SMALL, 1), rich.rows.places, rich.rows.classes)
    sublayers.attention(here, 0, rows)
    assert torch.equal(read[0], norms[0] if gate_input == "after the norm" else rows)
    assert not torch.equal(norms[0], rows)


def test_rows_may_stand_in_any_order(rich: Clip, monkeypatch: pytest.MonkeyPatch) -> None:
    """S-SEQ-1, S-SEQ-2 and S-CHECK-2: places, classes and times move with their rows, and so does the output."""
    order = torch.randperm(len(rich.features), generator=torch.Generator().manual_seed(3))
    moved = Clip(type(rich.rows)(*(part[order] for part in rich.rows)), rich.features[order], rich.text, rich.times[order])
    assert gap(run_fine(monkeypatch, moved), run_fine(monkeypatch, rich)[order]) < 1e-4


@pytest.mark.parametrize("axis", range(4))
def test_places_count_only_as_distances(axis: int, rich: Clip, monkeypatch: pytest.MonkeyPatch) -> None:
    """S-CHECK-2, and the trap of S-ROPE-6: moving the picture rows alone is no such shift."""
    def shifted(which: torch.Tensor) -> torch.Tensor:
        places = rich.rows.places.clone()
        places[which, axis] += 3.0
        return run_fine(monkeypatch, rich._replace(rows=rich.rows._replace(places=places)))

    still = run_fine(monkeypatch, rich)
    assert gap(shifted(torch.ones_like(rich.rows.kinds, dtype=torch.bool)), still) < 1e-3
    assert gap(shifted(rich.rows.kinds == 0), still) > 1e-2


def test_text_and_reference_rows_have_no_output(rich: Clip) -> None:
    """S-OUT-2 and S-CHECK-2: after the last layer their state may hold any number."""
    state = seeded(7, len(rich.features), SMALL.state_width)
    silent = rich.rows.heads == 2
    assert int(silent.sum()) == RICH.text + sum(each.slices * each.height * each.width + each.sound for each in REFERENCES)
    first = network.velocity(SMALL, RandomWeights(SMALL, 1), rich.rows, state, FIRST)
    state[silent] = float("inf")
    assert torch.equal(network.velocity(SMALL, RandomWeights(SMALL, 1), rich.rows, state, FIRST), first)
    assert not first[silent].any() and first[~silent].any(dim=1).all()
    assert not first[rich.rows.heads == 0, SMALL.picture_channels :].any()


def test_the_output_norm_can_be_left_out(rich: Clip) -> None:
    """S-OUT-1, O12: with it the size of a row does not matter, without it the output grows with the row."""
    state = seeded(8, len(rich.features), SMALL.state_width)
    for option, factor in (("present", 1.0), ("absent", 8.0)):
        once, grown = (network.velocity(SMALL, RandomWeights(SMALL, 1), rich.rows, size * state, Choices(output_norm=option))
                       for size in (1, 8))
        assert gap(grown, factor * once) < 1e-5


def test_the_types_of_the_state_and_the_result(rich: Clip, monkeypatch: pytest.MonkeyPatch) -> None:
    """S-TYPE-1 and chapter 3, step 4: BF16 between the sublayers, FP32 at the end."""
    seen, straight = [], network.connect
    monkeypatch.setattr(network, "connect", lambda *given: (seen.append((given[1:3], given[3].dtype)), straight(*given))[1])
    assert run(rich).dtype == torch.float32
    assert seen == [((layer, part), torch.bfloat16) for layer in range(4) for part in ("mhc_attn", "mhc_mlp")]


OTHERS = {
    "stream_layout": "channel by channel", "expert_layout": "even rows up", "router_rows": "expert by expert",
    "query_groups": "every eighth", "axes": "three", "coefficient_type": "BF16", "class_order": "text sound picture",
}


@pytest.fixture(scope="module")
def ranks(tmp_path_factory: pytest.TempPathFactory) -> dict[int, list[list[dict]]]:
    """The long clip on 1, 2 and 4 processes, in even and uneven shares, for two sets of choices."""
    base = tmp_path_factory.mktemp("magi2")
    shares = {
        1: [([641], [16])],
        2: [([384, 257], [8, 8]), ([128, 513], [14, 2])],
        4: [([128, 128, 256, 129], [4, 4, 4, 4]), ([256, 0, 128, 257], [2, 10, 0, 4])],
    }
    return {
        world: run_ranks(Path(base / str(world)), world, [
            {"kind": "magi2", "rows": rows, "heads": heads, "choices": choices}
            for choices in ({}, OTHERS) for rows, heads in cuts])
        for world, cuts in shares.items()}


def test_every_split_gives_equal_bytes(ranks: dict[int, list[list[dict]]]) -> None:
    """Rule 2 of DESIGN 12.2 for the whole forward pass: 1, 2 and 4 processes, and shares of any size."""
    first, other = (job["sha256"] for job in ranks[1][0])
    assert first != other
    for world in (2, 4):
        for rank in ranks[world]:
            assert [job["sha256"] for job in rank] == [first, first, other, other]
        for job in range(4):
            assert sum(rank[job]["routed_rows"] for rank in ranks[world]) == 641 * 16 * 8 * 2  # heads, chosen, layers


def test_one_process_gives_the_bytes_of_the_ranks(ranks: dict[int, list[list[dict]]]) -> None:
    from hashlib import sha256

    assert len(make_clip(LONG).features) == 641
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        assert sha256(run(make_clip(LONG)).contiguous().numpy().tobytes()).hexdigest() == ranks[1][0][0]["sha256"]
    finally:
        torch.set_num_threads(threads)
