"""MAGI-2's sheet, its table of tensors and its table of open choices, without running anything."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path

import pytest

from dgx_monarch.engine.models.magi2 import Magi2Sheet, tensor_table
from dgx_monarch.engine.models.magi2.choices import AROUND_FIRST, FIRST, Around, Choices, open_choices
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights

SRC = Path(__file__).resolve().parents[1] / "src"
TABLE = tensor_table(Magi2Sheet())
BANKS = {"mlp.moe_mlp.W_gate_up", "mlp.moe_mlp.W_down"}

# Chapter 26 of the specification, written out: name, shape in layers 0, 1, 38 and 39, shape in layers 2 to 37, type.
EVERY = """
mhc_attn.proj.weight 72,24576 24,24576 FP32
mhc_attn.bias 24 24 FP32
mhc_mlp.proj.weight 72,24576 24,24576 FP32
mhc_mlp.bias 24 24 FP32
attention.pre_norm.weight 18432 6144 FP32
attention.linear_qkv.weight 30720,6144 10240,6144 BF16
attention.q_norm.weight 384 128 FP32
attention.k_norm.weight 384 128 FP32
attention.sinks 64 64 FP32
attention.linear_g.weight 192,6144 64,6144 FP32
attention.linear_proj.weight 18432,8192 6144,8192 BF16
mlp.pre_norm.weight 18432 18432 FP32
mlp.gate_up_proj.weight 98304,6144 - BF16
mlp.down_proj.weight 18432,16384 - BF16
mlp.split_linear.weight - 8192,6144 BF16
mlp.moe_mlp.router.weight - 4096,512 FP32
mlp.moe_mlp.router.expert_bias - 4096 FP32
mlp.moe_mlp.W_gate_up - 4096,4096,512 BF16
mlp.moe_mlp.W_down - 4096,512,2048 BF16
mlp.merge_linear.weight - 6144,8192 BF16
mlp.shared_gate_up_proj.weight - 4096,6144 BF16
mlp.shared_down_proj.weight - 6144,2048 BF16
mlp.modality_gate_up_proj.weight - 12288,6144 BF16
mlp.modality_down_proj.weight - 18432,2048 BF16
"""
ADAPTERS = """
pre_adapter.video_embedder.weight 24576,48
pre_adapter.video_embedder.bias 24576
pre_adapter.audio_embedder.weight 24576,64
pre_adapter.audio_embedder.bias 24576
pre_adapter.text_embedder.weight 24576,5120
pre_adapter.text_embedder.bias 24576
post_adapter.final_linear_video.weight 48,24576
post_adapter.final_linear_audio.weight 64,24576
"""


def _shape(text: str) -> tuple[int, ...]:
    return tuple(int(size) for size in text.split(","))


def test_every_name_shape_and_type_is_that_of_the_specification() -> None:
    """Chapter 26.1 to 26.4, S-CHECK-1, and the shapes of S-IN-1, S-NORM-3, S-LIN-1, S-LIN-2 and S-OUT-2."""
    wanted = {name: (_shape(shape), "FP32") for name, shape in (line.split() for line in ADAPTERS.split("\n") if line)}
    for name, dense, routed, stored in (line.split() for line in EVERY.split("\n") if line):
        for layer in range(40):
            shape = dense if layer in (0, 1, 38, 39) else routed
            if shape != "-":
                wanted[f"block.layers.{layer}.{name}"] = (_shape(shape), stored)
    assert {name: (facts.shape, facts.stored) for name, facts in TABLE.items()} == wanted


def test_the_counts_and_totals_are_those_of_the_index() -> None:
    """S-LAYER-1 and S-CHECK-1."""
    assert len(TABLE) == 856 == 8 + 4 * 14 + 36 * 22
    assert sum(facts.count for facts in TABLE.values()) == 482_259_460_480
    assert sum(facts.bytes for facts in TABLE.values()) == 965_086_119_424
    for layers, count, size, tensors in (((0, 1, 38, 39), 1_250_464_624, 2_510_441_920, 14),
                                         (range(2, 38), 13_253_505_392, 26_514_408_896, 22)):
        for layer in layers:
            rows = [facts for name, facts in TABLE.items() if name.startswith(f"block.layers.{layer}.")]
            assert (len(rows), sum(each.count for each in rows), sum(each.bytes for each in rows)) == (tensors, count, size)
    rows = [facts for facts in TABLE.values() if facts.part == "adapter"]
    assert (len(rows), sum(each.count for each in rows), sum(each.bytes for each in rows)) == (8, 131_407_872, 525_631_488)


def test_the_parts_and_class_blocks() -> None:
    """Chapter 26, column q: 72 banks and 304 other matrices can be quantized. S-LIN-1 and S-NORM-3 for the blocks."""
    banks = {name for name, facts in TABLE.items() if facts.part == "bank"}
    assert banks == {f"block.layers.{layer}.{name}" for layer in range(2, 38) for name in BANKS} and len(banks) == 72
    assert sum(facts.stored == "BF16" and facts.part == "layer" for facts in TABLE.values()) == 304
    blocks = {name for name, facts in TABLE.items() if facts.blocks == 3}
    assert {name for name in blocks if ".20." in name} == {
        f"block.layers.20.mlp.{name}.weight" for name in ("pre_norm", "modality_gate_up_proj", "modality_down_proj")}
    assert {name for name in TABLE if name.startswith("block.layers.1.")} - blocks == {
        f"block.layers.1.{name}" for name in ("mhc_attn.bias", "mhc_mlp.bias", "attention.sinks")}
    assert all(facts.role and re.fullmatch(r"S-[A-Z]+-\d+", facts.rule) for facts in TABLE.values())


def test_the_small_copy_has_the_same_structure() -> None:
    """The same names per kind of layer, types, parts, class blocks and roles; only sizes differ."""
    small, real = tensor_table(SMALL), Magi2Sheet()
    for here, there in ((0, 0), (1, 2), (3, 39)):
        rows = [{name.split(".", 3)[3]: replace(facts, shape=(0,) * len(facts.shape)) for name, facts in table.items()
                 if name.startswith(f"block.layers.{layer}.")} for table, layer in ((small, here), (TABLE, there))]
        assert rows[0] == rows[1]
    for name in ("classes", "streams", "expert_heads", "chosen", "expert_factor", "limit", "slope", "shift",
                 "mixing_rounds", "time_channels"):
        assert getattr(SMALL, name) == getattr(real, name)
    assert SMALL.query_heads // SMALL.key_heads == real.query_heads // real.key_heads == 8


def test_the_numbers_of_the_formulas() -> None:
    """S-LAYER-1, S-ACT-1, S-HC-2, S-HC-4, S-ROUTE-2, S-ROUTE-3, S-NORM-1, S-TIME-3 and S-ROPE-1, 7 and 8."""
    sheet = Magi2Sheet()
    assert (sheet.layers, sheet.dense_layers, sheet.chosen, sheet.expert_factor) == (40, (0, 1, 38, 39), 8, 5.16)
    assert (sheet.limit, sheet.slope, sheet.shift, sheet.write_gain) == (7.0, 1.702, 1.0, 2.0)
    assert (sheet.mixing_rounds, sheet.share_floor, sheet.time_channels, sheet.turned_pairs) == (20, 1e-12, 64, 48)
    assert (FIRST.norm_small, FIRST.mixing_small, FIRST.mixing_first) == (1e-6, 1e-12, "columns")
    assert (sheet.ticks_per_second, sheet.samples_per_sound_row, sheet.sound_samples_per_second) == (5, 1024, 44100)


def test_the_random_weights_fill_the_table() -> None:
    table, weights = tensor_table(SMALL), RandomWeights(SMALL, 1)
    for name, facts in table.items():
        if facts.part != "bank":
            assert tuple(weights[name].shape) == facts.asked
            assert str(weights[name].dtype) == {"BF16": "torch.bfloat16", "FP32": "torch.float32"}[facts.stored]
        else:
            with pytest.raises(KeyError, match="some heads"):
                weights[name]
    shapes = {name.removeprefix("block.layers.1."): facts.asked for name, facts in table.items() if ".layers.1." in name}
    assert weights["block.layers.0.attention.linear_qkv.weight"].shape[0] == 3 and shapes["mlp.split_linear.weight"][0] == 1
    assert weights["block.layers.0.attention.pre_norm.weight"].shape == (3, SMALL.width)
    for name in ("attention.sinks", "mhc_attn.bias", "mlp.moe_mlp.router.weight", "mlp.moe_mlp.router.expert_bias"):
        assert shapes[name] == table[f"block.layers.1.{name}"].shape
    both, down = weights.fused_expert_head(1, 3)
    assert (tuple(both.shape), tuple(down.shape)) == ((12, 32, 12), (12, 12, 16))


def test_a_sheet_that_does_not_fit_together_is_refused() -> None:
    for change, words in (({"key_heads": 7}, "do not group"), ({"turned_pairs": 66}, "need more than"),
                          ({"turned_pairs": 42}, "over 4 axes"), ({"time_channels": 63}, "time channels"),
                          ({"chosen": 257}, "cannot choose"), ({"dense_layers": (40,)}, "beyond"),
                          ({"piece_heads": 3}, "16 expert heads do not divide"), ({"piece_heads": 0}, "into pieces of 0")):
        with pytest.raises(ValueError, match=words):
            Magi2Sheet(**change)


# Chapter 28: the number of variants besides the first candidate, for each line that touches the network.
OTHERS = {
    "O3": 1, "O6": 1, "O7": 1, "O12": 1, "O13": 1, "O17": 1, "O18": 23, "O19": 11, "O20": 3, "O21": 1, "O23": 1,
    "O24": 1, "O25": 2, "O26": 7, "O27": 4, "O28": 4, "O29": 3, "O30": 1, "O37": 1, "O40": 1, "O42": 1, "O43": 1,
    "O56": 1, "O60": 2,  # O60: the third form, a softmax and then the rounds, came from the first step on real clips
}
# Lines that are made of several choices: how many fields, and how many combinations of each.
SEVERAL = {"O11": (2, 2**2), "O14": (4, 16), "O41": (5, 32), "O55": (3, 18)}
# Proven by the weights, so each is one rule in the code and no choice. Of O17 only the pairing is proven.
PROVEN = {"O1", "O2", "O4", "O5", "O8", "O9", "O10", "O15", "O16"}


def test_the_table_of_choices_is_chapter_28() -> None:
    table = open_choices()
    lines = Counter(choice.line for choice in table.values())
    assert set(lines) == set(OTHERS) | set(SEVERAL) and not set(lines) & PROVEN
    for line, count in lines.items():
        options = [len(choice.options) for choice in table.values() if choice.line == line]
        combinations = 1
        for each in options:
            combinations *= each
        assert (count, combinations) == SEVERAL.get(line, (1, OTHERS.get(line, 0) + 1)), line
    assert all(len(set(choice.options)) == len(choice.options) for choice in table.values())


def test_the_default_is_the_first_candidate_of_every_line() -> None:
    table = open_choices()
    assert FIRST == Choices()
    assert {each.name: getattr(FIRST, each.name) for each in fields(Choices)} == {
        name: choice.options[0] for name, choice in table.items()}
    assert table["axis_order"].options[:2] == ("word time height width", "word time width height")  # S-ROPE-3
    with pytest.raises(ValueError, match="the options are"):
        Choices(velocity="up")


def test_every_option_has_a_text_form_that_reads_back() -> None:
    for table, first in ((Choices, FIRST), (Around, AROUND_FIRST)):
        assert first.text() == "" and table.read("") == table.read(" ") == first
        whole = first.text(whole=True)
        assert whole.startswith(",".join(f"{name}={row.options[0]}" for name, row in open_choices(table).items()))
        assert table.read(whole) == first
        for name, row in open_choices(table).items():
            for option in row.options[1:]:
                other = replace(first, **{name: option})
                assert other.text() == f"{name}={option}"
                assert table.read(other.text()) == table.read(other.text(whole=True)) == other
    given = "turn=backward, norm_small=0.00001,sound_time=middle, over the asked length,time_scale=1"
    wanted = Choices(norm_small=1e-5, time_scale=1.0, turn="backward", sound_time="middle, over the asked length")
    assert Choices.read(given) == wanted
    assert wanted.text() == "norm_small=1e-05,time_scale=1.0,turn=backward,sound_time=middle, over the asked length"


@pytest.mark.parametrize("text", [
    "turn", "turn=", "turn=up", "turn=forward,backward", "turn=forward,turn=forward", "axes=four", "norm_small=small",
    "norm_small=nan", "turn=forward,", "=forward"])
def test_a_text_that_names_no_open_choice_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match=r"the options are|names no open choice"):
        Choices.read(text)


def test_only_the_model_folder_knows_the_choices() -> None:
    """They are no setting: nothing outside the folder names the table."""
    package = SRC / "dgx_monarch"
    folder = package / "engine" / "models" / "magi2"
    found = [path for path in package.rglob("*.py")
             if folder not in path.parents and "magi2.choices" in path.read_text(encoding="utf-8")]
    assert not found
    assert "never a\nsetting" in (folder / "choices.py").read_text(encoding="utf-8")


def test_the_sheet_and_both_tables_load_no_torch() -> None:
    code = ("import sys\n"
            "from dgx_monarch.engine.models.magi2 import Magi2Sheet, choices, tensor_table\n"
            "tensor_table(Magi2Sheet()), choices.open_choices()\n"
            "sys.exit('torch' in sys.modules)\n")
    done = subprocess.run([sys.executable, "-c", code], env=os.environ | {"PYTHONPATH": str(SRC)}, check=False)
    assert done.returncode == 0
