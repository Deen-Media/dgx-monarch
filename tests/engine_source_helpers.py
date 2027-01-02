"""A small published 4-bit set with numbers that a whole clip can run on, and plans that stream it."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from dgx_monarch.engine.api import Basis, MachinePlan, RunPlan
from dgx_monarch.engine.maths.plain import plain_maths
from dgx_monarch.engine.models.magi2 import Magi2Clip, Magi2Sheet, tensor_table
from dgx_monarch.engine.models.magi2.planning import planner_sheet
from dgx_monarch.engine.models.magi2.small import RandomWeights
from dgx_monarch.engine.models.magi2.source import StreamedBanks
from dgx_monarch.engine.planner import MachineFacts, make_plan
from dgx_monarch.engine.planner.reading import read_order
from engine_magi2_clip_helpers import BARE, small_inputs
from test_engine_magi2_published import Files, Raw, marker, write

# Every matrix has whole tiles of 128 x 64, and 20 experts need two rounds of unpacking. Layers 1 to 3 have experts.
SHEET = Magi2Sheet(
    layers=4, dense_layers=(0,), width=128, picture_channels=10, sound_channels=14, text_channels=20,
    query_heads=16, key_heads=2, head_width=32, turned_pairs=12, dense_hidden=64, expert_heads=16,
    experts=20, expert_width=128, expert_hidden=64, shared_hidden=64, class_hidden=64)
IN_PAIRS = replace(SHEET, piece_heads=2)  # the same network, in which a part of a plan is two heads
TABLE = tensor_table(SHEET)
LAYERS = (1, 2, 3)
JOB = replace(BARE, text_rows=150)  # 186 rows: two blocks, so that two ranks can share them out
ROWS = 186


def packed(name: str) -> dict[str, Raw]:
    """One matrix or bank in 4 bits. The marker comes first and has an odd length, so the codes start at an odd place."""
    generator = torch.Generator().manual_seed(len(name) + sum(name.encode()))
    *bank, outputs, inputs = TABLE[name].shape
    base = name.removesuffix(".weight")

    def noise(low: int, high: int, *shape: int) -> torch.Tensor:
        return torch.randint(low, high, shape, generator=generator, dtype=torch.uint8)

    return {f"{base}.weight_scale_2": Raw("F32", (torch.rand(bank, generator=generator) + 0.5) * inputs**-0.5 / 4),
            f"{base}.weight_scale": Raw("F8_E4M3", noise(0x30, 0x40, *bank, outputs, inputs // 16)),  # 0.5 to 1.9
            f"{base}.comfy_quant": marker(format="nvfp4", **({"num_experts": bank[0]} if bank else {})),
            f"{base}.weight": Raw("U8", noise(0, 256, *bank, outputs, inputs // 2))}


def make_files() -> Files:
    """The adapters in one file, and a file for each layer."""
    plain = RandomWeights(SHEET, 1)
    files: Files = {name: {} for name in ("adapters", *(f"layer-{layer}" for layer in range(SHEET.layers)))}
    for name, facts in TABLE.items():
        file = files["adapters" if "adapter" in name else f"layer-{name.split('.')[2]}"]
        file |= {name: Raw("F32", plain[name].reshape(facts.shape))} if facts.stored == "FP32" else packed(name)
    return files


def save(folder: Path, files: Files) -> Path:
    """Write the set. The header text grows with each layer, so every file has other starts within a block."""
    folder.mkdir(exist_ok=True)
    for number, (name, tensors) in enumerate(files.items()):
        write(folder / f"{name}.safetensors", tensors, format="pt", note="n" * number)
    return folder


def plan_for(first: int = 0, heads: int = 16, each: int | None = 8, kept: tuple[int, ...] = (), slots: int = 3,
             layers: tuple[int, ...] = LAYERS) -> MachinePlan:
    """What one machine reads, with some layers that stay. Written by hand for ``SHEET``, where a part is one head."""
    streamed = tuple(layer for layer in layers if layer not in kept)
    reads = read_order(streamed, 1, slots, -(-heads // (each or heads))) if slots else ()
    return MachinePlan("m", 0, 128, first, heads, 10**12, (), kept, streamed, 1000 * heads, slots, reads, (), (), each)


def fills_of(plan: MachinePlan) -> list[range]:
    """The heads of each fill of a layer, as ``RowWork.fills`` names them."""
    each, end = plan.parts_per_read or plan.parts, plan.first_part + plan.parts
    return [range(first, min(first + each, end)) for first in range(plan.first_part, end, each)]


def made_plan(world: int, tight: bool) -> RunPlan:
    """The planner's own plan for the clip in pairs of heads. The second machine has 2.5 times the speed of the first.

    With ``tight`` a machine lacks one byte to keep every layer, so some take turns in slots. One that reads a layer
    in a single fill keeps all three: the three slots of this level would take as much.
    """
    sheet, size = planner_sheet(JOB, IN_PAIRS)
    sheet = replace(sheet, rows_per_call=128)  # the usual calls are longer than this clip, and two machines share it

    def plan(limits: list[int]) -> RunPlan:
        machines = [MachineFacts(name, 2**40, limit, 0, Basis.ASSUMED, 1e9, pace)
                    for name, limit, pace in zip("ab", limits, (1.0, 2.5), strict=False)]
        made = make_plan(machines, sheet, "nvfp4", size)
        assert isinstance(made, RunPlan), made
        return made

    roomy = plan([2**40] * world)
    return plan([row.total_bytes - (row.reads_per_layer > 1) for row in roomy.machines]) if tight else roomy


def clip_on(weights: Any, sheet: Magi2Sheet = SHEET) -> Magi2Clip:
    """A whole small clip of three steps on these weights."""
    return Magi2Clip(JOB, small_inputs(JOB), weights, plain_maths, sheet)


def streamed_clip(folder: str, first: int, heads: int, steps: int, each: int, kept: list[int]) -> Magi2Clip:
    """The same clip on the streamed banks of one machine, with its reading begun. The process ends with it."""
    plan = plan_for(first, heads, each, tuple(kept), slots=2)
    source = StreamedBanks(folder, SHEET, "cpu", plan)
    source.start(steps)
    return clip_on(source)


def planned_clip(folder: str, rank: int, world: int, tight: bool) -> Magi2Clip:
    """The same as the planner's own plan gives it to one of several machines, in pairs of heads."""
    source = StreamedBanks(folder, IN_PAIRS, "cpu", made_plan(world, tight).machines[rank])
    source.start(JOB.steps)
    return clip_on(source, IN_PAIRS)
