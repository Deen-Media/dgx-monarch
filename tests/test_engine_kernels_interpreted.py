"""The engine's Triton kernels, run line by line on the CPU by Triton's own interpreter.

This is the kernels' real code against the plain twins: indices, tile tables,
masks, unpacking, turning and the sums. It shows nothing about speed, and the
tensor cores' rounding order is not the interpreter's.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

pytest.importorskip("triton")

from benchmark.engine import (
    a09_repeats,
    expert_layer,
    expert_runs,
    guard,
    kernel_bench,
    kernel_stress,
)
from benchmark.engine import kernel_cases as cases

from dgx_monarch.engine.kernels import (
    experts_bf16,
    experts_int8,
    packing,
    plain,
    triton_parts,
    unpack,
)

BUILT = (triton_parts.parts, unpack._kernels, unpack._widen_kernel, experts_bf16.kernels, experts_int8.kernels)
# The interpreter is slow, so only the test of each form below runs the sizes that are measured.
LITTLE = replace(cases.EXPERTS, width=256, hidden=512)
SMALL = replace(LITTLE, experts_per_head=4, chosen=2, heads=2)
SMALLEST = replace(LITTLE, experts_per_head=2, chosen=1, heads=1)


@pytest.fixture(autouse=True)
def interpreted(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Build the kernels for the interpreter, and forget them afterwards."""
    import numpy as np
    import triton.language as tl
    from triton.language.extra import libdevice
    from triton.runtime import interpreter, jit

    original = interpreter.InterpreterBuilder.create_dot

    def create_dot(self: Any, a: Any, b: Any, d: Any, *rest: Any) -> Any:
        # Triton 3.9 keeps BF16 as 16-bit patterns and would multiply the patterns.
        if a.dtype.scalar == tl.bfloat16:
            first, second = (interpreter._convert_float(part.data, tl.bfloat16, tl.float32, None).view(np.float32)
                             for part in (a, b))
            return interpreter.TensorHandle(np.matmul(first, second) + d.data, d.dtype.scalar)
        return original(self, a, b, d, *rest)

    def rebuild(self: Any, tree: Any) -> Any:
        # Triton 3.9 rebuilds a kernel without the names it closes over; the real compiler does look them up.
        closed = {name: cell.cell_contents for name, cell in
                  zip(self.fn.__code__.co_freevars, self.fn.__closure__ or (), strict=True)}
        made: dict[str, Any] = dict(self.kwargs)
        names = {**vars(interpreter), **self.fn.__globals__, **closed}
        exec(compile(tree, self.filename, "exec", dont_inherit=True), names, made)  # noqa: S102 (our own kernels)
        return made[self.fn.__name__]

    def call_part(self: Any, *args: Any, **options: Any) -> Any:
        # Also for Triton's own parts, such as the sum of a tile: they were built before the switch below was set.
        part = interpreter.InterpretedFunction(self.fn).rewrite()
        scope = interpreter._patch_lang(part)
        try:
            return part(*args, **options)
        finally:
            scope.restore()

    cast = interpreter.InterpreterBuilder.cast_impl

    def round_to_nearest(self: Any, value: Any, to: Any) -> Any:
        # Triton 3.9 cuts the lower bits off here; the chip's instruction rounds to the nearest.
        # It also takes a whole number for the bits of a BF16.
        if to.scalar == tl.bfloat16 and value.dtype.scalar in (tl.float32, tl.int8):
            near = torch.from_numpy(np.array(value.data, dtype=np.float32)).to(torch.bfloat16)
            return interpreter.TensorHandle(near.view(torch.uint16).numpy(), to.scalar)
        return cast(self, value, to)

    def whole_number(value: Any) -> Any:  # the interpreter has no device library
        return tl.tensor(interpreter.TensorHandle(np.rint(value.handle.data), tl.float32), value.type)

    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setattr(interpreter.FunctionRewriter, "_compile_and_exec", rebuild)
    monkeypatch.setattr(interpreter.InterpretedFunction, "__call__", call_part)
    monkeypatch.setattr(jit.JITFunction, "__call__", call_part)
    monkeypatch.setattr(interpreter.InterpreterBuilder, "cast_impl", round_to_nearest)
    monkeypatch.setattr(interpreter.InterpreterBuilder, "create_dot", create_dot)
    monkeypatch.setattr(libdevice, "rint", whole_number)
    for build in BUILT:
        build.cache_clear()
    yield
    for build in BUILT:
        build.cache_clear()


def make_bench(tmp_path: Path) -> kernel_bench.Bench:
    args = kernel_bench.parser("a00", "A test.").parse_args(["--role", "worker", "--out", str(tmp_path)])
    return kernel_bench.Bench(guard.Run(args, args.role, args.out, tmp_path, tmp_path / "watch.jsonl"), device="cpu")


@pytest.mark.parametrize("form", ("bf16", "fp4-inside", "int8-inside", "w4a8-inside", "fast", "fast-turned",
                                  "fast-w4a8-inside"))
def test_each_form_gives_the_numbers_of_its_plain_twin(form: str, tmp_path: Path) -> None:
    """Experts with 0, 1, 127, 128, 129 and more rows, through sort, gather, both products and the sum."""
    bench = make_bench(tmp_path)
    tiles = expert_layer.LayerCase(form, 1, 1, "even", 0).tiles
    expert_runs.check_numbers(bench, form, *tiles, seed=3)
    assert bench.written == 1 and not bench.missed


def some_top_bits(blocks: torch.Tensor, seed: int) -> torch.Tensor:
    """The same block scales with the top bit set in about half of them. It means nothing."""
    top = torch.randint(0, 2, blocks.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.uint8)
    return blocks | (top << 7)


def run_layer(form: str, heads_per_piece: int) -> torch.Tensor:
    case = expert_layer.LayerCase(form, 24, heads_per_piece, "even", 5, shape=SMALL)
    return expert_layer.Layer(case, "cpu")().clone()


def test_4_bit_gives_the_same_bytes_unpacked_before_or_inside_and_in_any_piece() -> None:
    first = run_layer("fp4-pass", 1)
    assert torch.isfinite(first).all() and first.abs().sum() > 0
    assert kernel_bench.same_bytes(first, run_layer("fp4-inside", 1))
    assert kernel_bench.same_bytes(first, run_layer("fp4-inside", 2))


@pytest.mark.parametrize("family", ("w4a8", "fast-w4a8"))
def test_a_level_table_gives_the_same_bytes_in_a_pass_or_inside_and_in_any_piece(family: str) -> None:
    first = run_layer(f"{family}-pass", 1)
    assert torch.isfinite(first).all() and first.abs().sum() > 0
    for form, heads in ((f"{family}-inside", 1), (f"{family}-pass", 2), (f"{family}-inside", 2)):
        assert kernel_bench.same_bytes(first, run_layer(form, heads)), (form, heads)


@pytest.mark.parametrize("fast", (False, True), ids=("16-bit", "8-bit"))
def test_level_tables_at_the_edges_of_the_row_tiles(fast: bool) -> None:
    """Experts with 0, 1, 127, 128 and 129 rows in both heads, every code and every block scale, one piece or two."""
    counts = (0, 1, 127, 128, 129)
    shape, tokens = replace(LITTLE, experts_per_head=len(counts), chosen=1, heads=2), sum(counts)
    packed = cases.packed_heads("w4a8", shape, 2, 21, "cpu")
    assert packed.gate_up_blocks is not None and packed.down_blocks is not None
    for blocks in (packed.gate_up_blocks, packed.down_blocks):
        blocks.random_(0, 127, generator=torch.Generator().manual_seed(22))
    clean = packed.part(0, 2 * len(counts))
    clean.gate_up_blocks, clean.down_blocks = packed.gate_up_blocks.clone(), packed.down_blocks.clone()
    for number, blocks in enumerate((packed.gate_up_blocks, packed.down_blocks)):
        blocks.copy_(some_top_bits(blocks, 24 + number))
    for codes in (packed.gate_up, packed.down):
        assert all(packing.split_codes(codes[expert]).unique().numel() == 16 for expert in range(2 * len(counts)))
    choice = torch.stack([torch.arange(5).repeat_interleave(torch.tensor(counts)).roll(head) for head in range(2)])
    inputs = packing.turn(cases.expert_inputs(shape, 2, tokens, 23, "cpu") * 1e-3).to(torch.bfloat16)
    tiles = expert_layer.LayerCase("fast-w4a8-inside" if fast else "w4a8-inside", 1, 1, "even", 0).tiles

    def run(heads: int, separate: bool, source: cases.PackedHeads = packed) -> torch.Tensor:
        out = torch.empty(2, tokens, shape.width)
        for first in range(0, 2, heads):
            part = source.part(first * 5, heads * 5)
            if separate:
                part = cases.WideBuffers.allocate("w4a8", shape, heads * 5, "cpu").fill(part)
                assert part.kind == "int8"
            rows = slice(first, first + heads)
            given = inputs[rows], choice[rows, :, None], torch.ones(heads, tokens, 1)
            if fast:
                whole = experts_int8.Int8Buffers.allocate(shape, tokens, heads, 128, 256, "cpu")
                experts_int8.run_piece(*given, part.whole("regular"), whole, out[rows], *tiles, shape=shape,
                                       setting=cases.GATE)
            else:
                buffers = experts_bf16.PieceBuffers.allocate(shape, heads * tokens, 128, "cpu")
                experts_bf16.run_piece(*given, part.inside(), buffers, out[rows], *tiles, shape=shape,
                                       setting=cases.GATE)
        return out

    wanted = run(1, separate=True, source=clean)
    assert torch.isfinite(wanted).all() and wanted.abs().amin(dim=-1).count_nonzero() > tokens
    for heads, separate in ((1, True), (1, False), (2, True), (2, False)):
        assert kernel_bench.same_bytes(run(heads, separate), wanted), (heads, separate)


@pytest.mark.parametrize("form", ("bf16", "fp4-inside", "int8-inside", "w4a8-inside", "fast", "fast-turned",
                                  "fast-w4a8-inside"))
def test_the_last_row_tile_writes_nothing_behind_its_expert(form: str) -> None:
    """One expert of 130 rows. On the GPU the next expert's rows lie there, and its block may have written them already.

    With more than one expert the interpreter would hide the fault: it runs the blocks in order, so the right
    rows are written last.
    """
    rows, spare, mark = 130, 128, 7.0
    shape = replace(LITTLE, experts_per_head=1, chosen=1, heads=1)
    case = expert_layer.LayerCase(form, rows, 1, "even", 0, shape=shape)
    packed = cases.packed_heads(case.kind, shape, 1, 51, "cpu")
    given = cases.expert_inputs(shape, 1, rows, 52, "cpu"), torch.zeros(1, rows, 1, dtype=torch.int32), torch.ones(
        1, rows, 1)
    out = torch.empty(1, rows, shape.width)
    buffers: Any
    if case.fast:
        buffers = experts_int8.Int8Buffers.allocate(shape, rows, 1, spare, case.tiles[0].cols, "cpu")
        written = [buffers.middle, buffers.middle_scale, buffers.results]
    else:
        buffers = experts_bf16.PieceBuffers.allocate(shape, rows, spare, "cpu")
        written = [buffers.middle, buffers.results]
    for room in (buffers.gathered, *written):
        room.fill_(mark)
    if case.fast:
        experts_int8.run_piece(*given, packed.whole(case.sign_table), buffers, out, *case.tiles, shape=shape,
                               setting=cases.GATE)
    else:
        experts_bf16.run_piece(*given, packed.inside(), buffers, out, *case.tiles, shape=shape,
                               setting=cases.GATE)
    for room in written:
        assert room.shape[0] == rows + spare and (room[rows:] == mark).all()
        assert (room[:rows] != mark).any(dim=-1).all()


def test_a_turned_file_gives_close_numbers_turned_back_or_with_turned_inputs() -> None:
    assert plain.snr_db(run_layer("int8-inside", 1), run_layer("int8-pass", 1)) > 45


def _leave_out(patch: pytest.MonkeyPatch, stage: str) -> None:
    """Replace one stage by a function that queues nothing and returns what the caller needs."""
    def nothing(*args: Any, **options: Any) -> Any:
        return args[1] if stage in ("turn_back", "turn_inputs") else None

    if stage == "gather":
        patch.setattr(torch, "index_select", nothing)
    else:
        for module in (experts_bf16, experts_int8, unpack):
            if hasattr(module, stage):
                patch.setattr(module, stage, nothing)


STAGES = {
    "bf16": ("gather", "run_gate_up", "run_down", "run_add_up"),
    "fp4-pass": ("widen",),
    "int8-pass": ("turn_back",),
    "int8-inside": ("turn_inputs",),
    "fast": ("run_to_int8", "gather", "run_gate_up", "run_down", "run_add_up"),
    "fast-from-fp4": ("round_fp4",),
    "w4a8-pass": ("widen",),
    "w4a8-inside": ("turn_inputs",),
    "fast-w4a8-pass": ("widen",),
}


@pytest.mark.parametrize("form", STAGES)
def test_a_stage_that_is_left_out_never_looks_like_a_repeat(form: str, tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    chosen = kernel_stress.layer_subject(expert_layer.LayerCase(form, 6, 1, "even", 5, shape=SMALLEST), "cpu")
    first = a09_repeats.first_run(bench, chosen, 0)
    wrong, samples = a09_repeats.repeat(bench, chosen, first, 2, 0)
    assert wrong == [] and len(samples) == 2
    for stage in STAGES[form]:
        with pytest.MonkeyPatch.context() as patch:
            _leave_out(patch, stage)
            assert a09_repeats.repeat(bench, chosen, first, 1, 0)[0] == [0], stage
            # A stage that never ran, not even the first time, shows because the pattern changes.
            never = a09_repeats.first_run(bench, chosen, 0)
            assert a09_repeats.repeat(bench, chosen, never, 1, 0)[0] == [0], f"{stage}, always"


def test_the_separate_passes_equal_their_plain_versions() -> None:
    shape = replace(LITTLE, experts_per_head=1, heads=1)
    gate_up, down = cases.dense_experts(shape, 1, 7, "cpu")
    for dense in (gate_up, down):
        for table in ("regular", "sylvester"):
            whole, scale = packing.turned_int8(dense, table)
            wanted, wanted_scale = packing.turn_back(whole, scale, table)
            wide = torch.empty_like(wanted)
            assert torch.equal(unpack.turn_back(whole, scale, wide, table), wanted_scale)
            assert kernel_bench.same_bytes(wide, wanted)
            other = "sylvester" if table == "regular" else "regular"
            unpack.turn_back(whole, scale, wide, other)
            assert plain.snr_db(wide, wanted) < 3
        codes, blocks = cases.pack_fp4(dense)
        exact = packing.widen_fp4(codes, blocks)
        blocks = some_top_bits(blocks, 9)
        assert kernel_bench.same_bytes(unpack.widen(codes, blocks, torch.empty_like(exact)), exact)
        rounded, row_scale = torch.empty_like(whole), torch.empty_like(scale)
        unpack.round_fp4(codes, blocks, rounded, row_scale)
        plain_rounded, plain_scale = packing.to_int8_rows(exact)
        assert torch.equal(rounded, plain_rounded) and torch.equal(row_scale, plain_scale)


def test_the_level_pass_equals_its_plain_version_for_every_code_and_scale() -> None:
    """Rows of 16 codes under each of the 127 scales, and two tables that change inside one matrix."""
    source = torch.Generator().manual_seed(31)
    codes = torch.randint(0, 16, (1, 1024, 2048), generator=source, dtype=torch.uint8)
    codes[..., :16] = torch.arange(16)
    packed = packing.join_codes(codes)
    blocks = torch.randint(0, 127, (1, 1024, 128), generator=source, dtype=torch.uint8)
    blocks[0, :, 0] = torch.arange(1024) % 127
    levels = torch.randn(2, 16, generator=source) * 3
    levels[0, :4] = torch.tensor([0.5, 1.5, -2.5, 1000.0])  # ties and the limit
    wanted = packing.whole_from_levels(packed, blocks, levels)
    blocks = some_top_bits(blocks, 32)
    for given in (packed, packed.view(torch.int8)):
        assert torch.equal(unpack.widen(given, blocks, torch.empty_like(wanted), levels), wanted)
    with pytest.raises(ValueError, match="cannot be written"):
        unpack.widen(packed, blocks, wanted.to(torch.bfloat16), levels)
    with pytest.raises(ValueError, match="share"):
        unpack.widen(packed, blocks, wanted, torch.zeros(3, 16))


@pytest.mark.parametrize(("module", "form"), ((experts_bf16, "int8-inside"), (experts_int8, "fast-turned")))
def test_the_kernels_need_the_table_the_weights_were_turned_with(module: Any, form: str) -> None:
    """Weights and inputs turned with one table, the middle result with the kernel's: only its own fits."""
    shape = replace(LITTLE, experts_per_head=1, chosen=1, heads=1)
    gate_up, down = cases.dense_experts(shape, 1, 41, "cpu")
    rows = cases.expert_inputs(shape, 1, 40, 42, "cpu")
    truth = plain.expert_plain(rows[0], gate_up[0], down[0], cases.GATE)
    tiles = expert_layer.LayerCase(form, 1, 1, "even", 0).tiles
    for table in ("regular", "sylvester"):
        (gate, gate_scale), (low, low_scale) = packing.turned_int8(gate_up, table), packing.turned_int8(down, table)
        fed = unpack.turn_inputs(rows, torch.empty_like(rows), table)
        for undone in ("regular", "sylvester"):
            out = torch.empty(1, 40, shape.width)
            given = fed, torch.zeros(1, 40, 1, dtype=torch.int32), torch.ones(1, 40, 1)
            if module is experts_int8:
                module.run_piece(*given, module.Int8Weights(gate, gate_scale, low, low_scale, undone),
                                 module.Int8Buffers.allocate(shape, 40, 1, 128, 256, "cpu"), out, *tiles, shape=shape,
                                 setting=cases.GATE)
            else:
                module.run_piece(*given, module.Weights("int8", gate, gate_scale, low, low_scale, turn=undone),
                                 module.PieceBuffers.allocate(shape, 40, 128, "cpu"), out, *tiles, shape=shape,
                                 setting=cases.GATE)
            decibel = plain.snr_db(out[0], truth)
            assert decibel > 25 if undone == table else decibel < 3, (table, undone)
    with pytest.raises(ValueError, match="no sign table"):
        unpack.turn_inputs(rows, torch.empty_like(rows), "none")


def test_turned_inputs_leave_the_rows_behind_the_end_alone() -> None:
    values = torch.randn(37, 512, generator=torch.Generator().manual_seed(8)).to(torch.bfloat16)
    room = torch.full((48, 512), 7.0, dtype=torch.bfloat16)
    unpack.turn_inputs(values, room)
    assert plain.snr_db(room[:37], packing.turn(values)) > 50
    assert (room[37:] == 7).all()
