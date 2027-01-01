"""The engine's Triton kernels, run line by line on the CPU by Triton's own interpreter.

This is the kernels' real code against the plain twins: indices, tile tables,
masks, unpacking, turning and the sums. It shows nothing about speed, and the
tensor cores' rounding order is not the interpreter's.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from benchmark.engine import (  # noqa: E402
    a09_repeats,
    expert_layer,
    expert_runs,
    guard,
    kernel_bench,
    kernel_stress,
)
from benchmark.engine import kernel_cases as cases  # noqa: E402

from dgx_monarch.engine.kernels import (  # noqa: E402
    experts_bf16,
    experts_int8,
    packing,
    plain,
    triton_parts,
    unpack,
)
from dgx_monarch.engine.kernels.expert_layout import ExpertShape  # noqa: E402

BUILT = (triton_parts.parts, unpack._kernels, experts_bf16.kernels, experts_int8.kernels)
SMALL = ExpertShape(experts_per_head=4, chosen=2, heads=2)
SMALLEST = ExpertShape(experts_per_head=2, chosen=1, heads=1)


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


@pytest.mark.parametrize("form", ("bf16", "fp4-inside", "int8-inside", "fast", "fast-turned"))
def test_each_form_gives_the_numbers_of_its_plain_twin(form: str, tmp_path: Path) -> None:
    """Experts with 0, 1, 127, 128, 129 and more rows, through sort, gather, both products and the sum."""
    bench = make_bench(tmp_path)
    tiles = expert_layer.LayerCase(form, 1, 1, "even", 0).tiles
    expert_runs.check_numbers(bench, form, *tiles, seed=3)
    assert bench.written == 1 and not bench.missed


def run_layer(form: str, heads_per_piece: int) -> torch.Tensor:
    case = expert_layer.LayerCase(form, 24, heads_per_piece, "even", 5, shape=SMALL)
    return expert_layer.Layer(case, "cpu")().clone()


def test_4_bit_gives_the_same_bytes_unpacked_before_or_inside_and_in_any_piece() -> None:
    first = run_layer("fp4-pass", 1)
    assert torch.isfinite(first).all() and first.abs().sum() > 0
    assert kernel_bench.same_bytes(first, run_layer("fp4-inside", 1))
    assert kernel_bench.same_bytes(first, run_layer("fp4-inside", 2))


def test_a_turned_file_gives_close_numbers_turned_back_or_with_turned_inputs() -> None:
    assert plain.snr_db(run_layer("int8-inside", 1), run_layer("int8-pass", 1)) > 45


def _leave_out(patch: pytest.MonkeyPatch, stage: str) -> None:
    """Replace one stage by a function that queues nothing and returns what the caller needs."""
    def nothing(*args: Any, **options: Any) -> Any:
        return {"turn_back": args[1] if len(args) > 1 else None, "turn_inputs": args[-1]}.get(stage)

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
    shape = ExpertShape(experts_per_head=1, heads=1)
    gate_up, down = cases.dense_experts(shape, 1, 7, "cpu")
    for dense in (gate_up, down):
        whole, scale = packing.turned_int8(dense)
        wanted, wanted_scale = packing.turn_back(whole, scale)
        wide = torch.empty_like(wanted)
        assert torch.equal(unpack.turn_back(whole, scale, wide), wanted_scale)
        assert kernel_bench.same_bytes(wide, wanted)
        codes, blocks = cases.pack_fp4(dense)
        exact = packing.widen_fp4(codes, blocks)
        assert kernel_bench.same_bytes(unpack.widen(codes, blocks, torch.empty_like(exact)), exact)
        rounded, row_scale = torch.empty_like(whole), torch.empty_like(scale)
        unpack.round_fp4(codes, blocks, rounded, row_scale)
        plain_rounded, plain_scale = packing.to_int8_rows(exact)
        assert torch.equal(rounded, plain_rounded) and torch.equal(row_scale, plain_scale)


def test_turned_inputs_leave_the_rows_behind_the_end_alone() -> None:
    values = torch.randn(37, 512, generator=torch.Generator().manual_seed(8)).to(torch.bfloat16)
    room = torch.full((48, 512), 7.0, dtype=torch.bfloat16)
    unpack.turn_inputs(values, room)
    assert plain.snr_db(room[:37], packing.turn(values)) > 50
    assert (room[37:] == 7).all()
