"""The engine's Triton kernels compile for the Spark's chip on the CPU and fit into a block's shared memory."""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("triton")

from benchmark.engine import compile_kernels

from dgx_monarch.engine.kernels.expert_layout import SHARED_MEMORY_BYTES

FIRST = ("experts-bf16 gate_up bf16", "experts-bf16 gate_up fp4", "experts-bf16 gate_up int8", "experts-bf16 down bf16",
         "experts-bf16 down int8", "experts-bf16 down fp4", "experts-bf16 add_up", "experts-int8 gate_up plain",
         "experts-int8 gate_up turned", "experts-int8 down int8 by 64", "experts-int8 down int8 by 256",
         "experts-int8 to_int8",
         "experts-bf16 gate_up w4a8", "experts-bf16 down w4a8", "experts-int8 gate_up w4a8", "experts-int8 down w4a8",
         "unpack widen fp4 2048", "unpack widen w4a8 2048", "unpack widen int8 copied 2048", "unpack turn_back 2048", "unpack round_fp4 2048",
         "unpack turn_inputs 512")


# Shared memory and the most registers of each new kernel, as the plan for them states it. Two blocks of 256
# threads fit on a unit with up to half its shared memory and 128 registers; the last column says whether they do.
NEW = (("experts-bf16 gate_up bf16 128x64x32s4w8", 49_152, 98, True),  # the engine's for BF16 in GPU memory
       ("experts-bf16 gate_up bf16 128x64x64s4w8", 98_304, 182, False),
       ("experts-bf16 down bf16 128x128x32s4w8", 49_152, 118, True),
       ("experts-bf16 gate_up int8 64x256x32s3w16", 40_960, 128, False),
       ("experts-bf16 gate_up int8 32x256x32s3w8", 36_864, 128, True),
       ("experts-bf16 down int8 128x128x32s4w8", 36_864, 114, True),
       ("experts-bf16 gate_up fp4 128x64x64s4w8", 61_696, 255, False),
       ("experts-bf16 gate_up fp4 128x64x32s4w8", 30_720, 255, False),
       ("experts-bf16 down fp4 128x128x32s4w8", 30_976, 255, False),
       ("experts-int8 gate_up plain 128x64x64s4w8", 49_152, 255, False),
       ("experts-int8 gate_up plain 128x64x32s4w8", 24_576, 128, True),
       ("experts-int8 gate_up turned 64x256x32s3w16", 36_864, 128, False),
       ("experts-int8 gate_up turned 32x256x32s3w8", 34_816, 128, True),
       ("experts-int8 down int8 by 64 128x128x32s4w8", 24_576, 255, False),
       ("experts-int8 down int8 by 256 128x128x32s4w8", 24_576, 255, False),
       ("probe down_wrapped 128x128x64s4w8", 98_304, 255, False),
       ("probe gate_up_summed 128x64x64s4w8", 98_304, 255, False),
       ("probe gate_up with 1024 inputs 128x64x64s4w8", 98_304, 178, False),
       ("probe gate_up with 2048 inputs 128x64x64s4w8", 98_304, 178, False))


@pytest.mark.parametrize(("name", "shared", "registers", "two_fit"), NEW, ids=[row[0] for row in NEW])
def test_a_new_kernel_has_the_block_size_of_the_plan_and_spills_nothing(
        name: str, shared: int, registers: int, two_fit: bool, tmp_path_factory: pytest.TempPathFactory,
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("triton")))
    (build,) = [build for build in compile_kernels.builds(name) if build.name == name]
    done = compile_kernels.compile_one(build)
    assert done.shared_bytes == shared and 0 < done.registers <= registers and done.spilled_bytes == 0
    assert done.reads_ahead and not done.flushes_small_numbers
    assert (2 * done.shared_bytes <= SHARED_MEMORY_BYTES and done.registers * build.warps <= 1024) == two_fit


# The kernels that walk over the tiles of a group: shared memory, registers and the most bytes that may spill. Nothing
# spills in the two that run 4-bit weights. In the others a few numbers that do not change in the loop over the inputs do.
WALKS = (("experts-bf16 walk gate_up bf16 128x64x32s4w8", 49_152, 128, 0),
         ("experts-bf16 walk down bf16 128x128x64s4w8", 98_304, 255, 0),
         ("experts-bf16 walk gate_up int8 64x256x32s3w16", 40_960, 128, 80),
         ("experts-bf16 walk down int8 128x128x64s4w8", 73_728, 255, 0),
         ("experts-int8 walk gate_up plain 128x64x64s4w8", 49_152, 128, 16),
         ("experts-int8 walk gate_up turned 64x256x32s3w16", 36_864, 128, 80),
         ("experts-int8 walk down by 256 128x128x64s4w8", 49_152, 255, 0))


@pytest.mark.parametrize(("name", "shared", "registers", "spilled"), WALKS, ids=[row[0] for row in WALKS])
def test_a_walking_kernel_adds_as_the_usual_one_and_fits(
        name: str, shared: int, registers: int, spilled: int, tmp_path_factory: pytest.TempPathFactory,
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("triton")))
    done = compile_kernels.compile_one(compile_kernels.builds(name)[0])
    assert done.shared_bytes == shared and 0 < done.registers <= registers and done.spilled_bytes <= spilled
    assert done.reads_ahead and not done.flushes_small_numbers and done.sums_chain


@pytest.mark.parametrize("name", ("gate_up bf16 128x64x64s4w8", "gate_up bf16 128x64x32s4w8",
                                  "gate_up fp4 128x64x64s4w8", "down bf16 128x128x64s4w8"))
def test_the_step_of_the_loop_cannot_change_a_sum(name: str, tmp_path_factory: pytest.TempPathFactory,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Why the half step keeps the bytes for any weights of one form."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("triton")))
    (build,) = compile_kernels.builds(f"experts-bf16 {name}")
    assert compile_kernels.compile_one(build).sums_chain


def widths(name: str) -> tuple[int, ...]:
    (build,) = [build for build in compile_kernels.builds(name) if build.name == name]
    return compile_kernels.compile_one(build).k_widths


def test_the_sums_take_the_same_columns_together_wherever_bytes_must_be_equal(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tensor core product rounds after 16 columns, so which 16 these are is a part of the result."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    gate_up, half, down = "128x64x64s4w8", "128x64x32s4w8", "128x128x64s4w8"
    turned, turned_half, down_half = "64x256x32s3w16", "32x256x32s3w8", "128x128x32s4w8"
    # The half step, and the kernels that walk over the tiles of a group.
    assert widths(f"experts-bf16 gate_up bf16 {gate_up}") == widths(f"experts-bf16 gate_up bf16 {half}") == (2, 2)
    assert widths(f"experts-bf16 walk gate_up bf16 {half}") == (2, 2)
    assert widths(f"experts-bf16 down bf16 {down}") == widths(f"experts-bf16 walk down bf16 {down}") == (2,)
    usual = widths(f"experts-bf16 gate_up int8 {turned}")
    assert usual == widths(f"experts-bf16 gate_up int8 {turned_half}") == widths(
        f"experts-bf16 walk gate_up int8 {turned}")
    assert widths(f"experts-bf16 down int8 {down}") == widths(f"experts-bf16 down int8 {down_half}") == widths(
        f"experts-bf16 walk down int8 {down}")
    # Codes with a level table inside the kernel, and the INT8 numbers that a pass makes of them.
    assert widths(f"experts-bf16 gate_up w4a8 {turned}") == usual
    assert widths(f"experts-bf16 down w4a8 {down}") == widths(f"experts-bf16 down int8 {down}")


def test_4_bit_weights_widened_inside_are_summed_in_other_groups_than_after_a_pass(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Their bytes differ on the GPU. If this ever fails, a new Triton may have made them equal: measure again."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    for kernel in ("gate_up {} 128x64x64s4w8", "down {} 128x128x64s4w8"):
        inside, after_a_pass = (widths(f"experts-bf16 {kernel.format(form)}") for form in ("fp4", "bf16"))
        assert set(inside) == {4} and set(after_a_pass) == {2}


@pytest.mark.parametrize("order", ("nvfp4_tiled", "nvfp4_plain", "nvfp4_parts"))
def test_a_published_file_is_read_by_kernels_that_fit_from_every_start(
        order: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Neighbouring words take more room than the loads of an aligned plane. The sums stay in the same groups.

    The planes of a real file begin at words that are no multiples of 16, and Triton makes other kernels for those.
    """
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    builds = compile_kernels.builds(f" {order} from byte ")
    assert len(builds) == (48 if order == "nvfp4_tiled" else 8)
    for build in builds:
        done = compile_kernels.compile_one(build)
        assert done.shared_bytes <= SHARED_MEMORY_BYTES and not done.flushes_small_numbers, done
        assert done.spilled_bytes <= (64 if " round " in build.name else 0), done
        if build.name.startswith("experts"):
            assert done.reads_ahead and done.sums_chain and set(done.k_widths) == {2}, done


@pytest.mark.parametrize("name", FIRST)
def test_the_kernel_compiles_fits_and_keeps_small_numbers(name: str, tmp_path_factory: pytest.TempPathFactory,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("triton")))
    done = compile_kernels.compile_one(compile_kernels.builds(name)[0])  # the first candidate tile
    assert done.shared_bytes <= SHARED_MEMORY_BYTES
    # Two registers too many in one kernel: the turned tile already fills the 128 a thread has with 16 warps.
    assert done.registers > 0 and done.spilled_bytes <= (8 if name == "experts-bf16 gate_up w4a8" else 0)
    # A product that does not read ahead waits for memory at every step.
    assert done.reads_ahead or not (" gate_up " in name or " down " in name)
    # The 4-bit decoding goes through FP32 numbers that a flush to zero would lose.
    assert not done.flushes_small_numbers


# Where the stream pass may take a number below 1.2e-38 for zero: inside the library's exponential, and in the root,
# whose argument is never below the small number of the norm. Products and sums keep such numbers.
EXPONENTIAL = {"cvt.ftz.sat.f32.f32", "ex2.approx.ftz.f32", "fma.rm.ftz.f32", "fma.rn.ftz.f32"}
ROOT = {"rsqrt.approx.ftz.f32"}


@pytest.mark.parametrize("name", [build.name for build in compile_kernels.builds("streams ")])
def test_every_stream_tile_compiles_without_a_spill(name: str, tmp_path_factory: pytest.TempPathFactory,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("triton")))
    (build,) = compile_kernels.builds(name)
    done = compile_kernels.compile_one(build)
    assert done.shared_bytes <= SHARED_MEMORY_BYTES and done.registers > 0 and done.spilled_bytes == 0
    assert set(done.flushing) <= (set() if "write half" in name else ROOT if "two" in name else ROOT | EXPONENTIAL)
    # The write has to give the bytes of the plain twin, so no product in it may share its rounding with a sum.
    assert done.fused_products == 0 if "write half" in name else not build.fused
    # A sum that runs through many tiles in the tensor cores lies 40 times as far from FP64.
    assert done.longest_sum == 3 * int(build.values.get("BK", 0)) // 16
    # Without loads ahead a block waits for memory in every step, and the pass takes 1.5 times as long.
    assert done.reads_ahead == (build.stages > 1) == (build.kernel.__name__ == "swept")
    # Two such blocks on an SM would have more rows open than the chip's cache holds for their second reading.
    assert "again" not in name or 2 * done.shared_bytes > SHARED_MEMORY_BYTES


def test_the_longest_sum_of_the_tensor_cores_is_counted() -> None:
    product = "\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{ {0} }}, {{ %r8 }}, {{ %r9 }}, {{ {0} }};"
    zero, one, two = "\tmov.b32 \t%r1, 0;", product.format("%r1"), product.format("%r2")
    for lines, longest in (([zero, one, one, zero, one], 2), ([zero, one, one, two, one], 3), ([one, two, one, two], 2),
                           ([zero], 0)):
        assert compile_kernels.longest_sum("\n".join(lines)) == longest


def test_the_kernels_of_two_forms_never_share_a_compiled_file() -> None:
    """They have one source text and differ in the tile function only, which Triton's cache key must see."""
    from dgx_monarch.engine.kernels import experts_bf16, experts_int8, unpack

    for made, forms in ((experts_bf16.kernels, ("int8", "fp4", "w4a8")), (experts_int8.kernels, ("int8", "w4a8"))):
        for part in ("gate_up", "down"):
            assert len({getattr(made(form), part).cache_key for form in forms}) == len(forms)
    assert len({unpack._widen_kernel(form).cache_key for form in ("int8", "fp4", "w4a8")}) == 3


def test_the_kernels_of_two_byte_orders_never_share_a_compiled_file() -> None:
    """Here even the tile functions share one source text, and only the constants tell them apart."""
    from dgx_monarch.engine.kernels import experts_bf16, unpack
    from dgx_monarch.engine.kernels.packing import BYTE_ORDERS, ByteOrder

    orders = [ByteOrder(*order, start, scale) for order in BYTE_ORDERS.values() for start in range(4) for scale in (0, 1)]
    for build in (unpack._widen_kernel, unpack._round_kernel, lambda order: experts_bf16.kernels(order).gate_up,
                  lambda order: experts_bf16.kernels(order).down):
        assert len({build(order).cache_key for order in orders}) == len(orders)
