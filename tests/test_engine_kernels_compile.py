"""The engine's Triton kernels compile for the Spark's chip on the CPU and fit into a block's shared memory."""
from __future__ import annotations

import pytest

pytest.importorskip("triton")

from benchmark.engine import compile_kernels

from dgx_monarch.engine.kernels.expert_layout import SHARED_MEMORY_BYTES

FIRST = ("experts-bf16 gate_up bf16", "experts-bf16 gate_up fp4", "experts-bf16 gate_up int8", "experts-bf16 down bf16",
         "experts-bf16 down int8", "experts-bf16 down fp4", "experts-bf16 add_up", "experts-int8 gate_up plain",
         "experts-int8 gate_up turned", "experts-int8 down int8 by 64", "experts-int8 down int8 by 256",
         "experts-int8 to_int8",
         "experts-bf16 gate_up w4a8", "experts-bf16 down w4a8", "experts-int8 gate_up w4a8", "experts-int8 down w4a8",
         "unpack widen fp4 2048", "unpack widen w4a8 2048", "unpack turn_back 2048", "unpack round_fp4 2048",
         "unpack turn_inputs 512")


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
