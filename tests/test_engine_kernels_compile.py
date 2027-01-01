"""The engine's Triton kernels compile for the Spark's chip on the CPU and fit into a block's shared memory."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")

from benchmark.engine import compile_kernels

from dgx_monarch.engine.kernels.expert_layout import SHARED_MEMORY_BYTES

FIRST = ("experts-bf16 gate_up bf16", "experts-bf16 gate_up fp4", "experts-bf16 gate_up int8", "experts-bf16 down bf16",
         "experts-bf16 down int8", "experts-bf16 down fp4", "experts-bf16 add_up", "experts-int8 gate_up plain",
         "experts-int8 gate_up turned", "experts-int8 down by 64", "experts-int8 down by 256", "experts-int8 to_int8",
         "unpack widen u8 2048", "unpack turn_back 2048", "unpack round_fp4 2048", "unpack turn_inputs 512")


@pytest.mark.parametrize("name", FIRST)
def test_the_kernel_compiles_fits_and_keeps_small_numbers(name: str, tmp_path_factory: pytest.TempPathFactory,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("triton")))
    done = compile_kernels.compile_one(compile_kernels.builds(name)[0])  # the first candidate tile
    assert done.shared_bytes <= SHARED_MEMORY_BYTES
    assert done.registers > 0 and done.spilled_bytes == 0
    # A product that does not read ahead waits for memory at every step.
    assert done.reads_ahead or not (" gate_up " in name or " down " in name)
    # The 4-bit decoding goes through FP32 numbers that a flush to zero would lose.
    assert not done.flushes_small_numbers
