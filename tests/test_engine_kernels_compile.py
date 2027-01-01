"""The engine's Triton kernels compile for the Spark's chip on the CPU and fit into a block's shared memory."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")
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


def test_the_kernels_of_two_forms_never_share_a_compiled_file() -> None:
    """They have one source text and differ in the tile function only, which Triton's cache key must see."""
    from dgx_monarch.engine.kernels import experts_bf16, experts_int8, unpack

    for made, forms in ((experts_bf16.kernels, ("int8", "fp4", "w4a8")), (experts_int8.kernels, ("int8", "w4a8"))):
        for part in ("gate_up", "down"):
            assert len({getattr(made(form), part).cache_key for form in forms}) == len(forms)
    assert len({unpack._widen_kernel(form).cache_key for form in ("int8", "fp4", "w4a8")}) == 3
