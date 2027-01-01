"""The small kernels compile for the Spark's chip on the CPU, at the sizes of a real clip."""
from __future__ import annotations

from collections.abc import Iterator

import pytest

pytest.importorskip("triton")

from benchmark.engine.compile_kernels import Build, compile_one

from dgx_monarch.engine.kernels import route, small_passes, turned_heads
from dgx_monarch.engine.kernels.expert_layout import SHARED_MEMORY_BYTES


def builds() -> Iterator[Build]:
    """Every kernel in the sizes that a step of 40 layers uses."""
    numbers = dict.fromkeys(("limit", "slope", "shift"), "fp32")
    for hidden in (2048, 16_384):
        yield Build(f"gated {hidden}", small_passes.kernels().gate, {"product": "*bf16", "hidden": "*bf16", **numbers},
                    {"HIDDEN": hidden, "GATE_AT": 0, "UP_AT": hidden, "STEP": 1,
                     "BN": small_passes.tile_of(hidden, small_passes.VALUE_TILE)}, 4)
    yield Build("add_up", small_passes.kernels().add,
                {**dict.fromkeys(("first", "second", "third", "total"), "*bf16"),
                 **dict.fromkeys(("first_factor", "second_factor", "third_factor"), "fp32")},
                {"BN": small_passes.tile_of(6144, small_passes.VALUE_TILE)}, 4)
    for heads in (8, 64):
        for scales in (1, 3):
            yield Build(f"turned {heads} heads {scales} scales", turned_heads.kernels(),
                        {"heads": "*bf16", "scales": "*fp32", "classes": "*i32", "angles": "*fp32", "result": "*bf16",
                         "row_step": "i32", "small": "fp32"},
                        {"HEADS": heads, "WIDTH": 128, "PAIRS": 48, "APART": 48, "SCALES": scales,
                         "BH": turned_heads.tile_of(heads, turned_heads.HEAD_TILE)}, 4)
    for on_logit in (False, True):
        yield Build(f"choose {'on the logit' if on_logit else 'on the score'}", route.kernels(),
                    {"logits": "*fp32", "bias": "*fp32", "experts": "*i32", "shares": "*fp32", "row_step": "i32",
                     "head_step": "i32", "count": "i32", "factor": "fp32", "floor": "fp32"},
                    {"HEADS": 8, "EXPERTS": 256, "CHOSEN": 8, "ON_LOGIT": on_logit, "BM": route.CHOICE_TILE}, 4)


def test_every_small_kernel_fits_many_times_into_a_unit_and_spills_nothing(
        tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Eight blocks of 128 threads with up to 64 registers fill a unit, and four with up to 128."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("triton")))
    for build in builds():
        done = compile_one(build)
        assert done.spilled_bytes == 0 and 0 < done.registers <= (128 if "choose" in build.name else 64), done
        assert 4 * done.shared_bytes <= SHARED_MEMORY_BYTES, done


def test_only_the_library_functions_may_lose_very_small_numbers(
        tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """The exponential, sine and cosine flush them inside, where it cannot be seen. The sum has none of these."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("triton")))
    assert [build.name for build in builds() if not compile_one(build).flushes_small_numbers] == ["add_up"]
