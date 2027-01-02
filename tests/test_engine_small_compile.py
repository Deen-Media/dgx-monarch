"""The small kernels compile for the Spark's chip on the CPU, at the sizes of a real clip."""
from __future__ import annotations

from typing import Any

import pytest
import torch

pytest.importorskip("triton")

from benchmark.engine import a18_small_passes as a18
from benchmark.engine.compile_kernels import Build, builds, compile_one

from dgx_monarch.engine.kernels import route, small_passes, turned_heads
from dgx_monarch.engine.kernels.expert_layout import SHARED_MEMORY_BYTES


def test_every_small_kernel_fits_many_times_into_a_unit_and_spills_nothing(
        tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Eight blocks of 128 threads with up to 64 registers fill a unit, and four with up to 128."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("triton")))
    found = builds("small ")
    assert {build.name.split()[1] for build in found} == {"gated", "add_up", "turned", "choose"}
    for build in found:
        done = compile_one(build)
        assert done.spilled_bytes == 0 and 0 < done.registers <= (128 if "choose" in build.name else 64), done
        assert 4 * done.shared_bytes <= SHARED_MEMORY_BYTES, done


def test_only_the_library_functions_may_lose_very_small_numbers(
        tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """The exponential, sine and cosine flush them inside, where it cannot be seen. The sum has none of these."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("triton")))
    assert [build.name for build in builds("small ") if not compile_one(build).flushes_small_numbers] == ["small add_up"]


def kind_of(given: Any) -> str:
    """What Triton calls the type of an argument."""
    if isinstance(given, torch.Tensor):
        return {torch.bfloat16: "*bf16", torch.float32: "*fp32", torch.int32: "*i32"}[given.dtype]
    return {float: "fp32", int: "i32"}[type(given)]


def compiled(build: Build) -> tuple[Any, ...]:
    """A build as ``started`` names a start: the kernel, its warps, the types in the order of its arguments, the values."""
    types = tuple(build.types[name] for name in build.kernel.arg_names if name not in build.values)
    return build.kernel.__name__, build.warps, types, *sorted(build.values.items())


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> set[tuple[Any, ...]]:
    """Every start of a small kernel, which is written down here and not carried out."""
    found: set[tuple[Any, ...]] = set()

    def launch(kernel: Any, blocks: int, *args: Any, num_warps: int, **values: Any) -> None:
        assert len(args) == len(kernel.arg_names) - len(values) and blocks > 0
        found.add((kernel.__name__, num_warps, tuple(map(kind_of, args)), *sorted(values.items())))

    for module in (small_passes, turned_heads, route):
        monkeypatch.setattr(module, "launch", launch)
    return found


def test_what_is_compiled_is_what_a_step_starts(started: set[tuple[Any, ...]]) -> None:
    """Each pass at the sizes of a step asks for a build of ``compile_kernels``, and every build is asked for."""
    half, classes, rows = torch.bfloat16, torch.zeros(5, dtype=torch.int32), 5
    for hidden in (2048, 16_384):
        small_passes.gated(torch.zeros(rows, 2 * hidden, dtype=half), "gate half first", 7.0, 1.702, 1.0)
    small_passes.add_up([torch.zeros(rows, 6144, dtype=half)] * 3, (1.0, 1.0, 1.0))
    for heads in (8, 64):
        for scales in (1, 3):
            turned_heads.turned(torch.zeros(rows, heads, 128, dtype=half), torch.ones(scales, 128), classes, 1e-6,
                                torch.zeros(rows, 48), 48, 48)
    for heads in (1, 8, 16):
        for on_logit in (False, True):
            route.choose(torch.zeros(rows, heads, 256), torch.zeros(heads, 256), 8, 5.16, 1e-12, on_logit)
    assert started == {compiled(build) for build in builds("small ")}


def test_every_kernel_that_the_measurement_times_is_compiled_before_it(started: set[tuple[Any, ...]]) -> None:
    """A18 takes all 16 heads at once, and its time on a Spark is not there to find a kernel that does not build."""
    for work in a18.PASSES.values():
        work.fast(work.make(5, torch.Generator().manual_seed(1)))
    known = {compiled(build) for build in builds("small ")}
    assert {name for name, *_ in started} == {name for name, *_ in known}
    assert started <= known
