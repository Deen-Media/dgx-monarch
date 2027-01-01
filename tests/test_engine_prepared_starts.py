"""The prepared start of a kernel passes what Triton's ordinary start passes, and uses the stream it is given.

Triton's interpreter never takes this way. So the kernels are compiled here for the Spark's chip, and a stand-in
takes the place of Triton's C launcher and the driver: it notes what they would get. Nothing runs.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from benchmark.engine.compile_kernels import CAPABILITY  # noqa: E402
from benchmark.engine.expert_layer import GROUPED, Layer, LayerCase  # noqa: E402

from dgx_monarch.engine.kernels import expert_groups, experts_bf16, experts_int8, triton_parts, unpack  # noqa: E402
from dgx_monarch.engine.kernels import expert_layout as layout  # noqa: E402
from dgx_monarch.engine.kernels.expert_groups import Grouping  # noqa: E402
from dgx_monarch.engine.kernels.expert_layout import ExpertShape  # noqa: E402
from dgx_monarch.engine.kernels.plain import ClampedGate  # noqa: E402
from dgx_monarch.engine.kernels.triton_parts import Bound  # noqa: E402

# Nine experts, so that the last group is smaller and the numbers of the groups are of every kind.
SHAPE = ExpertShape(width=256, hidden=256, experts_per_head=9, chosen=2, heads=1)
TOKENS = 150
CURRENT, CALLER, SIDE = 7, 11, 13  # handles of three streams; the current one is what an ordinary start takes
BUILT = (triton_parts.parts, unpack._kernels, unpack._widen_kernel, experts_bf16.kernels, experts_int8.kernels)
Start = tuple[str, tuple[int, ...], int, tuple[Any, ...]]


@pytest.fixture
def starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Start]]:
    """Every start that would reach the chip: the compiled kernel, its blocks, the stream and the arguments."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import CompiledKernel
    from triton.runtime.driver import driver

    found: list[Start] = []

    def ready(self: Any) -> None:
        def run(*given: Any) -> None:
            (*blocks, stream), arguments = given[:4], given[9:]
            found.append((self.hash, tuple(blocks), stream, tuple(
                value.data_ptr() if hasattr(value, "data_ptr") else value for value in arguments)))

        self._run = run

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    monkeypatch.setattr(CompiledKernel, "_init_handles", ready)
    monkeypatch.setattr(driver, "_active", SimpleNamespace(
        get_current_device=lambda: 0, get_current_stream=lambda device=None: CURRENT,
        get_current_target=lambda: GPUTarget("cuda", CAPABILITY, 32)))
    for build in BUILT:
        build.cache_clear()
    yield found
    for build in BUILT:
        build.cache_clear()


class Stream:
    """A torch stream as far as the kernels look at it."""

    def __init__(self, handle: int) -> None:
        self.cuda_stream = handle

    def wait_stream(self, other: Stream) -> None:
        pass


@pytest.mark.parametrize("form", GROUPED)
def test_a_prepared_start_equals_an_ordinary_one_on_its_own_stream(form: str, starts: list[Start],
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """For every start of a grouped gate and up and down, with two buffers."""
    layer = Layer(LayerCase(form, TOKENS, 1, "even", 5, shape=SHAPE, groups=Grouping(2, 4, 2)), "cpu")
    assert layer.room is not None
    layer.room.side = (Stream(SIDE),)
    monkeypatch.setattr(expert_groups, "_callers_stream", lambda space: Stream(CALLER))
    prepared = Bound.__call__
    streams: dict[int, set[int]] = {}
    checked = []

    def both(self: Bound, blocks: int, *numbers: int, stream: Any = None) -> None:
        assert self._compiled is not None
        starts.clear()
        prepared(self, blocks, *numbers, stream=stream)
        options = {name: value for name, value in self._options.items() if name != "enable_fp_fusion"}
        triton_parts.launch(self._kernel, blocks, **self._arguments,
                            **dict(zip(self._changing, numbers, strict=True)), **options)
        (kernel, grid, used, given), (usual_kernel, usual_grid, current, usual) = starts
        # The same kernel: one compiled for the numbers of one group would not fit the next.
        assert (kernel, grid, given) == (usual_kernel, usual_grid, usual)
        assert used == stream.cuda_stream and current == CURRENT
        places = [name for name in ("wide", "whole") if name in self._arguments] or ["weights"]
        streams.setdefault(self._arguments[places[0]].data_ptr(), set()).add(used)
        checked.append(numbers)

    monkeypatch.setattr(Bound, "__call__", both)
    weights = layer._grouped(layer.packed.part(0, 9), layer.room)
    plan = layout.order_rows(layer.choice, 9)
    rows = TOKENS * SHAPE.chosen
    table = layout.tile_table(plan.offsets, layer.gate_up_tile.rows, layout.tile_bound(rows, 9, layer.gate_up_tile.rows))
    buffers: Any = layer.buffers or layer.whole_buffers
    module: Any = experts_bf16 if layer.buffers is not None else experts_int8
    found = buffers.rows_for(layer.inputs, plan) if layer.buffers is not None else buffers.rows_for(plan)
    module.run_gate_up(buffers, table, weights, layer.gate_up_tile, SHAPE, ClampedGate(), *found)
    module.run_down(buffers, table, weights, layer.down_tile, SHAPE)
    assert len(checked) == Grouping(2, 4, 2).launches(9) and (8, 9) in checked
    # Each buffer is filled and read on one stream only, and both streams are used.
    assert sorted(streams.values(), key=min) == [{CALLER}, {SIDE}]


def test_without_a_stream_a_prepared_start_takes_the_current_one(starts: list[Start]) -> None:
    weights, out = torch.zeros(128, 256, dtype=torch.int8), torch.zeros(128, 256, dtype=torch.int8)
    one = unpack.opening(weights, None, None, "none", out, torch.empty(0))
    one.bound()(one.blocks(64), 64)
    ((_, blocks, stream, arguments),) = starts
    assert blocks == (one.blocks(64), 1, 1) and stream == CURRENT
    assert arguments[one.kernel.arg_names.index("start")] == 64
