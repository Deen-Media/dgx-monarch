"""How the expert kernels get their rows and weights: rows by number with a guard behind them, and no pinned slots."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest
import torch

pytest.importorskip("triton")
from benchmark.engine import expert_layer, gathered_rows, kernel_bench, kernel_table, rig
from benchmark.engine import kernel_cases as cases
from benchmark.engine.shapes import SHAPES
from triton.runtime.errors import InterpreterError

from dgx_monarch.engine.kernels import expert_layout as layout
from dgx_monarch.engine.kernels import experts_bf16, experts_int8, packing
from dgx_monarch.engine.kernels.expert_layout import ExpertShape
from dgx_monarch.engine.weights import buffers as memory
from engine_interpreter_helpers import interpreted, only_inside  # noqa: F401 (every test here runs in the first)

FORMS = tuple(expert_layer.FORMS)
OWN_WEIGHTS = ("bf16", "fp4-inside", "int8-inside", "w4a8-inside", "fast", "fast-turned", "fast-w4a8-inside")
EDGE_ROWS = (0, 1, 127, 128, 129)  # the last tile holds one row, so 127 places behind it are read
NO_ROW = 1 << 40  # what an unwritten buffer may hold: no row has this number
STANDARD = SHAPES["540p-standard"]
EIGHT_HEADS = ExpertShape(width=256, hidden=256, experts_per_head=4, chosen=2, heads=8)


@pytest.mark.parametrize("form", FORMS)
def test_every_piece_size_and_the_old_copy_give_the_same_bytes(form: str) -> None:
    """Rows by number in pieces of 1, 2, 4 and 8 heads, against a sorted copy. The tiles are the same, because the
    interpreter rounds a sum once a step and the chip does not."""
    def run(heads: int, gathered: bool = False) -> torch.Tensor:
        case = expert_layer.LayerCase(form, 20, heads, "even", 5, shape=EIGHT_HEADS, gathered=gathered)
        return expert_layer.Layer(case, "cpu")().clone()

    wanted = run(1, gathered=True)
    assert torch.isfinite(wanted).all() and wanted.abs().amin(dim=-1).count_nonzero() == wanted[..., 0].numel()
    for heads in (1, 2, 4, 8):
        assert kernel_bench.same_bytes(run(heads), wanted), heads


def edge_piece(form: str, gathered: bool = False) -> tuple[Callable[[], torch.Tensor], list[torch.Tensor]]:
    """One head with experts of 0, 1, 127, 128 and 129 rows, and the tensors in which its rows may be read."""
    shape = ExpertShape(width=256, hidden=256, experts_per_head=len(EDGE_ROWS), chosen=1, heads=1)
    tokens = sum(EDGE_ROWS)
    case = expert_layer.LayerCase(form, tokens, 1, "even", 0, shape=shape)
    each = torch.repeat_interleave(torch.arange(len(EDGE_ROWS)), torch.tensor(EDGE_ROWS))
    choice = each[torch.randperm(tokens, generator=torch.Generator().manual_seed(2))][None, :, None].int()
    inputs = cases.expert_inputs(shape, 1, tokens, 3, "cpu")
    packed = cases.packed_heads(case.kind, shape, 1, 4, "cpu")
    out, given = torch.empty(1, tokens, shape.width), (choice, torch.ones(1, tokens, 1))
    buffers: Any
    if case.fast:
        buffers = experts_int8.Int8Buffers.allocate(shape, tokens, 1, 128, case.tiles[0].cols, "cpu")
        rows, module, weights = buffers.inputs, experts_int8, packed.whole(case.sign_table)
        buffers = gathered_rows.GatheredInt8(buffers) if gathered else buffers
    else:
        buffers = experts_bf16.PieceBuffers.allocate(shape, tokens, 128, "cpu")
        rows, module, weights = inputs, experts_bf16, packed.inside()
        buffers = gathered_rows.GatheredPiece(buffers) if gathered else buffers
    for name, room in vars(buffers).items():
        room.fill_(NO_ROW if name == "numbers" else 0)

    def run() -> torch.Tensor:
        module.run_piece(inputs, *given, weights, buffers, out, shape=shape, setting=cases.GATE)
        return out.clone()

    return run, [rows, weights.gate_up, weights.down, buffers.middle, buffers.results]


@pytest.mark.parametrize("form", OWN_WEIGHTS)
def test_edge_rows_by_number_give_the_bytes_of_gathered_rows(form: str) -> None:
    first = edge_piece(form, gathered=True)[0]()
    assert torch.isfinite(first).all() and first.abs().sum() > 0
    assert kernel_bench.same_bytes(first, edge_piece(form)[0]())


@pytest.mark.parametrize(("form", "kind"), (("bf16", torch.bfloat16), ("fast", torch.int8)))
def test_the_last_tile_reads_valid_rows_and_would_not_without_the_guard(form: str, kind: torch.dtype) -> None:
    run, tensors = edge_piece(form)
    with pytest.MonkeyPatch.context() as patch:
        only_inside(patch, kind, *tensors)
        run()

    def without_guard(plan: layout.RowPlan, numbers: torch.Tensor) -> None:
        numbers[:plan.source.numel()].copy_(plan.source)

    run, tensors = edge_piece(form)
    with pytest.MonkeyPatch.context() as patch:
        only_inside(patch, kind, *tensors)
        for module in (experts_bf16, experts_int8):
            patch.setattr(module, "number_rows", without_guard)
        with pytest.raises(InterpreterError, match="left the buffers"):
            run()


def test_the_step_of_the_down_tile_changes_the_bytes_of_the_int8_kernel_only_there() -> None:
    """What the README says of ``--tiles half-step``: gate and up add whole numbers, down adds scaled FP32 steps."""
    def run(gate_up: layout.Tile, down: layout.Tile) -> torch.Tensor:
        case = expert_layer.LayerCase("fast", 20, 1, "even", 5, gate_up, down, EIGHT_HEADS)
        return expert_layer.Layer(case, "cpu")().clone()

    gate_up, down = layout.tiles_int8("none")
    usual = run(gate_up, down)
    assert kernel_bench.same_bytes(run(layout.GATE_UP_HALF_STEP, down), usual)
    assert not kernel_bench.same_bytes(run(gate_up, layout.DOWN_HALF_STEP), usual)


def test_the_guard_fills_every_spare_place_again_for_every_piece() -> None:
    buffers = experts_bf16.PieceBuffers.allocate(EIGHT_HEADS, 64, 128, "cpu")
    for rows in (64, 7, 0):
        buffers.numbers.fill_(NO_ROW)
        plan = layout.order_rows(torch.zeros(1, rows, 1, dtype=torch.int32), 4)
        _, numbers = buffers.rows_for(torch.zeros(1, 64, 256), plan)
        assert numbers is buffers.numbers and torch.equal(numbers[:rows], plan.source) and not numbers[rows:].any()


def test_a_buffer_without_room_for_the_spare_numbers_is_refused() -> None:
    """The guard can only fill places that exist."""
    shape = EIGHT_HEADS
    weights = cases.packed_heads("bf16", shape, 1, 1, "cpu").inside()
    buffers = experts_bf16.PieceBuffers.allocate(shape, 16, 128, "cpu")
    buffers.numbers = buffers.numbers[:-1]
    with pytest.raises(ValueError, match="too small"):
        experts_bf16.run_piece(torch.zeros(1, 8, 256, dtype=torch.bfloat16), torch.zeros(1, 8, 2, dtype=torch.int32),
                               torch.ones(1, 8, 2), weights, buffers, torch.empty(1, 8, 256), shape=shape,
                               setting=cases.GATE)


def test_the_measured_tiles_are_fixed_for_each_form_of_the_weights() -> None:
    labels = {form: tuple(tile.label() for tile in layout.tiles_bf16(form)) for form in layout.TILES_BF16}
    down = "128x128x64s4w8"
    assert labels == {"bf16": ("128x64x32s4w8", down), "fp4": ("128x64x64s4w8", down),
                      "int8": ("64x256x32s3w16", down), "w4a8": ("64x256x32s3w16", down),
                      **dict.fromkeys(packing.BYTE_ORDERS, ("128x64x64s4w8", down))}
    assert [tile.label() for tile in layout.tiles_int8("none")] == ["128x64x64s4w8", down]
    for turn in ("regular", "sylvester"):
        assert [tile.label() for tile in layout.tiles_int8(turn)] == ["64x256x32s3w16", down]
    used = {form: expert_layer.LayerCase(form, 1, 1, "even", 0).tiles[0].label() for form in FORMS}
    assert {form for form, label in used.items() if label == "128x64x32s4w8"} == {
        "bf16", "fp4-pass", "nvfp4-pass", "int8-pass"}


@pytest.mark.parametrize(("name", "weights"), (("experts-bf16-pass", "fp4"), ("experts-bf16-pass", "int8"),
                                               ("experts-bf16-inside", "fp4"), ("experts-bf16-inside", "int8"),
                                               ("experts-int8-turned", "int8"),
                                               ("experts-bf16-groups", "fp4"), ("experts-bf16-groups", "int8"),
                                               ("experts-int8-turned-groups", "int8")))
def test_the_rig_runs_the_tiles_on_the_card_and_those_of_the_engine(name: str, weights: str) -> None:
    """Every tile the rig's kernel really launches, read where the kernels are started."""
    seen: dict[str, str] = {}
    shape = STANDARD.with_changes(weights=weights, tokens=10, first_rows=5, query_heads=4, expert_heads=2,
                                  expert_width=256, expert_hidden=256, experts_per_head=2, chosen=1)
    chosen = kernel_table.KERNELS[name]
    data = torch.zeros(shape.layer_bytes, dtype=torch.uint8)
    packed = kernel_table.layer_weights(shape, data, kernel_table.result_scales(shape, torch.device("cpu")))
    with pytest.MonkeyPatch.context() as patch:
        for module in (experts_bf16, experts_int8):
            for stage in ("run_gate_up", "run_down"):
                real = getattr(module, stage)

                def watched(buffers: Any, table: Any, weights: Any, tile: layout.Tile, *rest: Any, stage: str = stage,
                            real: Any = real) -> None:
                    seen[stage] = tile.label()
                    real(buffers, table, weights, tile, *rest)

                patch.setattr(module, stage, watched)
        chosen.build(shape, 1, torch.device("cpu"))(
            torch.zeros(1, 10, 256, dtype=torch.bfloat16), torch.zeros(1, 10, 1, dtype=torch.int32),
            torch.ones(1, 10, 1), packed)
    settings = chosen.card.settings
    turned = name == "experts-bf16-inside" and weights == "int8"
    assert seen == {"run_gate_up": settings["gate_up_tile_turned" if turned else "gate_up_tile"],
                    "run_down": settings["down_tile"]}


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Pinned buffers without a GPU: the same bookkeeping on ordinary memory."""
    monkeypatch.setattr(memory.HostBuffer, "_allocate_pinned", memory.HostBuffer._allocate_mapped)
    yield
    assert not memory._PINNED


@pytest.mark.parametrize("form", ("fp4-inside", "int8-inside", "w4a8-inside", "fast", "fast-turned",
                                  "fast-w4a8-inside"))
def test_kernels_that_read_weights_again_refuse_pinned_slots(form: str, pinned: None) -> None:
    case = expert_layer.LayerCase(form, 20, 1, "even", 5, shape=EIGHT_HEADS)
    layer = expert_layer.Layer(case, "cpu")
    usual = layer.packed
    layer.packed, layer.slots = cases.in_slots(usual, "pinned", "cpu")
    with pytest.raises(memory.BufferMemoryError, match=r"again for every tile of rows.*registered"):
        layer()
    layer.close()
    layer.packed, layer.slots = cases.in_slots(usual, "system", "cpu")
    layer()
    layer.close()
    with pytest.raises(memory.BufferMemoryError, match="again for every tile of rows"):  # before anything is made
        expert_layer.LayerCase(form, 20, 1, "even", 5, weights_in="pinned")


@pytest.mark.parametrize("module", (experts_bf16, experts_int8))
@pytest.mark.parametrize("part", ("gate_up", "down", "gate_up_blocks", "down_blocks", "gate_up_levels",
                                  "down_levels"))
def test_weights_anywhere_in_a_pinned_slot_are_refused(part: str, module: Any, pinned: None) -> None:
    """A slot holds a whole layer one part after the other, so all but the first begin inside it."""
    layer = expert_layer.Layer(expert_layer.LayerCase("w4a8-inside", 20, 1, "even", 5, shape=EIGHT_HEADS), "cpu")
    weights: Any = layer.packed.inside() if module is experts_bf16 else layer.packed.whole(layer.case.sign_table)
    usual = getattr(weights, part)
    slot = memory.HostBuffer(3 * memory.ALIGN + usual.numel() * usual.element_size(), "pinned")
    try:
        inside = slot.tensor()[2 * memory.ALIGN + 64:][:usual.numel() * usual.element_size()]
        object.__setattr__(weights, part, inside.view(usual.dtype).view(usual.shape))
        nothing: Any = None
        with pytest.raises(memory.BufferMemoryError, match="again for every tile of rows"):
            module.run_piece(nothing, nothing, nothing, weights, nothing, nothing, shape=EIGHT_HEADS,
                             setting=cases.GATE)
    finally:
        slot.free()


@pytest.mark.parametrize("form", ("fp4-pass", "int8-pass", "w4a8-pass", "fast-from-fp4", "fast-w4a8-pass"))
def test_a_pass_that_reads_every_byte_once_may_take_pinned_slots(form: str, pinned: None) -> None:
    case = expert_layer.LayerCase(form, 20, 1, "even", 5, shape=EIGHT_HEADS, weights_in="pinned")
    layer = expert_layer.Layer(case, "cpu")
    assert layer.slots and {slot.memory for slot in layer.slots} == {"pinned"}
    usual = expert_layer.Layer(expert_layer.LayerCase(form, 20, 1, "even", 5, shape=EIGHT_HEADS), "cpu")
    assert kernel_bench.same_bytes(layer(), usual())
    layer.close()


@pytest.fixture
def slots_made(monkeypatch: pytest.MonkeyPatch) -> list[memory.HostBuffer]:
    """Every buffer that the cases make, so that a test can see whether it was freed."""
    made: list[memory.HostBuffer] = []

    def make(nbytes: int, kind: str) -> memory.HostBuffer:
        made.append(memory.HostBuffer(nbytes, kind))
        return made[-1]

    monkeypatch.setattr(cases, "HostBuffer", make)
    return made


@pytest.mark.parametrize("step", ("buffer", "tensor", "copy"))
def test_slots_made_before_an_error_are_freed_after_the_gpu_has_finished(
        step: str, slots_made: list[memory.HostBuffer], monkeypatch: pytest.MonkeyPatch) -> None:
    """The third of six slots fails. A stand-in for the wait notes how many slots were still there."""
    packed = cases.packed_heads("w4a8", EIGHT_HEADS, 8, 5, "cpu")
    make, tensor, open_then = cases.HostBuffer, memory.HostBuffer.tensor, []

    def third(given: Any) -> Any:
        if len(slots_made) == (2 if step == "buffer" else 3):
            raise memory.BufferMemoryError("no more")
        return given

    def on_cpu(slot: memory.HostBuffer, device: str) -> torch.Tensor:
        found = tensor(slot, "cpu")
        return third(found) if step == "tensor" else found[:-1] if step == "copy" and len(slots_made) == 3 else found

    if step == "buffer":
        monkeypatch.setattr(cases, "HostBuffer", lambda nbytes, kind: make(third(nbytes), kind))
    monkeypatch.setattr(memory.HostBuffer, "tensor", on_cpu)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: open_then.append(
        sum(slot.address != 0 for slot in slots_made)))
    with pytest.raises(RuntimeError, match="invalid for input of size" if step == "copy" else "no more"):
        cases.in_slots(packed, "system", "cuda")
    had = 2 if step == "buffer" else 3
    assert len(slots_made) == had and open_then == [had]
    assert not any(slot.address for slot in slots_made)


@pytest.mark.parametrize("step", ("inputs", "piece"))
def test_a_layer_that_cannot_be_set_up_frees_its_slots(step: str, slots_made: list[memory.HostBuffer],
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    def nothing(*given: Any) -> None:
        raise torch.OutOfMemoryError("no more")

    owner, name = (cases, "expert_inputs") if step == "inputs" else (experts_bf16.PieceBuffers, "allocate")
    monkeypatch.setattr(owner, name, nothing)
    case = expert_layer.LayerCase("fp4-pass", 20, 1, "even", 5, shape=EIGHT_HEADS, weights_in="system")
    with pytest.raises(torch.OutOfMemoryError, match="no more"):
        expert_layer.Layer(case, "cpu")
    assert len(slots_made) == 4 and not any(slot.address for slot in slots_made)


def test_the_rig_asks_the_card_before_it_makes_a_slot() -> None:
    table = kernel_table.KERNELS
    refusing = {name for name, kernel in table.items() if kernel.card.rereads_weights}
    assert refusing == {"experts-bf16-inside", "experts-int8-turned"} and experts_int8.CARD.rereads_weights
    for name in refusing:
        setting = rig.RigSetting(table["plain-attention"], table[name], table["standin-streams"], memory="pinned")
        with pytest.raises(memory.BufferMemoryError, match=f"{name} reads its weights again"):
            rig.LayerRig(STANDARD, setting, rig.NoCable(1), None, None, device="cpu")  # type: ignore[arg-type]
        table[name].card.check_slots("registered")
    for name in ("experts-bf16-pass", "experts-bf16-groups", "experts-int8-turned-groups"):
        table[name].card.check_slots("pinned")
    assert rig.RigSetting(table["plain-attention"], table["standin-experts"], table["standin-streams"]).memory == "registered"
