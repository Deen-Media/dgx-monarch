"""Experts unpacked a few at a time: the bytes of the full unpacking, for every packed form, in Triton's interpreter."""
from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytest.importorskip("triton")
from benchmark.engine import expert_layer, expert_runs, kernel_bench
from benchmark.engine import kernel_cases as cases
from benchmark.engine.expert_layer import GROUPED, Layer, LayerCase

from dgx_monarch.engine.kernels import expert_groups, expert_layout, experts_bf16, experts_int8
from dgx_monarch.engine.kernels.expert_groups import GroupedWeights, Grouping, GroupRoom
from dgx_monarch.engine.kernels.expert_layout import ExpertShape
from dgx_monarch.engine.kernels.triton_parts import Bound
from engine_interpreter_helpers import interpreted, only_inside  # noqa: F401 (every test here runs in the first)

# Nine experts a head, so that groups of 2 and of 4 both end with a smaller one.
SHAPE = ExpertShape(width=256, hidden=256, experts_per_head=9, chosen=2, heads=2)
TOKENS = 150


def uneven_choice(seed: int = 3) -> torch.Tensor:
    """Expert 0 has more rows than a tile, 1 and 8 a few, 4 one. Experts 2 and 3 have none, so the group of
    these two is empty, and neither have 5, 6 and 7."""
    choice = torch.zeros(SHAPE.heads, TOKENS, SHAPE.chosen, dtype=torch.int32)
    choice[:, :, 1] = torch.where(torch.arange(TOKENS) % 3 == 0, 1, 8)
    choice[0, 7, 0] = 4
    source = torch.Generator().manual_seed(seed)
    return torch.stack([head[torch.randperm(TOKENS, generator=source)] for head in choice])


def layer_of(form: str, groups: Grouping | None, **options: Any) -> Layer:
    layer = Layer(LayerCase(form, TOKENS, 1, "even", 5, shape=SHAPE, groups=groups, **options), "cpu")
    layer.choice = uneven_choice()
    return layer


@pytest.fixture(scope="module")
def whole() -> dict[str, torch.Tensor]:
    """The results of the full unpacking, each made once."""
    return {}


def full_result(form: str, known: dict[str, torch.Tensor]) -> torch.Tensor:
    if form not in known:
        known[form] = layer_of(form, None)().clone()
    return known[form]


@pytest.mark.parametrize("groups", [Grouping(1, 2), Grouping(2, 4), Grouping(4, 8, 2), Grouping(5, 1, 2)],
                         ids=lambda groups: groups.label())
@pytest.mark.parametrize("form", GROUPED)
def test_groups_give_the_bytes_of_the_full_unpacking(form: str, groups: Grouping,
                                                     whole: dict[str, torch.Tensor]) -> None:
    right = full_result(form, whole)
    layer = layer_of(form, groups)
    for tensor in layer.written():  # nothing may come from an earlier run
        tensor.fill_(77)
    found = layer()
    assert right.abs().sum() > 0 and torch.isfinite(right).all()
    assert kernel_bench.same_bytes(found, right)
    assert layer.wide is None and layer.rounded is None  # no room for a whole piece was made


def test_the_times_of_the_two_products_contain_the_unpacking(monkeypatch: pytest.MonkeyPatch) -> None:
    """So A12 may choose the sizes by these two stages alone."""
    seen: list[str] = []
    usual = Bound.__call__

    def noted(self: Bound, blocks: int, *numbers: int, stream: Any = None) -> None:
        seen.append("product" if len(numbers) == 2 else "unpacking")
        usual(self, blocks, *numbers, stream=stream)

    monkeypatch.setattr(Bound, "__call__", noted)
    layer_of("fp4-pass", Grouping(4, 8))(seen.append)
    one_head = seen[seen.index("sort") - 1:seen.index("add_up")]
    assert one_head == ["unpack", "sort", "gather", *["unpacking", "product"] * 3, "gate_up",
                        *["unpacking", "product"] * 2, "down"]


def test_the_products_read_weights_from_the_small_buffer_only() -> None:
    layer = layer_of("fp4-pass", Grouping(2, 4))
    assert layer.room is not None and layer.buffers is not None
    with pytest.MonkeyPatch.context() as patch:
        only_inside(patch, torch.bfloat16, *layer.room.spaces, layer.inputs, layer.buffers.middle,
                    layer.buffers.results)
        layer()
    assert layer.room.spaces[0].numel() == 4 * SHAPE.width * SHAPE.hidden


def test_the_buffer_of_the_standard_sizes_has_8_mib() -> None:
    shape, groups = cases.EXPERTS, Grouping()
    assert GroupRoom.planned_bytes(groups, shape, 256, torch.bfloat16) == 8 << 20
    assert GroupRoom.planned_bytes(replace(groups, buffers=2), shape, 256, torch.int8) == 8 << 20
    assert groups.launches(256) * shape.heads == 3072
    for form, kind in GROUPED.items():
        case = LayerCase(form, TOKENS, 1, "even", 5, shape=SHAPE, groups=Grouping(2, 4, 2))
        room = case.room(SHAPE.experts_per_head, "cpu")
        assert room is not None and room.kind == kind
        held = [*room.spaces, *(room.scales or ())]
        assert case.memory()["unpacked"] == sum(tensor.numel() * tensor.element_size() for tensor in held)


def test_walkers_do_every_piece_of_work_once_whatever_their_number() -> None:
    for walkers in (1, 5, 48, 96):
        for start, stop in ((0, 0), (4, 4), (4, 5), (7, 40)):
            done = [work for walker in range(walkers) for work in expert_layout.walk(walker, walkers, start, stop, 4)]
            assert sorted(done) == [(tile, part) for tile in range(start, stop) for part in range(4)]
    assert expert_layout.expert_groups(9, 4) == [(0, 4), (4, 8), (8, 9)] and expert_layout.expert_groups(0, 4) == []


def test_the_table_says_where_each_expert_begins() -> None:
    plan = expert_layout.order_rows(uneven_choice()[:1], SHAPE.experts_per_head)
    rows = plan.source.numel()
    table = expert_layout.tile_table(plan.offsets, 128, expert_layout.tile_bound(rows, SHAPE.experts_per_head, 128))
    start = table.start.tolist()
    assert len(start) == SHAPE.experts_per_head + 1 and start[2] == start[3] == start[4]
    for first, end in expert_layout.expert_groups(SHAPE.experts_per_head, 2):
        own = range(start[first], start[end])
        assert all(first <= int(table.expert[tile]) < end and int(table.count[tile]) > 0 for tile in own)
    assert int((table.count > 0).sum()) == start[-1]


def test_the_cpu_never_asks_how_many_rows_a_group_has(monkeypatch: pytest.MonkeyPatch) -> None:
    """Meta tensors have no content, so whoever asks for a number in them fails."""
    started: list[tuple[int, ...]] = []

    class Silent(Bound):
        def __init__(self, kernel: Any, changing: tuple[str, ...], arguments: dict[str, Any], **options: Any) -> None:
            assert "stream" not in options

        def __call__(self, blocks: int, *numbers: int, stream: Any = None) -> None:
            started.append((blocks, *numbers))

    monkeypatch.setattr(expert_groups, "Bound", Silent)
    monkeypatch.setattr("dgx_monarch.engine.kernels.unpack.Bound", Silent)
    shape = cases.EXPERTS
    groups = Grouping(2, 4)
    room = GroupRoom.allocate(groups, shape, 256, torch.bfloat16, "meta")
    packed = SimpleNamespace(form="fp4", turn="none", gate_up_levels=None, down_levels=None)
    for name, rows, width in (("gate_up", 4096, 512), ("down", 512, 2048)):
        setattr(packed, name, torch.empty(256, rows, width // 2, dtype=torch.uint8, device="meta"))
        setattr(packed, f"{name}_blocks", torch.empty(256, rows, width // 16, dtype=torch.uint8, device="meta"))
        setattr(packed, f"{name}_scale", torch.empty(256, rows, device="meta"))
    table = expert_layout.TileTable(*(torch.empty(size, device="meta") for size in (500, 500, 500, 257)))
    weights = GroupedWeights(packed, room)  # type: ignore[arg-type]
    gate_up, down = expert_layout.tiles_bf16("bf16")
    weights.run_gate_up(None, gate_up, table, shape, {})
    weights.run_down(None, down, table, shape, {})
    assert len(started) == groups.launches(256)
    assert started[1] == (96, 0, 2) and started[255] == (96, 254, 256)  # two blocks of this tile on each of 48 units
    assert started[-1] == (48, 252, 256) and started[-2][1] == 252 * 512


class PaperStream:
    """A stream on paper: work waits in it until ``drain`` runs it, in the order in which it was queued."""

    def __init__(self, name: str, log: list[str]) -> None:
        self.name, self.log = name, log
        self.work: list[Callable[[], None]] = []
        self.side: list[PaperStream] = []
        self.order: Callable[[list[PaperStream]], PaperStream] = lambda ready: ready[0]

    def wait_stream(self, other: PaperStream) -> None:
        self.log.append(f"{self.name} waits for {other.name}")
        if other in self.side:  # the caller waits at the end of a stage: now everything runs, in some legal order
            every = [self, *self.side]
            while ready := [stream for stream in every if stream.work]:
                self.order(ready).work.pop(0)()
        else:  # a side stream starts after the caller's work, and the paper GPU has done that already
            assert not other.work


def two_streams(layer: Layer, patch: pytest.MonkeyPatch, order: Callable[[list[PaperStream]], PaperStream]
                ) -> list[str]:
    """Let the two buffers of a layer run on two streams on paper, mixed by ``order``."""
    log: list[str] = []
    mine, side = PaperStream("caller", log), PaperStream("side", log)
    mine.side, mine.order = [side], order
    assert layer.room is not None
    layer.room.side = (side,)
    usual = Bound.__call__

    def queue(self: Bound, blocks: int, *numbers: int, stream: Any = None) -> None:
        stream.work.append(lambda: usual(self, blocks, *numbers))

    patch.setattr(expert_groups, "_callers_stream", lambda space: mine)
    patch.setattr(Bound, "__call__", queue)
    return log


ORDERS: dict[str, Callable[[list[PaperStream]], PaperStream]] = {
    "caller first": lambda ready: ready[0], "side first": lambda ready: ready[-1],
    "mixed": lambda ready, source=random.Random(4): source.choice(ready)}  # type: ignore[misc]  # noqa: S311


@pytest.mark.parametrize("form", ("fp4-pass", "fast-from-fp4"))
@pytest.mark.parametrize("order", ORDERS)
def test_two_streams_may_run_in_any_order(order: str, form: str, whole: dict[str, torch.Tensor]) -> None:
    right, layer = full_result(form, whole), layer_of(form, Grouping(1, 2, 2))
    with pytest.MonkeyPatch.context() as patch:
        log = two_streams(layer, patch, ORDERS[order])
        assert kernel_bench.same_bytes(layer(), right)
    assert log == ["side waits for caller", "caller waits for side"] * 2 * SHAPE.heads  # gate and up, then down


@pytest.mark.parametrize("fault", ("one buffer for both streams", "the unpacking runs ahead of its stream"))
def test_a_buffer_that_is_overwritten_too_early_is_noticed(fault: str, whole: dict[str, torch.Tensor]) -> None:
    right, layer = full_result("fp4-pass", whole), layer_of("fp4-pass", Grouping(1, 2, 2))
    assert layer.room is not None
    with pytest.MonkeyPatch.context() as patch:
        two_streams(layer, patch, lambda ready: max(ready, key=lambda stream: len(stream.work)))
        if fault.startswith("one"):
            layer.room.spaces = (layer.room.spaces[0],) * 2
        else:
            queue = Bound.__call__

            def early(self: Bound, blocks: int, *numbers: int, stream: Any = None) -> None:
                queue(self, blocks, *numbers, stream=stream)
                if len(numbers) == 1 and len(stream.work) > 1:  # an unpacking goes before the product it must wait for
                    stream.work.insert(-2, stream.work.pop())

            patch.setattr(Bound, "__call__", early)
        assert not kernel_bench.same_bytes(layer(), right)


def test_the_caller_waits_for_the_side_stream_after_an_error_too() -> None:
    log: list[str] = []
    mine, side = PaperStream("caller", log), PaperStream("side", log)
    mine.side = [side]
    room = GroupRoom(Grouping(1, 1, 2), (torch.empty(4), torch.empty(4)), (side,))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(expert_groups, "_callers_stream", lambda space: mine)
        with pytest.raises(KeyError), room.streams() as streams:
            assert streams == (mine, side)
            raise KeyError
    assert log == ["side waits for caller", "caller waits for side"]


@pytest.mark.parametrize("form", ("fp4-pass", "int8-inside", "fast"))
def test_slots_of_every_kind_may_hold_the_packed_weights(form: str, whole: dict[str, torch.Tensor]) -> None:
    from dgx_monarch.engine.weights import buffers

    layer = layer_of(form, Grouping(2, 4), weights_in="system")
    with pytest.MonkeyPatch.context() as patch:  # the slots now count as pinned, which needs a GPU to be true
        patch.setattr(buffers, "_PINNED", {slot.address: slot.nbytes for slot in layer.slots})
        assert layer.slots and kernel_bench.same_bytes(layer(), full_result(form, whole))
        with pytest.raises(buffers.BufferMemoryError):
            if layer.buffers is not None:
                experts_bf16.run_piece(layer.inputs, layer.choice, layer.share, layer.packed.inside(), layer.buffers,
                                       layer.out, shape=SHAPE, setting=cases.GATE)
            else:
                assert layer.whole_buffers is not None
                experts_int8.run_piece(layer.inputs, layer.choice, layer.share, layer.packed.whole("none"),
                                       layer.whole_buffers, layer.out, shape=SHAPE, setting=cases.GATE)
    layer.close()
    assert LayerCase(form, 1, 1, "even", 0, groups=Grouping(), weights_in="pinned").groups is not None
    assert not experts_bf16.CARD_GROUPS.rereads_weights and not experts_int8.CARD_TURNED_GROUPS.rereads_weights


def test_what_has_no_sense_is_refused() -> None:
    for wrong in ({"gate_up": 0}, {"down": 0}, {"buffers": 3}):
        with pytest.raises(ValueError, match=r"group needs|one buffer or two"):
            Grouping(**wrong)
    for form in set(expert_layer.FORMS) - set(GROUPED):
        with pytest.raises(ValueError, match="no separate unpacking"):
            LayerCase(form, 1, 1, "even", 0, groups=Grouping())
    small = ExpertShape(width=256, hidden=256, experts_per_head=2, chosen=1, heads=1)
    wide, whole_numbers = (GroupRoom.allocate(Grouping(), small, 2, kind, "cpu") for kind in
                           (torch.bfloat16, torch.int8))
    packed = {kind: cases.packed_heads(kind, small, 1, 1, "cpu").inside() for kind in ("bf16", "fp4", "w4a8", "int8")}
    for kind, room, word in (("bf16", wide, "no unpacking"), ("w4a8", wide, "as INT8"),
                             ("fp4", whole_numbers, "new scales")):
        with pytest.raises(ValueError, match=word):
            GroupedWeights(packed[kind], room)
    rounding = GroupRoom.allocate(Grouping(), small, 2, torch.int8, "cpu", rounds=True)
    nothing: Any = None
    with pytest.raises(ValueError, match="changes their numbers"):
        experts_bf16.run_piece(nothing, nothing, nothing, GroupedWeights(packed["fp4"], rounding), nothing, nothing,
                               shape=small, setting=cases.GATE)
    with pytest.raises(ValueError, match="room for INT8"):
        experts_int8.run_piece(nothing, nothing, nothing, GroupedWeights(packed["int8"], wide), nothing, nothing,
                               shape=small, setting=cases.GATE)
    with pytest.raises(ValueError, match="BF16 or as INT8"):
        GroupRoom.allocate(Grouping(), small, 2, torch.float32, "cpu")


@pytest.mark.parametrize("fast", (False, True), ids=("16-bit", "8-bit"))
def test_grouped_weights_or_a_room_of_other_sizes_never_reach_a_kernel(fast: bool) -> None:
    """The same rule as for weights that are read whole: a kernel gets bare addresses and would read past the end."""
    def reached(*given: Any, **options: Any) -> None:
        raise AssertionError("a kernel was started")

    shape = replace(SHAPE, experts_per_head=2, chosen=1, heads=1)
    module: Any = experts_int8 if fast else experts_bf16
    form, kind = ("fast-from-fp4", torch.int8) if fast else ("fp4-pass", torch.bfloat16)
    layer = Layer(LayerCase(form, 10, 1, "even", 5, shape=shape), "cpu")
    packed, buffers = layer.packed.inside(), layer.buffers or layer.whole_buffers
    room = GroupRoom.allocate(Grouping(), shape, 2, kind, "cpu", rounds=fast)

    def run(weights: Any = packed, held: GroupRoom = room) -> None:
        module.run_piece(layer.inputs, layer.choice, layer.share, GroupedWeights(weights, held), buffers, layer.out,
                         shape=shape, setting=cases.GATE)

    with pytest.MonkeyPatch.context() as patch:
        for place in (experts_bf16, experts_int8):
            patch.setattr(place, "launch", reached)
        patch.setattr(Bound, "__call__", reached)
        with pytest.raises(AssertionError, match="was started"):
            run()
        for name in ("gate_up", "gate_up_blocks", "gate_up_scale", "down", "down_blocks", "down_scale"):
            with pytest.raises(ValueError, match=f"{name} must be"):
                run(replace(packed, **{name: getattr(packed, name)[:1]}))
        with pytest.raises(ValueError, match="experts of another size"):
            run(held=GroupRoom.allocate(Grouping(), replace(shape, hidden=128), 2, kind, "cpu", rounds=fast))
        if fast:
            with pytest.raises(ValueError, match="pieces of another size"):
                run(held=GroupRoom.allocate(Grouping(), shape, 1, kind, "cpu", rounds=True))


def test_a_bound_kernel_takes_only_its_own_numbers() -> None:
    from dgx_monarch.engine.kernels import unpack

    weights, out = torch.arange(128 * 256).remainder(200).to(torch.int8).view(128, 256), torch.zeros(64, 256)
    one = unpack.opening("int8", weights, None, None, "none", torch.empty(0), out.to(torch.int8), torch.empty(0))
    bound = one.bound()
    bound(one.blocks(64), 64)
    assert torch.equal(one.arguments["wide"], weights[64:])
    for numbers in ((), (1, 2), (-1,), (1 << 31,)):
        with pytest.raises(ValueError, match="INT32"):
            bound(1, *numbers)
    with pytest.raises(ValueError, match="free arguments"):
        Bound(one.kernel, ("wide",), one.arguments)
    with pytest.raises(ValueError, match="multiple"):
        one.blocks(33)


class Clock:
    """The parts of a bench that ``check_numbers`` needs, on the CPU."""

    device = "cpu"

    def __init__(self) -> None:
        self.marks: list[kernel_bench.Mark] = []

    def clean(self) -> None:
        pass

    def result(self, case: str, settings: Any, marks: list[kernel_bench.Mark], **rest: Any) -> None:
        self.marks += marks


@pytest.mark.parametrize("form", [form for form in GROUPED if form != "fast-from-fp4"])
def test_the_bench_checks_grouped_numbers_against_the_plain_twin(form: str) -> None:
    bench = Clock()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(expert_runs, "EDGE_ROWS", (0, 1, 0, 129, 7))
        patch.setattr(cases, "EXPERTS", replace(cases.EXPERTS, width=256, hidden=256))
        case = LayerCase(form, 1, 1, "even", 0)
        expert_runs.check_numbers(bench, form, *case.tiles, 3, groups=Grouping(2, 4))  # type: ignore[arg-type]
    (mark,) = bench.marks
    assert mark.passed
