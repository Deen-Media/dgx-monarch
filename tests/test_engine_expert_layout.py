"""Row order, tile table and block arithmetic of the expert kernels, run on the CPU."""
from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from benchmark.engine import expert_layer, loads
from benchmark.engine import kernel_cases as cases

from dgx_monarch.engine.kernels import expert_layout as layout
from dgx_monarch.engine.kernels import experts_bf16, experts_int8, packing, plain, unpack
from dgx_monarch.engine.kernels.expert_layout import Tile
from dgx_monarch.engine.kernels.experts_bf16 import PieceBuffers, Weights
from dgx_monarch.engine.kernels.experts_int8 import Int8Weights

EDGE_ROWS = (0, 1, 127, 128, 129, 0, 300)


def one_choice(counts: tuple[int, ...], seed: int = 1) -> torch.Tensor:
    """A choice ``[1, tokens, 1]`` that gives each expert exactly its count."""
    each = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    return each[torch.randperm(each.numel(), generator=torch.Generator().manual_seed(seed))][None, :, None].int()


def test_sizes_match_the_plan() -> None:
    shape = cases.EXPERTS
    assert shape.rows(72_547) == 4_643_008 and shape.rows(30_737) == 1_967_168
    assert shape.flop_per_row == 6_291_456
    piece = PieceBuffers.planned_bytes(shape, shape.rows(72_547, 1), 0)  # the plan has 3.3 with a copy of the rows
    assert piece == shape.rows(72_547, 1) * (2 * (2048 + 512) + 8) and piece / 2**30 == pytest.approx(2.8, abs=0.05)


def test_rows_are_sorted_by_expert_and_found_again() -> None:
    choice = loads.make_choice("uneven", 2, 640, 128, 4, seed=3)
    plan = layout.order_rows(choice, 128)
    flat = (choice + torch.tensor([0, 128])[:, None, None]).reshape(-1, 4)
    for rank in range(4):
        where = plan.position[:, rank].contiguous()
        assert torch.equal(plan.source[where], torch.arange(1280))
        assert torch.equal(torch.searchsorted(plan.offsets, where, right=True) - 1, flat[:, rank])
    for expert in range(256):
        rows = plan.source[plan.offsets[expert]:plan.offsets[expert + 1]]
        assert rows.numel() == (flat == expert).sum() and (rows.diff() > 0).all()


@pytest.mark.parametrize("tile_rows", (32, 64, 128))
def test_tiles_start_at_each_expert_and_cover_every_row_once(tile_rows: int) -> None:
    plan = layout.order_rows(one_choice(EDGE_ROWS), len(EDGE_ROWS))
    bound = layout.tile_bound(sum(EDGE_ROWS), len(EDGE_ROWS), tile_rows)
    table = layout.tile_table(plan.offsets, tile_rows, bound)
    seen = torch.zeros(sum(EDGE_ROWS), dtype=torch.int32)
    for expert, first, count in zip(table.expert.tolist(), table.first.tolist(), table.count.tolist(), strict=True):
        seen[first:first + count] += 1
        if count:
            start, stop = plan.offsets[expert].item(), plan.offsets[expert + 1].item()
            assert start <= first and first + count <= stop and (first - start) % tile_rows == 0
    assert (seen == 1).all()
    assert int((table.count > 0).sum()) == sum(-(-rows // tile_rows) for rows in EDGE_ROWS)


def test_the_tile_bound_holds_for_the_worst_load() -> None:
    counts = tuple(64 * number + 1 for number in range(9))
    plan = layout.order_rows(one_choice(counts), len(counts))
    bound = layout.tile_bound(sum(counts), len(counts), 64)
    assert layout.tile_table(plan.offsets, 64, bound).count.sum() == sum(counts)


def test_a_piece_of_two_heads_gives_each_expert_the_tiles_it_has_alone() -> None:
    choice = loads.make_choice("uneven", 2, 512, 128, 4, seed=5)
    both = layout.order_rows(choice, 128)
    table = layout.tile_table(both.offsets, 64, layout.tile_bound(4096, 256, 64))
    for head in (0, 1):
        alone = layout.order_rows(choice[head:head + 1], 128)
        single = layout.tile_table(alone.offsets, 64, layout.tile_bound(2048, 128, 64))
        kept = single.count > 0
        mine = (table.expert // 128 == head) & (table.count > 0)
        assert torch.equal(table.expert[mine] - 128 * head, single.expert[kept])
        assert torch.equal(table.count[mine], single.count[kept])
        assert torch.equal(both.source[table.first[mine]] - 512 * head, alone.source[single.first[kept]])


def test_every_result_cell_is_written_by_one_block() -> None:
    written = torch.zeros(6, 2048, dtype=torch.int32)
    for tile in (*layout.GATE_UP_BF16, *layout.GATE_UP_INT8, *layout.GATE_UP_INT8_TURNED):
        written.zero_()
        for block in range(6 * 2048 // tile.cols):
            row_tile, column = layout.block_place(block, 2048, tile.cols)
            written[row_tile, column:column + tile.cols] += 1
        assert (written == 1).all()


def run_blocks(rows: torch.Tensor, table: layout.TileTable, weights: torch.Tensor, tile: Tile) -> torch.Tensor:
    """A product as the blocks of a kernel do it: flat cell numbers, unmasked loads, masked stores."""
    _, outputs, width = weights.shape
    flat, source = weights.reshape(-1), rows.reshape(-1)
    result = torch.full((rows.shape[0], outputs), float("nan"))
    for block in range(table.expert.numel() * (outputs // tile.cols)):
        row_tile, column = layout.block_place(block, outputs, tile.cols)
        count, first = int(table.count[row_tile]), int(table.first[row_tile])
        if count == 0:
            continue
        total = torch.zeros(tile.rows, tile.cols)
        for step in range(0, width, tile.inner):
            inner = torch.arange(step, step + tile.inner)
            data = source[(first + torch.arange(tile.rows))[:, None] * width + inner[None]]
            cell = layout.weight_cell(int(table.expert[row_tile]), column, 0, outputs, width)
            total += data @ flat[cell + torch.arange(tile.cols)[:, None] * width + inner[None]].T
        result[first:first + count, column:column + tile.cols] = total[:count]
    return result


def test_blockwise_arithmetic_equals_the_plain_piece() -> None:
    """The whole piece with the kernels' indices, small sizes, two heads and uneven rows."""
    shape = replace(cases.EXPERTS, width=32, hidden=64, experts_per_head=24, chosen=2, heads=2)
    source = torch.Generator().manual_seed(7)
    choice = loads.make_choice("even", 2, 90, 24, 2, seed=8)
    choice[0, :40, 0], choice[0, :40, 1] = 3, 4  # two full experts and some that lose rows
    share = loads.make_share(choice, 9)
    inputs = torch.randn(2, 90, 32, generator=source)
    gate_up = torch.randn(48, 128, 32, generator=source) * 0.5
    down = torch.randn(48, 32, 64, generator=source) * 0.1
    plan = layout.order_rows(choice, 24)
    gathered = torch.cat((inputs.reshape(-1, 32)[plan.source], torch.zeros(16, 32)))
    tile = Tile(16, 32, 16, 3, 4)
    table = layout.tile_table(plan.offsets, 16, layout.tile_bound(shape.rows(90), 48, 16))
    wide = run_blocks(gathered, table, gate_up, tile)
    middle = plain.clamped_gate(*wide.chunk(2, dim=-1), cases.GATE)
    assert not middle[:360].isnan().any() and middle[360:].isnan().all()
    results = run_blocks(middle.nan_to_num(), table, down, tile)
    total = torch.zeros(180, 32)
    for rank in range(2):
        total += share.reshape(-1, 2)[:, rank, None] * results[plan.position[:, rank]]
    truth = plain.piece_plain(inputs, choice, share, gate_up, down, cases.GATE)
    assert torch.allclose(total.reshape(2, 90, 32), truth, atol=1e-4)


def test_every_candidate_tile_fits_and_bad_ones_are_refused() -> None:
    for tiles, size, paired in ((layout.GATE_UP_BF16, 2, True), (layout.GATE_UP_BF16_TURNED, 2, True),
                                (layout.DOWN_BF16, 2, False), (layout.GATE_UP_INT8, 1, True),
                                (layout.GATE_UP_INT8_TURNED, 1, True), (layout.DOWN_INT8, 1, False)):
        for tile in tiles:
            tile.check(size, paired, 512 if paired else 2048, 2048 if paired else 512)
            assert tile.sums_per_thread(paired) <= 128
    assert all(tile.cols == 256 for tile in layout.GATE_UP_BF16_TURNED + layout.GATE_UP_INT8_TURNED)
    with pytest.raises(ValueError, match="shared memory"):
        Tile(128, 128, 64, 4, 8).check(2, True, 512, 2048)
    with pytest.raises(ValueError, match="divide"):
        Tile(128, 96, 64, 2, 8).check(2, True, 512, 2048)


def test_cuts_lie_on_the_grid_and_near_the_middle() -> None:
    assert layout.cut_rows(30_737) == 15_360 and layout.cut_rows(94_302) % 128 == 0
    for total in (30_737, 72_547, 94_302):
        cut = layout.cut_rows(total)
        assert cut % 128 == 0 and abs(total - 2 * cut) <= 128
    assert layout.cut_rows(50) == 0


def test_weight_forms_refuse_what_does_not_belong_together() -> None:
    one, levels = torch.zeros(1), (torch.zeros(1, 2, 16), torch.zeros(1, 16))
    for form, extra in (("fp4", ()), ("w4a8", (one, one)), ("int8", (one, one)), ("fp4", (one, one, *levels))):
        with pytest.raises(ValueError, match="block scales"):
            Weights(form, one, one, one, one, *extra)
    with pytest.raises(ValueError, match="stay turned"):
        Weights("bf16", one, one, one, one, turn="regular")
    with pytest.raises(ValueError, match="unknown turn"):
        Weights("int8", one, one, one, one, turn="hadamard")
    with pytest.raises(ValueError, match="unknown weight form"):
        Weights("int4", one, one, one, one)
    assert Weights("w4a8", one, one, one, one, one, one, *levels, turn="regular").form == "w4a8"
    assert Int8Weights(one, one, one, one, "regular", one, one, *levels).form == "w4a8"
    for turn, tables, word in (("none", levels, "always turned"), ("sylvester", levels, "always turned"),
                               ("regular", (levels[1], levels[1]), "16 levels"),
                               ("regular", (levels[0].double(), levels[1]), "16 levels"),
                               ("regular", (torch.zeros(1, 1, 16).expand(1, 2, 16), levels[1]), "of its own")):
        with pytest.raises(ValueError, match=word):
            Weights("w4a8", one, one, one, one, one, one, *tables, turn=turn)
        with pytest.raises(ValueError, match=word):
            Int8Weights(one, one, one, one, turn, one, one, *tables)
    with pytest.raises(ValueError, match="level tables"):
        Int8Weights(one, one, one, one, "regular", one, one)


@pytest.mark.parametrize("fast", (False, True), ids=("16-bit", "8-bit"))
def test_a_piece_of_other_sizes_never_reaches_a_kernel(fast: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """A kernel gets bare addresses: with a tensor that is too small it would read or write somebody else's memory."""
    def reached(*given: object, **options: object) -> None:
        raise AssertionError("a kernel was started")

    for module in (experts_bf16, experts_int8):
        monkeypatch.setattr(module, "launch", reached)
    shape = replace(cases.EXPERTS, width=256, hidden=512, experts_per_head=2, chosen=1, heads=2)
    good = {"inputs": torch.zeros(2, 10, 256, dtype=torch.bfloat16), "choice": torch.zeros(2, 10, 1, dtype=torch.int32),
            "share": torch.ones(2, 10, 1), "out": torch.zeros(2, 10, 256)}
    packed = cases.packed_heads("int8", shape, 2, 1, "cpu")
    weights = packed.whole("none") if fast else replace(packed.inside(), turn="none")
    tiles = expert_layer.LayerCase("fast" if fast else "bf16", 1, 1, "even", 0).tiles

    def run(tokens: int = 10, room: layout.ExpertShape = shape, held: object = weights, spare: int = 128,
            **changed: torch.Tensor) -> None:
        given = {**good, **changed}
        if fast:
            whole = experts_int8.Int8Buffers.allocate(room, tokens, 2, spare, tiles[0].cols, "cpu")
            experts_int8.run_piece(given["inputs"], given["choice"], given["share"], held, whole, given["out"], *tiles,
                                   shape=shape, setting=cases.GATE)
        else:
            piece = PieceBuffers.allocate(room, 2 * tokens, spare, "cpu")
            experts_bf16.run_piece(given["inputs"], given["choice"], given["share"], held, piece, given["out"], *tiles,
                                   shape=shape, setting=cases.GATE)

    with pytest.raises(AssertionError, match="was started"):
        run()
    for name, wrong in (("inputs", good["inputs"][:, :9]), ("inputs", good["inputs"].float()),
                        ("share", good["share"][:1]), ("out", good["out"][..., :128]),
                        ("out", torch.zeros(2, 256, 10).transpose(1, 2))):
        with pytest.raises(ValueError, match=f"{name} must be"):
            run(**{name: wrong})
    for name in ("gate_up", "gate_up_scale", "down", "down_scale"):
        with pytest.raises(ValueError, match=f"{name} must be"):
            run(held=replace(weights, **{name: getattr(weights, name)[:3]}))
    with pytest.raises(ValueError, match="too small"):
        run(tokens=9)
    if fast:  # the routed rows fit, and the rounded inputs do not
        with pytest.raises(ValueError, match="too small for these tokens"):
            run(tokens=9, spare=130)
    with pytest.raises(ValueError, match="another size"):
        run(room=replace(shape, width=512))


def test_a_pass_over_other_sizes_never_reaches_a_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    def reached(*given: object, **options: object) -> None:
        raise AssertionError("a kernel was started")

    monkeypatch.setattr(unpack, "launch", reached)
    wide, codes, blocks = torch.zeros(64, 256, dtype=torch.bfloat16), torch.zeros(64, 128, dtype=torch.uint8), torch.zeros(
        64, 16, dtype=torch.uint8)
    whole, scale = torch.zeros(64, 256, dtype=torch.int8), torch.ones(64)
    for word, wrong in (
            ("weights must hold", lambda: unpack.widen("fp4", codes[:32], blocks, wide)),
            ("weights must hold", lambda: unpack.widen("int8", codes, None, wide)),
            ("block_scales must hold", lambda: unpack.widen("fp4", codes, blocks[:, :8], wide)),
            ("need block scales", lambda: unpack.widen("w4a8", codes, None, whole, torch.zeros(1, 16))),
            ("levels must hold", lambda: unpack.widen("w4a8", codes, blocks, whole, torch.zeros(1, 17))),
            ("multiple of 256", lambda: unpack.widen("fp4", codes[:, :64], blocks[:, :8], wide[:, :128].contiguous())),
            ("weights must hold", lambda: unpack.turn_back(whole[:32], scale, wide)),
            ("cannot be turned", lambda: unpack.turn_inputs(wide, wide[:32])),
            ("packed must hold", lambda: unpack.round_fp4("fp4", codes[:32], blocks, scale, whole, scale)),
            ("out_scale must hold", lambda: unpack.round_fp4("fp4", codes, blocks, scale, whole, scale[:32]))):
        with pytest.raises(ValueError, match=word):
            wrong()


def test_made_up_weights_are_close_to_the_dense_ones_in_every_form() -> None:
    shape = replace(cases.EXPERTS, width=256, hidden=256, experts_per_head=2, chosen=1, heads=1)
    gate_up, down = cases.dense_experts(shape, 2, 3, "cpu")
    for form, least in (("bf16", 50), ("fp4-pass", 12), ("int8-pass", 35)):
        made = cases.weights_from_dense(form, gate_up, down)
        assert made.form == "bf16"
        for wide, scale, truth in ((made.gate_up, made.gate_up_scale, gate_up), (made.down, made.down_scale, down)):
            assert plain.snr_db(wide.float() * scale[..., None], truth) > least
    inside = cases.weights_from_dense("fp4-inside", gate_up, down)
    assert inside.gate_up_blocks is not None
    assert torch.equal(packing.widen_fp4(inside.gate_up, inside.gate_up_blocks),
                       cases.weights_from_dense("fp4-pass", gate_up, down).gate_up)
    for form in ("w4a8-pass", "fast-w4a8-pass"):
        whole = (cases.whole_from_dense if form.startswith("fast") else cases.weights_from_dense)(form, gate_up, down)
        assert whole.form == "int8" and whole.turn == "regular"
        for packed, scale, truth in ((whole.gate_up, whole.gate_up_scale, gate_up),
                                     (whole.down, whole.down_scale, down)):
            assert plain.snr_db(packing.turn(packed * scale[..., None]), truth) > 15


@pytest.mark.parametrize("kind", ("bf16", "int8", "fp4", "w4a8"))
def test_packed_heads_take_the_planned_bytes(kind: str) -> None:
    shape = replace(cases.EXPERTS, width=256, hidden=256, experts_per_head=4, heads=2)
    packed = cases.packed_heads(kind, shape, 2, 1, "cpu")
    assert sum(part.numel() * part.element_size() for part in packed.tensors.values()) == cases.packed_bytes(
        kind, shape, 2)
    assert packed.part(4, 4).gate_up.shape[0] == 4


@pytest.mark.parametrize("form", tuple(expert_layer.FORMS))
def test_a_layer_allocates_what_its_case_plans(form: str) -> None:
    shape = replace(cases.EXPERTS, experts_per_head=24, heads=2)
    case = expert_layer.LayerCase(form, 64, 2, "even", 1, shape=shape)
    layer, memory = expert_layer.Layer(case, "cpu"), case.memory()
    piece = layer.whole_buffers or layer.buffers
    assert piece is not None
    assert sum(part.numel() * part.element_size() for part in vars(piece).values() if part is not None) == memory["piece"]
    assert layer.inputs.numel() * 2 == memory["inputs"] and layer.out.numel() * 4 == memory["results"]
    assert (layer.choice.numel() + layer.share.numel()) * 4 == memory["choice and share"]
    old = replace(case, gathered=True)
    copied = expert_layer.Layer(old, "cpu")
    other = copied.whole_buffers or copied.buffers
    assert other is not None and not hasattr(piece, "gathered") and hasattr(other, "gathered")
    assert sum(part.nbytes for part in vars(other).values()) == old.memory()["piece"] > memory["piece"]
    if layer.wide is not None:
        assert sum(part.nbytes for part in vars(layer.wide).values()) == memory["unpacked"]
