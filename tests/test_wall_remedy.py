"""Every memory check with no slab rescue names what would fit, in figures its own price admits.

An FSDP shard build, a LoRA stack's read and a comfy-managed load used to end at
the shortfall on the fleet card, and the first two in the Worker as well. The
sizes a refusal names are taken back to the price that refused. CPU only:
sparse files and stated readings, the Worker's own quote, the driver's own check
of the reply and its decision.
"""
from __future__ import annotations

import json
import re
import struct

import pytest

from dgx_monarch import box_names, capacity_agreement, capacity_fit, capacity_measurements, mesh_safety, residency_mode
from dgx_monarch.actor import capacity_quote as cq
from dgx_monarch.actor import store_residency
from dgx_monarch.adapters import fsdp as fsdp_adapter
from dgx_monarch.capacity_agreement import FleetCapacityError, RankAnswer
from dgx_monarch.capacity_question import Load, Question
from dgx_monarch.memory_amounts import shortfall_gib

GIB = 1 << 30
NAME = "model.safetensors"
FLOOR = capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES


def _request(path, *, fsdp=False, managed=False):
    """What the Worker's quote and its own first check are both asked."""
    return {
        "path": str(path), "unet_name": NAME, "model_options": {}, "slab_weights": "auto", "slab_capable_path": True,
        "lora_low_rss": True, "fsdp_launch": fsdp, "blocked_reason": "", "world": 2, "authoritative_slab_retry": False,
        "memoized_family": lambda _path: None, "vouched_families": frozenset(), "compile_dit": lambda: False,
        "comfy_managed": lambda: managed}


def _checkpoint(path, size, dtype):
    """A file of ``size`` bytes with a readable header and no data on disk."""
    width = 2 if dtype == "BF16" else 1
    header = json.dumps({"blocks.0.weight": {
        "dtype": dtype, "shape": [1, (size - 128) // width],
        "data_offsets": [0, (size - 128) // width * width]}}).encode()
    header += b" " * (120 - len(header))
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header)) + header)
        handle.truncate(size)


@pytest.fixture
def quoted(monkeypatch, tmp_path):
    """The Worker's row for a load, after the wire and the driver's check of it."""
    path = tmp_path / NAME

    def ask(size, room, *, fsdp=False, managed=False, pinned=False, dtype="BF16"):
        _checkpoint(path, size, dtype)
        for module in (mesh_safety, fsdp_adapter):
            monkeypatch.setattr(module, "gpu_is_integrated", lambda: True)
            monkeypatch.setattr(module, "mem_available_bytes", lambda: room)
        row = cq.price(**_request(path, fsdp=fsdp, managed=managed), pinned_staging=pinned)
        question = Question((Load("cond", NAME, False, False),), 2, fsdp, managed, True,
                            residency_mode.MODE_COMFY_MANAGED if managed else "auto", False, False)
        wire = json.loads(json.dumps(row.to_row(), allow_nan=False))
        parsed, = capacity_measurements.read_prices({"setup": True, "rank": 0, "world": 2}, [wire], question)
        return parsed

    ask.path = path
    return ask


def _card(*rows):
    answers = [RankAnswer(rank, "", (row,), box=box)
               for rank, (row, box) in enumerate(zip(rows, (box_names.HEAD, box_names.SIBLING), strict=True))]
    with pytest.raises(FleetCapacityError) as raised:
        capacity_agreement.decide(answers, 2, unet_name=NAME)
    text = " ".join(str(raised.value).split())
    assert "What would fit: " in text, text
    return text.split("What would fit: ", 1)[1].split(" This refusal", 1)[0]


def _named(text, before):
    found = re.search(re.escape(before) + r" ([0-9.]+) GiB", text)
    assert found, text
    return float(found.group(1))


@pytest.mark.parametrize("dtype", ["BF16", "I64"], ids=["streamed", "unproven"])
def test_a_shard_build_names_only_files_its_own_price_admits(quoted, dtype):
    """A streamed file costs 0.58 of its size on a pair and a direct one 1.2, so half the bytes
    in fp8 can need more memory. Advice to quantize led to a second refusal."""
    room = 38 * GIB
    row = quoted(60 * GIB, room, fsdp=True, dtype=dtype)
    assert row.verdict == cq.VERDICT_REFUSE and row.blocker is None
    text = _card(row, quoted(60 * GIB, 200 * GIB, fsdp=True, dtype=dtype))
    assert text.startswith(f"{shortfall_gib(-row.measured['headroom_bytes'])} GiB more free memory")

    quantized = _named(text, "a supported fp8 or int8 file of at most")
    assert capacity_fit.fsdp_required_bytes(int(quantized * GIB), 2, "fp8") <= room
    assert capacity_fit.fsdp_required_bytes(int((quantized + 0.2) * GIB), 2, "fp8") > room
    assert capacity_fit.fsdp_required_bytes(30 * GIB, 2, "fp8") > room and quantized < 30  # half of the file
    if dtype == "BF16":
        same = _named(text, "a smaller file in the same precision, at most")
        assert quoted(int(same * GIB), room, fsdp=True).verdict == cq.VERDICT_FITS
        assert quoted(int((same + 0.2) * GIB), room, fsdp=True).verdict == cq.VERDICT_REFUSE
    else:
        assert "same precision" not in text


@pytest.mark.parametrize("readings", [(30, 30, 30), (30, 60), (60, 30, 30), (30, 30, None), (30, 30, 60)],
                         ids=["one reading", "memory came back", "memory fell", "no last reading",
                              "memory came back late"])
def test_the_workers_first_check_of_a_shard_build_names_the_figures_of_the_fleet_card(quoted, monkeypatch, readings):
    """Memory can fall after the fleet agreed, and this check then answers first. It ended at the
    sharding check's own words, or at the shortfall where that check's second reading fits. Where
    that reading is the lower one, the figures were still those of the reading before it."""
    text = _card(quoted(60 * GIB, 30 * GIB, fsdp=True), quoted(60 * GIB, 200 * GIB, fsdp=True))
    _checkpoint(quoted.path, 60 * GIB, "BF16")
    left = iter(readings)
    monkeypatch.setattr(fsdp_adapter, "mem_available_bytes", lambda: None if (room := next(left)) is None else room * GIB)
    with pytest.raises(mesh_safety.StockLoadCapacityError) as wall:
        store_residency.resolve(**_request(quoted.path, fsdp=True))
    said = " ".join(str(wall.value).split())
    assert ("GiB short. What would fit: " in said) is (readings == (30, 60)), said
    assert said.endswith(f". What would fit: {text} See docs/TROUBLESHOOTING.md #53."), said


@pytest.mark.parametrize("pinned", [False, True], ids=["one copy", "pinned staging"])
def test_a_managed_fleet_card_says_what_the_workers_own_wall_says(quoted, monkeypatch, pinned):
    room = (80 if pinned else 62) * GIB
    row = quoted(60 * GIB, room, managed=True, pinned=pinned)
    text = _card(row, quoted(60 * GIB, 200 * GIB, managed=True, pinned=pinned))
    assert ("remove comfy_managed from cluster.toml" in text) is pinned
    size = _named(text, "a pruned or quantized file of at most")
    assert quoted(int(size * GIB), room, managed=True, pinned=pinned).verdict == cq.VERDICT_FITS

    _checkpoint(quoted.path, 60 * GIB, "BF16")
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: room)
    with pytest.raises(mesh_safety.StockLoadCapacityError) as wall:
        store_residency.preload_capacity_check(
            store_residency.ResidencyDecision(False, cq.RUNG_COMFY_MANAGED, "reason", False),
            str(quoted.path), NAME, {}, preflight=lambda *_: None, pinned_staging=pinned)
    assert text.rstrip(".") in " ".join(str(wall.value).split())


def _read(files, room):
    required = files + FLOOR
    return dict(capacity_fit.preflight_wall_measured(60 * GIB, room, required, required <= room), stack_read_bytes=files)


def test_a_stack_read_names_the_files_that_would_fit():
    from dgx_monarch.actor import wall_remedy

    text = wall_remedy.stack_read(_read(20 * GIB, 17 * GIB))
    assert text.startswith("8.0 GiB more free memory")
    files = int(_named(text, "a LoRA stack whose files come to at most") * GIB)
    assert _read(files, 17 * GIB)["fits"] and not _read(files + GIB // 5, 17 * GIB)["fits"]


@pytest.mark.parametrize("room", [0, 3 * GIB, FLOOR, -2 * GIB])
def test_below_the_host_floor_only_memory_is_offered(room):
    """No file is small enough there, and "at most 0.0 GiB" is no advice."""
    from dgx_monarch.actor import wall_remedy

    managed = capacity_fit.preflight_wall_measured(60 * GIB, room, 60 * GIB + FLOOR, False)
    build = capacity_fit.preflight_wall_measured(
        60 * GIB, room, capacity_fit.fsdp_required_bytes(60 * GIB, 2, "bf16"), False)
    for text in (wall_remedy.stack_read(_read(20 * GIB, room)), wall_remedy.managed(managed),
                 wall_remedy.shard_build(build)):
        assert "GiB more free memory" in text
        assert "at most" not in text and " or " not in text and "slab" not in text


@pytest.mark.parametrize("short", [int(5.04 * GIB), int(0.06 * GIB), 5 * GIB])
def test_freeing_the_memory_a_wall_names_is_enough(short):
    from dgx_monarch.actor import wall_remedy

    text = wall_remedy.stack_read(capacity_fit.preflight_wall_measured(20 * GIB, 40 * GIB, 40 * GIB + short, False))
    assert float(text.split(" GiB more")[0]) * GIB >= short


def test_a_refusal_whose_second_reading_fits_names_no_larger_file():
    """The sharding check reads memory for itself, so a row can refuse with room in its block."""
    from dgx_monarch.actor import wall_remedy

    required = capacity_fit.fsdp_required_bytes(60 * GIB, 2, "bf16")
    text = wall_remedy.shard_build(capacity_fit.preflight_wall_measured(60 * GIB, required + 9 * GIB, required, False))
    assert text.startswith("a little more free memory")
    assert _named(text, "a smaller file in the same precision, at most") < 60


def test_a_row_these_checks_did_not_price_gets_no_words_from_them():
    from dgx_monarch.actor import wall_remedy

    stock = capacity_fit.StockFit(False, True, 60 * GIB, 50 * GIB)
    slab = capacity_fit.SlabFit(False, True, 60 * GIB, 50 * GIB, FLOOR)
    for row in (cq.RankPrice(cq.VERDICT_REFUSE, cq.RUNG_STOCK_FITS, measured=dict(stock.measured())),
                cq.RankPrice(cq.VERDICT_REFUSE, cq.RUNG_EXPLICIT, use_slab=True, slab_measured=dict(slab.measured())),
                cq.RankPrice(cq.VERDICT_REFUSE, cq.RUNG_STOCK_FITS)):
        assert wall_remedy.for_row(row) == ""
