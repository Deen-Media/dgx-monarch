"""The Layer Rig's arithmetic, its loads and verdicts, and one tiny rig on the CPU."""
from __future__ import annotations

import itertools
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.engine import (  # noqa: E402
    a01_drive,
    a02_drive_busy,
    a07_cable,
    a08_layer_rig,
    guard,
    kernel_table,
    lanes,
    loads,
    machine,
    rig,
)
from benchmark.engine.shapes import (  # noqa: E402
    GIB,
    LIMIT,
    SHAPES,
    WAITING,
    RigShape,
    clip_seconds,
    half_of,
    result_table,
    trial_file,
    verdict,
)

from dgx_monarch.engine.weights import testfile  # noqa: E402
from dgx_monarch.engine.weights.buffers import BufferMemoryError, HostBuffer  # noqa: E402
from dgx_monarch.engine.weights.reader import DirectFile, make_backend  # noqa: E402

HIGH, STANDARD = SHAPES["720p6s-high"], SHAPES["540p-standard"]


def test_the_layer_sizes_are_those_of_the_plan():
    assert HIGH.layer_bytes == 6_480_199_680
    assert STANDARD.layer_bytes == round(3.375 * GIB)
    assert HIGH.streamed == 31 and STANDARD.streamed == 24
    assert HIGH.streamed * HIGH.layer_bytes == testfile.DEFAULT_BYTES
    assert round(HIGH.streamed * HIGH.layer_bytes / 1e9) == 201
    assert round(STANDARD.streamed * STANDARD.layer_bytes / 1e9) == 87


@pytest.mark.parametrize(("shape", "wanted"), [(HIGH, (3.3, 1.4, 1.7, 2.8, 2.2)), (STANDARD, (1.4, 0.6, 0.7, 1.2, 0.9))])
def test_the_working_memory_matches_the_plans_table(shape, wanted):
    assert tuple(round(size / GIB, 1) for size in shape.working_memory().values()) == wanted


def test_everything_fits_under_the_limit_beside_the_system():
    for shape in SHAPES.values():
        assert shape.planned_memory() + 10.4 * GIB < LIMIT


def test_the_sizes_at_25_frames_are_there_first_and_cut_near_their_half():
    assert [(shape.tokens, shape.first_rows) for shape in SHAPES.values()][:2] == [(57_617, 28_800), (115_473, 57_728)]
    assert [half_of(tokens) for tokens in (57_617, 115_473, 30_737)] == [28_800, 57_728, 15_360]


def test_a_small_test_file_gives_no_verdict():
    memory = 121 * GIB
    assert trial_file(testfile.DEFAULT_BYTES, HIGH, memory) is None
    assert "larger than the memory" in trial_file(7 * GIB, HIGH, memory)
    assert "holds 30 layers and 31" in trial_file(testfile.DEFAULT_BYTES - 1, HIGH, memory)


def test_the_work_of_a_step_matches_the_plans_seconds():
    assert HIGH.dense_flop(0) / 90e12 == pytest.approx(9.7, rel=0.01)
    assert STANDARD.dense_flop(0) / 90e12 == pytest.approx(4.1, rel=0.01)
    assert HIGH.cable_bytes(0) / 1e9 == pytest.approx(27, rel=0.02)


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES)
def test_resident_layers_are_spread_and_the_file_is_read_in_order(shape):
    plan = shape.expert_plan()
    places = [place for place in plan.values() if place is not None]
    assert places == list(range(shape.streamed)) and len(plan) == shape.expert_layers
    stay = [layer for layer, place in plan.items() if place is None]
    gaps = [b - a for a, b in itertools.pairwise(stay)]
    assert len(stay) == shape.resident and max(gaps) - min(gaps) <= 1


@pytest.mark.parametrize(("seconds", "word"), [
    (50, "promised time stands"), (96, "promised time stands"), (96.1, "range stands"), (104, "range stands"),
    (104.1, "range is broken"), (115, "range is broken"), (115.1, "Stop"),
])
def test_the_verdict_follows_the_table(seconds, word):
    assert word in verdict(seconds)
    marked = [line for line in result_table(seconds).splitlines() if line.startswith("> ")]
    assert len(marked) == 1 and word in marked[0]


def test_the_clip_times_of_the_table():
    assert [clip_seconds(step) for step in (96, 104, 115)] == [25 * 60 + 50, 27 * 60 + 58, 30 * 60 + 54]
    assert "25:50" in result_table(100) and "over 30:54" in result_table(100)


def _distinct(choice):
    ordered = choice.sort(dim=-1).values
    return bool((ordered[..., 1:] != ordered[..., :-1]).all())


def test_an_even_load_is_even():
    choice = loads.make_choice("even", 2, 1000, 64, 8, seed=3)
    counts = loads.rows_per_expert(choice, 64)
    assert _distinct(choice) and int(counts.max() - counts.min()) <= 1


def test_an_uneven_load_has_one_hot_expert_and_some_with_nothing_or_one_row():
    tokens = 8192
    choice = loads.make_choice("uneven", 2, tokens, 256, 8, seed=3)
    assert _distinct(choice) and choice.dtype == torch.int32
    for counts in loads.rows_per_expert(choice, 256):
        ordered = counts.sort().values.tolist()
        assert sum(ordered) == tokens * 8
        assert ordered[-1] == 31 * tokens * 8 // 256 and ordered[-2] < ordered[-1] / 2
        assert ordered[:8] == [0] * 8 and ordered.count(1) >= 8
    assert torch.equal(choice, loads.make_choice("uneven", 2, tokens, 256, 8, seed=3))


def test_shares_add_up_to_one():
    share = loads.make_share(loads.make_choice("even", 1, 50, 16, 4, seed=1), seed=1)
    assert share.dtype == torch.float32 and torch.allclose(share.sum(-1), torch.ones(1, 50))


TINY = RigShape("tiny", tokens=40, first_rows=24, weights="int8", slots=2, resident=1, layers=4, expert_layers=3,
                width=48, query_heads=4, key_heads=2, head_size=16, expert_heads=4, expert_width=16, expert_hidden=32,
                experts_per_head=24, chosen=3, dense_bytes=5 * 64 * 48 * 2)
BLOCK = 4096


def _tiny(weights):
    """A shape whose layers end on the grid of direct reads."""
    if weights == "fp4":
        return TINY.with_changes(weights="fp4", expert_heads=4, experts_per_head=32, expert_hidden=64)
    return TINY.with_changes(experts_per_head=32, expert_hidden=64)


@pytest.fixture
def layers_file(tmp_path):
    probe = tmp_path / "probe"  # asked once and apart, so that no fault of ours can look like a reason to skip
    try:
        os.close(os.open(probe, os.O_RDWR | os.O_CREAT | os.O_DIRECT))
    except OSError:
        pytest.skip("this file system has no direct reads")
    probe.unlink()

    def make(shape, count):
        path = tmp_path / "layers.bin"
        testfile.make(path, count * shape.layer_bytes, block=BLOCK, keep=0)
        return DirectFile(path)
    return make


@pytest.mark.parametrize("weights", ("int8", "fp4"))
@pytest.mark.parametrize(("experts", "streams"), (("standin-experts", "standin-streams"),
                                                  ("plain-experts", "plain-streams")))
@pytest.mark.parametrize("drive", (True, False))
def test_a_tiny_rig_runs_steps_on_the_cpu(layers_file, weights, experts, streams, drive):
    shape = _tiny(weights)
    shape = shape.with_changes(expert_width=16)
    if shape.layer_bytes % BLOCK:
        pytest.fail(f"the tiny layer has {shape.layer_bytes} bytes, off the grid")
    table = kernel_table.kernel_table()
    setting = rig.RigSetting(kernel_table.pick(table, "plain-attention", "attention"),
                             kernel_table.pick(table, experts, "experts"), kernel_table.pick(table, streams, "streams"),
                             load="even", memory="system", drive=drive)
    backend = make_backend("threads-2", BLOCK)
    with layers_file(shape, 2) as file:
        made = rig.LayerRig(shape, setting, rig.NoCable(1), file, backend, device="cpu")
        try:
            steps = [made.step() for _ in range(3)]
            assert torch.isfinite(made._streams.state.float()).all()
            reads = [read.key for read in made.reads()]
        finally:
            made.close()
            backend.close()
    assert set(steps[0]["parts"]) == {"streams", "dense", "cable", "attention", "experts", WAITING}
    assert all(step["seconds"] > 0 for step in steps)
    assert reads[:6] == ([0, 1] * 3 if drive else [])


def test_a_slot_that_cannot_be_had_frees_the_slots_before_it(layers_file, monkeypatch):
    shape, table, had = _tiny("int8"), kernel_table.kernel_table(), []

    def second_fails(nbytes, memory):
        if had:
            raise BufferMemoryError("no more")
        had.append(HostBuffer(nbytes, memory))
        return had[0]

    monkeypatch.setattr(rig, "HostBuffer", second_fails)
    setting = rig.RigSetting(table["plain-attention"], table["standin-experts"], table["standin-streams"],
                             load="even", memory="system")
    backend = make_backend("threads-1", BLOCK)
    try:
        with layers_file(shape, 2) as file, pytest.raises(BufferMemoryError, match="no more"):
            rig.LayerRig(shape, setting, rig.NoCable(0), file, backend, device="cpu")
    finally:
        backend.close()
    with pytest.raises(BufferMemoryError, match="freed"):
        had[0].view()


def _clock(**own):
    """The module ``time`` with some functions of the test's own, so that no result hangs on the machine's speed."""
    return SimpleNamespace(**{**vars(time), **own})


class _SlowBackend:
    """A reader that begins a layer only once the step waits for it, and then needs ``delay`` of the test's clock."""

    name = "slow"

    def __init__(self, now, delay):
        self._real, self._now, self._delay = make_backend("threads-2", BLOCK), now, delay
        self.asked, self.close = threading.Semaphore(0), self._real.close

    def read(self, file, offset, address, nbytes, stop):
        while not self.asked.acquire(timeout=0.05):
            if stop():
                return
        self._now[0] += self._delay
        self._real.read(file, offset, address, nbytes, stop)


def test_a_slow_drive_shows_as_waiting_and_not_as_slow_experts(layers_file, tmp_path, monkeypatch):
    shape, table, found, now = _tiny("int8"), kernel_table.kernel_table(), {}, [0]
    setting = rig.RigSetting(table["plain-attention"], table["standin-experts"], table["standin-streams"],
                             load="even", memory="system")
    monkeypatch.setattr(rig, "time", _clock(perf_counter=lambda: now[0]))
    for delay in (0, 40):
        backend = _SlowBackend(now, delay)
        with layers_file(shape, 2) as file:
            made = rig.LayerRig(shape, setting, rig.NoCable(0), file, backend, device="cpu")
            take, experts = made._stream.take, made._experts

            def ask_and_take(*given, backend=backend, take=take):
                backend.asked.release()
                return take(*given)

            def one_second_of_experts(*given, experts=experts):
                now[0] += 1
                return experts(*given)

            made._stream.take, made._experts = ask_and_take, one_second_of_experts
            try:
                made.step()
                found[delay] = a08_layer_rig.summarize([made.step() for _ in range(3)], None)
            finally:
                made.close()
                backend.close()
        testfile.remove(tmp_path / "layers.bin")
    work = shape.expert_layers * shape.heads_each
    for delay, summary in found.items():
        # Two layers are read in each step, one after the other. The experts take as long with a slow drive as without.
        assert summary["parts_s"][WAITING] == summary["gpu_waited_for_reads_s"] == 2 * delay
        assert summary["host_waited_for_reads_s"] == 2 * delay
        assert summary["parts_s"]["experts"] == work > 0
        assert summary["step_s"] == sum(summary["parts_s"].values()) == work + 2 * delay


def test_a_file_with_too_few_layers_is_read_again_from_its_front(layers_file):
    with pytest.raises(ValueError, match="holds 2 layers"):
        lanes.layer_pieces(200, 100, 3)
    pieces = lanes.layer_pieces(250, 100, 5, again=True)
    assert [piece.offset for piece in pieces] == [0, 100, 0, 100, 0]
    assert [piece.key for piece in pieces] == list(range(5))
    shape, table = _tiny("int8"), kernel_table.kernel_table()
    setting = rig.RigSetting(table["plain-attention"], table["standin-experts"], table["standin-streams"],
                             load="even", memory="system")
    backend = make_backend("threads-2", BLOCK)
    with layers_file(shape, 1) as file:
        made = rig.LayerRig(shape, setting, rig.NoCable(0), file, backend, device="cpu")
        try:
            made.step()
            assert [read.key for read in made.reads()][:2] == [0, 1]
        finally:
            made.close()
            backend.close()


def test_a_shortened_step_reads_only_its_own_layers(layers_file):
    shape = _tiny("int8")
    table = kernel_table.kernel_table()
    setting = rig.RigSetting(table["plain-attention"], table["standin-experts"], table["standin-streams"],
                             load="even", memory="system")
    backend = make_backend("queue-2", BLOCK)
    with layers_file(shape, 2) as file:
        made = rig.LayerRig(shape, setting, rig.NoCable(0), file, backend, device="cpu", layers=2)
        try:
            for _ in range(4):
                made.step()
            assert {read.key for read in made.reads()} == {0}
        finally:
            made.close()
            backend.close()


def _run(tmp_path, script, *given):
    """A measurement's own half, with its arguments, as the guard would start it."""
    parsed = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(script.guard, "run", lambda module, args, argv, need, measure: parsed.append((args, need)) or 0)
        script.main(["--role", "worker", "--out", str(tmp_path / "out"), *given])
    args, need = parsed[0]
    (tmp_path / "out").mkdir()
    return guard.Run(args, args.role, args.out, tmp_path, tmp_path / "watch.jsonl"), need


def _records(run):
    return [json.loads(path.read_text()) for path in sorted(run.out.glob("*.json"))]


def test_the_drive_measurement_from_end_to_end(tmp_path, layers_file, monkeypatch):
    monkeypatch.setitem(SHAPES, "720p6s-high", _tiny("int8"))
    monkeypatch.setattr(a01_drive, "SETTLE_S", 0.0)
    layers_file(_tiny("int8"), 3).close()
    started = []

    class CountedLane(lanes.DriveLane):
        def start(self):
            started.append(self)
            super().start()

    # A "second" of this run is one layer read, so every reader gets round the file on any machine.
    monkeypatch.setattr(lanes, "DriveLane", CountedLane)
    monkeypatch.setattr(a01_drive, "time", _clock(monotonic=lambda: sum(len(lane.samples) for lane in started)))
    run, _ = _run(tmp_path, a01_drive, "--file", str(tmp_path / "layers.bin"), "--memory", "system",
                  "--backends", "threads-2,queue-4", "--seconds", "6")
    a01_drive.measure(run)
    found = _records(run)
    assert sorted(record["settings"]["backend"] for record in found) == ["queue-4", "threads-2"]
    for record in found:
        assert record["summary"]["gb_per_s"] > 0 and len(record["samples"]) > 3
        assert {sample["key"] for sample in record["samples"]} == {0, 1, 2}
        assert "no verdict, trial file" in record["summary"]["judgement"]
        assert record["summary"]["distinct_layers"] == 3
        assert record["summary"]["file_bytes"] == 3 * _tiny("int8").layer_bytes
        assert record["warm_up"]["check_s"] > 0 and record["settings"]["file"] == "layers.bin"


@pytest.mark.parametrize("watts", (None, 40.0))
def test_the_layer_rig_from_end_to_end(tmp_path, layers_file, monkeypatch, capsys, watts):
    monkeypatch.setitem(SHAPES, "720p6s-high", _tiny("int8"))
    steps, available = [], [1 * GIB, 25 * GIB, 20 * GIB, 22 * GIB]  # the first look falls into the warm-up

    class WatchedRig(rig.LayerRig):
        """Runs on the CPU. The watcher looks once in each step."""

        def __init__(self, *given, **named):
            super().__init__(*given, device="cpu", **named)

        def step(self):
            with open(run.log, "a", encoding="utf-8") as log:
                print(json.dumps({"t": time.time(), "available": available[len(steps)], "gpu_load": 96.0, "gpu_w": watts}), file=log)
            steps.append(super().step())
            return steps[-1]

    # A "second" of this run is one step, so the number of steps is the same on any machine.
    monkeypatch.setattr(rig, "LayerRig", WatchedRig)
    monkeypatch.setattr(a08_layer_rig, "time", _clock(monotonic=lambda: len(steps)))
    monkeypatch.setenv("TRITON_CACHE_DIR", "")
    layers_file(_tiny("int8"), 2).close()
    run, need = _run(tmp_path, a08_layer_rig, "--file", str(tmp_path / "layers.bin"), "--memory", "system",
                     "--lanes", "maths+drive", "--attention", "plain-attention", "--experts", "standin-experts",
                     "--streams", "standin-streams", "--load", "even", "--seconds", "3")
    assert need.memory == _tiny("int8").planned_memory()
    a08_layer_rig.measure(run)
    (record,) = _records(run)
    assert len(steps) == 4 and record["samples"]["steps"] == steps[1:] and record["summary"]["steps"] == 3
    most_used = machine.memory()["MemTotal"] - 20 * GIB
    assert record["summary"]["most_memory_used"] == most_used
    assert record["summary"]["under_the_memory_limit"] is (most_used <= LIMIT)
    assert record["summary"]["gpu_waited_for_reads_s"] >= 0 and record["settings"]["distinct_layers"] == 2
    assert record["summary"]["power"]["held_back"] is (None if watts is None else True)
    assert ("was held back" in record["summary"]["not_judged_because"]) is (watts is not None) and json.loads(record["settings"]["cards"]["experts"])["name"]
    shown = capsys.readouterr().out
    assert "No verdict" in shown and ("96 or less" in shown) is (watts is None)


def test_the_stand_in_agrees_with_the_truth():
    shape = _tiny("int8")
    data = torch.randint(0, 256, (shape.layer_bytes,), dtype=torch.uint8)
    scales = (torch.full((shape.experts, 128), 2e-3), torch.full((shape.experts, 16), 2e-3))
    packed = kernel_table.layer_weights(shape, data, scales).part(0, 32)
    choice = loads.make_choice("even", 1, shape.tokens, 32, shape.chosen, seed=2)
    share = loads.make_share(choice, seed=2)
    inputs = torch.randn(1, shape.tokens, 16).to(torch.bfloat16)
    device = torch.device("cpu")
    fast, truth = (kernel_table.KERNELS[name].build(shape, 1, device)(inputs, choice, share, packed)
                   for name in ("standin-experts", "plain-experts"))
    assert torch.nn.functional.cosine_similarity(fast.flatten(), truth.flatten(), dim=0) > 0.9999
    assert torch.allclose(fast, truth, atol=0.05 * float(truth.abs().max()))


def test_a_kernel_is_picked_by_name_and_part():
    table = kernel_table.kernel_table()
    assert kernel_table.pick(table, "experts-bf16-inside", "experts").card.record is None
    with pytest.raises(ValueError, match="no kernel for attention"):
        kernel_table.pick(table, "standin-experts", "attention")
    with pytest.raises(ValueError, match="no kernel for streams"):
        kernel_table.pick(table, "standin-experts", "streams")
    with pytest.raises(ValueError, match="two cards"):
        kernel_table.kernel_table(["benchmark.engine.kernel_table:KERNELS"])


def test_another_token_count_changes_the_rig_and_ends_the_verdict(tmp_path):
    (tmp_path / "a").mkdir()
    run, need = _run(tmp_path / "a", a08_layer_rig, "--file", "x", "--lanes", "maths", "--tokens", "115473")
    shape = a08_layer_rig._shape(run.args)
    assert shape.rows == (57_728, 57_745) and shape.name == "115473-tokens" and shape.resident == HIGH.resident
    assert need.memory == shape.planned_memory() > HIGH.planned_memory()
    assert a08_layer_rig.may_be_judged(run.args)


def test_no_stand_in_runs_unless_it_is_named(tmp_path):
    run, _ = _run(tmp_path, a08_layer_rig, "--file", "x", "--lanes", "maths")
    for part in ("attention", "experts", "streams"):
        assert kernel_table.pick(kernel_table.kernel_table(), getattr(run.args, part), part)
        assert not getattr(run.args, part).startswith(("standin", "plain"))


def _samples(count, seconds, nbytes=5_000_000_000):
    return [SimpleNamespace(ended_at=i * seconds, seconds=seconds, nbytes=nbytes) for i in range(count)]


def test_drive_speed_and_its_judgement():
    assert a01_drive.rate_of(_samples(11, 1.0)) == pytest.approx(5.0)
    words = [a01_drive.judge(rate) for rate in (5.0, 4.0, 3.5, 3.4)]
    assert words[0] == "pass" and "still holds" in words[1] and "under the plan" in words[2] and "too slow" in words[3]
    with pytest.raises(ValueError, match="two reads"):
        a01_drive.rate_of(_samples(1, 1.0))


def test_a_fall_of_more_than_ten_percent_does_not_pass():
    minutes = a02_drive_busy.minute_rates(_samples(301, 1.0))
    assert minutes == pytest.approx([5.0] * 5, rel=0.02)
    assert a02_drive_busy.compare(5.0, [5.0] * 20 + [4.6] * 10)["passed"]
    result = a02_drive_busy.compare(5.0, [5.0] * 20 + [4.4] * 10)
    assert not result["passed"] and "plan with 4.40" in result["judgement"]


@pytest.mark.parametrize("minutes", ([5.0] * 29 + [1.0], [1.0] + [5.0] * 29, [3.0] * 20 + [5.0] * 10))
def test_a_stall_or_a_slow_start_does_not_pass(minutes):
    result = a02_drive_busy.compare(5.0, minutes)
    assert result["passed"] is False and f"worst minute {min(minutes):.2f}" in result["judgement"]


def test_a_drive_test_without_cable_or_with_a_small_file_has_no_verdict():
    assert a02_drive_busy.no_verdict(True, None) is None
    for cable, trial, words in ((False, None, ("cable was not busy",)), (True, "trial file: 7", ("trial file: 7",)),
                                (False, "trial file: 7", ("cable was not busy", "trial file: 7"))):
        result = a02_drive_busy.compare(5.0, [5.0] * 30, a02_drive_busy.no_verdict(cable, trial))
        assert result["passed"] is None and all(word in result["judgement"] for word in words)
        assert result["sustained_gb_per_s"] == 5.0
    assert a02_drive_busy.compare(5.0, [])["passed"] is None


def test_cable_parts_are_unequal_and_cut_at_128_rows():
    for case in a07_cable.CASES:
        rows = a07_cable.rows_for(150, case)
        assert rows[0] % 128 == 0 and rows[0] != rows[1]
        assert a07_cable.received(rows, 0, case) == pytest.approx(150e6, rel=0.05)
    assert a07_cable.rail_shares({"a": 0, "b": 5}, {"a": 30, "b": 15}) == {"a": 0.75, "b": 0.25}


def test_the_cable_is_judged_only_beside_drive_and_gpu():
    assert a07_cable.no_verdict(["drive", "gpu"]) is None
    assert "drive and gpu did not" in a07_cable.no_verdict([])
    assert "and gpu did not" in a07_cable.no_verdict(["drive"])
    # A swap moves 512 BF16 values for each row and head, as the rig does.
    assert a07_cable.row_bytes("swap") == HIGH.heads_each * HIGH.expert_width * 2


def test_only_a_whole_run_with_real_kernels_is_judged():
    good = SimpleNamespace(shape="720p6s-high", lanes="all", world=2, layers=None, load="uneven", resident=None, tokens=None,
                           slots=None, attention="attention-bf16", experts="experts-bf16-pass",
                           streams="streams-two")
    assert a08_layer_rig.may_be_judged(good) is None
    for change in ({"shape": "540p-standard"}, {"tokens": 115_473}, {"lanes": "maths"}, {"world": 1}, {"layers": 3}, {"load": "even"},
                   {"resident": 4}, {"experts": "standin-experts"}, {"streams": "standin-streams"}):
        assert a08_layer_rig.may_be_judged(SimpleNamespace(**{**vars(good), **change}))
