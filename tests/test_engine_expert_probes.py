"""The probes of A11, in Triton's own interpreter on the CPU."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from benchmark.engine import a11_expert_probes as a11  # noqa: E402
from benchmark.engine import expert_layer, expert_probes, guard, kernel_bench, probe_kernels  # noqa: E402
from benchmark.engine import kernel_cases as cases  # noqa: E402
from benchmark.engine.expert_layer import Layer, LayerCase  # noqa: E402

from dgx_monarch.engine.kernels import packing, plain  # noqa: E402
from dgx_monarch.engine.kernels.expert_layout import ExpertShape  # noqa: E402
from engine_interpreter_helpers import interpreted, only_inside  # noqa: E402, F401 (every test here runs in the first)

SMALL = ExpertShape(width=256, hidden=256, experts_per_head=4, chosen=2, heads=2)


def shared_layer(wrapped: bool, tokens: int = 24) -> expert_probes.SharedExperts:
    return expert_probes.SharedExperts(LayerCase("bf16", tokens, 1, "even", 5, shape=SMALL), "cpu", wrapped)


def test_probe_b_does_the_work_of_the_layer_with_two_experts_behind_every_tile() -> None:
    probe = shared_layer(wrapped=False)
    usual = Layer(probe.case, "cpu")
    before = usual().clone()
    for weights in (usual.packed.gate_up, usual.packed.down):
        weights.copy_(weights[:2].repeat(weights.shape[0] // 2, 1, 1))
    stages: list[str] = []
    assert kernel_bench.same_bytes(probe(stages.append), usual())
    assert not kernel_bench.same_bytes(probe.out, before)
    assert list(dict.fromkeys(stages)) == ["route", "unpack", "sort", "gather", "gate_up", "down", "add_up"]


def test_probe_c_reads_the_middle_result_from_the_first_rows_only() -> None:
    usual, probe = shared_layer(wrapped=False, tokens=300), shared_layer(wrapped=True, tokens=300)
    assert probe._kept_rows * 2 * SMALL.hidden == 4 << 20
    first = usual().clone()
    assert kernel_bench.same_bytes(first, probe())  # 600 rows a head: nothing to wrap yet
    probe._kept_rows = 160
    buffers = probe.buffers
    assert buffers is not None
    with pytest.MonkeyPatch.context() as patch:
        only_inside(patch, torch.bfloat16, probe._two.gate_up, probe._two.down, probe.inputs, buffers.middle[:160],
                    buffers.results)
        wrong = probe().clone()
    assert torch.isfinite(wrong).all() and not kernel_bench.same_bytes(first, wrong)


def test_wrapped_rows_leave_room_for_a_whole_tile() -> None:
    first = torch.arange(0, 5000, 7)
    assert int(probe_kernels.wrapped_rows(first, 1024, 128).max()) + 128 <= 1024
    with pytest.raises(ValueError, match="no room"):
        probe_kernels.wrapped_rows(first, 128, 128)


def at_once(batch: expert_probes.Batch) -> expert_probes.Spent:
    """The clock of the unpack probe without a GPU."""
    for start in batch:
        start()
    return expert_probes.Spent(1.0, 0.5, True)


def test_probe_f_unpacks_every_group_into_the_same_place() -> None:
    groups = expert_probes.UnpackGroups(6, "cpu", at_once, SMALL)
    packed = cases.packed_heads("fp4", SMALL, SMALL.heads, 7, "cpu")
    assert packed.gate_up_blocks is not None and packed.down_blocks is not None
    wanted = [packing.widen_fp4(codes[first:first + 2], blocks[first:first + 2])
              for codes, blocks in ((packed.gate_up, packed.gate_up_blocks), (packed.down, packed.down_blocks))
              for first in range(0, 8, 2)]
    assert len(groups.unpacks) == len(groups.reads) == len(wanted) == 8
    for unpack_group, right in zip(groups.unpacks, wanted, strict=True):
        unpack_group()
        assert kernel_bench.same_bytes(groups.place[:right.numel()], right.flatten().contiguous())
    assert ExpertShape().hidden * 2 * 2 * ExpertShape().width * 2 == 8 << 20


def test_probe_f_counts_every_batch_and_notices_a_gpu_that_waited() -> None:
    sizes: list[int] = []

    def clock(batch: expert_probes.Batch) -> expert_probes.Spent:
        sizes.append(len(batch))
        return expert_probes.Spent(2.0, 1.0, len(sizes) != 2)

    groups = expert_probes.UnpackGroups(6, "cpu", clock, SMALL)
    groups.LAUNCHES_AT_ONCE = 6  # type: ignore[misc]
    assert groups(True, True) == expert_probes.Spent(6.0, 3.0, False) and sizes == [6, 6, 4]
    sizes[:] = [0, 0]
    assert groups(True, False).kept_ahead and sizes[2:] == [6, 2]


def test_packed_weights_lie_in_the_slots_and_are_read_from_there() -> None:
    case = LayerCase("int8-inside", 24, 1, "even", 5, shape=SMALL, weights_in="system")
    layer, usual = Layer(case, "cpu"), Layer(replace(case, weights_in="gpu"), "cpu")
    assert len(layer.slots) == 2 and not usual.slots
    for weights in (layer.packed.gate_up, layer.packed.down):
        (slot,) = [slot for slot in layer.slots if slot.address <= weights.data_ptr() < slot.address + slot.nbytes]
        assert weights.data_ptr() == slot.address and weights.numel() * weights.element_size() == slot.nbytes
    assert kernel_bench.same_bytes(layer(), usual()) and layer.out.any()
    for slot in layer.slots:
        slot.view()[:] = bytes(slot.nbytes)
    assert not layer().any()  # no weights in the slots, no result
    layer.close()


class StandInGpu:
    """A GPU on paper: queued work takes the time it is given, and an event notes when its turn comes."""

    PRODUCT_MS = 100.0

    def __init__(self, patch: pytest.MonkeyPatch, idle: bool = False) -> None:
        self.busy_ms, self.products, gpu = 0.0, 0, self

        class Event:
            def __init__(self, enable_timing: bool) -> None:
                assert enable_timing
                self.at: float | None = None

            def record(self) -> None:
                self.at = gpu.busy_ms

            def query(self) -> bool:
                assert self.at is not None
                return idle

            def elapsed_time(self, end: Event) -> float:
                assert self.at is not None and end.at is not None
                return end.at - self.at

        def product(*given: torch.Tensor, out: torch.Tensor) -> None:
            self.products += 1
            self.work(self.PRODUCT_MS)

        patch.setattr(torch.cuda, "Event", Event)
        patch.setattr(torch.cuda, "synchronize", lambda: None)
        patch.setattr(torch, "mm", product)

    def work(self, ms: float) -> None:
        self.busy_ms += ms


@pytest.mark.parametrize("idle", (False, True))
def test_the_clock_of_probe_f_leaves_out_the_products_that_hold_the_queue(idle: bool) -> None:
    with pytest.MonkeyPatch.context() as patch:
        gpu = StandInGpu(patch, idle)
        spent = expert_probes.HeldQueue("cpu")([partial(gpu.work, 3.0)] * 5)
    assert gpu.products == 8 and gpu.busy_ms == 815.0
    assert spent.gpu_ms == 15.0 and spent.kept_ahead is not idle


def test_gate_and_up_alone_is_the_same_kernel_with_more_inputs() -> None:
    shape = replace(SMALL, chosen=2)
    for width in (512, 1024):
        alone = expert_probes.GateUpAlone(width, 40, 5, "cpu", summed=False, shape=shape)
        alone()
        rows, weights = alone.rows, alone.weights
        assert alone.steps == width // 64
        made = alone.table.count > 0
        for expert, first, count in zip(alone.table.expert[made].tolist(), alone.table.first[made].tolist(),
                                        alone.table.count[made].tolist(), strict=True):
            cut = slice(first, first + count)
            wide = rows[cut].float() @ weights.gate_up[expert].float().T * weights.gate_up_scale[expert]
            right = plain.clamped_gate(*wide.chunk(2, dim=-1))
            assert plain.snr_db(alone.buffers.middle[cut], right) > 45
        short = expert_probes.GateUpAlone(width, 40, 5, "cpu", summed=True, shape=shape)
        short()
        assert short.sums is not None
        found = short.sums.view(-1, shape.hidden // 64)
        assert not found[~made].any()
        # The whole loop ran if each sum is that of its tile's products: 128 rows, gate and up, 64 columns each.
        tiles = zip(alone.table.expert[made].tolist(), alone.table.first[made].tolist(), strict=True)
        right = torch.stack([(rows[first:first + 128].double() @ weights.gate_up[expert].double().T).view(
            128, 2, -1, 64).sum(dim=(0, 1, 3)) for expert, first in tiles])
        assert plain.snr_db(found[made], right) > 60
        assert alone.blocks() == int(made.sum()) * (shape.hidden // 64) * shape.heads


def small_session(patch: pytest.MonkeyPatch) -> None:
    """Every size of A11 cut down to what the interpreter can run, and a clock that needs no GPU."""
    def stages(layer: Layer) -> dict[str, float]:
        seen: dict[str, float] = {}
        layer(lambda stage: seen.update({stage: seen.get(stage, 0.0) + 1.0}))
        return seen

    class Queue:
        rounds = 8

        def __init__(self, device: str) -> None:
            assert device == "cpu"

        def __call__(self, batch: expert_probes.Batch) -> expert_probes.Spent:
            return at_once(batch)

    in_slots = cases.in_slots
    usual = a11.Probe.layer_case
    for name, clip in cases.CLIPS.items():
        patch.setitem(cases.CLIPS, name, replace(clip, tokens=24))
    patch.setattr(a11.Probe, "layer_case", lambda self, seed: replace(usual(self, seed), shape=SMALL))
    patch.setattr(a11, "check_numbers", lambda *rest: None)
    patch.setattr(a11, "stage_times", stages)
    patch.setattr(a11, "HeldQueue", Queue)
    for kind in (expert_probes.UnpackGroups, expert_probes.GateUpAlone):
        patch.setattr(a11, kind.__name__, type("Small", (kind,), {"__init__": small_start(kind)}))

    def ordinary(packed: cases.PackedHeads, memory: str, device: str) -> Any:
        assert memory == "registered"  # what the drive slots are made of; it needs a GPU
        return in_slots(packed, "system", device)

    patch.setattr(cases, "in_slots", ordinary)


def small_start(kind: type) -> Callable[..., None]:
    def start(self: Any, *given: Any, **options: Any) -> None:
        kind.__init__(self, *given, **options, shape=SMALL)  # type: ignore[misc]

    return start


def run_small(patch: pytest.MonkeyPatch, folder: Path, *options: str) -> tuple[int, dict[str, Any]]:
    """Run A11 in small and return its exit code and its records by case."""
    def watched(module: str, args: Any, argv: object, need: object, measure: Callable[[guard.Run], None]) -> int:
        args.out.mkdir()
        try:
            measure(guard.Run(args, args.role, args.out, folder, folder / "watch.jsonl"))
        except SystemExit as end:
            return int(end.code or 0)
        return 0

    patch.setattr(guard, "run", watched)
    patch.setattr(kernel_bench, "Bench", partial(kernel_bench.Bench, device="cpu", least_samples=1))
    patch.setattr(a11.probe_table, "DRIFT_LIMIT", 1e9)
    patch.setenv("TRITON_CACHE_DIR", "unused")
    out = folder / "out"
    code = a11.main(["--role", "worker", "--out", str(out), "--seconds", "0", *options])
    records = [json.loads(path.read_text()) for path in out.glob("*.json")]
    return code, {data["summary"]["probe"]: data for data in records}


@pytest.mark.parametrize("wrong", (False, True))
def test_one_changed_byte_is_a_miss_where_the_bytes_must_be_equal(wrong: bool, tmp_path: Path) -> None:
    class Changed(Layer):
        def __call__(self, *given: Any) -> torch.Tensor:
            out = super().__call__(*given)
            if wrong and (self.slots or self.case != expert_layer.first_form(self.case)):
                out.view(torch.uint8).view(-1)[-1] ^= 1
            return out

    with pytest.MonkeyPatch.context() as patch:
        small_session(patch)
        patch.setattr(a11, "Layer", Changed)
        code, found = run_small(patch, tmp_path, "--cases", "d-540p", "e-540p-registered", "n-540p", "h-540p")
    assert code == (kernel_bench.MISSED if wrong else 0)
    for name in ("e-540p-registered", "n-540p", "h-540p"):
        summary = found[name]["summary"]
        assert summary["passed"] is summary["extra"]["same_bytes_as_today"] is not wrong
    half = found["d-540p"]["summary"]
    assert half["passed"] is None and (not wrong or half["extra"]["same_bytes_as_today"] is False)
    assert half["extra"]["today"]["stages_ms"] == found["today-start"]["summary"]["stages_ms"]


def test_the_time_of_the_other_reads_is_taken_off_probe_f(tmp_path: Path) -> None:
    """An unpack launch takes 3 ms here and a read 2 ms, so both cases must say 3 ms a launch."""
    class Queue:
        rounds = 8

        def __init__(self, device: str) -> None:
            self.device = device

        def __call__(self, batch: expert_probes.Batch) -> expert_probes.Spent:
            spent = sum({"_unpack": 3.0, "_read": 2.0}[start.__qualname__.split(".")[1]] for start in batch)
            return expert_probes.Spent(spent, 0.5, True)

    with pytest.MonkeyPatch.context() as patch:
        small_session(patch)
        patch.setattr(a11, "HeldQueue", Queue)
        code, found = run_small(patch, tmp_path, "--cases", "f")
    assert code == 0
    for name, reads in (("f-alone", 0.0), ("f-reads", 16.0)):
        assert found[name]["samples"] == [24.0] and found[name]["warm_up"]["first_call_ms"] == 24.0
        assert found[name]["summary"]["stages_ms"] == {"unpack": 24.0}
        assert found[name]["summary"]["extra"]["reads_alone_ms"] == reads


@pytest.mark.parametrize("session", ("1", "2", "3"))
def test_a_whole_session_leaves_records_that_can_be_read(session: str, tmp_path: Path,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.MonkeyPatch.context() as patch:
        small_session(patch)
        code, found = run_small(patch, tmp_path, "--session", session)
    assert code == 0
    said = capsys.readouterr().out
    wanted = [name for name in a11.CHOICES if a11.PROBES[name].session == int(session)]
    assert set(found) == {*wanted, "today-start", "today-end"}
    for name, data in found.items():
        wrong = a11.PROBES[name].wrong
        assert data["summary"]["wrong_numbers_on_purpose"] == data["settings"]["wrong_numbers_on_purpose"] == wrong
        assert ("PROBE" in data["name"]) == (wrong is not None) == ("digest" not in data["summary"])
        if wrong is not None:
            assert data["summary"]["passed"] is None and data["summary"]["marks"] == []
            assert f"INFO PROBE {name}: " in said
    for name in wanted:
        assert any(line.startswith(name) for line in said.splitlines()), name
    assert "Not measured yet" not in said
    if session == "1":
        for name in ("e-540p-registered", "e-540p-25fps-registered"):
            assert found[name]["summary"]["passed"] is True  # the bytes do not depend on where the weights lie
    if session == "3":
        for name in wanted:
            assert found[name]["summary"]["passed"] is True and found[name]["summary"]["extra"]["today"]["stages_ms"]
