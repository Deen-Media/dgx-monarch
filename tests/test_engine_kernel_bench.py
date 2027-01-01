"""Records, marks and the made-up layer of the kernel experiments, on the CPU."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from benchmark.engine import (
    a03_attention_cut,
    a04_attention_speed,
    a05_experts_bf16,
    a06_experts_int8,
    a09_repeats,
    a10_slot_overwrite,
    a11_expert_probes,
    a13_streams,
    expert_layer,
    expert_runs,
    guard,
    kernel_bench,
    kernel_cases,
    kernel_stress,
    layer_path,
    records,
    stream_cases,
)

from dgx_monarch.engine.kernels.plain import attention_plain, piece_plain

CLIP_SCRIPTS = (a03_attention_cut, a04_attention_speed, a05_experts_bf16, a06_experts_int8, a09_repeats,
                a10_slot_overwrite)
SCRIPTS = (*CLIP_SCRIPTS, a13_streams)


def make_bench(tmp_path: Path) -> kernel_bench.Bench:
    args = kernel_bench.parser("a00", "A test.").parse_args(["--role", "worker", "--out", str(tmp_path / "out")])
    (tmp_path / "out").mkdir()
    run = guard.Run(args, args.role, args.out, tmp_path, tmp_path / "watch.jsonl")
    return kernel_bench.Bench(run, device="cpu", seconds=0.0, least_samples=3)


def test_a_record_holds_marks_samples_and_state(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    calls: list[int] = []
    timing = bench.timed(lambda: calls.append(1))
    assert len(calls) == 4 and len(timing.samples_ms) == 3
    bench.result("first case", {"rows": 5}, [kernel_bench.Mark("median", 1e9, timing.spread["median"], "ms")], timing)
    bench.result("second case", {}, [kernel_bench.equal_mark("equal bytes", False)])
    bench.result("third case", {}, [])
    records = [json.loads(path.read_text()) for path in sorted((tmp_path / "out").glob("*.json"))]
    assert [record["summary"]["passed"] for record in records] == [True, False, None]
    assert bench.missed == ["second case"] and bench.written == 3
    first = records[0]
    assert first["role"] == "worker" and first["settings"]["rows"] == 5 and len(first["samples"]) == 3
    assert first["summary"]["marks"][0]["limit"] == 1e9 and "first_call_ms" in first["warm_up"]
    assert {"torch", "triton", "driver"} <= set(first["versions"]) and "commit" in first["git"]
    assert str(tmp_path) not in json.dumps(records)


def test_marks_go_both_ways_and_never_pass_without_a_number() -> None:
    assert kernel_bench.Mark("time", 10, 10, "ms").passed and not kernel_bench.Mark("time", 10, 11, "ms").passed
    assert kernel_bench.Mark("ratio", 50, 51, "dB", at_least=True).passed
    for at_least in (False, True):
        assert not kernel_bench.Mark("broken", 1, math.nan, "", at_least=at_least).passed


def test_bytes_are_compared_and_not_numbers() -> None:
    zero, minus = torch.zeros(3), -torch.zeros(3)
    assert torch.equal(zero, minus) and not kernel_bench.same_bytes(zero, minus)
    broken = torch.full((3,), math.nan)
    assert kernel_bench.same_bytes(broken, broken.clone())
    assert not kernel_bench.same_bytes(zero, zero.double())
    assert kernel_bench.digest(zero) != kernel_bench.digest(minus)
    half = torch.randn(64, 64).to(torch.bfloat16)
    assert kernel_bench.digest(half) == kernel_bench.digest(half.T.contiguous().T)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda script: script.__name__.rpartition(".")[2])
def test_scripts_state_their_need_before_anything_runs(script: object, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[guard.Need] = []

    def fake(module: str, args: object, argv: object, need: guard.Need, measure: object) -> int:
        assert module == script.__name__  # type: ignore[attr-defined]
        asked.append(need)
        return 0

    monkeypatch.setattr(guard, "run", fake)
    assert script.main(["--role", "head", "--out", str(tmp_path)]) == 0  # type: ignore[attr-defined]
    assert 2 * kernel_bench.GIB < asked[0].memory < 60 * kernel_bench.GIB
    assert 300 < asked[0].limit_s < 4 * 3600


def test_the_stream_session_ends_within_ten_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[guard.Need] = []
    monkeypatch.setattr(guard, "run", lambda module, args, argv, need, measure: asked.append(need) or 0)
    for more in ((), ("--seconds", "60")):
        a13_streams.main(["--role", "worker", "--out", "x", *more])
    assert all(need.limit_s <= 600 for need in asked)


def test_the_time_limit_counts_every_pass_that_a5_times_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    extra: list[float] = []
    monkeypatch.setattr(a05_experts_bf16, "planned", lambda targets, args, more: (extra.append(more()), (1.0, 1.0))[1])
    monkeypatch.setattr(guard, "run", lambda *given: 0)
    a05_experts_bf16.main(["--role", "head", "--out", "x", "--seconds", "60"])
    timed: list[str] = []

    class Bench:
        device = "cpu"
        clean = staticmethod(lambda: None)
        result = staticmethod(lambda *given: None)

        def timed(self, work: object) -> kernel_bench.Timing:
            timed.append("a pass")
            return kernel_bench.Timing(1.0, (1.0,), 0.0)

    monkeypatch.setattr(kernel_cases, "packed_heads", lambda *given: None)
    monkeypatch.setattr(kernel_cases.WideBuffers, "allocate", lambda *given: None)
    a05_experts_bf16.unpack_alone(Bench(), 0)  # type: ignore[arg-type]
    assert extra == [pytest.approx(1.4 * len(timed))] and len(timed) == 4


def test_a_record_of_experts_names_the_sign_table_of_its_weights() -> None:
    turned = {form for form in expert_layer.FORMS
              if expert_layer.LayerCase(form, 1, 1, "even", 0).settings()["sign_table"] == "regular"}
    assert turned == {"int8-pass", "int8-inside", "w4a8-pass", "w4a8-inside", "fast-turned", "fast-w4a8-pass",
                      "fast-w4a8-inside"}
    assert expert_layer.LayerCase("fast", 1, 1, "even", 0).settings()["sign_table"] == "none"


def _asked(*given: str) -> tuple[list[str], guard.Need]:
    """The cases that A11 would run for these options, and what it asks the guard for."""
    asked: list[guard.Need] = []
    names: list[str] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(guard, "run", lambda module, args, argv, need, measure: asked.append(need) or names.extend(
            probe.name for probe in a11_expert_probes.chosen(args)) or 0)
        assert a11_expert_probes.main(["--role", "worker", "--out", "x", *given]) == 0
    return names, asked[0]


@pytest.mark.parametrize("session", ("1", "2", "3"))
def test_a_session_of_the_probes_fits_into_ten_minutes_and_into_a_spark(session: str) -> None:
    names, need = _asked("--session", session)
    assert names[0] == "today-start" and names[-1] == "today-end"
    minutes = (need.limit_s / 60 - 5) / 2  # as kernel_bench.run makes the limit from the plan
    print(f"session {session}: {minutes:.1f} minutes planned, {need.memory / kernel_bench.GIB:.1f} GiB")
    assert 1 < minutes < 10 and need.memory < 60 * kernel_bench.GIB


def test_the_probes_have_every_case_of_the_plan_and_take_names_and_letters() -> None:
    first, _ = _asked()
    assert first[1:-1] == ["a-540p", "a-720p-25fps", "b-540p", "b-720p-25fps", "c-540p", "c-720p-25fps", "d-540p",
                           "d-720p-25fps", "e-540p", "e-540p-25fps", "e-540p-registered", "e-540p-25fps-registered",
                           "f-alone", "f-reads"]
    assert _asked("--cases", "d-540p", "f")[0] == ["today-start", "d-540p", "f-alone", "f-reads", "today-end"]
    assert _asked("--cases", "n-540p", "e-540p-registered")[0][1:-1] == ["e-540p-registered", "n-540p"]
    assert _asked("--session", "3")[0] == _asked("--cases", "h")[0] == [
        "today-start", "h-540p", "h-540p-25fps", "h-720p-25fps", "today-end"]
    half = a11_expert_probes.PROBES["d-540p"].layer_case(1)
    assert [tile.label() for tile in half.tiles] == ["128x64x32s4w8", "128x128x32s4w8"] and half.form == "fp4-pass"
    today, now = (a11_expert_probes.PROBES[name].layer_case(1) for name in ("today-start", "h-540p"))
    assert [tile.label() for tile in today.tiles] == ["128x64x64s4w8", "128x128x64s4w8"] and today.gathered
    assert [tile.label() for tile in now.tiles] == ["128x64x32s4w8", "128x128x64s4w8"] and not now.gathered
    with pytest.raises(SystemExit):
        _asked("--cases", "z")


def test_a_probe_with_wrong_numbers_can_neither_pass_nor_carry_a_digest(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    timing = kernel_bench.Timing(1.0, (1.0, 1.0), 0.0)
    for name in ("b-540p", "c-540p", "f-alone", "g-1024-540p"):
        probe = a11_expert_probes.PROBES[name]
        for given in ({"marks": [kernel_bench.equal_mark("equal", True)]}, {"digest": "00"}):
            with pytest.raises(ValueError, match="wrong numbers on purpose"):
                a11_expert_probes.write(bench, probe, {}, timing, {}, None, **given)
    assert bench.written == 0


def test_the_other_tiles_and_the_sorted_copy_are_options_of_the_grid() -> None:
    args = a05_args("--tiles", "half-step", "--gathered")
    case = expert_runs.change_of(args)(expert_runs.LayerCase("int8-inside", 1, 1, "even", 0))
    assert [tile.label() for tile in case.tiles] == ["32x256x32s3w8", "128x128x32s4w8"] and case.gathered
    usual = expert_runs.LayerCase("fp4-pass", 1, 1, "even", 0)
    assert expert_runs.change_of(a05_args())(usual) == usual
    for form in expert_layer.FORMS:
        case = expert_runs.LayerCase(form, 1, 1, "even", 0)
        assert expert_runs.change_of(a05_args("--tiles", "first", "--gathered"))(case) == expert_layer.first_form(case)
        labels = [[tile.label() for tile in one.tiles] for one in expert_layer.candidates(case)]
        assert len({tuple(pair) for pair in labels}) == len(labels)
        assert [tile.label() for tile in case.tiles] in labels


def a05_args(*given: str) -> argparse.Namespace:
    found: list[argparse.Namespace] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(guard, "run", lambda module, args, *rest: found.append(args) or 0)
        a05_experts_bf16.main(["--role", "worker", "--out", "x", *given])
    return found[0]


def _clips(script: object, *given: str) -> list[kernel_cases.Clip]:
    found: list[list[kernel_cases.Clip]] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(guard, "run", lambda module, args, *rest: found.append(kernel_cases.chosen_clips(args)) or 0)
        script.main(["--role", "head", "--out", "x", *given])  # type: ignore[attr-defined]
    return found[0]


@pytest.mark.parametrize("script", CLIP_SCRIPTS, ids=lambda script: script.__name__.rpartition(".")[2])
def test_scripts_start_with_the_sizes_at_25_frames_and_take_any_token_count(script: object) -> None:
    assert [(clip.tokens, clip.first_rows, clip.judged) for clip in _clips(script)][:2] == [
        (57_617, 28_800, False), (115_473, 57_728, False)]
    known, other = _clips(script, "--tokens", "30737", "50000")
    assert known is kernel_cases.CLIPS["540p"]
    assert (other.tokens, other.first_rows, other.judged) == (50_000, 24_960, False)
    assert [clip.name for clip in _clips(script, "--clips", "720p6s", "--tokens", "72547")] == ["720p6s"]


def test_attention_is_timed_in_both_precisions_with_the_plans_marks() -> None:
    seen: list[tuple[str, str, int | None, float | None]] = []
    clips = [kernel_cases.CLIPS[name] for name in ("720p-25fps", "720p6s", "540p")]
    a04_attention_speed.cases_of(clips, a04_attention_speed.BITS, [1024], lambda clip, bits, rows: seen.append(
        (clip.name, bits, rows, a04_attention_speed.mark_ms(clip, bits, rows))))
    assert seen == [("720p-25fps", "16-bit", None, None), ("720p-25fps", "16-bit", 1024, None),
                    ("720p-25fps", "8-bit", None, None),
                    ("720p6s", "16-bit", None, 1235.0), ("720p6s", "16-bit", 1024, None), ("720p6s", "8-bit", None, 617.0),
                    ("540p", "16-bit", None, 221.0), ("540p", "16-bit", 1024, None), ("540p", "8-bit", None, 111.0)]


def test_experts_have_marks_only_at_the_sizes_the_plan_judges() -> None:
    clips = kernel_cases.CLIPS
    assert expert_runs.marks_of(clips["720p-25fps"], None, 900.0, 500.0, 30.0) == []
    names = [mark.name for mark in expert_runs.marks_of(clips["720p6s"], 700.0, 690.0, None, 9.0)]
    assert names == ["median", "memory of the piece"]
    uneven = expert_runs.marks_of(clips["720p6s"], 700.0, 690.0, 500.0, 9.0)
    assert [mark.passed for mark in uneven] == [False, True]


def test_a_pass_and_its_inside_form_are_compared_byte_for_byte(tmp_path: Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    clip, bench = kernel_cases.CLIPS["540p"], make_bench(tmp_path)
    digests = {"fast-w4a8-pass": "a", "fast-w4a8-inside": "b", "w4a8-pass": "c", "w4a8-inside": "c",
               "int8-pass": "d", "int8-inside": "e", "fast": "f", "fast-from-fp4": "g",
               "fp4-pass": "h", "fp4-inside": "i"}  # the last two round in another order, which is no fault
    monkeypatch.setattr(expert_runs, "time_case", lambda bench, case, *rest: (1.0, digests[case.form]))
    expert_runs.run_grid(bench, [expert_runs.Target(clip, form, None) for form in digests], [1], ["even"], False, 0)
    assert bench.written == 2 and bench.missed == ["540p fast-w4a8 bytes of pass and inside"]


def test_the_made_up_router_is_replaced_by_the_plans_allowance() -> None:
    assert expert_runs.with_plan_router(600.0, 10.0, 4_643_008) == pytest.approx(590 + 62.4, abs=0.1)


@pytest.mark.parametrize(("name", "commit", "seen", "word"), [
    ("attention-8-bit", "5a" * 20, [True] * 3, None),
    ("attention-8-bit", None, [True] * 3, "not recorded"),
    ("experts-fast", None, [True] * 3, None),
    ("experts-fast", None, [True, False, True], "2 of 3 control rounds"),
    ("attention-16-bit", None, [], "0 of 0 control rounds"),
])
def test_an_overwritten_slot_proves_nothing_without_commit_and_control(name: str, commit: str | None,
                                                                       seen: list[bool], word: str | None) -> None:
    reason = a10_slot_overwrite.no_verdict(name, commit, seen)
    assert reason is None if word is None else word in str(reason)


def test_a_case_without_a_verdict_is_neither_passed_nor_forgotten(tmp_path: Path,
                                                                  capsys: pytest.CaptureFixture[str]) -> None:
    bench = make_bench(tmp_path)
    bench.result("a case", {}, [kernel_bench.equal_mark("equal", True)], no_verdict="nobody looked")
    (path,) = (tmp_path / "out").glob("*.json")
    summary = json.loads(path.read_text())["summary"]
    assert summary["passed"] is None and summary["no_verdict_because"] == "nobody looked"
    assert bench.missed == ["a case"] and "NO VERDICT a case" in capsys.readouterr().out


def test_a_missed_mark_changes_the_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench = make_bench(tmp_path)
    monkeypatch.setattr(guard, "run", lambda module, args, argv, need, measure: measure(bench.run))
    monkeypatch.setattr(kernel_bench.Bench, "clean", lambda self: None)
    monkeypatch.setenv("TRITON_CACHE_DIR", "unused")

    def body(mine: kernel_bench.Bench) -> None:
        mine.device = "cpu"
        mine.result("a case", {}, [kernel_bench.equal_mark("equal", False)])

    with pytest.raises(SystemExit) as ended:
        kernel_bench.run("a.module", bench.run.args, [], 1.0, 1.0, body)
    assert ended.value.code == kernel_bench.MISSED
    with pytest.raises(SystemExit, match="no record"):
        kernel_bench.run("a.module", bench.run.args, [], 1.0, 1.0, lambda mine: None)


def test_record_names_sort_by_time_across_a_full_second(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A record takes a tenth of a second to put together. The second one ends in the next second."""
    now = [1_000_000_000_850_000_000]

    def slow() -> dict[str, str]:
        now[0] += 100_000_000
        return {}

    monkeypatch.setattr(records.time, "time_ns", lambda: now[0])
    monkeypatch.setattr(records.time, "time", lambda: now[0] / 10**9)
    monkeypatch.setattr(records.machine, "git_state", slow)
    written = [records.write(tmp_path, name, "worker", {}, None, {}, None, None, 0.0) for name in ("first", "second")]
    assert sorted(tmp_path.glob("*.json")) == written


@pytest.mark.parametrize("streams", (None, "plain-streams"))
def test_one_and_two_sparks_give_equal_bytes_on_the_path(streams: str | None) -> None:
    """The plain kernels on small sizes: this checks the path's own cuts, not a fast kernel."""
    shape = replace(kernel_cases.EXPERTS, width=32, hidden=32, experts_per_head=16, chosen=2)
    case = layer_path.PathCase(tokens=300, seed=4, rows_per_product=64, heads=4, query_heads=8, key_heads=2,
                               head_size=16, shape=shape)
    source = torch.Generator().manual_seed(5)
    gate_up, down = torch.randn(16, 64, 32, generator=source), torch.randn(16, 32, 32, generator=source)

    def attend(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
               sink: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parts = [attention_plain(row, key, value, sink) for row in query.split(1)]
        return torch.cat([part[0] for part in parts]).to(torch.bfloat16), torch.cat([part[1] for part in parts], 1)

    def head(inputs: torch.Tensor, choice: torch.Tensor, share: torch.Tensor) -> torch.Tensor:
        return piece_plain(inputs, choice, share, gate_up, down, kernel_cases.GATE)

    kernel = stream_cases.KERNELS[streams] if streams else None
    one, two = (layer_path.run_path(case, attend, sparks, "cpu", head, kernel) for sparks in (1, 2))
    assert case.edges(2) == [(0, 128), (128, 300)]
    assert one.shape == (300, 512 if streams else 128) and torch.isfinite(one).all()
    assert kernel_bench.same_bytes(one, two)


@pytest.mark.parametrize("streams", (None, "plain-streams"))
def test_the_record_of_the_path_names_the_pass_behind_its_digest(streams: str | None, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """Another form of the mixing table gives other bytes, so the settings beside the digest must tell it."""
    bench = make_bench(tmp_path)
    vars(bench.run.args).update(bits=["16-bit"], clips=[], tokens=[], no_path=False, path_tokens=300, streams=streams)
    monkeypatch.setattr(a03_attention_cut, "accuracy_case", lambda *given: None)
    monkeypatch.setattr(a03_attention_cut.cases, "chosen_clips", lambda args: [])
    monkeypatch.setattr(a03_attention_cut, "run_path", lambda *given, **more: torch.zeros(2))
    a03_attention_cut.body(bench)
    (written,) = [json.loads(path.read_text()) for path in (tmp_path / "out").glob("*.json")]
    wanted = asdict(layer_path.PathCase(300, 0).recipe()) if streams else None
    assert written["settings"]["recipe"] == wanted and written["record_version"] >= 3


def test_garbage_is_finite_in_every_type() -> None:
    tensors = tuple(torch.zeros(4, 4, dtype=kind) for kind in (torch.bfloat16, torch.float32, torch.int8, torch.uint8))
    for pattern in kernel_stress.PATTERNS:
        kernel_stress.garbage(tensors, pattern)
        for tensor in tensors:
            assert torch.isfinite(tensor.float()).all() and (tensor != 0).all()
