"""A12: its cases, the table that names a winner, and a whole session in small."""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.engine import a12_expert_groups as a12  # noqa: E402
from benchmark.engine import group_table, guard, kernel_bench  # noqa: E402
from benchmark.engine.probe_table import Row  # noqa: E402

from dgx_monarch.engine.kernels.expert_groups import Grouping  # noqa: E402

COMMON = ["--role", "worker", "--out"]


ROUTER = 14.0  # what the plan's router takes longer than the stand-in, in these made-up rows


def today(name: str, ms: float, minute: int, group: str = "540p", same: bool | None = None) -> Row:
    return Row(f"{group} {name}", f"2027-01-01T00:{minute:02}:00Z", ms,
               {"unpack": 79.0, "gate_up": 134.0, "down": 67.0}, 2400.0,
               extra={"set": group, "same_bytes": same, "ms_with_the_plans_router": ms + ROUTER,
                      "queueing": {"cpu_ms_a_layer": 4.0, "cpu_ms_a_piece": 0.5, "kept_ahead": True}})


def case(groups: tuple[int, int, int], ms: float, gate_up: float, down: float, minute: int, same: bool = True,
         group: str = "540p", ahead: bool = True) -> Row:
    sizes = dict(zip(("gate_up", "down", "buffers"), groups, strict=True))
    return Row(f"{group} {a12.label(Grouping(*groups))}", f"2027-01-01T00:{minute:02}:00Z", ms,
               {"unpack": 0.0, "gate_up": gate_up, "down": down}, 2400.0,
               extra={"set": group, "same_bytes": same, "groups": sizes, "ms_with_the_plans_router": ms + ROUTER,
                      "queueing": {"cpu_ms_a_layer": 24.0, "cpu_ms_a_piece": 3.0, "kept_ahead": ahead,
                                   "group_launches": 3072}})


def session(*rows: Row, end_ms: float = 310.0) -> list[Row]:
    return [today("today-start", 309.0, 0), *rows, today("today-end", end_ms, 59)]


def words(rows: list[Row]) -> str:
    return "\n".join(group_table.verdict("540p", rows))


def test_the_quickest_choice_wins_and_its_lead_is_named() -> None:
    rows = session(case((1, 2, 1), 290.0, 160.0, 80.0, 1), case((2, 4, 2), 260.0, 140.0, 70.0, 2),
                   case((4, 8, 2), 280.0, 139.0, 90.0, 3))
    said = words(rows)
    assert "540p groups-2-4-x2 WINS" in said and "saves +49.0 ms (+15.9%" in said
    assert "next best is 540p groups-4-8-x2 with 280.0 ms, 20.0 ms (7.1%) behind" in said and "too close" not in said
    # Each size comes from the stage it is for, with the same number of buffers.
    assert group_table.best_sizes(rows) == (4, 4, 2)
    shown = group_table.report(rows, ["540p groups-2-4-x2", "540p groups-9-9-x1"])
    (line,) = [line for line in shown.splitlines() if line.startswith("540p groups-2-4-x2 ") and "WINS" not in line]
    # 20 of the 24 ms are the groups' own: today's form takes 4 for everything else.
    assert line.split() == ["540p", "groups-2-4-x2", "0.0", "140.0", "70.0", "260.0", "24.0", "6.5", "yes", "2400",
                            "equal"]
    assert "Not measured yet: 540p groups-9-9-x1" in shown


def goal(*rows: Row) -> str:
    return "\n".join(group_table.goal(rows))


def test_the_goal_is_met_by_whatever_is_quickest_and_today_counts_with_its_slower_run() -> None:
    slower = case((2, 4, 1), 275.0, 150.0, 80.0, 1)
    said = goal(today("today-start", 265.0, 0), slower, today("today-end", 266.0, 59))
    assert "for a 540p layer with 4-bit weights: MET, with 266.0 ms by 540p today-end" in said
    assert "missed by 1.0 ms, with 271.0 ms by 540p today-end" in goal(
        today("today-start", 269.0, 0), slower, today("today-end", 271.0, 59))
    assert "missed by 10.0 ms, with 280.0 ms" in goal(*session(case((4, 8, 2), 280.0, 139.0, 90.0, 3)))


def test_the_goal_is_judged_over_the_sets_of_all_sessions() -> None:
    best = [today("today-start", 309.0, 0, "540p best"), case((4, 4, 1), 262.0, 140.0, 75.0, 1, group="540p best"),
            today("today-end", 310.0, 2, "540p best")]
    first = session(case((2, 4, 1), 280.0, 150.0, 80.0, 1))
    shown = group_table.report([*first, *best], [])
    assert shown.count("GOAL of 270 ms") == 1 and "MET, with 262.0 ms by 540p best groups-4-4-x1" in shown
    drifted = [*best[:2], today("today-end", 330.0, 2, "540p best")]
    said = goal(*first, *drifted)
    assert "missed by 10.0 ms" in said and "540p best does not count: today's form drifted" in said
    assert "NO VERDICT" in goal(*drifted) and "MET" not in goal(*drifted)
    large = replace(best[1], name="720p6s best groups-4-4-x1", extra={**best[1].extra, "set": "720p6s best"})
    assert goal(large) == ""
    judged = {one.group for number in (1, 2, 3) for one in a12.session_cases(number, Grouping(2, 4))
              if one.clip == "540p" and one.form == "fp4-pass"}
    assert judged == set(group_table.GOAL_SETS)


def test_the_goal_names_the_router_and_the_clock_behind_its_figure() -> None:
    said = goal(*session(case((2, 4, 1), 260.0, 140.0, 70.0, 1)))
    assert "MET, with 260.0 ms" in said and "router in this time is a stand-in" in said
    assert "allowance for a real router: missed by 4.0 ms, with 274.0 ms" in said
    assert "this Spark at 2400 MHz" in said and "capped lower needs its own run" in said
    assert "IN DOUBT" not in said


def test_a_gpu_that_may_have_waited_for_the_cpu_is_named_in_every_place() -> None:
    dry = session(case((2, 4, 1), 260.0, 140.0, 70.0, 1, ahead=False))
    assert " NO " in group_table.table(dry)
    assert "IN DOUBT, the CPU did not stay ahead of the GPU in 540p groups-2-4-x1" in words(dry)
    assert "GOAL IN DOUBT" in goal(*dry)
    assert "IN DOUBT" not in words(session(case((2, 4, 1), 260.0, 140.0, 70.0, 1)))


def test_todays_form_with_changing_bytes_gives_no_verdict() -> None:
    rows = [today("today-start", 309.0, 0), case((2, 4, 1), 260.0, 140.0, 70.0, 1),
            today("today-end", 310.0, 2, same=False)]
    assert "NO VERDICT (today's form did not give the same bytes each time)" in words(rows)
    assert "MET" not in goal(*rows) and group_table.best_sizes(rows) is None


@pytest.mark.parametrize("fault", ("drift", "no end", "no start"))
def test_no_verdict_when_todays_form_drifted_or_is_missing(fault: str) -> None:
    good = case((2, 4, 1), 260.0, 140.0, 70.0, 2)
    rows = session(good, end_ms=316.0 if fault == "drift" else 310.0)
    if fault != "drift":
        rows = rows[:-1] if fault == "no end" else rows[1:]
    said = words(rows)
    assert "NO VERDICT" in said and "WINS" not in said and "260.0 ms" in said and "MET" not in goal(*rows)
    assert ("drifted by 2.3%" in said) == (fault == "drift")
    assert group_table.best_sizes(rows) is None


@pytest.mark.parametrize("same", (None, False))
def test_a_rerun_that_stopped_early_changes_no_verdict(same: bool | None) -> None:
    """Its new start was not timed around the cases at hand, so no figure may be held against it."""
    whole = [today("today-start", 300.0, 0), case((2, 4, 1), 280.0, 150.0, 80.0, 1), today("today-end", 300.0, 2)]
    start = today("today-start", 270.0, 3, same=same)
    start.extra["queueing"].update(cpu_ms_a_layer=1.0, kept_ahead=False)
    again = [*whole, start]
    assert "540p groups-2-4-x1 WINS" in words(whole) and words(again) == words(whole)
    assert "missed by 10.0 ms, with 280.0 ms by 540p groups-2-4-x1" in goal(*whole) and goal(*again) == goal(*whole)
    assert group_table.best_sizes(again) == group_table.best_sizes(whole) == (2, 4, 1)
    assert group_table.start_us(again, whole[1]) == group_table.start_us(whole, whole[1])
    # Nor may a slow new start hide a goal that today's form met, or a case of other bytes the runs around it.
    wrong = [today("today-start", 265.0, 0), case((1, 2, 1), 200.0, 90.0, 40.0, 1, same=False),
             today("today-end", 266.0, 2)]
    assert "MET, with 266.0 ms" in goal(*wrong) and goal(*wrong, today("today-start", 300.0, 3)) == goal(*wrong)
    # A new case without an end after it still leaves the set without a verdict.
    assert "NO VERDICT" in words([*again, case((2, 4, 1), 200.0, 90.0, 40.0, 4)])


def test_a_case_with_other_bytes_cannot_win() -> None:
    rows = session(case((1, 2, 1), 200.0, 90.0, 40.0, 1, same=False), case((2, 4, 1), 305.0, 165.0, 80.0, 2))
    said = words(rows)
    assert "OTHER BYTES than the full unpacking in 540p groups-1-2-x1" in said and "NO CLEAR WINNER" in said
    assert group_table.best_sizes(rows) == (2, 4, 1) and "DIFFERENT" in group_table.table(rows)
    assert "TODAY'S FORM WINS" in words(session(case((2, 4, 1), 330.0, 190.0, 90.0, 2)))
    assert "nothing to compare" in words(session(case((1, 2, 1), 200.0, 90.0, 40.0, 1, same=False)))
    close = session(case((1, 2, 1), 261.0, 141.0, 70.0, 1), case((2, 4, 1), 260.0, 140.0, 70.0, 2))
    assert "too close to call" in words(close)
    assert "no records" in group_table.report([], [])


def asked(folder: Path, *given: str) -> guard.Need:
    found: list[guard.Need] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(guard, "run", lambda module, args, argv, need, measure: found.append(need) or 0)
        assert a12.main([*COMMON, str(folder), *given]) == 0
    return found[0]


@pytest.mark.parametrize("session_number", ("1", "2", "3"))
def test_a_session_fits_into_ten_minutes(session_number: str, tmp_path: Path) -> None:
    need = asked(tmp_path, "--session", session_number, "--groups", "2", "4", "--buffers", "2")
    minutes = (need.limit_s / 60 - 5) / 2  # as kernel_bench.run makes the limit from the plan
    print(f"session {session_number}: {minutes:.1f} minutes planned, {need.memory / kernel_bench.GIB:.1f} GiB")
    assert 1 < minutes < 10 and need.memory < 60 * kernel_bench.GIB


def test_the_plan_counts_pinned_memory_that_torch_keeps() -> None:
    gib = kernel_bench.GIB
    (pinned,) = [one for one in a12.session_cases(3, Grouping(2, 4)) if one.weights_in == "pinned"]
    large = a12.Case("large", "large", "720p-25fps", "int8-inside")
    kept = pinned.layer_case(0).memory()["weights"]
    after, before = (a12.planned(order, 1.0)[0] for order in ([pinned, large], [large, pinned]))
    assert kept > 3 * gib and after >= large.memory() + kept + 2 * gib
    assert before < after  # so the session runs its pinned case after every larger one
    chosen = a12.session_cases(3, Grouping(2, 4))
    later = chosen[chosen.index(pinned) + 1:]
    assert [one.name for one in later] == ["540p slots today-end"]


def test_a_case_is_held_against_the_bytes_of_the_form_without_groups(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """A session in which one case, and then today's form itself, comes out with other bytes."""
    import torch
    made: list[str] = []

    class Fake:
        def __init__(self, case: Any, device: str) -> None:
            made.append("grouped" if case.groups else "today")
            wrong = case.groups == Grouping(1, 2) or (not case.groups and made.count("today") == 2)
            self.out = torch.full((3,), 2.0 if wrong else 1.0)

        def __call__(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(a12, "Layer", Fake)
    monkeypatch.setattr(a12, "stage_times", lambda layer: {"route": 1.0})
    monkeypatch.setattr(a12, "queueing", lambda layer, device: {"cpu_ms_a_layer": 1.0, "kept_ahead": True})
    args = kernel_bench.parser("a12", "A test.").parse_args([*COMMON, str(tmp_path)])
    bench = kernel_bench.Bench(guard.Run(args, args.role, tmp_path, tmp_path, tmp_path / "watch.jsonl"),
                               device="cpu", seconds=0.0, least_samples=1)
    monkeypatch.setattr(a12.probe_table, "DRIFT_LIMIT", 1e9)
    first, wrong, right, *_, last = a12.session_cases(1, None)
    running = a12.Session(bench, 0)
    for one in (first, wrong, right, last):
        running.run(one)
    records = sorted((json.loads(path.read_text()) for path in tmp_path.glob("*.json")),
                     key=lambda record: [first.name, wrong.name, right.name, last.name].index(record["summary"]["probe"]))
    assert [record["summary"]["extra"]["same_bytes"] for record in records] == [None, False, True, False]
    assert [record["summary"]["passed"] for record in records] == [None, False, True, False]
    assert records[0]["summary"]["marks"] == []  # the first run has nothing to be compared with


def test_session_1_has_every_size_with_one_and_with_two_buffers() -> None:
    made = a12.session_cases(1, None)
    assert [one.groups for one in made] == [None, *(Grouping(gate_up, down, buffers) for buffers in (1, 2)
                                                    for gate_up, down in ((1, 2), (2, 4), (4, 8))), None]
    later = [one for number in (2, 3) for one in a12.session_cases(number, Grouping(4, 4, 2))]
    assert {one.groups for one in later} == {None, Grouping(4, 4, 2)}
    assert {one.weights_in for one in later} == {"gpu", "registered", "pinned"}
    assert len({one.name for one in [*made, *later]}) == len(made) + len(later)
    for group in {one.group for one in later}:
        mine = [one for one in later if one.group == group]
        assert mine[0].groups is mine[-1].groups is None and all(one.groups for one in mine[1:-1])


def test_later_sessions_need_sizes(tmp_path: Path) -> None:
    for given in (["--session", "2"], ["--session", "3"], ["--session", "2", "--groups", "0", "4"]):
        with pytest.raises(SystemExit):
            a12.main([*COMMON, str(tmp_path), *given])


def test_whole_sessions_in_small(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Session 1 with every kernel run by Triton's interpreter, then session 2 with the sizes that it finds."""
    pytest.importorskip("triton")
    from benchmark.engine import expert_runs
    from benchmark.engine import kernel_cases as cases
    from benchmark.engine.expert_layer import Layer
    from benchmark.engine.expert_probes import Spent

    from dgx_monarch.engine.kernels.expert_layout import ExpertShape
    from engine_interpreter_helpers import interpreted

    small = ExpertShape(width=256, hidden=256, experts_per_head=4, chosen=2, heads=1)
    usual, in_slots = a12.Case.layer_case, cases.in_slots

    def stages(layer: Layer) -> dict[str, float]:
        groups = layer.case.groups
        return {"route": 1.0, "unpack": 0.0, "gate_up": float(groups.gate_up) if groups else 9.0,
                "down": 9.0 - groups.down if groups else 9.0}

    class Queue:
        def __init__(self, device: str) -> None:
            pass

        def __call__(self, batch: list[Callable[[], None]]) -> Spent:
            for start in batch:
                start()
            return Spent(1.0, 0.5, True)

    def watched(module: str, args: Any, argv: object, need: object, measure: Callable[[guard.Run], None]) -> int:
        args.out.mkdir(exist_ok=True)
        try:
            measure(guard.Run(args, args.role, args.out, tmp_path, tmp_path / "watch.jsonl"))
        except SystemExit as end:
            return int(end.code or 0)
        return 0

    with pytest.MonkeyPatch.context() as patch:
        running = interpreted.__wrapped__(patch) if hasattr(interpreted, "__wrapped__") else \
            interpreted._get_wrapped_function()(patch)
        next(running)
        for more, (name, clip) in enumerate(cases.CLIPS.items()):  # sizes of their own, so that no two are one case
            patch.setitem(cases.CLIPS, name, replace(clip, tokens=20 + more))
        patch.setattr(a12.Case, "layer_case", lambda self, seed: replace(usual(self, seed), shape=small))
        patch.setattr(a12, "check_numbers", lambda *rest: None)
        patch.setattr(a12, "stage_times", stages)
        patch.setattr(expert_runs, "HeldQueue", Queue)
        patch.setattr(cases, "in_slots", lambda packed, memory, device: in_slots(packed, "system", device))
        patch.setattr(guard, "run", watched)
        patch.setattr(kernel_bench, "Bench", partial(kernel_bench.Bench, device="cpu", least_samples=1))
        patch.setattr(a12.probe_table, "DRIFT_LIMIT", 1e9)
        patch.setenv("TRITON_CACHE_DIR", "unused")
        out = tmp_path / "out"
        for number in ("1", "2", "3"):
            assert a12.main([*COMMON, str(out), "--seconds", "0", "--session", number]) == 0
        said = capsys.readouterr().out
        assert a12.main([*COMMON, str(out), "--seconds", "0", "--table"]) == 0
        next(running, None)
    records = [json.loads(path.read_text()) for path in out.glob("*.json")]
    assert len(records) == 8 + 12 + 12 and all(record["summary"]["passed"] is not False for record in records)
    first = [record["summary"]["case"] for record in records if record["summary"]["passed"] is None]
    assert sorted(first) == sorted(f"{one} today-start" for one in (
        "540p", *(f"{clip} best" for clip in a12.CLIPS), *(f"{clip} int8" for clip in a12.INT8_CLIPS), "540p slots"))
    assert "540p best groups-1-8-x1" in said  # the best of each stage above, from two different runs
    grouped = [record["summary"]["extra"] for record in records if record["summary"]["extra"]["groups"]]
    assert all(one["same_bytes"] is True and one["queueing"]["group_launches"] > 0 for one in grouped)
    table = capsys.readouterr().out
    assert "NO VERDICT" not in table and "720p6s int8 copied groups-1-8-x1" in table
