"""The table of A11 and the reading rules of its plan, on made-up records."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.engine import probe_table  # noqa: E402
from benchmark.engine.probe_table import Row  # noqa: E402

TODAY = {"route": 12.0, "sort": 2.0, "gather": 17.0, "unpack": 79.0, "gate_up": 174.0, "down": 67.0, "add_up": 11.0}


def session(*rows: tuple[str, float, dict[str, float]], end_ms: float = 361.0, **options: Any) -> list[Row]:
    """Rows between two runs of today's form, one a minute; ``options`` change every row but those two."""
    made = [Row("today-start", "2027-01-01T00:00:00Z", 360.0, TODAY, 2400.0)]
    for number, (name, ms, stages) in enumerate(rows, 1):
        made.append(Row(name, f"2027-01-01T00:{number:02}:00Z", ms, stages, **{"clock_mhz": 2400.0, **options}))
    return [*made, Row("today-end", "2027-01-01T00:59:00Z", end_ms, TODAY, 2400.0)]


def sentence(rows: list[Row], start: str) -> str:
    (found,) = [line for line in probe_table.Reader(rows).read() if line.startswith(start)]
    return found


def verdicts(rows: list[Row]) -> str:
    return "\n".join(probe_table.Reader(rows).read())


def half(name: str, ms: float, stages: dict[str, float], today: dict[str, float], clock: float = 2400.0,
         today_clock: float = 2400.0, same: bool = True) -> Row:
    """A case d as its record holds it, with today's form of the same size."""
    return Row(name, "", ms, stages, clock, extra={
        "today": {"stages_ms": today, "clock_mhz": today_clock}, "same_bytes_as_today": same})


def halves(small: float, large: float, end_ms: float = 361.0, clock: float = 2400.0) -> list[Row]:
    """A session with both cases d. Case a is far off, so that a comparison with it would show."""
    rows = session(("a-720p-25fps", 930.0, products(100, 20)), ("d-540p", 0.0, {}), ("d-720p-25fps", 0.0, {}),
                   end_ms=end_ms)
    made = (half("d-540p", 340.0, products(small, 67), TODAY, clock),
            half("d-720p-25fps", 900.0, products(large, 208), products(559, 208)))
    rows[2:4] = [replace(row, started=old.started) for row, old in zip(made, rows[2:4], strict=True)]
    return rows


def products(gate_up: float, down: float) -> dict[str, float]:
    return {"gate_up": gate_up, "down": down}


def test_the_session_counts_only_if_todays_form_stays_within_2_percent() -> None:
    assert "the session counts" in sentence(session(), "Session")
    rows = session(("a-540p", 280.0, products(174, 67)), end_ms=368.0)
    assert "DOES NOT COUNT" in sentence(rows, "Session")
    assert "NO VERDICT (today's form drifted by 2.2%)" in sentence(rows, "a, 540p")
    assert "not finished" in sentence(rows[:-1], "Session")
    assert "NO VERDICT (today's form was not timed" in sentence(rows[:-1], "a, 540p")


def test_a_stopped_session_is_read_as_a_whole() -> None:
    """Cases before a stop stand between their own start and the start of the next command."""
    rows = session(("a-540p", 280.0, products(174, 67)))[:-1]
    rows.append(Row("today-start", "2027-01-01T01:00:00Z", 361.0, TODAY, 2400.0))
    rows.append(Row("b-540p", "2027-01-01T01:01:00Z", 240.0, products(140, 60), 2400.0, wrong="on purpose"))
    rows.append(Row("today-end", "2027-01-01T01:02:00Z", 362.0, TODAY, 2400.0))
    assert "NO VERDICT" not in sentence(rows, "b, 540p")
    shown = probe_table.report(rows, ["a-540p", "b-540p", "c-540p"])
    assert "Not measured yet: c-540p. Go on with --cases c-540p" in shown


@pytest.mark.parametrize(("gate", "down", "word"), [(165.0, 62.0, "Stop variant 1"), (145.0, 55.0, "stays open")])
def test_b_decides_about_variant_1(gate: float, down: float, word: str) -> None:
    rows = session(("a-540p", 280.0, products(174, 67)), ("b-540p", 240.0, products(gate, down)))
    assert word in sentence(rows, "b, 540p")


@pytest.mark.parametrize(("small", "large", "word"), [(60.0, 195.0, "Drop variant 5"), (50.0, 195.0, "stays open")])
def test_c_decides_about_variant_5(small: float, large: float, word: str) -> None:
    rows = session(("b-540p", 240.0, products(145, 62)), ("b-720p-25fps", 800.0, products(530, 200)),
                   ("c-540p", 230.0, products(145, small)), ("c-720p-25fps", 790.0, products(530, large)))
    assert word in sentence(rows, "c: ")


@pytest.mark.parametrize(("small", "large", "word"), [
    (150.0, 480.0, "Take variant 2"), (172.0, 550.0, "Run session 2"), (162.0, 520.0, "no clear answer")])
def test_d_decides_about_variant_2(small: float, large: float, word: str) -> None:
    assert word in sentence(halves(small, large), "d: ")


def test_d_is_compared_with_todays_form_of_its_own_size() -> None:
    said = sentence(halves(150.0, 480.0), "d, 720p-25fps")
    assert "against today's form gate and up gains +79.0 ms" in said and "down +0.0 ms" in said
    assert "bytes are those of today's tiles" in said
    rows = halves(150.0, 480.0)
    rows[2] = replace(rows[2], extra={**rows[2].extra, "same_bytes_as_today": False})
    assert "the twin check decides" in sentence(rows, "d, 540p")


def test_d_has_no_clear_answer_when_only_the_clock_was_quicker() -> None:
    assert "no clear answer" in sentence(halves(155.0, 559.0, clock=2700.0), "d: ")


@pytest.mark.parametrize(("own", "slot", "first", "second"), [
    (275.0, 297.0, "not above 300", "read in place"), (310.0, 360.0, "drop variant 3", "time the copy"),
    (265.0, 640.0, "within 270", "copy first")])
def test_e_decides_about_int8_and_about_the_slots(own: float, slot: float, first: str, second: str) -> None:
    rows = session(("e-540p", own, TODAY), ("e-540p-registered", slot, TODAY))
    assert first in sentence(rows, "e, 540p:") and second in sentence(rows, "e, 540p, registered")


def test_h_says_what_the_engine_gains_and_warns_of_other_bytes() -> None:
    rows = session(("h-540p", 308.0, {}))
    rows[1] = replace(half("h-540p", 308.0, {**TODAY, "gather": 0.0, "gate_up": 134.0}, TODAY), started=rows[1].started)
    assert "takes 308.0 ms; gathering, gate and up gain +57.0 ms" in sentence(rows, "h, 540p")
    assert "bytes are those of today's form" in sentence(rows, "h, 540p")
    rows[1] = replace(rows[1], extra={**rows[1].extra, "same_bytes_as_today": False})
    assert "THE BYTES DIFFER" in sentence(rows, "h, 540p")


def unpacked(alone: float, reads: float | None, kept_ahead: bool = True, end_ms: float = 361.0) -> list[Row]:
    cases = [("f-alone", alone, {"unpack": alone})] + ([] if reads is None else [("f-reads", reads, {"unpack": reads})])
    return session(*cases, end_ms=end_ms, extra={"kept_ahead": kept_ahead}, whole_layer=False)


@pytest.mark.parametrize(("ms", "word"), [(30.0, "stay in the cache"), (76.0, "goes out to memory"),
                                          (50.0, "between the plan's two answers")])
def test_f_says_where_overwritten_weights_go(ms: float, word: str) -> None:
    rows = unpacked(ms, None)
    assert word in sentence(rows, "f-alone") and "NO VERDICT" not in verdicts(rows)
    assert "route A" not in verdicts(rows) and "one of its two cases is missing" in sentence(rows, "f: ")
    rows = unpacked(ms, ms, kept_ahead=False)
    for start in ("f-alone", "f-reads", "f: "):
        assert "NO VERDICT (the GPU ran out" in sentence(rows, start) and word not in sentence(rows, start)


@pytest.mark.parametrize(("alone", "reads", "word"), [
    (30.0, 30.0, "about 250 ms for route A"), (30.0, 76.0, "once other data streams past"),
    (76.0, 76.0, "goes out to memory. Route A falls to about 300 ms"), (30.0, 50.0, "only a part"),
    (36.0, 34.0, "only a part"), (76.0, 50.0, "Route A falls to about 300 ms"), (76.0, 30.0, "makes no sense")])
def test_f_grants_the_better_figure_only_if_both_cases_allow_it(alone: float, reads: float, word: str) -> None:
    rows = unpacked(alone, reads)
    assert word in sentence(rows, "f: ")
    assert ("better figure, about 250" in verdicts(rows)) == (alone == reads == 30.0)


def second(wide: float, summed: float, end_ms: float = 361.0, clock: float | None = 2400.0,
           wide_clock: float | None = None) -> list[Row]:
    """Session 2 at 540p, where a block costs 40,000 cycles and so waits for 103 of 174 ms."""
    rows = session(("g-512-540p", 174.0, {}), ("g-2048-540p", wide, {}), ("g-512-sum-540p", summed, {}),
                   end_ms=end_ms, whole_layer=False, clock_mhz=clock, wrong="made up")
    for place, steps in ((1, 8), (2, 32), (3, 8)):
        rows[place] = replace(rows[place], extra={"steps": steps, "blocks": 501_120})
    if wide_clock:
        rows[2] = replace(rows[2], clock_mhz=wide_clock)
    return rows


def test_session_2_tells_the_ends_of_a_block_from_its_loop() -> None:
    lines = probe_table.Reader(second(480.0, 120.0)).read()
    (ends,) = [line for line in lines if "start and end of the blocks" in line]
    assert "about 72 of 174 ms. A block costs about 40,000 cycles; its tensor work needs 16,384." in ends
    assert "waits for about 103 ms, and start and end are 70% of that (70% in cycles). The start and end are" in ends
    assert any("Work on the store" in line for line in lines) and "Nsight" not in verdicts(second(480.0, 120.0))
    assert "Most of the waiting is in the loop itself" in verdicts(second(696.0, 173.0))


def test_a_small_start_and_end_is_not_called_the_cause() -> None:
    """A step with 2,048 inputs is 5.5 percent cheaper here, but that explains 13 of 103 ms."""
    said = verdicts(second(658.0, 173.0))
    assert "about 13 of 174 ms" in said and "are 12% of that" in said
    assert "are the cause" not in said and "so the start and end are not the cause" in said
    assert "Most of the waiting is in the loop itself" in said


def test_session_2_gives_no_cause_when_the_clock_is_unknown_or_disagrees() -> None:
    for rows in (second(540.0, 173.0, clock=None), second(540.0, 173.0, wide_clock=2500.0)):
        said = verdicts(rows)
        assert "are the cause" not in said and "Time it again" in said and "Nsight" not in said


ORDERS = ("variant", "Route A", "route A", "session 2", "Nsight", "Work on", "cause", "in place.", "copy first", "300")


@pytest.mark.parametrize("fault", ("drift", "no end"))
def test_a_session_that_does_not_count_gives_no_orders(fault: str) -> None:
    """Every rule, with figures on which it would act: each says NO VERDICT, and none says what to do."""
    def made(end_ms: float) -> list[list[Row]]:
        products_only = (("a-540p", 280.0, products(174, 67)), ("a-720p-25fps", 930.0, products(559, 208)),
                         ("b-540p", 240.0, products(170, 65)), ("b-720p-25fps", 800.0, products(530, 200)),
                         ("c-540p", 230.0, products(170, 62)), ("c-720p-25fps", 790.0, products(530, 195)))
        return [session(*products_only, end_ms=end_ms), halves(150.0, 480.0, end_ms), halves(172.0, 550.0, end_ms),
                unpacked(30.0, 30.0, end_ms=end_ms), unpacked(30.0, 76.0, end_ms=end_ms),
                session(("e-540p", 310.0, TODAY), ("e-540p-registered", 400.0, TODAY), ("n-540p", 340.0, TODAY),
                        end_ms=end_ms), second(480.0, 120.0, end_ms), second(696.0, 173.0, end_ms)]

    for rows in made(361.0):
        assert any(word in verdicts(rows) for word in ORDERS) and "NO VERDICT" not in verdicts(rows)
    for rows in made(400.0 if fault == "drift" else 361.0):
        lines = probe_table.Reader(rows if fault == "drift" else rows[:-1]).read()
        assert ("DOES NOT COUNT" if fault == "drift" else "not finished") in lines[0]
        for line in lines[1:]:
            reason, _, measured = line.partition(")")
            assert "NO VERDICT (today's form" in reason, line
            assert not [word for word in ORDERS if word in measured], line


def test_one_doubtful_comparison_is_enough_to_hold_back_a_closing_line() -> None:
    """540p was timed in a good session and the large size in one that drifted."""
    rows = session(("b-540p", 240.0, products(145, 62)), ("c-540p", 230.0, products(145, 60)))
    later = session(("b-720p-25fps", 800.0, products(530, 200)), ("c-720p-25fps", 790.0, products(530, 195)),
                    end_ms=400.0)
    rows += [replace(row, started=row.started.replace("2027-01-01", "2027-01-02")) for row in later]
    assert "NO VERDICT" not in sentence(rows, "c, 540p") and "NO VERDICT" in sentence(rows, "c, 720p-25fps")
    assert sentence(rows, "c: ").startswith("c: NO VERDICT") and "variant 5" not in sentence(rows, "c: ")


def test_the_bytes_of_todays_form_are_shown_for_the_comparison_with_a5() -> None:
    rows = [replace(row, digest="ab" * 32) for row in session()]
    assert "starts with abababababab" in sentence(rows, "Today's form")
    rows[-1] = replace(rows[-1], digest="cd" * 32)
    assert "DIFFERENT BYTES" in sentence(rows, "Today's form")


def test_the_table_marks_probes_and_shows_stages_clock_and_cycles() -> None:
    rows = session(("b-540p", 240.0, products(140, 60)), wrong="on purpose")
    head, *lines = probe_table.table(rows).splitlines()
    assert head.split() == ["case", "route", "sort", "turn", "gather", "unpack", "gate+up", "down", "add", "up", "layer",
                            "ms", "MHz", "Mcycles", "numbers"]
    assert lines[0].split() == ["today-start", "12.0", "2.0", "-", "17.0", "79.0", "174.0", "67.0", "11.0", "360.0",
                                "2400", "864", "right"]
    assert lines[1].endswith("WRONG ON PURPOSE") and len(lines) == 3


def test_records_of_other_code_seeds_or_lengths_are_left_out(tmp_path: Path) -> None:
    import json

    def put(name: str, commit: str | None, seed: int, seconds: float = 10.0) -> None:
        summary = {"probe": name, "ms": {"median": 5.0}, "stages_ms": {}, "clock_mhz": None,
                   "wrong_numbers_on_purpose": None, "whole_layer": True, "extra": {}, "digest": "ab"}
        (tmp_path / f"{commit}-{seed}-{seconds}-a11-{name}-worker.json").write_text(json.dumps(
            {"summary": summary, "started": "2027", "settings": {"seed": seed, "seconds": seconds},
             "git": {"commit": commit}}))

    put("a-540p", "one", 1), put("b-540p", "two", 1), put("c-540p", "one", 2), put("d-540p", "one", 1, 1.0)
    put("e-540p", None, 1)
    (tmp_path / "x-a11-broken-worker.json").write_text("{")
    (row,) = probe_table.read_rows(tmp_path, "worker", 1, "one", 10.0)
    assert (row.name, row.digest) == ("a-540p", "ab")
    assert [row.name for row in probe_table.read_rows(tmp_path, "worker", 1, None, 10.0)] == ["e-540p"]
    assert "no records" in probe_table.report([], [])
