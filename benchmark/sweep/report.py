"""Summarize a completed sweep session and its findings.

Leave source records in place. Pass report text through the matrix runner's
redactor and this rig's own, and refuse to write either file if a private
identifier remains in either.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .compare import audio_line
from .matrix import FULL_RENDER_BAR, WAIVED_BAR, read_config, shareable
from .records import read_record

COLUMNS = ("cell", "template", "label", "observed", "legs", "cold", "warm", "nrms",
           "max_abs", "frames", "verdict")


def _row(record: dict) -> dict:
    # read_record has checked the shapes read here: tables, and a table per leg.
    # A cell key a hand edit removed leaves a blank, not a traceback.
    cell, legs = record["cell"], record.get("legs") or {}
    fidelity = record.get("fidelity") or {}
    return {
        "cell": cell.get("id", ""), "label": cell.get("label", ""),
        "verdict": record.get("verdict", ""),
        "template": " ".join(str(cell.get(key, "")) for key in ("template", "preset", "attention")),
        "observed": record.get("observed", "not-run"),
        # The verdict scores the cold leg; a later leg that crashed would
        # otherwise leave no mark on the table.
        "legs": " ".join(f"{name}={leg.get('outcome', '')}" for name, leg in legs.items()),
        "cold": legs.get("cold", {}).get("wall_s", ""),
        "warm": legs.get("warm", {}).get("wall_s", ""),
        "nrms": fidelity.get("nrms", ""), "max_abs": fidelity.get("max_abs", ""),
        "frames": legs.get("warm", {}).get("frames", legs.get("cold", {}).get("frames", "")),
        "pin": record.get("pin") or {},
    }


def _current_paths(out: Path) -> list[Path]:
    """Every current cell record's file. A retained attempt is not one."""
    return [path for path in sorted((out / "cells").glob("*.json"))
            if ".attempt" not in path.name]


def records_for(out: Path, session: str) -> list[dict]:
    """Every current cell record for one session that can be read.

    A retained attempt is not a row: the runner keeps it under ``.attempt`` so
    an infra failure stays visible, and counting it would list the cell twice
    and could publish a dead pin as the session's. A record that cannot be
    read is no row either; ``unreadable_records`` names it.
    """
    records = []
    for path in _current_paths(out):
        record = read_record(path)
        cell = record.get("cell") if isinstance(record, dict) else None
        if record and isinstance(cell, dict) and cell.get("session") == session:
            records.append(record)
    return records


def unreadable_records(out: Path) -> list[str]:
    """The current record files that cannot be read, which no session can claim.

    A record cut short before writes were whole reads as unsettled: the next
    resume keeps it aside and runs its cell again.
    """
    return [path.name for path in _current_paths(out) if read_record(path) is None]


def build(records: list[dict], session: str, unreadable: list[str] | None = None) -> dict:
    """The table, the findings, and the numbers measured against no floor, apart.

    A full-render line is a measurement against no floor, unlike a step-nrms
    line over a calibrated one; mixed into the findings list it would read as a
    fault, and on this matrix it would outnumber them. The split is per line,
    not per record, and it matches the line the runner stored under
    ``full_render`` rather than a finding's wording: one cell can carry a real
    fault and a full-render number at once, and routing the whole record would
    file the fault here.

    An audio compare is listed apart from the pixel columns: envelope
    correlation has no calibrated threshold, so it is reported and never
    scored, and a compare the harness could not make is in the findings list
    as well, as the CHECK it is.

    A waived-render number never reaches the findings list: the class K waiver
    admits that deviation, whether the matrix names the kernel as approximate
    or the leg rendered under a granted class K card, so the runner files it as
    a note. It is collected here from its own key, because the number is the
    deliverable of those cells and a table column alone does not say what it
    measured.
    """
    rows = [_row(record) for record in records]
    findings: list[str] = []
    full_render: list[str] = []
    for record, row in zip(records, rows, strict=True):
        measured = record.get("full_render")
        for detail in record.get("findings") or []:
            line = f"- `{row['cell']}` {row['template']}: {detail}"
            (full_render if measured and detail == measured else findings).append(line)
    waived = [f"- `{row['cell']}` {row['template']}: {record['waived_render']}"
              for record, row in zip(records, rows, strict=True)
              if record.get("waived_render")]
    # The nrms and max_abs columns are pixels only. An audio leg's compare is
    # listed on its own, because no threshold scores it.
    audio = [f"- `{row['cell']}` {row['template']}: "
             f"{audio_line((record.get('fidelity') or {})['audio'])}"
             for record, row in zip(records, rows, strict=True)
             if isinstance((record.get("fidelity") or {}).get("audio"), dict)]
    unique_pins: list[dict] = []
    seen_pins: set[str] = set()
    for record in records:
        pin = record.get("pin") or {}
        key = json.dumps(pin, sort_keys=True, default=str)
        if key not in seen_pins:
            seen_pins.add(key)
            unique_pins.append(pin)
    # The pin holds more than the keys a resume compares (the pack's commit, the
    # driver's address), so the keys that differ are named: the reader can then
    # tell two builds from one build recorded twice.
    differs = sorted({key for pin in unique_pins for key in pin}
                     - {key for key in (unique_pins[0] if unique_pins else {})
                        if all(key in pin and pin[key] == unique_pins[0][key]
                               for pin in unique_pins)})
    summary_pin: dict = (
        {} if not unique_pins
        else unique_pins[0] if len(unique_pins) == 1
        else {"mixed": True, "count": len(unique_pins), "differs": differs,
              "pins": unique_pins}
    )
    return {"session": session, "rows": rows, "findings": findings,
            "full_render": full_render, "waived": waived, "audio": audio,
            "unreadable": list(unreadable or []),
            "pin": summary_pin}


def render(payload: dict) -> str:
    """The markdown for one payload. main passes the redacted one, so no
    private path reaches the file the operator pastes."""
    lines = [f"# sweep summary: {payload['session']} session", "",
             "| " + " | ".join(COLUMNS) + " |",
             "|" + "|".join("---" for _ in COLUMNS) + "|"]
    lines += ["| " + " | ".join(str(row[name]) for name in COLUMNS) + " |"
              for row in payload["rows"]]
    lines += ["", "## findings", ""]
    lines += payload["findings"] or ["- none"]
    lines += ["", f"## full-render measurements ({FULL_RENDER_BAR})", "",
              "These cells have no probe leg, so each number compares two full warm "
              "renders and has no floor. Step-nrms checks are in the findings list above. "
              "A cell listed here may also carry a fault there; read the verdict column.",
              ""]
    lines += payload.get("full_render") or ["- none"]
    lines += ["", f"## waived-render measurements ({WAIVED_BAR})", "",
              "These cells hold a render the runtime already knows to be wrong: a kernel the matrix "
              "names as approximate, or a leg that rendered under a granted class K card. Each "
              "number is the deviation the waiver admits, measured against no floor. None of "
              "them is a check: the render is the PASS and the number is the result.", ""]
    lines += payload.get("waived") or ["- none"]
    lines += ["", "## audio comparisons", "",
              "Each audio leg against its reference, apart from the pixel columns above. "
              "A different file count, sample rate, channel count or length is not "
              "compared and reads CHECK. Envelope correlation is not a calibrated fidelity "
              "threshold, so no number here changes a verdict.", ""]
    lines += payload.get("audio") or ["- none"]
    if payload.get("unreadable"):
        lines += ["", "## unreadable records", "",
                  "These record files could not be read, so no session claims them and the "
                  "table above leaves their cells out. Each was cut short before record "
                  "writes were whole, or edited by hand. The next resume keeps each aside and "
                  "runs its cell again.", ""]
        lines += [f"- `{name}`" for name in payload["unreadable"]]
    if payload.get("pin", {}).get("mixed"):
        lines += ["", "## mixed build pins", "",
                  f"Records in this summary come from {payload['pin'].get('count')} distinct "
                  "build pins, which differ in "
                  f"{', '.join(f'`{key}`' for key in payload['pin'].get('differs') or []) or 'no named key'}"
                  ". Each row's own pin is in the JSON summary.", ""]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmark.sweep.report",
        description="Write a sanitized summary table and findings list under the out dir.")
    parser.add_argument("--config", required=True, help="sweep TOML (see sweep.example.toml)")
    parser.add_argument("--session", required=True, choices=("local", "cluster"))
    args = parser.parse_args(argv)
    config = read_config(parser, args.config)
    out = config["out_dir"]
    records = records_for(out, args.session)
    payload = build(records, args.session, unreadable_records(out))
    # A record carries the driver it ran against, which today's config may not name.
    drivers = sorted({str((record.get("pin") or {}).get("driver") or "") for record in records})
    loras = {str(lora.get("name") or "") for record in records
             for lora in record["cell"].get("loras") or [] if isinstance(lora, dict)}
    sanitized, survivors = shareable(payload, config, drivers, loras)
    text = render(sanitized)
    serialized = json.dumps(sanitized, indent=2, default=str)
    # Both files are shared, so both are checked before either is written.
    if leaked := [*survivors(text, sanitized), *survivors(serialized, sanitized)]:
        parser.error(f"{len(leaked)} private value(s) survive in the summary, so nothing "
                     "was written")
    (out / f"summary_{args.session}.md").write_text(text)
    (out / f"summary_{args.session}.json").write_text(serialized)
    print(text)
    print(f"wrote {out / f'summary_{args.session}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
