"""Build the campaign pages' header and family tables from exported CSV rows.

All values come from tools/campaign_stats.py exports, so the committed pages
can be checked without private source records. Tables count primary records;
exports also retain earlier attempts, and the summary JSON
(campaign_stats_index.summary_json) groups every field.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable

Row = dict[str, str]
LEGS = ("cold", "warm", "probe", "resident", "waived")
HOSTS = ("head", "sibling")
# The summary JSON's memory counters: (counter, stat each leg reports, worse direction).
KEY_MEMORY = (("MemAvailable", "min", min), ("MemFree", "min", min), ("AnonPages", "peak", max),
              ("Cached", "peak", max), ("Shmem", "peak", max), ("Active(anon)", "peak", max),
              ("Inactive(anon)", "peak", max), ("Active(file)", "peak", max), ("Inactive(file)", "peak", max))
VERDICTS = ("PASS", "PASS-capacity", "CHECK", "FINDING")
NCCL_LOADED_FROM = "2026-10-06"
NCCL_STAMP_NOTE = (
    f"Before {NCCL_LOADED_FROM} the sweep runner stamped the NCCL version torch was built against (2.29.7), "
    "but the hosts loaded 2.30.7. The records keep the stamped value.")
CAMPAIGNS = {
    "stable_source_2026-09": (
        "Stable-source campaign",
        "The main September campaign used a stable build, with nine earlier accepted records retained "
        "as a separate build group. The 35 selected cases that never ran have no export row. "
        "See [validation](../VALIDATION.md#campaign-summary) for coverage and remaining limitations. "
        "Three HunyuanImage BF16 local references ran on the uncapped second Spark after the first "
        "Spark refused the stock load for capacity. Their timings compare a capped pair with an uncapped GPU."),
    "sweep349_2026-09": (
        "Earlier 2026-09 sweep",
        "This sweep ran across changing builds and matrix labels before the stable-source campaign. "
        "Its records are not one directly comparable set. Later waves replaced some primary records; "
        "the export does not include every earlier snapshot. Early local runs sampled only the first "
        "Spark, so a one-host reference here reflects a monitoring difference. "
        "See [validation](../VALIDATION.md#campaign-summary) for coverage."),
    "followon_2026-09": (
        "98-record follow-on",
        "This campaign revisited 56 crashes and 35 dependent cases that had not run. It also repeated "
        "one Flux2 LoRA capacity refusal and refreshed six Flux2 local references. Six records were "
        "repeated on a later build; the groups below keep that distinction."),
}


def num(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def dist(values: Iterable[float | None]) -> dict[str, float] | None:
    data = sorted(v for v in values if v is not None)
    if not data:
        return None
    return {"n": len(data), "median": statistics.median(data), "min": data[0], "max": data[-1]}


def json_list(value: str) -> list:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except ValueError:
        return []
    return parsed if isinstance(parsed, list) else []


def primary(rows: list[Row]) -> list[Row]:
    return [r for r in rows if r.get("attempt") == "0"]


def template(row: Row) -> str:
    return row.get("cell.template", "").removeprefix("dgx-monarch-")


def kernel(row: Row) -> str:
    return row.get("cell.resolved_attention") or row.get("cell.attention") or "-"


def quant(row: Row) -> str:
    return row.get("cell.artifact_quant") or row.get("cell.quant") or "-"


def topology(row: Row) -> str:
    return row.get("derived.topology") or row.get("cell.preset") or "-"


def wall(row: Row, leg: str) -> float | None:
    if row.get(f"legs.{leg}.outcome") != "render":
        return None
    return num(row.get(f"legs.{leg}.wall_s"))


def mem(row: Row, leg: str, host: str, counter: str, stat: str) -> float | None:
    return num(row.get(f"legs.{leg}.memory.{host}.{counter}.{stat}"))


def references(rows: list[Row]) -> dict[str, Row]:
    return {r["cell_id"]: r for r in primary(rows)}


def ref_of(row: Row, refs: dict[str, Row]) -> Row | None:
    """Return the pair cell's one-GPU reference, excluding its auto-setting comparison."""
    if row.get("cell.session") != "cluster" or row.get("cell.reference.kind") != "cell":
        return None
    ref = refs.get(row.get("cell.reference.cell", ""))
    return ref if ref is not None and ref.get("cell.session") == "local" else None


def speedup(row: Row, refs: dict[str, Row]) -> float | None:
    ref = ref_of(row, refs)
    mine, theirs = wall(row, "warm"), wall(ref, "warm") if ref else None
    if mine and theirs:
        return theirs / mine
    return None


def group(rows: Iterable[Row], key: Callable[[Row], tuple]) -> list[tuple[tuple, list[Row]]]:
    out: dict[tuple, list[Row]] = defaultdict(list)
    for row in rows:
        out[key(row)].append(row)
    return sorted(out.items())


def table(header: list[str], body: list[list[str]], right: int = 1) -> list[str]:
    """A markdown table; columns from ``right`` on are right-aligned."""
    if not body:
        return ["No records.", ""]
    align = ["---" if i < right else "--:" for i in range(len(header))]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(cells) + " |" for cells in body]
    return [*lines, ""]


def family_title(family: str, campaign_title: str) -> str:
    return f"{family} ({campaign_title.lower()})"


def campaign_header(name: str, rows: list[Row]) -> list[str]:
    title, note = CAMPAIGNS.get(name, (name, ""))
    prim = primary(rows)
    dates = sorted(r.get("started", "")[:10] for r in prim if r.get("started"))
    span = f"{dates[0]} to {dates[-1]}" if dates else "undated"
    out = [f"## {title} ({span})", ""]
    if note:
        out += [note, ""]
    out += [f"{len(rows)} records: {len(prim)} primary and {len(rows) - len(prim)} attempt records. The tables "
            f"count the primary records; the export `benchmark/reports/{name}_cells.csv.gz` holds all {len(rows)}. "
            "The head ran under its 2100 MHz GPU clock cap and the sibling ran uncapped.", ""]
    pins = Counter((r.get("pin.monarch_commit", "")[:7], r.get("pin.source_digest", "") or "-") for r in prim)
    out += [f"**Build coverage.** {len(pins)} recorded build group(s), distinguished by repository "
            "revision and source manifest. The CSV retains both identifiers; groups below are ordered "
            "by record count. Results across groups are not a single-build comparison.", ""]
    out += table(["build group", "primary records"],
                 [[str(i), str(n)] for i, (_, n) in enumerate(
                     sorted(pins.items(), key=lambda kv: (-kv[1], kv[0])), 1)])
    other = []
    for label, column in (("ComfyUI", "pin.comfy_commit"), ("torch", "pin.torch"), ("NCCL", "pin.nccl"),
                          ("gate protocol", "pin.gate_protocol_version"), ("world", "pin.world")):
        values = Counter((r.get(column, "") or "-")[:12] if column == "pin.comfy_commit" else r.get(column, "") or "-"
                         for r in prim)
        other.append(f"{label} " + ", ".join(f"`{v}` ({n})" for v, n in sorted(values.items())))
    out += ["**Software and execution settings.** Values with primary-record counts: " + "; ".join(other) + ".", ""]
    # A row falls back to "9", after any date, only when the export has no `started`
    # column; an empty start time reads "" and so counts as before the date.
    if any(r.get("pin.nccl_source") == "torch-runtime" and r.get("started", "9") < NCCL_LOADED_FROM for r in prim):
        out += [NCCL_STAMP_NOTE, ""]
    observed = sorted({r.get("observed", "") for r in prim} - {""})
    body = []
    for verdict in sorted({r.get("verdict", "") for r in prim}):
        members = [r for r in prim if r.get("verdict") == verdict]
        o = Counter(r.get("observed") for r in members)
        body.append([verdict, str(len(members)), *[str(o[k]) for k in observed]])
    out += ["**Verdicts by observed outcome.**", "", *table(["verdict", "records", *observed], body)]
    return out


def ordered(campaigns: dict[str, list[Row]]) -> list[str]:
    """Known campaigns in their fixed order, then any other name sorted."""
    return [n for n in CAMPAIGNS if n in campaigns] + sorted(n for n in campaigns if n not in CAMPAIGNS)


def skipped_compare(row: Row) -> bool:
    """A record whose planned comparison could not run, so it holds a reason and no bar."""
    return bool(row.get("fidelity.skipped"))


def _skipped_column_correction(rows: list[Row]) -> str:
    return ("**Correction (2026-12-01).** Until this date the table below left the "
            f"{sum(skipped_compare(r) for r in rows)} primary records whose comparison was "
            "skipped, because the FSDP cell's resident twin refused for capacity, out of both the "
            "scored and the missing-score counts. They now have a column of their own; no record, "
            "verdict or number changed.")


# Dated corrections to campaign pages already published, by campaign. A page is
# regenerated from the same export, so a count that moved says when and why.
CORRECTIONS: dict[str, tuple[Callable[[list[Row]], str], ...]] = dict.fromkeys(
    ("stable_source_2026-09", "sweep349_2026-09", "followon_2026-09"),
    (_skipped_column_correction,))


def family_overview(rows: list[Row], campaign_title: str,
                    corrections: tuple[Callable[[list[Row]], str], ...] = ()) -> list[str]:
    """All primary outcomes, without pooling incompatible timing or fidelity recipes."""
    body = []
    for (family,), members in group(rows, lambda r: (r.get("cell.family", ""),)):
        verdicts = Counter(r.get("verdict", "") for r in members)
        observed = Counter(r.get("observed", "") for r in members)
        scored = sum(num(r.get("fidelity.nrms")) is not None for r in members)
        missing = sum(bool(r.get("fidelity.bar")) and num(r.get("fidelity.nrms")) is None for r in members)
        skipped = sum(skipped_compare(r) for r in members)
        anchor = "".join(c for c in family_title(family, campaign_title).lower() if c.isalnum() or c in " -_")
        label = f'<a id="{anchor.replace(" ", "-")}"></a>{family}'
        body.append([label, str(len(members)), *[str(verdicts[k]) for k in VERDICTS],
                     str(observed["crash"]), str(scored), str(missing), str(skipped)])
    notes = [line for correction in corrections for line in (correction(rows), "")]
    return ["## Families", "",
            "Every primary record is counted below, including refusals and failures. Crashes are also "
            "FINDINGs. Scored records have a numeric comparison; that count includes failed comparisons. "
            "Missing scores count named comparisons without a number. Skipped comparisons count records "
            "whose comparison could not run because its reference did not render, such as an FSDP cell "
            "whose resident twin refused for capacity; each keeps the reason and has no score. Different "
            "recipes and comparison methods are not pooled into a speed or accuracy average.", "",
            *notes,
            *table(["family", "primary", *VERDICTS, "crashed", "scored", "missing score",
                    "skipped compare"], body)]
