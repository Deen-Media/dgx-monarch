"""The terminal and browser consume the same units, thresholds and colors."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from dgx_monarch.studio.presentation import (
    available_memory_status,
    format_duration_clock,
    format_metric,
    presentation_contract,
)
from dgx_monarch.tui.app import DgxmTopApp, last_render_facts, terminal_palette
from dgx_monarch.tui.presentation import gpu_summary
from typescript_helpers import typescript_node

ROOT = Path(__file__).resolve().parents[1]
# Values JSON carries to both runtimes; "nan" and "inf" stand for the non-finite numbers.
# Exact halves in binary at each precision, the figures beside them, and the ends of the range.
METRICS = [(value, unit, False) for value, unit in [
    (64.25, "GiB"), (2.25, "GiB"), (0.25, "GiB"), (64.15, "GiB"), (-2.25, "GiB"), (0.125, "GB/s"), (0.375, "s"),
    (1.005, "s"), (0.5, "count"), (2.5, "%"), (3.5, "°C"), (0, "s"), (1e20, "W")]] + [
    (2**30, "GiB", True), (10**9, "GB/s", True), (1750, "GHz", True), (125, "GHz", True), (None, "W", False)]
DURATIONS = [0, 0.4, 42.9, 59.999, 60, 73.4, 3599, 3661, 360000.5, -0.5, -60, None, "12", True, "nan", "inf",
             2**53 - 1, 2**53, 1e300]


def _node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for the generated browser contract check")
    return node


def _python_durations():
    special = {"nan": math.nan, "inf": math.inf}
    return [format_duration_clock(special.get(value, value) if isinstance(value, str) else value)
            for value in DURATIONS]


NODE_DURATIONS = ("const special = {nan: NaN, inf: Infinity};\n"
                  f"const durations = {json.dumps(DURATIONS)}"
                  ".map((value) => (value === 'nan' || value === 'inf' ? special[value] : value));\n")


def browser_values():
    source = ROOT / "web/js/dgx_monarch_presentation.js"
    program = (
        f"import {{ PRESENTATION, formatMetric, availableMemoryStatus, formatDurationClock }} "
        f"from {json.dumps(source.as_uri())};\n" + NODE_DURATIONS +
        "console.log(JSON.stringify({contract:PRESENTATION, "
        f"values:{json.dumps(METRICS)}"
        ".map(([v,u,s])=>formatMetric(v,u,s)), states:[null,20,20.01].map(availableMemoryStatus), "
        "durations: durations.map(formatDurationClock)}));"
    )
    result = subprocess.run([_node(), "--input-type=module", "-e", program], capture_output=True,
                            text=True, timeout=30, check=True)
    return json.loads(result.stdout)


def test_generated_browser_and_python_contracts_and_formatters_match():
    browser = browser_values()
    assert browser["contract"] == presentation_contract()
    assert browser["values"] == [format_metric(v, unit, source_units=source) for v, unit, source in METRICS]
    assert format_metric(1e308, "s").endswith(".00 s")  # no value is too long to show
    assert browser["states"] == [available_memory_status(v) for v in (None, 20, 20.01)]
    assert browser["durations"] == _python_durations()


def test_studio_duration_clock_matches_the_python_rule():
    """Studio's job status line formats elapsed and total time with the contract's m:ss rule."""
    node = typescript_node("run Studio's status module")
    module = ROOT / "studio/src/jobStatus.ts"
    program = (f"import {{ formatDurationClock }} from {json.dumps(module.as_uri())};\n" + NODE_DURATIONS +
               "process.stdout.write(JSON.stringify(durations.map(formatDurationClock)));")
    result = subprocess.run([node, "--input-type=module", "-e", program], capture_output=True,
                            text=True, timeout=30, check=True)
    assert json.loads(result.stdout) == _python_durations()
    assert _python_durations()[:8] == ["0:00", "0:00", "0:42", "0:59", "1:00", "1:13", "59:59", "61:01"]


def test_terminal_color_adapters_preserve_approved_memory_order_and_status():
    keys = ("model", "slab", "pool", "anon", "other", "cache")
    for theme in ("spark", "ember"):
        color = terminal_palette(theme, "truecolor")
        assert [color[key] for key in keys] == ["#22d3ee", "#34d399", "#fb923c", "#c084fc", "#64748b", "#facc15"]
        assert [color[key] for key in ("good", "warn", "bad")] == ["#4ade80", "#facc15", "#f87171"]
        indexed = terminal_palette(theme, "256")
        assert [indexed[key] for key in keys] == [f"color({n})" for n in (45, 79, 208, 141, 244, 220)]
        for basic_system in ("standard", "windows"):
            basic = terminal_palette(theme, basic_system)
            # Pool and cache once shared yellow, so a 16-color terminal merged them.
            assert [basic[key] for key in keys] == ["cyan", "green", "bright_red", "magenta", "white", "yellow"]
            assert len({basic[key] for key in keys}) == len(keys)


def test_last_render_facts_include_topology_auto_row_last_step_and_attention_pins():
    text = last_render_facts({"topology": "uly2", "auto_row": 11, "sec_per_step": 1.92,
                              "attention_pins": {"comfy_kitchen_sol": 40}, "attention_pins_ran": True})
    assert "uly2" in text and "auto row 11" in text and "1.92 s/step" in text
    assert "comfy_kitchen_sol x 40 modules, kept" in text
    assert last_render_facts({}) == ""


def test_missing_gpu_metrics_are_unknown_instead_of_zero():
    assert gpu_summary({"gpu": {"util_pct": 0}}) == "GPU 0 % unknown unknown unknown"


def test_tui_preserves_every_host_and_both_rail_directions():
    app = DgxmTopApp()
    tick = {"hosts": {"host-a": {"rails": {"rail-a": {"rx_gbs": 1, "tx_gbs": 2}}},
                      "host-b": {"rails": {"rail-b": {"rx_gbs": 3, "tx_gbs": None}}}}}
    text = app.draw_rails(tick).plain
    assert "host-a rail-a" in text and "host-b rail-b" in text
    assert text.count("rx ") == 2 and text.count("tx ") == 2
    assert "1.00 GB/s" in text and "2.00 GB/s" in text and "3.00 GB/s" in text
    assert "unknown" in text


def _sized_app(monkeypatch, columns):
    from textual.geometry import Size

    app = DgxmTopApp()
    monkeypatch.setattr(type(app), "size", property(lambda self: Size(columns, 46)))
    return app


@pytest.mark.parametrize("columns", [100, 120, 160])
def test_tui_rows_fit_the_panel_with_every_host_and_both_directions(monkeypatch, columns):
    """GiB units and per-host rx and tx made rows wrap mid-reading at 120 columns."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("dgxm_top_image", ROOT / "tools/gen_dgxm_top_image.py")
    assert spec and spec.loader
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    app = _sized_app(monkeypatch, columns)
    tick = tool.sample_ticks()[-1]
    room = columns - 4  # the panel's round border and one column of padding a side
    hosts = app.draw_hosts(tick).plain.splitlines()
    bars = [line for line in hosts if "[" in line]
    assert len(bars) == 2
    for line in bars:
        assert len(line) <= room and line.endswith(" GiB") and " avail " in line
    rails = [line for line in app.draw_rails(tick).plain.splitlines() if " rx " in line]
    assert len(rails) == 2 and all(len(line) <= room and " tx " in line for line in rails)


def _image_rows(svg):
    """The dashboard's own text, one string for each line of the picture."""
    import html
    import re

    rows = {}
    for y, text in re.findall(r"<text[^>]*\by=\"([\d.]+)\"[^>]*>([^<]*)</text>", svg):
        rows[float(y)] = rows.get(float(y), "") + html.unescape(text).replace("\xa0", " ")
    return [rows[y] for y in sorted(rows)]


def test_dashboard_image_is_what_its_generator_draws_now(tmp_path):
    """docs/media/dgxm-top.svg is today's output of tools/gen_dgxm_top_image.py, byte for byte.

    The caller here has a dumb terminal without colors and an ASCII locale: the tool draws for its own.
    """
    drawn = tmp_path / "dgxm-top.svg"
    poor = {"TERM": "dumb", "NO_COLOR": "1", "COLORTERM": "", "LC_ALL": "C", "PYTHONUTF8": "0",
            "PYTHONCOERCECLOCALE": "0", "TZ": "Asia/Tokyo"}
    subprocess.run([sys.executable, str(ROOT / "tools/gen_dgxm_top_image.py"), "--output", str(drawn)], check=True,
                   env={**os.environ, **poor, "PYTHONPATH": str(ROOT / "src")}, timeout=120)
    committed, svg = (ROOT / "docs/media/dgxm-top.svg").read_text(), drawn.read_text()
    remedy = "run python tools/gen_dgxm_top_image.py"
    assert _image_rows(committed) == _image_rows(svg), remedy
    assert committed == svg, remedy
    assert len(_image_rows(svg)) > 20 and "Generated with" not in svg and "<!--" not in svg


def test_tui_missing_memory_does_not_invent_capacity_or_a_zero_breakdown():
    app = DgxmTopApp()
    text = app.draw_hosts({"hosts": {"one": {"stats": {"mem_gib": {}}}}}).plain
    assert "memory unknown" in text
    assert "121.6" not in text
    text = app.draw_hosts({"hosts": {"one": {"stats": {"mem_gib": {"MemTotal": 128, "MemAvailable": 20}}}}}).plain
    assert "20.0 GiB" in text and "memory breakdown unknown" in text
    assert "gpu 0.0" not in text


def test_tui_unknown_progress_does_not_invent_a_denominator():
    app = DgxmTopApp()
    text = app.draw_render({"render": {"active": True}}).plain
    assert "step unknown/unknown" in text
    assert "eta" not in text and "estimated remaining" not in text
